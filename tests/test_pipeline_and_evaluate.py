from __future__ import annotations

import numpy as np
import pytest

from vlm_consensus.domain import (
    Box,
    CaptureParams,
    DatasetSplit,
    DefectClass,
    Detection,
    GroundTruthDefect,
    InspectionImage,
    Scene,
)
from vlm_consensus.evaluate import (
    CascadeSummary,
    ablation_configs,
    evaluate,
    operating_curve,
    run_config,
    simulated_pipeline,
)
from vlm_consensus.pipeline import InspectionPipeline, PipelineConfig, ScoredDetection
from vlm_consensus.providers.base import CallRecord, CostLedger, ProviderRefusal
from vlm_consensus.quality import QualityConfig
from vlm_consensus.routing import Route, RoutedDetection, RoutedImage

A = Box(0.1, 0.1, 0.3, 0.3)
B = Box(0.6, 0.6, 0.8, 0.8)


class ScriptedDetector:
    name = "scripted"

    def __init__(self, runs: list[list[Detection]], refuse: bool = False) -> None:
        self.runs = runs
        self.refuse = refuse
        self.calls = 0

    def detect(self, image: InspectionImage, *, run_index: int) -> list[Detection]:
        self.calls += 1
        if self.refuse:
            raise ProviderRefusal("declined")
        return self.runs[run_index]


def _image(image_id: str = "x") -> InspectionImage:
    pixels = np.random.default_rng(0).random((32, 32, 3)).astype(np.float32)
    scene = Scene((GroundTruthDefect(A, DefectClass.CRACK),), CaptureParams())
    return InspectionImage(image_id, pixels, scene)


def test_config_validation() -> None:
    detector = ScriptedDetector([])
    with pytest.raises(ValueError, match="cascade"):
        InspectionPipeline(PipelineConfig(name="c", use_cascade=True), detector)
    with pytest.raises(ValueError, match="quality gate"):
        InspectionPipeline(PipelineConfig(name="q", use_quality_gate=True), detector)


def test_vote_filter_and_score_formula() -> None:
    runs = [
        [Detection(A, DefectClass.CRACK, 0.8), Detection(B, DefectClass.HOTSPOT, 0.9)],
        [Detection(A, DefectClass.CRACK, 0.6)],
        [Detection(A, DefectClass.CRACK, 0.7)],
        [],
    ]
    pipeline = InspectionPipeline(PipelineConfig(name="e", n_runs=4), ScriptedDetector(runs))
    scored = pipeline.score_image(_image())
    (only,) = scored.detections
    assert only.label is DefectClass.CRACK
    assert only.vote_fraction == 0.75
    assert only.score == pytest.approx(0.75 * 0.7)
    assert not scored.retake


def test_quality_gate_skips_the_detector_and_refusals_are_flagged() -> None:
    strict = QualityConfig(
        min_sharpness=1e9,
        min_mean_luminance=0.0,
        max_mean_luminance=1.0,
        max_clipped_fraction=1.0,
        max_glare_fraction=1.0,
    )
    detector = ScriptedDetector([[]])
    gated = InspectionPipeline(
        PipelineConfig(name="g", n_runs=1, use_quality_gate=True), detector, quality_config=strict
    )
    scored = gated.score_image(_image())
    assert scored.retake
    assert scored.quality is not None
    assert scored.quality.reasons == ("blur",)
    assert detector.calls == 0
    refusing = InspectionPipeline(PipelineConfig(name="r", n_runs=3), ScriptedDetector([], True))
    refused = refusing.score_image(_image())
    assert refused.refused
    assert refused.detections == ()


def test_concurrent_scoring_matches_sequential(test_split: DatasetSplit) -> None:
    config = PipelineConfig(name="full", n_runs=3, use_cascade=True)
    images = test_split.images[:12]
    sequential = simulated_pipeline(config, CostLedger(), None).score_images(images)
    ledger = CostLedger()
    concurrent = simulated_pipeline(config, ledger, None).score_images_concurrently(
        images, max_concurrency=4
    )
    assert sequential == concurrent
    assert {r.image_id for r in ledger.records} <= {i.image_id for i in images}


def _routed(image_id: str, route: Route, *dets: tuple[Box, DefectClass, Route]) -> RoutedImage:
    return RoutedImage(
        image_id,
        route,
        False,
        tuple(RoutedDetection(ScoredDetection(b, c, 0.5, 1.0), r) for b, c, r in dets),
    )


def test_evaluate_counts_on_a_hand_built_case() -> None:
    truths = {
        "a": (GroundTruthDefect(A, DefectClass.CRACK), GroundTruthDefect(B, DefectClass.SOILING)),
        "b": (GroundTruthDefect(A, DefectClass.HOTSPOT),),
        "c": (GroundTruthDefect(B, DefectClass.CRACK),),
    }
    split = DatasetSplit(
        "test",
        tuple(
            InspectionImage(k, np.zeros((2, 2, 3), dtype=np.float32), Scene(v, CaptureParams()))
            for k, v in truths.items()
        ),
    )
    routed = [
        _routed(
            "a",
            Route.HUMAN_REVIEW,
            (A, DefectClass.CRACK, Route.AUTO_ACCEPT),
            (B, DefectClass.SOILING, Route.HUMAN_REVIEW),
        ),
        _routed(
            "b",
            Route.AUTO_ACCEPT,
            (A, DefectClass.SOILING, Route.AUTO_ACCEPT),
            (A, DefectClass.HOTSPOT, Route.REJECT),
        ),
        _routed("c", Route.RETAKE),
    ]
    ledger = CostLedger()
    ledger.record(CallRecord("det", 2.0, 10, 5, 0.03, "a"))
    ledger.record(CallRecord("det", 1.0, 10, 5, 0.03, "b"))
    result = evaluate("hand", split, routed, ledger)
    assert result.n_truth == 4
    assert result.n_auto == 2
    assert result.auto_precision == 0.5
    assert result.auto_coverage == 0.25
    assert result.kept_coverage == pytest.approx(1 / 3)
    assert result.surfaced_recall == 0.5
    assert result.review_rate == pytest.approx(1 / 3)
    assert result.retake_rate == pytest.approx(1 / 3)
    assert result.review_items_per_image == pytest.approx(1 / 3)
    assert result.cost_per_image == pytest.approx(0.02)
    assert result.latency_per_image == pytest.approx(1.0)
    crack = result.per_class[DefectClass.CRACK]
    assert (crack.n_truth, crack.n_candidates, crack.precision, crack.recall) == (2, 1, 1.0, 0.5)
    assert result.per_class[DefectClass.HOTSPOT].auto_precision is None
    with pytest.raises(ValueError, match="nothing"):
        evaluate("empty", split, [], ledger)


def test_cascade_summary_arithmetic() -> None:
    summary = CascadeSummary(n_verified=10, n_escalated=4, spend_usd=0.3, always_strong_usd=1.0)
    assert summary.escalation_rate == 0.4
    assert summary.saving == pytest.approx(0.7)
    empty = CascadeSummary(0, 0, 0.0, 0.0)
    assert empty.escalation_rate is None
    assert empty.saving is None


def test_ablation_runs_end_to_end_on_small_splits(
    calibration: DatasetSplit, test_split: DatasetSplit, quality_config: QualityConfig
) -> None:
    configs = ablation_configs(n_runs=3)
    assert [c.n_runs for c in configs] == [1, 3, 3, 3]
    full = run_config(configs[-1], calibration, test_split, quality_config)
    single = run_config(configs[0], calibration, test_split, quality_config)
    assert full.result.cascade is not None
    assert single.result.cascade is None
    rate = full.result.cascade.escalation_rate
    assert rate is not None
    assert 0.0 < rate <= 1.0
    assert full.result.cascade.saving is not None
    assert full.result.cascade.saving > 0
    assert full.result.retake_rate > 0
    assert single.result.retake_rate == 0
    ids = {s.image_id for s in full.calibration_scored}
    assert ids == {i.image_id for i in calibration.images}
    curve = operating_curve(full, calibration, test_split, [0.7, 0.99])
    assert [t for t, _ in curve] == [0.7, 0.99]
    loose, strict = curve[0][1].auto_coverage, curve[1][1].auto_coverage
    assert loose is not None
    assert strict is not None
    assert loose >= strict
