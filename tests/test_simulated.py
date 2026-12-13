from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from vlm_consensus.domain import (
    Box,
    CaptureParams,
    DatasetSplit,
    DefectClass,
    Detection,
    Glare,
    GroundTruthDefect,
    InspectionImage,
    Scene,
    iou,
)
from vlm_consensus.providers.base import CostLedger
from vlm_consensus.providers.simulated import (
    CHEAP_VERIFIER,
    SIMULATED_PRICES_PER_MTOK,
    STRONG_VERIFIER,
    SimulatedVerifier,
    SimulatedVLM,
    SimulatedVLMConfig,
    image_tokens,
    stable_rng,
)

CRACK = GroundTruthDefect(Box(0.3, 0.3, 0.4, 0.36), DefectClass.CRACK)
HOT = GroundTruthDefect(Box(0.6, 0.6, 0.7, 0.7), DefectClass.HOTSPOT)


def _image(capture: CaptureParams | None = None, image_id: str = "img") -> InspectionImage:
    scene = Scene(defects=(CRACK, HOT), capture=capture or CaptureParams())
    return InspectionImage(image_id, np.zeros((64, 64, 3), dtype=np.float32), scene)


def _recall(capture: CaptureParams, n: int = 300) -> float:
    vlm = SimulatedVLM(CostLedger())
    found = 0
    for i in range(n):
        image = _image(capture, f"img-{i}")
        dets = vlm.detect(image, run_index=0)
        found += sum(
            any(d.label == t.label and iou(d.box, t.box) >= 0.5 for d in dets) for t in (CRACK, HOT)
        )
    return found / (2 * n)


def test_stable_rng_is_reproducible_and_key_sensitive() -> None:
    assert stable_rng(1, "a").random() == stable_rng(1, "a").random()
    assert stable_rng(1, "a").random() != stable_rng(1, "b").random()


def test_detection_is_deterministic_per_run_and_varies_across_runs() -> None:
    vlm = SimulatedVLM(CostLedger())
    image = _image()
    assert vlm.detect(image, run_index=0) == vlm.detect(image, run_index=0)
    runs = {tuple(vlm.detect(image, run_index=i)) for i in range(5)}
    assert len(runs) > 1


def test_simulated_provider_refuses_images_without_ground_truth() -> None:
    image = InspectionImage("real", np.zeros((8, 8, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="ground truth"):
        SimulatedVLM(CostLedger()).detect(image, run_index=0)
    detection = Detection(Box(0, 0, 1, 1), DefectClass.CRACK, 0.5)
    with pytest.raises(ValueError, match="ground truth"):
        SimulatedVerifier(CostLedger(), CHEAP_VERIFIER).verify(image, detection)


def test_miss_probability_rises_with_blur_exposure_and_glare() -> None:
    vlm = SimulatedVLM(CostLedger())

    def p(capture: CaptureParams) -> float:
        return vlm.miss_probability(Scene((CRACK, HOT), capture), 0)

    clean = p(CaptureParams())
    assert p(CaptureParams(blur_sigma_px=1.0)) < p(CaptureParams(blur_sigma_px=2.5))
    assert clean < p(CaptureParams(exposure_gain=0.3))
    over_crack = Glare(cx=0.35, cy=0.33, rx=0.1, ry=0.1, strength=1.0)
    assert p(CaptureParams(glare=over_crack)) >= 0.85
    assert p(CaptureParams(blur_sigma_px=50.0)) == pytest.approx(0.95)


def test_degraded_captures_lower_empirical_recall() -> None:
    clean = _recall(CaptureParams())
    blurred = _recall(CaptureParams(blur_sigma_px=3.0))
    dark = _recall(CaptureParams(exposure_gain=0.25))
    assert clean > 0.75
    assert blurred < clean - 0.15
    assert dark < clean - 0.15


def test_glare_produces_a_recurring_false_hotspot() -> None:
    glare = Glare(cx=0.2, cy=0.8, rx=0.06, ry=0.05, strength=1.2)
    image = _image(CaptureParams(glare=glare))
    core = Box(0.2 - 0.048, 0.8 - 0.04, 0.2 + 0.048, 0.8 + 0.04)
    vlm = SimulatedVLM(CostLedger())
    hits = sum(
        any(
            d.label is DefectClass.HOTSPOT and iou(d.box, core) > 0.3
            for d in vlm.detect(image, run_index=i)
        )
        for i in range(40)
    )
    assert 20 <= hits <= 36


def test_errors_correlate_across_runs_when_configured() -> None:
    def agreement(rho: float) -> float:
        vlm = SimulatedVLM(CostLedger(), SimulatedVLMConfig(error_correlation=rho))
        same = 0
        capture = CaptureParams(blur_sigma_px=2.0)
        for i in range(200):
            image = _image(capture, f"c-{i}")
            a = any(d.label is DefectClass.CRACK for d in vlm.detect(image, run_index=0))
            b = any(d.label is DefectClass.CRACK for d in vlm.detect(image, run_index=1))
            same += a == b
        return same / 200

    assert agreement(0.95) > agreement(0.0) + 0.1


def test_detector_records_simulated_tokens_and_cost() -> None:
    ledger = CostLedger()
    vlm = SimulatedVLM(ledger)
    image = _image()
    dets = vlm.detect(image, run_index=0)
    (record,) = ledger.records
    cfg = vlm.config
    assert record.provider == "sim-detector"
    assert record.image_id == "img"
    assert record.input_tokens == image_tokens(64, 64) + cfg.prompt_tokens
    assert record.output_tokens == cfg.output_tokens_base + cfg.output_tokens_per_detection * len(
        dets
    )
    price_in, price_out = SIMULATED_PRICES_PER_MTOK["sim-detector"]
    expected = (record.input_tokens * price_in + record.output_tokens * price_out) / 1e6
    assert record.cost_usd == pytest.approx(expected)
    assert record.latency_s >= cfg.latency_base_s


def _auc(pos: list[float], neg: list[float]) -> float:
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def test_strong_verifier_separates_better_and_costs_more(calibration: DatasetSplit) -> None:
    ledger = CostLedger()
    cheap = SimulatedVerifier(ledger, CHEAP_VERIFIER)
    strong = SimulatedVerifier(ledger, STRONG_VERIFIER)
    scores: dict[str, tuple[list[float], list[float]]] = {"cheap": ([], []), "strong": ([], [])}
    for image in calibration.images[:60]:
        for defect in calibration.scene(image.image_id).defects:
            real = Detection(defect.box, defect.label, 0.5)
            shifted = dataclasses.replace(
                real, box=Box.clipped(0.05, 0.05, 0.05 + defect.box.width, 0.05 + defect.box.height)
            )
            for name, verifier in (("cheap", cheap), ("strong", strong)):
                scores[name][0].append(verifier.verify(image, real).confidence)
                scores[name][1].append(verifier.verify(image, shifted).confidence)
    assert _auc(*scores["strong"]) > _auc(*scores["cheap"]) > 0.7
    assert ledger.total_cost("sim-verifier-strong") > 5 * ledger.total_cost("sim-verifier-cheap")


def test_verifier_is_deterministic_and_uses_partial_overlap_as_ambiguous() -> None:
    verifier = SimulatedVerifier(CostLedger(), STRONG_VERIFIER)
    image = _image()
    exact = Detection(HOT.box, DefectClass.HOTSPOT, 0.5)
    assert verifier.verify(image, exact) == verifier.verify(image, exact)
    partial = Detection(Box(0.65, 0.6, 0.75, 0.7), DefectClass.HOTSPOT, 0.5)
    assert 0.25 <= iou(partial.box, HOT.box) < 0.5
    confidences = [
        verifier.verify(_image(image_id=f"p-{i}"), partial).confidence for i in range(60)
    ]
    assert 0.2 < float(np.mean(confidences)) < 0.8
