from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from vlm_consensus.domain import Box, DatasetSplit, DefectClass, GroundTruthDefect
from vlm_consensus.matching import match_predictions
from vlm_consensus.pipeline import ScoredDetection, ScoredImage
from vlm_consensus.quality import QualityMetrics, QualityVerdict
from vlm_consensus.routing import (
    ClassThresholds,
    Route,
    RoutingFitConfig,
    RoutingThresholds,
    fit_class_thresholds,
    fit_routing,
    route_image,
    wilson_lower_bound,
)

A = Box(0.1, 0.1, 0.3, 0.3)
B = Box(0.6, 0.6, 0.8, 0.8)


def test_matching_is_greedy_by_score_and_penalises_duplicates() -> None:
    truths = [GroundTruthDefect(A, DefectClass.CRACK)]
    near = Box(0.11, 0.1, 0.31, 0.3)
    preds = [(near, DefectClass.CRACK, 0.4), (A, DefectClass.CRACK, 0.9)]
    assert match_predictions(preds, truths) == [None, 0]


def test_matching_requires_class_and_iou_and_ranks_unscored_last() -> None:
    truths = [GroundTruthDefect(A, DefectClass.CRACK), GroundTruthDefect(B, DefectClass.SOILING)]
    preds = [
        (A, DefectClass.SOILING, 0.9),
        (Box(0.2, 0.2, 0.4, 0.4), DefectClass.CRACK, 0.9),
        (B, DefectClass.SOILING, None),
        (B, DefectClass.SOILING, 0.1),
    ]
    assert match_predictions(preds, truths) == [None, None, None, 1]


@given(st.integers(0, 400), st.integers(1, 400), st.floats(0.0, 3.0))
def test_wilson_bound_lies_below_the_point_estimate(k: int, n: int, z: float) -> None:
    k = min(k, n)
    lb = wilson_lower_bound(k, n, z)
    assert 0.0 <= lb <= k / n + 1e-12


def test_wilson_bound_tightens_with_more_data() -> None:
    assert wilson_lower_bound(0, 0, 1.0) == 0.0
    assert wilson_lower_bound(50, 50, 1.645) < wilson_lower_bound(500, 500, 1.645)


samples = st.lists(
    st.tuples(st.integers(0, 50).map(lambda v: v / 50), st.booleans()), min_size=0, max_size=200
)


@settings(max_examples=200, deadline=None)
@given(samples, st.sampled_from([0.6, 0.8, 0.9, 0.95]), st.integers(1, 20))
def test_fitted_thresholds_meet_their_own_contract(
    data: list[tuple[float, bool]], target: float, min_support: int
) -> None:
    cfg = RoutingFitConfig(target_precision=target, min_support=min_support, z=1.0)
    scores = [s for s, _ in data]
    positives = [p for _, p in data]
    t = fit_class_thresholds(scores, positives, cfg)
    if t.accept is not None:
        accepted = [p for s, p in data if s >= t.accept]
        assert len(accepted) >= min_support
        assert wilson_lower_bound(sum(accepted), len(accepted), 1.0) >= target
        assert t.reject <= t.accept
        # No lower observed score would also satisfy the contract.
        for lower in sorted({s for s in scores if s < t.accept}):
            below = [p for s, p in data if s >= lower]
            assert not (
                len(below) >= min_support
                and wilson_lower_bound(sum(below), len(below), 1.0) >= target
            )
    tp_scores = [s for s, p in data if p]
    if tp_scores:
        lost = sum(s < t.reject for s in tp_scores)
        assert lost <= cfg.max_recall_loss * len(tp_scores)


def test_fit_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="same length"):
        fit_class_thresholds([0.1], [], RoutingFitConfig())


def test_class_routes() -> None:
    t = ClassThresholds(accept=0.8, reject=0.3)
    assert t.route(0.9) is Route.AUTO_ACCEPT
    assert t.route(0.5) is Route.HUMAN_REVIEW
    assert t.route(0.1) is Route.REJECT
    assert t.route(None) is Route.HUMAN_REVIEW
    assert ClassThresholds(accept=None, reject=0.0).route(1.0) is Route.HUMAN_REVIEW


def _scored(image_id: str, *dets: ScoredDetection, refused: bool = False) -> ScoredImage:
    return ScoredImage(image_id, None, refused, tuple(dets))


def test_image_routes() -> None:
    thresholds = RoutingThresholds(
        target_precision=0.9,
        per_class=dict.fromkeys(DefectClass, ClassThresholds(accept=0.8, reject=0.3)),
    )
    sure = ScoredDetection(A, DefectClass.CRACK, 0.9, 1.0)
    unsure = ScoredDetection(B, DefectClass.CRACK, 0.5, 1.0)
    junk = ScoredDetection(B, DefectClass.CRACK, 0.1, 0.2)
    assert route_image(_scored("a", sure, junk), thresholds).route is Route.AUTO_ACCEPT
    assert route_image(_scored("b", sure, unsure), thresholds).route is Route.HUMAN_REVIEW
    assert route_image(_scored("c", refused=True), thresholds).route is Route.HUMAN_REVIEW
    assert route_image(_scored("d"), thresholds).route is Route.AUTO_ACCEPT
    failed = QualityVerdict(False, ("blur",), QualityMetrics(0.0, 0.3, 0.0, 0.0))
    retake = ScoredImage("e", failed, False, (sure,))
    routed = route_image(retake, thresholds)
    assert routed.route is Route.RETAKE
    assert routed.detections == ()


def test_review_everything_never_auto_accepts_and_round_trips_json() -> None:
    thresholds = RoutingThresholds.review_everything()
    assert all(thresholds.route(c, 1.0) is Route.HUMAN_REVIEW for c in DefectClass)
    again = RoutingThresholds.model_validate_json(thresholds.model_dump_json())
    assert again == thresholds


def test_routing_is_fitted_on_calibration_only(
    calibration: DatasetSplit, test_split: DatasetSplit
) -> None:
    scored = [
        _scored(
            image.image_id,
            *(
                ScoredDetection(d.box, d.label, 0.9, 1.0)
                for d in calibration.scene(image.image_id).defects
            ),
        )
        for image in calibration.images
    ]
    thresholds = fit_routing(calibration, scored)
    assert all(t.accept is not None for t in thresholds.per_class.values())
    with pytest.raises(ValueError, match="calibration split"):
        fit_routing(test_split, scored)
