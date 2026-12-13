from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from vlm_consensus.cascade import CascadeConfig, VerifierCascade
from vlm_consensus.domain import Box, DefectClass, Detection, InspectionImage
from vlm_consensus.ensemble import MergedDetection
from vlm_consensus.providers.base import ProviderRefusal, VerifierVerdict

IMAGE = InspectionImage("i", np.zeros((4, 4, 3), dtype=np.float32))


class FixedVerifier:
    """Returns a confidence keyed by the detection's x_min; can refuse."""

    def __init__(self, name: str, scores: dict[float, float], refuse: bool = False) -> None:
        self.name = name
        self.scores = scores
        self.refuse = refuse
        self.seen: list[float] = []

    def verify(self, image: InspectionImage, detection: Detection) -> VerifierVerdict:
        self.seen.append(detection.box.x_min)
        if self.refuse:
            raise ProviderRefusal("no")
        return VerifierVerdict(self.scores[detection.box.x_min])


def _merged(x: float) -> MergedDetection:
    return MergedDetection(Box(x, 0.1, x + 0.05, 0.2), DefectClass.CRACK, 1.0, 0.7, 3)


def test_only_detections_inside_the_band_escalate() -> None:
    cheap = FixedVerifier("cheap", {0.1: 0.05, 0.2: 0.5, 0.3: 0.95, 0.4: 0.15})
    strong = FixedVerifier("strong", {0.2: 0.9, 0.4: 0.1})
    cascade = VerifierCascade(cheap, strong, CascadeConfig(low=0.15, high=0.85))
    out = cascade.verify_all(IMAGE, [_merged(x) for x in (0.1, 0.2, 0.3, 0.4)])
    assert [v.escalated for v in out] == [False, True, False, True]
    assert [v.score for v in out] == [0.05, 0.9, 0.95, 0.1]
    assert strong.seen == [0.2, 0.4]


def test_without_a_strong_verifier_the_cheap_score_is_final() -> None:
    cheap = FixedVerifier("cheap", {0.2: 0.5})
    (v,) = VerifierCascade(cheap, None).verify_all(IMAGE, [_merged(0.2)])
    assert not v.escalated
    assert v.score == 0.5


def test_refusals_leave_detections_unscored() -> None:
    refusing = VerifierCascade(FixedVerifier("cheap", {}, refuse=True), None)
    (v,) = refusing.verify_all(IMAGE, [_merged(0.2)])
    assert v.score is None
    strong_refuses = VerifierCascade(
        FixedVerifier("cheap", {0.2: 0.5}), FixedVerifier("strong", {}, refuse=True)
    )
    (w,) = strong_refuses.verify_all(IMAGE, [_merged(0.2)])
    assert w.escalated
    assert w.cheap_confidence == 0.5
    assert w.score is None


def test_band_must_be_ordered() -> None:
    with pytest.raises(ValidationError, match="low <= high"):
        CascadeConfig(low=0.9, high=0.1)
