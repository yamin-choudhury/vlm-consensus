"""Per-class calibrated routing: AUTO_ACCEPT, HUMAN_REVIEW, REJECT, plus image-level RETAKE.

Thresholds are fitted on the calibration split only (``fit_routing`` refuses any other
split). For each class:

* accept threshold: the lowest observed score t such that the detections scoring >= t
  number at least ``min_support`` and the one-sided Wilson lower bound (``z``) of their
  precision reaches the target. Using a lower bound rather than the point estimate guards
  against picking a threshold that only looks good because of calibration noise. If no t
  qualifies, the class is never auto-accepted.
* reject threshold: chosen so that at most ``max_recall_loss`` of calibration true
  positives score below it; it never exceeds the accept threshold.

Unscored detections (a verifier refused) go to HUMAN_REVIEW. An image goes to RETAKE if the
quality gate failed it, to HUMAN_REVIEW if the detector refused or any detection needs
review, and is otherwise fully automated (AUTO_ACCEPT).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from vlm_consensus.domain import DEFECT_CLASSES, DatasetSplit, DefectClass
from vlm_consensus.matching import match_predictions
from vlm_consensus.pipeline import ScoredDetection, ScoredImage


class Route(StrEnum):
    AUTO_ACCEPT = "auto_accept"
    HUMAN_REVIEW = "human_review"
    REJECT = "reject"
    RETAKE = "retake"


class ClassThresholds(BaseModel):
    model_config = ConfigDict(frozen=True)

    accept: float | None
    reject: float

    def route(self, score: float | None) -> Route:
        if score is None:
            return Route.HUMAN_REVIEW
        if self.accept is not None and score >= self.accept:
            return Route.AUTO_ACCEPT
        if score < self.reject:
            return Route.REJECT
        return Route.HUMAN_REVIEW


class RoutingThresholds(BaseModel):
    model_config = ConfigDict(frozen=True)

    target_precision: float | None
    per_class: dict[DefectClass, ClassThresholds]

    @classmethod
    def review_everything(cls) -> RoutingThresholds:
        """No auto-accept and no reject: every detection goes to a person."""
        never = ClassThresholds(accept=None, reject=0.0)
        return cls(target_precision=None, per_class=dict.fromkeys(DEFECT_CLASSES, never))

    def route(self, label: DefectClass, score: float | None) -> Route:
        return self.per_class[label].route(score)


class RoutingFitConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    target_precision: float = Field(default=0.95, gt=0.0, lt=1.0)
    min_support: int = Field(default=10, ge=1)
    z: float = Field(default=1.645, ge=0.0)
    max_recall_loss: float = Field(default=0.02, ge=0.0, lt=1.0)


def wilson_lower_bound(successes: int, n: int, z: float) -> float:
    if n == 0:
        return 0.0
    p = successes / n
    denom = 1.0 + z * z / n
    centre = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (centre - spread) / denom)


def fit_class_thresholds(
    scores: Sequence[float], positives: Sequence[bool], config: RoutingFitConfig
) -> ClassThresholds:
    if len(scores) != len(positives):
        raise ValueError("scores and positives must have the same length")
    pairs = sorted(zip(scores, positives, strict=True), key=lambda p: -p[0])
    accept: float | None = None
    tp = 0
    for i, (score, positive) in enumerate(pairs):
        tp += positive
        is_last_of_tie = i + 1 == len(pairs) or pairs[i + 1][0] != score
        n = i + 1
        if (
            is_last_of_tie
            and n >= config.min_support
            and wilson_lower_bound(tp, n, config.z) >= config.target_precision
        ):
            accept = score
    tp_scores = sorted(s for s, positive in pairs if positive)
    reject = 0.0
    if tp_scores:
        reject = tp_scores[math.floor(config.max_recall_loss * len(tp_scores))]
    if accept is not None:
        reject = min(reject, accept)
    return ClassThresholds(accept=accept, reject=reject)


@dataclass(frozen=True, slots=True)
class LabelledScore:
    label: DefectClass
    score: float
    true_positive: bool


def labelled_scores(split: DatasetSplit, scored: Sequence[ScoredImage]) -> list[LabelledScore]:
    """Scored detections tagged TP/FP against the split's ground truth."""
    out: list[LabelledScore] = []
    for image in scored:
        if image.retake:
            continue
        truths = split.scene(image.image_id).defects
        matches = match_predictions([(d.box, d.label, d.score) for d in image.detections], truths)
        out.extend(
            LabelledScore(d.label, d.score, m is not None)
            for d, m in zip(image.detections, matches, strict=True)
            if d.score is not None
        )
    return out


def fit_routing(
    split: DatasetSplit, scored: Sequence[ScoredImage], config: RoutingFitConfig | None = None
) -> RoutingThresholds:
    split.require_calibration("routing thresholds")
    cfg = config or RoutingFitConfig()
    labelled = labelled_scores(split, scored)
    per_class = {
        label: fit_class_thresholds(
            [x.score for x in labelled if x.label == label],
            [x.true_positive for x in labelled if x.label == label],
            cfg,
        )
        for label in DEFECT_CLASSES
    }
    return RoutingThresholds(target_precision=cfg.target_precision, per_class=per_class)


@dataclass(frozen=True, slots=True)
class RoutedDetection:
    detection: ScoredDetection
    route: Route


@dataclass(frozen=True, slots=True)
class RoutedImage:
    image_id: str
    route: Route
    refused: bool
    detections: tuple[RoutedDetection, ...]


def route_image(scored: ScoredImage, thresholds: RoutingThresholds) -> RoutedImage:
    if scored.retake:
        return RoutedImage(scored.image_id, Route.RETAKE, refused=False, detections=())
    routed = tuple(
        RoutedDetection(d, thresholds.route(d.label, d.score)) for d in scored.detections
    )
    needs_review = scored.refused or any(r.route is Route.HUMAN_REVIEW for r in routed)
    image_route = Route.HUMAN_REVIEW if needs_review else Route.AUTO_ACCEPT
    return RoutedImage(scored.image_id, image_route, scored.refused, routed)
