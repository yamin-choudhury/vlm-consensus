"""Per-image scoring: quality gate -> N detection runs -> ensemble -> optional cascade.

Merged detections whose vote fraction is below ``min_vote_fraction`` (default 0.5, i.e.
at least half the runs) are dropped before any verifier is paid for.

Scoring is kept separate from routing so thresholds can be refitted (for example for an
operating curve) without calling any provider again.

Score per merged detection:

* with the cascade: the final verifier confidence (strong if escalated, else cheap);
* without it: vote fraction x mean detector confidence. With one run the vote fraction is
  1, so this reduces to the detector's own confidence.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from vlm_consensus.cascade import VerifierCascade
from vlm_consensus.domain import Box, DefectClass, InspectionImage
from vlm_consensus.ensemble import merge_runs
from vlm_consensus.providers.base import DetectionProvider, ProviderRefusal, map_bounded
from vlm_consensus.quality import QualityConfig, QualityVerdict, assess


class PipelineConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    n_runs: int = Field(default=5, ge=1)
    use_cascade: bool = False
    use_quality_gate: bool = False
    ensemble_iou: float = Field(default=0.5, gt=0.0, le=1.0)
    min_vote_fraction: float = Field(default=0.5, ge=0.0, le=1.0)


@dataclass(frozen=True, slots=True)
class ScoredDetection:
    box: Box
    label: DefectClass
    score: float | None
    vote_fraction: float
    escalated: bool = False


@dataclass(frozen=True, slots=True)
class ScoredImage:
    image_id: str
    quality: QualityVerdict | None
    refused: bool
    detections: tuple[ScoredDetection, ...]

    @property
    def retake(self) -> bool:
        return self.quality is not None and not self.quality.passed


class InspectionPipeline:
    def __init__(
        self,
        config: PipelineConfig,
        detector: DetectionProvider,
        *,
        cascade: VerifierCascade | None = None,
        quality_config: QualityConfig | None = None,
    ) -> None:
        if config.use_cascade and cascade is None:
            raise ValueError(f"config {config.name!r} uses the cascade but none was given")
        if config.use_quality_gate and quality_config is None:
            raise ValueError(f"config {config.name!r} uses the quality gate but no config given")
        self.config = config
        self.detector = detector
        self.cascade = cascade if config.use_cascade else None
        self.quality_config = quality_config if config.use_quality_gate else None

    def score_image(self, image: InspectionImage) -> ScoredImage:
        verdict = None
        if self.quality_config is not None:
            verdict = assess(image.pixels, self.quality_config)
            if not verdict.passed:
                return ScoredImage(image.image_id, verdict, refused=False, detections=())
        try:
            runs = [self.detector.detect(image, run_index=i) for i in range(self.config.n_runs)]
        except ProviderRefusal:
            return ScoredImage(image.image_id, verdict, refused=True, detections=())
        merged = [
            m
            for m in merge_runs(runs, iou_threshold=self.config.ensemble_iou)
            if m.vote_fraction >= self.config.min_vote_fraction
        ]
        if self.cascade is None:
            scored = tuple(
                ScoredDetection(
                    m.box, m.label, m.vote_fraction * m.mean_confidence, m.vote_fraction
                )
                for m in merged
            )
        else:
            scored = tuple(
                ScoredDetection(
                    v.merged.box, v.merged.label, v.score, v.merged.vote_fraction, v.escalated
                )
                for v in self.cascade.verify_all(image, merged)
            )
        return ScoredImage(image.image_id, verdict, refused=False, detections=scored)

    def score_images(self, images: Sequence[InspectionImage]) -> list[ScoredImage]:
        return [self.score_image(image) for image in images]

    def score_images_concurrently(
        self, images: Sequence[InspectionImage], *, max_concurrency: int
    ) -> list[ScoredImage]:
        """Score images in worker threads, at most ``max_concurrency`` at once, in order."""
        return asyncio.run(map_bounded(images, self.score_image, max_concurrency=max_concurrency))
