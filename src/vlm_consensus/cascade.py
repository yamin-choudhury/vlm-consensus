"""Two-stage verification: a cheap verifier scores everything, a strong one breaks ties.

A merged detection escalates to the strong verifier only when the cheap verifier's
confidence lies inside the uncertainty band ``[low, high]``. Outside the band the cheap
score is final. With no strong verifier configured this is single-stage verification.
A refusal from either verifier leaves the detection without a score, and routing sends
unscored detections to human review.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field, model_validator

from vlm_consensus.domain import InspectionImage
from vlm_consensus.ensemble import MergedDetection
from vlm_consensus.providers.base import ProviderRefusal, Verifier


class CascadeConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    low: float = Field(default=0.15, ge=0.0, le=1.0)
    high: float = Field(default=0.85, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _ordered(self) -> CascadeConfig:
        if self.low > self.high:
            raise ValueError("uncertainty band must satisfy low <= high")
        return self


@dataclass(frozen=True, slots=True)
class VerifiedDetection:
    merged: MergedDetection
    cheap_confidence: float | None
    strong_confidence: float | None
    escalated: bool

    @property
    def score(self) -> float | None:
        """Final verifier confidence, or None if a verifier refused."""
        return self.strong_confidence if self.escalated else self.cheap_confidence


class VerifierCascade:
    def __init__(
        self, cheap: Verifier, strong: Verifier | None, config: CascadeConfig | None = None
    ) -> None:
        self.cheap = cheap
        self.strong = strong
        self.config = config or CascadeConfig()

    def verify_one(self, image: InspectionImage, merged: MergedDetection) -> VerifiedDetection:
        detection = merged.as_detection()
        try:
            cheap = self.cheap.verify(image, detection).confidence
        except ProviderRefusal:
            return VerifiedDetection(merged, None, None, escalated=False)
        if self.strong is None or not self.config.low <= cheap <= self.config.high:
            return VerifiedDetection(merged, cheap, None, escalated=False)
        try:
            strong: float | None = self.strong.verify(image, detection).confidence
        except ProviderRefusal:
            strong = None
        return VerifiedDetection(merged, cheap, strong, escalated=True)

    def verify_all(
        self, image: InspectionImage, merged: Sequence[MergedDetection]
    ) -> list[VerifiedDetection]:
        return [self.verify_one(image, m) for m in merged]
