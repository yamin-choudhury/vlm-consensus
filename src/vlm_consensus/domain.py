"""Core value types shared by every stage of the pipeline.

Boxes are always normalised to [0, 1] in image coordinates (x to the right, y down), so the
same types describe ground truth, simulated detections and model output regardless of
image resolution.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from functools import cached_property
from typing import Literal

import numpy as np
from numpy.typing import NDArray

FloatImage = NDArray[np.float32]
"""An RGB image as float32 in [0, 1] with shape (height, width, 3)."""


class DefectClass(StrEnum):
    CRACK = "crack"
    HOTSPOT = "hotspot"
    SOILING = "soiling"


DEFECT_CLASSES: tuple[DefectClass, ...] = tuple(DefectClass)


@dataclass(frozen=True, slots=True)
class Box:
    """Axis-aligned box in normalised [0, 1] coordinates."""

    x_min: float
    y_min: float
    x_max: float
    y_max: float

    def __post_init__(self) -> None:
        coords = (self.x_min, self.y_min, self.x_max, self.y_max)
        if not all(math.isfinite(c) and 0.0 <= c <= 1.0 for c in coords):
            raise ValueError(f"box coordinates must lie in [0, 1]: {coords}")
        if self.x_min > self.x_max or self.y_min > self.y_max:
            raise ValueError(f"box min must not exceed max: {coords}")

    @classmethod
    def clipped(cls, x_min: float, y_min: float, x_max: float, y_max: float) -> Box:
        """Build a box from possibly out-of-range or swapped coordinates."""
        xs = sorted((min(max(x_min, 0.0), 1.0), min(max(x_max, 0.0), 1.0)))
        ys = sorted((min(max(y_min, 0.0), 1.0), min(max(y_max, 0.0), 1.0)))
        return cls(xs[0], ys[0], xs[1], ys[1])

    @property
    def width(self) -> float:
        return self.x_max - self.x_min

    @property
    def height(self) -> float:
        return self.y_max - self.y_min

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def centre(self) -> tuple[float, float]:
        return ((self.x_min + self.x_max) / 2.0, (self.y_min + self.y_max) / 2.0)

    def flipped(self, *, horizontal: bool, vertical: bool) -> Box:
        """The same region after mirroring the image; applying it twice is the identity."""
        x_min, x_max = (
            (1.0 - self.x_max, 1.0 - self.x_min) if horizontal else (self.x_min, self.x_max)
        )
        y_min, y_max = (
            (1.0 - self.y_max, 1.0 - self.y_min) if vertical else (self.y_min, self.y_max)
        )
        return Box.clipped(x_min, y_min, x_max, y_max)

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.x_min, self.y_min, self.x_max, self.y_max)


def iou(a: Box, b: Box) -> float:
    """Intersection over union. Zero-area boxes score 1.0 against an identical box, else 0.0."""
    ix = max(0.0, min(a.x_max, b.x_max) - max(a.x_min, b.x_min))
    iy = max(0.0, min(a.y_max, b.y_max) - max(a.y_min, b.y_min))
    inter = ix * iy
    union = a.area + b.area - inter
    if union <= 0.0:
        return 1.0 if a == b else 0.0
    return min(1.0, inter / union)


@dataclass(frozen=True, slots=True)
class Detection:
    """One box proposed by a provider, with the provider's own confidence."""

    box: Box
    label: DefectClass
    confidence: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must lie in [0, 1]: {self.confidence}")


@dataclass(frozen=True, slots=True)
class GroundTruthDefect:
    box: Box
    label: DefectClass


@dataclass(frozen=True, slots=True)
class Glare:
    """Specular glare: an additive elliptical highlight, in normalised units."""

    cx: float
    cy: float
    rx: float
    ry: float
    strength: float

    @property
    def core_area_fraction(self) -> float:
        """Fraction of the image covered by the ellipse's one-radius core."""
        return math.pi * self.rx * self.ry

    def covers(self, x: float, y: float) -> bool:
        return ((x - self.cx) / self.rx) ** 2 + ((y - self.cy) / self.ry) ** 2 <= 1.0


@dataclass(frozen=True, slots=True)
class CaptureParams:
    """The exact capture degradations applied to a synthetic image."""

    blur_sigma_px: float = 0.0
    exposure_gain: float = 1.0
    glare: Glare | None = None
    noise_sigma: float = 0.004

    @property
    def exposure_stops(self) -> float:
        """Absolute exposure error in photographic stops (|log2 gain|)."""
        return abs(math.log2(self.exposure_gain))


@dataclass(frozen=True, slots=True)
class Scene:
    """Ground truth for one synthetic image: its defects and how it was captured."""

    defects: tuple[GroundTruthDefect, ...]
    capture: CaptureParams


@dataclass(frozen=True, eq=False)
class InspectionImage:
    """An image to inspect. ``scene`` is present only for synthetic images.

    Real providers use ``pixels`` only. The simulated provider reads ``scene`` and fails
    loudly without it, so it can never be pointed at real data by mistake.
    """

    image_id: str
    pixels: FloatImage
    scene: Scene | None = field(default=None)

    def __post_init__(self) -> None:
        if self.pixels.ndim != 3 or self.pixels.shape[2] != 3:
            raise ValueError(f"expected an (H, W, 3) image, got shape {self.pixels.shape}")


SplitRole = Literal["calibration", "test"]


@dataclass(frozen=True)
class DatasetSplit:
    """A named set of images. Fitting code accepts only the calibration role."""

    role: SplitRole
    images: tuple[InspectionImage, ...]

    @cached_property
    def _scenes(self) -> dict[str, Scene | None]:
        return {image.image_id: image.scene for image in self.images}

    def scene(self, image_id: str) -> Scene:
        scene = self._scenes[image_id]
        if scene is None:
            raise ValueError(f"image {image_id} has no ground truth")
        return scene

    def require_calibration(self, what: str) -> None:
        if self.role != "calibration":
            raise ValueError(f"{what} may only be fitted on the calibration split, not {self.role}")
