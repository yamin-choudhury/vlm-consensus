"""Image quality gate: reject unusable captures before any model tokens are spent.

Metrics (all on Rec. 709 luminance):

* ``sharpness``: variance of the 4-neighbour Laplacian divided by the variance of the
  luminance. Dividing by the image's own contrast makes the blur measure insensitive to
  exposure gain, which would otherwise scale the raw Laplacian variance by gain squared.
* ``mean_luminance`` and ``clipped_fraction`` (pixels at or beyond the dark/bright clip
  levels) for exposure.
* ``glare_fraction``: fraction of the image covered by 4-connected regions of saturated
  pixels that are at least ``glare_min_component_px`` in size, so isolated bright pixels
  (noise, a small hotspot core) do not count.

Thresholds are fitted on the calibration split by a documented rule (``fit_quality_config``):
each image is labelled against a written capture specification using its known capture
parameters, and each threshold is the cut on its metric that maximises Youden's J
(true-positive rate minus false-positive rate) for the failure mode it guards.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from vlm_consensus.domain import CaptureParams, DatasetSplit, FloatImage

_LUMA = np.array([0.2126, 0.7152, 0.0722])


class CaptureSpec(BaseModel):
    """What counts as a usable capture, in terms of the known degradation parameters."""

    model_config = ConfigDict(frozen=True)

    max_blur_sigma_px: float = 1.5
    max_under_stops: float = 0.75
    max_over_stops: float = 0.6
    max_glare_area_fraction: float = 0.01

    def failures(self, capture: CaptureParams) -> frozenset[str]:
        found: set[str] = set()
        if capture.blur_sigma_px > self.max_blur_sigma_px:
            found.add("blur")
        if capture.exposure_gain < 2.0**-self.max_under_stops:
            found.add("underexposed")
        if capture.exposure_gain > 2.0**self.max_over_stops:
            found.add("overexposed")
        glare = capture.glare
        if glare is not None and glare.core_area_fraction > self.max_glare_area_fraction:
            found.add("glare")
        return frozenset(found)


class QualityConfig(BaseModel):
    """Gate thresholds (fitted) and measurement settings (fixed)."""

    model_config = ConfigDict(frozen=True)

    min_sharpness: float
    min_mean_luminance: float
    max_mean_luminance: float
    max_clipped_fraction: float
    max_glare_fraction: float
    glare_level: float = 0.97
    glare_min_component_px: int = 25
    clip_dark: float = 0.02
    clip_bright: float = 0.98


@dataclass(frozen=True, slots=True)
class QualityMetrics:
    sharpness: float
    mean_luminance: float
    clipped_fraction: float
    glare_fraction: float


@dataclass(frozen=True, slots=True)
class QualityVerdict:
    passed: bool
    reasons: tuple[str, ...]
    metrics: QualityMetrics


def luminance(pixels: FloatImage) -> NDArray[np.float64]:
    return np.asarray(np.asarray(pixels, dtype=np.float64) @ _LUMA, dtype=np.float64)


def component_sizes(mask: NDArray[np.bool_]) -> NDArray[np.int64]:
    """Sizes of the 4-connected components of a boolean mask (order unspecified).

    Vectorised label propagation: every pixel repeatedly takes the minimum label of its
    neighbours, with pointer jumping (label = label of label) to shorten long chains.
    Labels are flat pixel indices, so a converged label is the smallest index in the component.
    """
    if not mask.any():
        return np.zeros(0, dtype=np.int64)
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    mask = mask[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
    h, w = mask.shape
    sentinel = h * w
    labels = np.where(mask, np.arange(sentinel).reshape(h, w), sentinel)
    while True:
        nxt = labels.copy()
        np.minimum(nxt[1:], labels[:-1], out=nxt[1:])
        np.minimum(nxt[:-1], labels[1:], out=nxt[:-1])
        np.minimum(nxt[:, 1:], labels[:, :-1], out=nxt[:, 1:])
        np.minimum(nxt[:, :-1], labels[:, 1:], out=nxt[:, :-1])
        nxt = np.where(mask, nxt, sentinel)
        flat = nxt.ravel()
        inside = flat < sentinel
        flat[inside] = flat[flat[inside]]
        if np.array_equal(nxt, labels):
            break
        labels = nxt
    _, counts = np.unique(labels[mask], return_counts=True)
    return counts.astype(np.int64)


def measure(
    pixels: FloatImage,
    *,
    glare_level: float = 0.97,
    glare_min_component_px: int = 25,
    clip_dark: float = 0.02,
    clip_bright: float = 0.98,
) -> QualityMetrics:
    lum = luminance(pixels)
    lap = -4.0 * lum[1:-1, 1:-1] + lum[:-2, 1:-1] + lum[2:, 1:-1] + lum[1:-1, :-2] + lum[1:-1, 2:]
    contrast = float(lum.var())
    sharpness = float(lap.var()) / contrast if contrast > 1e-12 else 0.0
    clipped = float(np.mean((lum <= clip_dark) | (lum >= clip_bright)))
    sizes = component_sizes(lum >= glare_level)
    glare = float(sizes[sizes >= glare_min_component_px].sum()) / lum.size
    return QualityMetrics(
        sharpness=sharpness,
        mean_luminance=float(lum.mean()),
        clipped_fraction=clipped,
        glare_fraction=glare,
    )


def assess(pixels: FloatImage, config: QualityConfig) -> QualityVerdict:
    metrics = measure(
        pixels,
        glare_level=config.glare_level,
        glare_min_component_px=config.glare_min_component_px,
        clip_dark=config.clip_dark,
        clip_bright=config.clip_bright,
    )
    return verdict_from_metrics(metrics, config)


def verdict_from_metrics(metrics: QualityMetrics, config: QualityConfig) -> QualityVerdict:
    checks = (
        ("blur", metrics.sharpness < config.min_sharpness),
        ("underexposed", metrics.mean_luminance < config.min_mean_luminance),
        ("overexposed", metrics.mean_luminance > config.max_mean_luminance),
        ("clipped", metrics.clipped_fraction > config.max_clipped_fraction),
        ("glare", metrics.glare_fraction > config.max_glare_fraction),
    )
    reasons = tuple(name for name, failed in checks if failed)
    return QualityVerdict(passed=not reasons, reasons=reasons, metrics=metrics)


def youden_threshold(
    values: Sequence[float], positives: Sequence[bool], *, positive_below: bool
) -> float:
    """Cut on ``values`` that maximises TPR - FPR for flagging ``positives``.

    With ``positive_below`` an item is flagged when its value is strictly below the cut,
    otherwise when strictly above. Candidate cuts are midpoints between adjacent distinct
    values. Ties in J go to the most lenient cut (the one that flags fewest items).
    """
    v = np.asarray(values, dtype=np.float64)
    y = np.asarray(positives, dtype=bool)
    if v.shape != y.shape or v.size == 0:
        raise ValueError("values and positives must be non-empty and the same length")
    if y.all() or not y.any():
        raise ValueError("need at least one positive and one negative example")
    distinct = np.unique(v)
    candidates = (distinct[:-1] + distinct[1:]) / 2.0
    if candidates.size == 0:
        raise ValueError("all values are identical; no threshold separates them")
    flags = v[None, :] < candidates[:, None] if positive_below else v[None, :] > candidates[:, None]
    j = flags[:, y].mean(axis=1) - flags[:, ~y].mean(axis=1)
    best = np.flatnonzero(j == j.max())
    index = best[0] if positive_below else best[-1]
    return float(candidates[index])


def fit_quality_config(split: DatasetSplit, spec: CaptureSpec | None = None) -> QualityConfig:
    """Fit gate thresholds on a calibration split labelled by ``spec``."""
    split.require_calibration("quality thresholds")
    capture_spec = spec or CaptureSpec()
    template = QualityConfig(
        min_sharpness=0.0,
        min_mean_luminance=0.0,
        max_mean_luminance=1.0,
        max_clipped_fraction=1.0,
        max_glare_fraction=1.0,
    )
    metrics = [
        measure(
            image.pixels,
            glare_level=template.glare_level,
            glare_min_component_px=template.glare_min_component_px,
            clip_dark=template.clip_dark,
            clip_bright=template.clip_bright,
        )
        for image in split.images
    ]
    failures = [
        capture_spec.failures(split.scene(image.image_id).capture) for image in split.images
    ]

    def fit(values: list[float], modes: set[str], *, below: bool) -> float:
        return youden_threshold(values, [bool(f & modes) for f in failures], positive_below=below)

    return template.model_copy(
        update={
            "min_sharpness": fit([m.sharpness for m in metrics], {"blur"}, below=True),
            "min_mean_luminance": fit(
                [m.mean_luminance for m in metrics], {"underexposed"}, below=True
            ),
            "max_mean_luminance": fit(
                [m.mean_luminance for m in metrics], {"overexposed"}, below=False
            ),
            "max_clipped_fraction": fit(
                [m.clipped_fraction for m in metrics],
                {"underexposed", "overexposed"},
                below=False,
            ),
            "max_glare_fraction": fit([m.glare_fraction for m in metrics], {"glare"}, below=False),
        }
    )
