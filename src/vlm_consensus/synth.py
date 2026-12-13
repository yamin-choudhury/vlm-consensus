"""Procedural solar-panel scenes with exact ground truth (NumPy only).

Each scene is a panel of cells separated by thin backsheet gaps, with busbars on every cell,
inside an aluminium frame. Up to three non-overlapping defects are painted onto the scene
radiance, then capture degradations are applied with known parameters:

    radiance (+ glare) -> exposure gain -> Gaussian blur -> sensor noise -> clip to [0, 1]

Ground-truth boxes are defined by the painted primitive, not measured from pixels:

* crack:   bounding box of the polyline vertices, padded by 1.5 px;
* hotspot: centre +/- 2 sigma of the Gaussian blob;
* soiling: bounding box of the ellipse that supports the patch.

Everything is driven by ``numpy.random.Generator`` instances derived from a seed, the split
role and the image index, so a split is reproducible bit for bit on a given platform.
"""

from __future__ import annotations

import functools
import itertools
import math
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from vlm_consensus.domain import (
    DEFECT_CLASSES,
    Box,
    CaptureParams,
    DatasetSplit,
    DefectClass,
    FloatImage,
    Glare,
    GroundTruthDefect,
    InspectionImage,
    Scene,
    SplitRole,
)

FRAME = (0.74, 0.75, 0.77)
BACKSHEET = (0.86, 0.87, 0.89)
CELL = (0.10, 0.16, 0.34)
BUSBAR = (0.55, 0.57, 0.60)
CRACK_COLOUR = (0.80, 0.82, 0.86)
HOTSPOT_COLOUR = (1.00, 0.72, 0.30)
SOILING_COLOUR = (0.22, 0.18, 0.12)
_ROLE_CODE: dict[SplitRole, int] = {"calibration": 1, "test": 2}

Painter = Callable[[FloatImage], None]


class SynthConfig(BaseModel):
    """Scene and degradation sampling parameters. Probabilities are per image."""

    model_config = ConfigDict(frozen=True)

    size: int = 256
    rows: int = 4
    cols: int = 6
    frame_px: int = 8
    defect_count_probs: tuple[float, ...] = (0.2, 0.35, 0.3, 0.15)
    p_blur: float = 0.12
    blur_sigma_range: tuple[float, float] = (0.4, 3.5)
    p_exposure: float = 0.12
    exposure_stops_range: tuple[float, float] = (-1.8, 1.4)
    p_glare: float = 0.1
    glare_radius_range: tuple[float, float] = (0.03, 0.12)
    glare_strength_range: tuple[float, float] = (0.9, 1.6)
    noise_sigma: float = 0.004


@functools.cache
def _grid(size: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Normalised pixel-centre coordinates (x, y), each of shape (size, size); read-only."""
    centres = (np.arange(size, dtype=np.float64) + 0.5) / size
    xs, ys = np.meshgrid(centres, centres)
    xs.flags.writeable = False
    ys.flags.writeable = False
    return xs, ys


def _window(
    size: int, x0: float, y0: float, x1: float, y1: float
) -> tuple[slice, slice, NDArray[np.float64], NDArray[np.float64]]:
    """Pixel slices covering the normalised rectangle, with the grid coordinates inside it."""
    cols = slice(max(0, math.floor(x0 * size)), min(size, math.ceil(x1 * size)))
    rows = slice(max(0, math.floor(y0 * size)), min(size, math.ceil(y1 * size)))
    xs, ys = _grid(size)
    return rows, cols, xs[rows, cols], ys[rows, cols]


def render_panel(rng: np.random.Generator, config: SynthConfig) -> FloatImage:
    """The defect-free panel radiance."""
    s, f = config.size, config.frame_px
    image = np.empty((s, s, 3), dtype=np.float32)
    image[:] = FRAME
    image[f : s - f, f : s - f] = BACKSHEET
    x_edges = np.rint(np.linspace(f, s - f, config.cols + 1)).astype(int)
    y_edges = np.rint(np.linspace(f, s - f, config.rows + 1)).astype(int)
    for r in range(config.rows):
        y0, y1 = int(y_edges[r]) + 1, int(y_edges[r + 1]) - 1
        for c in range(config.cols):
            x0, x1 = int(x_edges[c]) + 1, int(x_edges[c + 1]) - 1
            tint = np.asarray(CELL) + rng.normal(0.0, 0.012, size=3)
            image[y0:y1, x0:x1] = np.clip(tint, 0.0, 1.0)
            for k in (1, 2, 3):
                bx = x0 + round(k * (x1 - x0) / 4)
                image[y0:y1, bx - 1 : bx + 1] = BUSBAR
    return image


def _interior(config: SynthConfig) -> tuple[float, float]:
    margin = (config.frame_px + 4) / config.size
    return margin, 1.0 - margin


def _propose_hotspot(rng: np.random.Generator, config: SynthConfig) -> tuple[Box, Painter]:
    lo, hi = _interior(config)
    sigma = float(rng.uniform(0.012, 0.03))
    cx, cy = (float(v) for v in rng.uniform(lo + 2 * sigma, hi - 2 * sigma, size=2))
    amplitude = float(rng.uniform(0.45, 0.65))

    def paint(image: FloatImage) -> None:
        reach = 4 * sigma
        rows, cols, xs, ys = _window(config.size, cx - reach, cy - reach, cx + reach, cy + reach)
        blob = np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sigma**2))
        image[rows, cols] += (amplitude * blob[:, :, None] * np.asarray(HOTSPOT_COLOUR)).astype(
            np.float32
        )

    box = Box.clipped(cx - 2 * sigma, cy - 2 * sigma, cx + 2 * sigma, cy + 2 * sigma)
    return box, paint


def _propose_soiling(rng: np.random.Generator, config: SynthConfig) -> tuple[Box, Painter]:
    lo, hi = _interior(config)
    rx, ry = (float(v) for v in rng.uniform(0.05, 0.12, size=2))
    cx = float(rng.uniform(lo + rx, hi - rx))
    cy = float(rng.uniform(lo + ry, hi - ry))
    freq = rng.uniform(2.0, 5.0, size=2)
    phase = float(rng.uniform(0.0, 2 * math.pi))
    opacity = float(rng.uniform(0.6, 0.85))

    def paint(image: FloatImage) -> None:
        rows, cols, xs, ys = _window(config.size, cx - rx, cy - ry, cx + rx, cy + ry)
        r2 = ((xs - cx) / rx) ** 2 + ((ys - cy) / ry) ** 2
        support = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
        texture = 0.65 + 0.35 * (
            0.5 + 0.5 * np.sin(2 * math.pi * (freq[0] * xs + freq[1] * ys) + phase)
        )
        weight = (opacity * support * texture)[:, :, None]
        patch = image[rows, cols]
        image[rows, cols] = (patch * (1.0 - weight) + np.asarray(SOILING_COLOUR) * weight).astype(
            np.float32
        )

    return Box.clipped(cx - rx, cy - ry, cx + rx, cy + ry), paint


def _propose_crack(rng: np.random.Generator, config: SynthConfig) -> tuple[Box, Painter]:
    lo, hi = _interior(config)
    vertices = [rng.uniform(lo + 0.05, hi - 0.05, size=2)]
    angle = float(rng.uniform(0.0, 2 * math.pi))
    for _ in range(int(rng.integers(2, 5))):
        angle += float(rng.uniform(-1.0, 1.0))
        step = float(rng.uniform(0.03, 0.08))
        nxt = vertices[-1] + step * np.array([math.cos(angle), math.sin(angle)])
        vertices.append(np.clip(nxt, lo, hi))
    points = np.asarray(vertices)
    pad = 1.5 / config.size
    box = Box.clipped(
        float(points[:, 0].min()) - pad,
        float(points[:, 1].min()) - pad,
        float(points[:, 0].max()) + pad,
        float(points[:, 1].max()) + pad,
    )

    def paint(image: FloatImage) -> None:
        s = config.size
        pixels: set[tuple[int, int]] = set()
        for a, b in itertools.pairwise(points):
            n = max(2, int(np.linalg.norm(b - a) * s / 0.3))
            for t in np.linspace(0.0, 1.0, n):
                x, y = a + t * (b - a)
                pixels.add((min(s - 1, int(y * s)), min(s - 1, int(x * s))))
        rows, cols = np.array(sorted(pixels)).T
        image[rows, cols] = image[rows, cols] * 0.1 + np.asarray(CRACK_COLOUR, np.float32) * 0.9

    return box, paint


_PROPOSERS: dict[DefectClass, Callable[[np.random.Generator, SynthConfig], tuple[Box, Painter]]] = {
    DefectClass.CRACK: _propose_crack,
    DefectClass.HOTSPOT: _propose_hotspot,
    DefectClass.SOILING: _propose_soiling,
}


def _separated(a: Box, b: Box, margin: float) -> bool:
    return (
        a.x_max + margin <= b.x_min
        or b.x_max + margin <= a.x_min
        or a.y_max + margin <= b.y_min
        or b.y_max + margin <= a.y_min
    )


def gaussian_blur(image: FloatImage, sigma: float) -> FloatImage:
    """Separable Gaussian blur with reflected borders; sigma in pixels."""
    if sigma <= 0.0:
        return image.copy()
    radius = max(1, math.ceil(3.0 * sigma))
    taps = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-(taps**2) / (2.0 * sigma**2))
    kernel /= kernel.sum()
    out = image.astype(np.float64)
    height, width = out.shape[:2]
    padded = np.pad(out, ((radius, radius), (0, 0), (0, 0)), mode="reflect")
    out = sum(w * padded[i : i + height] for i, w in enumerate(kernel))
    padded = np.pad(out, ((0, 0), (radius, radius), (0, 0)), mode="reflect")
    out = sum(w * padded[:, i : i + width] for i, w in enumerate(kernel))
    return np.asarray(out, dtype=np.float32)


def apply_capture(
    radiance: FloatImage, capture: CaptureParams, rng: np.random.Generator
) -> FloatImage:
    """Apply glare, exposure, blur and noise with exactly the given parameters."""
    image = radiance.astype(np.float32)
    if capture.glare is not None:
        g = capture.glare
        xs, ys = _grid(image.shape[0])
        r = np.sqrt(((xs - g.cx) / g.rx) ** 2 + ((ys - g.cy) / g.ry) ** 2)
        t = np.clip((r - 1.0) / 0.6, 0.0, 1.0)
        falloff = 1.0 - t * t * (3.0 - 2.0 * t)
        image = image + (g.strength * falloff)[:, :, None].astype(np.float32)
    image = image * np.float32(capture.exposure_gain)
    image = gaussian_blur(image, capture.blur_sigma_px)
    noise = rng.standard_normal(image.shape, dtype=np.float32) * np.float32(capture.noise_sigma)
    image = image + noise
    return np.clip(image, 0.0, 1.0).astype(np.float32)


def sample_capture(rng: np.random.Generator, config: SynthConfig) -> CaptureParams:
    blur = float(rng.uniform(*config.blur_sigma_range)) if rng.random() < config.p_blur else 0.0
    gain = 1.0
    if rng.random() < config.p_exposure:
        gain = float(2.0 ** rng.uniform(*config.exposure_stops_range))
    glare = None
    if rng.random() < config.p_glare:
        lo, hi = _interior(config)
        glare = Glare(
            cx=float(rng.uniform(lo, hi)),
            cy=float(rng.uniform(lo, hi)),
            rx=float(rng.uniform(*config.glare_radius_range)),
            ry=float(rng.uniform(*config.glare_radius_range)),
            strength=float(rng.uniform(*config.glare_strength_range)),
        )
    return CaptureParams(
        blur_sigma_px=blur, exposure_gain=gain, glare=glare, noise_sigma=config.noise_sigma
    )


def generate_scene(
    rng: np.random.Generator, config: SynthConfig | None = None
) -> tuple[FloatImage, Scene]:
    """One captured image and its ground truth."""
    cfg = config or SynthConfig()
    radiance = render_panel(rng, cfg)
    defects: list[GroundTruthDefect] = []
    n_defects = int(rng.choice(len(cfg.defect_count_probs), p=cfg.defect_count_probs))
    for _ in range(n_defects):
        label = DEFECT_CLASSES[int(rng.integers(len(DEFECT_CLASSES)))]
        for _attempt in range(50):
            box, paint = _PROPOSERS[label](rng, cfg)
            if all(_separated(box, d.box, 0.02) for d in defects):
                paint(radiance)
                defects.append(GroundTruthDefect(box=box, label=label))
                break
    capture = sample_capture(rng, cfg)
    pixels = apply_capture(np.clip(radiance, 0.0, None), capture, rng)
    return pixels, Scene(defects=tuple(defects), capture=capture)


def scene_rng(seed: int, role: SplitRole, index: int) -> np.random.Generator:
    """Independent generator per (seed, split role, image index)."""
    return np.random.default_rng(np.random.SeedSequence([seed, _ROLE_CODE[role], index]))


def generate_split(
    role: SplitRole, n_images: int, seed: int, config: SynthConfig | None = None
) -> DatasetSplit:
    images = []
    for index in range(n_images):
        pixels, scene = generate_scene(scene_rng(seed, role, index), config)
        images.append(InspectionImage(image_id=f"{role}-{index:04d}", pixels=pixels, scene=scene))
    return DatasetSplit(role=role, images=tuple(images))
