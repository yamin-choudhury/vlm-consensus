"""SIMULATED detector and verifiers. They read ground truth; they are not vision models.

``SimulatedVLM`` exists so the pipeline's mechanics (gate, ensemble, cascade, calibration,
routing, accounting) can be measured offline against a model whose error rates are known
and adjustable. It looks at the scene's ground truth and injects seeded errors:

* misses, whose probability rises with blur and exposure error, and which are near certain
  for defects under glare; misses are drawn through a Gaussian copula with a per-defect
  shared factor, so ``error_correlation`` controls how often runs miss the same defect;
* false positives of two kinds: random ones drawn afresh in every run (more of them on
  degraded captures), and systematic ones tied to the image (a "distractor" that recurs
  in most runs at the same place, and a false hotspot on specular glare). Systematic errors
  are correlated across runs, so voting cannot remove them;
* box jitter proportional to box size (larger under blur, with occasional sloppy boxes);
* class confusion;
* per-run variation: every random draw for a run is seeded by (seed, image id, run index).

Token counts, latency and prices are also simulated, from ``SIMULATED_PRICES_PER_MTOK`` and
the per-call token model in each config. Nothing here estimates any real model's accuracy.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np
from pydantic import BaseModel, ConfigDict

from vlm_consensus.domain import (
    DEFECT_CLASSES,
    Box,
    DefectClass,
    Detection,
    InspectionImage,
    Scene,
    iou,
)
from vlm_consensus.providers.base import CallRecord, CostLedger, VerifierVerdict, cost_usd

SIMULATED_PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "sim-detector": (4.0, 20.0),
    "sim-verifier-cheap": (0.8, 4.0),
    "sim-verifier-strong": (4.0, 20.0),
}
"""Simulated (input, output) USD per million tokens. The detector and strong verifier use
the same rate as the Claude adapter's default model so cost columns are in a plausible
range; the cheap verifier is a fifth of that."""

_TYPICAL_SIZE: dict[DefectClass, tuple[float, float]] = {
    DefectClass.CRACK: (0.02, 0.10),
    DefectClass.HOTSPOT: (0.05, 0.12),
    DefectClass.SOILING: (0.10, 0.24),
}


def stable_rng(*parts: object) -> np.random.Generator:
    """A generator seeded from a stable hash of ``parts`` (independent of PYTHONHASHSEED)."""
    digest = hashlib.blake2b(repr(parts).encode(), digest_size=16).digest()
    words = [int.from_bytes(digest[i : i + 4], "little") for i in range(0, 16, 4)]
    return np.random.default_rng(np.random.SeedSequence(words))


def image_tokens(height: int, width: int) -> int:
    """Simulated image token count: the common width x height / 750 approximation."""
    return math.ceil(height * width / 750)


def _normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _require_scene(image: InspectionImage) -> Scene:
    if image.scene is None:
        raise ValueError(
            f"simulated providers need synthetic ground truth; image {image.image_id} has none"
        )
    return image.scene


class SimulatedVLMConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str = "sim-detector"
    seed: int = 0
    base_miss_rate: dict[DefectClass, float] = {
        DefectClass.CRACK: 0.12,
        DefectClass.HOTSPOT: 0.05,
        DefectClass.SOILING: 0.08,
    }
    blur_miss_per_px: dict[DefectClass, float] = {
        DefectClass.CRACK: 0.30,
        DefectClass.HOTSPOT: 0.08,
        DefectClass.SOILING: 0.12,
    }
    blur_free_px: float = 0.5
    exposure_miss_per_stop: float = 0.35
    exposure_free_stops: float = 0.3
    glare_occlusion_miss_rate: float = 0.85
    max_miss_rate: float = 0.95
    error_correlation: float = 0.4
    false_positives_per_run: float = 0.3
    false_positives_per_blur_px: float = 0.25
    false_positives_per_stop: float = 0.3
    glare_false_positive_rate: float = 0.7
    persistent_false_positives_per_image: float = 0.5
    persistent_false_positive_recurrence: float = 0.6
    jitter_relative_sd: float = 0.06
    jitter_blur_factor: float = 0.3
    sloppy_box_rate: float = 0.08
    sloppy_box_factor: float = 4.0
    class_confusion_rate: float = 0.06
    true_positive_confidence: tuple[float, float] = (6.0, 2.5)
    false_positive_confidence: tuple[float, float] = (3.0, 3.5)
    glare_confidence: tuple[float, float] = (5.0, 3.0)
    persistent_confidence: tuple[float, float] = (4.5, 3.0)
    prompt_tokens: int = 180
    output_tokens_base: int = 25
    output_tokens_per_detection: int = 40
    latency_base_s: float = 1.2
    latency_per_output_token_s: float = 0.015
    latency_jitter_s: float = 0.4


class SimulatedVLM:
    """SIMULATED detector. See the module docstring for the error model."""

    def __init__(self, ledger: CostLedger, config: SimulatedVLMConfig | None = None) -> None:
        self.config = config or SimulatedVLMConfig()
        self.name = self.config.name
        self._ledger = ledger
        self._prices = SIMULATED_PRICES_PER_MTOK[self.name]

    def miss_probability(self, scene: Scene, defect_index: int) -> float:
        cfg = self.config
        capture = scene.capture
        defect = scene.defects[defect_index]
        p = cfg.base_miss_rate[defect.label]
        p += cfg.blur_miss_per_px[defect.label] * max(0.0, capture.blur_sigma_px - cfg.blur_free_px)
        p += cfg.exposure_miss_per_stop * max(0.0, capture.exposure_stops - cfg.exposure_free_stops)
        if capture.glare is not None and capture.glare.covers(*defect.box.centre):
            p = max(p, cfg.glare_occlusion_miss_rate)
        return min(p, cfg.max_miss_rate)

    def _jitter(self, box: Box, blur: float, rng: np.random.Generator) -> Box:
        cfg = self.config
        scale = cfg.jitter_relative_sd * (1.0 + cfg.jitter_blur_factor * blur)
        if rng.random() < cfg.sloppy_box_rate:
            scale *= cfg.sloppy_box_factor
        dx = rng.normal(0.0, scale * box.width + 0.002, size=2)
        dy = rng.normal(0.0, scale * box.height + 0.002, size=2)
        return Box.clipped(
            box.x_min + dx[0], box.y_min + dy[0], box.x_max + dx[1], box.y_max + dy[1]
        )

    def _false_positive(self, rng: np.random.Generator) -> Detection:
        label = DEFECT_CLASSES[int(rng.integers(len(DEFECT_CLASSES)))]
        lo, hi = _TYPICAL_SIZE[label]
        w, h = (float(v) for v in rng.uniform(lo, hi, size=2))
        x = float(rng.uniform(0.05, 0.95 - w))
        y = float(rng.uniform(0.05, 0.95 - h))
        conf = float(rng.beta(*self.config.false_positive_confidence))
        return Detection(box=Box(x, y, x + w, y + h), label=label, confidence=conf)

    def detect(self, image: InspectionImage, *, run_index: int) -> list[Detection]:
        cfg = self.config
        scene = _require_scene(image)
        capture = scene.capture
        run_rng = stable_rng(cfg.seed, self.name, image.image_id, run_index)
        detections: list[Detection] = []
        rho = cfg.error_correlation
        for k, defect in enumerate(scene.defects):
            shared = float(stable_rng(cfg.seed, self.name, image.image_id, "defect", k).normal())
            own = float(run_rng.normal())
            z = math.sqrt(rho) * shared + math.sqrt(1.0 - rho) * own
            if _normal_cdf(z) < self.miss_probability(scene, k):
                continue
            label = defect.label
            if run_rng.random() < cfg.class_confusion_rate:
                others = [c for c in DEFECT_CLASSES if c != label]
                label = others[int(run_rng.integers(len(others)))]
            box = self._jitter(defect.box, capture.blur_sigma_px, run_rng)
            conf = float(run_rng.beta(*cfg.true_positive_confidence))
            detections.append(Detection(box=box, label=label, confidence=conf))
        rate = (
            cfg.false_positives_per_run
            + cfg.false_positives_per_blur_px * max(0.0, capture.blur_sigma_px - cfg.blur_free_px)
            + cfg.false_positives_per_stop
            * max(0.0, capture.exposure_stops - cfg.exposure_free_stops)
        )
        detections.extend(self._false_positive(run_rng) for _ in range(int(run_rng.poisson(rate))))
        image_rng = stable_rng(cfg.seed, self.name, image.image_id, "distractors")
        for _ in range(int(image_rng.poisson(cfg.persistent_false_positives_per_image))):
            distractor = self._false_positive(image_rng)
            if run_rng.random() < cfg.persistent_false_positive_recurrence:
                box = self._jitter(distractor.box, capture.blur_sigma_px, run_rng)
                conf = float(run_rng.beta(*cfg.persistent_confidence))
                detections.append(Detection(box=box, label=distractor.label, confidence=conf))
        glare = capture.glare
        if glare is not None and run_rng.random() < cfg.glare_false_positive_rate:
            core = Box.clipped(
                glare.cx - 0.8 * glare.rx,
                glare.cy - 0.8 * glare.ry,
                glare.cx + 0.8 * glare.rx,
                glare.cy + 0.8 * glare.ry,
            )
            conf = float(run_rng.beta(*cfg.glare_confidence))
            box = self._jitter(core, capture.blur_sigma_px, run_rng)
            detections.append(Detection(box=box, label=DefectClass.HOTSPOT, confidence=conf))
        self._record(image, len(detections), run_rng)
        return detections

    def _record(self, image: InspectionImage, n_detections: int, rng: np.random.Generator) -> None:
        cfg = self.config
        height, width = image.pixels.shape[:2]
        tokens_in = image_tokens(height, width) + cfg.prompt_tokens
        tokens_out = cfg.output_tokens_base + cfg.output_tokens_per_detection * n_detections
        latency = (
            cfg.latency_base_s
            + cfg.latency_per_output_token_s * tokens_out
            + float(rng.uniform(0.0, cfg.latency_jitter_s))
        )
        self._ledger.record(
            CallRecord(
                provider=self.name,
                latency_s=latency,
                input_tokens=tokens_in,
                output_tokens=tokens_out,
                cost_usd=cost_usd(tokens_in, tokens_out, self._prices),
                image_id=image.image_id,
            )
        )


class SimulatedVerifierConfig(BaseModel):
    """A SIMULATED verifier: confidence = sigmoid(signal + noise).

    The signal is +separation when the detection matches a ground-truth defect of the same
    class at IoU >= 0.5, 0 when it overlaps one at IoU >= 0.25, and -separation otherwise.
    Noise is Gaussian with ``noise_sd`` scaled up by blur and exposure error.
    """

    model_config = ConfigDict(frozen=True)

    name: str
    separation: float
    noise_sd: float
    blur_noise_per_px: float
    exposure_noise_per_stop: float
    prompt_tokens: int
    output_tokens: int
    latency_base_s: float
    latency_per_output_token_s: float
    seed: int = 0


CHEAP_VERIFIER = SimulatedVerifierConfig(
    name="sim-verifier-cheap",
    separation=1.5,
    noise_sd=1.4,
    blur_noise_per_px=0.3,
    exposure_noise_per_stop=0.3,
    prompt_tokens=120,
    output_tokens=20,
    latency_base_s=0.3,
    latency_per_output_token_s=0.005,
)
STRONG_VERIFIER = SimulatedVerifierConfig(
    name="sim-verifier-strong",
    separation=2.0,
    noise_sd=1.0,
    blur_noise_per_px=0.2,
    exposure_noise_per_stop=0.2,
    prompt_tokens=400,
    output_tokens=250,
    latency_base_s=2.5,
    latency_per_output_token_s=0.012,
)


class SimulatedVerifier:
    """SIMULATED verifier. See ``SimulatedVerifierConfig`` for the error model."""

    def __init__(self, ledger: CostLedger, config: SimulatedVerifierConfig) -> None:
        self.config = config
        self.name = config.name
        self._ledger = ledger
        self._prices = SIMULATED_PRICES_PER_MTOK[self.name]

    def verify(self, image: InspectionImage, detection: Detection) -> VerifierVerdict:
        cfg = self.config
        scene = _require_scene(image)
        overlap = max(
            (iou(detection.box, d.box) for d in scene.defects if d.label == detection.label),
            default=0.0,
        )
        if overlap >= 0.5:
            signal = cfg.separation
        elif overlap >= 0.25:
            signal = 0.0
        else:
            signal = -cfg.separation
        key = tuple(round(c, 6) for c in detection.box.as_tuple())
        rng = stable_rng(cfg.seed, self.name, image.image_id, detection.label.value, key)
        capture = scene.capture
        sd = cfg.noise_sd * (
            1.0
            + cfg.blur_noise_per_px * capture.blur_sigma_px
            + cfg.exposure_noise_per_stop * capture.exposure_stops
        )
        logit = signal + sd * float(rng.normal())
        confidence = 1.0 / (1.0 + math.exp(-logit))
        height, width = image.pixels.shape[:2]
        tokens_in = image_tokens(height, width) + cfg.prompt_tokens
        self._ledger.record(
            CallRecord(
                provider=self.name,
                latency_s=cfg.latency_base_s + cfg.latency_per_output_token_s * cfg.output_tokens,
                input_tokens=tokens_in,
                output_tokens=cfg.output_tokens,
                cost_usd=cost_usd(tokens_in, cfg.output_tokens, self._prices),
                image_id=image.image_id,
            )
        )
        return VerifierVerdict(confidence=confidence)
