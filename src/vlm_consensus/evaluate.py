"""Evaluation harness: metrics, the ablation and the operating curve.

Definitions (all on the test split, matching at IoU >= 0.5 with the same class):

* auto-accept precision: matched / all detections routed AUTO_ACCEPT;
* auto-accept coverage: ground-truth defects matched by an AUTO_ACCEPT detection, over
  all ground-truth defects in the split (defects on RETAKE images count as not covered);
  kept coverage uses only the defects on images that were not sent for a retake;
* surfaced recall: defects matched by an AUTO_ACCEPT or HUMAN_REVIEW detection, i.e. what
  a reviewer who labels correctly would end up with;
* review rate: share of images a person must look at (any HUMAN_REVIEW detection, or a
  refusal); review items: HUMAN_REVIEW detections per image;
* cost and latency per image: from the test-split ``CostLedger``; latency is the critical
  path with same-provider calls in parallel, averaged over all images (RETAKE images cost 0);
* per-class precision and recall: all candidate detections after the ensemble, before
  routing, on images that passed the gate.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from vlm_consensus.cascade import CascadeConfig, VerifierCascade
from vlm_consensus.domain import DEFECT_CLASSES, DatasetSplit, DefectClass
from vlm_consensus.matching import match_predictions
from vlm_consensus.pipeline import InspectionPipeline, PipelineConfig, ScoredImage
from vlm_consensus.providers.base import CostLedger
from vlm_consensus.providers.simulated import (
    CHEAP_VERIFIER,
    STRONG_VERIFIER,
    SimulatedVerifier,
    SimulatedVLM,
    SimulatedVLMConfig,
)
from vlm_consensus.quality import QualityConfig
from vlm_consensus.routing import (
    Route,
    RoutedImage,
    RoutingFitConfig,
    RoutingThresholds,
    fit_routing,
    route_image,
)


def _ratio(num: float, den: float) -> float | None:
    return num / den if den else None


@dataclass(frozen=True, slots=True)
class ClassMetrics:
    n_truth: int
    n_candidates: int
    precision: float | None
    recall: float | None
    n_auto: int
    auto_precision: float | None


@dataclass(frozen=True, slots=True)
class CascadeSummary:
    n_verified: int
    n_escalated: int
    spend_usd: float
    always_strong_usd: float

    @property
    def escalation_rate(self) -> float | None:
        return _ratio(self.n_escalated, self.n_verified)

    @property
    def saving(self) -> float | None:
        """Fraction of the always-strong verifier spend that the cascade avoids."""
        ratio = _ratio(self.spend_usd, self.always_strong_usd)
        return None if ratio is None else 1.0 - ratio


@dataclass(frozen=True, slots=True)
class EvalResult:
    name: str
    n_images: int
    n_truth: int
    n_auto: int
    auto_precision: float | None
    auto_coverage: float | None
    kept_coverage: float | None
    surfaced_recall: float | None
    review_rate: float
    review_items_per_image: float
    retake_rate: float
    cost_per_image: float
    latency_per_image: float
    per_class: dict[DefectClass, ClassMetrics]
    cascade: CascadeSummary | None


def _cascade_summary(
    routed: Sequence[RoutedImage], ledger: CostLedger, cheap: str, strong: str
) -> CascadeSummary:
    verified = [d.detection for image in routed for d in image.detections]
    strong_calls = ledger.calls(strong)
    strong_spend = ledger.total_cost(strong)
    mean_strong = strong_spend / strong_calls if strong_calls else 0.0
    return CascadeSummary(
        n_verified=len(verified),
        n_escalated=sum(d.escalated for d in verified),
        spend_usd=ledger.total_cost(cheap) + strong_spend,
        always_strong_usd=mean_strong * len(verified),
    )


def evaluate(
    name: str,
    split: DatasetSplit,
    routed: Sequence[RoutedImage],
    ledger: CostLedger,
    *,
    cascade_providers: tuple[str, str] | None = None,
) -> EvalResult:
    n_images = len(routed)
    if n_images == 0:
        raise ValueError("nothing to evaluate")
    n_truth = n_truth_kept = 0
    n_auto = auto_tp = covered = surfaced = review_items = 0
    cls_truth = dict.fromkeys(DEFECT_CLASSES, 0)
    cls_cand = dict.fromkeys(DEFECT_CLASSES, 0)
    cls_tp = dict.fromkeys(DEFECT_CLASSES, 0)
    cls_auto = dict.fromkeys(DEFECT_CLASSES, 0)
    cls_auto_tp = dict.fromkeys(DEFECT_CLASSES, 0)
    for image in routed:
        truths = split.scene(image.image_id).defects
        n_truth += len(truths)
        if image.route is not Route.RETAKE:
            n_truth_kept += len(truths)
        for t in truths:
            cls_truth[t.label] += 1
        dets = image.detections
        matches = match_predictions(
            [(r.detection.box, r.detection.label, r.detection.score) for r in dets], truths
        )
        for r, m in zip(dets, matches, strict=True):
            label = r.detection.label
            cls_cand[label] += 1
            cls_tp[label] += m is not None
            if r.route is Route.AUTO_ACCEPT:
                n_auto += 1
                cls_auto[label] += 1
                auto_tp += m is not None
                cls_auto_tp[label] += m is not None
                covered += m is not None
            if r.route is Route.HUMAN_REVIEW:
                review_items += 1
            if m is not None and r.route in (Route.AUTO_ACCEPT, Route.HUMAN_REVIEW):
                surfaced += 1
    per_class = {
        c: ClassMetrics(
            n_truth=cls_truth[c],
            n_candidates=cls_cand[c],
            precision=_ratio(cls_tp[c], cls_cand[c]),
            recall=_ratio(cls_tp[c], cls_truth[c]),
            n_auto=cls_auto[c],
            auto_precision=_ratio(cls_auto_tp[c], cls_auto[c]),
        )
        for c in DEFECT_CLASSES
    }
    latencies = ledger.critical_path_latency()
    cascade = None
    if cascade_providers is not None:
        cascade = _cascade_summary(routed, ledger, *cascade_providers)
    return EvalResult(
        name=name,
        n_images=n_images,
        n_truth=n_truth,
        n_auto=n_auto,
        auto_precision=_ratio(auto_tp, n_auto),
        auto_coverage=_ratio(covered, n_truth),
        kept_coverage=_ratio(covered, n_truth_kept),
        surfaced_recall=_ratio(surfaced, n_truth),
        review_rate=sum(i.route is Route.HUMAN_REVIEW for i in routed) / n_images,
        review_items_per_image=review_items / n_images,
        retake_rate=sum(i.route is Route.RETAKE for i in routed) / n_images,
        cost_per_image=ledger.total_cost() / n_images,
        latency_per_image=sum(latencies.get(i.image_id, 0.0) for i in routed) / n_images,
        per_class=per_class,
        cascade=cascade,
    )


@dataclass(frozen=True)
class ConfigRun:
    config: PipelineConfig
    thresholds: RoutingThresholds
    calibration_scored: tuple[ScoredImage, ...]
    test_scored: tuple[ScoredImage, ...]
    test_ledger: CostLedger
    result: EvalResult


def simulated_pipeline(
    config: PipelineConfig,
    ledger: CostLedger,
    quality_config: QualityConfig | None,
    vlm_config: SimulatedVLMConfig | None = None,
    cascade_config: CascadeConfig | None = None,
) -> InspectionPipeline:
    """A pipeline wired to the SIMULATED detector and verifiers, all recording to ``ledger``."""
    cascade = VerifierCascade(
        SimulatedVerifier(ledger, CHEAP_VERIFIER),
        SimulatedVerifier(ledger, STRONG_VERIFIER),
        cascade_config,
    )
    return InspectionPipeline(
        config,
        SimulatedVLM(ledger, vlm_config),
        cascade=cascade,
        quality_config=quality_config,
    )


def run_config(
    config: PipelineConfig,
    calibration: DatasetSplit,
    test: DatasetSplit,
    quality_config: QualityConfig | None,
    fit_config: RoutingFitConfig | None = None,
    vlm_config: SimulatedVLMConfig | None = None,
) -> ConfigRun:
    """Score both splits, fit thresholds on calibration only, evaluate on test."""
    cal_pipeline = simulated_pipeline(config, CostLedger(), quality_config, vlm_config)
    cal_scored = tuple(cal_pipeline.score_images(calibration.images))
    thresholds = fit_routing(calibration, cal_scored, fit_config)
    test_ledger = CostLedger()
    test_scored = tuple(
        simulated_pipeline(config, test_ledger, quality_config, vlm_config).score_images(
            test.images
        )
    )
    routed = [route_image(s, thresholds) for s in test_scored]
    names = (CHEAP_VERIFIER.name, STRONG_VERIFIER.name) if config.use_cascade else None
    result = evaluate(config.name, test, routed, test_ledger, cascade_providers=names)
    return ConfigRun(config, thresholds, cal_scored, test_scored, test_ledger, result)


def ablation_configs(n_runs: int = 5) -> list[PipelineConfig]:
    return [
        PipelineConfig(name="single run", n_runs=1),
        PipelineConfig(name=f"ensemble x{n_runs}", n_runs=n_runs),
        PipelineConfig(name="  + verifier cascade", n_runs=n_runs, use_cascade=True),
        PipelineConfig(
            name="  + quality gate", n_runs=n_runs, use_cascade=True, use_quality_gate=True
        ),
    ]


def operating_curve(
    run: ConfigRun,
    calibration: DatasetSplit,
    test: DatasetSplit,
    targets: Sequence[float],
    fit_config: RoutingFitConfig | None = None,
) -> list[tuple[float, EvalResult]]:
    """Refit thresholds on calibration for each target; reuse the scored test set."""
    base = fit_config or RoutingFitConfig()
    points = []
    for target in targets:
        cfg = base.model_copy(update={"target_precision": target})
        thresholds = fit_routing(calibration, run.calibration_scored, cfg)
        routed = [route_image(s, thresholds) for s in run.test_scored]
        points.append((target, evaluate(f"target {target}", test, routed, run.test_ledger)))
    return points
