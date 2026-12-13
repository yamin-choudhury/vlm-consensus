"""The deterministic demo: data, gate fit, ablation, per-class table, cascade, curve."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from vlm_consensus.domain import DEFECT_CLASSES, DatasetSplit
from vlm_consensus.evaluate import (
    ConfigRun,
    EvalResult,
    ablation_configs,
    operating_curve,
    run_config,
)
from vlm_consensus.quality import CaptureSpec, QualityConfig, fit_quality_config
from vlm_consensus.routing import RoutingFitConfig
from vlm_consensus.synth import generate_split


@dataclass(frozen=True)
class DemoSettings:
    seed: int = 7
    n_calibration: int = 250
    n_test: int = 250
    target_precision: float = 0.95
    n_runs: int = 5
    curve_targets: tuple[float, ...] = (0.80, 0.90, 0.95, 0.98)


def _f(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    widths = [max(len(r[i]) for r in [header, *rows]) for i in range(len(header))]
    lines = []
    for row in [header, *rows]:
        cells = [row[0].ljust(widths[0])] + [
            c.rjust(w) for c, w in zip(row[1:], widths[1:], strict=True)
        ]
        lines.append("  ".join(cells).rstrip())
    return lines


def _gate_section(test: DatasetSplit, quality: QualityConfig, gated: ConfigRun) -> list[str]:
    spec = CaptureSpec()
    out_of_spec = {i.image_id for i in test.images if spec.failures(test.scene(i.image_id).capture)}
    retakes = {s.image_id for s in gated.test_scored if s.retake}
    n_in_spec = len(test.images) - len(out_of_spec)
    return [
        "Quality gate (thresholds fitted on calibration: Youden's J per metric vs capture spec)",
        f"  sharpness >= {quality.min_sharpness:.3f}   mean luminance "
        f"{quality.min_mean_luminance:.3f}..{quality.max_mean_luminance:.3f}   "
        f"clipped <= {quality.max_clipped_fraction:.3f}   "
        f"glare <= {quality.max_glare_fraction:.4f}",
        f"  test: {len(retakes)} retakes = {len(retakes & out_of_spec)} of {len(out_of_spec)} "
        f"out-of-spec captures + {len(retakes - out_of_spec)} of {n_in_spec} in-spec captures",
    ]


def _ablation_section(runs: Sequence[ConfigRun], target: float) -> list[str]:
    header = [
        "config",
        "auto prec",
        "coverage",
        "surfaced",
        "review",
        "retake",
        "$/image",
        "latency s",
    ]
    rows = [
        [
            r.result.name,
            _f(r.result.auto_precision),
            _f(r.result.auto_coverage),
            _f(r.result.surfaced_recall),
            _f(r.result.review_rate),
            _f(r.result.retake_rate),
            _f(r.result.cost_per_image, 4),
            _f(r.result.latency_per_image, 2),
        ]
        for r in runs
    ]
    return [
        f"Ablation (test split; per-class thresholds fitted on calibration for target "
        f"auto-accept precision {target:.2f})",
        *_table(header, rows),
        "  coverage = defects auto-accepted correctly / all defects; surfaced = defects that",
        "  reach auto-accept or review; review = share of images a person must look at.",
        "  Cost and latency are SIMULATED (price table and latency model in",
        "  providers/simulated.py).",
    ]


def _per_class_section(run: ConfigRun) -> list[str]:
    header = [
        "class",
        "truth",
        "candidates",
        "precision",
        "recall",
        "accept >=",
        "reject <",
        "auto",
        "auto prec",
    ]
    rows = []
    for label in DEFECT_CLASSES:
        m = run.result.per_class[label]
        t = run.thresholds.per_class[label]
        rows.append(
            [
                label.value,
                str(m.n_truth),
                str(m.n_candidates),
                _f(m.precision),
                _f(m.recall),
                _f(t.accept),
                _f(t.reject),
                str(m.n_auto),
                _f(m.auto_precision),
            ]
        )
    return [
        "Per class (full pipeline, test; candidates = merged detections before routing)",
        *_table(header, rows),
    ]


def _cascade_section(result: EvalResult) -> list[str]:
    c = result.cascade
    if c is None:
        return []
    return [
        "Verifier cascade (full pipeline, test)",
        f"  escalated {c.n_escalated} of {c.n_verified} detections ({_f(c.escalation_rate)}); "
        f"verifier spend ${c.spend_usd:.4f} vs ${c.always_strong_usd:.4f} always-strong "
        f"(saves {_f(c.saving)})",
    ]


def _curve_section(points: Sequence[tuple[float, EvalResult]]) -> list[str]:
    header = ["target", "auto prec", "coverage", "review", "review items/image"]
    rows = [
        [
            f"{target:.2f}",
            _f(r.auto_precision),
            _f(r.auto_coverage),
            _f(r.review_rate),
            _f(r.review_items_per_image, 2),
        ]
        for target, r in points
    ]
    return [
        "Operating curve (full pipeline; thresholds refitted on calibration for each target)",
        *_table(header, rows),
    ]


def build_demo_report(settings: DemoSettings | None = None) -> str:
    s = settings or DemoSettings()
    calibration = generate_split("calibration", s.n_calibration, s.seed)
    test = generate_split("test", s.n_test, s.seed)
    quality = fit_quality_config(calibration)
    fit = RoutingFitConfig(target_precision=s.target_precision)
    runs = [run_config(c, calibration, test, quality, fit) for c in ablation_configs(s.n_runs)]
    full = runs[-1]
    counts = dict.fromkeys(DEFECT_CLASSES, 0)
    for image in test.images:
        for defect in test.scene(image.image_id).defects:
            counts[defect.label] += 1
    breakdown = ", ".join(f"{label.value} {n}" for label, n in counts.items())
    lines = [
        f"vlm-consensus demo (seed {s.seed}): SIMULATED detector and verifiers with known "
        "error rates.",
        "These numbers measure the pipeline's mechanics, not any real vision model's accuracy.",
        "",
        f"Data: {s.n_calibration} calibration + {s.n_test} test synthetic panel images "
        f"(disjoint seeds); test defects {sum(counts.values())} ({breakdown})",
        "",
        *_gate_section(test, quality, full),
        f"  defects on images that passed the gate auto-accepted: {_f(full.result.kept_coverage)}",
        "",
        *_ablation_section(runs, s.target_precision),
        "",
        *_per_class_section(full),
        "",
        *_cascade_section(full.result),
        "",
        *_curve_section(operating_curve(full, calibration, test, s.curve_targets, fit)),
    ]
    return "\n".join(lines) + "\n"
