"""Command-line interface: ``demo``, ``render`` and ``run``."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from vlm_consensus.cascade import VerifierCascade
from vlm_consensus.domain import InspectionImage
from vlm_consensus.pipeline import InspectionPipeline, PipelineConfig
from vlm_consensus.png import decode_png_rgb
from vlm_consensus.providers.base import CostLedger
from vlm_consensus.quality import QualityConfig
from vlm_consensus.render import write_samples
from vlm_consensus.report import DemoSettings, build_demo_report
from vlm_consensus.routing import RoutingThresholds, route_image


def _demo(args: argparse.Namespace, _client: Any) -> int:
    settings = DemoSettings(seed=args.seed, n_calibration=args.n_calibration, n_test=args.n_test)
    sys.stdout.write(build_demo_report(settings))
    return 0


def _render(args: argparse.Namespace, _client: Any) -> int:
    for path in write_samples(Path(args.out), args.n, args.seed):
        print(path)
    return 0


def _load_images(directory: Path) -> list[InspectionImage]:
    paths = sorted(directory.glob("*.png"))
    if not paths:
        raise SystemExit(f"no .png files in {directory}")
    return [InspectionImage(image_id=p.name, pixels=decode_png_rgb(p.read_bytes())) for p in paths]


def _run(args: argparse.Namespace, client: Any) -> int:
    from vlm_consensus.providers.claude import ClaudeDetector, ClaudeVerifier

    images = _load_images(Path(args.images))
    thresholds = (
        RoutingThresholds.model_validate_json(Path(args.thresholds).read_text())
        if args.thresholds
        else RoutingThresholds.review_everything()
    )
    quality = (
        QualityConfig.model_validate_json(Path(args.quality_config).read_text())
        if args.quality_config
        else None
    )
    ledger = CostLedger()
    detector = ClaudeDetector(ledger, client=client, model=args.model)
    cascade = None
    if args.verify:
        cascade = VerifierCascade(ClaudeVerifier(ledger, client=client, model=args.model), None)
    config = PipelineConfig(
        name="claude",
        n_runs=args.runs,
        use_cascade=cascade is not None,
        use_quality_gate=quality is not None,
    )
    pipeline = InspectionPipeline(config, detector, cascade=cascade, quality_config=quality)
    scored = pipeline.score_images_concurrently(images, max_concurrency=args.max_concurrency)
    for s in scored:
        routed = route_image(s, thresholds)
        record = {
            "image": routed.image_id,
            "route": routed.route.value,
            "refused": routed.refused,
            "quality_reasons": list(s.quality.reasons) if s.quality else [],
            "detections": [
                {
                    "label": r.detection.label.value,
                    "box": list(r.detection.box.as_tuple()),
                    "score": r.detection.score,
                    "vote_fraction": r.detection.vote_fraction,
                    "route": r.route.value,
                }
                for r in routed.detections
            ],
        }
        print(json.dumps(record))
    records = ledger.records
    print(
        f"{len(images)} images, {len(records)} calls, "
        f"{sum(r.input_tokens for r in records)} input tokens, "
        f"{sum(r.output_tokens for r in records)} output tokens, ${ledger.total_cost():.4f}",
        file=sys.stderr,
    )
    if not args.thresholds:
        print("no --thresholds given: nothing is auto-accepted or rejected", file=sys.stderr)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vlm-consensus",
        description="Quality gate, ensemble voting, verifier cascade and calibrated routing "
        "for vision-model inspection.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="run the seeded offline evaluation (simulated model)")
    demo.add_argument("--seed", type=int, default=DemoSettings.seed)
    demo.add_argument("--n-calibration", type=int, default=DemoSettings.n_calibration)
    demo.add_argument("--n-test", type=int, default=DemoSettings.n_test)
    demo.set_defaults(handler=_demo)

    render = sub.add_parser("render", help="write sample synthetic panel images as PNG")
    render.add_argument("--out", required=True, help="output directory")
    render.add_argument("--n", type=int, default=4, help="number of images")
    render.add_argument("--seed", type=int, default=DemoSettings.seed)
    render.set_defaults(handler=_render)

    run = sub.add_parser("run", help="inspect a directory of PNG images with a real model")
    run.add_argument("--provider", choices=["claude"], required=True)
    run.add_argument("--images", required=True, help="directory of .png images")
    run.add_argument("--model", default="claude-opus-5-5")
    run.add_argument("--runs", type=int, default=3, help="ensemble size")
    run.add_argument("--verify", action="store_true", help="verify each merged detection")
    run.add_argument("--thresholds", help="RoutingThresholds JSON fitted on your own data")
    run.add_argument("--quality-config", help="QualityConfig JSON fitted on your own data")
    run.add_argument("--max-concurrency", type=int, default=4)
    run.set_defaults(handler=_run)
    return parser


def main(argv: Sequence[str] | None = None, *, claude_client: Any = None) -> int:
    """Entry point. ``claude_client`` lets tests and embedders inject a client object."""
    args = build_parser().parse_args(argv)
    code: int = args.handler(args, claude_client)
    return code
