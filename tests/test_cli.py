from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.fake_claude import FakeClient, FakeResponse, detections, pred
from vlm_consensus.cli import main
from vlm_consensus.domain import DefectClass
from vlm_consensus.png import png_dimensions
from vlm_consensus.providers.claude import VerificationAnswer
from vlm_consensus.quality import QualityConfig
from vlm_consensus.routing import ClassThresholds, RoutingThresholds


def test_render_writes_pngs_composite_and_labels(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["render", "--out", str(tmp_path), "--n", "2"]) == 0
    printed = capsys.readouterr().out.split()
    assert len(printed) == 4
    assert png_dimensions((tmp_path / "test-0000.png").read_bytes()) == (256, 256)
    assert png_dimensions((tmp_path / "composite.png").read_bytes()) == (2 * 128 + 4, 128)
    labels = json.loads((tmp_path / "labels.json").read_text())
    assert set(labels) == {"test-0000.png", "test-0001.png"}
    for entry in labels.values():
        for defect in entry["defects"]:
            assert defect["label"] in {"crack", "hotspot", "soiling"}
            assert all(0.0 <= c <= 1.0 for c in defect["box"])


def test_render_rejects_zero_images(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least one"):
        main(["render", "--out", str(tmp_path), "--n", "0"])


def test_run_without_thresholds_sends_everything_to_review(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main(["render", "--out", str(tmp_path), "--n", "2"])
    capsys.readouterr()
    client = FakeClient(*[detections(pred(0.3, 0.1, 0.7, 0.4))] * 6)
    args = ["run", "--provider", "claude", "--images", str(tmp_path), "--runs", "2"]
    assert main(args, claude_client=client) == 0
    out = capsys.readouterr()
    records = [json.loads(line) for line in out.out.splitlines()]
    assert [r["image"] for r in records] == ["composite.png", "test-0000.png", "test-0001.png"]
    assert all(r["route"] == "human_review" for r in records)
    assert records[0]["detections"][0]["vote_fraction"] == 1.0
    assert "6 calls" in out.err
    assert "nothing is auto-accepted" in out.err


def test_run_with_fitted_files_and_verification(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    images = tmp_path / "images"
    main(["render", "--out", str(images), "--n", "1"])
    (images / "composite.png").unlink()
    capsys.readouterr()
    accept_all = ClassThresholds(accept=0.5, reject=0.1)
    thresholds = RoutingThresholds(
        target_precision=0.9, per_class=dict.fromkeys(DefectClass, accept_all)
    )
    (tmp_path / "t.json").write_text(thresholds.model_dump_json())
    lenient = QualityConfig(
        min_sharpness=0.0,
        min_mean_luminance=0.0,
        max_mean_luminance=1.0,
        max_clipped_fraction=1.0,
        max_glare_fraction=1.0,
    )
    (tmp_path / "q.json").write_text(lenient.model_dump_json())
    client = FakeClient(
        detections(pred(0.3, 0.1, 0.7, 0.4)),
        FakeResponse(VerificationAnswer(confidence=0.9)),
    )
    args = [
        "run",
        "--provider",
        "claude",
        "--images",
        str(images),
        "--runs",
        "1",
        "--verify",
        "--thresholds",
        str(tmp_path / "t.json"),
        "--quality-config",
        str(tmp_path / "q.json"),
    ]
    assert main(args, claude_client=client) == 0
    out = capsys.readouterr()
    (record,) = [json.loads(line) for line in out.out.splitlines()]
    assert record["route"] == "auto_accept"
    assert record["detections"][0]["score"] == 0.9
    assert record["quality_reasons"] == []
    assert "nothing is auto-accepted" not in out.err


def test_run_needs_png_files(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match=r"no \.png files"):
        main(["run", "--provider", "claude", "--images", str(tmp_path)], claude_client=object())
