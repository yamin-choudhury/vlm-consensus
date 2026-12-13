"""The README's demo block must be exactly what ``vlm-consensus demo`` prints."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from vlm_consensus.cli import main

README = Path(__file__).resolve().parents[1] / "README.md"
BLOCK = re.compile(
    r"<!-- demo-output:start -->\n```text\n(?P<body>.*?)```\n<!-- demo-output:end -->", re.DOTALL
)


def test_readme_demo_block_matches_live_output(capsys: pytest.CaptureFixture[str]) -> None:
    match = BLOCK.search(README.read_text())
    assert match is not None, "README is missing the demo-output block"
    assert main(["demo"]) == 0
    assert capsys.readouterr().out == match.group("body")
