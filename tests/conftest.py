"""Shared fixtures: small seeded splits, generated once per test session."""

from __future__ import annotations

import pytest

from vlm_consensus.domain import DatasetSplit
from vlm_consensus.quality import QualityConfig, fit_quality_config
from vlm_consensus.synth import generate_split


@pytest.fixture(scope="session")
def calibration() -> DatasetSplit:
    return generate_split("calibration", 120, seed=3)


@pytest.fixture(scope="session")
def test_split() -> DatasetSplit:
    return generate_split("test", 80, seed=3)


@pytest.fixture(scope="session")
def quality_config(calibration: DatasetSplit) -> QualityConfig:
    return fit_quality_config(calibration)
