from __future__ import annotations

from collections import deque

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from vlm_consensus.domain import CaptureParams, DatasetSplit, Glare
from vlm_consensus.quality import (
    CaptureSpec,
    QualityConfig,
    QualityMetrics,
    assess,
    component_sizes,
    fit_quality_config,
    measure,
    verdict_from_metrics,
    youden_threshold,
)


def _reference_sizes(mask: NDArray[np.bool_]) -> list[int]:
    seen = np.zeros_like(mask)
    sizes = []
    h, w = mask.shape
    for y in range(h):
        for x in range(w):
            if mask[y, x] and not seen[y, x]:
                queue, size = deque([(y, x)]), 0
                seen[y, x] = True
                while queue:
                    cy, cx = queue.popleft()
                    size += 1
                    for ny, nx in ((cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)):
                        if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True
                            queue.append((ny, nx))
                sizes.append(size)
    return sorted(sizes)


@settings(max_examples=60, deadline=None)
@given(st.integers(1, 20), st.integers(1, 20), st.floats(0.0, 1.0), st.integers(0, 2**31))
def test_component_sizes_match_breadth_first_search(
    h: int, w: int, density: float, seed: int
) -> None:
    mask = np.random.default_rng(seed).random((h, w)) < density
    assert sorted(component_sizes(mask).tolist()) == _reference_sizes(mask)


def test_component_sizes_follow_long_snakes() -> None:
    mask = np.zeros((9, 9), dtype=bool)
    mask[::2, :] = True
    mask[1::4, -1] = True
    mask[3::4, 0] = True
    assert component_sizes(mask).tolist() == [int(mask.sum())]


def test_youden_separates_perfectly_separable_data() -> None:
    values = [0.1, 0.2, 0.3, 0.8, 0.9]
    flags = [True, True, True, False, False]
    t = youden_threshold(values, flags, positive_below=True)
    assert 0.3 < t < 0.8
    t_above = youden_threshold(values, [not f for f in flags], positive_below=False)
    assert 0.3 < t_above < 0.8


def test_youden_prefers_the_most_lenient_cut_on_ties() -> None:
    assert (
        youden_threshold([0.0, 1.0, 2.0, 3.0], [True, False, False, False], positive_below=True)
        == 0.5
    )
    assert (
        youden_threshold([0.0, 1.0, 2.0, 3.0], [False, False, False, True], positive_below=False)
        == 2.5
    )


@pytest.mark.parametrize(
    ("values", "flags"),
    [([1.0, 2.0], [True, True]), ([], []), ([1.0, 1.0], [True, False]), ([1.0], [True, False])],
)
def test_youden_rejects_degenerate_input(values: list[float], flags: list[bool]) -> None:
    with pytest.raises(ValueError, match=r"(positive|non-empty|identical)"):
        youden_threshold(values, flags, positive_below=True)


def test_capture_spec_labels_each_failure_mode() -> None:
    spec = CaptureSpec()
    assert spec.failures(CaptureParams()) == frozenset()
    assert spec.failures(CaptureParams(blur_sigma_px=2.0)) == {"blur"}
    assert spec.failures(CaptureParams(exposure_gain=0.4)) == {"underexposed"}
    assert spec.failures(CaptureParams(exposure_gain=2.0)) == {"overexposed"}
    small = Glare(0.5, 0.5, 0.03, 0.03, 1.0)
    big = Glare(0.5, 0.5, 0.1, 0.1, 1.0)
    assert spec.failures(CaptureParams(glare=small)) == frozenset()
    assert spec.failures(CaptureParams(glare=big)) == {"glare"}


def test_verdict_lists_every_failed_check() -> None:
    config = QualityConfig(
        min_sharpness=0.5,
        min_mean_luminance=0.2,
        max_mean_luminance=0.6,
        max_clipped_fraction=0.1,
        max_glare_fraction=0.01,
    )
    ok = verdict_from_metrics(QualityMetrics(1.0, 0.3, 0.0, 0.0), config)
    assert ok.passed
    assert ok.reasons == ()
    bad = verdict_from_metrics(QualityMetrics(0.1, 0.7, 0.5, 0.2), config)
    assert not bad.passed
    assert bad.reasons == ("blur", "overexposed", "clipped", "glare")
    dark = verdict_from_metrics(QualityMetrics(1.0, 0.1, 0.0, 0.0), config)
    assert dark.reasons == ("underexposed",)


def test_flat_image_has_zero_sharpness() -> None:
    assert measure(np.full((8, 8, 3), 0.5, dtype=np.float32)).sharpness == 0.0


def test_fitting_is_refused_on_the_test_split(test_split: DatasetSplit) -> None:
    with pytest.raises(ValueError, match="calibration split"):
        fit_quality_config(test_split)


def test_fitted_gate_generalises_to_the_test_split(
    quality_config: QualityConfig, test_split: DatasetSplit
) -> None:
    spec = CaptureSpec()
    caught = missed = false_flags = in_spec = 0
    for image in test_split.images:
        bad = bool(spec.failures(test_split.scene(image.image_id).capture))
        flagged = not assess(image.pixels, quality_config).passed
        if bad:
            caught += flagged
            missed += not flagged
        else:
            in_spec += 1
            false_flags += flagged
    assert caught + missed > 5
    assert caught / (caught + missed) >= 0.9
    assert false_flags / in_spec <= 0.15
