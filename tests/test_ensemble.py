from __future__ import annotations

import random

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.strategies import composite

from vlm_consensus.domain import Box, DefectClass, Detection
from vlm_consensus.ensemble import merge_runs

coord = st.integers(0, 20).map(lambda v: v / 20)


@composite
def detections(draw: st.DrawFn) -> Detection:
    x0, x1 = sorted((draw(coord), draw(coord)))
    y0, y1 = sorted((draw(coord), draw(coord)))
    return Detection(
        Box(x0, y0, x1, y1),
        draw(st.sampled_from(list(DefectClass))),
        draw(st.integers(0, 100)) / 100,
    )


runs_strategy = st.lists(st.lists(detections(), max_size=4), min_size=1, max_size=5)


@settings(max_examples=150, deadline=None)
@given(runs_strategy, st.randoms(use_true_random=False), st.sampled_from([0.3, 0.5, 0.7]))
def test_merge_is_invariant_to_run_and_box_order(
    runs: list[list[Detection]], rnd: random.Random, threshold: float
) -> None:
    shuffled = [list(run) for run in runs]
    for run in shuffled:
        rnd.shuffle(run)
    rnd.shuffle(shuffled)
    assert merge_runs(runs, iou_threshold=threshold) == merge_runs(
        shuffled, iou_threshold=threshold
    )


@settings(max_examples=100, deadline=None)
@given(st.lists(detections(), min_size=1, max_size=4), st.integers(1, 6))
def test_identical_runs_give_full_votes(run: list[Detection], n: int) -> None:
    merged = merge_runs([run] * n)
    assert merged
    assert all(m.vote_fraction == 1.0 for m in merged)
    assert sum(m.n_members for m in merged) == len(run) * n


@settings(max_examples=100, deadline=None)
@given(st.integers(1, 5), st.lists(st.integers(0, 8), min_size=1, max_size=9, unique=True))
def test_disjoint_boxes_never_merge(n_runs: int, cells: list[int]) -> None:
    # Boxes on a 3x3 grid of separated cells, scattered across runs.
    dets = [
        Detection(
            Box((c % 3) / 3 + 0.02, (c // 3) / 3 + 0.02, (c % 3) / 3 + 0.3, (c // 3) / 3 + 0.3),
            DefectClass.CRACK,
            0.5,
        )
        for c in cells
    ]
    runs: list[list[Detection]] = [[] for _ in range(n_runs)]
    for i, d in enumerate(dets):
        runs[i % n_runs].append(d)
    merged = merge_runs(runs)
    assert len(merged) == len(dets)
    assert all(m.n_members == 1 and m.vote_fraction == 1 / n_runs for m in merged)


def test_different_classes_never_merge() -> None:
    box = Box(0.1, 0.1, 0.3, 0.3)
    merged = merge_runs(
        [[Detection(box, DefectClass.CRACK, 0.9)], [Detection(box, DefectClass.SOILING, 0.9)]]
    )
    assert sorted(m.label for m in merged) == [DefectClass.CRACK, DefectClass.SOILING]
    assert all(m.vote_fraction == 0.5 for m in merged)


def test_merged_box_is_coordinate_median_and_vote_counts_runs() -> None:
    runs = [
        [Detection(Box(0.10, 0.10, 0.30, 0.30), DefectClass.HOTSPOT, 0.9)],
        [Detection(Box(0.12, 0.11, 0.31, 0.29), DefectClass.HOTSPOT, 0.6)],
        [Detection(Box(0.11, 0.13, 0.33, 0.32), DefectClass.HOTSPOT, 0.3)],
        [],
    ]
    (merged,) = merge_runs(runs)
    assert merged.box.as_tuple() == pytest.approx((0.11, 0.11, 0.31, 0.30))
    assert merged.vote_fraction == 0.75
    assert merged.mean_confidence == pytest.approx(0.6)
    assert merged.as_detection().confidence == pytest.approx(0.6)
    assert merged.as_detection(0.1).confidence == 0.1


def test_two_boxes_from_one_run_count_as_one_vote() -> None:
    a = Detection(Box(0.1, 0.1, 0.3, 0.3), DefectClass.CRACK, 0.5)
    b = Detection(Box(0.11, 0.1, 0.31, 0.3), DefectClass.CRACK, 0.5)
    (merged,) = merge_runs([[a, b], []])
    assert merged.n_members == 2
    assert merged.vote_fraction == 0.5


def test_chaining_through_one_box_needs_threshold_at_most_one_half() -> None:
    left = Detection(Box(0.0, 0.0, 0.5, 1.0), DefectClass.SOILING, 0.5)
    right = Detection(Box(0.5, 0.0, 1.0, 1.0), DefectClass.SOILING, 0.5)
    whole = Detection(Box(0.0, 0.0, 1.0, 1.0), DefectClass.SOILING, 0.5)
    assert len(merge_runs([[left], [right], [whole]], iou_threshold=0.5)) == 1
    assert len(merge_runs([[left], [right], [whole]], iou_threshold=0.51)) == 3


def test_merge_validates_arguments() -> None:
    with pytest.raises(ValueError, match="at least one run"):
        merge_runs([])
    with pytest.raises(ValueError, match="iou_threshold"):
        merge_runs([[]], iou_threshold=0.0)
    assert merge_runs([[], []]) == []
