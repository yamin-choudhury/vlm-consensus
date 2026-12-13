from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.strategies import composite

from vlm_consensus.domain import (
    Box,
    CaptureParams,
    DatasetSplit,
    DefectClass,
    Detection,
    Glare,
    InspectionImage,
    iou,
)

unit = st.floats(min_value=0.0, max_value=1.0, allow_nan=False)


@composite
def boxes(draw: st.DrawFn) -> Box:
    x0, x1 = sorted((draw(unit), draw(unit)))
    y0, y1 = sorted((draw(unit), draw(unit)))
    return Box(x0, y0, x1, y1)


@given(boxes(), boxes())
def test_iou_is_symmetric_and_bounded(a: Box, b: Box) -> None:
    assert iou(a, b) == pytest.approx(iou(b, a))
    assert 0.0 <= iou(a, b) <= 1.0


@given(boxes())
def test_iou_with_itself_is_one(a: Box) -> None:
    assert iou(a, a) == pytest.approx(1.0)


@given(boxes(), st.booleans(), st.booleans())
def test_flip_is_an_involution_and_preserves_area(a: Box, h: bool, v: bool) -> None:
    once = a.flipped(horizontal=h, vertical=v)
    twice = once.flipped(horizontal=h, vertical=v)
    assert twice.as_tuple() == pytest.approx(a.as_tuple())
    assert once.area == pytest.approx(a.area)


def test_disjoint_boxes_have_zero_iou() -> None:
    assert iou(Box(0, 0, 0.2, 0.2), Box(0.5, 0.5, 0.9, 0.9)) == 0.0


def test_box_rejects_out_of_range_and_inverted() -> None:
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        Box(-0.1, 0, 0.5, 0.5)
    with pytest.raises(ValueError, match="min must not exceed"):
        Box(0.6, 0, 0.5, 0.5)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        Box(0, 0, float("nan"), 0.5)


def test_clipped_sorts_and_clamps() -> None:
    assert Box.clipped(1.2, 0.8, -0.3, 0.1).as_tuple() == (0.0, 0.1, 1.0, 0.8)


def test_box_geometry() -> None:
    b = Box(0.1, 0.2, 0.5, 0.6)
    assert b.width == pytest.approx(0.4)
    assert b.centre == pytest.approx((0.3, 0.4))


def test_detection_confidence_must_be_probability() -> None:
    with pytest.raises(ValueError, match="confidence"):
        Detection(Box(0, 0, 1, 1), DefectClass.CRACK, 1.5)


def test_glare_geometry_and_exposure_stops() -> None:
    g = Glare(cx=0.5, cy=0.5, rx=0.1, ry=0.2, strength=1.0)
    assert g.covers(0.55, 0.6)
    assert not g.covers(0.7, 0.5)
    assert g.core_area_fraction == pytest.approx(np.pi * 0.02)
    assert CaptureParams(exposure_gain=0.25).exposure_stops == pytest.approx(2.0)


def test_inspection_image_requires_rgb() -> None:
    with pytest.raises(ValueError, match="H, W, 3"):
        InspectionImage("x", np.zeros((4, 4), dtype=np.float32))


def test_split_scene_lookup_and_role_guard() -> None:
    image = InspectionImage("a", np.zeros((2, 2, 3), dtype=np.float32))
    split = DatasetSplit(role="test", images=(image,))
    with pytest.raises(ValueError, match="no ground truth"):
        split.scene("a")
    with pytest.raises(KeyError):
        split.scene("missing")
    with pytest.raises(ValueError, match="calibration split"):
        split.require_calibration("thresholds")
