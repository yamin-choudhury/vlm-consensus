from __future__ import annotations

import numpy as np
import pytest

from vlm_consensus.domain import (
    CaptureParams,
    DatasetSplit,
    DefectClass,
    FloatImage,
    Glare,
    Scene,
)
from vlm_consensus.quality import luminance, measure
from vlm_consensus.synth import (
    SynthConfig,
    apply_capture,
    gaussian_blur,
    generate_scene,
    generate_split,
    render_panel,
    scene_rng,
)


def test_generation_is_deterministic() -> None:
    a = generate_split("calibration", 5, seed=11)
    b = generate_split("calibration", 5, seed=11)
    for x, y in zip(a.images, b.images, strict=True):
        assert x.image_id == y.image_id
        assert np.array_equal(x.pixels, y.pixels)
        assert x.scene == y.scene


def test_calibration_and_test_splits_are_disjoint(
    calibration: DatasetSplit, test_split: DatasetSplit
) -> None:
    cal_ids = {i.image_id for i in calibration.images}
    test_ids = {i.image_id for i in test_split.images}
    assert not cal_ids & test_ids
    cal_hashes = {i.pixels.tobytes() for i in calibration.images}
    assert not any(i.pixels.tobytes() in cal_hashes for i in test_split.images)


def test_images_and_ground_truth_are_well_formed(calibration: DatasetSplit) -> None:
    labels = set()
    for image in calibration.images:
        assert image.pixels.dtype == np.float32
        assert image.pixels.shape == (256, 256, 3)
        assert image.pixels.min() >= 0.0
        assert image.pixels.max() <= 1.0
        scene = calibration.scene(image.image_id)
        assert len(scene.defects) <= 3
        for i, a in enumerate(scene.defects):
            labels.add(a.label)
            assert a.box.area > 0
            for b in scene.defects[i + 1 :]:
                assert (
                    a.box.x_max <= b.box.x_min
                    or b.box.x_max <= a.box.x_min
                    or (a.box.y_max <= b.box.y_min or b.box.y_max <= a.box.y_min)
                )
    assert labels == set(DefectClass)


def _clean_scene_with(label: DefectClass) -> tuple[FloatImage, Scene]:
    config = SynthConfig(p_blur=0, p_exposure=0, p_glare=0, defect_count_probs=(0.0, 1.0))
    for index in range(200):
        pixels, scene = generate_scene(scene_rng(5, "test", index), config)
        if scene.defects[0].label is label:
            return pixels, scene
    raise AssertionError("no scene with the requested defect")


def test_hotspot_ground_truth_contains_the_brightest_pixel() -> None:
    pixels, scene = _clean_scene_with(DefectClass.HOTSPOT)
    box = scene.defects[0].box
    lum = luminance(pixels)
    margin = 8
    inner = lum[margin:-margin, margin:-margin]
    y, x = np.unravel_index(int(np.argmax(inner)), inner.shape)
    cx, cy = (x + margin + 0.5) / 256, (y + margin + 0.5) / 256
    assert box.x_min <= cx <= box.x_max
    assert box.y_min <= cy <= box.y_max


@pytest.mark.parametrize("label", [DefectClass.CRACK, DefectClass.SOILING])
def test_painted_defect_changes_pixels_inside_its_box(label: DefectClass) -> None:
    config = SynthConfig(p_blur=0, p_exposure=0, p_glare=0, defect_count_probs=(0.0, 1.0))
    for index in range(200):
        rng = scene_rng(9, "test", index)
        pixels, scene = generate_scene(rng, config)
        if scene.defects[0].label is label:
            break
    clean = render_panel(scene_rng(9, "test", index), config)
    diff = np.abs(luminance(pixels) - luminance(clean)) > 0.05
    ys, xs = np.nonzero(diff)
    box = scene.defects[0].box
    inside = (xs + 0.5) / 256
    assert diff.sum() > 10
    assert np.mean((inside >= box.x_min - 0.01) & (inside <= box.x_max + 0.01)) > 0.97
    inside_y = (ys + 0.5) / 256
    assert np.mean((inside_y >= box.y_min - 0.01) & (inside_y <= box.y_max + 0.01)) > 0.97


def test_gaussian_blur_preserves_mean_and_zero_sigma_is_identity() -> None:
    rng = np.random.default_rng(0)
    image = rng.random((32, 32, 3)).astype(np.float32)
    assert np.array_equal(gaussian_blur(image, 0.0), image)
    blurred = gaussian_blur(image, 2.0)
    assert blurred.mean() == pytest.approx(image.mean(), abs=5e-3)
    assert blurred.std() < image.std()


def test_capture_degradations_move_the_quality_metrics() -> None:
    radiance = render_panel(np.random.default_rng(1), SynthConfig())
    base = measure(apply_capture(radiance, CaptureParams(), np.random.default_rng(2)))
    blurred = measure(
        apply_capture(radiance, CaptureParams(blur_sigma_px=3.0), np.random.default_rng(2))
    )
    dark = measure(
        apply_capture(radiance, CaptureParams(exposure_gain=0.3), np.random.default_rng(2))
    )
    glare = Glare(cx=0.5, cy=0.5, rx=0.1, ry=0.1, strength=1.2)
    glared = measure(apply_capture(radiance, CaptureParams(glare=glare), np.random.default_rng(2)))
    assert blurred.sharpness < 0.2 * base.sharpness
    assert dark.mean_luminance < 0.4 * base.mean_luminance
    assert dark.sharpness == pytest.approx(base.sharpness, rel=0.3)
    assert glared.glare_fraction > np.pi * 0.01 * 0.9
    assert base.glare_fraction == 0.0
