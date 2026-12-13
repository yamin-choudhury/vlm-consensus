"""Write sample scenes as PNGs, with ground-truth boxes drawn on a half-resolution composite."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from vlm_consensus.domain import Box, DefectClass, InspectionImage
from vlm_consensus.png import encode_png, to_uint8
from vlm_consensus.synth import generate_split

BOX_COLOURS: dict[DefectClass, tuple[int, int, int]] = {
    DefectClass.CRACK: (255, 64, 255),
    DefectClass.HOTSPOT: (255, 230, 0),
    DefectClass.SOILING: (64, 255, 96),
}


def draw_box(pixels: NDArray[np.uint8], box: Box, colour: tuple[int, int, int]) -> None:
    """Draw a 1 px rectangle outline in place."""
    height, width = pixels.shape[:2]
    x0 = min(width - 1, int(box.x_min * width))
    x1 = min(width - 1, int(box.x_max * width))
    y0 = min(height - 1, int(box.y_min * height))
    y1 = min(height - 1, int(box.y_max * height))
    pixels[y0, x0 : x1 + 1] = colour
    pixels[y1, x0 : x1 + 1] = colour
    pixels[y0 : y1 + 1, x0] = colour
    pixels[y0 : y1 + 1, x1] = colour


def downscale(pixels: NDArray[np.float32], factor: int) -> NDArray[np.float32]:
    """Block-mean downsampling by an integer factor (edges that do not fill a block are cut)."""
    h, w = (pixels.shape[0] // factor) * factor, (pixels.shape[1] // factor) * factor
    blocks = pixels[:h, :w].reshape(h // factor, factor, w // factor, factor, -1)
    return blocks.mean(axis=(1, 3)).astype(np.float32)


def annotate(image: InspectionImage, factor: int = 1) -> NDArray[np.uint8]:
    """The image (optionally downscaled) with its ground-truth boxes drawn on top."""
    pixels = to_uint8(downscale(image.pixels, factor) if factor > 1 else image.pixels)
    if image.scene is not None:
        for defect in image.scene.defects:
            draw_box(pixels, defect.box, BOX_COLOURS[defect.label])
    return pixels


def composite(tiles: Sequence[NDArray[np.uint8]], gap: int = 4) -> NDArray[np.uint8]:
    """Tiles side by side, separated by white gaps."""
    height = tiles[0].shape[0]
    spacer = np.full((height, gap, 3), 255, dtype=np.uint8)
    parts: list[NDArray[np.uint8]] = []
    for i, tile in enumerate(tiles):
        if i:
            parts.append(spacer)
        parts.append(tile)
    return np.concatenate(parts, axis=1)


def write_samples(out_dir: Path, n_images: int, seed: int) -> list[Path]:
    """Write ``n_images`` raw scenes, an annotated composite and a labels file."""
    if n_images < 1:
        raise ValueError("need at least one image")
    out_dir.mkdir(parents=True, exist_ok=True)
    split = generate_split("test", n_images, seed)
    written: list[Path] = []
    labels = {}
    for image in split.images:
        path = out_dir / f"{image.image_id}.png"
        path.write_bytes(encode_png(to_uint8(image.pixels)))
        written.append(path)
        scene = split.scene(image.image_id)
        labels[path.name] = {
            "defects": [
                {"label": d.label.value, "box": list(d.box.as_tuple())} for d in scene.defects
            ],
            "blur_sigma_px": scene.capture.blur_sigma_px,
            "exposure_gain": scene.capture.exposure_gain,
            "glare": scene.capture.glare is not None,
        }
    sheet = out_dir / "composite.png"
    sheet.write_bytes(encode_png(composite([annotate(i, factor=2) for i in split.images])))
    written.append(sheet)
    label_path = out_dir / "labels.json"
    label_path.write_text(json.dumps(labels, indent=2) + "\n")
    written.append(label_path)
    return written
