from __future__ import annotations

import struct
import zlib

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from vlm_consensus.png import (
    PNG_SIGNATURE,
    _chunk,
    decode_png,
    decode_png_rgb,
    encode_png,
    png_dimensions,
    to_uint8,
)


@settings(max_examples=40, deadline=None)
@given(
    st.integers(1, 24),
    st.integers(1, 24),
    st.sampled_from([1, 3]),
    st.integers(0, 2**32 - 1),
)
def test_round_trip_dimensions_and_pixels(h: int, w: int, channels: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    shape = (h, w) if channels == 1 else (h, w, 3)
    pixels = rng.integers(0, 256, size=shape, dtype=np.uint8)
    data = encode_png(pixels)
    assert data.startswith(PNG_SIGNATURE)
    assert png_dimensions(data) == (w, h)
    decoded = decode_png(data)
    assert decoded.shape == (h, w, channels)
    assert np.array_equal(decoded.reshape(shape), pixels)


def _filtered_png(pixels: NDArray[np.uint8], filter_type: int) -> bytes:
    """Encode RGBA/RGB rows with one PNG filter applied, as other tools would."""
    h, w, c = pixels.shape
    rows = pixels.reshape(h, w * c).astype(np.int64)
    raw = bytearray()
    prev = np.zeros(w * c, dtype=np.int64)
    for row in rows:
        out = []
        for i, value in enumerate(row):
            left = int(row[i - c]) if i >= c else 0
            up = int(prev[i])
            up_left = int(prev[i - c]) if i >= c else 0
            if filter_type == 1:
                pred = left
            elif filter_type == 2:
                pred = up
            elif filter_type == 3:
                pred = (left + up) // 2
            else:
                p = left + up - up_left
                pa, pb, pc = abs(p - left), abs(p - up), abs(p - up_left)
                pred = left if pa <= pb and pa <= pc else (up if pb <= pc else up_left)
            out.append((int(value) - pred) & 0xFF)
        raw.append(filter_type)
        raw.extend(out)
        prev = row
    colour = {3: 2, 4: 6}[c]
    header = struct.pack(">IIBBBBB", w, h, 8, colour, 0, 0, 0)
    return (
        PNG_SIGNATURE
        + _chunk(b"IHDR", header)
        + _chunk(b"tEXt", b"note\x00ignored")
        + _chunk(b"IDAT", zlib.compress(bytes(raw)))
        + _chunk(b"IEND", b"")
    )


@pytest.mark.parametrize("filter_type", [1, 2, 3, 4])
@pytest.mark.parametrize("channels", [3, 4])
def test_decoder_handles_every_filter(filter_type: int, channels: int) -> None:
    pixels = np.random.default_rng(filter_type).integers(0, 256, (7, 9, channels), dtype=np.uint8)
    assert np.array_equal(decode_png(_filtered_png(pixels, filter_type)), pixels)


def test_rgb_float_decoding_drops_alpha_and_expands_grey() -> None:
    rgba = np.zeros((2, 2, 4), dtype=np.uint8)
    rgba[..., 0] = 255
    rgb = decode_png_rgb(_filtered_png(rgba, 1))
    assert rgb.shape == (2, 2, 3)
    assert rgb[0, 0].tolist() == [1.0, 0.0, 0.0]
    grey = decode_png_rgb(encode_png(np.full((3, 2), 51, dtype=np.uint8)))
    assert grey.shape == (3, 2, 3)
    assert np.allclose(grey, 0.2)


def test_to_uint8_rounds_and_clips() -> None:
    values = np.array([[[-0.5, 0.5, 2.0]]], dtype=np.float32)
    assert to_uint8(values).tolist() == [[[0, 128, 255]]]


def test_encoder_rejects_bad_input() -> None:
    with pytest.raises(TypeError):
        encode_png(np.zeros((2, 2, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="expected"):
        encode_png(np.zeros((2, 2, 4), dtype=np.uint8))
    with pytest.raises(ValueError, match="empty"):
        encode_png(np.zeros((0, 2, 3), dtype=np.uint8))


def test_decoder_rejects_unsupported_and_corrupt_files() -> None:
    with pytest.raises(ValueError, match="not a PNG"):
        png_dimensions(b"GIF89a" + b"\x00" * 30)
    good = encode_png(np.zeros((2, 2, 3), dtype=np.uint8))
    sixteen_bit = good.replace(
        _chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0)),
        _chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 16, 2, 0, 0, 0)),
    )
    with pytest.raises(ValueError, match="only 8-bit"):
        decode_png(sixteen_bit)
    header = _chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0))
    short = PNG_SIGNATURE + header + _chunk(b"IDAT", zlib.compress(b"\x00" * 3))
    with pytest.raises(ValueError, match="does not match"):
        decode_png(short + _chunk(b"IEND", b""))
    rows = (b"\x07" + b"\x00" * 6) * 2
    unknown = PNG_SIGNATURE + header + _chunk(b"IDAT", zlib.compress(rows))
    with pytest.raises(ValueError, match="unknown PNG filter"):
        decode_png(unknown + _chunk(b"IEND", b""))
