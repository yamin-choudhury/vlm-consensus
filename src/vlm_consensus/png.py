"""A small stdlib PNG codec (zlib + struct) for 8-bit, non-interlaced images.

The encoder writes RGB or greyscale with the Up filter (type 2) on every row, which
compresses smooth image content well and is trivial to vectorise. The decoder accepts greyscale, RGB
and RGBA with any of the five standard row filters, which covers what common tools write
for 8-bit images. Row filters that depend on the reconstructed left neighbour (Sub, Average,
Paeth) are decoded per pixel in Python, so decoding is intended for images of up to about a
megapixel; use a full imaging library for large field photographs.
"""

from __future__ import annotations

import struct
import zlib

import numpy as np
from numpy.typing import NDArray

from vlm_consensus.domain import FloatImage

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_CHANNELS_BY_COLOUR_TYPE = {0: 1, 2: 3, 6: 4}
_COLOUR_TYPE_BY_CHANNELS = {1: 0, 3: 2}


def _chunk(kind: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(kind + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", crc)


def to_uint8(pixels: FloatImage) -> NDArray[np.uint8]:
    """Quantise a [0, 1] float image to 8 bits with rounding."""
    return np.clip(np.rint(pixels * 255.0), 0, 255).astype(np.uint8)


def encode_png(pixels: NDArray[np.uint8]) -> bytes:
    """Encode an (H, W) or (H, W, 3) uint8 array as PNG bytes."""
    if pixels.dtype != np.uint8:
        raise TypeError(f"expected uint8 pixels, got {pixels.dtype}")
    array = pixels[:, :, None] if pixels.ndim == 2 else pixels
    if array.ndim != 3 or array.shape[2] not in _COLOUR_TYPE_BY_CHANNELS:
        raise ValueError(f"expected (H, W) or (H, W, 3) pixels, got {pixels.shape}")
    height, width, channels = array.shape
    if height == 0 or width == 0:
        raise ValueError("cannot encode an empty image")
    header = struct.pack(">IIBBBBB", width, height, 8, _COLOUR_TYPE_BY_CHANNELS[channels], 0, 0, 0)
    rows = np.ascontiguousarray(array).reshape(height, width * channels)
    up = rows.copy()
    up[1:] = rows[1:] - rows[:-1]  # uint8 arithmetic wraps modulo 256, as the filter requires
    raw = np.concatenate([np.full((height, 1), 2, dtype=np.uint8), up], axis=1).tobytes()
    return (
        PNG_SIGNATURE
        + _chunk(b"IHDR", header)
        + _chunk(b"IDAT", zlib.compress(raw, 9))
        + _chunk(b"IEND", b"")
    )


def png_dimensions(data: bytes) -> tuple[int, int]:
    """(width, height) read from the IHDR chunk."""
    if data[:8] != PNG_SIGNATURE or data[12:16] != b"IHDR":
        raise ValueError("not a PNG file")
    width, height = struct.unpack(">II", data[16:24])
    return int(width), int(height)


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def _unfilter_row(
    kind: int, row: NDArray[np.uint8], prev: NDArray[np.uint8], bpp: int
) -> NDArray[np.uint8]:
    if kind == 0:
        return row
    if kind == 2:
        return (row.astype(np.uint16) + prev).astype(np.uint8)
    out = row.astype(np.int64)
    up = prev.astype(np.int64)
    for i in range(len(out)):
        left = int(out[i - bpp]) if i >= bpp else 0
        if kind == 1:
            predictor = left
        elif kind == 3:
            predictor = (left + int(up[i])) // 2
        elif kind == 4:
            upper_left = int(up[i - bpp]) if i >= bpp else 0
            predictor = _paeth(left, int(up[i]), upper_left)
        else:
            raise ValueError(f"unknown PNG filter type {kind}")
        out[i] = (int(out[i]) + predictor) & 0xFF
    return out.astype(np.uint8)


def decode_png(data: bytes) -> NDArray[np.uint8]:
    """Decode an 8-bit non-interlaced PNG to an (H, W, C) uint8 array."""
    width, height = png_dimensions(data)
    offset = 8
    idat = bytearray()
    colour_type = bit_depth = interlace = -1
    while offset < len(data):
        (length,) = struct.unpack(">I", data[offset : offset + 4])
        kind = data[offset + 4 : offset + 8]
        payload = data[offset + 8 : offset + 8 + length]
        offset += 12 + length
        if kind == b"IHDR":
            bit_depth, colour_type, interlace = payload[8], payload[9], payload[12]
        elif kind == b"IDAT":
            idat.extend(payload)
        elif kind == b"IEND":
            break
    if bit_depth != 8 or interlace != 0 or colour_type not in _CHANNELS_BY_COLOUR_TYPE:
        raise ValueError(
            "only 8-bit non-interlaced greyscale, RGB or RGBA PNGs are supported "
            f"(bit depth {bit_depth}, colour type {colour_type}, interlace {interlace})"
        )
    channels = _CHANNELS_BY_COLOUR_TYPE[colour_type]
    stride = width * channels
    raw = np.frombuffer(zlib.decompress(bytes(idat)), dtype=np.uint8)
    if raw.size != height * (stride + 1):
        raise ValueError("PNG data length does not match its header")
    rows = raw.reshape(height, stride + 1)
    out = np.empty((height, stride), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.uint8)
    for y in range(height):
        prev = _unfilter_row(int(rows[y, 0]), rows[y, 1:], prev, channels)
        out[y] = prev
    return out.reshape(height, width, channels)


def decode_png_rgb(data: bytes) -> FloatImage:
    """Decode a PNG to a float32 RGB image in [0, 1], dropping alpha and expanding greyscale."""
    pixels = decode_png(data)
    if pixels.shape[2] == 1:
        pixels = np.repeat(pixels, 3, axis=2)
    return (pixels[:, :, :3].astype(np.float32)) / np.float32(255.0)
