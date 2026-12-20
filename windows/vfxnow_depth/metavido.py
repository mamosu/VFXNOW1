"""Metavido frame encoding (port of VFXNOW's Shaders.metal / keijiro's Metavido).

Frame layout (1920x1080, as seen in the video file):

    +-----+-----+  C: color, the full 16:9 picture squeezed into 960x1080
    |  Z  |     |  Z: depth, hue-encoded, 960x540
    +-----+  C  |  S: person stencil (red channel), 960x540
    | S/M |     |  M: metadata barcode (blue channel), bottom-left corner
    +-----+-----+

Metadata: 12 float32 values, one 8-px-wide column each, 32 bits per value
stacked upward from the bottom edge in 8x8 blocks (bit 0 at the bottom).
"""

from __future__ import annotations

import math
import random

import cv2
import numpy as np

FRAME_W, FRAME_H = 1920, 1080
HALF_W, HALF_H = FRAME_W // 2, FRAME_H // 2

DEPTH_HUE_MARGIN = 0.01
DEPTH_HUE_PADDING = 0.01


# ---------------------------------------------------------------------------
# Depth <-> hue
# ---------------------------------------------------------------------------

def encode_depth(depth: np.ndarray, near: float, far: float) -> np.ndarray:
    """Meters (HxW float32) -> RGB float32 in [0, 1] (HxWx3)."""
    d = (depth.astype(np.float32) - near) / (far - near)
    d = d * (1 - DEPTH_HUE_PADDING * 2) + DEPTH_HUE_PADDING
    d = np.clip(d, 0, 1) * (1 - DEPTH_HUE_MARGIN * 2) + DEPTH_HUE_MARGIN
    h = d * 6 - 2
    r = np.clip(np.abs(h - 1) - 1, 0, 1)
    g = np.clip(2 - np.abs(h), 0, 1)
    b = np.clip(2 - np.abs(h - 2), 0, 1)
    return np.stack([r, g, b], axis=-1)


def decode_depth(rgb: np.ndarray, near: float, far: float) -> np.ndarray:
    """RGB float in [0, 1] (...x3) -> meters. Used by tests."""
    rgb = rgb.astype(np.float32)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    minc = np.minimum(np.minimum(r, g), b)
    maxc = np.maximum(np.maximum(r, g), b)
    div = 1 / (6 * np.maximum(maxc - minc, 1e-5))
    hr = (g - b) * div
    hg = 1.0 / 3 + (b - r) * div
    hb = 2.0 / 3 + (r - g) * div
    inner = np.where(g < b, hb, hg)
    d = np.where(r < np.maximum(g, b), inner, hr)
    hue = np.mod(d + 1 - DEPTH_HUE_PADDING / 2, 1.0) + DEPTH_HUE_PADDING / 2
    depth = (hue - DEPTH_HUE_MARGIN) / (1 - DEPTH_HUE_MARGIN * 2)
    depth = (depth - DEPTH_HUE_PADDING) / (1 - DEPTH_HUE_PADDING * 2)
    return near + (far - near) * depth


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------

def static_metadata(hfov_degrees: float, near: float, far: float,
                    rng: random.Random | None = None) -> np.ndarray:
    """Fixed camera at the origin with the given horizontal FOV (16:9 frame)."""
    hfov = math.radians(hfov_degrees)
    m00 = 1 / math.tan(hfov / 2)
    m11 = m00 * 16 / 9
    fov = 2 * math.atan(1 / m11)  # vertical FOV, radians (as Metavido stores it)
    h = (rng or random).random()
    return np.array([0, 0, 0,          # position
                     0, 0, 0,          # rotation xyz (identity, w = 1)
                     0, 0, fov,        # center shift x/y, FOV
                     near, far,        # depth range
                     h], dtype=np.float32)


def metadata_mask(values: np.ndarray) -> np.ndarray:
    """12 float32 -> uint8 mask (HALF_H x HALF_W) for the bottom-left quadrant."""
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    mask = np.zeros((HALF_H, HALF_W), dtype=np.uint8)
    for i, word in enumerate(bits):
        x0 = i * 8
        for b in range(32):
            if (int(word) >> b) & 1:
                y1 = HALF_H - b * 8          # rows counted from the bottom
                mask[y1 - 8:y1, x0:x0 + 8] = 255
    return mask


def read_metadata(frame_rgb: np.ndarray) -> np.ndarray:
    """Reads the barcode back from a decoded frame (tests / verification)."""
    blue = frame_rgb[..., 2].astype(np.float32)
    words = np.zeros(12, dtype=np.uint32)
    for i in range(12):
        for b in range(32):
            y1 = FRAME_H - b * 8
            block = blue[y1 - 6:y1 - 2, i * 8 + 2:i * 8 + 6]  # sample block centers
            if block.mean() > 127:
                words[i] |= np.uint32(1 << b)
    return words.view(np.float32)


# ---------------------------------------------------------------------------
# Frame assembly
# ---------------------------------------------------------------------------

def fill_16x9(frame_bgr: np.ndarray) -> np.ndarray:
    """Center-crops and scales any frame to 1920x1080."""
    h, w = frame_bgr.shape[:2]
    s = max(FRAME_W / w, FRAME_H / h)
    nw, nh = max(FRAME_W, round(w * s)), max(FRAME_H, round(h * s))
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    scaled = cv2.resize(frame_bgr, (nw, nh), interpolation=interp)
    x0, y0 = (nw - FRAME_W) // 2, (nh - FRAME_H) // 2
    return scaled[y0:y0 + FRAME_H, x0:x0 + FRAME_W]


def disparity_to_depth(disparity: np.ndarray, lo: float, hi: float,
                       near: float, far: float, invert: bool) -> np.ndarray:
    """Relative inverse depth (bright = near) -> meters between near and far."""
    d = np.clip((disparity - lo) / max(hi - lo, 1e-6), 0, 1)
    if invert:
        d = 1 - d
    return 1 / (1 / far + (1 / near - 1 / far) * d)


def assemble(color_1080_bgr: np.ndarray, depth_m: np.ndarray,
             stencil: np.ndarray | None, metadata: np.ndarray,
             near: float, far: float) -> np.ndarray:
    """Builds one 1920x1080 RGB uint8 Metavido frame.

    color_1080_bgr: 1920x1080 BGR uint8 (already cropped to 16:9)
    depth_m:        any-size float depth in meters (resized to 960x540)
    stencil:        any-size float/uint8 person mask in [0, 1] / [0, 255], or None
    """
    out = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)

    # C: color, squeezed horizontally into the right half
    color = cv2.resize(color_1080_bgr, (HALF_W, FRAME_H), interpolation=cv2.INTER_AREA)
    out[:, HALF_W:] = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)

    # Z: hue-encoded depth, top-left
    z = cv2.resize(depth_m.astype(np.float32), (HALF_W, HALF_H), interpolation=cv2.INTER_LINEAR)
    out[:HALF_H, :HALF_W] = np.round(encode_depth(z, near, far) * 255).astype(np.uint8)

    # S/M: stencil (red) + metadata (blue), bottom-left
    if stencil is not None:
        s = cv2.resize(stencil, (HALF_W, HALF_H), interpolation=cv2.INTER_LINEAR)
        if s.dtype != np.uint8:
            s = np.round(np.clip(s, 0, 1) * 255).astype(np.uint8)
        out[HALF_H:, :HALF_W, 0] = s
    out[HALF_H:, :HALF_W, 2] = metadata_mask(metadata)
    return out
