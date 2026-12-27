"""Image I/O helpers (PNG 8/16-bit, OpenEXR, numpy) and colour-space conversions.

Conventions used throughout the pipeline:
* Arrays are top-down ``float32`` with shape ``(H, W, 3)`` and values in ``[0, 1]``
  (linear radiance for scene data, sRGB-encoded for display data such as the
  diffusion outputs and the final 16-bit PNG).
* ``read_png`` returns the *stored* values (sRGB-encoded for 8/16-bit PNGs); use
  :func:`srgb_to_linear` when linear light is required.
* EXR files are always linear scene-referred and are written/read losslessly.
"""
from __future__ import annotations

import os
from typing import Tuple

import cv2
import numpy as np

try:  # OpenEXR is optional at import time but required for EXR I/O
    import OpenEXR
except ImportError:  # pragma: no cover
    OpenEXR = None


# ----------------------------------------------------------------------------
# Colour conversions
# ----------------------------------------------------------------------------
def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float32), 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055).astype(np.float32)


def luminance(rgb: np.ndarray) -> np.ndarray:
    return (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).astype(np.float32)


# ----------------------------------------------------------------------------
# PNG
# ----------------------------------------------------------------------------
def read_png(path: str) -> np.ndarray:
    """Read a PNG/JPEG into float32 RGB [0,1] (stored values, no colour management)."""
    data = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if data is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    if data.ndim == 2:
        data = np.repeat(data[..., None], 3, axis=2)
    if data.dtype == np.uint8:
        out = data.astype(np.float32) / 255.0
    elif data.dtype == np.uint16:
        out = data.astype(np.float32) / 65535.0
    else:
        out = data.astype(np.float32)
    if out.shape[2] == 4:
        out = out[..., :3]
    elif out.shape[2] == 1:
        out = np.repeat(out, 3, axis=2)
    return np.ascontiguousarray(out[..., ::-1])  # BGR -> RGB


def read_mask(path: str) -> np.ndarray:
    """Read a grayscale PNG as a float32 mask [0,1] (H, W)."""
    data = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if data is None:
        raise FileNotFoundError(f"Cannot read mask: {path}")
    if data.ndim == 3:
        data = data[..., 0]
    return data.astype(np.float32) / (255.0 if data.dtype == np.uint8 else 65535.0)


def write_mask_png(path: str, mask: np.ndarray) -> str:
    arr = (np.clip(mask, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    cv2.imwrite(path, arr)
    return path


def write_png8(path: str, rgb: np.ndarray) -> str:
    arr = (np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    cv2.imwrite(path, arr[..., ::-1])  # RGB -> BGR
    return path


def write_png16(path: str, rgb: np.ndarray) -> str:
    arr = (np.clip(rgb, 0.0, 1.0) * 65535.0 + 0.5).astype(np.uint16)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    cv2.imwrite(path, arr[..., ::-1])  # RGB -> BGR
    return path


# ----------------------------------------------------------------------------
# EXR
# ----------------------------------------------------------------------------
def _require_openexr():
    if OpenEXR is None:
        raise ImportError("The 'OpenEXR' package is required for EXR I/O (pip install OpenEXR)")


def read_exr(path: str) -> np.ndarray:
    """Read an EXR into float32 (H, W, 3). Missing channels are filled with zeros."""
    _require_openexr()
    f = OpenEXR.File(path, separate_channels=True)
    chans = f.channels()
    if "R" in chans:
        h, w = chans["R"].pixels.shape
    else:
        any_c = next(iter(chans.values()))
        h, w = any_c.pixels.shape
    out = np.zeros((h, w, 3), dtype=np.float32)
    for i, name in enumerate("RGB"):
        if name in chans:
            out[..., i] = chans[name].pixels
    return out


def read_exr_gray(path: str) -> np.ndarray:
    """Read the first (or R) channel of an EXR as float32 (H, W)."""
    _require_openexr()
    f = OpenEXR.File(path, separate_channels=True)
    chans = f.channels()
    ch = chans.get("R") or next(iter(chans.values()))
    return np.asarray(ch.pixels, dtype=np.float32)


def write_exr(path: str, rgb: np.ndarray, half: bool = False) -> str:
    """Write a float32 (H, W, 3) array to a (lossless) EXR file."""
    _require_openexr()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    rgb = np.ascontiguousarray(rgb, dtype=np.float32)
    pixels = rgb.astype(np.float16) if half else rgb
    part = OpenEXR.Part({"compression": OpenEXR.ZIP_COMPRESSION},
                        {name: np.ascontiguousarray(pixels[..., i]) for i, name in enumerate("RGB")})
    OpenEXR.File([part]).write(path)
    return path


def image_size(path: str) -> Tuple[int, int]:
    data = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if data is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    h, w = data.shape[:2]
    return w, h


def resize(rgb: np.ndarray, width: int, height: int, interpolation=cv2.INTER_AREA) -> np.ndarray:
    """Resize (H, W) or (H, W, C) images; the number of dimensions is preserved."""
    rgb = np.asarray(rgb)
    if rgb.shape[0] == height and rgb.shape[1] == width:
        return rgb
    out = cv2.resize(rgb, (width, height), interpolation=interpolation)
    if rgb.ndim == 3 and out.ndim == 2:  # cv2 drops a trailing singleton channel
        out = out[..., None]
    return out
