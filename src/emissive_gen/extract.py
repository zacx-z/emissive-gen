"""Stage 3 - isolate the emissive component from the generative output.

``D = max(0, I_gen - alpha * I_base)`` removes everything that is merely the
object's albedo; a soft-knee low-end clamp (design §5.3) purges faint haze so the
non-emitting baseline is *exactly* black, and an optional SAM mask removes glow
on elements that are not lights. All maths operate on the images' stored
(sRGB-encoded) values, matching the thresholds quoted in the design.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from .imageio import luminance


@dataclass
class ExtractParams:
    alpha: float = 1.0            # D = max(0, gen - alpha * base)
    mode: str = "knee"            # "knee" (soft) | "hard" (strict threshold)
    tau_low: float = 0.05         # below: exactly black
    tau_high: float = 0.12        # above: full intensity (knee mode)
    knee_power: float = 1.2       # curve exponent p
    hard_threshold: float = 0.08  # tau for hard mode
    mask_feather_px: float = 0.0  # Gaussian blur applied to an (optional) SAM mask
    epsilon: float = 1e-4         # values below this are snapped to exactly 0


def difference(gen: np.ndarray, base: Optional[np.ndarray], alpha: float = 1.0) -> np.ndarray:
    if base is None:
        return np.clip(gen, 0, 1).astype(np.float32)
    if base.shape != gen.shape:
        base = cv2.resize(base, (gen.shape[1], gen.shape[0]), interpolation=cv2.INTER_AREA)
    return np.clip(gen.astype(np.float32) - alpha * base.astype(np.float32), 0.0, 1.0)


def knee_gain(luma: np.ndarray, tau_low: float, tau_high: float, power: float) -> np.ndarray:
    """Soft-knee gain in [0, 1] for a luma image: 0 below tau_low, 1 above tau_high, curved in between."""
    span = max(tau_high - tau_low, 1e-6)
    gain = np.clip((luma - tau_low) / span, 0.0, 1.0) ** power
    gain[luma <= tau_low] = 0.0
    gain[luma >= tau_high] = 1.0  # exact unity above the knee (float32 pow(1.0, p) is not always 1.0)
    return gain.astype(np.float32)


def soft_knee_clamp(img: np.ndarray, tau_low: float, tau_high: float, power: float, epsilon: float = 1e-4) -> np.ndarray:
    """I_out = max(0, (luma - tau_low) / (tau_high - tau_low))^p * I_in, with an exact black floor."""
    lum = luminance(img)
    out = img * knee_gain(lum, tau_low, tau_high, power)[..., None]
    out[out < epsilon] = 0.0
    return out.astype(np.float32)


def hard_clamp(img: np.ndarray, tau: float, epsilon: float = 1e-4) -> np.ndarray:
    lum = luminance(img)
    out = np.where((lum > tau)[..., None], img, 0.0).astype(np.float32)
    out[out < epsilon] = 0.0
    return out


def apply_mask(img: np.ndarray, mask: np.ndarray, feather_px: float = 0.0) -> np.ndarray:
    m = mask.astype(np.float32)
    if m.ndim == 3:
        m = m[..., 0]
    if m.shape != img.shape[:2]:
        m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    if feather_px > 0:
        m = cv2.GaussianBlur(m, (0, 0), feather_px)
    return (img * m[..., None]).astype(np.float32)


def extract_emissive(gen: np.ndarray, base: Optional[np.ndarray], params: ExtractParams, mask: Optional[np.ndarray] = None
                     ) -> Tuple[np.ndarray, Dict]:
    d = difference(gen, base, params.alpha)
    if params.mode == "hard":
        out = hard_clamp(d, params.hard_threshold, params.epsilon)
    else:
        out = soft_knee_clamp(d, params.tau_low, params.tau_high, params.knee_power, params.epsilon)
    if mask is not None:
        out = apply_mask(out, mask, params.mask_feather_px)
    lum = luminance(out)
    stats = {
        "difference_mean": float(luminance(d).mean()),
        "nonzero_fraction": float((lum > params.epsilon).mean()),
        "nonzero_mean_luma": float(lum[lum > params.epsilon].mean()) if (lum > params.epsilon).any() else 0.0,
        "max_luma": float(lum.max()) if lum.size else 0.0,
        "faint_fraction": float(((lum > 0) & (lum < (params.tau_low if params.mode == "knee" else params.hard_threshold))).mean()),
        "params": asdict(params),
    }
    return out, stats
