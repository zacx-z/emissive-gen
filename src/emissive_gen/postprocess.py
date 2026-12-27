"""Stage 5 - post-processing, export and QA of the baked emissive maps.

* Mask to the UV island layout (no glow bleed into empty UV space).
* Dilate island colours into the UV gutters (nearest-pixel jump flood) so mipmaps
  never sample black next to glowing edges.
* Export 16-bit PNG (sRGB-encoded) and 32-bit linear EXR.
* Compute QA metrics from the design's validation table.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .imageio import linear_to_srgb, luminance, read_mask, write_exr, write_png16, write_png8
from .util import get_logger


@dataclass
class PostParams:
    bleed_px: int = 16
    normalize: bool = False              # scale so the max luminance becomes 1.0
    png_encoding: str = "srgb"           # "srgb" (display-referred, default for engine sRGB textures) | "linear"
    formats: Tuple[str, ...] = ("png16", "exr")
    exr_half: bool = False
    black_tau: float = 0.05              # luma (linear) below which a texel counts as black
    min_black_fraction: float = 0.7      # QA: fraction of island texels that must be black
    max_faint_fraction: float = 0.015    # QA: luma noise (0 < L < tau) tolerance
    seam_variance_threshold: float = 0.15
    preview: bool = True
    # Final black clamp of the *baked* map (haze introduced by multi-view blending / silhouette filtering)
    final_clamp: bool = True
    clamp_tau_low: float = 0.05
    clamp_tau_high: float = 0.12
    clamp_power: float = 1.2
    # Optional seam feathering (design §7): blend both sides of glowing UV seams toward their mean
    seam_blend_px: int = 0
    seam_blend_strength: float = 0.5


@dataclass
class ObjectResult:
    name: str
    emissive_png: Optional[str] = None
    emissive_exr: Optional[str] = None
    preview_png: Optional[str] = None
    metadata: Dict = field(default_factory=dict)
    qa: Dict = field(default_factory=dict)


def dilate_into_gutters(img: np.ndarray, island: np.ndarray, margin: float) -> np.ndarray:
    """Copy each island texel's colour to the nearest empty texels within ``margin`` pixels.

    Uses ``cv2.distanceTransformWithLabels`` (nearest-zero-pixel labels) as a one-pass
    jump flood. Island texels are returned unchanged.
    """
    island = island.astype(np.uint8)
    if margin <= 0 or island.sum() == 0:
        return img.copy()
    dist, labels = cv2.distanceTransformWithLabels(1 - island, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(island)
    idx = np.clip(labels - 1, 0, len(ys) - 1)
    nearest = img[ys[idx], xs[idx]]
    out = img.copy()
    region = (island == 0) & (dist <= margin)
    out[region] = nearest[region]
    return out


def seam_variance(img_linear: np.ndarray, pairs: List, island: Optional[np.ndarray] = None, tau: float = 0.02) -> Dict:
    """Mean relative luminance difference across UV seam sample pairs that carry glow."""
    if not pairs:
        return {"seam_variance": 0.0, "seam_pairs_glow": 0}
    h, w = img_linear.shape[:2]
    lum = luminance(img_linear)
    rel = []
    for (ua, va), (ub, vb) in pairs:
        a, b = _pair_pixels(img_linear.shape, (ua, va), (ub, vb))
        if island is not None and not (island[a] and island[b]):
            continue
        va_, vb_ = float(lum[a]), float(lum[b])
        if max(va_, vb_) <= tau:
            continue
        rel.append(abs(va_ - vb_) / (max(va_, vb_) + 1e-3))
    return {"seam_variance": float(np.mean(rel)) if rel else 0.0, "seam_pairs_glow": len(rel)}


def _pair_pixels(shape, uv_a, uv_b):
    h, w = shape[:2]
    a = (int(np.clip((1 - uv_a[1]) * h - 0.5, 0, h - 1)), int(np.clip(uv_a[0] * w - 0.5, 0, w - 1)))
    b = (int(np.clip((1 - uv_b[1]) * h - 0.5, 0, h - 1)), int(np.clip(uv_b[0] * w - 0.5, 0, w - 1)))
    return a, b


def seam_blend(img_linear: np.ndarray, pairs: List, island: np.ndarray, radius: int, strength: float = 0.5,
               tau: float = 0.02) -> np.ndarray:
    """Heuristic seam feathering: pull both sides of every glowing seam sample toward their mean.

    A disc of ``radius`` pixels around each sample is blended (by ``strength``) toward the mean colour of
    the pair, which softens visible discontinuities between UV islands.
    """
    if radius <= 0 or not pairs:
        return img_linear
    lum = luminance(img_linear)
    target = np.zeros_like(img_linear)
    weight = np.zeros(img_linear.shape[:2], np.float32)
    for (ua, va), (ub, vb) in pairs:
        a, b = _pair_pixels(img_linear.shape, (ua, va), (ub, vb))
        if not (island[a] and island[b]):
            continue
        if max(lum[a], lum[b]) <= tau:
            continue
        mean = (img_linear[a] + img_linear[b]) / 2.0
        for (y, x) in (a, b):
            disc = np.zeros_like(weight)
            cv2.circle(disc, (x, y), radius, 1.0, -1)
            target += disc[..., None] * mean
            weight += disc
    alpha = np.clip(weight, 0.0, 1.0) * strength
    out = img_linear * (1 - alpha[..., None]) + target / np.maximum(weight, 1e-6)[..., None] * alpha[..., None]
    out[weight <= 0] = img_linear[weight <= 0]
    return out.astype(np.float32)


def qa_metrics(img_linear: np.ndarray, island: np.ndarray, params: PostParams, coverage: Optional[np.ndarray] = None,
               seam_pairs: Optional[List] = None, bake_info: Optional[Dict] = None) -> Dict:
    isl = island > 0.5
    n = max(int(isl.sum()), 1)
    # Metrics are computed on the display-referred (sRGB-encoded) luma, the same space as the
    # extraction thresholds (tau_low / hard_threshold), so the numbers are directly comparable.
    lum = luminance(linear_to_srgb(np.clip(img_linear, 0.0, 1.0)))
    black = float(((lum < params.black_tau) & isl).sum() / n)
    faint = float(((lum > 0) & (lum < params.black_tau) & isl).sum() / n)
    nz = float(((lum > 0.01) & isl).sum() / n)
    qa = {
        "black_fraction": round(black, 4),
        "non_zero_pixel_percentage": round(nz * 100.0, 2),
        "faint_fraction": round(faint, 4),
        "max_luminance": float(luminance(img_linear).max()) if img_linear.size else 0.0,
        "island_texels": int(isl.sum()),
        "warnings": [],
    }
    if black < params.min_black_fraction:
        qa["warnings"].append(f"only {black:.1%} of UV texels are black (< {params.min_black_fraction:.0%}); "
                              "consider raising --tau-low or using --sam")
    if faint > params.max_faint_fraction:
        qa["warnings"].append(f"{faint:.1%} of texels are faint haze (0 < L < {params.black_tau}); consider re-clamping")
    if coverage is not None:
        qa["zero_coverage_fraction"] = bake_info.get("zero_coverage_fraction") if bake_info else None
        if bake_info and bake_info.get("zero_coverage_fraction", 0) > 0.25:
            qa["warnings"].append(f"{bake_info['zero_coverage_fraction']:.1%} of UV texels are not visible from any camera "
                                  "(enclosed geometry, or try --views 10/14)")
    if seam_pairs is not None:
        sv = seam_variance(img_linear, seam_pairs, isl)
        qa.update(sv)
        if sv["seam_variance"] > params.seam_variance_threshold and sv["seam_pairs_glow"] > 20:
            qa["warnings"].append(f"seam variance {sv['seam_variance']:.2f} exceeds {params.seam_variance_threshold}")
    return qa


def process_object(name: str, raw_npy: str, island_png: str, out_dir: str, params: PostParams,
                   coverage_npy: Optional[str] = None, seam_pairs: Optional[List] = None, bake_info: Optional[Dict] = None,
                   asset_id: str = "asset") -> ObjectResult:
    logger = get_logger()
    raw = np.load(raw_npy).astype(np.float32)
    if raw.ndim == 3 and raw.shape[2] == 4:
        raw = raw[..., :3]
    island = read_mask(island_png)
    if island.shape != raw.shape[:2]:
        island = cv2.resize(island, (raw.shape[1], raw.shape[0]), interpolation=cv2.INTER_NEAREST)
    coverage = np.load(coverage_npy) if coverage_npy and os.path.exists(coverage_npy) else None

    img = raw * (island > 0.5)[..., None]       # glow bleed on empty UV space -> 0
    img = np.clip(img, 0.0, None)
    if params.final_clamp:
        # Apply the soft knee on the display-referred luma (same space as the extraction thresholds)
        # while preserving HDR values above 1.0.
        from .extract import knee_gain
        luma_enc = luminance(linear_to_srgb(np.clip(img, 0.0, 1.0)))
        img = img * knee_gain(luma_enc, params.clamp_tau_low, params.clamp_tau_high, params.clamp_power)[..., None]
    if params.seam_blend_px > 0 and seam_pairs:
        img = seam_blend(img, seam_pairs, island > 0.5, params.seam_blend_px, params.seam_blend_strength) * (island > 0.5)[..., None]
    peak = float(luminance(img).max()) if img.size else 0.0
    scale = 1.0
    if params.normalize and peak > 1e-6:
        scale = 1.0 / peak
        img *= scale
    qa = qa_metrics(img, island, params, coverage, seam_pairs, bake_info)
    qa["seam_variance_pre"] = qa.get("seam_variance")
    for w in qa["warnings"]:
        logger.warning(f"[{name}] {w}")

    bled = dilate_into_gutters(img, island, params.bleed_px)

    res = ObjectResult(name)
    stem = os.path.join(out_dir, f"{asset_id}_{name}_emissive" if name != asset_id else f"{asset_id}_emissive")
    h, w = img.shape[:2]
    if "png16" in params.formats:
        png = linear_to_srgb(bled) if params.png_encoding == "srgb" else np.clip(bled, 0.0, 1.0)
        res.emissive_png = write_png16(stem + ".png", png)
    if "exr" in params.formats:
        res.emissive_exr = write_exr(stem + ".exr", bled, half=params.exr_half)
    if params.preview:
        res.preview_png = write_png8(stem + "_preview.png", linear_to_srgb(np.clip(bled, 0, 1)))
    res.metadata = {
        "dimensions": [w, h],
        "bit_depth": 16 if res.emissive_png else 32,
        "channels": "RGB",
        "colorspace": {"png": "sRGB" if params.png_encoding == "srgb" else "linear", "exr": "linear"},
        "non_zero_pixel_percentage": qa["non_zero_pixel_percentage"],
        "black_fraction": qa["black_fraction"],
        "max_luminance_raw": peak,
        "max_luminance_normalized": float(luminance(bled).max()) if bled.size else 0.0,
        "normalized": bool(params.normalize),
        "bleed_px": params.bleed_px,
    }
    res.qa = qa
    return res
