"""Gemini ("Nano Banana") image generation backend - no ComfyUI or local models required.

Uses Google's ``generativelanguage`` REST API (``generateContent`` with inline images) via
``requests`` - no SDK dependency. The configured model receives the unlit albedo view, its
depth and normal maps (and optionally a style reference) and is instructed to either paint
*only* the emissive elements on pure black (``emissive`` mode, default) or to repaint the
object with glow added (``repaint`` mode, followed by the difference extraction used for
ComfyUI output).
"""
from __future__ import annotations

import base64
import json
import mimetypes
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import requests

from .imageio import read_exr_gray, read_png, resize, write_png8
from .util import get_logger
from .comfy.backends import GenerationResult, ProgressFn, ViewInputs

GEMINI_DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
# "Nano Banana Pro". Pass --gemini-model to use another image model (e.g. gemini-2.5-flash-image,
# or whatever `emissive doctor --backend gemini` lists for your key).
DEFAULT_GEMINI_MODEL = "gemini-3-pro-image-preview"

DIRECT_INSTRUCTION = """You are producing an EMISSIVE (glow) texture pass for a 3D game asset photographed with an orthographic camera on a black background.
Image 1 is the object's unlit base colour. Image 2 is its depth map (brighter = closer to the camera). Image 3 is its surface normal map.
Draw the glowing, light-emitting elements that should exist on this object and output them as a new image with EXACTLY the same size, framing, camera, silhouette, position and scale as image 1.
The object's silhouette is exactly the non-black area of image 1: ALL glow must stay INSIDE that outline, attached to the object's own parts - never floating in the background, never beyond the outline, and never re-scaling or shifting the object.
Everything that does not emit light must be pure black (RGB 0, 0, 0): the surface itself, the background, everything. Only the light sources and their soft local light falloff may be visible.
Style: {prompt}. Density: {density}.
{style_sentence}{negative_sentence}Rules: place glow along the object's panel lines, seams, vents, apertures and machinery so it reads as part of the object (for example a strip of light on a recessed slot, lights on the ends of a part, a glowing seam along an edge). Use saturated neon colours with a bright core and soft falloff. No environment lighting, no shadows, no reflections, no text."""

REPAINT_INSTRUCTION = """You are adding EMISSIVE (glow) elements to a 3D game asset photographed with an orthographic camera on a black background.
Image 1 is the object's unlit base colour. Image 2 is its depth map (brighter = closer). Image 3 is its surface normal map.
Repaint image 1: add the glowing elements described below onto the object while keeping the object's base colours, silhouette, framing, position, scale and black background EXACTLY the same.
Only add emissive light - do not change the diffuse shading, do not add scene lighting, do not move, rotate, scale or crop the object.
Style: {prompt}. Density: {density}.
{style_sentence}{negative_sentence}Use saturated neon colours with a bright core and soft falloff."""

RETRY_SUFFIX = ("\n\nIMPORTANT: your previous attempt was rejected ({reason}). "
                "This time keep image 1's object outline, position and scale pixel-identical and put ALL glow strictly inside that outline, "
                "attached to the object's own parts; everything else must be pure black.")

STYLE_SENTENCE = ("Image {n} is a STYLE REFERENCE: match its colour palette, glow style and motifs, but do not copy its framing or content.\n")
STYLE_SENTENCE_MULTI = ("Images {a}-{b} are STYLE REFERENCES: match their colour palette, glow style and motifs, but do not copy their framing or content.\n")
NEGATIVE_SENTENCE = "Avoid: {negative}.\n"


class GeminiError(RuntimeError):
    pass


@dataclass
class GeminiParams:
    model: str = DEFAULT_GEMINI_MODEL
    mode: str = "emissive"                      # emissive | repaint
    inputs: Tuple[str, ...] = ("color", "depth", "normal")
    aspect_ratio: str = "1:1"
    image_size: Optional[str] = None           # "1K" | "2K" | "4K" (supported by Nano Banana Pro)
    temperature: Optional[float] = None
    max_retries: int = 3
    min_iou: float = 0.6                        # repaint mode: silhouette IoU below this triggers a retry
    max_spill: float = 0.15                     # emissive mode: fraction of glow outside the object silhouette


KEY_FILE_NAME = ".gemini_key"


def resolve_api_key(api_key: Optional[str] = None, key_file: Optional[str] = None) -> Optional[str]:
    """Key resolution order: explicit flag, $GEMINI_API_KEY, $GOOGLE_API_KEY, ./.gemini_key (gitignored file)."""
    if api_key:
        return api_key.strip()
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        if os.environ.get(var):
            return os.environ[var].strip()
    candidates = [key_file] if key_file else []
    candidates += [os.environ.get("GEMINI_API_KEY_FILE"), KEY_FILE_NAME]
    for path in candidates:
        if path and os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as fh:
                key = fh.read().strip()
            if key:
                get_logger().debug(f"using Gemini API key from {path}")
                return key
    return None


class GeminiClient:
    def __init__(self, api_key: Optional[str] = None, base_url: str = GEMINI_DEFAULT_BASE_URL, timeout: float = 180.0,
                 max_retries: int = 3, key_file: Optional[str] = None):
        self.api_key = resolve_api_key(api_key, key_file)
        if not self.api_key:
            raise GeminiError("No Gemini API key. Pass --gemini-api-key / --gemini-key-file, set GEMINI_API_KEY "
                              f"(or GOOGLE_API_KEY), or put it in ./{KEY_FILE_NAME}.")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.session = requests.Session()

    # ------------------------------------------------------------------ requests
    def _request(self, method: str, path: str, **kwargs) -> dict:
        url = f"{self.base_url}/{path.lstrip('/')}"
        headers = {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}
        attempt = 0
        while True:
            attempt += 1
            try:
                r = self.session.request(method, url, headers=headers, timeout=self.timeout, **kwargs)
            except requests.RequestException as exc:
                if attempt > self.max_retries:
                    raise GeminiError(f"Gemini request failed: {exc}") from exc
                time.sleep(min(2.0 ** attempt, 20.0))
                continue
            if r.status_code == 200:
                return r.json()
            body = r.text[:600]
            if r.status_code in (429, 500, 502, 503, 504) and attempt <= self.max_retries:
                delay = min(2.0 ** attempt, 30.0)
                get_logger().warning(f"Gemini HTTP {r.status_code}, retrying in {delay:.0f}s ({attempt}/{self.max_retries})")
                time.sleep(delay)
                continue
            raise GeminiError(f"Gemini HTTP {r.status_code}: {body}")

    def models(self) -> List[dict]:
        return self._request("GET", "models").get("models", [])

    def image_models(self) -> List[str]:
        out = []
        for m in self.models():
            name = m.get("name", "")
            if "image" in name.lower() and "generateContent" in m.get("supportedGenerationMethods", []):
                out.append(name.split("/")[-1])
        return sorted(out)

    # ------------------------------------------------------------------ generation
    @staticmethod
    def build_request(prompt: str, images: Sequence[Tuple[bytes, str]], aspect_ratio: str = "1:1",
                      image_size: Optional[str] = None, temperature: Optional[float] = None) -> dict:
        parts: List[dict] = [{"text": prompt}]
        for data, mime in images:
            parts.append({"inlineData": {"mimeType": mime, "data": base64.b64encode(data).decode("ascii")}})
        gen_config: Dict[str, dict] = {"imageConfig": {"aspectRatio": aspect_ratio}}
        if image_size:
            gen_config["imageConfig"]["imageSize"] = image_size
        if temperature is not None:
            gen_config["temperature"] = temperature
        return {"contents": [{"role": "user", "parts": parts}], "generationConfig": gen_config}

    def generate_image(self, prompt: str, images: Sequence[Tuple[bytes, str]], aspect_ratio: str = "1:1",
                       image_size: Optional[str] = None, temperature: Optional[float] = None) -> Tuple[bytes, Optional[str], dict]:
        """Return (png_bytes, model_text, usage_metadata) for the first image part in the response."""
        body = self.build_request(prompt, images, aspect_ratio, image_size, temperature)
        js = self._request("POST", f"models/{self.model}:generateContent", data=json.dumps(body))
        return self.parse_response(js)

    @staticmethod
    def parse_response(js: dict) -> Tuple[bytes, Optional[str], dict]:
        cands = js.get("candidates") or []
        if not cands:
            raise GeminiError(f"Gemini returned no candidates: {json.dumps(js.get('error') or js.get('promptFeedback') or js)[:400]}")
        cand = cands[0]
        parts = (cand.get("content") or {}).get("parts") or []
        image_bytes, text = None, None
        for p in parts:
            inline = p.get("inlineData") or p.get("inline_data")
            if inline and inline.get("data"):
                image_bytes = base64.b64decode(inline["data"])
            elif p.get("text"):
                text = p["text"]
        if image_bytes is None:
            reason = cand.get("finishReason") or (js.get("promptFeedback") or {}).get("blockReason")
            raise GeminiError(f"Gemini response contained no image (finishReason={reason}). {text or ''}".strip())
        return image_bytes, text, js.get("usageMetadata", {})


class GeminiBackend:
    name = "gemini"

    def __init__(self, client: GeminiClient, params: GeminiParams, density: str = "moderate"):
        self.client = client
        self.params = params
        self.density = density

    def preflight(self, **kwargs) -> List[str]:
        problems: List[str] = []
        try:
            available = self.client.image_models()
        except GeminiError as exc:
            return [str(exc)]
        if available and self.params.model not in available:
            problems.append(f"model '{self.params.model}' not listed for this key. Image models available: {available}")
        return problems

    def _instruction(self, prompt: str, negative: Optional[str], style_refs: Sequence[str], retry_reason: Optional[str] = None) -> str:
        tmpl = DIRECT_INSTRUCTION if self.params.mode == "emissive" else REPAINT_INSTRUCTION
        n = len(self.params.inputs)
        if len(style_refs) == 1:
            style_sentence = STYLE_SENTENCE.format(n=n + 1)
        elif len(style_refs) > 1:
            style_sentence = STYLE_SENTENCE_MULTI.format(a=n + 1, b=n + len(style_refs))
        else:
            style_sentence = ""
        text = tmpl.format(prompt=prompt, density=self.density, style_sentence=style_sentence,
                           negative_sentence=NEGATIVE_SENTENCE.format(negative=negative) if negative else "")
        return text + RETRY_SUFFIX.format(reason=retry_reason or "misaligned") if retry_reason else text

    @staticmethod
    def _read(path: str) -> Tuple[bytes, str]:
        mime = mimetypes.guess_type(path)[0] or "image/png"
        with open(path, "rb") as fh:
            return fh.read(), mime

    def _images(self, view: ViewInputs, style_refs: Sequence[str]) -> List[Tuple[bytes, str]]:
        paths = {"color": view.color_png, "depth": view.depth_png, "normal": view.normal_png}
        out = []
        for key in self.params.inputs:
            p = paths.get(key)
            if p and os.path.exists(p):
                out.append(self._read(p))
            elif key in paths:
                get_logger().warning(f"[{view.name}] pass '{key}' not available, sending without it")
        for ref in style_refs:
            if ref and os.path.exists(ref):
                out.append(self._read(ref))
        return out

    def _framing_score(self, raw: np.ndarray, view: ViewInputs) -> Tuple[str, float]:
        """Compare the generated image with the depth silhouette: 'iou' (repaint) or 'spill' (emissive) in [0, 1]."""
        if not view.depth_exr or not os.path.exists(view.depth_exr):
            return "unavailable", 1.0
        depth_sil = resize(read_exr_gray(view.depth_exr)[..., None], raw.shape[1], raw.shape[0])[..., 0] < 0.9999
        gen_sil = raw.max(axis=2) > 0.02
        if self.params.mode == "emissive":
            n = int(gen_sil.sum())
            return "spill", float((gen_sil & ~depth_sil).sum() / n) if n else 1.0
        inter = int((gen_sil & depth_sil).sum())
        union = int((gen_sil | depth_sil).sum())
        return "iou", float(inter / union) if union else 0.0

    def generate(self, view: ViewInputs, out_dir: str, prompt: str, negative: str, style_ref: Optional[str],
                 seed: int, on_progress: Optional[ProgressFn] = None) -> GenerationResult:
        logger = get_logger()
        os.makedirs(out_dir, exist_ok=True)
        t0 = time.time()
        style_refs = [style_ref] if isinstance(style_ref, str) else list(style_ref or [])
        style_refs = [r for r in style_refs if r]
        images = self._images(view, style_refs)
        retry_reason = None
        for attempt in range(2):
            text = self._instruction(prompt, negative, style_refs, retry_reason)
            png, model_text, usage = self.client.generate_image(text, images, self.params.aspect_ratio, self.params.image_size,
                                                                 self.params.temperature)
            raw_png = write_png8(os.path.join(out_dir, f"{view.name}_raw.png"), read_png_bytes(png))
            raw = read_png(raw_png)
            metric, score = self._framing_score(raw, view)
            ok = (score >= self.params.min_iou) if metric == "iou" else (score <= self.params.max_spill)
            logger.info(f"   [{view.name}] {len(images)} reference images -> {raw.shape[1]}x{raw.shape[0]} in {time.time() - t0:.1f}s "
                        f"({metric}={score:.3f}{'' if ok else ' -> retrying'})")
            if ok or attempt == 1 or metric == "unavailable":
                break
            retry_reason = (f"{score:.0%} of the glow escaped outside the object's silhouette" if metric == "spill"
                            else f"the object's silhouette changed (IoU {score:.2f})")
        if on_progress:
            on_progress(1, 1, view.name)
        return GenerationResult(view.name, raw_png, None, time.time() - t0, None,
                                {"backend": "gemini", "model": self.params.model, "framing_metric": metric, "framing_score": round(score, 4),
                                 "framing_ok": bool(ok), "usage": usage, "model_text": model_text},
                                direct=self.params.mode == "emissive")


def read_png_bytes(data: bytes) -> np.ndarray:
    """Decode PNG/JPEG bytes into float32 RGB [0,1]."""
    import cv2
    arr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise GeminiError("Gemini returned image data that could not be decoded")
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    if arr.dtype == np.uint16:
        arr = (arr.astype(np.float32) / 65535.0 * 255.0).astype(np.uint8)
    if arr.shape[2] == 4:
        arr = arr[..., :3]
    return np.ascontiguousarray(arr[..., ::-1].astype(np.float32) / 255.0)


def silhouette_from_depth(depth_exr: str, width: int, height: int) -> Optional[np.ndarray]:
    """Object silhouette (1 inside, 0 background) from a depth EXR, or None."""
    if not depth_exr or not os.path.exists(depth_exr):
        return None
    return (resize(read_exr_gray(depth_exr)[..., None], width, height)[..., 0] < 0.9999).astype(np.float32)
