"""Generation backends for Stage 2/3: ComfyUI (real) and a deterministic mock (offline)."""
from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Protocol

import cv2
import numpy as np

from ..imageio import read_exr_gray, read_png, write_png8
from ..util import get_logger
from .client import ComfyClient, ComfyUIError
from .graph_builder import EmissiveGraph, GraphParams, build_emissive_extraction_graph, validate_graph


@dataclass
class ViewInputs:
    name: str
    color_png: str
    depth_png: str
    depth_exr: Optional[str] = None
    normal_png: Optional[str] = None


@dataclass
class GenerationResult:
    view: str
    raw_png: str
    mask_png: Optional[str] = None
    seconds: float = 0.0
    prompt_id: Optional[str] = None
    info: Optional[Dict] = None
    direct: bool = False   # True when raw_png already contains ONLY the emissive light on black (no albedo)


ProgressFn = Callable[[int, int, Optional[str]], None]


class GenerationBackend(Protocol):
    name: str

    def preflight(self, need_normal: bool = False, need_style: bool = False, need_sam: bool = False) -> List[str]: ...

    def generate(self, view: ViewInputs, out_dir: str, prompt: str, negative: str, style_ref: Optional[str],
                 seed: int, on_progress: Optional[ProgressFn] = None) -> GenerationResult: ...


# ----------------------------------------------------------------------------
# ComfyUI
# ----------------------------------------------------------------------------
class ComfyBackend:
    name = "comfy"

    def __init__(self, client: ComfyClient, params: GraphParams, use_sam: bool = False, timeout: float = 3600.0,
                 generation_size: Optional[tuple] = None):
        self.client = client
        self.params = params
        self.use_sam = use_sam
        self.timeout = timeout
        self.generation_size = generation_size
        self._object_info: Optional[dict] = None

    def object_info(self) -> dict:
        if self._object_info is None:
            self._object_info = self.client.object_info()
        return self._object_info

    def preflight(self, need_normal: bool = False, need_style: bool = False, need_sam: bool = False) -> List[str]:
        """Validate the graph structure against the server. Returns a list of problems."""
        try:
            self.client.ping()
        except ComfyUIError as exc:
            return [str(exc)]
        graph = build_emissive_extraction_graph("preflight.png", "preflight.png", self.params, normal_image="n.png" if need_normal else None,
                                                style_ref_image="s.png" if need_style else None, use_sam=need_sam or self.use_sam,
                                                generation_size=self.generation_size)
        _, problems = validate_graph(graph.graph, self.object_info(), autofix=True)
        return problems

    def generate(self, view: ViewInputs, out_dir: str, prompt: str, negative: str, style_ref: Optional[str],
                 seed: int, on_progress: Optional[ProgressFn] = None) -> GenerationResult:
        logger = get_logger()
        os.makedirs(out_dir, exist_ok=True)
        t0 = time.time()
        p = self.params
        p.prompt = prompt
        p.negative_prompt = negative
        p.seed = int(seed)
        p.filename_prefix = f"emissive_{view.name}"

        color_name = self.client.upload_image(view.color_png, subfolder="emissive_gen")
        depth_name = self.client.upload_image(view.depth_png, subfolder="emissive_gen")
        normal_name = self.client.upload_image(view.normal_png, subfolder="emissive_gen") if (view.normal_png and p.secondary_controlnet) else None
        style_name = self.client.upload_image(style_ref, subfolder="emissive_gen") if style_ref else None

        graph: EmissiveGraph = build_emissive_extraction_graph(color_name, depth_name, p, normal_image=normal_name, style_ref_image=style_name,
                                                               use_sam=self.use_sam, generation_size=self.generation_size)
        fixed, problems = validate_graph(graph.graph, self.object_info(), autofix=True)
        if problems:
            raise ComfyUIError("ComfyUI graph is not valid for this server:\n - " + "\n - ".join(problems))
        logger.debug(f"[{view.name}] graph: {len(fixed)} nodes")
        prompt_id = self.client.queue_prompt(fixed)
        logger.info(f"[{view.name}] queued prompt {prompt_id}")
        history = self.client.wait_for_prompt(prompt_id, timeout=self.timeout, on_progress=on_progress)
        images = ComfyClient.output_images(history)
        raw_png = mask_png = None
        for img in images:
            if img.get("type", "output") != "output":
                continue
            dest = os.path.join(out_dir, f"{view.name}_{'mask' if img['node_id'] == graph.mask_node_id else 'raw'}.png")
            self.client.download(img["filename"], img.get("subfolder", ""), img.get("type", "output"), dest=dest)
            if img["node_id"] == graph.mask_node_id:
                mask_png = dest
            elif raw_png is None or img["node_id"] == graph.raw_node_id:
                raw_png = dest
        if raw_png is None:
            raise ComfyUIError(f"[{view.name}] ComfyUI finished but produced no output image")
        return GenerationResult(view.name, raw_png, mask_png, time.time() - t0, prompt_id, {"nodes": len(fixed)})


# ----------------------------------------------------------------------------
# Mock backend (no GPU / no ComfyUI): paints synthetic neon strokes on the object.
# ----------------------------------------------------------------------------
NEON_PALETTE = [
    (0.1, 0.9, 1.0),  # cyan
    (1.0, 0.15, 0.8),  # magenta
    (0.2, 1.0, 0.4),  # green
    (1.0, 0.5, 0.1),  # orange
    (0.4, 0.4, 1.0),  # blue
]


class MockBackend:
    """Produces plausible 'generated' images (albedo + synthetic glow) for testing the rest of the pipeline."""

    name = "mock"

    def __init__(self, strength: float = 1.0, strokes: int = 14, direct: bool = False):
        self.strength = strength
        self.strokes = strokes
        self.direct = direct  # emit only the glow on black (like the Gemini 'emissive' mode)

    def preflight(self, **kwargs) -> List[str]:
        return []

    def generate(self, view: ViewInputs, out_dir: str, prompt: str, negative: str, style_ref: Optional[str],
                 seed: int, on_progress: Optional[ProgressFn] = None) -> GenerationResult:
        t0 = time.time()
        os.makedirs(out_dir, exist_ok=True)
        base = read_png(view.color_png)
        h, w = base.shape[:2]
        rng = np.random.default_rng(int(hashlib.md5(f"{view.name}:{seed}".encode()).hexdigest()[:8], 16))
        # silhouette: pixels with geometry (depth < 1)
        if view.depth_exr and os.path.exists(view.depth_exr):
            sil = read_exr_gray(view.depth_exr) < 0.9999
        else:
            d = read_png(view.depth_png)[..., 0]
            sil = d > 0.02 if d.max() < 0.99 else d < 0.98  # inverted or not
        sil = cv2.resize(sil.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST) > 0.5
        layer = np.zeros((h, w, 3), np.float32)
        ys, xs = np.nonzero(sil)
        if len(ys) == 0:
            ys, xs = np.array([h // 2]), np.array([w // 2])
        for i in range(self.strokes):
            color = np.array(NEON_PALETTE[rng.integers(len(NEON_PALETTE))], np.float32) * rng.uniform(0.6, 1.0, 3)
            if rng.random() < 0.5:
                # a straight strip (LED conduit)
                x0, y0 = int(rng.choice(xs)), int(rng.choice(ys))
                length = int(rng.integers(h // 8, h // 3))
                angle = rng.choice([0, np.pi / 2]) + rng.normal(0, 0.15)
                x1, y1 = int(x0 + length * np.cos(angle)), int(y0 + length * np.sin(angle))
                cv2.line(layer, (x0, y0), (x1, y1), color.tolist(), int(rng.integers(2, 7)), cv2.LINE_AA)
            else:
                # a glowing panel
                x0, y0 = int(rng.choice(xs)), int(rng.choice(ys))
                bw, bh = int(rng.integers(w // 20, w // 8)), int(rng.integers(h // 30, h // 12))
                cv2.rectangle(layer, (x0, y0), (x0 + bw, y0 + bh), color.tolist(), -1)
        glow = cv2.GaussianBlur(layer, (0, 0), max(3.0, w / 200.0)) * 0.9 + layer
        glow *= sil[..., None]
        if self.direct:
            gen = np.clip(glow * self.strength, 0.0, 1.0)
        else:
            # slight diffuse shading differences exercise the difference/knee maths
            shading = 0.88 + 0.1 * np.clip(read_png(view.depth_png)[..., :3], 0, 1)
            gen = np.clip(base * shading + glow * self.strength, 0.0, 1.0)
        raw_png = write_png8(os.path.join(out_dir, f"{view.name}_raw.png"), gen)
        return GenerationResult(view.name, raw_png, None, time.time() - t0, None, {"backend": "mock"}, direct=self.direct)
