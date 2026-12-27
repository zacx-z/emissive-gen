"""Pipeline configuration (CLI flags / JSON spec) shared by all stages."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, Optional

from .comfy.graph_builder import DEFAULT_NEGATIVE_PROMPT, GraphParams
from .gemini import GEMINI_DEFAULT_BASE_URL, GeminiParams
from .extract import ExtractParams
from .postprocess import PostParams

DEFAULT_PROMPT = ("cyberpunk luminescent circuit panels, neon cyan LED conduits, glowing warning runes, "
                  "sci-fi engine glow")

DENSITY_QUALIFIERS = {
    "sparse": "sparse - only a few small glowing accents (well under 10% of the object's area), the rest pure black",
    "moderate": "moderate - glowing lines and panels covering roughly 15-30% of the object's area, the rest pure black",
    "dense": "dense - extensive glowing panels, strips and conduits covering most of the object",
}


@dataclass
class PipelineConfig:
    # --- I/O -----------------------------------------------------------------
    input: str = ""
    work_dir: str = "emissive_work"
    output_dir: Optional[str] = None            # final maps (default: <work_dir>/output)
    asset_id: Optional[str] = None
    blender: Optional[str] = None
    factory_startup: bool = True
    log_file: Optional[str] = None
    # --- Stage 1: Blender render rig ------------------------------------------
    views: str = "auto"                           # auto | 6 | 10 | 14 | comma list
    projection: str = "ortho"                     # ortho | perspective
    view_res: int = 1024
    padding: float = 1.08
    uv_mode: str = "smart"                        # keep | smart | force
    uv_layer: Optional[str] = None
    glb_output: Optional[str] = None              # --glb-output: also export a GLB with the emissive map attached
    emission_strength: float = 3.0                # glTF KHR_materials_emissive_strength for --glb-output
    glb_external_maps: bool = False               # GLB output: reference external map files instead of embedding (JSON-only edit)
    glb_map_dir: Optional[str] = None             # --external-maps: directory for the map files (default: next to the GLB)
    glb_map_name: Optional[str] = None            # --external-maps: {asset}/{object} file-name template
    glb_texcoord: Optional[int] = None            # --external-maps: force the UV set (TEXCOORD_n)
    engine: str = "CYCLES"
    device: str = "CPU"
    passes: str = "color,depth,normal,id"
    normal_space: str = "world"                   # world | camera
    depth_invert: bool = True
    adaptive: bool = True
    min_coverage: float = 0.9
    coverage_gain: float = 0.02            # add diagonals only if they raise coverage by this much
    coverage_samples: int = 10000
    # --- Stage 2/3: generation + extraction -------------------------------------
    backend: str = "comfy"                        # comfy | mock | gemini
    comfy_url: str = os.environ.get("COMFY_URL", "http://127.0.0.1:8188")
    # Gemini ("Nano Banana") backend - hosted image generation with an API key, no local models
    gemini: GeminiParams = field(default_factory=GeminiParams)
    gemini_api_key: Optional[str] = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    gemini_base_url: str = GEMINI_DEFAULT_BASE_URL
    silhouette_mask: bool = True                  # restrict per-view glow to the object silhouette (depth pass)
    gemini_consistency: bool = True
    gemini_plan: bool = True                      # per-view vision planning call (skip views with nothing to light)
    mock_direct: bool = False                     # mock backend emits only glow on black (tests the Gemini-style path)
    prompt: str = DEFAULT_PROMPT
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT
    style_ref: Optional[str] = None
    density: str = "moderate"                     # sparse | moderate | dense
    use_sam: bool = False
    gen_res: Optional[int] = None                 # generation size (None = view_res)
    timeout: float = 3600.0
    graph: GraphParams = field(default_factory=GraphParams)
    extract: ExtractParams = field(default_factory=ExtractParams)
    # --- Stage 4: bake ------------------------------------------------------------
    texture_resolution: int = 2048
    gamma: float = 2.0
    depth_epsilon: float = 0.01
    bake_device: str = "CPU"
    bake_samples: int = 1
    coverage_res: int = 0
    seam_samples: int = 4000
    seam_blend_px: int = 0                 # feather glowing UV seams (0 = off)
    save_blend: bool = False
    # --- Stage 5: post ---------------------------------------------------------------
    post: PostParams = field(default_factory=PostParams)

    # --------------------------------------------------------------------
    def __post_init__(self):
        if not self.comfy_url.startswith(("http://", "https://")):
            self.comfy_url = "http://" + self.comfy_url
        self.graph = GraphParams.from_dict(asdict(self.graph)) if isinstance(self.graph, dict) else self.graph
        self.extract = ExtractParams(**self.extract) if isinstance(self.extract, dict) else self.extract
        self.post = PostParams(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in self.post.items()}) \
            if isinstance(self.post, dict) else self.post
        self.gemini = GeminiParams(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in self.gemini.items()}) \
            if isinstance(self.gemini, dict) else self.gemini

    @property
    def resolved_asset_id(self) -> str:
        if self.asset_id:
            return self.asset_id
        return os.path.splitext(os.path.basename(self.input))[0] if self.input else "asset"

    @property
    def resolved_output_dir(self) -> str:
        return self.output_dir or os.path.join(self.work_dir, "output")

    @property
    def gemini_params(self) -> GeminiParams:
        """GeminiParams as the backend sees them: ``--no-view-plan`` (``gemini_plan``) turns planning off."""
        from dataclasses import replace
        return replace(self.gemini, plan=bool(self.gemini_plan and self.gemini.plan))

    def final_prompt(self) -> str:
        q = DENSITY_QUALIFIERS.get(self.density.lower())
        return f"{self.prompt}, {q}" if q else self.prompt

    def to_json(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_spec(cls, path: str, overrides: Optional[Dict[str, Any]] = None) -> "PipelineConfig":
        """Load the design's input specification (§6.1) JSON file."""
        with open(path, "r", encoding="utf-8") as fh:
            spec = json.load(fh)
        return cls.from_spec_dict(spec, overrides, base_dir=os.path.dirname(os.path.abspath(path)))

    @classmethod
    def from_spec_dict(cls, spec: Dict[str, Any], overrides: Optional[Dict[str, Any]] = None, base_dir: str = "") -> "PipelineConfig":
        known = {f.name for f in fields(cls)}
        mapped = {k: v for k, v in spec.items() if k in known}
        if "mesh_file" in spec:
            p = spec["mesh_file"]
            mapped["input"] = p if os.path.isabs(p) else os.path.join(base_dir, p)
        if "asset_id" in spec:
            mapped["asset_id"] = spec["asset_id"]
        if "style_prompt" in spec:
            mapped["prompt"] = spec["style_prompt"]
        if "style_reference_image" in spec:
            p = spec["style_reference_image"]
            mapped["style_ref"] = p if os.path.isabs(p) else os.path.join(base_dir, p)
        if "density_target" in spec:
            mapped["density"] = spec["density_target"]
        if "texture_resolution" in spec:
            mapped["texture_resolution"] = int(spec["texture_resolution"])
        if "view_count" in spec:
            mapped["views"] = str(spec["view_count"])
        unknown = sorted(set(spec) - known - {"mesh_file", "style_prompt", "style_reference_image", "density_target", "view_count"})
        if unknown:
            import warnings
            warnings.warn(f"Ignoring unknown spec keys: {unknown}")
        if overrides:
            mapped.update(overrides)
        cfg = cls(**mapped)
        return cfg
