"""Programmatic ComfyUI graph synthesis for emissive extraction (Stage 2).

Instead of static ``workflow.json`` files, the pipeline assembles the API-format
graph (``{"node_id": {"class_type", "inputs"}}``) per view. Node class names and
model files are parameters so the same builder works with SDXL, Flux, custom
node packs (IPAdapter Plus, SAM) and whatever checkpoints the server has installed.

The generated graph performs an img2img pass from the unlit albedo view,
conditioned by a depth ControlNet (optionally a second normal/lineart ControlNet),
with optional IP-Adapter style injection and optional GroundingDINO+SAM
segmentation of the glowing elements. The returned image is the raw generative
output; difference masking / black clamping happen in :mod:`emissive_gen.extract`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_NEGATIVE_PROMPT = ("daylight, sunlit, flat shading, washed out, diffuse lighting, gray, ambient light, "
                           "noise, blurry, text, watermark")
PROMPT_SUFFIX = ("emitting glow, intense neon, glowing illuminated elements, pitch black unlit areas, "
                 "sharp focus, highly detailed")


@dataclass
class GraphParams:
    checkpoint: str = "sd_xl_base_1.0.safetensors"
    controlnet: str = "controlnet-depth-sdxl-1.0.safetensors"
    controlnet_strength: float = 0.85
    controlnet_start: float = 0.0
    controlnet_end: float = 1.0
    controlnet_loader: str = "controlnet"  # "controlnet" (ControlNetLoader) | "diff" (DiffControlNetLoader)
    secondary_controlnet: Optional[str] = None
    secondary_strength: float = 0.4
    model_family: str = "sdxl"  # sdxl | flux
    prompt: str = ""
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT
    steps: int = 25
    cfg: float = 7.0
    sampler: str = "euler"
    scheduler: str = "normal"
    denoise: float = 0.65
    seed: int = 42
    guidance: float = 3.5  # Flux guidance (FluxGuidance)
    ipadapter_preset: str = "PLUS (high strength)"
    ipadapter_weight: float = 0.7
    ipadapter_weight_type: str = "linear"
    sam_model: str = "sam_vit_h"
    sam_prompt: str = "glowing lights, LED strips, screens, runes, emissive panels"
    sam_threshold: float = 0.3
    sam_detail_level: str = "point"
    sam_device: str = "auto"
    filename_prefix: str = "emissive"
    # node class names (override for alternative node packs)
    node_checkpoint_loader: str = "CheckpointLoaderSimple"
    node_load_image: str = "LoadImage"
    node_clip_encode: str = "CLIPTextEncode"
    node_controlnet_loader: str = "ControlNetLoader"
    node_diff_controlnet_loader: str = "DiffControlNetLoader"
    node_controlnet_apply: str = "ControlNetApplyAdvanced"
    node_vae_encode: str = "VAEEncode"
    node_vae_decode: str = "VAEDecode"
    node_ksampler: str = "KSampler"
    node_save_image: str = "SaveImage"
    node_flux_guidance: str = "FluxGuidance"
    node_image_scale: str = "ImageScale"
    node_ipadapter_loader: str = "IPAdapterUnifiedLoader"
    node_ipadapter_apply: str = "IPAdapterAdvanced"
    node_sam_loader: str = "SAMLoader"
    node_grounding_dino: str = "GroundingDinoSegmentation"
    node_mask_to_image: str = "MaskToImage"

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "GraphParams":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)


# ----------------------------------------------------------------------------
# Graph builder
# ----------------------------------------------------------------------------
class Ref:
    """A reference to a node output (serialised as ``[node_id, output_index]``)."""

    __slots__ = ("node", "index")

    def __init__(self, node: "Node", index: int):
        self.node = node
        self.index = index

    def to_list(self) -> List[Any]:
        return [self.node.id, self.index]

    def __repr__(self) -> str:  # pragma: no cover
        return f"Ref({self.node.id}:{self.node.class_type}[{self.index}])"


class Node:
    def __init__(self, node_id: str, class_type: str, inputs: Dict[str, Any], tag: Optional[str] = None):
        self.id = node_id
        self.class_type = class_type
        self.inputs = inputs
        self.tag = tag

    def out(self, index: int = 0) -> Ref:
        return Ref(self, index)

    def __getitem__(self, index: int) -> Ref:
        return Ref(self, index)


class GraphBuilder:
    def __init__(self):
        self.nodes: Dict[str, Node] = {}
        self._counter = 0

    def add(self, class_type: str, tag: Optional[str] = None, **inputs) -> Node:
        self._counter += 1
        node = Node(str(self._counter), class_type, dict(inputs), tag)
        self.nodes[node.id] = node
        return node

    def to_json(self) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for nid, node in self.nodes.items():
            inputs = {k: (v.to_list() if isinstance(v, Ref) else v) for k, v in node.inputs.items() if v is not None}
            out[nid] = {"class_type": node.class_type, "inputs": inputs}
        return out

    def by_tag(self, tag: str) -> Optional[Node]:
        return next((n for n in self.nodes.values() if n.tag == tag), None)


def _encode_prompt_value(text: str) -> str:
    # ComfyUI API accepts either a plain string or {"text": ...}; plain strings are simplest.
    return text


@dataclass
class EmissiveGraph:
    graph: Dict[str, Dict[str, Any]]
    raw_node_id: str
    mask_node_id: Optional[str]
    params: GraphParams


def build_emissive_extraction_graph(color_image: str, depth_image: str, params: GraphParams,
                                    normal_image: Optional[str] = None, style_ref_image: Optional[str] = None,
                                    use_sam: bool = False, generation_size: Optional[Tuple[int, int]] = None) -> EmissiveGraph:
    """Build the per-view ComfyUI API graph.

    ``color_image`` / ``depth_image`` / ``normal_image`` / ``style_ref_image`` are ComfyUI
    ``LoadImage`` names (as returned by ``ComfyClient.upload_image``).
    """
    p = params
    g = GraphBuilder()
    ckpt = g.add(p.node_checkpoint_loader, tag="checkpoint", ckpt_name=p.checkpoint)
    model = ckpt[0]
    clip, vae = ckpt[1], ckpt[2]

    base = g.add(p.node_load_image, tag="base_image", image=color_image)
    depth = g.add(p.node_load_image, tag="depth_image", image=depth_image)
    pixels = base[0]
    cond_image = depth[0]
    if generation_size and tuple(generation_size) != (0, 0):
        w, h = generation_size
        pixels = g.add(p.node_image_scale, tag="scale_base", image=pixels, upscale_method="lanczos", width=w, height=h, crop="disabled")[0]
        cond_image = g.add(p.node_image_scale, tag="scale_depth", image=cond_image, upscale_method="lanczos", width=w, height=h, crop="disabled")[0]

    positive_text = f"{p.prompt}, {PROMPT_SUFFIX}" if p.prompt else PROMPT_SUFFIX
    positive = g.add(p.node_clip_encode, tag="positive", text=_encode_prompt_value(positive_text), clip=clip)[0]
    negative = g.add(p.node_clip_encode, tag="negative", text=_encode_prompt_value(p.negative_prompt), clip=clip)[0]

    # --- ControlNet conditioning (depth, optionally a second normal/lineart model)
    if p.controlnet_loader == "diff":
        cn = g.add(p.node_diff_controlnet_loader, tag="controlnet", control_net_name=p.controlnet, ckpt_name=p.checkpoint)
    else:
        cn = g.add(p.node_controlnet_loader, tag="controlnet", control_net_name=p.controlnet)
    applied = g.add(p.node_controlnet_apply, tag="controlnet_apply", positive=positive, negative=negative, control_net=cn[0],
                    image=cond_image, strength=p.controlnet_strength, start_percent=p.controlnet_start, end_percent=p.controlnet_end)
    positive, negative = applied[0], applied[1]
    if p.secondary_controlnet and normal_image:
        cn2 = g.add(p.node_controlnet_loader, tag="controlnet_secondary", control_net_name=p.secondary_controlnet)
        nrm = g.add(p.node_load_image, tag="normal_image", image=normal_image)
        nimg = nrm[0]
        if generation_size and tuple(generation_size) != (0, 0):
            nimg = g.add(p.node_image_scale, tag="scale_normal", image=nimg, upscale_method="lanczos", width=generation_size[0],
                         height=generation_size[1], crop="disabled")[0]
        applied2 = g.add(p.node_controlnet_apply, tag="controlnet_apply_secondary", positive=positive, negative=negative, control_net=cn2[0],
                         image=nimg, strength=p.secondary_strength, start_percent=0.0, end_percent=1.0)
        positive, negative = applied2[0], applied2[1]

    # --- IP-Adapter style injection
    if style_ref_image:
        style = g.add(p.node_load_image, tag="style_image", image=style_ref_image)
        ipa = g.add(p.node_ipadapter_loader, tag="ipadapter_loader", model=model, preset=p.ipadapter_preset)
        model = g.add(p.node_ipadapter_apply, tag="ipadapter", model=ipa[0], ipadapter=ipa[1], image=style[0], weight=p.ipadapter_weight,
                      weight_type=p.ipadapter_weight_type, combine_embeds="concat", start_at=0.0, end_at=1.0, embeds_scaling="V only")[0]

    # --- Flux guidance / sampler settings
    if p.model_family == "flux":
        positive = g.add(p.node_flux_guidance, tag="guidance", conditioning=positive, guidance=p.guidance)[0]

    latent = g.add(p.node_vae_encode, tag="vae_encode", pixels=pixels, vae=vae)[0]
    sampled = g.add(p.node_ksampler, tag="ksampler", model=model, seed=p.seed, steps=p.steps, cfg=(1.0 if p.model_family == "flux" else p.cfg),
                    sampler_name=(p.sampler if p.model_family != "flux" else "euler"),
                    scheduler=(p.scheduler if p.model_family != "flux" else "simple"),
                    denoise=p.denoise, positive=positive, negative=negative, latent_image=latent)
    decoded = g.add(p.node_vae_decode, tag="vae_decode", samples=sampled[0], vae=vae)
    raw = g.add(p.node_save_image, tag="save_raw", images=decoded[0], filename_prefix=f"{p.filename_prefix}_raw")

    mask_node = None
    if use_sam:
        sam = g.add(p.node_sam_loader, tag="sam", model_name=p.sam_model, device_mode=p.sam_device)
        seg = g.add(p.node_grounding_dino, tag="grounding_dino", prompt=p.sam_prompt, threshold=p.sam_threshold,
                    detail_level=p.sam_detail_level, empty_cache=True, sam_model=sam[0], sam_detection="center")
        mask_img = g.add(p.node_mask_to_image, tag="mask_to_image", mask=seg[0])
        mask_node = g.add(p.node_save_image, tag="save_mask", images=mask_img[0], filename_prefix=f"{p.filename_prefix}_mask")

    return EmissiveGraph(g.to_json(), raw.id, mask_node.id if mask_node else None, p)


# ----------------------------------------------------------------------------
# Validation against /object_info
# ----------------------------------------------------------------------------
def object_info_index(info: dict) -> Dict[str, dict]:
    """Normalise ``/object_info`` into ``{class_type: {"input": {name: spec}, "output": n, "output_node": bool}}``."""
    index = {}
    for class_type, spec in info.items():
        inputs = {}
        for section in ("required", "optional"):
            for name, ispec in (spec.get("input", {}).get(section, {}) or {}).items():
                if isinstance(ispec, dict):  # some nodes use dicts for typed inputs
                    ispec = [ispec.get("type", "*"), {}]
                inputs[name] = {"spec": ispec, "required": section == "required"}
        index[class_type] = {"input": inputs, "output": spec.get("output", []), "output_node": spec.get("output_node", False)}
    return index


def _is_spec_list(ispec) -> bool:
    return isinstance(ispec, (list, tuple)) and len(ispec) > 0


def _enum_values(ispec) -> Optional[List[str]]:
    if _is_spec_list(ispec) and isinstance(ispec[0], (list, tuple)):
        return [str(v) for v in ispec[0]]
    return None


def _input_type(ispec) -> str:
    if _is_spec_list(ispec):
        return str(ispec[0]) if not isinstance(ispec[0], (list, tuple)) else "ENUM"
    return "*"


def _default_for(ispec) -> Tuple[bool, Any]:
    opts = ispec[1] if _is_spec_list(ispec) and len(ispec) > 1 and isinstance(ispec[1], dict) else {}
    if "default" in opts:
        return True, opts["default"]
    enum = _enum_values(ispec)
    if enum:
        return True, enum[0]
    t = _input_type(ispec).upper()
    if t in ("INT",):
        return True, opts.get("min", 0)
    if t in ("FLOAT",):
        return True, opts.get("min", 0.0)
    if t in ("BOOLEAN",):
        return True, opts.get("default", False)
    if t in ("STRING",):
        return True, ""
    return False, None


def validate_graph(graph: Dict[str, Dict[str, Any]], object_info: dict, autofix: bool = True) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    """Check every node against the server's ``/object_info``.

    With ``autofix`` missing required inputs are filled with their default (or first enum
    option). Returns the (possibly fixed) graph and a list of problems; an empty list means
    the graph is structurally valid for this server.
    """
    index = object_info_index(object_info)
    problems: List[str] = []
    fixed = {nid: {"class_type": n["class_type"], "inputs": dict(n["inputs"])} for nid, n in graph.items()}

    for nid, node in fixed.items():
        ct = node["class_type"]
        spec = index.get(ct)
        if spec is None:
            problems.append(f"Node {nid}: class '{ct}' is not installed on the server")
            continue
        inputs = node["inputs"]
        for name, ispec in spec["input"].items():
            if name in inputs:
                val = inputs[name]
                enum = _enum_values(ispec["spec"]) if not isinstance(val, list) else None
                if enum is not None and str(val) not in enum:
                    problems.append(f"Node {nid} ({ct}): '{name}'={val!r} not available. Options: {enum[:12]}{'...' if len(enum) > 12 else ''}")
            elif ispec["required"]:
                ok, default = _default_for(ispec["spec"])
                if ok and autofix:
                    inputs[name] = default
                else:
                    problems.append(f"Node {nid} ({ct}): missing required input '{name}' ({_input_type(ispec['spec'])})")
        # link sanity
        for name, val in inputs.items():
            if isinstance(val, list) and len(val) == 2 and isinstance(val[0], str) and isinstance(val[1], int):
                if val[0] not in fixed:
                    problems.append(f"Node {nid} ({ct}): '{name}' links to unknown node {val[0]}")
                    continue
                src = index.get(fixed[val[0]]["class_type"])
                n_out = len(src["output"]) if src else 0
                if src and n_out and val[1] >= n_out:
                    problems.append(f"Node {nid} ({ct}): '{name}' uses output {val[1]} of {fixed[val[0]]['class_type']} which has {n_out} outputs")
    return fixed, problems


def describe_inputs(object_info: dict, class_type: str, input_name: str) -> List[str]:
    """List the allowed values (enums) for a node input, e.g. available checkpoints."""
    spec = object_info.get(class_type) or {}
    ispec = (spec.get("input", {}).get("required", {}) or {}).get(input_name) or (spec.get("input", {}).get("optional", {}) or {}).get(input_name)
    return _enum_values(ispec) or []
