"""Command-line interface for emissive-gen.

    emissive doctor                      # check Blender, Python deps, ComfyUI, model files
    emissive glb asset.glb -o out.glb --map-out out.png   # one-shot: GLB in -> GLB with emissive (+ optional map)
    emissive run asset.glb --prompt "neon cyan circuitry" --output-dir out
    emissive render|generate|bake|post   # individual stages (share --work-dir)
    emissive batch specs/                # run every §6.1 spec JSON in a directory
    emissive graph --view front          # print the ComfyUI graph for a view
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional

from . import __version__
from .config import PipelineConfig
from .pipeline import Pipeline, PipelineError
from .util import setup_logging


# ---------------------------------------------------------------------------
# Argument groups
# ---------------------------------------------------------------------------
def _add_common(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("common")
    g.add_argument("--blender", default=None, help="Blender executable (default: $BLENDER_PATH, PATH, /Applications)")
    g.add_argument("--no-factory-startup", action="store_true", help="Load the user's Blender preferences")
    g.add_argument("--work-dir", default=None, help="Working directory for intermediate files (default: <output-dir>/../work or ./emissive_work)")
    g.add_argument("--output-dir", default=None, help="Directory for the final emissive maps")
    g.add_argument("--asset-id", default=None, help="Asset id used for output names (default: file stem)")
    g.add_argument("--log-file", default=None, help="Also write a log file")
    g.add_argument("-v", "--verbose", action="store_true")


def _add_render(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("stage 1 (render rig)")
    g.add_argument("--views", default=None, help="auto (adaptive), 6, 10, 14, or a comma list (front,back,right,left,top,bottom,diag_ppp,...)")
    g.add_argument("--projection", choices=["ortho", "perspective"], default=None)
    g.add_argument("--view-res", type=int, default=None, help="Square view resolution (default 1024)")
    g.add_argument("--padding", type=float, default=None, help="Camera framing padding (default 1.08)")
    g.add_argument("--uv-mode", choices=["keep", "smart", "force"], default=None, help="UV handling when missing (default smart)")
    g.add_argument("--uv-layer", default=None, help="UV map name to bake to (default: active map)")
    g.add_argument("--engine", default=None, help="CYCLES (default) or BLENDER_EEVEE")
    g.add_argument("--device", choices=["CPU", "GPU"], default=None)
    g.add_argument("--passes", default=None, help="Comma list: color,depth,normal,id (default all)")
    g.add_argument("--normal-space", choices=["world", "camera"], default=None)
    g.add_argument("--depth-invert", choices=["on", "off"], default=None, help="Depth PNG convention for ControlNet (default on: near=bright)")
    g.add_argument("--adaptive", choices=["on", "off"], default=None, help="Add diagonal views when surface coverage is low (default on)")
    g.add_argument("--min-coverage", type=float, default=None)
    g.add_argument("--coverage-gain", type=float, default=None, help="Add diagonals only if they raise coverage by this much (default 0.02)")
    g.add_argument("--coverage-samples", type=int, default=None)
    g.add_argument("--save-blend", action="store_true", help="Save Blender scenes next to the outputs")


def _add_generate(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("stage 2-3 (generation + extraction)")
    g.add_argument("--backend", choices=["comfy", "mock", "gemini"], default=None,
                   help="comfy (default), gemini (hosted Nano Banana image models, needs an API key) or mock (offline synthetic glow)")
    g.add_argument("--gemini-model", default=None, help="Gemini image model id (default gemini-3-pro-image-preview; see `doctor --backend gemini`)")
    g.add_argument("--gemini-api-key", default=None, help="Gemini API key (default $GEMINI_API_KEY / $GOOGLE_API_KEY)")
    g.add_argument("--gemini-mode", choices=["emissive", "repaint"], default=None,
                   help="emissive: model paints only the glow on black (default); repaint: model re-renders the object with glow, then difference-extracted")
    g.add_argument("--gemini-inputs", default=None, help="Comma list of reference passes sent to the model: color,depth,normal (default all)")
    g.add_argument("--gemini-image-size", choices=["1K", "2K", "4K"], default=None, help="Output size tier (Nano Banana Pro only)")
    g.add_argument("--gemini-base-url", default=None, help="Override the Gemini API base URL")
    g.add_argument("--gemini-retries", type=int, default=None, help="HTTP retries for 429/5xx (default 3)")
    g.add_argument("--min-iou", type=float, default=None, help="repaint mode: silhouette IoU below which the view is retried (default 0.6)")
    g.add_argument("--max-spill", type=float, default=None, help="emissive mode: allowed fraction of glow outside the silhouette (default 0.5)")
    g.add_argument("--no-silhouette-mask", action="store_true", help="Do not restrict per-view glow to the object silhouette")
    g.add_argument("--no-view-plan", action="store_true",
                   help="Gemini: skip the per-view vision planning call (it decides which views have anything to light)")
    g.add_argument("--gemini-planner-model", default=None, help="Text/vision model for the planning call (default gemini-3.5-flash-lite)")
    g.add_argument("--gemini-plan-votes", type=int, default=None, help="Planning calls per view, majority vote (default 5)")
    g.add_argument("--no-consistency", action="store_true",
                   help="Gemini: do not use the first generated view as a style reference for the remaining views")
    g.add_argument("--gemini-key-file", default=None, help="File containing the Gemini API key (e.g. .gemini_key)")
    g.add_argument("--mock-direct", action="store_true", help="mock backend: emit only glow on black (like gemini emissive mode)")
    g.add_argument("--comfy-url", default=None, help="ComfyUI API URL (default http://127.0.0.1:8188)")
    g.add_argument("--prompt", default=None, help="Style prompt, e.g. 'cyberpunk cyan circuitry'")
    g.add_argument("--negative", default=None, help="Negative prompt")
    g.add_argument("--style-ref", default=None, help="Style reference image for IP-Adapter")
    g.add_argument("--density", choices=["sparse", "moderate", "dense"], default=None)
    g.add_argument("--sam", action="store_true", help="Use GroundingDINO+SAM to mask the glowing elements")
    g.add_argument("--gen-res", type=int, default=None, help="Generation size if different from --view-res")
    g.add_argument("--checkpoint", default=None, help="Checkpoint file name in ComfyUI/models/checkpoints")
    g.add_argument("--controlnet", default=None, help="Depth ControlNet file name")
    g.add_argument("--controlnet-loader", choices=["controlnet", "diff"], default=None, help="ControlNetLoader or DiffControlNetLoader (Flux)")
    g.add_argument("--controlnet-strength", type=float, default=None)
    g.add_argument("--controlnet-start", type=float, default=None)
    g.add_argument("--controlnet-end", type=float, default=None)
    g.add_argument("--secondary-controlnet", default=None, help="Optional second ControlNet (normal/lineart) for the normal pass")
    g.add_argument("--secondary-strength", type=float, default=None)
    g.add_argument("--model-family", choices=["sdxl", "flux"], default=None)
    g.add_argument("--steps", type=int, default=None)
    g.add_argument("--cfg", type=float, default=None)
    g.add_argument("--sampler", default=None)
    g.add_argument("--scheduler", default=None)
    g.add_argument("--denoise", type=float, default=None)
    g.add_argument("--seed", type=int, default=None)
    g.add_argument("--guidance", type=float, default=None, help="Flux guidance")
    g.add_argument("--ipadapter-preset", default=None)
    g.add_argument("--ipadapter-weight", type=float, default=None)
    g.add_argument("--sam-model", default=None)
    g.add_argument("--sam-prompt", default=None)
    g.add_argument("--sam-threshold", type=float, default=None)
    g.add_argument("--alpha", type=float, default=None, help="D = max(0, gen - alpha*base) (default 1.0)")
    g.add_argument("--clamp-mode", choices=["knee", "hard"], default=None)
    g.add_argument("--tau-low", type=float, default=None, help="Soft-knee black floor (default 0.05)")
    g.add_argument("--tau-high", type=float, default=None, help="Soft-knee full-intensity point (default 0.12)")
    g.add_argument("--knee-power", type=float, default=None)
    g.add_argument("--hard-threshold", type=float, default=None)
    g.add_argument("--mask-feather", type=float, default=None, help="Blur radius for the SAM mask")


def _add_bake(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("stage 4 (bake)")
    g.add_argument("--texture-resolution", type=int, default=None, help="Emissive texture size (default 2048; 4096 for production)")
    g.add_argument("--gamma", type=float, default=None, help="Grazing-angle weight exponent (default 2.0)")
    g.add_argument("--depth-epsilon", type=float, default=None, help="Occlusion depth tolerance, fraction of clip range (default 0.01)")
    g.add_argument("--bake-device", choices=["CPU", "GPU"], default=None)
    g.add_argument("--bake-samples", type=int, default=None)
    g.add_argument("--coverage-res", type=int, default=None, help="Coverage map resolution (0 = half texture, <0 = off)")
    g.add_argument("--seam-samples", type=int, default=None)
    g.add_argument("--seam-blend", type=int, default=None, help="Feather glowing UV seams with this radius in pixels (0 = off)")


def _add_post(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("stage 5 (post)")
    g.add_argument("--bleed", type=int, default=None, help="UV gutter dilation in pixels (default 16)")
    g.add_argument("--normalize", action="store_true", help="Scale so the max luminance is 1.0")
    g.add_argument("--png-encoding", choices=["srgb", "linear"], default=None)
    g.add_argument("--formats", default=None, help="Comma list: png16,exr (default both)")
    g.add_argument("--min-black-fraction", type=float, default=None, help="QA threshold (default 0.7)")
    g.add_argument("--seam-variance-threshold", type=float, default=None)
    g.add_argument("--no-preview", action="store_true")
    g.add_argument("--glb-output", default=None,
                   help="Also export a GLB of the source asset with the emissive map(s) attached - one map per mesh object "
                        "(e.g. out/asset_emissive.glb)")
    g.add_argument("--emission-strength", type=float, default=None,
                   help="glTF emissive strength written by --glb-output (default 3.0)")
    _add_external_maps(g)


def _add_external_maps(g) -> None:
    """GLB output options shared by `glb`, `--glb-output` and `export-glb`."""
    g.add_argument("--external-maps", action="store_true",
                   help="GLB output: reference the emissive map(s) as external PNG files (see --map-dir) instead of embedding them. "
                        "The source GLB is edited at the JSON level only: BIN chunk byte-identical, node names, vertex split and "
                        "existing images untouched (no Blender round-trip). .glb input only")
    g.add_argument("--map-dir", default=None, metavar="DIR",
                   help="--external-maps: where to write the map files (default: next to the output GLB); URIs are relative to the GLB")
    g.add_argument("--map-name", default=None, metavar="TEMPLATE",
                   help="--external-maps: map file name template with {asset} and {object} "
                        "(default: {asset}_emissive, or {asset}_{object}_emissive for multi-object assets)")
    g.add_argument("--texcoord", type=int, default=None, metavar="N",
                   help="--external-maps: UV set (TEXCOORD_n) the maps were baked to (default: inferred from the bake's UV layer, else 0)")


def _add_glb(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("GLB output (glb command)")
    g.add_argument("-o", "--output", default=None, metavar="OUT.glb",
                   help="Output GLB with the emissive map attached (default: ./<asset>_emissive.glb)")
    g.add_argument("--map-out", default=None, metavar="PATH",
                   help="Also write the standalone emissive map to PATH (.png -> 8-bit sRGB, .exr -> linear float); "
                        "multi-object assets write one file per mesh object: <stem>_<object><ext>")
    g.add_argument("--map-format", choices=["png8", "png16", "exr"], default=None,
                   help="Format of --map-out (default: exr for a .exr path, else png8)")
    g.add_argument("--preview-out", default=None, metavar="PATH",
                   help="Also write an 8-bit sRGB preview of the map (one file per mesh object for multi-object assets)")
    g.add_argument("--keep-work", action="store_true", help="Keep the temporary work directory (intermediates, result.json)")


def _add_spec(p: argparse.ArgumentParser) -> None:
    p.add_argument("--spec", default=None, help="JSON input specification (design §6.1); flags override the file")


# ---------------------------------------------------------------------------
# Config assembly
# ---------------------------------------------------------------------------
_SIMPLE_KEYS = {
    "views", "projection", "view_res", "padding", "uv_mode", "uv_layer", "engine", "device", "passes", "normal_space",
    "adaptive", "min_coverage", "coverage_gain", "coverage_samples", "backend", "comfy_url", "prompt", "density", "use_sam", "gen_res",
    "gemini_api_key", "gemini_base_url",
    "texture_resolution", "gamma", "depth_epsilon", "bake_device", "bake_samples", "coverage_res", "seam_samples",
}
_GRAPH_KEYS = {"checkpoint", "controlnet", "controlnet_loader", "controlnet_strength", "controlnet_start", "controlnet_end",
               "secondary_controlnet", "secondary_strength", "model_family", "steps", "cfg", "sampler", "scheduler", "denoise",
               "seed", "guidance", "ipadapter_preset", "ipadapter_weight"}
_EXTRACT_KEYS = {"alpha", "mode", "tau_low", "tau_high", "knee_power", "hard_threshold", "mask_feather_px"}
_POST_KEYS = {"bleed_px", "normalize", "png_encoding", "formats", "min_black_fraction", "seam_variance_threshold"}


def config_from_args(args: argparse.Namespace, sub: str) -> PipelineConfig:
    d = vars(args)
    overrides: Dict[str, Any] = {}
    for k in _SIMPLE_KEYS:
        if d.get(k) is not None:
            overrides[k] = d[k]
    if d.get("depth_invert") is not None:
        overrides["depth_invert"] = d["depth_invert"] == "on"
    if d.get("negative") is not None:
        overrides["negative_prompt"] = d["negative"]
    if d.get("style_ref") is not None:
        overrides["style_ref"] = d["style_ref"]
    if d.get("sam"):
        overrides["use_sam"] = True
    gem = {}
    if d.get("gemini_model") is not None:
        gem["model"] = d["gemini_model"]
    if d.get("gemini_mode") is not None:
        gem["mode"] = d["gemini_mode"]
    if d.get("gemini_image_size") is not None:
        gem["image_size"] = d["gemini_image_size"]
    if d.get("gemini_inputs") is not None:
        gem["inputs"] = tuple(x.strip() for x in d["gemini_inputs"].split(",") if x.strip())
    if d.get("gemini_retries") is not None:
        gem["max_retries"] = d["gemini_retries"]
    if d.get("min_iou") is not None:
        gem["min_iou"] = d["min_iou"]
    if d.get("max_spill") is not None:
        gem["max_spill"] = d["max_spill"]
    if d.get("gemini_planner_model") is not None:
        gem["planner_model"] = d["gemini_planner_model"]
    if d.get("gemini_plan_votes") is not None:
        gem["plan_votes"] = d["gemini_plan_votes"]
    if gem:
        overrides["gemini"] = gem
    if d.get("no_silhouette_mask"):
        overrides["silhouette_mask"] = False
    if d.get("no_consistency"):
        overrides["gemini_consistency"] = False
    if d.get("no_view_plan"):
        overrides["gemini_plan"] = False
    if d.get("gemini_key_file"):
        with open(d["gemini_key_file"], "r", encoding="utf-8") as fh:
            overrides["gemini_api_key"] = fh.read().strip()
    if d.get("mock_direct"):
        overrides["mock_direct"] = True
    graph = {k: d[k] for k in _GRAPH_KEYS if d.get(k) is not None}
    if d.get("sam_model") is not None:
        graph["sam_model"] = d["sam_model"]
    if d.get("sam_prompt") is not None:
        graph["sam_prompt"] = d["sam_prompt"]
    if d.get("sam_threshold") is not None:
        graph["sam_threshold"] = d["sam_threshold"]
    if graph:
        overrides["graph"] = graph
    extract = {k: d[k] for k in _EXTRACT_KEYS if d.get(k) is not None}
    if d.get("clamp_mode") is not None:
        extract["mode"] = d["clamp_mode"]
    if d.get("mask_feather") is not None:
        extract["mask_feather_px"] = d["mask_feather"]
    if extract:
        overrides["extract"] = extract
    post = {k: d[k] for k in _POST_KEYS if d.get(k) is not None}
    if d.get("bleed") is not None:
        post["bleed_px"] = d["bleed"]
    if d.get("seam_blend") is not None:
        post["seam_blend_px"] = d["seam_blend"]
    if d.get("formats") is not None:
        post["formats"] = tuple(s.strip() for s in d["formats"].split(",") if s.strip())
    if d.get("no_preview"):
        post["preview"] = False
    if post:
        overrides["post"] = post
    if d.get("external_maps"):
        overrides["glb_external_maps"] = True
    for src, dst in (("map_dir", "glb_map_dir"), ("map_name", "glb_map_name"), ("texcoord", "glb_texcoord")):
        if d.get(src) is not None:
            overrides[dst] = d[src]
    for k in ("blender", "asset_id", "log_file", "output_dir", "work_dir", "glb_output", "emission_strength"):
        if d.get(k) is not None:
            overrides[k] = d[k]
    if d.get("no_factory_startup"):
        overrides["factory_startup"] = False
    if d.get("save_blend"):
        overrides["save_blend"] = True

    if d.get("spec"):
        cfg = PipelineConfig.from_spec(d["spec"], overrides)
    else:
        cfg = PipelineConfig(**overrides)
    if d.get("input"):
        cfg.input = d["input"]
    if not cfg.input and sub in ("run", "render", "bake", "generate", "post", "export-glb", "glb"):
        # fall back to the input recorded in rig.json
        rig = os.path.join(os.path.abspath(cfg.work_dir), "rig.json")
        if os.path.exists(rig):
            with open(rig, "r", encoding="utf-8") as fh:
                cfg.input = json.load(fh).get("input", "")
    if not cfg.output_dir:
        cfg.output_dir = os.path.join(cfg.work_dir, "output")
    return cfg


def _work_dir_default(args: argparse.Namespace) -> None:
    if args.work_dir is None:
        args.work_dir = os.path.join(os.path.dirname(os.path.abspath(args.output_dir)), "work") if args.output_dir else "emissive_work"


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------
def cmd_doctor(args) -> int:
    cfg = config_from_args(args, "doctor")
    log = setup_logging(args.verbose, cfg.log_file)
    report = Pipeline(cfg).doctor()
    if args.json:
        print(json.dumps(report, indent=2))
    log.info("OK" if report["ok"] else "PROBLEMS FOUND")
    return 0 if report["ok"] else 1


def cmd_run(args) -> int:
    _work_dir_default(args)
    cfg = config_from_args(args, "run")
    setup_logging(args.verbose, cfg.log_file or os.path.join(cfg.work_dir, "pipeline.log"))
    if args.stages:
        wanted = [s.strip() for s in args.stages.split(",") if s.strip()]
        result = Pipeline(cfg).run(stages=wanted, write_result=args.no_result is False)
    else:
        result = Pipeline(cfg).run(write_result=not args.no_result)
    if args.json:
        print(json.dumps(result, indent=2))
    return 0


def _stage_command(args, fn, needs_input: bool = True) -> int:
    _work_dir_default(args)
    cfg = config_from_args(args, args.command)
    setup_logging(args.verbose, cfg.log_file)
    pipe = Pipeline(cfg)
    out = fn(pipe)
    if args.json:
        print(json.dumps(out, indent=2, default=str))
    return 0


def cmd_render(args) -> int:
    return _stage_command(args, lambda p: p.render())


def cmd_generate(args) -> int:
    only = [s.strip() for s in args.view.split(",")] if args.view else None
    return _stage_command(args, lambda p: p.generate(only_views=only))


def cmd_bake(args) -> int:
    return _stage_command(args, lambda p: p.bake(uv_mode=args.uv_mode))  # explicit flag overrides rig.json's uv_mode


def cmd_post(args) -> int:
    def run(p):
        res = p.post()
        if p.cfg.glb_output:
            info = p.export_result_glb(res, p.cfg.glb_output)
            res["outputs"]["glb"] = info["output"]
        from .util import write_json
        write_json(p.result_path, res)
        return res
    return _stage_command(args, run)


def _per_object_target(path: str, obj: str, single: bool) -> str:
    """``--map-out MAP.png``: the path itself for single-object assets, ``<stem>_<object>.png`` per object otherwise."""
    target = os.path.abspath(path)
    if single:
        return target
    stem, ext = os.path.splitext(target)
    return f"{stem}_{obj}{ext}"


def cmd_glb(args) -> int:
    """One-shot: asset in -> GLB with the emissive map attached, optionally a standalone map file."""
    tmp_work = False
    if args.work_dir is None:
        args.work_dir = tempfile.mkdtemp(prefix="emissive_glb_")
        tmp_work = True
    args.output_dir = os.path.join(args.work_dir, "output")
    stem = os.path.splitext(os.path.basename(args.input or "asset"))[0]
    out_glb = os.path.abspath(args.output or os.path.join(os.getcwd(), f"{stem}_emissive.glb"))
    args.glb_output = out_glb
    cfg = config_from_args(args, "glb")
    log_file = args.log_file or (None if tmp_work else os.path.join(cfg.work_dir, "pipeline.log"))
    log = setup_logging(args.verbose, log_file)
    if cfg.backend == "comfy" and cfg.prompt is None:
        pass
    try:
        result = Pipeline(cfg).run(write_result=not tmp_work or args.keep_work)
        objects = result["outputs"]["objects"]  # one emissive map per mesh object
        single = len(objects) == 1
        summary: Dict[str, Any] = {
            "glb": out_glb, "emissive_strength": cfg.emission_strength, "texture_resolution": cfg.texture_resolution,
            "objects": list(objects), "map": None, "maps": {}, "previews": {}, "map_format": None,
            "backend": cfg.backend, "prompt": cfg.prompt,
            "views": result.get("views"), "qa": result.get("qa"), "generation": result.get("generation"),
        }
        if args.map_out:
            fmt = args.map_format or ("exr" if args.map_out.lower().endswith(".exr") else "png8")
            from .imageio import read_png, write_png8
            for name, o in objects.items():
                target = _per_object_target(args.map_out, name, single)
                os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
                if fmt == "png8":
                    write_png8(target, read_png(o["emissive_map"]))       # emissive map is already sRGB-encoded
                elif fmt == "png16":
                    shutil.copyfile(o["emissive_map"], target)
                else:
                    shutil.copyfile(o["emissive_exr"], target)
                summary["maps"][name] = target
                log.info(f"emissive map [{name}]: {target} ({fmt})")
            summary["map_format"] = fmt
            summary["map"] = next(iter(summary["maps"].values())) if single else None
        if args.preview_out:
            from .imageio import read_png, write_png8
            for name, o in objects.items():
                target = _per_object_target(args.preview_out, name, single)
                os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
                write_png8(target, read_png(o["emissive_map"]))
                summary["previews"][name] = target
            summary["preview"] = next(iter(summary["previews"].values())) if single else None
            log.info(f"map preview: {summary['preview']}" if single else f"map previews: {summary['previews']}")
        summary["work_dir"] = cfg.work_dir if not tmp_work or args.keep_work else None
        exported = result.get("glb_export") or {}
        summary["embedded"] = not exported.get("external", False)
        if exported.get("external"):
            summary["map_dir"] = exported["map_dir"]
            summary["glb_maps"] = {name: o["image"] for name, o in exported["objects"].items()}  # URIs, relative to the GLB
            log.info(f"external maps: {exported['map_dir']} (URIs relative to the GLB)")
        if args.json:
            print(json.dumps(summary, indent=2, default=str))
        else:
            log.info(f"GLB: {out_glb}")
        return 0
    finally:
        if tmp_work and not args.keep_work:
            shutil.rmtree(args.work_dir, ignore_errors=True)


def _load_object_maps(path: str) -> Dict[str, Dict[str, Any]]:
    """``--object-maps`` file: {object: png | {png, uv_layer}} -> {object: {"png": abs path, "uv_layer": ...}} (relative paths: the file's directory)."""
    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"{path}: expected a non-empty JSON object {{object: png | {{png, uv_layer}}}}")
    base = os.path.dirname(os.path.abspath(path))
    maps = {}
    for name, entry in raw.items():
        entry = {"png": entry} if isinstance(entry, str) else dict(entry or {})
        png = entry.get("png") or entry.get("emissive_map") or ""
        maps[name] = {"png": os.path.normpath(os.path.join(base, png)), "uv_layer": entry.get("uv_layer")}
    return maps


def cmd_export_glb(args) -> int:
    _work_dir_default(args)
    cfg = config_from_args(args, "export-glb")
    setup_logging(args.verbose, cfg.log_file)
    object_maps = None
    if args.object_maps:
        try:
            object_maps = _load_object_maps(args.object_maps)
        except (OSError, ValueError) as exc:
            from .util import get_logger
            get_logger().error(f"ERROR: cannot read --object-maps {args.object_maps}: {exc}")
            return 2
    out = Pipeline(cfg).export_glb(args.emissive, args.output, args.strength, object_maps=object_maps, uv_mode=args.uv_mode)
    if args.json:
        print(json.dumps(out, indent=2))
    return 0


def cmd_graph(args) -> int:
    """Print the ComfyUI API graph for a view (optionally validate it against the server)."""
    _work_dir_default(args)
    cfg = config_from_args(args, "graph")
    setup_logging(args.verbose, cfg.log_file)
    from .comfy.client import ComfyClient
    from .comfy.graph_builder import build_emissive_extraction_graph, validate_graph
    view = args.view or "front"
    graph = build_emissive_extraction_graph(f"{view}_color.png", f"{view}_depth.png", cfg.graph, normal_image=f"{view}_normal.png" if args.secondary_controlnet or args.with_normal else None,
                                            style_ref_image="style.png" if args.style_ref else None, use_sam=cfg.use_sam)
    fixed, problems = graph.graph, []
    if args.validate:
        client = ComfyClient(cfg.comfy_url, timeout=10.0)
        client.ping()
        fixed, problems = validate_graph(graph.graph, client.object_info(), autofix=not args.no_autofix)
        for p in problems:
            print("PROBLEM:", p, file=sys.stderr)
    print(json.dumps(fixed, indent=2))
    return 1 if problems else 0


def cmd_batch(args) -> int:
    log = setup_logging(args.verbose, os.path.join(args.work_root, "batch.log"))
    specs = sorted(f for f in os.listdir(args.spec_dir) if f.lower().endswith(".json"))
    if not specs:
        log.error(f"No .json specs in {args.spec_dir}")
        return 1
    os.makedirs(args.work_root, exist_ok=True)
    summary = []
    for f in specs:
        spec_path = os.path.join(args.spec_dir, f)
        cfg = PipelineConfig.from_spec(spec_path, {"backend": args.backend} if args.backend else None)
        cfg.work_dir = os.path.join(os.path.abspath(args.work_root), os.path.splitext(f)[0])
        cfg.output_dir = os.path.join(args.work_root, os.path.splitext(f)[0], "output")
        if args.comfy_url:
            cfg.comfy_url = args.comfy_url
        t0 = time.time()
        try:
            res = Pipeline(cfg).run()
            summary.append((f, "ok", res["outputs"].get("emissive_map"), time.time() - t0))
        except Exception as exc:  # keep going with the rest of the batch
            log.error(f"{f}: FAILED: {exc}")
            summary.append((f, "failed", str(exc)[:80], time.time() - t0))
    log.info("\nBATCH SUMMARY")
    for f, status, out, dt in summary:
        log.info(f"  {status:6} {f:40} {dt:7.1f}s  {out}")
    return 0 if all(s[1] == "ok" for s in summary) else 1


# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="emissive", description="Automated AI-driven emissive texture map generator "
                                                          f"(Blender + ComfyUI hybrid pipeline, v{__version__})")
    ap.add_argument("--version", action="version", version=f"emissive-gen {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    def parent_stage(name, help_, with_input=True, *groups):
        p = sub.add_parser(name, help=help_, description=help_)
        _add_common(p)
        for g in groups:
            g(p)
        if with_input:
            p.add_argument("input", nargs="?", default=None, help="3D asset (.fbx/.obj/.gltf/.glb/.blend/...)")
            _add_spec(p)
        p.add_argument("--json", action="store_true", help="Print stage output as JSON")
        return p

    p = parent_stage("run", "Run the full pipeline (render -> generate -> bake -> post)", True, _add_render, _add_generate, _add_bake, _add_post)
    p.add_argument("--stages", default=None, help="Comma subset of stages to run, e.g. render,generate")
    p.add_argument("--no-result", action="store_true")
    p.set_defaults(func=cmd_run)

    p = parent_stage("render", "Stage 1: Blender asset prep + multi-view render passes", True, _add_render)
    p.set_defaults(func=cmd_render)
    p = parent_stage("generate", "Stage 2-3: ComfyUI generation + emissive extraction (needs rig.json)", True, _add_generate)
    p.add_argument("--view", default=None, help="Only process this comma list of views")
    p.set_defaults(func=cmd_generate)
    p = parent_stage("bake", "Stage 4: Blender reprojection + Cycles bake (needs bake_manifest.json)", True, _add_bake)
    p.set_defaults(func=cmd_bake)
    p = parent_stage("post", "Stage 5: mask, bleed, export 16-bit PNG / EXR, QA (needs bake/bake.json)", False, _add_post)
    p.set_defaults(func=cmd_post)

    p = parent_stage("glb", "One-shot: asset (GLB/FBX/OBJ/...) -> GLB with the emissive map(s) attached, optional standalone map(s)",
                     True, _add_render, _add_generate, _add_bake, _add_post, _add_glb)
    p.set_defaults(func=cmd_glb)

    p = sub.add_parser("export-glb", help="Attach emissive map(s) to an asset's materials and export a self-contained GLB")
    _add_common(p)
    _add_render(p)
    p.add_argument("input", help="source 3D asset (.glb/.gltf/.fbx/...)")
    p.add_argument("--emissive", default=None,
                   help="one emissive map PNG wired into every material (default: the maps of the last run in --work-dir)")
    p.add_argument("--object-maps", default=None, metavar="JSON",
                   help="per-object maps instead of one map: JSON {object: png} or {object: {png, uv_layer}} (default: "
                        "output/result.json of the last run, else the *_emissive.png in --output-dir)")
    p.add_argument("--output", default=None, help="output GLB (default: <output-dir>/<asset>_emissive.glb)")
    p.add_argument("--strength", type=float, default=None, help="glTF emissive strength (default 3.0)")
    _add_external_maps(p.add_argument_group("external maps (instead of embedding)"))
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_export_glb)

    p = sub.add_parser("doctor", help="Check Blender, Python deps, ComfyUI connectivity, nodes and model files")
    _add_common(p)
    _add_generate(p)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("graph", help="Print the ComfyUI API graph for a view")
    _add_common(p)
    _add_generate(p)
    p.add_argument("--view", default="front")
    p.add_argument("--validate", action="store_true", help="Validate against the ComfyUI server's /object_info")
    p.add_argument("--no-autofill", action="store_true", help="Do not auto-fill missing defaults when validating")
    p.add_argument("--with-normal", action="store_true")
    p.set_defaults(func=cmd_graph)

    p = sub.add_parser("batch", help="Run every §6.1 spec JSON in a directory")
    p.add_argument("spec_dir")
    p.add_argument("--work-root", default="batch_out")
    p.add_argument("--backend", choices=["comfy", "mock"], default=None)
    p.add_argument("--comfy-url", default=None)
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(func=cmd_batch)
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    try:
        return args.func(args)
    except (PipelineError, RuntimeError, FileNotFoundError) as exc:
        from .util import get_logger
        get_logger().error(f"ERROR: {exc}")
        return 2
