"""End-to-end orchestrator: Blender render rig -> ComfyUI generation -> extraction -> Blender bake -> post.

The orchestrator never imports ``bpy``; it drives the Blender scripts as
sub-processes and exchanges data through the working directory::

    <work_dir>/
        rig.json                 camera rig + normalisation (Stage 1)
        views/<view>_<pass>.png  albedo / depth / normal / id (+ <view>_depth.exr)
        gen/<view>_raw.png       raw diffusion output per view (+ <view>_mask.png with SAM)
        emissive/<view>.png      isolated emissive view images (Stage 3)
        bake_manifest.json       view -> emissive image mapping consumed by the bake
        bake/                    raw float bakes, island masks, coverage, bake.json (Stage 4)
        output/                  final 16-bit PNG / EXR maps + result.json (Stage 5)
"""
from __future__ import annotations

import glob
import json
import os
import re
import time
from typing import Any, Dict, Optional, Sequence, Tuple

from . import __version__
from .blender import BlenderError, blender_version, find_blender, run_blender
from .comfy.backends import ComfyBackend, GenerationBackend, MockBackend, ViewInputs
from .comfy.client import ComfyClient, ComfyUIError
from .gemini import GeminiBackend, GeminiClient, GeminiError, silhouette_from_depth
from .config import PipelineConfig
from .extract import extract_emissive
from .imageio import read_png, resize, write_png16
from .postprocess import process_object
from .util import get_logger, stage, write_json


class PipelineError(RuntimeError):
    pass


def _safe_filename(name: str) -> str:
    """Object name -> file stem for its 8-bit export texture."""
    stem = re.sub(r"[^\w.-]", "_", name).lstrip(".")
    return stem or "object"


class Pipeline:
    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg
        self.work_dir = os.path.abspath(cfg.work_dir)
        self.views_dir = os.path.join(self.work_dir, "views")
        self.gen_dir = os.path.join(self.work_dir, "gen")
        self.emissive_dir = os.path.join(self.work_dir, "emissive")
        self.bake_dir = os.path.join(self.work_dir, "bake")
        self.output_dir = os.path.abspath(cfg.resolved_output_dir)
        self.rig_path = os.path.join(self.work_dir, "rig.json")
        self.manifest_path = os.path.join(self.work_dir, "bake_manifest.json")
        self.bake_json_path = os.path.join(self.bake_dir, "bake.json")
        self.result_path = os.path.join(self.output_dir, "result.json")
        self.log = get_logger()

    # ------------------------------------------------------------------ helpers
    def _ensure(self, *dirs: str) -> None:
        for d in dirs:
            os.makedirs(d, exist_ok=True)

    def _load_rig(self) -> dict:
        if not os.path.exists(self.rig_path):
            raise PipelineError(f"{self.rig_path} not found - run the 'render' stage first")
        with open(self.rig_path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    def _blender_log(self, name: str) -> str:
        return os.path.join(self.work_dir, "logs", f"{name}.log")

    def make_backend(self) -> GenerationBackend:
        cfg = self.cfg
        if cfg.backend == "mock":
            return MockBackend(direct=cfg.mock_direct)
        if cfg.backend == "gemini":
            client = GeminiClient(cfg.gemini_api_key, cfg.gemini_base_url, timeout=min(cfg.timeout, 600.0), max_retries=cfg.gemini.max_retries)
            client.model = cfg.gemini.model
            return GeminiBackend(client, cfg.gemini_params, density=cfg.density)
        client = ComfyClient(cfg.comfy_url, timeout=30.0)
        return ComfyBackend(client, cfg.graph, use_sam=cfg.use_sam, timeout=cfg.timeout, generation_size=(cfg.gen_res, cfg.gen_res) if cfg.gen_res else None)

    # ------------------------------------------------------------------ doctor
    def doctor(self) -> dict:
        report: Dict[str, Any] = {"version": __version__, "ok": True, "checks": []}

        def check(name: str, ok: bool, detail: str = ""):
            report["checks"].append({"name": name, "ok": ok, "detail": detail})
            if not ok:
                report["ok"] = False
            self.log.info(f"  [{'ok' if ok else 'FAIL'}] {name}: {detail}")

        try:
            exe = find_blender(self.cfg.blender)
            check("blender", True, f"{exe} (version {blender_version(exe)})")
        except Exception as exc:
            check("blender", False, str(exc))
        try:
            import numpy, cv2, PIL  # noqa: F401
            check("python deps", True, f"numpy {numpy.__version__}, opencv {cv2.__version__}, pillow {PIL.__version__}")
        except ImportError as exc:
            check("python deps", False, str(exc))
        try:
            import OpenEXR  # noqa: F401
            check("openexr", True, f"OpenEXR {OpenEXR.__version__}")
        except ImportError as exc:
            check("openexr", False, str(exc))
        try:
            import websocket  # noqa: F401
            check("websocket-client", True, "websocket progress streaming available")
        except ImportError:
            check("websocket-client", True, "not installed; history polling will be used instead")

        if self.cfg.backend == "mock":
            check("backend", True, "mock (no ComfyUI required)")
        elif self.cfg.backend == "gemini":
            try:
                client = GeminiClient(self.cfg.gemini_api_key, self.cfg.gemini_base_url, timeout=30.0)
                key = client.api_key
                check("gemini key", True, f"{key[:6]}...{key[-4:]} (len {len(key)})" if len(key) > 12 else "set")
                models = client.image_models()
                check("gemini models", True, f"image models for this key: {models}" if models else "no image models listed for this key")
                model = self.cfg.gemini.model
                check("gemini model", (not models) or model in models, f"{model}" + ("" if not models or model in models else f" not in list -> use --gemini-model {models[0] if models else '<id>'}"))
                client.model = model
                problems = GeminiBackend(client, self.cfg.gemini_params).preflight()
                for pr in problems:
                    check("gemini preflight", False, pr)
            except GeminiError as exc:
                check("gemini", False, str(exc))
        else:
            try:
                client = ComfyClient(self.cfg.comfy_url, timeout=10.0)
                stats = client.ping()
                sysinfo = stats.get("system", {})
                devs = ", ".join(f"{d.get('name')} ({int(d.get('vram_total', 0)) // (1 << 20)} MB)" for d in stats.get("devices", []))
                check("comfyui", True, f"{self.cfg.comfy_url} comfyui {stats.get('system', {}).get('comfyui_version')} torch {sysinfo.get('torch_version')} -> {devs}")
                backend = ComfyBackend(client, self.cfg.graph, use_sam=self.cfg.use_sam, generation_size=(self.cfg.gen_res, self.cfg.gen_res) if self.cfg.gen_res else None)
                problems = backend.preflight(need_normal=bool(self.cfg.graph.secondary_controlnet), need_style=bool(self.cfg.style_ref), need_sam=self.cfg.use_sam)
                check("comfy graph", not problems, "all nodes and inputs available" if not problems else "\n      ".join(problems))
            except ComfyUIError as exc:
                check("comfyui", False, str(exc))
        return report

    # ------------------------------------------------------------------ Stage 1
    def render(self) -> dict:
        cfg = self.cfg
        self._ensure(self.work_dir, self.views_dir, os.path.dirname(self._blender_log("render")))
        if not cfg.input or not os.path.exists(cfg.input):
            raise PipelineError(f"Input asset not found: {cfg.input}")
        args = ["--input", os.path.abspath(cfg.input), "--output-dir", self.work_dir, "--views", cfg.views,
                "--projection", cfg.projection, "--view-res", cfg.view_res, "--padding", cfg.padding, "--uv-mode", cfg.uv_mode,
                "--engine", cfg.engine, "--device", cfg.device, "--passes", cfg.passes, "--normal-space", cfg.normal_space,
                "--depth-invert", "on" if cfg.depth_invert else "off", "--adaptive", "on" if cfg.adaptive else "off",
                "--min-coverage", cfg.min_coverage, "--coverage-gain", cfg.coverage_gain, "--coverage-samples", cfg.coverage_samples]
        if cfg.uv_layer:
            args += ["--uv-layer", cfg.uv_layer]
        if cfg.save_blend:
            args.append("--save-blend")
        run_blender("render", args, blender=cfg.blender, factory_startup=cfg.factory_startup, log_path=self._blender_log("render"))
        return self._load_rig()

    # ------------------------------------------------------------------ Stage 2+3
    def generate(self, only_views: Optional[Sequence[str]] = None) -> dict:
        cfg = self.cfg
        rig = self._load_rig()
        self._ensure(self.gen_dir, self.emissive_dir)
        backend = self.make_backend()
        if cfg.backend != "mock":
            problems = backend.preflight(need_normal=bool(cfg.graph.secondary_controlnet), need_style=bool(cfg.style_ref), need_sam=cfg.use_sam)
            if problems:
                raise PipelineError(f"{cfg.backend} preflight failed:\n - " + "\n - ".join(problems))
        views = [v for v in rig["views"] if not only_views or v["name"] in only_views]
        if not views:
            raise PipelineError("No views to generate (check rig.json / --views)")
        target_res = cfg.gen_res or int(rig.get("view_res", cfg.view_res))
        prompt = cfg.final_prompt()
        results: Dict[str, Any] = {}
        # merge with an existing manifest so partial re-runs keep other views
        manifest = {"views": {}}
        if os.path.exists(self.manifest_path):
            with open(self.manifest_path, "r", encoding="utf-8") as fh:
                manifest = json.load(fh)
        for i, v in enumerate(views):
            name = v["name"]
            files = v["files"]
            t0 = time.time()
            self.log.info(f"[{i + 1}/{len(views)}] view '{name}'")
            inputs = ViewInputs(name=name, color_png=os.path.join(self.work_dir, files["color"]),
                                depth_png=os.path.join(self.work_dir, files.get("depth", "")) if files.get("depth") else self._depth_png_from_exr(v),
                                depth_exr=os.path.join(self.work_dir, files["depth_exr"]) if files.get("depth_exr") else None,
                                normal_png=os.path.join(self.work_dir, files["normal"]) if files.get("normal") else None)
            seed = cfg.graph.seed + i if not only_views else cfg.graph.seed + [x["name"] for x in rig["views"]].index(name)

            def progress(value, maximum, node, _name=name):
                if value >= 0:
                    self.log.info(f"   [{_name}] sampling {value}/{maximum}")
                else:
                    self.log.debug(f"   [{_name}] executing node {node}")

            style_ref = cfg.style_ref
            if cfg.backend == "gemini" and cfg.gemini_consistency and results:
                # pass the first generated emissive pass as a style/motif reference for cross-view consistency
                first = next(iter(results.values()))
                first_png = os.path.join(self.work_dir, first["emissive"])
                ref8 = self._reference_copy(first_png, name)
                style_ref = [style_ref, ref8] if style_ref else [ref8]
            gen = backend.generate(inputs, self.gen_dir, prompt, cfg.negative_prompt, style_ref, seed, on_progress=progress)
            raw = read_png(gen.raw_png)
            if raw.shape[:2] != (target_res, target_res):
                raw = resize(raw, target_res, target_res)
            # Direct backends (Gemini 'emissive' mode) return only the glow; others are differenced against the albedo.
            base = None if gen.direct else read_png(inputs.color_png)
            mask = read_png(gen.mask_png)[..., 0] if gen.mask_png else None
            if cfg.silhouette_mask:
                sil = silhouette_from_depth(inputs.depth_exr, target_res, target_res)
                if sil is not None:
                    mask = sil if mask is None else mask * sil
            emissive, stats = extract_emissive(raw, base, cfg.extract, mask)
            out_png = write_png16(os.path.join(self.emissive_dir, f"{name}.png"), emissive)
            manifest["views"][name] = os.path.relpath(out_png, self.work_dir)
            results[name] = {"raw": os.path.relpath(gen.raw_png, self.work_dir), "mask": os.path.relpath(gen.mask_png, self.work_dir) if gen.mask_png else None,
                             "emissive": os.path.relpath(out_png, self.work_dir), "seconds": round(time.time() - t0, 1), "stats": stats,
                             "prompt_id": gen.prompt_id, "direct": gen.direct, "info": gen.info}
            self.log.info(f"   [{name}] emissive: {stats['nonzero_fraction']:.1%} non-black, extraction in {time.time() - t0:.1f}s")
        write_json(self.manifest_path, manifest)
        summary = self._usage_summary(results)
        write_json(os.path.join(self.gen_dir, "generation.json"),
                   {"backend": backend.name, "prompt": prompt, "views": results, **summary})
        return results

    def _usage_summary(self, results: dict) -> dict:
        """Total token usage (and list-price cost estimate when the model's price is known) across views."""
        from .gemini import add_usage, estimate_cost
        infos = [r.get("info") or {} for r in results.values()]
        usages = [i.get("usage") for i in infos if i.get("usage")]
        usages += [i.get("planner_usage") for i in infos if i.get("planner_usage")]
        if not usages:
            return {}
        usage = add_usage(*usages, count_images=False)
        model = next((i.get("model") for i in infos if i.get("model")), None)
        cost = estimate_cost(usage, model) if model else None
        self.log.info(f"   usage: {usage.get('images')} images, {usage.get('promptTokenCount', 0)} prompt tokens, "
                      f"{usage.get('candidatesTokenCount', 0)} output tokens"
                      + (f" (~${cost:.3f} at list price)" if cost is not None else " (model unpriced here)"))
        return {"model": model, "usage": usage, "estimated_cost_usd": round(cost, 4) if cost is not None else None}

    def export_glb(self, emissive_png: Optional[str] = None, out_glb: Optional[str] = None,
                   strength: Optional[float] = None, object_maps: Optional[Dict[str, Any]] = None,
                   uv_mode: Optional[str] = None, external: Optional[bool] = None, map_dir: Optional[str] = None,
                   map_name: Optional[str] = None, texcoord: Optional[int] = None) -> dict:
        """Attach baked emissive map(s) to the source asset's materials and export a GLB.

        ``emissive_png`` wires one map into every material. ``object_maps`` (``{object: png}`` or
        ``{object: {"png": ..., "uv_layer": ...}}``, as :meth:`post` records) wires each mesh object's
        own map into its materials -- multi-object assets bake one map per object, and a material
        shared between objects is split so each keeps its glow. With neither argument the maps are
        discovered in the output directory (``result.json`` / ``bake/bake.json``, else the single
        ``*_emissive.png``). ``uv_mode`` (default: the render rig's) is how the export regenerates UVs the
        pipeline created for objects whose source has none.

        Two ways out (``external``, default from ``cfg.glb_external_maps``):

        * embedded (Blender): the asset is re-imported and re-exported as a self-contained GLB --
          nodes are renamed (``Mesh_0``), vertices re-split, every texture embedded.
        * ``external``: the source GLB's JSON chunk is edited in place (``glb_attach``), the maps are
          written as PNG files in ``map_dir`` (default: next to the output GLB) and referenced by
          relative URI. BIN chunk byte-identical, node names / vertex split / existing images kept.
          ``.glb`` input only; ``map_name`` is a ``{asset}``/``{object}`` file-name template and
          ``texcoord`` forces the UV set (default: inferred from the bake's UV layer).
        """
        cfg = self.cfg
        strength = cfg.emission_strength if strength is None else strength
        if external is None:
            external = bool(cfg.glb_external_maps)
        map_dir = map_dir if map_dir is not None else cfg.glb_map_dir
        map_name = map_name or cfg.glb_map_name
        texcoord = texcoord if texcoord is not None else cfg.glb_texcoord
        if not emissive_png and not object_maps:
            emissive_png, object_maps = self._find_emissive_maps()
        if not out_glb:
            stem = os.path.splitext(os.path.basename(cfg.input or "asset"))[0]
            out_glb = os.path.join(self.output_dir, f"{stem}_emissive.glb")
        maps = self._resolve_maps(emissive_png, object_maps)
        if external:
            return self._export_glb_external(maps, out_glb, strength, map_dir, map_name, texcoord)
        return self._export_glb_embedded(maps, out_glb, strength, uv_mode)

    def _resolve_maps(self, emissive_png: Optional[str], object_maps: Optional[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        """``{object: {"png": abs 16-bit PNG, "uv_layer": ...}}`` -- one map under the key ``None``, or per-object maps."""
        if object_maps:
            maps = {}
            for name, entry in object_maps.items():
                png = entry if isinstance(entry, str) else (entry.get("png") or entry.get("emissive_map"))
                if not png or not os.path.exists(png):
                    raise PipelineError(f"emissive map for object '{name}' not found: {png}")
                maps[name] = {"png": os.path.abspath(png), "uv_layer": None if isinstance(entry, str) else entry.get("uv_layer")}
            return maps
        if not emissive_png or not os.path.exists(emissive_png):
            raise PipelineError(f"emissive map not found: {emissive_png}")
        return {None: {"png": os.path.abspath(emissive_png), "uv_layer": self.cfg.uv_layer}}

    def _export_glb_embedded(self, maps: Dict[str, Dict[str, Any]], out_glb: str, strength: float, uv_mode: Optional[str]) -> dict:
        """Blender path: re-import the asset, wire the maps, export a self-contained GLB."""
        cfg = self.cfg
        from .imageio import read_png, write_png8
        self._ensure(self.work_dir, os.path.dirname(self._blender_log("export_glb")))
        report = os.path.join(self.work_dir, "export_glb.json")
        if os.path.exists(report):
            os.remove(report)
        args = ["--input", os.path.abspath(cfg.input), "--output", os.path.abspath(out_glb),
                "--strength", str(strength), "--report", report]
        if None not in maps:
            # one 8-bit sRGB copy per object (glTF emissiveTexture is 8-bit sRGB)
            tex_dir = os.path.join(self.work_dir, "emissive_glb_8bit")
            self._ensure(tex_dir)
            for name, entry in maps.items():
                tex8 = os.path.join(tex_dir, _safe_filename(name) + ".png")
                write_png8(tex8, read_png(entry["png"]))
                entry["png"] = tex8
            maps_json = write_json(os.path.join(self.work_dir, "emissive_glb_maps.json"), maps)
            args += ["--object-maps", maps_json, "--uv-mode", self._uv_mode(uv_mode)]
            if cfg.uv_layer:
                args += ["--uv-layer", cfg.uv_layer]
        else:
            tex8 = os.path.join(self.work_dir, "emissive_glb_8bit.png")
            write_png8(tex8, read_png(maps[None]["png"]))
            args += ["--emissive", tex8]
            if cfg.uv_layer:
                args += ["--uv-layer", cfg.uv_layer]
        self._ensure(os.path.dirname(os.path.abspath(out_glb)))
        run_blender("export_glb", args, blender=cfg.blender, factory_startup=cfg.factory_startup,
                    log_path=self._blender_log("export_glb"))
        if not os.path.exists(report):
            raise BlenderError("GLB export produced no report; see the export_glb Blender log")
        with open(report, "r", encoding="utf-8") as fh:
            info = json.load(fh)
        self.log.info(f"   GLB: {out_glb} ({info['bytes'] / 1e6:.2f} MB, {info.get('images', 1)} emissive texture(s) embedded, "
                      f"strength {strength})")
        return info

    def _export_glb_external(self, maps: Dict[str, Dict[str, Any]], out_glb: str, strength: float,
                             map_dir: Optional[str], map_name: Optional[str], texcoord: Optional[int]) -> dict:
        """Edit the source GLB's JSON chunk: external map files + emissive on the materials, BIN untouched."""
        from .imageio import read_png, write_png8
        from .glb_attach import GlbError, attach_emissive, mesh_object_names, read_glb, relative_uri, write_glb
        cfg = self.cfg
        if not cfg.input.lower().endswith(".glb"):
            raise PipelineError(f"--external-maps edits the source GLB's JSON chunk instead of a Blender round-trip, so it needs a"
                                f" .glb input (got {os.path.basename(cfg.input)!r}); use the embedded export for other formats")
        try:
            gltf, binary = read_glb(cfg.input)
        except (GlbError, OSError, ValueError) as exc:
            raise PipelineError(str(exc)) from exc
        out_glb = os.path.abspath(out_glb)
        map_dir = os.path.abspath(map_dir or os.path.dirname(out_glb) or ".")
        self._ensure(map_dir)
        asset = _safe_filename(cfg.resolved_asset_id)

        def write_map(png: str, stem: str) -> str:
            path = os.path.join(map_dir, stem + ".png")
            write_png8(path, read_png(png))  # glTF emissiveTexture is 8-bit sRGB
            return relative_uri(path, os.path.dirname(out_glb))

        uris = {}
        if None in maps:  # one map for every mesh node: one file, one URI, no material splitting
            entry = maps[None]
            template = map_name or "{asset}_emissive"
            if "{object}" in template:
                raise PipelineError(f"--map-name {template!r} uses {{object}} but there is a single shared map; drop it or pass per-object maps")
            try:
                stem = _safe_filename(template.format(asset=asset))
            except (KeyError, IndexError, ValueError) as exc:
                raise PipelineError(f"--map-name {template!r}: use only the placeholder {{asset}} ({exc})") from exc
            uri = write_map(entry["png"], stem)
            uris = {name: {"uri": uri, "uv_layer": entry.get("uv_layer")} for name in mesh_object_names(gltf)}
        else:
            multi = len(maps) > 1
            template = map_name or ("{asset}_{object}_emissive" if multi else "{asset}_emissive")
            used = {}
            for name, entry in maps.items():
                try:
                    stem = _safe_filename(template.format(asset=asset, object=_safe_filename(name)))
                except (KeyError, IndexError, ValueError) as exc:
                    raise PipelineError(f"--map-name {template!r}: use only the placeholders {{asset}} and {{object}} ({exc})") from exc
                if stem in used:
                    raise PipelineError(f"--map-name {template!r} gives the same file for objects {used[stem]!r} and {name!r}; add {{object}}")
                used[stem] = name
                uris[name] = {"uri": write_map(entry["png"], stem), "uv_layer": entry.get("uv_layer")}
        try:
            gltf, report = attach_emissive(gltf, uris, strength, texcoord)
        except GlbError as exc:
            raise PipelineError(f"--external-maps: {exc}") from exc
        size = write_glb(out_glb, gltf, binary)
        for name, reason in report["skipped"].items():
            self.log.warning(f"   [{name}] {reason}")
        if report["missing"]:
            self.log.warning(f"   no mesh node for mapped objects {report['missing']}")
        for src, dst in report["split_materials"].items():
            self.log.info(f"   split material {src!r} (shared between objects with different maps) -> {', '.join(dst)}")
        for src, dst in report["split_meshes"].items():
            self.log.info(f"   split mesh {src!r} -> {', '.join(dst)}")
        self.log.info(f"   GLB: {out_glb} ({size / 1e6:.2f} MB, {report['images']} external emissive map(s) in {map_dir}, "
                      f"BIN chunk untouched, strength {strength})")
        return {"input": os.path.abspath(cfg.input), "output": out_glb, "strength": strength, "bytes": size,
                "external": True, "map_dir": map_dir, **report}

    def export_result_glb(self, result: dict, out_glb: Optional[str] = None, strength: Optional[float] = None) -> dict:
        """Export the GLB for a finished ``post()`` result: every mesh object's own emissive map."""
        objects = (result.get("outputs") or {}).get("objects") or {}
        maps = {name: {"png": o["emissive_map"], "uv_layer": o.get("uv_layer")}
                for name, o in objects.items() if o.get("emissive_map")}
        if not maps:
            raise PipelineError("the result carries no emissive PNG maps (were they disabled with --formats exr?)")
        return self.export_glb(out_glb=out_glb, strength=strength, object_maps=maps)

    def _find_emissive_maps(self) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
        """Maps for a bare ``export_glb()``: per-object maps recorded by ``post()`` / the bake, else the one map.

        Returns ``(emissive_png, object_maps)`` with exactly one set. Multi-object assets never have a
        single ``<asset>_emissive.png`` (that name is only used when the asset has one object).
        """
        asset_id = self.cfg.resolved_asset_id
        if os.path.exists(self.rig_path):
            try:
                with open(self.rig_path, "r", encoding="utf-8") as fh:
                    asset_id = json.load(fh).get("asset_id") or asset_id
            except (OSError, ValueError):
                pass
        recorded = {}
        if os.path.exists(self.result_path):
            try:
                with open(self.result_path, "r", encoding="utf-8") as fh:
                    res = json.load(fh)
                recorded = (res.get("outputs") or {}).get("objects") or {}
                asset_id = res.get("asset_id") or asset_id
            except (OSError, ValueError):
                recorded = {}
        if recorded:
            maps = {}
            for name, o in recorded.items():
                png = o.get("emissive_map")
                if png and not os.path.exists(png):  # output dir moved since the run
                    png = os.path.join(self.output_dir, os.path.basename(png))
                if png and os.path.exists(png):
                    maps[name] = {"png": png, "uv_layer": o.get("uv_layer")}
            if maps:
                return None, maps
        if os.path.exists(self.bake_json_path):  # e.g. run with --no-result: rebuild names from the bake
            try:
                with open(self.bake_json_path, "r", encoding="utf-8") as fh:
                    baked = json.load(fh)["objects"]
                maps = {}
                for name, info in baked.items():
                    # same naming as post(): <asset>_emissive.png for a single object, else <asset>_<object>_emissive.png
                    mid = "" if len(baked) == 1 or name == asset_id else f"{name}_"
                    png = os.path.join(self.output_dir, f"{asset_id}_{mid}emissive.png")
                    if os.path.exists(png):
                        maps[name] = {"png": png, "uv_layer": info.get("uv_layer")}
                if maps:
                    return None, maps
            except (OSError, ValueError, KeyError):
                pass
        exact = os.path.join(self.output_dir, f"{asset_id}_emissive.png")
        found = [exact] if os.path.exists(exact) else sorted(glob.glob(os.path.join(self.output_dir, "*_emissive.png")))
        if not found:
            raise PipelineError(f"no emissive map in {self.output_dir}; run the pipeline first or pass --emissive")
        if len(found) > 1:
            self.log.warning(f"   several maps in {self.output_dir} and no result.json; using {os.path.basename(found[0])}")
        return found[0], None

    def _reference_copy(self, emissive_png16: str, view_name: str) -> str:
        """8-bit sRGB copy of an emissive pass, usable as an image-model reference."""
        from .imageio import read_png, write_png8
        out = os.path.join(self.gen_dir, f"{view_name}_style_ref.png")
        write_png8(out, read_png(emissive_png16))
        return out

    def _depth_png_from_exr(self, view: dict) -> str:
        from .imageio import read_exr_gray, write_png8
        exr = os.path.join(self.work_dir, view["files"]["depth_exr"])
        out = os.path.join(self.views_dir, f"{view['name']}_depth.png")
        write_png8(out, 1.0 - read_exr_gray(exr))  # near = bright
        return out

    def _uv_mode(self, override: Optional[str] = None) -> str:
        """UV handling the bake / export must reproduce: an explicit flag, else what the render rig recorded, else the config."""
        if override:
            return override
        if os.path.exists(self.rig_path):
            try:
                return self._load_rig().get("uv_mode") or self.cfg.uv_mode
            except PipelineError:
                pass
        return self.cfg.uv_mode

    # ------------------------------------------------------------------ Stage 4
    def bake(self, uv_mode: Optional[str] = None) -> dict:
        cfg = self.cfg
        self._load_rig()
        self._ensure(self.bake_dir)
        if not os.path.exists(self.manifest_path):
            raise PipelineError(f"{self.manifest_path} not found - run the 'generate' stage first")
        args = ["--input", os.path.abspath(cfg.input), "--rig", self.rig_path, "--manifest", self.manifest_path,
                "--output-dir", self.bake_dir, "--resolution", cfg.texture_resolution, "--gamma", cfg.gamma,
                "--depth-epsilon", cfg.depth_epsilon, "--device", cfg.bake_device, "--bake-samples", cfg.bake_samples,
                "--coverage-res", cfg.coverage_res, "--seam-samples", cfg.seam_samples, "--uv-mode", self._uv_mode(uv_mode)]
        if cfg.uv_layer:
            args += ["--uv-layer", cfg.uv_layer]
        if cfg.save_blend:
            args.append("--save-blend")
        run_blender("bake", args, blender=cfg.blender, factory_startup=cfg.factory_startup, log_path=self._blender_log("bake"))
        with open(self.bake_json_path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    # ------------------------------------------------------------------ Stage 5
    def post(self) -> dict:
        cfg = self.cfg
        rig = self._load_rig()
        if not os.path.exists(self.bake_json_path):
            raise PipelineError(f"{self.bake_json_path} not found - run the 'bake' stage first")
        with open(self.bake_json_path, "r", encoding="utf-8") as fh:
            bake = json.load(fh)
        self._ensure(self.output_dir)
        asset_id = rig.get("asset_id") or cfg.resolved_asset_id
        objects: Dict[str, Any] = {}
        for name, info in bake["objects"].items():
            single = len(bake["objects"]) == 1
            res = process_object(name, os.path.join(self.bake_dir, info["raw_npy"]), os.path.join(self.bake_dir, info["island_png"]),
                                 self.output_dir, cfg.post, coverage_npy=os.path.join(self.bake_dir, info["coverage_npy"]) if info.get("coverage_npy") else None,
                                 seam_pairs=info.get("seam_pairs"), bake_info=info, asset_id=asset_id)
            if single:
                # rename single-object outputs to <asset>_emissive.png/.exr (design §6.2)
                res = self._rename_single(res, name, asset_id)
            objects[name] = {"emissive_map": res.emissive_png, "emissive_exr": res.emissive_exr, "preview": res.preview_png,
                             "uv_layer": info.get("uv_layer"), "metadata": res.metadata, "qa": res.qa}
            self.log.info(f"[{name}] wrote {os.path.basename(res.emissive_png or res.emissive_exr)} "
                          f"({res.metadata['non_zero_pixel_percentage']}% non-zero, {res.qa['black_fraction']:.1%} black)")
        first = next(iter(objects.values()))
        result = {
            "asset_id": asset_id,
            "status": "success",
            "outputs": {"emissive_map": first["emissive_map"], "emissive_exr_hdr": first["emissive_exr"], "metadata": first["metadata"],
                        "objects": objects},
            "qa": {k: v["qa"] for k, v in objects.items()},
            "views": bake.get("views") or [v["name"] for v in rig["views"]],
            "pipeline_version": __version__,
        }
        return result

    def _rename_single(self, res, obj_name: str, asset_id: str):
        from .postprocess import ObjectResult
        out = ObjectResult(obj_name)
        for attr, ext in (("emissive_png", ".png"), ("emissive_exr", ".exr"), ("preview_png", "_preview.png")):
            src = getattr(res, attr)
            if src and os.path.exists(src):
                dst = os.path.join(self.output_dir, f"{asset_id}_emissive{ext}")
                if os.path.abspath(src) != os.path.abspath(dst):
                    os.replace(src, dst)
                setattr(out, attr, dst)
        out.metadata, out.qa = res.metadata, res.qa
        return out

    # ------------------------------------------------------------------ full run
    def run(self, stages: Sequence[str] = ("render", "generate", "bake", "post"), write_result: bool = True) -> dict:
        cfg = self.cfg
        self._ensure(self.work_dir, os.path.dirname(self._blender_log("run")))
        t0 = time.time()
        self.log.info(f"emissive-gen {__version__} | asset={cfg.input or '-'} | work_dir={self.work_dir} | backend={cfg.backend}")
        if "render" in stages:
            with stage("Stage 1/5  Blender multi-view render rig", self.log):
                rig = self.render()
                cov = rig.get("coverage", {})
                self.log.info(f"   {len(rig['views'])} views, coverage: {cov}")
        if "generate" in stages:
            with stage(f"Stage 2-3/5  generation ({cfg.backend}) + emissive extraction", self.log):
                self.generate()
        if "bake" in stages:
            with stage("Stage 4/5  Blender reprojection & Cycles bake", self.log):
                self.bake()
        with stage("Stage 5/5  post-processing & export", self.log):
            result = self.post()
        gen_json = os.path.join(self.gen_dir, "generation.json")
        if os.path.exists(gen_json):
            with open(gen_json, "r", encoding="utf-8") as fh:
                gen = json.load(fh)
            if gen.get("usage"):
                result["generation"] = {"backend": gen.get("backend"), "model": gen.get("model"),
                                        "usage": gen.get("usage"), "estimated_cost_usd": gen.get("estimated_cost_usd")}
        if cfg.glb_output:
            n = len(result["outputs"]["objects"])
            with stage(f"Export GLB with emissive map{'s' if n > 1 else ''} ({n} object{'s' if n > 1 else ''})", self.log):
                info = self.export_result_glb(result, cfg.glb_output)
            result["outputs"]["glb"] = info["output"]
            result["glb_export"] = {k: v for k, v in info.items() if k != "output"}
        result["execution_time_seconds"] = round(time.time() - t0, 1)
        if write_result:
            write_json(self.result_path, result)
            self.log.info(f"result: {self.result_path} ({result['execution_time_seconds']}s)")
        return result
