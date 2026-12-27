"""Stage 1 - Blender asset pre-processing & multi-view render passes.

Run headless::

    blender --background --factory-startup --python render_rig.py -- \
        --input asset.glb --output-dir work --views auto --view-res 1024

Produces per-view unlit passes (albedo, depth, normal, object/material ID) plus a
``rig.json`` describing the normalisation, the camera rig and the rendered files.
The bake engine (Stage 4) reuses the exact camera parameters recorded here.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bl_common as bl  # noqa: E402


def parse_args(argv):
    p = argparse.ArgumentParser(prog="render_rig.py", description="Stage 1: Blender multi-view render rig")
    p.add_argument("--input", required=True, help="3D asset (.fbx/.obj/.gltf/.glb/.blend/.stl/.ply/.usd)")
    p.add_argument("--output-dir", required=True, help="Working directory for views/ and rig.json")
    p.add_argument("--views", default="auto", help="'auto', a count (6/10/14) or a comma list of view names")
    p.add_argument("--projection", default="ortho", choices=["ortho", "perspective"])
    p.add_argument("--view-res", type=int, default=1024, help="Square render resolution per view")
    p.add_argument("--padding", type=float, default=1.08, help="Framing padding multiplier around the asset")
    p.add_argument("--uv-mode", default="smart", choices=["keep", "smart", "force"],
                   help="keep: require UVs, smart: Smart UV Project when missing, force: always re-unwrap")
    p.add_argument("--uv-layer", default=None, help="UV map name to use (default: active map)")
    p.add_argument("--engine", default="CYCLES", help="CYCLES or BLENDER_EEVEE")
    p.add_argument("--device", default="CPU", choices=["CPU", "GPU"])
    p.add_argument("--passes", default="color,depth,normal,id", help="Comma list: color,depth,normal,id")
    p.add_argument("--normal-space", default="world", choices=["world", "camera"],
                   help="Normal pass encoding: world-space normals or view-space (camera) normals")
    p.add_argument("--depth-invert", default="on", choices=["on", "off"],
                   help="Store the ControlNet depth PNG with near=bright (MiDaS/Depth-Anything convention)")
    p.add_argument("--adaptive", default="on", choices=["on", "off"], help="Add diagonal views when coverage is low")
    p.add_argument("--min-coverage", type=float, default=0.9, help="Visible-surface fraction required before adding diagonals")
    p.add_argument("--coverage-gain", type=float, default=0.02,
                   help="Add diagonal views only if they raise coverage by at least this much (enclosed geometry never becomes visible)")
    p.add_argument("--coverage-samples", type=int, default=10000, help="Surface samples for the coverage estimate")
    p.add_argument("--distance", type=float, default=3.0, help="Camera distance (asset has unit extent)")
    p.add_argument("--save-blend", action="store_true", help="Also save the prepared scene as scene.blend")
    p.add_argument("--rig-json", default=None, help="Output path for rig.json (default: <output-dir>/rig.json)")
    return p.parse_args(argv)


def _triple(name, direction, up_hint):
    return (name, tuple(direction), tuple(up_hint))


def resolve_views(spec: str):
    """Return an ordered list of (view_name, direction, up_hint) candidates and whether it is adaptive."""
    spec = spec.strip()
    axis = [_triple(n, d, u) for n, (d, u) in bl.AXIS_VIEWS.items()]
    upper = [_triple(n, d, (0.0, 0.0, 1.0)) for n, d in bl.DIAG_UPPER.items()]
    lower = [_triple(n, d, (0.0, 0.0, 1.0)) for n, d in bl.DIAG_LOWER.items()]
    if spec == "auto":
        return axis + upper + lower, True
    if spec.isdigit():
        n = int(spec)
        views = list(axis)
        if n >= 10:
            views += upper
        if n >= 14:
            views += lower
        return views, False
    names = [s.strip() for s in spec.split(",") if s.strip()]
    out = []
    for name in names:
        if name in bl.AXIS_VIEWS:
            d, u = bl.AXIS_VIEWS[name]
            out.append(_triple(name, d, u))
        elif name in bl.DIAG_UPPER:
            out.append(_triple(name, bl.DIAG_UPPER[name], (0.0, 0.0, 1.0)))
        elif name in bl.DIAG_LOWER:
            out.append(_triple(name, bl.DIAG_LOWER[name], (0.0, 0.0, 1.0)))
        else:
            raise SystemExit(f"Unknown view '{name}'. Known: {sorted(bl.ALL_VIEWS)}")
    return out, False


def main(argv=None) -> int:
    args = parse_args(bl.parse_blender_args(argv))
    t_start = time.time()
    out_dir = os.path.abspath(args.output_dir)
    views_dir = os.path.join(out_dir, "views")
    os.makedirs(views_dir, exist_ok=True)
    passes = {s.strip() for s in args.passes.split(",") if s.strip()}

    bl.reset_scene(engine=args.engine, device=args.device, samples=1)
    bl.configure_render(args.view_res, args.view_res)
    scene = bpy.context.scene

    # --- import -------------------------------------------------------------
    objs = bl.import_asset(args.input)
    meshes = [o for o in objs if o.type == "MESH" and len(o.data.polygons) > 0]
    if not meshes:
        raise SystemExit("Asset contains no mesh geometry")
    bl.log(f"imported {len(meshes)} mesh object(s): {[o.name for o in meshes]}")

    uv_layers = {}
    for ob in meshes:
        uv_layers[ob.name] = bl.ensure_uv_layer(ob, args.uv_mode, args.uv_layer)

    # Existing emission sources must be detected before we relink materials for the albedo pass.
    emissive_objects = [ob.name for ob in meshes if any(bl.material_is_emissive(s.material) for s in ob.material_slots)]

    # --- normalise to the canonical unit box -------------------------------------
    center, scale = bl.compute_normalization(meshes)
    bl.apply_normalization(meshes, center, scale)
    bmin, bmax = bl.world_bbox(meshes)
    bl.log(f"normalized: centre={np.round(center, 4).tolist()} scale={scale:.5f} -> extent {np.round(bmax - bmin, 3).tolist()}")

    # --- choose views (adaptive coverage) ---------------------------------------
    candidates, auto_spec = resolve_views(args.views)
    adaptive = auto_spec and args.adaptive == "on"
    chosen = [c[0] for c in (candidates[:6] if auto_spec else candidates)]
    coverage_info = {"method": "fixed", "chosen": chosen}
    if auto_spec and args.adaptive == "off":
        coverage_info["reason"] = "adaptive disabled; using the 6 axis views"
    if adaptive:
        pts, nrms = bl.surface_samples(meshes, args.coverage_samples, seed=0)
        sets = [candidates[:6], candidates[:10], candidates[:14]]
        fractions = []
        for s in sets:
            vis = bl.visible_fraction(pts, nrms, [c[1] for c in s])
            fractions.append(float(vis.mean()))
        coverage_info = {"method": "raycast", "samples": int(len(pts)), "min_coverage": args.min_coverage,
                         "fractions": {"6": fractions[0], "10": fractions[1], "14": fractions[2]}}
        best = max(fractions)
        if fractions[0] >= args.min_coverage or best - fractions[0] < args.coverage_gain:
            # target met, or diagonals cannot recover the hidden surface (enclosed geometry): cheap rig
            chosen = [c[0] for c in sets[0]]
        else:
            # smallest set that reaches the target, else the smallest within `coverage_gain` of the best achievable
            chosen = [c[0] for c in sets[1]]
            for s, f in zip(sets[1:], fractions[1:]):
                if f >= args.min_coverage or f >= best - args.coverage_gain:
                    chosen = [c[0] for c in s]
                    break
        coverage_info["chosen"] = chosen
        coverage_info["achieved"] = fractions[{6: 0, 10: 1, 14: 2}[len(chosen)]]
        coverage_info["marginal_gain"] = args.coverage_gain
        bl.log(f"coverage: 6={fractions[0]:.3f} 10={fractions[1]:.3f} 14={fractions[2]:.3f} -> {len(chosen)} views")

    # --- cameras ---------------------------------------------------------------
    view_records = []
    for name, direction, up_hint in candidates:
        if name not in chosen:
            continue
        rec = bl.camera_view(name, direction, up_hint, args.projection, bmin, bmax, args.padding,
                             args.view_res, args.view_res, distance=args.distance)
        rec["files"] = {}
        view_records.append(rec)
    cam_lookup = {r["name"]: bpy.data.objects[f"cam_{r['name']}"] for r in view_records}

    # --- render passes -----------------------------------------------------------
    t0 = time.time()
    if "color" in passes:
        bl.set_world_color((0.0, 0.0, 0.0))
        bl.albedo_override(meshes)
        for rec in view_records:
            scene.camera = cam_lookup[rec["name"]]
            path = os.path.join(views_dir, f"{rec['name']}_color.png")
            bl.render_still(path, "PNG", "8")
            rec["files"]["color"] = bl.rel(path, out_dir)
        bl.restore_surface_links(meshes)
        bl.restore_materials(meshes)

    if "depth" in passes:
        bl.set_world_color((1.0, 1.0, 1.0))
        for rec in view_records:
            scene.camera = cam_lookup[rec["name"]]
            mat = bl.depth_material(rec["clip_start"], rec["clip_end"], invert=False)
            bl.override_materials(meshes, lambda key, ob, orig, m=mat: m)
            path = os.path.join(views_dir, f"{rec['name']}_depth.exr")
            bl.render_still(path, "OPEN_EXR", "32")
            rec["files"]["depth_exr"] = bl.rel(path, out_dir)
            if args.depth_invert == "on":
                mat_inv = bl.depth_material(rec["clip_start"], rec["clip_end"], invert=True)
                bl.override_materials(meshes, lambda key, ob, orig, m=mat_inv: m)
            path = os.path.join(views_dir, f"{rec['name']}_depth.png")
            bl.render_still(path, "PNG", "8")
            rec["files"]["depth"] = bl.rel(path, out_dir)
            rec["depth_png_inverted"] = args.depth_invert == "on"
        bl.restore_materials(meshes)

    if "normal" in passes:
        bl.set_world_color((0.0, 0.0, 0.0))
        for rec in view_records:
            scene.camera = cam_lookup[rec["name"]]
            if args.normal_space == "camera":
                mat = bl.normal_material("camera", tuple(rec["axis_x"]), tuple(rec["axis_y"]), tuple(rec["axis_z"]))
            else:
                mat = bl.normal_material("world")
            bl.override_materials(meshes, lambda key, ob, orig, m=mat: m)
            path = os.path.join(views_dir, f"{rec['name']}_normal.png")
            bl.render_still(path, "PNG", "8")
            rec["files"]["normal"] = bl.rel(path, out_dir)
        bl.restore_materials(meshes)

    if "id" in passes:
        bl.set_world_color((0.0, 0.0, 0.0))
        legend = None
        for rec in view_records:
            scene.camera = cam_lookup[rec["name"]]
            legend = bl.id_materials(meshes)
            path = os.path.join(views_dir, f"{rec['name']}_id.png")
            bl.render_still(path, "PNG", "8")
            rec["files"]["id"] = bl.rel(path, out_dir)
        bl.restore_materials(meshes)
    else:
        legend = {ob.name: {"emissive_material": ob.name in emissive_objects} for ob in meshes}

    bl.log(f"rendered {len(view_records)} views in {time.time() - t0:.1f}s")

    if args.save_blend:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out_dir, "scene.blend"))

    rig = {
        "schema": "emissive-gen/rig/v1",
        "input": os.path.abspath(args.input),
        "asset_id": os.path.splitext(os.path.basename(args.input))[0],
        "engine": args.engine,
        "projection": args.projection,
        "view_res": args.view_res,
        "normal_space": args.normal_space,
        "uv_mode": args.uv_mode,  # how UVs were prepared; bake / export re-import the asset and must reproduce it
        "uv_layer": args.uv_layer,
        "normalization": {"center": center, "scale": scale, "unit_extent": 1.0,
                          "bbox_min": [float(v) for v in bmin], "bbox_max": [float(v) for v in bmax]},
        "objects": [{"name": ob.name, "uv_layer": uv_layers[ob.name], "polygons": len(ob.data.polygons),
                     "materials": [s.material.name if s.material else None for s in ob.material_slots]} for ob in meshes],
        "emissive_objects": emissive_objects,
        "id_legend": legend or {},
        "coverage": coverage_info,
        "views": view_records,
    }
    rig_path = args.rig_json or os.path.join(out_dir, "rig.json")
    bl.write_json(rig_path, rig)
    bl.log(f"wrote {rig_path} ({time.time() - t_start:.1f}s total)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
