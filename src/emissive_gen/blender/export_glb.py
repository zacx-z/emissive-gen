"""Attach emissive texture map(s) to the source asset's materials and export a GLB.

Runs inside Blender (headless), in one of two modes::

    # one map for every material
    blender --background --factory-startup --python export_glb.py -- \
        --input asset.glb --emissive map_8bit.png --output asset_emissive.glb --strength 3.0

    # one map per mesh object (multi-object assets bake one map per object)
    blender --background --factory-startup --python export_glb.py -- \
        --input asset.glb --object-maps maps.json --output asset_emissive.glb --uv-mode smart

``maps.json`` is ``{object: {"png": map_8bit.png, "uv_layer": "UVMap"}}`` (a bare path per object is
also accepted). Only the mapped objects' materials are touched. A material shared by objects with
*different* maps is duplicated per object so each keeps its own glow, and each map is wired through
a UV Map node naming the UV layer it was baked to (``--uv-mode`` mirrors the render rig's UV handling
for objects whose UVs the pipeline had to generate).

Every material with a Principled BSDF that receives a map gets an Image Texture node wired into
Emission Color, Emission Strength set to --strength (exported as KHR_materials_emissive_strength),
and all textures embedded so the GLB is self-contained. Emissive images must already be 8-bit
sRGB-encoded (glTF emissiveTexture is sRGB); the caller down-converts the 16-bit pipeline output.
"""
import argparse
import json
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bl_common as bl  # noqa: E402


def log(msg: str) -> None:
    print(f"[blender] {msg}", flush=True)


def find_bsdf(mat):
    if not mat.use_nodes or not mat.node_tree:
        return None
    for node in mat.node_tree.nodes:
        if node.type == "BSDF_PRINCIPLED":
            return node
    return None


def emission_socket(bsdf):
    for name in ("Emission Color", "Emission"):
        sock = bsdf.inputs.get(name)
        if sock is not None:
            return sock
    return None


def wire_emissive(mat, img, uv_layer, strength) -> bool:
    """Wire ``img`` into ``mat``'s Principled BSDF emission input. False if the material has none."""
    bsdf = find_bsdf(mat)
    sock = emission_socket(bsdf) if bsdf else None
    if sock is None:
        return False
    nt = mat.node_tree
    for node in [n for n in nt.nodes if n.type == "TEX_IMAGE" and n.label == "emissive"]:
        nt.nodes.remove(node)
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.label = "emissive"
    tex.name = "emissive_tex"
    tex.location = (bsdf.location.x - 320, bsdf.location.y - 520)
    if uv_layer:
        uv = nt.nodes.new("ShaderNodeUVMap")
        uv.uv_map = uv_layer
        uv.location = (tex.location.x - 220, tex.location.y)
        nt.links.new(uv.outputs["UV"], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], sock)
    s = bsdf.inputs.get("Emission Strength")
    if s is not None:
        s.default_value = strength
    return True


def load_object_maps(path: str) -> dict:
    """Normalise a mapping file to ``{object: {"png": abs path, "uv_layer": name | None}}``."""
    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    if not isinstance(raw, dict) or not raw:
        raise SystemExit(f"{path}: expected a non-empty JSON object {{object: png | {{png, uv_layer}}}}")
    base = os.path.dirname(os.path.abspath(path))
    maps = {}
    for name, entry in raw.items():
        entry = {"png": entry} if isinstance(entry, str) else dict(entry or {})
        png = entry.get("png") or entry.get("emissive_map")
        if not png:
            raise SystemExit(f"{path}: no 'png' for object '{name}'")
        if not os.path.isabs(png):
            png = os.path.join(base, png)
        if not os.path.exists(png):
            raise SystemExit(f"Missing emissive image for '{name}': {png}")
        maps[name] = {"png": os.path.normpath(png), "uv_layer": entry.get("uv_layer")}
    return maps


def prepare_uv(ob, uv_mode: str, uv_layer):
    """``(attach, uv_layer)`` for an object's map: ``attach`` is False when it cannot carry a texture;
    ``uv_layer`` names the UV map to wire (None = the object's active UV map, no UV node needed).

    Mirrors the render rig: the named layer if the object has it, else smart-project when the object
    has no UVs (``uv_mode``), so a map baked to pipeline-generated UVs lands on the same layout.
    """
    had_uv = len(ob.data.uv_layers) > 0
    try:
        active = bl.ensure_uv_layer(ob, uv_mode, uv_layer)
    except Exception as exc:  # e.g. --uv-mode keep on an object without UVs
        log(f"WARNING: '{ob.name}': {exc}; its emissive map is not attached")
        return False, None
    if uv_layer:
        return True, uv_layer
    if not had_uv or uv_mode == "force":
        log(f"'{ob.name}': UVs generated again with '{uv_mode}' mode -> '{active}' (as the render rig did)")
        return True, active
    return True, None


def attach_single(meshes, args, image_for, wanted):
    """One map wired into every material with a Principled BSDF."""
    img = image_for(args.emissive)
    for ob in meshes:
        if len(ob.data.uv_layers) == 0:
            log(f"WARNING: '{ob.name}' has no UV layers; the emissive texture cannot be mapped on it")
    touched = []
    for mat in bpy.data.materials:
        if wanted is not None and mat.name not in wanted:
            continue
        if wire_emissive(mat, img, args.uv_layer, args.strength):
            touched.append(mat.name)
        else:
            log(f"skip {mat.name}: no Principled BSDF / emission input")
    if not touched:
        raise SystemExit("no material received the emissive texture")
    log(f"wired emissive into {len(touched)} material(s): {', '.join(touched)} (strength {args.strength})")
    return {"emissive": os.path.abspath(args.emissive), "materials": touched, "objects": None, "split_materials": None}


def attach_per_object(meshes, maps, args, image_for, wanted):
    """Each mapped object's own map into the materials of its slots (shared materials are split)."""
    by_name = {o.name: o for o in meshes}
    missing = sorted(set(maps) - set(by_name))
    if missing:
        log(f"WARNING: mapped objects not found in the asset: {missing}")
    unmapped = sorted(set(by_name) - set(maps))
    if unmapped:
        log(f"no emissive map for {unmapped}; their materials are left untouched")
    # A material used by objects with *different* maps (or by a mapped and an unmapped object) cannot carry
    # both glows: it is duplicated per object. Objects sharing one map keep sharing the material.
    key = {o.name: maps[o.name]["png"] for o in meshes if o.name in maps}
    users = {}
    for ob in meshes:
        for slot in ob.material_slots:
            if slot.material is not None:
                users.setdefault(slot.material, set()).add(key.get(ob.name))
    conflict = {m for m, keys in users.items() if len(keys) > 1}
    copies = {}  # (object name, source material) -> per-object copy
    objects, split = {}, {}
    for ob in meshes:
        if ob.name not in maps:
            continue
        entry = maps[ob.name]
        want_uv = entry["uv_layer"] or args.uv_layer
        if want_uv and want_uv not in ob.data.uv_layers:
            log(f"WARNING: '{ob.name}' has no UV layer '{want_uv}' in the source asset "
                f"(has: {[l.name for l in ob.data.uv_layers]}); using its active UV map")
            want_uv = None
        attach, uv = prepare_uv(ob, args.uv_mode, want_uv)
        if not attach:
            continue
        img = image_for(entry["png"])
        if len(ob.material_slots) == 0:
            log(f"WARNING: '{ob.name}' has no material slots; its emissive map is not attached")
        touched = []
        for slot in ob.material_slots:
            mat = slot.material
            if mat is None:
                log(f"WARNING: '{ob.name}' has an empty material slot; skipped")
                continue
            if mat in conflict:
                if (ob.name, mat) not in copies:
                    cp = mat.copy()
                    cp.name = f"{mat.name}_{ob.name}"[:63]
                    copies[(ob.name, mat)] = cp
                    split.setdefault(mat.name, []).append(cp.name)
                slot.material = mat = copies[(ob.name, mat)]
            if wanted is not None and mat.name not in wanted:
                continue
            if wire_emissive(mat, img, uv, args.strength):
                touched.append(mat.name)
            else:
                log(f"skip {mat.name} on '{ob.name}': no Principled BSDF / emission input")
        if not touched:
            log(f"WARNING: '{ob.name}': no material received its emissive map")
        objects[ob.name] = {"emissive": entry["png"], "uv_layer": uv, "materials": touched}
        log(f"wired {os.path.basename(entry['png'])} into {len(touched)} material(s) of '{ob.name}' "
            f"(uv '{uv or 'active'}', strength {args.strength})")
    if not any(o["materials"] for o in objects.values()):
        raise SystemExit("no material received an emissive texture")
    if split:
        log(f"split {len(split)} material(s) shared between objects with different maps: "
            + ", ".join(f"{src} -> {', '.join(dst)}" for src, dst in split.items()))
    return {"emissive": None, "materials": sorted({m for o in objects.values() for m in o["materials"]}),
            "objects": objects, "split_materials": split}


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--emissive", default=None, help="one 8-bit sRGB emissive PNG wired into every material")
    ap.add_argument("--object-maps", default=None,
                    help="JSON {object: png | {png, uv_layer}}: each mesh object's own emissive map")
    ap.add_argument("--output", required=True)
    ap.add_argument("--strength", type=float, default=3.0)
    ap.add_argument("--uv-layer", default=None,
                    help="UV map name the emissive texture uses (default: active UV map; per-object uv_layer wins)")
    ap.add_argument("--uv-mode", default="smart", choices=["keep", "smart", "force"],
                    help="With --object-maps: the run's --uv-mode, so objects whose UVs the pipeline generated get them again")
    ap.add_argument("--materials", default=None, help="Comma list of material names to touch (default: all)")
    ap.add_argument("--report", default=None, help="Write a JSON report here")
    args = ap.parse_args(argv)
    if bool(args.emissive) == bool(args.object_maps):
        raise SystemExit("pass exactly one of --emissive or --object-maps")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    meshes = bl.import_asset(args.input)
    if not meshes:
        raise SystemExit("no mesh objects in input")
    log(f"imported {args.input}: {len(meshes)} mesh object(s), {len(bpy.data.materials)} materials")

    images = {}

    def image_for(png: str):
        if png not in images:
            img = bpy.data.images.load(os.path.abspath(png), check_existing=True)
            img.colorspace_settings.name = "sRGB"
            img.alpha_mode = "CHANNEL_PACKED"
            images[png] = img
        return images[png]

    wanted = {m.strip() for m in args.materials.split(",")} if args.materials else None
    if args.object_maps:
        result = attach_per_object(meshes, load_object_maps(args.object_maps), args, image_for, wanted)
    else:
        if not os.path.exists(args.emissive):
            raise SystemExit(f"Missing emissive image: {args.emissive}")
        result = attach_single(meshes, args, image_for, wanted)

    out = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=out, export_format="GLB", use_selection=False,
                              export_image_format="AUTO", export_materials="EXPORT",
                              export_yup=True, export_apply=False, export_animations=False)
    log(f"wrote {out} ({os.path.getsize(out) / 1e6:.2f} MB, {len(images)} emissive texture(s))")
    if args.report:
        with open(args.report, "w", encoding="utf-8") as fh:
            json.dump({"input": os.path.abspath(args.input), "output": out, "strength": args.strength,
                       "images": len(images), "bytes": os.path.getsize(out), **result}, fh, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
