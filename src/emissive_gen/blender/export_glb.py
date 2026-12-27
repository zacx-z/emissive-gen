"""Attach an emissive texture map to the source asset's materials and export a GLB.

Runs inside Blender (headless):

    blender --background --factory-startup --python export_glb.py -- \
        --input asset.glb --emissive map_8bit.png --output asset_emissive.glb --strength 3.0

Every material with a Principled BSDF gets an Image Texture node wired into Emission Color,
Emission Strength set to --strength (exported as KHR_materials_emissive_strength), and all
textures embedded so the GLB is self-contained. The emissive image must already be 8-bit
sRGB-encoded (glTF emissiveTexture is sRGB); the caller down-converts the 16-bit pipeline
output for that.
"""
import argparse
import json
import os
import sys

import bpy


def log(msg: str) -> None:
    print(f"[glb] {msg}", flush=True)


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


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--emissive", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--strength", type=float, default=3.0)
    ap.add_argument("--uv-layer", default=None, help="UV map name the emissive texture uses (default: active render UV)")
    ap.add_argument("--materials", default=None, help="Comma list of material names to touch (default: all)")
    ap.add_argument("--report", default=None, help="Write a JSON report here")
    args = ap.parse_args(argv)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=os.path.abspath(args.input))
    log(f"imported {args.input}: {len(bpy.data.objects)} objects, {len(bpy.data.materials)} materials")
    if not any(o.type == "MESH" for o in bpy.data.objects):
        raise SystemExit("no mesh objects in input")

    img = bpy.data.images.load(os.path.abspath(args.emissive), check_existing=True)
    img.colorspace_settings.name = "sRGB"
    img.alpha_mode = "CHANNEL_PACKED"

    wanted = {m.strip() for m in args.materials.split(",")} if args.materials else None
    touched = []
    for mat in bpy.data.materials:
        if wanted is not None and mat.name not in wanted:
            continue
        bsdf = find_bsdf(mat)
        sock = emission_socket(bsdf) if bsdf else None
        if sock is None:
            log(f"skip {mat.name}: no Principled BSDF / emission input")
            continue
        nt = mat.node_tree
        for node in [n for n in nt.nodes if n.type == "TEX_IMAGE" and n.label == "emissive"]:
            nt.nodes.remove(node)
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        tex.label = "emissive"
        tex.name = "emissive_tex"
        tex.location = (bsdf.location.x - 320, bsdf.location.y - 520)
        if args.uv_layer:
            uv = nt.nodes.new("ShaderNodeUVMap")
            uv.uv_map = args.uv_layer
            uv.location = (tex.location.x - 220, tex.location.y)
            nt.links.new(uv.outputs["UV"], tex.inputs["Vector"])
        nt.links.new(tex.outputs["Color"], sock)
        strength = bsdf.inputs.get("Emission Strength")
        if strength is not None:
            strength.default_value = args.strength
        touched.append(mat.name)
    if not touched:
        raise SystemExit("no material received the emissive texture")
    log(f"wired emissive into {len(touched)} material(s): {', '.join(touched)} (strength {args.strength})")

    out = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=out, export_format="GLB", use_selection=False,
                              export_image_format="AUTO", export_materials="EXPORT",
                              export_yup=True, export_apply=False, export_animations=False)
    log(f"wrote {out} ({os.path.getsize(out) / 1e6:.2f} MB)")
    if args.report:
        with open(args.report, "w", encoding="utf-8") as fh:
            json.dump({"input": os.path.abspath(args.input), "output": out, "emissive": os.path.abspath(args.emissive),
                       "strength": args.strength, "materials": touched, "bytes": os.path.getsize(out)}, fh, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
