"""Create a small hard-surface test asset (glTF) for pipeline tests.

    blender --background --factory-startup --python make_test_asset.py -- --out examples/assets/test_pod.glb
"""
import argparse
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bl_common as bl


def material(name, base, metallic=0.0, emission=None, emission_strength=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    p = mat.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*base, 1.0)
    p.inputs["Metallic"].default_value = metallic
    p.inputs["Roughness"].default_value = 0.5
    if emission:
        p.inputs["Emission Color"].default_value = (*emission, 1.0)
        p.inputs["Emission Strength"].default_value = emission_strength
    return mat


def cube(name, loc, scale, mat, bevel=0.02):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    ob = bpy.context.object
    ob.name = name
    ob.scale = scale
    bpy.ops.object.transform_apply(scale=True)
    if bevel:
        mod = ob.modifiers.new("Bevel", "BEVEL")
        mod.width = bevel
        mod.segments = 3
        bpy.ops.object.modifier_apply(modifier=mod.name)
    ob.data.materials.append(mat)
    bl._smart_uv_project(ob)
    return ob


def main():
    argv = bl.parse_blender_args()
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--no-uv", action="store_true", help="Leave the hull without UVs (tests smart UV fallback)")
    p.add_argument("--join", action="store_true", help="Join everything into a single multi-material object")
    args = p.parse_args(argv)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    hull = material("Hull", (0.18, 0.19, 0.22), metallic=0.6)
    glow = material("LED_Strip", (0.02, 0.02, 0.02), emission=(0.1, 0.9, 1.0), emission_strength=4.0)
    panel = material("Panel", (0.35, 0.33, 0.3))

    body = cube("Pod_Hull", (0, 0, 0), (1.0, 1.4, 0.8), hull, bevel=0.06)
    cube("Pod_Fin", (0, 0.5, 0.55), (0.08, 0.6, 0.4), hull)
    cube("Pod_Panel_L", (-0.51, -0.2, 0.05), (0.03, 0.5, 0.4), panel, bevel=0.01)
    cube("Pod_Panel_R", (0.51, -0.2, 0.05), (0.03, 0.5, 0.4), panel, bevel=0.01)
    cube("Pod_LED", (0, -0.71, 0.2), (0.7, 0.02, 0.06), glow, bevel=0.0)
    cube("Pod_Thruster", (0, 0.72, -0.1), (0.5, 0.1, 0.5), panel, bevel=0.04)

    if args.no_uv:
        body.data.uv_layers.remove(body.data.uv_layers[0])

    if args.join:
        bpy.ops.object.select_all(action="SELECT")
        bpy.context.view_layer.objects.active = body
        bpy.ops.object.join()
        body.name = "Pod"

    bpy.ops.object.select_all(action="SELECT")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=args.out, export_format="GLB", use_selection=True, export_apply=True)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
