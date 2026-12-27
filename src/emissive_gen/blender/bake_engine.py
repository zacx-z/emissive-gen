"""Stage 4 - Blender camera reprojection & Cycles texture baking.

Run headless::

    blender --background --factory-startup --python bake_engine.py -- \
        --input asset.glb --rig work/rig.json --output-dir work/bake

For every mesh object this builds an emission material whose colour is the
angle-weighted blend of all per-view emissive images projected back onto the
surface with the exact cameras recorded in ``rig.json``::

    W_i = visibility_i * max(0, n . to_camera_i) ^ gamma
    color = sum_i(W_i * emissive_i(proj_i(p))) / sum_i(W_i)

``visibility_i`` is a depth-buffer test against the depth pass rendered from the
same camera (Stage 1): fragments behind the visible surface get zero weight, so
back faces and occluded cavities never receive bleed-through. The material is
baked to the object's UV map with Cycles (``type='EMIT'``) and written as exact
float32 numpy arrays together with a UV island mask, a view-coverage map and
UV seam sample pairs for QA.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import List

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bl_common as bl  # noqa: E402


def parse_args(argv):
    p = argparse.ArgumentParser(prog="bake_engine.py", description="Stage 4: Blender reprojection & bake")
    p.add_argument("--input", required=True, help="Original 3D asset")
    p.add_argument("--rig", required=True, help="rig.json written by the render rig (Stage 1)")
    p.add_argument("--manifest", default=None,
                   help="bake_manifest.json {'views': {view: emissive.png}} (default: --emissive-dir/<view>.png)")
    p.add_argument("--emissive-dir", default=None, help="Directory with <view>.png emissive images")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--resolution", type=int, default=2048, help="Emissive texture resolution per object")
    p.add_argument("--gamma", type=float, default=2.0, help="Grazing-angle weight exponent (W = (n.v)^gamma)")
    p.add_argument("--depth-epsilon", type=float, default=0.01,
                   help="Occlusion depth tolerance as a fraction of the camera clip range")
    p.add_argument("--uv-layer", default=None, help="Override the UV map name for all objects")
    p.add_argument("--uv-mode", default=None, choices=["keep", "smart", "force"],
                   help="How the render rig prepared UVs (default: rig.json's uv_mode, else smart). The bake re-imports the "
                        "source asset, so UVs the rig generated (smart when missing / force) are created again the same way")
    p.add_argument("--device", default="CPU", choices=["CPU", "GPU"])
    p.add_argument("--bake-samples", type=int, default=1)
    p.add_argument("--filter-width", type=float, default=0.01,
                   help="Cycles pixel filter width for baking (tiny = crisp per-texel values)")
    p.add_argument("--coverage-res", type=int, default=0,
                   help="Resolution of the view-coverage map (0 = half of --resolution, <0 = disable)")
    p.add_argument("--seam-samples", type=int, default=4000, help="Max UV seam sample pairs per object")
    p.add_argument("--save-blend", action="store_true")
    return p.parse_args(argv)


# ----------------------------------------------------------------------------
# Node helpers
# ----------------------------------------------------------------------------
class NB:
    """Tiny helper for building shader node trees."""

    def __init__(self, nt):
        self.nt = nt
        self.nodes = nt.nodes
        self.links = nt.links

    def node(self, kind, **props):
        n = self.nodes.new(kind)
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def math(self, op, a, b=None, c=None):
        n = self.nodes.new("ShaderNodeMath")
        n.operation = op
        for i, v in enumerate((a, b, c)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                self.links.new(v, n.inputs[i])
        return n.outputs[0]

    def vmath(self, op, a, b=None, c=None):
        n = self.nodes.new("ShaderNodeVectorMath")
        n.operation = op
        for i, v in enumerate((a, b, c)):
            if v is None:
                continue
            if isinstance(v, (tuple, list)):
                n.inputs[i].default_value = v
            else:
                self.links.new(v, n.inputs[i])
        return n.outputs[0]

    def vscale(self, vec, scale):
        n = self.nodes.new("ShaderNodeVectorMath")
        n.operation = "SCALE"
        self.links.new(vec, n.inputs[0])
        if isinstance(scale, (int, float)):
            n.inputs["Scale"].default_value = scale
        else:
            self.links.new(scale, n.inputs["Scale"])
        return n.outputs[0]

    def dot(self, a, b):
        n = self.nodes.new("ShaderNodeVectorMath")
        n.operation = "DOT_PRODUCT"
        self.links.new(a, n.inputs[0])
        if isinstance(b, (tuple, list)):
            n.inputs[1].default_value = b
        else:
            self.links.new(b, n.inputs[1])
        return n.outputs["Value"]

    def to_vector(self, socket):
        c = self.nodes.new("ShaderNodeCombineXYZ")
        for name in ("X", "Y", "Z"):
            self.links.new(socket, c.inputs[name])
        return c.outputs[0]


def build_projection_group():
    """Node group: world position -> (texture UV, normalised view depth, direction to camera).

    Inputs are the camera basis (right/up/back = columns of the camera matrix), the
    camera location and either the orthographic extents or the tangent of the half
    field of view (perspective). ``Perspective`` = 0 selects the orthographic path.
    """
    ng = bpy.data.node_groups.new("ViewProjection", "ShaderNodeTree")
    iface = ng.interface

    def inp(name, st, default=None):
        s = iface.new_socket(name=name, in_out="INPUT", socket_type=st)
        if default is not None:
            s.default_value = default

    inp("Position", "NodeSocketVector")
    inp("CamLoc", "NodeSocketVector")
    inp("AxisX", "NodeSocketVector")
    inp("AxisY", "NodeSocketVector")
    inp("AxisZ", "NodeSocketVector")
    inp("OrthoScaleX", "NodeSocketFloat", 1.0)
    inp("OrthoScaleY", "NodeSocketFloat", 1.0)
    inp("TanHalfFovX", "NodeSocketFloat", 1.0)
    inp("TanHalfFovY", "NodeSocketFloat", 1.0)
    inp("Perspective", "NodeSocketFloat", 0.0)
    inp("ClipStart", "NodeSocketFloat", 0.0)
    inp("ClipEnd", "NodeSocketFloat", 1.0)
    iface.new_socket(name="UV", in_out="OUTPUT", socket_type="NodeSocketVector")
    iface.new_socket(name="Depth", in_out="OUTPUT", socket_type="NodeSocketFloat")
    iface.new_socket(name="ViewDir", in_out="OUTPUT", socket_type="NodeSocketVector")

    nb = NB(ng)
    gi = nb.node("NodeGroupInput")
    go = nb.node("NodeGroupOutput")
    D = nb.vmath("SUBTRACT", gi.outputs["Position"], gi.outputs["CamLoc"])
    x = nb.dot(D, gi.outputs["AxisX"])
    y = nb.dot(D, gi.outputs["AxisY"])
    viewz = nb.math("MULTIPLY", nb.dot(D, gi.outputs["AxisZ"]), -1.0)  # positive in front of the camera
    # orthographic: u = 0.5 + x / scale
    uo = nb.math("MULTIPLY_ADD", x, nb.math("DIVIDE", 1.0, gi.outputs["OrthoScaleX"]), 0.5)
    vo = nb.math("MULTIPLY_ADD", y, nb.math("DIVIDE", 1.0, gi.outputs["OrthoScaleY"]), 0.5)
    # perspective: u = 0.5 + (x / viewz) / (2 tan(fov/2))
    inv2tanx = nb.math("DIVIDE", 1.0, nb.math("MULTIPLY", gi.outputs["TanHalfFovX"], 2.0))
    inv2tany = nb.math("DIVIDE", 1.0, nb.math("MULTIPLY", gi.outputs["TanHalfFovY"], 2.0))
    up = nb.math("MULTIPLY_ADD", nb.math("DIVIDE", x, viewz), inv2tanx, 0.5)
    vp = nb.math("MULTIPLY_ADD", nb.math("DIVIDE", y, viewz), inv2tany, 0.5)
    persp = gi.outputs["Perspective"]
    u = nb.math("MULTIPLY_ADD", nb.math("SUBTRACT", up, uo), persp, uo)
    v = nb.math("MULTIPLY_ADD", nb.math("SUBTRACT", vp, vo), persp, vo)
    comb = nb.node("ShaderNodeCombineXYZ")
    nb.links.new(u, comb.inputs["X"])
    nb.links.new(v, comb.inputs["Y"])
    clip_range = nb.math("MAXIMUM", nb.math("SUBTRACT", gi.outputs["ClipEnd"], gi.outputs["ClipStart"]), 1e-6)
    depth = nb.math("DIVIDE", nb.math("SUBTRACT", viewz, gi.outputs["ClipStart"]), clip_range)
    # direction from the surface point toward the camera: constant axis for ortho, normalize(C - P) for perspective
    to_cam = nb.vmath("MULTIPLY_ADD", nb.vscale(nb.vmath("NORMALIZE", D), -1.0), nb.to_vector(persp),
                      nb.vscale(gi.outputs["AxisZ"], nb.math("SUBTRACT", 1.0, persp)))
    nb.links.new(comb.outputs[0], go.inputs["UV"])
    nb.links.new(depth, go.inputs["Depth"])
    nb.links.new(to_cam, go.inputs["ViewDir"])
    return ng


def view_constants(grp_node, view, res_x: int, res_y: int) -> None:
    """Set the per-view constants on a projection group instance."""
    g = grp_node.inputs
    g["CamLoc"].default_value = tuple(view["location"])
    g["AxisX"].default_value = tuple(view["axis_x"])
    g["AxisY"].default_value = tuple(view["axis_y"])
    g["AxisZ"].default_value = tuple(view["axis_z"])
    g["ClipStart"].default_value = float(view["clip_start"])
    g["ClipEnd"].default_value = float(view["clip_end"])
    if view["projection"] == "perspective":
        g["Perspective"].default_value = 1.0
        g["TanHalfFovX"].default_value = float(view["tan_half_fov_x"])
        g["TanHalfFovY"].default_value = float(view["tan_half_fov_y"])
    else:
        g["Perspective"].default_value = 0.0
        ortho = float(view["ortho_scale"])
        if res_x >= res_y:
            sx, sy = ortho, ortho * res_y / res_x
        else:
            sx, sy = ortho * res_x / res_y, ortho
        g["OrthoScaleX"].default_value = float(view.get("ortho_scale_x", sx))
        g["OrthoScaleY"].default_value = float(view.get("ortho_scale_y", sy))


class ProjectionBlend:
    """Per-object emission material blending the projected views (see module docstring)."""

    def __init__(self, name, group, views, images, gamma, eps):
        self.mat, self.nt, self.out = bl.new_node_material(name)
        nb = self.nb = NB(self.nt)
        geom = nb.node("ShaderNodeNewGeometry")
        self.geom = geom
        normal = geom.outputs["True Normal"]
        acc_c = acc_w = None
        for view, (em_img, depth_img) in zip(views, images):
            grp = nb.node("ShaderNodeGroup", node_tree=group)
            nb.links.new(geom.outputs["Position"], grp.inputs["Position"])
            view_constants(grp, view, *view["resolution"])
            tex = nb.node("ShaderNodeTexImage", image=em_img, interpolation="Linear", extension="CLIP")
            nb.links.new(grp.outputs["UV"], tex.inputs["Vector"])
            dtex = nb.node("ShaderNodeTexImage", image=depth_img, interpolation="Closest", extension="CLIP")
            nb.links.new(grp.outputs["UV"], dtex.inputs["Vector"])
            d_tex = dtex.outputs["Color"]
            # visible: fragment not behind the rendered surface (depth-buffer test) and not background
            vis = nb.math("LESS_THAN", grp.outputs["Depth"], nb.math("ADD", d_tex, eps))
            vis = nb.math("MULTIPLY", vis, nb.math("LESS_THAN", d_tex, 0.9995))
            # W = max(0, n . to_camera)^gamma  (zero for back faces), gated by visibility
            facing = nb.math("MAXIMUM", nb.dot(normal, grp.outputs["ViewDir"]), 0.0)
            w = nb.math("MULTIPLY", nb.math("POWER", facing, gamma), vis)
            c = nb.vscale(tex.outputs["Color"], w)
            acc_c = c if acc_c is None else nb.vmath("ADD", acc_c, c)
            acc_w = w if acc_w is None else nb.math("ADD", acc_w, w)
        self.weight = acc_w
        self.color = nb.vscale(acc_c, nb.math("DIVIDE", 1.0, nb.math("MAXIMUM", acc_w, 1e-6)))
        self._em = nb.node("ShaderNodeEmission")
        nb.links.new(self.color, self._em.inputs["Color"])
        nb.links.new(self._em.outputs["Emission"], self.out.inputs["Surface"])
        self._tex_node = nb.node("ShaderNodeTexImage")  # bake target (active image node)
        self.nt.nodes.active = self._tex_node

    def set_output(self, socket=None, const=(1.0, 1.0, 1.0, 1.0)):
        if socket is None:
            self._em.inputs["Color"].default_value = const
            for link in list(self._em.inputs["Color"].links):
                self.nt.links.remove(link)
        else:
            self.nt.links.new(socket, self._em.inputs["Color"])

    def bake_into(self, img, uv_layer):
        self._tex_node.image = img
        t0 = time.time()
        bpy.ops.object.bake(type="EMIT", margin=0, use_clear=True, uv_layer=uv_layer, target="IMAGE_TEXTURES")
        arr = bl.image_to_numpy(img)
        bpy.data.images.remove(img)
        return arr, time.time() - t0


def nearest_downsample(mask: np.ndarray, res: int) -> np.ndarray:
    n = mask.shape[0]
    if res >= n:
        return mask
    step = n / res
    idx = (np.arange(res) * step + step / 2).astype(int).clip(0, n - 1)
    return mask[idx][:, idx]


def bake_object(ob, uv_layer, views, images, group, args, out_dir) -> dict:
    bl.select_only(ob)
    res = args.resolution
    blend = ProjectionBlend(f"{ob.name}_projection", group, views, images, args.gamma, args.depth_epsilon)
    ob.data.materials.clear()
    ob.data.materials.append(blend.mat)
    result = {"uv_layer": uv_layer, "resolution": res}

    # 1) emissive colour
    color_arr, dt = blend.bake_into(bpy.data.images.new(f"{ob.name}_emissive", res, res, alpha=False, float_buffer=True), uv_layer)
    np.save(os.path.join(out_dir, f"{ob.name}_emissive_raw.npy"), np.ascontiguousarray(color_arr[..., :3]))
    result["raw_npy"] = f"{ob.name}_emissive_raw.npy"
    bl.log(f"baked emissive '{ob.name}' {res}x{res} in {dt:.1f}s")

    # 2) UV island mask (exact coverage of the UV layout at this resolution)
    blend.set_output(None)
    island_arr, _ = blend.bake_into(bpy.data.images.new(f"{ob.name}_island", res, res, alpha=False, float_buffer=True), uv_layer)
    island = (island_arr[..., 0] > 0.5).astype(np.float32)
    bl.save_gray_png(os.path.join(out_dir, f"{ob.name}_island.png"), island)
    result["island_png"] = f"{ob.name}_island.png"
    result["island_texels"] = int(island.sum())

    # 3) view coverage = sum of weights (QA: texels no camera can see)
    cov_res = args.coverage_res if args.coverage_res > 0 else max(res // 2, 1)
    if args.coverage_res >= 0:
        blend.set_output(blend.weight)
        cov_arr, _ = blend.bake_into(bpy.data.images.new(f"{ob.name}_coverage", cov_res, cov_res, alpha=False, float_buffer=True), uv_layer)
        cov = cov_arr[..., 0]
        np.save(os.path.join(out_dir, f"{ob.name}_coverage.npy"), np.ascontiguousarray(cov))
        result["coverage_npy"] = f"{ob.name}_coverage.npy"
        result["coverage_resolution"] = cov_res
        cov_island = nearest_downsample(island, cov_res)
        result["zero_coverage_fraction"] = float(((cov <= 1e-4) & (cov_island > 0.5)).sum() / max(int(cov_island.sum()), 1))

    # 4) seam sample pairs for the seam-variance QA metric
    pairs = bl.seam_pairs(ob, max_pairs=args.seam_samples)
    result["seam_pairs"] = pairs
    result["seam_pair_count"] = len(pairs)
    return result


def load_view_images(view: dict, base_dir: str):
    em_img = bpy.data.images.load(view["emissive_image"], check_existing=True)
    em_img.colorspace_settings.name = "sRGB"
    depth_img = bpy.data.images.load(view["depth_exr"], check_existing=True)
    depth_img.colorspace_settings.name = "Non-Color"
    return em_img, depth_img


def resolve_views(rig: dict, rig_dir: str, args) -> List[dict]:
    if args.manifest:
        with open(args.manifest, "r", encoding="utf-8") as fh:
            manifest = json.load(fh)
        emissive = manifest.get("views", manifest)
        manifest_dir = os.path.dirname(os.path.abspath(args.manifest))
    else:
        emissive_dir = args.emissive_dir or os.path.join(rig_dir, "emissive")
        emissive = {v["name"]: os.path.join(emissive_dir, f"{v['name']}.png") for v in rig["views"]}
        manifest_dir = None

    def resolve(p, base):
        return os.path.normpath(p if os.path.isabs(p) else os.path.join(base, p))

    views = []
    for v in rig["views"]:
        if v["name"] not in emissive or not emissive[v["name"]]:
            bl.log(f"WARNING: no emissive image for view '{v['name']}', skipping it")
            continue
        vv = dict(v)
        vv["emissive_image"] = resolve(emissive[v["name"]], manifest_dir or os.path.dirname(rig_dir))
        dep = v["files"].get("depth_exr")
        if not dep:
            raise SystemExit(f"rig.json has no depth pass for view '{v['name']}' (render with --passes depth)")
        vv["depth_exr"] = resolve(dep, rig_dir)
        for p in (vv["emissive_image"], vv["depth_exr"]):
            if not os.path.exists(p):
                raise SystemExit(f"Missing input image: {p}")
        views.append(vv)
    if not views:
        raise SystemExit("No views with emissive images found")
    return views


def main(argv=None) -> int:
    args = parse_args(bl.parse_blender_args(argv))
    t_start = time.time()
    out_dir = os.path.abspath(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)
    rig = bl.read_json(args.rig)
    rig_dir = os.path.dirname(os.path.abspath(args.rig))
    views = resolve_views(rig, rig_dir, args)

    # --- scene ------------------------------------------------------------------
    bl.reset_scene(engine="CYCLES", device=args.device, samples=args.bake_samples)
    bpy.context.scene.cycles.filter_width = args.filter_width
    bl.import_asset(args.input)
    # The rig's UV layer may be one it generated (not in the source asset): reproduce the rig's handling.
    uv_mode = args.uv_mode or rig.get("uv_mode") or "smart"
    objs, uv_layers = [], {}
    for entry in rig["objects"]:
        ob = bpy.data.objects.get(entry["name"])
        if ob is None or ob.type != "MESH":
            raise SystemExit(f"Object '{entry['name']}' from rig.json not found after import")
        uv_name = args.uv_layer or entry.get("uv_layer")
        if uv_name and uv_name not in ob.data.uv_layers:
            bl.log(f"'{ob.name}': UV layer '{uv_name}' is not in the source asset; regenerating with '{uv_mode}' mode")
            uv_name = None
        try:
            uv_layers[ob.name] = bl.ensure_uv_layer(ob, uv_mode, uv_name)
        except (ValueError, RuntimeError) as exc:
            raise SystemExit(f"Object '{ob.name}': {exc}") from None
        objs.append(ob)
    norm = rig["normalization"]
    bl.apply_normalization(objs, norm["center"], norm["scale"])
    bmin, bmax = bl.world_bbox(objs)
    bl.log(f"asset normalised: extent {np.round(bmax - bmin, 3).tolist()} (expected ~{norm.get('unit_extent', 1.0)})")

    group = build_projection_group()
    images = [load_view_images(v, rig_dir) for v in views]

    results = {}
    for ob in objs:
        results[ob.name] = bake_object(ob, uv_layers[ob.name], views, images, group, args, out_dir)

    if args.save_blend:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out_dir, "bake_scene.blend"))
    bl.write_json(os.path.join(out_dir, "bake.json"), {
        "schema": "emissive-gen/bake/v1",
        "input": rig["input"],
        "resolution": args.resolution,
        "gamma": args.gamma,
        "depth_epsilon": args.depth_epsilon,
        "views": [v["name"] for v in views],
        "objects": results,
    })
    bl.log(f"bake complete in {time.time() - t_start:.1f}s -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
