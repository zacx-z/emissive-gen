"""Shared helpers for the Blender-side pipeline scripts.

This module runs *inside* Blender's bundled Python (``bpy`` + ``numpy`` only;
no third-party packages). It is imported by ``render_rig.py`` (Stage 1) and
``bake_engine.py`` (Stage 4) after adding its directory to ``sys.path``.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import bpy
import numpy as np
from mathutils import Matrix, Vector

# ----------------------------------------------------------------------------
# View definitions
# ----------------------------------------------------------------------------
# name -> (camera position direction (unit, from asset centre), up hint)
AXIS_VIEWS: Dict[str, Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = {
    "front": ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    "back": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    "right": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "left": ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "top": ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    "bottom": ((0.0, 0.0, -1.0), (0.0, -1.0, 0.0)),
}
# Upper diagonals (design: 4 optional isometric views), lower diagonals for cavities.
DIAG_UPPER: Dict[str, Tuple[float, float, float]] = {
    "diag_ppp": (1.0, 1.0, 1.0),
    "diag_pnp": (1.0, -1.0, 1.0),
    "diag_npp": (-1.0, 1.0, 1.0),
    "diag_nnp": (-1.0, -1.0, 1.0),
}
DIAG_LOWER: Dict[str, Tuple[float, float, float]] = {
    "diag_ppn": (1.0, 1.0, -1.0),
    "diag_pnn": (1.0, -1.0, -1.0),
    "diag_npn": (-1.0, 1.0, -1.0),
    "diag_nnn": (-1.0, -1.0, -1.0),
}
ALL_VIEWS = {**AXIS_VIEWS, **DIAG_UPPER, **DIAG_LOWER}


def log(msg: str) -> None:
    print(f"[blender] {msg}", flush=True)


def parse_blender_args(argv: Optional[Sequence[str]] = None) -> List[str]:
    """Return the arguments after the ``--`` separator on Blender's command line."""
    argv = list(sys.argv if argv is None else argv)
    if "--" in argv:
        return argv[argv.index("--") + 1 :]
    return []


def write_json(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)


def read_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def rel(path: str, base: str) -> str:
    return os.path.relpath(os.path.abspath(path), os.path.abspath(base))


# ----------------------------------------------------------------------------
# Scene setup / import
# ----------------------------------------------------------------------------
def reset_scene(engine: str = "CYCLES", device: str = "CPU", samples: int = 1) -> None:
    """Start from an empty factory scene and configure a fast unlit renderer."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = engine
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    scene.view_settings.use_curve_mapping = False
    if engine == "CYCLES":
        scene.cycles.samples = samples
        scene.cycles.use_denoising = False
        scene.cycles.use_adaptive_sampling = False
        scene.cycles.max_bounces = 0
        scene.cycles.transparent_max_bounces = 0
        scene.cycles.device = device
        scene.render.use_persistent_data = True
        if device == "GPU":
            _enable_gpu_devices()
    elif engine.startswith("BLENDER_EEVEE"):
        for attr, val in (("taa_render_samples", samples), ("taa_samples", samples)):
            if hasattr(scene.eevee, attr):
                setattr(scene.eevee, attr, val)
    world = bpy.data.worlds.new("PipelineWorld")
    world.use_nodes = True
    scene.world = world
    set_world_color((0.0, 0.0, 0.0))


def _enable_gpu_devices() -> None:
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        compute_type = "METAL" if sys.platform == "darwin" else "CUDA"
        prefs.compute_device_type = compute_type
        prefs.get_devices()
        for dev in prefs.devices:
            dev.use = dev.type != "CPU"
        log(f"Cycles GPU devices: {[d.name for d in prefs.devices if d.use]}")
    except Exception as exc:  # pragma: no cover - platform specific
        log(f"WARNING: could not enable GPU devices ({exc}); using CPU")


def set_world_color(rgb: Tuple[float, float, float]) -> None:
    scene = bpy.context.scene
    bg = scene.world.node_tree.nodes.get("Background")
    if bg is None:
        bg = scene.world.node_tree.nodes.new("ShaderNodeBackground")
        out = scene.world.node_tree.nodes.get("World Output") or scene.world.node_tree.nodes.new("ShaderNodeOutputWorld")
        scene.world.node_tree.links.new(bg.outputs["Background"], out.inputs["Surface"])
    bg.inputs["Color"].default_value = (rgb[0], rgb[1], rgb[2], 1.0)
    bg.inputs["Strength"].default_value = 1.0


SUPPORTED_EXTENSIONS = {".fbx", ".obj", ".gltf", ".glb", ".blend", ".stl", ".ply", ".usd", ".usdc", ".usda", ".usdz"}


def import_asset(path: str) -> List[bpy.types.Object]:
    """Import a 3D asset and return the newly created objects."""
    ext = os.path.splitext(path)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported asset extension '{ext}' (supported: {sorted(SUPPORTED_EXTENSIONS)})")
    if ext == ".blend":
        bpy.ops.wm.open_mainfile(filepath=path)
        objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
        # Re-apply pipeline render settings on the opened file.
        return objs
    before = set(bpy.data.objects)
    if ext == ".fbx":
        try:  # Blender 5.x moved FBX import to wm.fbx_import; 4.x uses the io_scene_fbx add-on
            bpy.ops.wm.fbx_import(filepath=path)
        except AttributeError:
            bpy.ops.import_scene.fbx(filepath=path)
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=path)
    elif ext in (".gltf", ".glb"):
        bpy.ops.import_scene.gltf(filepath=path)
    elif ext == ".stl":
        bpy.ops.wm.stl_import(filepath=path)
    elif ext == ".ply":
        bpy.ops.wm.ply_import(filepath=path)
    elif ext in (".usd", ".usdc", ".usda", ".usdz"):
        bpy.ops.wm.usd_import(filepath=path)
    bpy.context.view_layer.update()
    new = [o for o in bpy.data.objects if o not in before]
    imported = [o for o in new if o.type == "MESH"]
    # Detach imported meshes from non-mesh parents (armatures/empties) is NOT done on
    # purpose: we keep the hierarchy intact and transform roots only.
    return imported


def root_objects(objs: Iterable[bpy.types.Object]) -> List[bpy.types.Object]:
    roots = []
    for ob in objs:
        top = ob
        while top.parent is not None:
            top = top.parent
        if top not in roots:
            roots.append(top)
    return roots


def world_bbox(objs: Sequence[bpy.types.Object], depsgraph=None) -> Tuple[np.ndarray, np.ndarray]:
    """Axis-aligned world-space bounding box over all mesh objects (evaluated)."""
    if depsgraph is None:
        depsgraph = bpy.context.evaluated_depsgraph_get()
    mins = np.array([np.inf] * 3)
    maxs = np.array([-np.inf] * 3)
    for ob in objs:
        if ob.type != "MESH" or not ob.visible_get():
            continue
        ev = ob.evaluated_get(depsgraph)
        corners = np.array([ev.matrix_world @ Vector(c) for c in ev.bound_box])
        mins = np.minimum(mins, corners.min(axis=0))
        maxs = np.maximum(maxs, corners.max(axis=0))
    if not np.isfinite(mins).all():
        raise ValueError("Asset has no visible mesh geometry")
    return mins, maxs


def compute_normalization(objs: Sequence[bpy.types.Object], depsgraph=None) -> Tuple[List[float], float]:
    mins, maxs = world_bbox(objs, depsgraph)
    center = (mins + maxs) / 2.0
    extent = float((maxs - mins).max())
    if extent <= 0:
        raise ValueError("Asset bounding box has zero extent")
    return [float(c) for c in center], 1.0 / extent


def apply_normalization(objs: Sequence[bpy.types.Object], center: Sequence[float], scale: float) -> None:
    """Move the asset centre to the origin and scale its largest extent to 1 (unit box)."""
    norm = Matrix.Scale(scale, 4) @ Matrix.Translation(-Vector(center))
    for root in root_objects(objs):
        root.matrix_world = norm @ root.matrix_world
    bpy.context.view_layer.update()


def ensure_uv_layer(ob: bpy.types.Object, uv_mode: str, uv_layer: Optional[str]) -> Optional[str]:
    """Make sure the object has a usable UV map. Returns the active UV layer name."""
    me = ob.data
    if uv_mode == "force" or (uv_mode == "smart" and len(me.uv_layers) == 0):
        _smart_uv_project(ob)
    if len(me.uv_layers) == 0:
        if uv_mode == "keep":
            raise ValueError(f"Object '{ob.name}' has no UV map (use --uv-mode smart to create one)")
        raise RuntimeError(f"Failed to create UV map for '{ob.name}'")
    if uv_layer and uv_layer in me.uv_layers:
        me.uv_layers.active = me.uv_layers[uv_layer]
    elif uv_layer:
        raise ValueError(f"Object '{ob.name}' has no UV layer '{uv_layer}' (has: {[l.name for l in me.uv_layers]})")
    me.uv_layers.active_index = me.uv_layers.active_index  # ensure valid
    return me.uv_layers.active.name if me.uv_layers.active else None


def _smart_uv_project(ob: bpy.types.Object) -> None:
    log(f"Smart UV projecting '{ob.name}'")
    select_only(ob)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.02, correct_aspect=True, scale_to_bounds=False)
    bpy.ops.object.mode_set(mode="OBJECT")


def select_only(ob: bpy.types.Object) -> None:
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob


# ----------------------------------------------------------------------------
# Cameras
# ----------------------------------------------------------------------------
def view_basis(direction: Sequence[float], up_hint: Sequence[float]):
    """Camera basis for a camera positioned along ``direction`` looking at the origin.

    Returns (forward, right, up, back) unit vectors in world space.
    """
    d = Vector(direction).normalized()
    forward = -d  # camera looks toward the origin
    up_hint = Vector(up_hint)
    right = forward.cross(up_hint)
    if right.length < 1e-6:
        up_hint = Vector((0.0, 0.0, 1.0)) if abs(forward.z) < 0.99 else Vector((0.0, 1.0, 0.0))
        right = forward.cross(up_hint)
    right.normalize()
    up = right.cross(forward).normalized()
    back = -forward
    return forward, right, up, back


def camera_view(name: str, direction: Sequence[float], up_hint: Sequence[float], projection: str,
                bbox_min: np.ndarray, bbox_max: np.ndarray, padding: float, res_x: int, res_y: int,
                distance: float = 3.0) -> dict:
    """Create a camera that tightly frames the bounding box. Returns a JSON-serialisable record."""
    forward, right, up, back = view_basis(direction, up_hint)
    loc = Vector(direction).normalized() * distance
    cam_data = bpy.data.cameras.new(f"cam_{name}")
    cam_data.type = "ORTHO" if projection == "ortho" else "PERSP"
    # Explicit fit so that angle_x/angle_y follow the image aspect (AUTO uses the 24mm sensor height for square images).
    cam_data.sensor_fit = "HORIZONTAL" if res_x >= res_y else "VERTICAL"
    cam = bpy.data.objects.new(f"cam_{name}", cam_data)
    bpy.context.scene.collection.objects.link(cam)
    m = Matrix.Identity(4)
    m.col[0][:3] = right
    m.col[1][:3] = up
    m.col[2][:3] = back
    m.translation = loc
    cam.matrix_world = m
    bpy.context.view_layer.update()

    corners = np.array([[x, y, z] for x in (bbox_min[0], bbox_max[0]) for y in (bbox_min[1], bbox_max[1]) for z in (bbox_min[2], bbox_max[2])])
    rel = corners - np.array(loc)
    cx = rel @ np.array(right)
    cy = rel @ np.array(up)
    viewz = -(rel @ np.array(back))  # positive in front of the camera
    record = {
        "name": name,
        "direction": [float(v) for v in Vector(direction).normalized()],
        "up_hint": [float(v) for v in up_hint],
        "location": [float(v) for v in loc],
        "forward": [float(v) for v in forward],
        "axis_x": [float(v) for v in right],
        "axis_y": [float(v) for v in up],
        "axis_z": [float(v) for v in back],
        "projection": projection,
        "resolution": [res_x, res_y],
    }
    margin = 0.1 * float((bbox_max - bbox_min).max())
    record["clip_start"] = float(max(viewz.min() - margin, 1e-3))
    record["clip_end"] = float(viewz.max() + margin)
    cam_data.clip_start = record["clip_start"]
    cam_data.clip_end = record["clip_end"]
    if projection == "ortho":
        sx = (cx.max() - cx.min()) * padding
        sy = (cy.max() - cy.min()) * padding
        # Blender: ortho_scale is the view extent along the larger image dimension.
        if res_x >= res_y:
            ortho = max(sx, sy * res_x / res_y)
        else:
            ortho = max(sy, sx * res_y / res_x)
        cam_data.ortho_scale = float(ortho)
        record["ortho_scale"] = float(ortho)
        bpy.context.view_layer.update()
        record.update(effective_projection(cam, res_x, res_y))
    else:
        tanx = padding * np.abs(cx / viewz).max()
        tany = padding * np.abs(cy / viewz).max()
        # Blender (sensor fit AUTO): the FOV applies to the larger image dimension.
        if res_x >= res_y:
            tanx = max(tanx, tany * res_x / res_y)
            tany = tanx * res_y / res_x
        else:
            tany = max(tany, tanx * res_y / res_x)
            tanx = tany * res_x / res_y
        cam_data.angle = float(2.0 * math.atan(tanx))
        bpy.context.view_layer.update()
        eff = effective_projection(cam, res_x, res_y)
        record.update(eff)
        record["fov_degrees"] = float(math.degrees(cam_data.angle_x))
    return record


def effective_projection(cam: bpy.types.Object, res_x: int, res_y: int) -> dict:
    """Measure the camera's actual projection via ``world_to_camera_view``.

    Returns the orthographic extents (world units mapped to the 0..1 image range) or the
    tangent of the half field of view per axis for perspective cameras. This avoids relying
    on Blender's sensor-fit conventions (``angle_y`` is not reliable for square images).
    """
    from bpy_extras.object_utils import world_to_camera_view

    scene = bpy.context.scene
    prev = scene.camera
    scene.camera = cam
    bpy.context.view_layer.update()
    mw = cam.matrix_world
    loc = mw.translation
    right = mw.col[0].xyz.normalized()
    up = mw.col[1].xyz.normalized()
    forward = -mw.col[2].xyz.normalized()

    def proj(p):
        return world_to_camera_view(scene, cam, p)

    if cam.data.type == "ORTHO":
        c = proj(loc + forward)
        px = proj(loc + forward + right)
        py = proj(loc + forward + up)
        sx = 1.0 / (px.x - c.x)
        sy = 1.0 / (py.y - c.y)
        scene.camera = prev
        return {"ortho_scale_x": float(sx), "ortho_scale_y": float(sy)}
    c = proj(loc + forward)
    px = proj(loc + forward + right)
    py = proj(loc + forward + up)
    tanx = 1.0 / (2.0 * (px.x - c.x))
    tany = 1.0 / (2.0 * (py.y - c.y))
    scene.camera = prev
    return {"tan_half_fov_x": float(tanx), "tan_half_fov_y": float(tany)}


# ----------------------------------------------------------------------------
# Materials for render passes
# ----------------------------------------------------------------------------
def new_node_material(name: str):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    return mat, nt, out


def _emission(nt, out, color_socket=None, color_value=(0.0, 0.0, 0.0, 1.0), strength: float = 1.0):
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = strength
    if color_socket is not None:
        nt.links.new(color_socket, em.inputs["Color"])
    else:
        em.inputs["Color"].default_value = color_value
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return em


def flat_material(name: str, rgba: Tuple[float, float, float, float]):
    mat, nt, out = new_node_material(name)
    _emission(nt, out, color_value=rgba)
    return mat


def set_principled_output(mat: bpy.types.Material, output: str) -> bool:
    """Temporarily (or permanently) relink a Principled BSDF input to the surface output.

    Returns True if the material has a Principled BSDF. The original surface link
    is stored in the material for later restoration.
    """
    if not mat.use_nodes or mat.node_tree is None:
        return False
    nt = mat.node_tree
    principled = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None) or next(
        (n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None
    )
    if out is None:
        out = nt.nodes.new("ShaderNodeOutputMaterial")
    if principled is None:
        return False
    inp = principled.inputs.get(output)
    if inp is None:
        return False
    if "pipeline_orig_link" not in mat:
        mat["pipeline_orig_link"] = True
        if out.inputs["Surface"].is_linked:
            mat["pipeline_orig_from"] = out.inputs["Surface"].links[0].from_node.name
            mat["pipeline_orig_socket"] = out.inputs["Surface"].links[0].from_socket.name
        else:
            mat["pipeline_orig_from"] = ""
    em = _emission(nt, out, color_socket=(inp.links[0].from_socket if inp.is_linked else None),
                   color_value=tuple(inp.default_value) if hasattr(inp.default_value, "__len__") else (inp.default_value,) * 3 + (1.0,))
    mat["pipeline_added_emission"] = em.name
    return True


def material_is_emissive(mat: Optional[bpy.types.Material]) -> bool:
    """Heuristic: material has a non-zero emission (existing lights, screens, LEDs)."""
    if mat is None or not mat.use_nodes or mat.node_tree is None:
        return False
    for n in mat.node_tree.nodes:
        if n.type == "EMISSION":
            if n.inputs["Strength"].default_value > 0 and any(c > 0 for c in n.inputs["Color"].default_value[:3]):
                # only if it reaches the output (rough check)
                if n.outputs["Emission"].is_linked:
                    return True
        if n.type == "BSDF_PRINCIPLED":
            col = n.inputs.get("Emission Color") or n.inputs.get("Emission")
            strength = n.inputs.get("Emission Strength")
            if col is not None and (col.is_linked or any(c > 0 for c in col.default_value[:3])):
                if strength is None or strength.is_linked or strength.default_value > 0:
                    return True
    return False


def store_original_materials(objs: Sequence[bpy.types.Object]) -> None:
    for ob in objs:
        if "pipeline_orig_materials" not in ob:
            ob["pipeline_orig_materials"] = [s.material.name if s.material else "" for s in ob.material_slots]


def override_materials(objs: Sequence[bpy.types.Object], factory, slot_scope: str = "object") -> Dict[str, bpy.types.Material]:
    """Replace every material slot with an override material built by ``factory(key, obj, orig_mat)``.

    ``slot_scope='object'`` gives one material per object, 'material' one per original material.
    Returns the mapping key -> material. Originals are restored with ``restore_materials``.
    """
    cache: Dict[str, bpy.types.Material] = {}
    store_original_materials(objs)
    for ob in objs:
        if len(ob.material_slots) == 0:
            ob.data.materials.append(factory(f"{ob.name}__none", ob, None))
            continue
        for slot in ob.material_slots:
            key = ob.name if slot_scope == "object" else (slot.material.name if slot.material else f"{ob.name}__none")
            if key not in cache:
                cache[key] = factory(key, ob, slot.material)
            slot.material = cache[key]
    return cache


def restore_materials(objs: Sequence[bpy.types.Object]) -> None:
    for ob in objs:
        names = ob.get("pipeline_orig_materials")
        if names is None:
            continue
        for slot, name in zip(ob.material_slots, names):
            slot.material = bpy.data.materials.get(name) if name else None
        del ob["pipeline_orig_materials"]


def restore_surface_links(objs: Sequence[bpy.types.Object]) -> None:
    for mat in {s.material for ob in objs for s in ob.material_slots if s.material}:
        if "pipeline_orig_link" not in mat or mat.node_tree is None:
            continue
        nt = mat.node_tree
        out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None)
        src = nt.nodes.get(mat["pipeline_orig_from"])
        if out is not None and src is not None:
            nt.links.new(src.outputs[mat["pipeline_orig_socket"]], out.inputs["Surface"])
        added = nt.nodes.get(mat.get("pipeline_added_emission", ""))
        if added is not None:
            nt.nodes.remove(added)
        for key in ("pipeline_orig_link", "pipeline_orig_from", "pipeline_orig_socket", "pipeline_added_emission"):
            if key in mat:
                del mat[key]


def albedo_override(objs: Sequence[bpy.types.Object]) -> None:
    """Unlit base-colour render: route each material's Principled 'Base Color' into an Emission shader."""
    store_original_materials(objs)
    for ob in objs:
        if len(ob.material_slots) == 0:
            ob.data.materials.append(flat_material("pipeline_albedo_default", (0.5, 0.5, 0.5)))
            continue
        for slot in ob.material_slots:
            mat = slot.material
            if mat is not None and set_principled_output(mat, "Base Color"):
                continue
            # No Principled BSDF (or no material): use the viewport colour (or gray).
            col = tuple(mat.diffuse_color) if mat else (0.5, 0.5, 0.5, 1.0)
            slot.material = flat_material(f"{mat.name}_albedo_fallback" if mat else "pipeline_albedo_none", col)


def depth_material(clip_start: float, clip_end: float, invert: bool = False):
    mat, nt, out = new_node_material("pipeline_depth" + ("_inv" if invert else ""))
    cd = nt.nodes.new("ShaderNodeCameraData")
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = clip_start
    mr.inputs["From Max"].default_value = clip_end
    mr.clamp = False
    nt.links.new(cd.outputs["View Z Depth"], mr.inputs["Value"])
    if invert:
        inv = nt.nodes.new("ShaderNodeMath")
        inv.operation = "SUBTRACT"
        inv.inputs[0].default_value = 1.0
        nt.links.new(mr.outputs["Result"], inv.inputs[1])
        _emission(nt, out, color_socket=inv.outputs[0])
    else:
        _emission(nt, out, color_socket=mr.outputs["Result"])
    return mat


def normal_material(space: str = "world", axis_x=None, axis_y=None, axis_z=None):
    mat, nt, out = new_node_material(f"pipeline_normal_{space}")
    g = nt.nodes.new("ShaderNodeNewGeometry")
    nrm = g.outputs["Normal"]
    if space == "camera":
        seps = []
        for axis in (axis_x, axis_y, axis_z):
            d = nt.nodes.new("ShaderNodeVectorMath")
            d.operation = "DOT_PRODUCT"
            d.inputs[1].default_value = axis
            nt.links.new(nrm, d.inputs[0])
            seps.append(d.outputs["Value"])
        comb = nt.nodes.new("ShaderNodeCombineXYZ")
        for i, s in enumerate(seps):
            nt.links.new(s, comb.inputs[i])
        nrm = comb.outputs[0]
    mad = nt.nodes.new("ShaderNodeVectorMath")
    mad.operation = "MULTIPLY_ADD"
    mad.inputs[1].default_value = (0.5, 0.5, 0.5)
    mad.inputs[2].default_value = (0.5, 0.5, 0.5)
    nt.links.new(nrm, mad.inputs[0])
    _emission(nt, out, color_socket=mad.outputs["Vector"])
    return mat


def id_materials(objs: Sequence[bpy.types.Object]) -> Dict[str, dict]:
    """Per-object ID colours: R = object id, G = 255 if the original material is emissive, B = material id."""
    legend = {}
    n_obj = max(len(objs), 1)
    mats: Dict[str, bpy.types.Material] = {}
    obj_index = {ob.name: i for i, ob in enumerate(objs)}
    # Emissive flags must be read from the *original* materials.
    original = {}
    for ob in objs:
        stored = ob.get("pipeline_orig_materials")
        original[ob.name] = [bpy.data.materials.get(n) if n else None for n in stored] if stored else [s.material for s in ob.material_slots]
    mat_names = sorted({m.name for ob in objs for m in original[ob.name] if m})
    store_original_materials(objs)
    for ob in objs:
        mats_orig = original[ob.name]
        if not mats_orig:
            emissive = False
            mat_id = 0
        else:
            m = mats_orig[0]
            emissive = material_is_emissive(m)
            mat_id = (mat_names.index(m.name) + 1) if m else 0
        r = int(round(255 * (obj_index[ob.name] + 1) / (n_obj + 1)))
        g = 255 if emissive else 0
        b = int(round(255 * mat_id / (len(mat_names) + 1)))
        key = ob.name
        if key not in mats:
            mats[key] = flat_material(f"pipeline_id_{ob.name}", (r / 255.0, g / 255.0, b / 255.0, 1.0))
        legend[ob.name] = {"rgb": [r, g, b], "emissive_material": emissive}
        if len(ob.material_slots) == 0:
            ob.data.materials.append(mats[key])
        for slot in ob.material_slots:
            slot.material = mats[key]
    return legend


# ----------------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------------
def configure_render(res_x: int, res_y: int) -> None:
    scene = bpy.context.scene
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100


def render_still(path: str, file_format: str = "PNG", color_depth: str = "8") -> str:
    scene = bpy.context.scene
    s = scene.render.image_settings
    s.file_format = file_format
    s.color_depth = color_depth
    s.color_mode = "RGB"
    if file_format == "OPEN_EXR":
        s.exr_codec = "ZIP"
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    scene.render.filepath = path
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    log(f"rendered {os.path.basename(path)} in {time.time() - t0:.1f}s")
    return path


def image_to_numpy(img: bpy.types.Image, flip: bool = True) -> np.ndarray:
    """Read an image datablock into a top-down float32 RGBA array."""
    w, h = img.size
    buf = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(buf)
    arr = buf.reshape(h, w, 4)
    return arr[::-1].copy() if flip else arr


def save_gray_png(path: str, arr: np.ndarray) -> str:
    """Save a float [0,1] 2-D array as an 8-bit grayscale PNG via Blender (no colour management)."""
    h, w = arr.shape
    img = bpy.data.images.new(os.path.basename(path), w, h, alpha=False, float_buffer=False)
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[..., 0] = arr
    rgba[..., 1] = arr
    rgba[..., 2] = arr
    img.pixels.foreach_set(rgba[::-1].ravel())
    img.filepath_raw = path
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)
    return path


# ----------------------------------------------------------------------------
# Coverage estimation (adaptive views)
# ----------------------------------------------------------------------------
def surface_samples(objs: Sequence[bpy.types.Object], n: int, seed: int = 0):
    """Area-weighted random surface samples (world space) with geometric normals."""
    dg = bpy.context.evaluated_depsgraph_get()
    tris_list = []
    for ob in objs:
        if ob.type != "MESH" or not ob.visible_get():
            continue
        ev = ob.evaluated_get(dg)
        me = ev.to_mesh()
        me.calc_loop_triangles()
        mw = np.array(ev.matrix_world)
        verts = np.empty(len(me.vertices) * 3, dtype=np.float64)
        me.vertices.foreach_get("co", verts)
        verts = verts.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
        tris = np.empty(len(me.loop_triangles) * 3, dtype=np.int32)
        me.loop_triangles.foreach_get("vertices", tris)
        tris = tris.reshape(-1, 3)
        if len(tris):
            tris_list.append(verts[tris])
        ev.to_mesh_clear()
    if not tris_list:
        raise ValueError("No triangles for coverage sampling")
    tris = np.concatenate(tris_list)
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    areas = np.linalg.norm(cross, axis=1) / 2.0
    total = areas.sum()
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(tris), size=n, p=areas / total)
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    u = 1.0 - s
    v = r2 * s
    pts = tris[idx, 0] * u[:, None] + tris[idx, 1] * v[:, None] + tris[idx, 2] * (1 - u - v)[:, None]
    nrm = cross[idx] / np.maximum(np.linalg.norm(cross[idx], axis=1)[:, None], 1e-12)
    return pts, nrm


def visible_fraction(pts: np.ndarray, nrms: np.ndarray, directions: Sequence[Sequence[float]], max_dist: float = 100.0) -> np.ndarray:
    """Fraction of surface samples visible from at least one of the camera directions.

    A sample is visible from direction d if it is front-facing (n·d > 0) and a ray
    from the sample toward the camera hits nothing. Returns the per-sample visibility
    (bool array) for the set of directions.
    """
    dg = bpy.context.evaluated_depsgraph_get()
    scene = bpy.context.scene
    visible = np.zeros(len(pts), dtype=bool)
    bias = 1e-3
    for d in directions:
        dv = Vector(d).normalized()
        facing = nrms @ np.array(dv) > 0.0
        for i in np.nonzero(facing & ~visible)[0]:
            origin = Vector(pts[i]) + dv * bias
            hit = scene.ray_cast(dg, origin, dv, distance=max_dist)
            if not hit[0]:
                visible[i] = True
    return visible


def seam_pairs(ob: bpy.types.Object, max_pairs: int = 4000, seed: int = 0) -> List[List[List[float]]]:
    """Sample point pairs (UV space) across UV seams of an object (for seam-variance QA).

    A seam edge is an edge shared by two faces whose loop UVs differ. For each seam edge
    we sample pairs at t=0.25/0.5/0.75 along both sides.
    """
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    uv = me.uv_layers.active
    pairs: List[List[List[float]]] = []
    if uv is None:
        ev.to_mesh_clear()
        return pairs
    edge_loops: Dict[Tuple[int, int], List[Tuple[Tuple[float, float], Tuple[float, float]]]] = {}
    for poly in me.polygons:
        loops = list(poly.loop_indices)
        for k, li in enumerate(loops):
            lj = loops[(k + 1) % len(loops)]
            v0, v1 = me.loops[li].vertex_index, me.loops[lj].vertex_index
            key = (min(v0, v1), max(v0, v1))
            edge_loops.setdefault(key, []).append((tuple(uv.data[li].uv), tuple(uv.data[lj].uv)))
    for key, sides in edge_loops.items():
        if len(sides) != 2:
            continue
        (a0, a1), (b0, b1) = sides
        if (Vector(a0) - Vector(b0)).length > 1e-6 or (Vector(a1) - Vector(b1)).length > 1e-6:
            for t in (0.25, 0.5, 0.75):
                pa = (a0[0] + (a1[0] - a0[0]) * t, a0[1] + (a1[1] - a0[1]) * t)
                pb = (b0[0] + (b1[0] - b0[0]) * t, b0[1] + (b1[1] - b0[1]) * t)
                pairs.append([[pa[0], pa[1]], [pb[0], pb[1]]])
    ev.to_mesh_clear()
    if len(pairs) > max_pairs:
        rng = np.random.default_rng(seed)
        pairs = [pairs[i] for i in rng.choice(len(pairs), size=max_pairs, replace=False)]
    return pairs
