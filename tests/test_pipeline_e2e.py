"""End-to-end tests (require Blender). Run with `pytest -m blender` or plain `pytest`."""
import json
import os

from typing import Dict

import numpy as np
import pytest

from emissive_gen.blender import BlenderError, find_blender, run_blender
from emissive_gen.config import PipelineConfig
from emissive_gen.imageio import read_exr, read_png, read_mask
from emissive_gen.pipeline import Pipeline

pytestmark = pytest.mark.blender

try:
    find_blender()
    HAS_BLENDER = True
except BlenderError:
    HAS_BLENDER = False

requires_blender = pytest.mark.skipif(not HAS_BLENDER, reason="Blender not installed")


@pytest.fixture(scope="session")
def assets(tmp_path_factory):
    d = tmp_path_factory.mktemp("assets")
    multi = str(d / "pod_multi.glb")
    single = str(d / "pod_single.glb")
    run_blender("make_test_asset", ["--out", multi], quiet=True)
    run_blender("make_test_asset", ["--out", single, "--join"], quiet=True)
    nouv = str(d / "pod_nouv.glb")
    run_blender("make_test_asset", ["--out", nouv, "--no-uv"], quiet=True)
    return {"multi": multi, "single": single, "nouv": nouv}


def _mock_cfg(asset: str, work: str, **kw) -> PipelineConfig:
    return PipelineConfig(input=asset, work_dir=work, output_dir=os.path.join(work, "output"), backend="mock", view_res=256,
                          texture_resolution=256, coverage_res=64, **kw)


def _glb_chunks(path: str):
    """(gltf JSON, BIN chunk bytes) of a GLB."""
    import struct
    data = open(path, "rb").read()
    off, gltf, binary = 12, None, b""
    while off < len(data):
        clen, ctype = struct.unpack("<II", data[off:off + 8])
        chunk = data[off + 8:off + 8 + clen]
        if ctype == 0x4E4F534A:
            gltf = json.loads(chunk)
        elif ctype == 0x004E4942:
            binary = chunk
        off += 8 + clen
    assert gltf is not None, f"{path}: no JSON chunk"
    return gltf, binary


def _gltf_json(path: str) -> dict:
    return _glb_chunks(path)[0]


def _accessor(gltf: dict, binary: bytes, index: int):
    """Float32 VEC2 accessor of a GLB (TEXCOORD_n)."""
    a = gltf["accessors"][index]
    v = gltf["bufferViews"][a["bufferView"]]
    start = v.get("byteOffset", 0) + a.get("byteOffset", 0)
    import numpy as np
    return np.frombuffer(binary, dtype=np.float32, count=a["count"] * 2, offset=start).reshape(-1, 2).copy()


def _dump_active_uvs(blend: str, out_dir) -> Dict[str, "np.ndarray"]:
    """{object: active UV loop coordinates} read from a saved .blend (Blender must be installed)."""
    import subprocess
    import textwrap
    from emissive_gen.blender import find_blender
    script = os.path.join(out_dir, "dump_uv.py")
    os.makedirs(out_dir, exist_ok=True)
    with open(script, "w") as fh:
        fh.write(textwrap.dedent('''
            import bpy, numpy as np, sys, os
            argv = sys.argv[sys.argv.index("--") + 1:]
            bpy.ops.wm.open_mainfile(filepath=argv[0])
            for ob in bpy.data.objects:
                if ob.type == "MESH" and len(ob.data.uv_layers):
                    uv = ob.data.uv_layers.active
                    arr = np.empty(len(uv.data) * 2, np.float32)
                    uv.data.foreach_get("uv", arr)
                    np.save(os.path.join(argv[1], ob.name + ".npy"), arr)
            '''))
    subprocess.run([find_blender(), "--background", "--factory-startup", "--python", script, "--", os.path.abspath(blend), os.path.abspath(out_dir)],
                   check=True, capture_output=True)
    import numpy as np
    return {os.path.splitext(f)[0]: np.load(os.path.join(out_dir, f)) for f in os.listdir(out_dir) if f.endswith(".npy")}


def _emissive_per_node(gltf: dict, embedded: bool = True) -> dict:
    """node name -> set of emissive image indices used by its primitives (materials must all have one)."""
    out = {}
    for node in gltf["nodes"]:
        for prim in gltf["meshes"][node["mesh"]]["primitives"]:
            mat = gltf["materials"][prim["material"]]
            tex = mat["emissiveTexture"]
            assert mat["extensions"]["KHR_materials_emissive_strength"]["emissiveStrength"] == 3.0
            img = gltf["textures"][tex["index"]]["source"]
            if embedded:
                assert "bufferView" in gltf["images"][img], "emissive image must be embedded"
            else:
                assert "uri" in gltf["images"][img] and "bufferView" not in gltf["images"][img]
            out.setdefault(node["name"], set()).add(img)
    return out


@requires_blender
def test_render_rig_writes_rig_and_passes(assets, tmp_path):
    cfg = _mock_cfg(assets["multi"], str(tmp_path / "w"), views="6")
    pipe = Pipeline(cfg)
    rig = pipe.render()
    assert len(rig["views"]) == 6
    for v in rig["views"]:
        for key in ("color", "depth", "depth_exr", "normal", "id"):
            assert os.path.exists(os.path.join(pipe.work_dir, v["files"][key])), (v["name"], key)
        assert 0 < v["clip_start"] < v["clip_end"] and "axis_z" in v and "ortho_scale_x" in v
    assert abs(rig["normalization"]["scale"]) > 0
    assert "Pod_LED" in rig["emissive_objects"]
    color = read_png(os.path.join(pipe.work_dir, rig["views"][0]["files"]["color"]))
    assert color.shape == (256, 256, 3)


@requires_blender
def test_render_rig_adaptive_views_and_perspective(assets, tmp_path):
    cfg = _mock_cfg(assets["multi"], str(tmp_path / "w"), views="auto", adaptive=False, projection="perspective")
    rig = Pipeline(cfg).render()
    assert len(rig["views"]) == 6 and rig["views"][0]["projection"] == "perspective"
    assert rig["views"][0]["tan_half_fov_x"] == pytest.approx(rig["views"][0]["tan_half_fov_y"])


@requires_blender
def test_full_pipeline_mock_multi_object(assets, tmp_path):
    cfg = _mock_cfg(assets["multi"], str(tmp_path / "w"), views="6")
    res = Pipeline(cfg).run()
    assert res["status"] == "success"
    objs = res["outputs"]["objects"]
    assert set(objs) == {"Pod_Hull", "Pod_LED", "Pod_Panel_L", "Pod_Panel_R", "Pod_Fin", "Pod_Thruster"}
    for name, o in objs.items():
        png = read_png(o["emissive_map"])
        assert png.shape == (256, 256, 3)
        exr = read_exr(o["emissive_exr"])
        assert exr.shape == (256, 256, 3)
        assert o["qa"]["non_zero_pixel_percentage"] > 0.5
        assert o["qa"]["black_fraction"] > 0.3
        assert o["metadata"]["bit_depth"] == 16
    # island bleed: pixels further than bleed_px from the UV islands must be exactly black
    o = objs["Pod_Hull"]
    png = read_png(o["emissive_map"])
    island = read_mask(os.path.join(tmp_path / "w", "bake", "Pod_Hull_island.png")) > 0.5
    import cv2
    dist = cv2.distanceTransform((~island).astype(np.uint8), cv2.DIST_L2, 5)
    far = dist > 16 + 1
    assert far.sum() > 1000
    assert np.all(png[far] == 0.0)
    assert os.path.exists(os.path.join(tmp_path / "w", "output", "result.json"))


@requires_blender
def test_full_pipeline_mock_single_object_naming(assets, tmp_path):
    cfg = _mock_cfg(assets["single"], str(tmp_path / "w"), views="front,right,top")
    res = Pipeline(cfg).run()
    assert res["outputs"]["emissive_map"].endswith("pod_single_emissive.png")
    assert res["outputs"]["emissive_exr_hdr"].endswith("pod_single_emissive.exr")
    assert list(res["outputs"]["objects"]) == ["Pod"]


@requires_blender
def test_stage_separation(assets, tmp_path):
    cfg = _mock_cfg(assets["multi"], str(tmp_path / "w"), views="front,right")
    pipe = Pipeline(cfg)
    pipe.render()
    gen = pipe.generate(only_views=["front"])
    assert list(gen) == ["front"] and os.path.exists(pipe.manifest_path)
    gen = pipe.generate(only_views=["right"])
    assert set(gen) == {"right"} and os.path.exists(pipe.manifest_path)
    bake = pipe.bake()
    assert set(bake["views"]) == {"front", "right"}
    res = pipe.post()
    assert res["status"] == "success"


@requires_blender
def test_full_pipeline_mock_direct_mode(assets, tmp_path):
    """Direct mode (as used by the Gemini 'emissive' backend): raw images contain only glow, no albedo differencing."""
    cfg = _mock_cfg(assets["single"], str(tmp_path / "w"), views="front,right", mock_direct=True)
    res = Pipeline(cfg).run()
    o = res["outputs"]["objects"]["Pod"]
    assert o["qa"]["non_zero_pixel_percentage"] > 0.5 and o["qa"]["black_fraction"] > 0.3
    gen = json.load(open(tmp_path / "w" / "gen" / "generation.json"))
    assert gen["views"]["front"]["direct"] is True


@requires_blender
def test_cli_glb_command_outputs_glb_and_optional_map(assets, tmp_path):
    """`emissive glb` writes a GLB with the emissive attached and, optionally, a standalone map."""
    from emissive_gen.cli import main
    out_glb = str(tmp_path / "out" / "pod_emissive.glb")
    out_map = str(tmp_path / "out" / "pod_emissive.png")
    rc = main(["glb", assets["single"], "-o", out_glb, "--map-out", out_map, "--preview-out", str(tmp_path / "out" / "prev.png"),
               "--backend", "mock", "--mock-direct", "--view-res", "256", "--texture-resolution", "512",
               "--emission-strength", "2.5", "--views", "front", "--no-view-plan"])
    assert rc == 0 and os.path.isfile(out_glb) and os.path.isfile(out_map)
    # map is an 8-bit sRGB PNG of the requested texture resolution
    import cv2
    img = cv2.imread(out_map, cv2.IMREAD_UNCHANGED)
    assert img.shape == (512, 512, 3) and img.dtype.name == "uint8"
    # GLB carries the emissive texture with the requested strength, all textures embedded
    gltf = _gltf_json(out_glb)
    mat = gltf["materials"][0]
    assert "emissiveTexture" in mat
    assert mat["extensions"]["KHR_materials_emissive_strength"]["emissiveStrength"] == 2.5
    assert all("bufferView" in i for i in gltf.get("images", []))
    # the default work dir is temporary and removed on success
    assert not any(n.startswith("emissive_glb_") for n in os.listdir(tmp_path))


POD_OBJECTS = {"Pod_Hull", "Pod_Fin", "Pod_Panel_L", "Pod_Panel_R", "Pod_LED", "Pod_Thruster"}


@requires_blender
def test_cli_glb_command_multi_object_asset(assets, tmp_path):
    """Multi-object assets bake one map per object: every mesh gets its own map on its own materials.

    Regression test: `post()` writes <asset>_<object>_emissive.png per object, but the GLB export used
    to look for the single-object <asset>_emissive.png and fail with 'Cannot read image'.
    """
    from emissive_gen.cli import main
    out_dir = tmp_path / "out"
    out_glb = str(out_dir / "pod_emissive.glb")
    rc = main(["glb", assets["multi"], "-o", out_glb, "--map-out", str(out_dir / "pod.png"), "--preview-out", str(out_dir / "prev.png"),
               "--backend", "mock", "--mock-direct", "--view-res", "128", "--texture-resolution", "128", "--views", "front"])
    assert rc == 0 and os.path.isfile(out_glb)
    per_node = _emissive_per_node(_gltf_json(out_glb))
    assert set(per_node) == POD_OBJECTS
    # one distinct embedded emissive image per object (each baked to its own UV layout)
    assert all(len(imgs) == 1 for imgs in per_node.values())
    assert len(set().union(*per_node.values())) == len(POD_OBJECTS)
    # materials shared in the source (Hull: Hull+Fin, Panel: three objects) are split per object
    mat_names = {m["name"] for m in _gltf_json(out_glb)["materials"]}
    assert {"Hull_Pod_Hull", "Hull_Pod_Fin", "Panel_Pod_Panel_L", "Panel_Pod_Panel_R", "Panel_Pod_Thruster", "LED_Strip"} == mat_names
    # --map-out / --preview-out become one file per object, named <stem>_<object><ext>
    assert {p.name for p in out_dir.iterdir()} == ({"pod_emissive.glb"} | {f"pod_{n}.png" for n in POD_OBJECTS} | {f"prev_{n}.png" for n in POD_OBJECTS})
    import cv2
    assert cv2.imread(str(out_dir / "pod_Pod_LED.png"), cv2.IMREAD_UNCHANGED).shape == (128, 128, 3)


@requires_blender
def test_run_glb_output_and_export_rediscovery_multi_object(assets, tmp_path):
    """`run --glb-output` attaches per-object maps; a bare `export-glb` re-discovers them from the work dir."""
    work = str(tmp_path / "w")
    out_glb = str(tmp_path / "out" / "pod_emissive.glb")
    res = Pipeline(_mock_cfg(assets["multi"], work, views="front", glb_output=out_glb)).run()
    assert res["outputs"]["glb"] == out_glb and os.path.isfile(out_glb)
    assert set(res["outputs"]["objects"]) == POD_OBJECTS
    assert set(res["glb_export"]["objects"]) == POD_OBJECTS and res["glb_export"]["images"] == len(POD_OBJECTS)
    assert {k: len(v) for k, v in res["glb_export"]["split_materials"].items()} == {"Hull": 2, "Panel": 3}
    assert all(o["uv_layer"] == "UVMap" for o in res["outputs"]["objects"].values())
    per_node = _emissive_per_node(_gltf_json(out_glb))
    assert len(set().union(*per_node.values())) == len(POD_OBJECTS)
    # export-glb with no --emissive finds the per-object maps recorded in result.json ...
    again = str(tmp_path / "out" / "again.glb")
    info = Pipeline(_mock_cfg(assets["multi"], work, views="front")).export_glb(out_glb=again)
    assert info["emissive"] is None and set(info["objects"]) == POD_OBJECTS and os.path.isfile(again)
    # ... or rebuilds them from bake.json when no result.json was written
    os.remove(os.path.join(work, "output", "result.json"))
    info = Pipeline(_mock_cfg(assets["multi"], work, views="front")).export_glb(out_glb=again)
    assert set(info["objects"]) == POD_OBJECTS
    # single-object assets: the renamed <asset>_emissive.png (per object, or the one map with no run records at all)
    single_work = str(tmp_path / "s")
    Pipeline(_mock_cfg(assets["single"], single_work, views="front")).run()
    info = Pipeline(_mock_cfg(assets["single"], single_work, views="front")).export_glb(out_glb=again)
    assert set(info["objects"]) == {"Pod"} and info["objects"]["Pod"]["materials"]  # per-object mode with one object
    os.remove(os.path.join(single_work, "output", "result.json"))
    os.remove(os.path.join(single_work, "bake", "bake.json"))
    info = Pipeline(_mock_cfg(assets["single"], single_work, views="front")).export_glb(out_glb=again)
    assert info["objects"] is None and info["emissive"].endswith("emissive_glb_8bit.png") and os.path.isfile(again)  # one-map mode


@requires_blender
def test_export_glb_partial_object_maps(assets, tmp_path):
    """`export-glb --object-maps`: bare relative paths resolve against the JSON file; objects without a
    map keep their materials, and a material they share with a mapped object is split for the mapped one."""
    from emissive_gen.cli import main
    work = str(tmp_path / "w")
    Pipeline(_mock_cfg(assets["multi"], work, views="front")).run()
    out = tmp_path / "out"
    out.mkdir()
    maps = {"Pod_Hull": "../w/output/pod_multi_Pod_Hull_emissive.png",
            "Pod_LED": {"png": "../w/output/pod_multi_Pod_LED_emissive.png", "uv_layer": "UVMap"}}
    (out / "maps.json").write_text(json.dumps(maps))
    out_glb = str(out / "partial.glb")
    rc = main(["export-glb", assets["multi"], "--object-maps", str(out / "maps.json"), "--output", out_glb, "--work-dir", work + "_export"])
    assert rc == 0 and os.path.isfile(out_glb)
    gltf = _gltf_json(out_glb)
    mats = {m["name"]: m for m in gltf["materials"]}
    node_mat = {}
    for n in gltf["nodes"]:
        for p in gltf["meshes"][n["mesh"]]["primitives"] if "mesh" in n else []:
            node_mat[n["name"]] = gltf["materials"][p["material"]]["name"]
    # mapped objects carry their own maps; Hull (shared with the unmapped Pod_Fin) was split for Pod_Hull
    assert node_mat["Pod_Hull"] == "Hull_Pod_Hull" and node_mat["Pod_LED"] == "LED_Strip"
    assert len({mats[n]["emissiveTexture"]["index"] for n in ("Hull_Pod_Hull", "LED_Strip")}) == 2
    # the unmapped objects are untouched (original shared materials, no emissive)
    assert node_mat["Pod_Fin"] == "Hull" and "emissiveTexture" not in mats["Hull"]
    assert {node_mat[n] for n in ("Pod_Panel_L", "Pod_Panel_R", "Pod_Thruster")} == {"Panel"} and "emissiveTexture" not in mats["Panel"]
    assert len(gltf["images"]) == 2


@requires_blender
@pytest.mark.parametrize("asset, uv_mode", [("nouv", "smart"), ("multi", "force")])
def test_generated_uvs_are_reproduced_by_bake_and_export(assets, tmp_path, asset, uv_mode):
    """UVs the render rig generates (smart when missing, or force) are not in the source asset, yet the bake
    and the GLB export re-import it: rig.json records the uv_mode and both stages regenerate the *same*
    layout. Previously a UV-less object failed the bake with 'has no UV layer'.
    """
    import os.path
    work = str(tmp_path / "w")
    out_glb = str(tmp_path / "out" / "pod_emissive.glb")
    res = Pipeline(_mock_cfg(assets[asset], work, views="front", glb_output=out_glb, save_blend=True, uv_mode=uv_mode)).run()
    rig = json.load(open(os.path.join(work, "rig.json")))
    assert rig["uv_mode"] == uv_mode and all(o["uv_layer"] == "UVMap" for o in rig["objects"])
    assert all(o["uv_layer"] == "UVMap" for o in res["outputs"]["objects"].values())
    assert res["outputs"]["objects"]["Pod_Hull"]["qa"]["non_zero_pixel_percentage"] > 0
    # bake: bit-identical UV coordinates to the rig's (the ones the views were baked against)
    rig_uv = _dump_active_uvs(os.path.join(work, "scene.blend"), tmp_path / "rig_uv")
    bake_uv = _dump_active_uvs(os.path.join(work, "bake", "bake_scene.blend"), tmp_path / "bake_uv")
    assert set(rig_uv) == set(bake_uv) == POD_OBJECTS
    for name in POD_OBJECTS:
        assert np.array_equal(rig_uv[name], bake_uv[name]), name
    # export: every mesh carries UVs + its emissive, and the exported TEXCOORD_0 is the same layout
    gltf, binary = _glb_chunks(out_glb)
    assert all("TEXCOORD_0" in p["attributes"] for m in gltf["meshes"] for p in m["primitives"])
    assert len(_emissive_per_node(gltf)) == len(POD_OBJECTS)
    hull = next(n for n in gltf["nodes"] if n.get("name") == "Pod_Hull")
    uv = _accessor(gltf, binary, gltf["meshes"][hull["mesh"]]["primitives"][0]["attributes"]["TEXCOORD_0"])
    uv[:, 1] = 1.0 - uv[:, 1]  # glTF V-up -> Blender V-down
    as_set = lambda a: set(map(tuple, np.round(a.reshape(-1, 2), 5)))  # the exporter merges vertices: compare as sets
    assert as_set(uv) == as_set(rig_uv["Pod_Hull"])


@requires_blender
def test_uv_mode_follows_rig_json_unless_overridden(assets, tmp_path):
    """A later bake / export-glb without --uv-mode reproduces the rig's mode; an explicit flag overrides it."""
    work = str(tmp_path / "w")
    Pipeline(_mock_cfg(assets["multi"], work, views="front", uv_mode="force")).render()
    p = Pipeline(_mock_cfg(assets["multi"], work, views="front"))  # config default is 'smart'
    assert p.cfg.uv_mode == "smart" and p._uv_mode() == "force" and p._uv_mode("keep") == "keep"


@requires_blender
def test_cli_glb_external_maps_preserves_bin_and_node_names(assets, tmp_path):
    """`glb --external-maps`: source GLB edited at the JSON level only -- BIN chunk byte-identical, node
    names / meshes untouched, maps written as external PNGs referenced relative to the GLB."""
    import io
    import contextlib
    import hashlib
    from emissive_gen.cli import main
    from emissive_gen.glb_attach import read_glb
    out_dir = tmp_path / "models"
    out_glb = str(out_dir / "pod.glb")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = main(["glb", assets["multi"], "-o", out_glb, "--external-maps", "--map-dir", str(tmp_path / "textures"),
                   "--backend", "mock", "--mock-direct", "--view-res", "128", "--texture-resolution", "128", "--views", "front", "--json"])
    assert rc == 0
    text = buf.getvalue()
    summary, _ = json.JSONDecoder().raw_decode(text[text.index("{"):])
    assert summary["embedded"] is False and summary["map_dir"] == str(tmp_path / "textures")
    src_gltf, src_bin = read_glb(assets["multi"])
    out, out_bin = read_glb(out_glb)
    assert out_bin == src_bin, "BIN chunk must be byte-identical"
    assert hashlib.sha256(out_bin).hexdigest() == hashlib.sha256(src_bin).hexdigest()
    assert [n.get("name") for n in out["nodes"]] == [n.get("name") for n in src_gltf["nodes"]]
    assert len(out["meshes"]) == len(src_gltf["meshes"])  # no mesh copies needed here: every node has its own mesh
    assert out["accessors"] == src_gltf["accessors"] and out["buffers"] == src_gltf["buffers"]
    # every image is external, relative to the GLB (../textures/...), with mimeType, and the file exists
    assert all("bufferView" not in i and i["mimeType"] == "image/png" for i in out["images"])
    assert all(i["uri"].startswith("../textures/") for i in out["images"]), [i["uri"] for i in out["images"]]
    assert all(os.path.isfile(os.path.join(str(out_dir), i["uri"])) for i in out["images"])
    # nodes -> own material -> own external image, strength applied, shared materials split per object
    per_node = _emissive_per_node(out, embedded=False)
    assert set(per_node) == POD_OBJECTS and all(len(v) == 1 for v in per_node.values())
    assert len(set().union(*per_node.values())) == len(POD_OBJECTS)
    assert {"Hull_Pod_Hull", "Hull_Pod_Fin", "LED_Strip"} <= {m["name"] for m in out["materials"]}
    assert out["extensionsUsed"] == ["KHR_materials_emissive_strength"]
    assert summary["glb_maps"]["Pod_LED"] == "../textures/pod_multi_Pod_LED_emissive.png"
    import cv2
    img = cv2.imread(str(tmp_path / "textures" / "pod_multi_Pod_LED_emissive.png"), cv2.IMREAD_UNCHANGED)
    assert img.shape == (128, 128, 3) and img.dtype.name == "uint8"


@requires_blender
def test_external_maps_errors_and_texcoord_override(assets, tmp_path):
    """--external-maps: non-.glb input and a colliding --map-name fail cleanly; --texcoord forces TEXCOORD_n."""
    from emissive_gen.glb_attach import read_glb, write_glb
    from emissive_gen.pipeline import Pipeline, PipelineError
    work = str(tmp_path / "w")
    Pipeline(_mock_cfg(assets["multi"], work, views="front")).run()
    maps = {n: {"png": os.path.join(work, "output", f"pod_multi_{n}_emissive.png")} for n in ("Pod_Hull", "Pod_LED")}
    pipe = Pipeline(_mock_cfg(assets["multi"], work, views="front"))
    with pytest.raises(PipelineError, match="needs a .glb input"):
        pipe.cfg.input = assets["multi"].replace(".glb", ".obj")
        pipe.export_glb(out_glb=str(tmp_path / "x.glb"), object_maps=maps, external=True)
    pipe.cfg.input = assets["multi"]
    with pytest.raises(PipelineError, match="same file"):
        pipe.export_glb(out_glb=str(tmp_path / "x.glb"), object_maps=maps, external=True, map_name="fixed")
    # a GLB with two UV sets: --texcoord 1 lands on TEXCOORD_1
    gltf, binary = read_glb(assets["multi"])
    for m in gltf["meshes"]:
        for p in m["primitives"]:
            p["attributes"]["TEXCOORD_1"] = p["attributes"]["TEXCOORD_0"]
    two = str(tmp_path / "two_uv.glb")
    write_glb(two, gltf, binary)
    pipe.cfg.input = two
    info = pipe.export_glb(out_glb=str(tmp_path / "two.glb"), object_maps={"Pod_Hull": maps["Pod_Hull"], "Pod_LED": maps["Pod_LED"]},
                           external=True, texcoord=1)
    out, _ = read_glb(str(tmp_path / "two.glb"))
    hull = next(n for n in out["nodes"] if n.get("name") == "Pod_Hull")
    mat = out["materials"][out["meshes"][hull["mesh"]]["primitives"][0]["material"]]
    assert mat["emissiveTexture"]["texCoord"] == 1 and info["external"] is True


@requires_blender
def test_external_maps_single_shared_map_stays_one_image(assets, tmp_path):
    """One map for the whole asset (--emissive): one external image, every material wired in place, no splits."""
    from emissive_gen.glb_attach import read_glb
    work = str(tmp_path / "w")
    Pipeline(_mock_cfg(assets["multi"], work, views="front")).run()
    src, sbin = read_glb(assets["multi"])
    pipe = Pipeline(_mock_cfg(assets["multi"], work, views="front"))
    out_glb = str(tmp_path / "m" / "all.glb")
    info = pipe.export_glb(emissive_png=os.path.join(work, "output", "pod_multi_Pod_Hull_emissive.png"), out_glb=out_glb,
                           external=True, map_dir=str(tmp_path / "textures"))
    assert info["images"] == 1 and info["split_materials"] == {} and info["split_meshes"] == {}
    out, obin = read_glb(out_glb)
    assert obin == sbin
    assert [m["name"] for m in out["materials"]] == [m["name"] for m in src["materials"]]  # nothing duplicated
    assert all("emissiveTexture" in m for m in out["materials"])
    assert len(out["images"]) == 1 and out["images"][0]["uri"] == "../textures/pod_multi_emissive.png"
    assert (tmp_path / "textures" / "pod_multi_emissive.png").is_file()
    # a name template demanding {object} cannot apply to a shared map
    from emissive_gen.pipeline import PipelineError
    with pytest.raises(PipelineError, match="single shared map"):
        pipe.export_glb(emissive_png=os.path.join(work, "output", "pod_multi_Pod_Hull_emissive.png"), out_glb=out_glb,
                        external=True, map_name="{asset}_{object}")


@requires_blender
def test_run_glb_output_external_maps(assets, tmp_path):
    """`run --glb-output --external-maps` drives the JSON-only attach from the run's per-object maps."""
    from emissive_gen.glb_attach import read_glb
    work = str(tmp_path / "w")
    out_glb = str(tmp_path / "out" / "pod.glb")
    res = Pipeline(_mock_cfg(assets["multi"], work, views="front", glb_output=out_glb, glb_external_maps=True,
                             glb_map_dir=str(tmp_path / "tex"))).run()
    assert res["outputs"]["glb"] == out_glb and res["glb_export"]["external"] is True
    assert res["glb_export"]["images"] == len(POD_OBJECTS) and res["glb_export"]["map_dir"] == str(tmp_path / "tex")
    src, sbin = read_glb(assets["multi"])
    out, obin = read_glb(out_glb)
    assert obin == sbin and [n.get("name") for n in out["nodes"]] == [n.get("name") for n in src["nodes"]]
    assert all(i["uri"].startswith("../tex/") and os.path.isfile(os.path.join(str(tmp_path / "out"), i["uri"])) for i in out["images"])
    # no texture is embedded in the output GLB, and the maps still hang off the right nodes
    assert len(_emissive_per_node(out, embedded=False)) == len(POD_OBJECTS)


@requires_blender
def test_cli_glb_command_single_object_map_paths_unchanged(assets, tmp_path):
    """Single-object assets keep the exact --map-out / --preview-out paths and the `map` summary key."""
    import io
    import contextlib
    from emissive_gen.cli import main
    out_dir = tmp_path / "out"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = main(["glb", assets["single"], "-o", str(out_dir / "pod.glb"), "--map-out", str(out_dir / "m.png"),
                   "--preview-out", str(out_dir / "p.png"), "--backend", "mock", "--mock-direct",
                   "--view-res", "128", "--texture-resolution", "128", "--views", "front", "--json"])
    assert rc == 0
    text = buf.getvalue()
    summary, _ = json.JSONDecoder().raw_decode(text[text.index("{"):])
    assert summary["map"] == str(out_dir / "m.png") and summary["preview"] == str(out_dir / "p.png")
    assert list(summary["maps"]) == ["Pod"] and summary["objects"] == ["Pod"]
    assert (out_dir / "m.png").is_file() and (out_dir / "p.png").is_file()
