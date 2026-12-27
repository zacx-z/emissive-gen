"""End-to-end tests (require Blender). Run with `pytest -m blender` or plain `pytest`."""
import json
import os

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
    return {"multi": multi, "single": single}


def _mock_cfg(asset: str, work: str, **kw) -> PipelineConfig:
    return PipelineConfig(input=asset, work_dir=work, output_dir=os.path.join(work, "output"), backend="mock", view_res=256,
                          texture_resolution=256, coverage_res=64, **kw)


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
    import struct
    data = open(out_glb, "rb").read()
    off = 12
    while off < len(data):
        clen, ctype = struct.unpack("<II", data[off:off + 8])
        if ctype == 0x4E4F534A:
            gltf = json.loads(data[off + 8:off + 8 + clen])
            break
        off += 8 + clen
    mat = gltf["materials"][0]
    assert "emissiveTexture" in mat
    assert mat["extensions"]["KHR_materials_emissive_strength"]["emissiveStrength"] == 2.5
    assert all("bufferView" in i for i in gltf.get("images", []))
    # the default work dir is temporary and removed on success
    assert not any(n.startswith("emissive_glb_") for n in os.listdir(tmp_path))
