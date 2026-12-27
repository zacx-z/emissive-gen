import json

from emissive_gen.config import PipelineConfig
from emissive_gen.cli import build_parser, config_from_args


SPEC = {
    "asset_id": "asset_mech_042",
    "mesh_file": "mech_042.glb",
    "texture_resolution": 4096,
    "style_prompt": "cyberpunk luminescent circuit panels",
    "negative_prompt": "rusty iron, wood",
    "style_reference_image": "refs/neon.png",
    "density_target": "dense",
    "view_count": 6,
}


def test_spec_mapping(tmp_path):
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(SPEC))
    cfg = PipelineConfig.from_spec(str(p))
    assert cfg.asset_id == "asset_mech_042"
    assert cfg.input.endswith("mech_042.glb") and cfg.input.startswith(str(tmp_path))
    assert cfg.texture_resolution == 4096 and cfg.views == "6" and cfg.density == "dense"
    assert cfg.prompt == "cyberpunk luminescent circuit panels"
    assert cfg.negative_prompt == "rusty iron, wood"
    assert cfg.style_ref.endswith("refs/neon.png")
    assert "dense" in cfg.final_prompt()
    assert cfg.resolved_asset_id == "asset_mech_042"


def test_cli_flags_override_spec(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "spec.json").write_text(json.dumps(SPEC))
    parser = build_parser()
    args = parser.parse_args(["run", "--spec", "spec.json", "--texture-resolution", "1024", "--prompt", "glow",
                              "--tau-low", "0.07", "--bleed", "8", "--sam", "--views", "10", "--backend", "mock"])
    args.output_dir = str(tmp_path / "out")
    cfg = config_from_args(args, "run")
    assert cfg.texture_resolution == 1024 and cfg.prompt == "glow" and cfg.views == "10" and cfg.backend == "mock"
    assert cfg.use_sam and cfg.extract.tau_low == 0.07 and cfg.post.bleed_px == 8
    assert cfg.asset_id == "asset_mech_042" and cfg.style_ref.endswith("neon.png")


def test_defaults_are_consistent():
    cfg = PipelineConfig()
    assert cfg.graph.model_family == "sdxl" and cfg.extract.mode == "knee"
    assert cfg.resolved_output_dir.endswith("output")
    d = cfg.to_json()
    assert isinstance(d["graph"]["checkpoint"], str)
