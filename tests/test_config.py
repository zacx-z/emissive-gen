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


def test_no_view_plan_reaches_the_gemini_backend():
    """--no-view-plan sets gemini_plan, which the backend only sees through cfg.gemini_params.plan."""
    cfg = PipelineConfig()
    assert cfg.gemini_plan and cfg.gemini_params.plan is True  # planning is on by default
    args = build_parser().parse_args(["run", "--no-view-plan"])
    cfg = config_from_args(args, "run")
    assert cfg.gemini_plan is False and cfg.gemini_params.plan is False
    # either knob turns it off; the other GeminiParams fields pass through untouched
    assert PipelineConfig(gemini={"plan": False}).gemini_params.plan is False
    assert cfg.gemini_params.model == cfg.gemini.model and cfg.gemini_params.plan_votes == 5
    # an explicit --gemini-plan-votes / model still applies
    args = build_parser().parse_args(["run", "--gemini-model", "m", "--gemini-plan-votes", "2"])
    gp = config_from_args(args, "run").gemini_params
    assert gp.model == "m" and gp.plan_votes == 2 and gp.plan is True


def test_external_map_flags_map_to_config():
    for argv in (["glb", "a.glb"], ["run", "a.glb"], ["export-glb", "a.glb"]):
        full = argv + ["--external-maps", "--map-dir", "textures", "--map-name", "{asset}_{object}", "--texcoord", "1"]
        cfg = config_from_args(build_parser().parse_args(full), argv[0])
        assert cfg.glb_external_maps is True and cfg.glb_map_dir == "textures" and cfg.glb_map_name == "{asset}_{object}"
        assert cfg.glb_texcoord == 1
        assert config_from_args(build_parser().parse_args(argv), argv[0]).glb_external_maps is False
