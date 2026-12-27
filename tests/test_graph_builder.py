import json

from emissive_gen.comfy.graph_builder import (GraphParams, build_emissive_extraction_graph, object_info_index,
                                              validate_graph, describe_inputs)


def _refs_ok(graph):
    for nid, node in graph.items():
        assert set(node) == {"class_type", "inputs"}
        for k, v in node["inputs"].items():
            if isinstance(v, list):
                assert len(v) == 2 and isinstance(v[0], str) and isinstance(v[1], int)
                assert v[0] in graph, f"{nid}.{k} -> dangling {v}"
    return True


# A trimmed version of ComfyUI's /object_info for the nodes we use.
FAKE_OBJECT_INFO = {
    "CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": [["sd_xl_base_1.0.safetensors", "flux1-dev.safetensors"]]}},
                               "output": ["MODEL", "CLIP", "VAE"], "output_node": False},
    "LoadImage": {"input": {"required": {"image": [["a.png", "front_color.png", "front_depth.png"]]}, "optional": {"upload": "IMAGEUPLOAD"}},
                  "output": ["IMAGE", "MASK"]},
    "CLIPTextEncode": {"input": {"required": {"text": ("STRING", {"multiline": True}), "clip": ("CLIP",)}}, "output": ["CONDITIONING"]},
    "ControlNetLoader": {"input": {"required": {"control_net_name": [["controlnet-depth-sdxl-1.0.safetensors"]]}}, "output": ["CONTROL_NET"]},
    "DiffControlNetLoader": {"input": {"required": {"control_net_name": [["flux_union.safetensors"]], "ckpt_name": [["flux1-dev.safetensors"]]}},
                             "output": ["CONTROL_NET"]},
    "ControlNetApplyAdvanced": {"input": {"required": {"positive": ("CONDITIONING",), "negative": ("CONDITIONING",), "control_net": ("CONTROL_NET",),
                                                              "image": ("IMAGE",), "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0}),
                                                              "start_percent": ("FLOAT", {"default": 0.0}), "end_percent": ("FLOAT", {"default": 1.0})}},
                                "output": ["CONDITIONING", "CONDITIONING"]},
    "VAEEncode": {"input": {"required": {"pixels": ("IMAGE",), "vae": ("VAE",)}}, "output": ["LATENT"]},
    "VAEDecode": {"input": {"required": {"samples": ("LATENT",), "vae": ("VAE",)}}, "output": ["IMAGE"]},
    "KSampler": {"input": {"required": {"model": ("MODEL",), "seed": ("INT", {"default": 0}), "steps": ("INT", {"default": 20}), "cfg": ("FLOAT", {"default": 8.0}),
                                         "sampler_name": [["euler", "dpmpp_2m"]], "scheduler": [["normal", "simple"]], "denoise": ("FLOAT", {"default": 1.0}),
                                         "positive": ("CONDITIONING",), "negative": ("CONDITIONING",), "latent_image": ("LATENT",)}}, "output": ["LATENT"]},
    "SaveImage": {"input": {"required": {"images": ("IMAGE",), "filename_prefix": ("STRING", {"default": "ComfyUI"})}}, "output": [], "output_node": True},
    "FluxGuidance": {"input": {"required": {"conditioning": ("CONDITIONING",), "guidance": ("FLOAT", {"default": 3.5})}}, "output": ["CONDITIONING"]},
    "ImageScale": {"input": {"required": {"image": ("IMAGE",), "upscale_method": [["lanczos", "nearest"]], "width": ("INT", {"default": 512}), "height": ("INT", {"default": 512}),
                                          "crop": [["disabled", "center"]]}}, "output": ["IMAGE"]},
    "IPAdapterUnifiedLoader": {"input": {"required": {"model": ("MODEL",), "preset": [["PLUS (high strength)", "PLUS face"]]}}, "output": ["MODEL", "IPADAPTER"]},
    "IPAdapterAdvanced": {"input": {"required": {"model": ("MODEL",), "ipadapter": ("IPADAPTER",), "image": ("IMAGE",),
                                              "weight": ("FLOAT", {"default": 1.0}), "weight_type": [["linear", "ease in"]],
                                              "combine_embeds": [["concat", "sum"]], "start_at": ("FLOAT", {"default": 0.0}), "end_at": ("FLOAT", {"default": 1.0}),
                                              "embeds_scaling": [["V only", "bound"]]},
                          "optional": {"attn_mask": ("MASK",)}}, "output": ["MODEL"]},
    "SAMLoader": {"input": {"required": {"model_name": [["sam_vit_h", "sam_vit_b"]], "device_mode": [["auto", "cpu"]]}}, "output": ["SAM_MODEL"]},
    "GroundingDinoSegmentation": {"input": {"required": {"sam_model": ("SAM_MODEL",), "sam_detection": [["center", "points"]], "prompt": ("STRING", {"default": ""}),
                                                         "threshold": ("FLOAT", {"default": 0.3}), "detail_level": [["point", "subpixel"]], "empty_cache": ("BOOLEAN", {"default": True})}},
                                  "output": ["MASK", "MASK"]},
    "MaskToImage": {"input": {"required": {"mask": ("MASK",)}}, "output": ["IMAGE"]},
}


def test_basic_graph_structure():
    g = build_emissive_extraction_graph("front_color.png", "front_depth.png", GraphParams(prompt="neon cyan circuitry"))
    graph = g.graph
    assert _refs_ok(graph)
    classes = {n["class_type"] for n in graph.values()}
    assert {"CheckpointLoaderSimple", "LoadImage", "CLIPTextEncode", "ControlNetLoader", "ControlNetApplyAdvanced", "VAEEncode",
            "KSampler", "VAEDecode", "SaveImage"} <= classes
    assert g.mask_node_id is None
    raw = graph[g.raw_node_id]
    assert raw["class_type"] == "SaveImage" and raw["inputs"]["filename_prefix"].endswith("_raw")
    g2 = build_emissive_extraction_graph("front_color.png", "front_depth.png", GraphParams(prompt="x", filename_prefix="emissive_front"))
    assert g2.graph[g2.raw_node_id]["inputs"]["filename_prefix"] == "emissive_front_raw"
    ks = next(n for n in graph.values() if n["class_type"] == "KSampler")
    assert ks["inputs"]["cfg"] == 7.0 and ks["inputs"]["denoise"] == 0.65
    pos = graph[[n for n in graph if graph[n]["class_type"] == "ControlNetApplyAdvanced"][0]]["inputs"]["positive"]
    assert graph[pos[0]]["class_type"] == "CLIPTextEncode"
    assert "neon cyan circuitry" in graph[pos[0]]["inputs"]["text"]
    json.dumps(graph)  # must be JSON serialisable


def test_style_reference_adds_ipadapter_and_rewires_sampler():
    g = build_emissive_extraction_graph("a.png", "b.png", GraphParams(), style_ref_image="style.png")
    ks = next(n for n in g.graph.values() if n["class_type"] == "KSampler")
    model_src = g.graph[ks["inputs"]["model"][0]]
    assert model_src["class_type"] == "IPAdapterAdvanced"
    assert model_src["inputs"]["weight"] == 0.7


def test_sam_adds_mask_output():
    g = build_emissive_extraction_graph("a.png", "b.png", GraphParams(), use_sam=True)
    assert g.mask_node_id is not None and g.mask_node_id != g.raw_node_id
    assert g.graph[g.mask_node_id]["class_type"] == "SaveImage"
    assert "GroundingDinoSegmentation" in {n["class_type"] for n in g.graph.values()}


def test_flux_family_uses_guidance_and_cfg_one():
    g = build_emissive_extraction_graph("a.png", "b.png", GraphParams(model_family="flux", checkpoint="flux1-dev.safetensors",
                                                                       controlnet="flux_union.safetensors", controlnet_loader="diff"))
    ks = next(n for n in g.graph.values() if n["class_type"] == "KSampler")
    assert ks["inputs"]["cfg"] == 1.0 and ks["inputs"]["scheduler"] == "simple"
    assert ks["inputs"]["positive"][0] in g.graph and g.graph[ks["inputs"]["positive"][0]]["class_type"] == "FluxGuidance"
    assert "DiffControlNetLoader" in {n["class_type"] for n in g.graph.values()}


def test_secondary_controlnet_uses_normal_pass():
    g = build_emissive_extraction_graph("a.png", "b.png", GraphParams(secondary_controlnet="cn.safetensors", secondary_strength=0.3), normal_image="n.png")
    applies = [n for n in g.graph.values() if n["class_type"] == "ControlNetApplyAdvanced"]
    assert len(applies) == 2 and applies[1]["inputs"]["strength"] == 0.3


def test_validate_graph_passes_on_complete_server():
    g = build_emissive_extraction_graph("front_color.png", "front_depth.png", GraphParams(), style_ref_image="a.png", use_sam=True)
    fixed, problems = validate_graph(g.graph, FAKE_OBJECT_INFO)
    assert problems == []
    assert fixed == g.graph


def test_validate_graph_autofills_missing_defaults():
    graph = {"1": {"class_type": "KSampler", "inputs": {"model": ["9", 0]}}}
    fixed, problems = validate_graph(graph, FAKE_OBJECT_INFO, autofix=True)
    assert not any("steps" in p for p in problems)
    assert fixed["1"]["inputs"]["steps"] == 20 and fixed["1"]["inputs"]["sampler_name"] == "euler"
    assert any("unknown node 9" in p for p in problems)


def test_validate_graph_reports_bad_enum_and_missing_node():
    graph = {"1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "nope.safetensors"}},
             "2": {"class_type": "DoesNotExist", "inputs": {}}}
    _, problems = validate_graph(graph, FAKE_OBJECT_INFO)
    assert any("not available" in p and "sd_xl_base_1.0" in p for p in problems)
    assert any("DoesNotExist" in p and "not installed" in p for p in problems)


def test_describe_inputs_lists_models():
    assert "sd_xl_base_1.0.safetensors" in describe_inputs(FAKE_OBJECT_INFO, "CheckpointLoaderSimple", "ckpt_name")
    assert object_info_index(FAKE_OBJECT_INFO)["LoadImage"]["input"]["image"]["required"]
