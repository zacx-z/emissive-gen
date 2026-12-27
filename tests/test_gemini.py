import base64
import json

import numpy as np
import pytest

from emissive_gen import gemini as G
from emissive_gen.comfy.backends import ViewInputs
from emissive_gen.imageio import write_exr


def _png_bytes(rgb):
    import cv2
    arr = (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)[..., ::-1]
    ok, buf = cv2.imencode(".png", arr)
    assert ok
    return buf.tobytes()


def test_build_request_inline_images_and_config():
    body = G.GeminiClient.build_request("do it", [(b"\x89PNGabc", "image/png"), (b"jpg", "image/jpeg")], "1:1", "2K", 0.5)
    parts = body["contents"][0]["parts"]
    assert parts[0] == {"text": "do it"}
    assert parts[1]["inlineData"]["mimeType"] == "image/png"
    assert base64.b64decode(parts[1]["inlineData"]["data"]) == b"\x89PNGabc"
    assert body["generationConfig"]["imageConfig"] == {"aspectRatio": "1:1", "imageSize": "2K"}
    assert body["generationConfig"]["temperature"] == 0.5
    body = G.GeminiClient.build_request("x", [])
    assert body["generationConfig"] == {"imageConfig": {"aspectRatio": "1:1"}}  # no imageSize/temperature unless given


def test_parse_response_camel_and_snake_case():
    png = _png_bytes(np.ones((2, 2, 3), np.float32))
    b64 = base64.b64encode(png).decode()
    for part in ({"inlineData": {"data": b64, "mimeType": "image/png"}}, {"inline_data": {"data": b64, "mime_type": "image/png"}}):
        data, text, usage = G.GeminiClient.parse_response({"candidates": [{"content": {"parts": [{"text": "ok"}, part]}}], "usageMetadata": {"a": 1}})
        assert data == png and text == "ok" and usage == {"a": 1}


def test_parse_response_errors():
    with pytest.raises(G.GeminiError, match="no image"):
        G.GeminiClient.parse_response({"candidates": [{"content": {"parts": [{"text": "nope"}]}, "finishReason": "IMAGE_SAFETY"}]})
    with pytest.raises(G.GeminiError, match="no candidates"):
        G.GeminiClient.parse_response({"promptFeedback": {"blockReason": "SAFETY"}})


def test_read_png_bytes_roundtrip_and_orientation():
    rgb = np.zeros((3, 3, 3), np.float32)
    rgb[0, 2] = (1.0, 0.0, 0.0)  # red at top-right
    out = G.read_png_bytes(_png_bytes(rgb))
    assert out.shape == (3, 3, 3) and out[0, 2, 0] == pytest.approx(1.0) and out[0, 2, 2] == pytest.approx(0.0)
    with pytest.raises(G.GeminiError):
        G.read_png_bytes(b"not an image")


def test_client_retries_on_429_then_succeeds(monkeypatch):
    client = G.GeminiClient("k", max_retries=2)
    sleeps = []
    monkeypatch.setattr(G.time, "sleep", lambda s: sleeps.append(s))
    calls = []

    class Resp:
        def __init__(self, status, payload):
            self.status_code, self._p, self.text = status, payload, json.dumps(payload)

        def json(self):
            return self._p

    seen = {}

    def fake_request(method, url, headers=None, timeout=None, data=None):
        calls.append(url)
        seen.update(headers or {})
        if len(calls) == 1:
            return Resp(429, {"error": {"message": "quota"}})
        png = _png_bytes(np.ones((2, 2, 3), np.float32))
        return Resp(200, {"candidates": [{"content": {"parts": [{"inlineData": {"data": base64.b64encode(png).decode()}}]}}]})

    monkeypatch.setattr(client.session, "request", fake_request)
    client.model = "gemini-test"
    data, _, _ = client.generate_image("hi", [])
    assert data == _png_bytes(np.ones((2, 2, 3), np.float32))
    assert len(calls) == 2 and sleeps and "gemini-test:generateContent" in calls[0]
    assert seen.get("x-goog-api-key") == "k"


def test_client_gives_up_after_max_retries(monkeypatch):
    client = G.GeminiClient("k", max_retries=1)
    monkeypatch.setattr(G.time, "sleep", lambda s: None)

    class Resp:
        status_code, text = 503, "busy"

        def json(self):
            return {}

    monkeypatch.setattr(client.session, "request", lambda *a, **k: Resp())
    client.model = "m"
    with pytest.raises(G.GeminiError, match="503"):
        client.generate_image("hi", [])


def test_client_requires_key(monkeypatch, tmp_path):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY_FILE", raising=False)
    monkeypatch.chdir(tmp_path)  # no .gemini_key here
    with pytest.raises(G.GeminiError, match="API key"):
        G.GeminiClient()


def test_key_resolution_order(monkeypatch, tmp_path):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY_FILE", raising=False)
    monkeypatch.chdir(tmp_path)
    assert G.GeminiClient("explicit", key_file=str(tmp_path / "k")).api_key == "explicit"
    (tmp_path / "k").write_text("  from-file\n")
    assert G.GeminiClient(key_file=str(tmp_path / "k")).api_key == "from-file"
    monkeypatch.setenv("GEMINI_API_KEY", "from-env")
    assert G.GeminiClient(key_file=str(tmp_path / "k")).api_key == "from-env"
    monkeypatch.delenv("GEMINI_API_KEY")
    (tmp_path / ".gemini_key").write_text("cwd-key\n")
    assert G.GeminiClient().api_key == "cwd-key"


def test_instruction_modes_and_retry_suffix():
    client = G.GeminiClient("k")
    client.model = "m"
    be = G.GeminiBackend(client, G.GeminiParams(mode="emissive"), density="dense")
    text = be._instruction("neon veins", "sunlight", ["style.png"], retry_reason=None)
    assert "pure black" in text and "neon veins" in text and "dense" in text and "Image 4 is a STYLE REFERENCE" in text
    assert "Avoid: sunlight." in text and "IMPORTANT" not in text
    text_two = be._instruction("x", None, ["a.png", "b.png"], retry_reason=None)
    assert "Images 4-5 are STYLE REFERENCES" in text_two
    assert "STYLE REFERENCE" not in be._instruction("x", None, [], retry_reason=None)
    be2 = G.GeminiBackend(client, G.GeminiParams(mode="repaint"), density="sparse")
    text2 = be2._instruction("x", None, [], retry_reason="the object's silhouette changed (IoU 0.40)")
    assert "Repaint image 1" in text2 and "IMPORTANT" in text2 and "IoU 0.40" in text2


def test_framing_score_spill_and_iou(tmp_path):
    client = G.GeminiClient("k")
    client.model = "m"
    h = w = 16
    depth = np.ones((h, w), np.float32)
    depth[4:12, 4:12] = 0.3  # object square in the middle
    exr = str(tmp_path / "d.exr")
    write_exr(exr, np.repeat(depth[..., None], 3, 2))
    view = ViewInputs("front", "c.png", "d.png", depth_exr=exr)
    inside = np.zeros((h, w, 3), np.float32); inside[6:10, 6:10] = 1.0
    outside = np.zeros((h, w, 3), np.float32); outside[0:2, 0:2] = 1.0
    direct = G.GeminiBackend(client, G.GeminiParams(mode="emissive"))
    assert direct._framing_score(inside, view) == ("spill", 0.0)
    assert direct._framing_score(outside, view) == ("spill", 1.0)
    repaint = G.GeminiBackend(client, G.GeminiParams(mode="repaint"))
    metric, score = repaint._framing_score(np.where(depth[..., None] < 1, 1.0, 0.0).astype(np.float32), view)
    assert metric == "iou" and score == pytest.approx(1.0)
    assert repaint._framing_score(np.zeros((h, w, 3), np.float32), ViewInputs("f", "c", "d")) == ("unavailable", 1.0)
    sil = G.silhouette_from_depth(exr, 8, 8)
    assert sil.shape == (8, 8) and sil[2:6, 2:6].all() and sil.sum() == 16


def test_preflight_lists_models(monkeypatch):
    client = G.GeminiClient("k")
    client.model = "m"
    monkeypatch.setattr(client, "image_models", lambda: ["gemini-3-pro-image-preview", "imagen-4.0-generate-001"])
    be = G.GeminiBackend(client, G.GeminiParams(model="gemini-3-pro-image-preview"))
    assert be.preflight() == []
    be = G.GeminiBackend(client, G.GeminiParams(model="nope"))
    assert any("not listed" in p for p in be.preflight())


def test_usage_accumulation_and_cost():
    u1 = {"promptTokenCount": 1000, "candidatesTokenCount": 1200, "candidatesTokensDetails": [{"modality": "IMAGE", "tokenCount": 1100}]}
    u2 = {"promptTokenCount": 500, "candidatesTokenCount": 1300}
    total = G.add_usage(u1, u2)
    assert total["images"] == 2 and total["promptTokenCount"] == 1500 and total["candidatesTokenCount"] == 2500
    cost = G.estimate_cost(total, "gemini-2.5-flash-image")
    assert cost == pytest.approx(2 * 0.039 + 1500 * 0.30 / 1e6)
    assert G.estimate_cost(total, "some-unpriced-model") is None


def test_instruction_mentions_plan():
    be = G.GeminiBackend(G.GeminiClient("k"), G.GeminiParams(mode="emissive"), density="moderate")
    text = be._instruction("neon", None, [], plan_text="glowing screen in the centre")
    assert "draw only these" in text and "glowing screen in the centre" in text


def test_planner_none_skips_image_call(tmp_path):
    class FakeClient:
        def generate_text(self, model, prompt, images=()):
            return "NONE", {"promptTokenCount": 900, "candidatesTokenCount": 2}

        def generate_image(self, *a, **k):
            raise AssertionError("image model must not be called when the planner says NONE")

    color = tmp_path / "front_color.png"
    from emissive_gen.imageio import write_png8
    write_png8(str(color), np.zeros((16, 16, 3), dtype=np.float32))
    view = ViewInputs(name="front", color_png=str(color), depth_png=None, normal_png=None, depth_exr=None)
    be = G.GeminiBackend(FakeClient(), G.GeminiParams())
    res = be.generate(view, str(tmp_path / "gen"), "prompt", None, None, 0)
    assert res.direct and res.info["skipped"] == "no emissive elements in view"
    from emissive_gen.imageio import read_png
    assert read_png(res.raw_png).max() == 0.0


def test_planner_element_list_reaches_instruction(tmp_path):
    calls = {}

    class FakeClient:
        def generate_text(self, model, prompt, images=()):
            return "backlit buttons on the shelf", {"promptTokenCount": 800}

        def generate_image(self, prompt, images, aspect_ratio="1:1", image_size=None, temperature=None):
            calls["prompt"] = prompt
            return _png_bytes(np.zeros((16, 16, 3), dtype=np.float32)), None, {"promptTokenCount": 1000}

    from emissive_gen.imageio import write_png8
    color = tmp_path / "front_color.png"
    write_png8(str(color), np.zeros((16, 16, 3), dtype=np.float32))
    view = ViewInputs(name="front", color_png=str(color), depth_png=None, normal_png=None, depth_exr=None)
    be = G.GeminiBackend(FakeClient(), G.GeminiParams(), density="moderate")
    res = be.generate(view, str(tmp_path / "gen"), "prompt", None, None, 0)
    assert "backlit buttons on the shelf" in calls["prompt"] and "draw only these" in calls["prompt"]
    assert res.info["plan"] == "backlit buttons on the shelf"
    assert res.info["usage"]["images"] == 1


def test_no_view_plan_makes_no_planner_calls(tmp_path):
    """`--no-view-plan` (PipelineConfig.gemini_plan -> gemini_params.plan) must skip the paid planning calls."""
    calls = {"text": 0}

    class FakeClient:
        def generate_text(self, *a, **k):
            calls["text"] += 1
            raise AssertionError("planner must not be called with --no-view-plan")

        def generate_image(self, prompt, images, aspect_ratio="1:1", image_size=None, temperature=None):
            calls["prompt"] = prompt
            return _png_bytes(np.zeros((16, 16, 3), dtype=np.float32)), None, {"promptTokenCount": 1000}

    from emissive_gen.imageio import write_png8
    from emissive_gen.config import PipelineConfig
    from emissive_gen.cli import build_parser, config_from_args
    cfg = config_from_args(build_parser().parse_args(["run", "--no-view-plan"]), "run")
    color = tmp_path / "front_color.png"
    write_png8(str(color), np.zeros((16, 16, 3), dtype=np.float32))
    view = ViewInputs(name="front", color_png=str(color), depth_png=None, normal_png=None, depth_exr=None)
    be = G.GeminiBackend(FakeClient(), cfg.gemini_params)
    res = be.generate(view, str(tmp_path / "gen"), "prompt", None, None, 0)
    assert calls["text"] == 0 and res.info["plan"] is None and "draw only these" not in calls["prompt"]
    assert PipelineConfig().gemini_params.plan is True  # default stays on
