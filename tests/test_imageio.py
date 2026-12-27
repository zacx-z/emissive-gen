import numpy as np
import pytest

from emissive_gen.imageio import (linear_to_srgb, read_exr, read_exr_gray, read_png, srgb_to_linear, write_exr, write_png16,
                                  write_png8, read_mask, write_mask_png, luminance)


def test_srgb_roundtrip():
    x = np.linspace(0, 1, 256, dtype=np.float32)
    np.testing.assert_allclose(srgb_to_linear(linear_to_srgb(x)), x, atol=1e-5)


def test_srgb_known_values():
    assert linear_to_srgb(np.array([0.5], np.float32))[0] == pytest.approx(0.73536, abs=1e-4)
    assert srgb_to_linear(np.array([0.73536], np.float32))[0] == pytest.approx(0.5, abs=1e-4)


def test_png16_roundtrip(tmp_path):
    img = np.random.default_rng(0).random((8, 6, 3), dtype=np.float32)
    p = write_png16(str(tmp_path / "x.png"), img)
    back = read_png(p)
    np.testing.assert_allclose(back, img, atol=1.0 / 65535)


def test_png8_roundtrip_and_rgb_order(tmp_path):
    img = np.zeros((2, 2, 3), np.float32)
    img[..., 0] = 1.0  # pure red in RGB
    p = write_png8(str(tmp_path / "r.png"), img)
    back = read_png(p)
    assert back[0, 0, 0] == 1.0 and back[0, 0, 1] == 0.0 and back[0, 0, 2] == 0.0


def test_exr_roundtrip_keeps_hdr(tmp_path):
    img = np.full((4, 4, 3), 1.5, np.float32)
    p = write_exr(str(tmp_path / "x.exr"), img)
    back = read_exr(p)
    assert back.shape == (4, 4, 3) and back.dtype == np.float32
    np.testing.assert_allclose(back, 1.5, atol=1e-6)


def test_exr_roundtrip_non_constant_channels(tmp_path):
    rng = np.random.default_rng(3)
    img = rng.random((5, 7, 3), dtype=np.float32) * 3.0
    p = write_exr(str(tmp_path / "x.exr"), img)
    np.testing.assert_allclose(read_exr(p), img, atol=1e-6)  # strided channel views must not corrupt data
    assert read_exr_gray(p).shape == (5, 7)


def test_mask_roundtrip(tmp_path):
    m = np.array([[0, 1], [1, 0]], np.float32)
    p = write_mask_png(str(tmp_path / "m.png"), m)
    np.testing.assert_array_equal(read_mask(p), m)


def test_luminance():
    assert luminance(np.ones((1, 1, 3), np.float32))[0, 0] == pytest.approx(1.0)
