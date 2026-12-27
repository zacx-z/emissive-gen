import numpy as np
import pytest

from emissive_gen.extract import (ExtractParams, apply_mask, difference, extract_emissive, hard_clamp, knee_gain,
                                  soft_knee_clamp)


def test_difference_clamps_negative():
    gen = np.full((2, 2, 3), 0.3, np.float32)
    base = np.full((2, 2, 3), 0.5, np.float32)
    assert np.all(difference(gen, base) == 0.0)
    assert np.all(difference(base, gen) == pytest.approx(0.2))


def test_knee_gain_exact_zero_below_tau_and_one_above():
    luma = np.array([0.0, 0.03, 0.05, 0.085, 0.12, 0.5], np.float32)
    g = knee_gain(luma, 0.05, 0.12, 1.2)
    assert g[0] == 0 and g[1] == 0 and g[2] == 0
    assert g[4] == 1 and g[5] == 1
    assert 0 < g[3] < 1


def test_soft_knee_purges_haze_but_keeps_glow():
    img = np.zeros((1, 4, 3), np.float32)
    img[0, 0] = 0.03      # haze -> exactly black
    img[0, 1] = 0.6       # glow -> untouched
    img[0, 2] = 0.05      # at tau_low -> black
    img[0, 3] = 0.085     # mid knee -> attenuated
    out = soft_knee_clamp(img, 0.05, 0.12, 1.2)
    assert np.all(out[0, 0] == 0.0) and np.all(out[0, 2] == 0.0)
    assert np.allclose(out[0, 1], 0.6)
    assert 0 < out[0, 3, 0] < 0.085


def test_hard_clamp():
    img = np.array([[[0.05, 0.05, 0.05], [0.2, 0.2, 0.2]]], np.float32)
    out = hard_clamp(img, 0.08)
    assert np.all(out[0, 0] == 0) and np.all(out[0, 1] == 0.2)


def test_extract_emissive_removes_albedo_and_reports_stats():
    rng = np.random.default_rng(1)
    base = rng.random((16, 16, 3), dtype=np.float32) * 0.5
    gen = base.copy()
    gen[4:8, 4:8] += 0.6  # glowing square brighter than the base
    gen = np.clip(gen, 0, 1)
    out, stats = extract_emissive(gen, base, ExtractParams())
    assert out.shape == base.shape
    assert np.all(out[:4] == 0) and np.all(out[8:] == 0)
    assert out[5, 5].max() > 0.5
    assert stats["nonzero_fraction"] == pytest.approx(16 / 256)


def test_extract_with_mask():
    gen = np.full((4, 4, 3), 0.8, np.float32)
    mask = np.zeros((4, 4), np.float32)
    mask[:, :2] = 1
    out, _ = extract_emissive(gen, None, ExtractParams(), mask)
    assert np.all(out[:, :2] > 0.7) and np.all(out[:, 2:] == 0)


def test_apply_mask_resizes_and_feathers():
    img = np.ones((8, 8, 3), np.float32)
    mask = np.ones((4, 4), np.float32)
    out = apply_mask(img, mask)
    assert out.shape == (8, 8, 3) and np.all(out == 1)
