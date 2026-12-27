import numpy as np
import pytest

from emissive_gen.postprocess import PostParams, dilate_into_gutters, qa_metrics, seam_blend, seam_variance


def test_dilate_copies_nearest_island_colour_into_gutters():
    img = np.zeros((16, 16, 3), np.float32)
    island = np.zeros((16, 16), np.uint8)
    island[4:8, 4:8] = 1
    img[4:8, 4:8] = (1, 0, 0)
    out = dilate_into_gutters(img, island, margin=2)
    assert np.all(out[4:8, 4:8] == (1, 0, 0))            # island unchanged
    assert np.all(out[4:8, 9:10] == (1, 0, 0))           # within 2px to the right
    assert np.all(out[4:8, 12:] == 0)                    # far away stays black
    assert np.all(out[2:3, 4:8] == (1, 0, 0))            # within 2px above (distance 1-2)


def test_dilate_nearest_pixel_wins():
    img = np.zeros((7, 7, 3), np.float32)
    island = np.zeros((7, 7), np.uint8)
    island[3, 3] = 1
    img[3, 3] = (0, 1, 0)
    out = dilate_into_gutters(img, island, margin=5)
    assert np.all(out == (0, 1, 0))  # corners are at distance 4.24 < 5
    out = dilate_into_gutters(img, island, margin=3)
    assert np.all(out[0, 0] == 0) and np.all(out[3, 5] == (0, 1, 0))  # corner too far, 2px right is filled


def test_qa_metrics_counts_black_and_nonzero():
    img = np.zeros((10, 10, 3), np.float32)
    island = np.ones((10, 10), np.uint8)
    img[:2] = 0.5  # 20% of texels glow
    qa = qa_metrics(img, island, PostParams())
    assert qa["non_zero_pixel_percentage"] == pytest.approx(20.0)
    assert qa["black_fraction"] == pytest.approx(0.8)
    assert qa["warnings"] == []
    qa2 = qa_metrics(np.full((10, 10, 3), 0.5, np.float32), island, PostParams())
    assert any("black" in w for w in qa2["warnings"])


def test_seam_variance_detects_mismatch():
    img = np.zeros((8, 8, 3), np.float32)
    img[2, 2] = 1.0
    img[6, 6] = 0.2
    # pairs in UV space: (u, v) -> pixel (u*w-0.5, (1-v)*h-0.5)
    a = ((2.5 / 8), 1 - 2.5 / 8)
    b = ((6.5 / 8), 1 - 6.5 / 8)
    res = seam_variance(img, [[a, b]])
    assert res["seam_pairs_glow"] == 1
    assert res["seam_variance"] == pytest.approx(0.8 / 1.0, abs=1e-3)
    dark = ((0.5 / 8), 1 - 0.5 / 8)
    assert seam_variance(img, [[dark, dark]])["seam_pairs_glow"] == 0


def test_seam_blend_pulls_both_sides_toward_mean():
    img = np.zeros((8, 8, 3), np.float32)
    img[2, 2] = 1.0
    img[6, 6] = 0.2
    a = ((2.5 / 8), 1 - 2.5 / 8)
    b = ((6.5 / 8), 1 - 6.5 / 8)
    island = np.ones((8, 8), bool)
    out = seam_blend(img, [[a, b]], island, radius=1, strength=0.5)
    assert out[2, 2, 0] == pytest.approx(0.8) and out[6, 6, 0] == pytest.approx(0.4)  # halfway to the mean (0.6)
    assert seam_variance(out, [[a, b]])["seam_variance"] < seam_variance(img, [[a, b]])["seam_variance"]
    assert np.all(out[0] == 0)  # untouched elsewhere
