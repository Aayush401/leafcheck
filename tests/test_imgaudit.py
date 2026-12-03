"""Unit tests for leafcheck.imgaudit."""

from __future__ import annotations

import numpy as np
from PIL import Image

from leafcheck.imgaudit import color_features, dhash64, find_near_duplicates, hamming


def _make_gradient_image(horizontal: bool = True, reverse: bool = False) -> Image.Image:
    """Create a small 32x32 RGB gradient image."""
    xs = np.linspace(0, 255, 32, dtype=np.uint8)
    if reverse:
        xs = xs[::-1]
    grid = np.tile(xs, (32, 1)) if horizontal else np.tile(xs[:, None], (1, 32))
    rgb = np.stack([grid, grid // 2, 255 - grid], axis=-1)
    return Image.fromarray(rgb, mode="RGB")


def test_dhash_and_hamming_identical_vs_different() -> None:
    """Identical images yield distance 0; visibly different ones yield a larger distance."""
    img_a = _make_gradient_image(horizontal=True, reverse=False)
    img_b = _make_gradient_image(horizontal=True, reverse=False)
    img_c = _make_gradient_image(horizontal=True, reverse=True)

    h_a = dhash64(img_a)
    h_b = dhash64(img_b)
    h_c = dhash64(img_c)

    assert isinstance(h_a, int)
    assert hamming(h_a, h_b) == 0
    assert hamming(h_a, h_c) >= 16
    assert hamming(0b1010, 0b0011) == 2


def test_color_features_shape_and_range() -> None:
    """color_features returns 54 floats in [0, 1] without mutating the input image."""
    img = _make_gradient_image(horizontal=True)
    orig_size = img.size
    feats = color_features(img)

    assert img.size == orig_size
    assert feats.shape == (54,)
    assert np.issubdtype(feats.dtype, np.floating)
    assert np.all(feats >= 0.0)
    assert np.all(feats <= 1.0)
    assert np.isclose(feats[0:16].sum(), 1.0)
    assert np.isclose(feats[16:32].sum(), 1.0)
    assert np.isclose(feats[32:48].sum(), 1.0)

    solid = Image.new("RGB", (32, 32), color=(255, 0, 128))
    solid_feats = color_features(solid)
    assert np.isclose(solid_feats[48], 1.0)
    assert np.isclose(solid_feats[49], 0.0)
    assert np.isclose(solid_feats[50], 0.0)
    assert np.isclose(solid_feats[52], 128.0 / 255.0, atol=1e-4)


def test_find_near_duplicates_matches_nearest_not_first() -> None:
    """find_near_duplicates finds nearest ref index (including non-zero indices) and LUT matches."""
    ref_hashes = [0xFFFF_FFFF_FFFF_FFFF, 0x0000_0000_0000_0003, 0x0000_0000_0000_000F]
    query_hashes = [0x0000_0000_0000_0001, 0x0000_0000_0000_000E, 0xFFFF_FFFF_FFFF_FFFE]

    dists, idxs = find_near_duplicates(query_hashes, ref_hashes, max_dist=4, chunk_size=2)
    assert dists.tolist() == [1, 1, 1]
    assert idxs.tolist() == [1, 2, 0]

    dists_lut, idxs_lut = find_near_duplicates(
        query_hashes, ref_hashes, max_dist=4, chunk_size=2, force_lut=True
    )
    assert dists_lut.tolist() == dists.tolist()
    assert idxs_lut.tolist() == idxs.tolist()
