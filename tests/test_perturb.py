"""Unit tests for leafcheck.perturb."""

from __future__ import annotations

import numpy as np
from PIL import Image

from leafcheck.perturb import (
    brightness,
    center_crop,
    checkerboard,
    contrast,
    corners_only,
    gaussian_blur,
    gaussian_noise,
    gradient,
    jpeg,
    noise_image,
    patch_shuffle,
    rotate90,
    solid_color,
    to_grayscale,
)


def _sample_rgb_image() -> Image.Image:
    """Build a deterministic 256x256 RGB test image with varied colours."""
    rng = np.random.default_rng(7)
    arr = rng.integers(20, 235, size=(256, 256, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def test_all_perturbations_and_ood_return_256_rgb() -> None:
    """Every perturbation and OOD generator returns a 256x256 RGB PIL Image."""
    img = _sample_rgb_image()
    outputs = [
        to_grayscale(img),
        brightness(img, 0.6),
        contrast(img, 1.4),
        gaussian_blur(img, 2.0),
        jpeg(img, 30),
        rotate90(img),
        center_crop(img, 0.6),
        gaussian_noise(img, 25.0, seed=42),
        corners_only(img, size=64, fill=128),
        noise_image(1),
        solid_color(2),
        gradient(3),
        checkerboard(4),
        patch_shuffle(img, grid=4, seed=5),
    ]
    for out in outputs:
        assert isinstance(out, Image.Image)
        assert out.size == (256, 256)
        assert out.mode == "RGB"


def test_to_grayscale_has_equal_channels() -> None:
    """to_grayscale produces identical R, G, and B channels."""
    arr = np.asarray(to_grayscale(_sample_rgb_image()), dtype=np.uint8)
    assert np.array_equal(arr[:, :, 0], arr[:, :, 1])
    assert np.array_equal(arr[:, :, 1], arr[:, :, 2])


def test_corners_only_keeps_corners_and_greys_center() -> None:
    """corners_only preserves 4 corners and fills the remainder with fill value."""
    img = _sample_rgb_image()
    orig = np.asarray(img, dtype=np.uint8)
    out = np.asarray(corners_only(img, size=64, fill=128), dtype=np.uint8)

    assert np.array_equal(out[:64, :64], orig[:64, :64])
    assert np.array_equal(out[:64, 192:], orig[:64, 192:])
    assert np.array_equal(out[192:, :64], orig[192:, :64])
    assert np.array_equal(out[192:, 192:], orig[192:, 192:])
    assert np.all(out[64:192, :] == 128)
    assert np.all(out[:, 64:192] == 128)


def test_gaussian_noise_is_reproducible_for_seed() -> None:
    """Same seed yields identical noisy image; different seed yields a different image."""
    img = _sample_rgb_image()
    n1 = np.asarray(gaussian_noise(img, sigma=25.0, seed=42), dtype=np.uint8)
    n2 = np.asarray(gaussian_noise(img, sigma=25.0, seed=42), dtype=np.uint8)
    n3 = np.asarray(gaussian_noise(img, sigma=25.0, seed=99), dtype=np.uint8)

    assert np.array_equal(n1, n2)
    assert not np.array_equal(n1, n3)


def test_patch_shuffle_preserves_pixel_multiset() -> None:
    """patch_shuffle permutes patches without altering the set of RGB pixels."""
    img = _sample_rgb_image()
    orig = np.asarray(img, dtype=np.uint8).reshape(-1, 3)
    shuf = np.asarray(patch_shuffle(img, grid=4, seed=42), dtype=np.uint8).reshape(-1, 3)

    assert not np.array_equal(orig, shuf)
    orig_packed = orig.view(dtype=[("r", "u1"), ("g", "u1"), ("b", "u1")]).ravel()
    shuf_packed = shuf.view(dtype=[("r", "u1"), ("g", "u1"), ("b", "u1")]).ravel()
    assert np.array_equal(np.sort(orig_packed), np.sort(shuf_packed))
