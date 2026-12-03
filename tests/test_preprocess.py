"""Unit tests for leafcheck.preprocess."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from leafcheck.preprocess import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    normalize_array,
    preprocess_pil,
)


def test_preprocess_rgba_and_grayscale_to_rgb_shape_and_dtype() -> None:
    """RGBA and grayscale images are converted to RGB float32 arrays of shape (3, 224, 224)."""
    rgba_img = Image.new("RGBA", (256, 256), color=(100, 150, 200, 128))
    gray_img = Image.new("L", (128, 300), color=180)

    out_rgba = preprocess_pil(rgba_img)
    out_gray = preprocess_pil(gray_img)

    for arr in (out_rgba, out_gray):
        assert arr.shape == (3, IMG_SIZE, IMG_SIZE)
        assert arr.dtype == np.float32


def test_preprocess_pure_white_exact_values() -> None:
    """A pure white image normalises to (1.0 - mean) / std per channel."""
    white = Image.new("RGB", (64, 64), color=(255, 255, 255))
    arr = preprocess_pil(white)

    for ch in range(3):
        expected = (1.0 - IMAGENET_MEAN[ch]) / IMAGENET_STD[ch]
        assert np.allclose(arr[ch], expected, atol=1e-5)


def test_normalize_array_matches_preprocess_pil() -> None:
    """normalize_array produces the same result as preprocess_pil on a 224x224 RGB image."""
    rng = np.random.default_rng(0)
    hwc = rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
    img = Image.fromarray(hwc, mode="RGB")

    from_arr = normalize_array(hwc)
    from_pil = preprocess_pil(img)
    assert np.allclose(from_arr, from_pil)

    with pytest.raises(ValueError, match="Expected \\(H, W, 3\\)"):
        normalize_array(np.zeros((224, 224), dtype=np.uint8))
