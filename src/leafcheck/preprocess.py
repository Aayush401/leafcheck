"""Shared image preprocessing for LeafCheck training validation and inference."""

from __future__ import annotations

import numpy as np
from PIL import Image

IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

_RESAMPLE_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR
_MEAN_ARR = np.asarray(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
_STD_ARR = np.asarray(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)


def normalize_array(arr_hwc_uint8: np.ndarray) -> np.ndarray:
    """Scale an (H, W, 3) uint8 RGB image to [0, 1], normalise by ImageNet stats, and CHW."""
    arr = np.asarray(arr_hwc_uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) array, got shape {arr.shape}.")

    scaled = arr.astype(np.float32) / np.float32(255.0)
    normed = (scaled - _MEAN_ARR) / _STD_ARR
    return np.ascontiguousarray(np.transpose(normed, (2, 0, 1)), dtype=np.float32)


def preprocess_pil(img: Image.Image) -> np.ndarray:
    """Convert a PIL image to RGB, resize to 224x224 bilinear, and normalise to (3, 224, 224)."""
    rgb = img.convert("RGB")
    resized = rgb.resize((IMG_SIZE, IMG_SIZE), _RESAMPLE_BILINEAR)
    arr = np.asarray(resized, dtype=np.uint8)
    return normalize_array(arr)
