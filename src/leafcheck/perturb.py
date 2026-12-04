"""Image perturbations and synthetic OOD generators for Stage 6 robustness checks."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

TARGET_SIZE = 256
_RESAMPLE_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR
_TRANSPOSE_ROT90 = getattr(Image, "Transpose", Image).ROTATE_90


def _ensure_rgb_256(img: Image.Image) -> Image.Image:
    """Return a 256x256 RGB copy of img."""
    rgb = img.convert("RGB")
    if rgb.size != (TARGET_SIZE, TARGET_SIZE):
        return rgb.resize((TARGET_SIZE, TARGET_SIZE), _RESAMPLE_BILINEAR)
    return rgb


def to_grayscale(img: Image.Image) -> Image.Image:
    """Convert to grayscale (L) and back to 256x256 RGB."""
    return _ensure_rgb_256(img).convert("L").convert("RGB")


def brightness(img: Image.Image, f: float) -> Image.Image:
    """Scale image brightness by factor f."""
    return ImageEnhance.Brightness(_ensure_rgb_256(img)).enhance(f)


def contrast(img: Image.Image, f: float) -> Image.Image:
    """Scale image contrast by factor f."""
    return ImageEnhance.Contrast(_ensure_rgb_256(img)).enhance(f)


def gaussian_blur(img: Image.Image, radius: float) -> Image.Image:
    """Apply Gaussian blur with the given pixel radius."""
    return _ensure_rgb_256(img).filter(ImageFilter.GaussianBlur(radius=radius))


def jpeg(img: Image.Image, quality: int) -> Image.Image:
    """Re-encode image as in-memory JPEG at the given quality and decode back to RGB."""
    buf = io.BytesIO()
    _ensure_rgb_256(img).save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    with Image.open(buf) as decoded:
        return _ensure_rgb_256(decoded)


def rotate90(img: Image.Image) -> Image.Image:
    """Rotate image 90 degrees counter-clockwise."""
    return _ensure_rgb_256(img).transpose(_TRANSPOSE_ROT90)


def center_crop(img: Image.Image, frac: float) -> Image.Image:
    """Crop the central fraction (0 < frac <= 1) and resize back to 256x256."""
    if not (0.0 < frac <= 1.0):
        raise ValueError(f"frac must lie in (0, 1], got {frac}.")
    base = _ensure_rgb_256(img)
    crop_side = max(1, round(TARGET_SIZE * frac))
    offset = (TARGET_SIZE - crop_side) // 2
    cropped = base.crop((offset, offset, offset + crop_side, offset + crop_side))
    return cropped.resize((TARGET_SIZE, TARGET_SIZE), _RESAMPLE_BILINEAR)


def gaussian_noise(img: Image.Image, sigma: float, seed: int) -> Image.Image:
    """Add zero-mean Gaussian pixel noise with std sigma using a fixed seed."""
    rng = np.random.default_rng(seed)
    arr = np.asarray(_ensure_rgb_256(img), dtype=np.float32)
    noisy = arr + rng.normal(0.0, sigma, size=arr.shape)
    clipped = np.clip(noisy, 0.0, 255.0).round().astype(np.uint8)
    return Image.fromarray(clipped, mode="RGB")


def corners_only(img: Image.Image, size: int = 64, fill: int = 128) -> Image.Image:
    """Keep the four size x size corners and fill the rest with uniform grey."""
    if size < 0 or size * 2 > TARGET_SIZE:
        raise ValueError(f"size must satisfy 0 <= size <= {TARGET_SIZE // 2} (got {size}).")
    arr = np.asarray(_ensure_rgb_256(img), dtype=np.uint8)
    out = np.full((TARGET_SIZE, TARGET_SIZE, 3), fill_value=fill, dtype=np.uint8)
    if size > 0:
        out[:size, :size] = arr[:size, :size]
        out[:size, TARGET_SIZE - size :] = arr[:size, TARGET_SIZE - size :]
        out[TARGET_SIZE - size :, :size] = arr[TARGET_SIZE - size :, :size]
        out[TARGET_SIZE - size :, TARGET_SIZE - size :] = arr[
            TARGET_SIZE - size :, TARGET_SIZE - size :
        ]
    return Image.fromarray(out, mode="RGB")


def noise_image(seed: int) -> Image.Image:
    """Generate a 256x256 uniform random RGB OOD image."""
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(TARGET_SIZE, TARGET_SIZE, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def solid_color(seed: int) -> Image.Image:
    """Generate a 256x256 solid-colour RGB OOD image."""
    rng = np.random.default_rng(seed)
    color = tuple(int(c) for c in rng.integers(0, 256, size=3))
    return Image.new("RGB", (TARGET_SIZE, TARGET_SIZE), color=color)


def gradient(seed: int) -> Image.Image:
    """Generate a 256x256 smooth linear colour-gradient RGB OOD image."""
    rng = np.random.default_rng(seed)
    c0 = rng.integers(0, 256, size=3).astype(np.float32)
    c1 = rng.integers(0, 256, size=3).astype(np.float32)
    mode = int(rng.integers(0, 3))

    axis = np.linspace(0.0, 1.0, TARGET_SIZE, dtype=np.float32)
    if mode == 0:
        t = np.broadcast_to(axis[None, :], (TARGET_SIZE, TARGET_SIZE))
    elif mode == 1:
        t = np.broadcast_to(axis[:, None], (TARGET_SIZE, TARGET_SIZE))
    else:
        t = 0.5 * (axis[:, None] + axis[None, :])

    arr = (1.0 - t[..., None]) * c0 + t[..., None] * c1
    return Image.fromarray(np.clip(arr, 0.0, 255.0).round().astype(np.uint8), mode="RGB")


def checkerboard(seed: int) -> Image.Image:
    """Generate a 256x256 two-colour checkerboard RGB OOD image."""
    rng = np.random.default_rng(seed)
    cell = int(rng.choice([8, 16, 32, 64]))
    c0 = rng.integers(0, 256, size=3, dtype=np.uint8)
    c1 = rng.integers(0, 256, size=3, dtype=np.uint8)
    idx = np.arange(TARGET_SIZE) // cell
    pattern = ((idx[:, None] + idx[None, :]) % 2).astype(bool)
    arr = np.where(pattern[..., None], c1, c0)
    return Image.fromarray(arr.astype(np.uint8), mode="RGB")


def patch_shuffle(img: Image.Image, grid: int = 4, seed: int = 42) -> Image.Image:
    """Shuffle grid x grid equal patches of a 256x256 RGB image (preserves pixel multiset)."""
    if grid < 1 or TARGET_SIZE % grid != 0:
        raise ValueError(f"grid must divide {TARGET_SIZE} evenly (got {grid}).")

    arr = np.asarray(_ensure_rgb_256(img), dtype=np.uint8)
    patch_sz = TARGET_SIZE // grid
    patches = (
        arr.reshape(grid, patch_sz, grid, patch_sz, 3)
        .transpose(0, 2, 1, 3, 4)
        .reshape(grid * grid, patch_sz, patch_sz, 3)
    )
    perm = np.random.default_rng(seed).permutation(grid * grid)
    shuffled = (
        patches[perm]
        .reshape(grid, grid, patch_sz, patch_sz, 3)
        .transpose(0, 2, 1, 3, 4)
        .reshape(TARGET_SIZE, TARGET_SIZE, 3)
    )
    return Image.fromarray(shuffled, mode="RGB")
