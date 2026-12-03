"""Pure Pillow + NumPy helpers for image hashing, colour features, and duplicate search."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PIL import Image

_RESAMPLE_LANCZOS = getattr(Image, "Resampling", Image).LANCZOS
_RESAMPLE_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR
_BIT_WEIGHTS = np.arange(63, -1, -1, dtype=np.uint64)
_LUT16: np.ndarray | None = None


def _get_lut16() -> np.ndarray:
    """Lazily build a 16-bit popcount lookup table for NumPy versions without bitwise_count."""
    global _LUT16
    if _LUT16 is None:
        _LUT16 = np.array([i.bit_count() for i in range(65536)], dtype=np.uint8)
    return _LUT16


def _popcount_u64(arr: np.ndarray, *, force_lut: bool = False) -> np.ndarray:
    """Compute bit counts of a uint64 array using np.bitwise_count or a 16-bit LUT."""
    if not force_lut and hasattr(np, "bitwise_count"):
        return np.bitwise_count(arr).astype(np.uint8, copy=False)

    lut = _get_lut16()
    counts = lut[arr & np.uint64(0xFFFF)].astype(np.uint8)
    counts += lut[(arr >> np.uint64(16)) & np.uint64(0xFFFF)]
    counts += lut[(arr >> np.uint64(32)) & np.uint64(0xFFFF)]
    counts += lut[(arr >> np.uint64(48)) & np.uint64(0xFFFF)]
    return counts


def dhash64(img: Image.Image) -> int:
    """Compute a 64-bit horizontal difference hash on an image resized to 9x8."""
    gray = img.convert("L").resize((9, 8), _RESAMPLE_LANCZOS)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = (pixels[:, 1:] > pixels[:, :-1]).ravel()
    return int((diff.astype(np.uint64) << _BIT_WEIGHTS).sum())


def hamming(a: int, b: int) -> int:
    """Return the Hamming distance between two integer hashes."""
    return (int(a) ^ int(b)).bit_count()


def color_features(img: Image.Image) -> np.ndarray:
    """Extract 54 RGB features (3x16-bin normalised histograms + 3x2 mean/std) on a 64x64 copy."""
    resized = img.convert("RGB").resize((64, 64), _RESAMPLE_BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)
    n_pixels = float(arr.shape[0] * arr.shape[1])

    feats: list[np.ndarray] = []
    for ch in range(3):
        hist, _ = np.histogram(arr[:, :, ch], bins=16, range=(0.0, 256.0))
        feats.append(hist.astype(np.float32) / n_pixels)

    stats: list[float] = []
    for ch in range(3):
        channel = arr[:, :, ch]
        stats.append(float(channel.mean() / 255.0))
        stats.append(float(channel.std() / 255.0))

    feats.append(np.asarray(stats, dtype=np.float32))
    return np.concatenate(feats).astype(np.float32, copy=False)


def find_near_duplicates(
    query_hashes: Sequence[int] | np.ndarray,
    ref_hashes: Sequence[int] | np.ndarray,
    max_dist: int = 4,
    *,
    chunk_size: int = 512,
    force_lut: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (min_distances, nearest_ref_indices) for each query hash in chunks."""
    if max_dist < 0:
        raise ValueError(f"max_dist must be >= 0 (got {max_dist}).")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1 (got {chunk_size}).")

    queries = np.asarray(query_hashes, dtype=np.uint64)
    refs = np.asarray(ref_hashes, dtype=np.uint64)

    if queries.ndim != 1 or refs.ndim != 1:
        raise ValueError("query_hashes and ref_hashes must be 1D sequences.")
    if len(refs) == 0:
        raise ValueError("ref_hashes must not be empty.")
    if len(queries) == 0:
        return np.empty(0, dtype=np.uint8), np.empty(0, dtype=np.int64)

    n_queries = len(queries)
    min_dists = np.empty(n_queries, dtype=np.uint8)
    min_indices = np.empty(n_queries, dtype=np.int64)

    for start in range(0, n_queries, chunk_size):
        end = min(start + chunk_size, n_queries)
        q_chunk = queries[start:end][:, None]
        xor = q_chunk ^ refs[None, :]
        dists = _popcount_u64(xor, force_lut=force_lut)
        best_idx = np.argmin(dists, axis=1)
        min_indices[start:end] = best_idx
        min_dists[start:end] = dists[np.arange(end - start), best_idx]

    return min_dists, min_indices
