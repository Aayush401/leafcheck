"""Standard-library + NumPy training utilities for LeafCheck."""

from __future__ import annotations

import csv
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np


def load_manifest(
    path: str | Path,
    splits: str | Sequence[str] | set[str] | None = None,
) -> list[dict[str, str]]:
    """Load rows from a split manifest CSV, optionally filtering by split name(s)."""
    allowed: set[str] | None
    if splits is None:
        allowed = None
    elif isinstance(splits, str):
        allowed = {splits}
    else:
        allowed = set(splits)

    manifest_path = Path(path)
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    if allowed is None:
        return rows
    return [row for row in rows if row["split"] in allowed]


def build_label_index(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """Return a sorted, deterministic list of unique class labels (index = position)."""
    return sorted({str(row["label"]) for row in rows})


def class_weights(
    counts: Sequence[int | float] | np.ndarray,
    power: float = 0.5,
) -> np.ndarray:
    """Compute weights proportional to 1 / count**power, normalised to mean 1.0."""
    arr = np.asarray(counts, dtype=np.float64)
    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError("counts must be a non-empty 1D sequence.")
    if np.any(arr <= 0):
        raise ValueError("All class counts must be strictly positive.")

    raw = 1.0 / np.power(arr, power)
    normed = raw / raw.mean()
    return normed.astype(np.float32)


def set_seed(seed: int) -> None:
    """Seed Python's random module and NumPy's legacy RNG."""
    random.seed(seed)
    np.random.seed(seed)


def stratified_subset(
    rows: Sequence[dict[str, str]],
    max_n: int | None,
    seed: int = 42,
) -> list[dict[str, str]]:
    """Return a class-stratified subset of at most max_n rows using a fixed seed."""
    if max_n is None or max_n >= len(rows):
        return list(rows)
    if max_n < 1:
        raise ValueError(f"max_n must be >= 1 (got {max_n}).")

    by_class: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_class[row["label"]].append(row)

    rng = np.random.default_rng(seed)
    classes = sorted(by_class)
    shuffled: dict[str, list[dict[str, str]]] = {}
    for cls_name in classes:
        cls_rows = list(by_class[cls_name])
        perm = rng.permutation(len(cls_rows))
        shuffled[cls_name] = [cls_rows[int(i)] for i in perm]

    total = len(rows)
    raw_alloc = {
        cls_name: max(1, round(len(shuffled[cls_name]) * max_n / total))
        for cls_name in classes
    }
    alloc = {
        cls_name: min(len(shuffled[cls_name]), raw_alloc[cls_name])
        for cls_name in classes
    }

    # Adjust allocations to match max_n exactly while preserving >=1 per class if possible.
    current = sum(alloc.values())
    if current > max_n:
        for cls_name in sorted(classes, key=lambda c: alloc[c], reverse=True):
            if current <= max_n:
                break
            min_keep = 1 if max_n >= len(classes) else 0
            reducible = alloc[cls_name] - min_keep
            if reducible > 0:
                take = min(reducible, current - max_n)
                alloc[cls_name] -= take
                current -= take
    while current < max_n:
        progressed = False
        for cls_name in sorted(classes, key=lambda c: len(shuffled[c]) - alloc[c], reverse=True):
            if current >= max_n:
                break
            if alloc[cls_name] < len(shuffled[cls_name]):
                alloc[cls_name] += 1
                current += 1
                progressed = True
        if not progressed:
            break

    subset: list[dict[str, str]] = []
    for cls_name in classes:
        subset.extend(shuffled[cls_name][: alloc[cls_name]])
    return subset
