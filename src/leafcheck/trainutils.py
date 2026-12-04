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


def row_source(row: Mapping[str, str]) -> str:
    """Return normalized row source ('plantvillage' default when 'source' column absent)."""
    src = row.get("source", "")
    return src.strip() if src and src.strip() else "plantvillage"


def expand_plantdoc_train_rows(
    rows: Sequence[Mapping[str, str]],
    repeat: int = 1,
) -> list[dict[str, str]]:
    """Repeat PlantDoc train rows `repeat` times per epoch; keep other rows once."""
    if repeat < 1:
        raise ValueError(f"repeat must be >= 1 (got {repeat}).")

    expanded: list[dict[str, str]] = []
    for row in rows:
        row_copy = dict(row)
        copies = repeat if (row_copy.get("split") == "train" and row_source(row_copy) == "plantdoc") else 1
        for _ in range(copies):
            expanded.append(dict(row_copy))
    return expanded


def compute_metrics_by_source(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    sources: Sequence[str],
    n_classes: int,
) -> dict[str, Any]:
    """Compute combined (all n_classes) and per-source (classes present) accuracy & macro-F1."""
    from leafcheck.metrics import accuracy, confusion_matrix, macro_f1, per_class_prf

    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if not (len(yt) == len(yp) == len(sources)):
        raise ValueError(
            f"Lengths must match: y_true={len(yt)}, y_pred={len(yp)}, sources={len(sources)}."
        )

    cm_all = confusion_matrix(yt, yp, n_classes)
    _, _, _, support_all = per_class_prf(cm_all)
    combined = {
        "n": len(yt),
        "n_classes_present": int((support_all > 0).sum()),
        "accuracy": accuracy(cm_all),
        "macro_f1": macro_f1(cm_all),
    }

    by_source: dict[str, dict[str, Any]] = {}
    unique_sources = sorted({s.strip() or "plantvillage" for s in sources})
    src_arr = np.asarray([s.strip() or "plantvillage" for s in sources])
    for src_name in unique_sources:
        mask = src_arr == src_name
        cm_sub = confusion_matrix(yt[mask], yp[mask], n_classes)
        _, _, f1_sub, support_sub = per_class_prf(cm_sub)
        present = support_sub > 0
        f1_present = float(f1_sub[present].mean()) if np.any(present) else 0.0
        by_source[src_name] = {
            "n": int(mask.sum()),
            "n_classes_present": int(present.sum()),
            "accuracy": accuracy(cm_sub),
            "macro_f1": f1_present,
        }

    return {
        "combined": combined,
        "by_source": by_source,
        "cm_combined": cm_all,
    }
