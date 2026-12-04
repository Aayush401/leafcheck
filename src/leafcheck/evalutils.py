"""NumPy + standard-library evaluation utilities for Stage 5 test evaluation."""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from leafcheck.metrics import accuracy, confusion_matrix, macro_f1
from leafcheck.metrics import top_confusions as _metrics_top_confusions


def softmax(logits: np.ndarray | Sequence[float]) -> np.ndarray:
    """Compute numerically stable softmax probabilities along the last axis."""
    x = np.asarray(logits, dtype=np.float64)
    if x.ndim == 0 or x.shape[-1] == 0:
        raise ValueError(f"logits must have at least 1 class dimension, got shape {x.shape}.")
    shifted = x - np.max(x, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Compute the Wilson score confidence interval (lo, hi) for k successes out of n."""
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"Require 0 <= k <= n (got k={k}, n={n}).")
    if n == 0:
        return (0.0, 0.0)

    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return (max(0.0, center - half), min(1.0, center + half))


def group_bootstrap(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    groups: Sequence[Any],
    n_boot: int = 1000,
    seed: int = 42,
    n_classes: int | None = None,
) -> dict[str, tuple[float, float]]:
    """Compute 95% percentile CIs for accuracy and macro-F1 by resampling whole groups."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if not (len(yt) == len(yp) == len(groups)):
        raise ValueError(
            f"Lengths must match: y_true={len(yt)}, y_pred={len(yp)}, groups={len(groups)}."
        )
    if len(yt) == 0:
        raise ValueError("Cannot bootstrap an empty dataset.")
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1 (got {n_boot}).")

    inferred_classes = int(max(int(yt.max()), int(yp.max())) + 1)
    k_classes = inferred_classes if n_classes is None else n_classes

    group_indices: dict[str, list[int]] = defaultdict(list)
    for idx, grp in enumerate(groups):
        group_indices[str(grp)].append(idx)

    sorted_groups = sorted(group_indices)
    n_groups = len(sorted_groups)
    group_cms = np.stack(
        [
            confusion_matrix(yt[group_indices[g]], yp[group_indices[g]], k_classes)
            for g in sorted_groups
        ],
        axis=0,
    )

    rng = np.random.default_rng(seed)
    accs = np.empty(n_boot, dtype=np.float64)
    f1s = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        sampled = rng.integers(0, n_groups, size=n_groups)
        boot_cm = group_cms[sampled].sum(axis=0)
        accs[b] = accuracy(boot_cm)
        f1s[b] = macro_f1(boot_cm)

    acc_lo, acc_hi = np.percentile(accs, [2.5, 97.5])
    f1_lo, f1_hi = np.percentile(f1s, [2.5, 97.5])
    return {
        "accuracy_ci": (float(acc_lo), float(acc_hi)),
        "macro_f1_ci": (float(f1_lo), float(f1_hi)),
    }


def ece(
    conf: Sequence[float] | np.ndarray,
    correct: Sequence[bool | int] | np.ndarray,
    bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width confidence bins in [0, 1]."""
    if bins < 1:
        raise ValueError(f"bins must be >= 1 (got {bins}).")
    c = np.asarray(conf, dtype=np.float64)
    corr = np.asarray(correct, dtype=np.float64)
    if c.ndim != 1 or corr.ndim != 1 or len(c) != len(corr):
        raise ValueError("conf and correct must be 1D arrays of equal length.")
    n = len(c)
    if n == 0:
        return 0.0

    edges = np.linspace(0.0, 1.0, bins + 1)
    total_ece = 0.0
    for idx in range(bins):
        lo, hi = edges[idx], edges[idx + 1]
        mask = (c >= lo) & (c <= hi) if idx == 0 else (c > lo) & (c <= hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        bin_acc = float(corr[mask].mean())
        bin_conf = float(c[mask].mean())
        total_ece += (cnt / n) * abs(bin_acc - bin_conf)
    return float(total_ece)


def threshold_table(
    conf: Sequence[float] | np.ndarray,
    correct: Sequence[bool | int] | np.ndarray,
    thresholds: Sequence[float],
) -> list[dict[str, float | int]]:
    """Compute coverage and accuracy of predictions meeting each confidence threshold."""
    c = np.asarray(conf, dtype=np.float64)
    corr = np.asarray(correct, dtype=np.float64)
    if c.ndim != 1 or corr.ndim != 1 or len(c) != len(corr):
        raise ValueError("conf and correct must be 1D arrays of equal length.")

    n = len(c)
    rows: list[dict[str, float | int]] = []
    for thr in thresholds:
        mask = c >= float(thr)
        accepted = int(mask.sum())
        coverage = float(accepted / n) if n > 0 else 0.0
        acc = float(corr[mask].mean()) if accepted > 0 else 0.0
        rows.append(
            {
                "threshold": float(thr),
                "accepted": accepted,
                "total": n,
                "coverage": round(coverage, 6),
                "accuracy": round(acc, 6),
            }
        )
    return rows


def top_confusions(
    cm: np.ndarray,
    labels: Sequence[str],
    k: int = 15,
) -> list[dict[str, object]]:
    """Return the k largest off-diagonal confusion cells."""
    return _metrics_top_confusions(cm, labels, top_k=k)


def sha256_file(path: str | Path) -> str:
    """Compute the hexadecimal SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def check_eval_lock(lock_path: str | Path, force: bool = False) -> None:
    """Stop if the Stage 5 lock file already exists unless --force is supplied."""
    if Path(lock_path).exists() and not force:
        raise RuntimeError(
            "The test set was already evaluated (see lock file). "
            "Re-evaluating needs --force and must be recorded."
        )
