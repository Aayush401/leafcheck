"""Pure NumPy + standard-library threshold selection and acceptance helpers."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def accept_rate(conf: Sequence[float] | np.ndarray, tau: float) -> float:
    """Return the fraction of predictions with confidence >= tau."""
    arr = np.asarray(conf, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"conf must be 1D, got shape {arr.shape}.")
    if len(arr) == 0:
        return 0.0
    return float(np.mean(arr >= float(tau)))


def accepted_accuracy(
    conf: Sequence[float] | np.ndarray,
    correct: Sequence[bool | int] | np.ndarray,
    tau: float,
) -> float | None:
    """Return accuracy among predictions with confidence >= tau, or None if none accepted."""
    c = np.asarray(conf, dtype=np.float64)
    corr = np.asarray(correct, dtype=np.float64)
    if c.ndim != 1 or corr.ndim != 1 or len(c) != len(corr):
        raise ValueError("conf and correct must be 1D arrays of equal length.")

    mask = c >= float(tau)
    if not mask.any():
        return None
    return float(corr[mask].mean())


def choose_threshold(
    conf: Sequence[float] | np.ndarray,
    correct: Sequence[bool | int] | np.ndarray,
    grid: Sequence[float],
    min_acc: float = 0.995,
) -> float | None:
    """Return the smallest threshold in grid whose accepted accuracy >= min_acc, else None."""
    for tau in sorted(float(t) for t in grid):
        acc = accepted_accuracy(conf, correct, tau)
        if acc is not None and acc >= min_acc:
            return tau
    return None
