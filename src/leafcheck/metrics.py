"""NumPy-only classification evaluation metrics for LeafCheck."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def confusion_matrix(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    n_classes: int,
) -> np.ndarray:
    """Compute an (n_classes, n_classes) confusion matrix with rows=true, cols=pred."""
    if n_classes < 1:
        raise ValueError(f"n_classes must be >= 1 (got {n_classes}).")

    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if yt.ndim != 1 or yp.ndim != 1 or len(yt) != len(yp):
        raise ValueError(
            f"y_true and y_pred must be 1D arrays of equal length (got {yt.shape}, {yp.shape})."
        )
    if len(yt) == 0:
        return np.zeros((n_classes, n_classes), dtype=np.int64)
    if yt.min() < 0 or yt.max() >= n_classes or yp.min() < 0 or yp.max() >= n_classes:
        raise ValueError(f"Class indices must lie in [0, {n_classes - 1}].")

    flat = yt * n_classes + yp
    return np.bincount(flat, minlength=n_classes * n_classes).reshape(n_classes, n_classes)


def per_class_prf(
    cm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (precision, recall, f1, support) arrays from a confusion matrix; 0.0 on 0 denom."""
    mat = np.asarray(cm, dtype=np.int64)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"Confusion matrix must be square, got shape {mat.shape}.")

    tp = np.diag(mat).astype(np.float64)
    pred_pos = mat.sum(axis=0).astype(np.float64)
    support = mat.sum(axis=1).astype(np.int64)
    true_pos = support.astype(np.float64)

    precision = np.divide(tp, pred_pos, out=np.zeros_like(tp), where=pred_pos > 0)
    recall = np.divide(tp, true_pos, out=np.zeros_like(tp), where=true_pos > 0)
    denom = precision + recall
    f1 = np.divide(2.0 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    return precision, recall, f1, support


def macro_f1(cm: np.ndarray) -> float:
    """Return unweighted mean F1 across all classes."""
    _, _, f1, _ = per_class_prf(cm)
    return float(f1.mean()) if len(f1) > 0 else 0.0


def accuracy(cm: np.ndarray) -> float:
    """Return overall classification accuracy from a confusion matrix."""
    mat = np.asarray(cm, dtype=np.int64)
    total = int(mat.sum())
    if total == 0:
        return 0.0
    return float(np.trace(mat) / total)
