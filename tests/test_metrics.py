"""Unit tests for leafcheck.metrics."""

from __future__ import annotations

import numpy as np
import pytest

from leafcheck.metrics import accuracy, confusion_matrix, macro_f1, per_class_prf, top_confusions


def test_metrics_hand_computed_with_zero_pred_class() -> None:
    """Verify confusion_matrix, per_class_prf (0.0 on zero denom), macro_f1, and accuracy."""
    # Class 0: 2 true, both predicted 0 -> TP=2, FP=1 (from cls1), FN=0
    #   P = 2/3, R = 1.0, F1 = 4/5 = 0.8
    # Class 1: 2 true, 1 predicted 0, 1 predicted 1 -> TP=1, FP=1 (from cls2), FN=1
    #   P = 1/2 = 0.5, R = 1/2 = 0.5, F1 = 0.5
    # Class 2: 1 true, predicted 1 -> TP=0, FP=0 (zero predictions!), FN=1
    #   P = 0.0 (not NaN), R = 0.0, F1 = 0.0
    y_true = [0, 0, 1, 1, 2]
    y_pred = [0, 0, 0, 1, 1]

    cm = confusion_matrix(y_true, y_pred, n_classes=3)
    expected_cm = np.array(
        [
            [2, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
        ],
        dtype=np.int64,
    )
    assert np.array_equal(cm, expected_cm)

    prec, rec, f1, support = per_class_prf(cm)
    assert not np.any(np.isnan(prec))
    assert not np.any(np.isnan(rec))
    assert not np.any(np.isnan(f1))

    assert prec == pytest.approx([2.0 / 3.0, 0.5, 0.0])
    assert rec == pytest.approx([1.0, 0.5, 0.0])
    assert f1 == pytest.approx([0.8, 0.5, 0.0])
    assert support.tolist() == [2, 2, 1]

    assert accuracy(cm) == pytest.approx(3.0 / 5.0)
    assert macro_f1(cm) == pytest.approx((0.8 + 0.5 + 0.0) / 3.0)


def test_top_confusions_extracts_largest_off_diagonal_cells() -> None:
    """top_confusions ignores diagonal cells and ranks off-diagonal cells by count."""
    cm = np.array(
        [
            [50, 3, 0],
            [1, 40, 4],
            [0, 2, 20],
        ],
        dtype=np.int64,
    )
    names = ["ClassA", "ClassB", "ClassC"]
    top = top_confusions(cm, names, top_k=3)

    assert len(top) == 3
    assert top[0] == {
        "true_class": "ClassB",
        "predicted_class": "ClassC",
        "count": 4,
        "share_of_true": pytest.approx(4 / 45, abs=1e-6),
    }
    assert top[1]["true_class"] == "ClassA"
    assert top[1]["predicted_class"] == "ClassB"
    assert top[1]["count"] == 3
    assert top[2]["true_class"] == "ClassC"
    assert top[2]["predicted_class"] == "ClassB"
    assert top[2]["count"] == 2
