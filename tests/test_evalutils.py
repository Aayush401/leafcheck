"""Unit tests for leafcheck.evalutils."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pytest

from leafcheck.evalutils import (
    check_eval_lock,
    compute_source_eval_report,
    ece,
    group_bootstrap,
    sha256_file,
    softmax,
    threshold_table,
    top_confusions,
    wilson_interval,
)
from leafcheck.metrics import accuracy, confusion_matrix, macro_f1


def test_softmax_sums_to_one_and_is_stable() -> None:
    """softmax handles 1D/2D arrays and large logits without overflow."""
    probs_1d = softmax([1.0, 2.0, 3.0])
    assert probs_1d.shape == (3,)
    assert float(probs_1d.sum()) == pytest.approx(1.0)
    assert probs_1d[2] > probs_1d[1] > probs_1d[0]

    probs_2d = softmax([[1000.0, 1001.0], [-50.0, -50.0]])
    assert probs_2d.shape == (2, 2)
    assert np.allclose(probs_2d.sum(axis=1), [1.0, 1.0])
    assert np.allclose(probs_2d[1], [0.5, 0.5])


def test_wilson_interval_known_values() -> None:
    """wilson_interval matches the exact Wilson score formula."""
    lo, hi = wilson_interval(k=95, n=100, z=1.96)
    p = 0.95
    z2 = 1.96 * 1.96
    denom = 1.0 + z2 / 100.0
    center = (p + z2 / 200.0) / denom
    half = (1.96 / denom) * math.sqrt((p * 0.05 + z2 / 400.0) / 100.0)
    assert lo == pytest.approx(center - half)
    assert hi == pytest.approx(center + half)
    assert wilson_interval(0, 0) == (0.0, 0.0)
    assert wilson_interval(10, 10)[1] <= 1.0


def test_group_bootstrap_reproducible_and_contains_point_estimate() -> None:
    """group_bootstrap is deterministic per seed and brackets the point estimate."""
    y_true = []
    y_pred = []
    groups = []
    for g in range(20):
        cls = g % 2
        for k in range(3):
            y_true.append(cls)
            # Make 1 wrong prediction on group 1 and group 10 so metrics are < 1.0.
            pred = 1 - cls if (g in (1, 10) and k == 0) else cls
            y_pred.append(pred)
            groups.append(f"grp_{g}")

    cm = confusion_matrix(y_true, y_pred, n_classes=2)
    pt_acc = accuracy(cm)
    pt_f1 = macro_f1(cm)

    ci_a = group_bootstrap(y_true, y_pred, groups, n_boot=300, seed=42, n_classes=2)
    ci_b = group_bootstrap(y_true, y_pred, groups, n_boot=300, seed=42, n_classes=2)
    assert ci_a == ci_b
    assert ci_a["accuracy_ci"][0] <= pt_acc <= ci_a["accuracy_ci"][1]
    assert ci_a["macro_f1_ci"][0] <= pt_f1 <= ci_a["macro_f1_ci"][1]


def test_ece_and_threshold_table_toy_case() -> None:
    """Verify ECE calculation and threshold coverage/accuracy table."""
    conf = [0.85, 0.85, 0.45, 0.95]
    correct = [1, 0, 0, 1]
    # Bin [0.4, 0.5]: 1 sample, conf=0.45, acc=0.0 -> 0.25 * 0.45 = 0.1125
    # Bin [0.8, 0.9]: 2 samples, conf=0.85, acc=0.5 -> 0.50 * 0.35 = 0.1750
    # Bin [0.9, 1.0]: 1 sample, conf=0.95, acc=1.0 -> 0.25 * 0.05 = 0.0125
    # Total ECE = 0.3000
    assert ece(conf, correct, bins=10) == pytest.approx(0.30, abs=1e-6)

    tbl = threshold_table(conf, correct, thresholds=[0.5, 0.9])
    assert tbl[0] == {
        "threshold": 0.5,
        "accepted": 3,
        "total": 4,
        "coverage": 0.75,
        "accuracy": pytest.approx(2.0 / 3.0, abs=1e-6),
    }
    assert tbl[1] == {
        "threshold": 0.9,
        "accepted": 1,
        "total": 4,
        "coverage": 0.25,
        "accuracy": 1.0,
    }


def test_top_confusions_and_sha256_file(tmp_path: Path) -> None:
    """top_confusions ranks off-diagonal counts and sha256_file matches hashlib."""
    cm = np.array([[10, 2], [1, 8]], dtype=np.int64)
    top = top_confusions(cm, ["A", "B"], k=1)
    assert len(top) == 1
    assert top[0]["true_class"] == "A"
    assert top[0]["predicted_class"] == "B"
    assert top[0]["count"] == 2

    sample = tmp_path / "sample.bin"
    payload = b"leafcheck-stage5-checksum"
    sample.write_bytes(payload)
    assert sha256_file(sample) == hashlib.sha256(payload).hexdigest()


def test_check_eval_lock_prevents_rerun_without_force(tmp_path: Path) -> None:
    """check_eval_lock blocks re-evaluation when lock exists unless force=True."""
    lock_file = tmp_path / "test_eval_lock.json"
    check_eval_lock(lock_file, force=False)

    lock_file.write_text('{"n_rows": 8233}\n', encoding="utf-8")
    with pytest.raises(RuntimeError, match="already evaluated"):
        check_eval_lock(lock_file, force=False)

    check_eval_lock(lock_file, force=True)


def test_compute_source_eval_report_present_classes_only() -> None:
    """compute_source_eval_report computes macro-F1 & bootstrap CIs over present classes only."""
    # 4 total classes; only classes 0 and 1 appear in this synthetic source.
    y_true = [0, 0, 1, 1]
    y_pred = [0, 0, 1, 1]
    confs = [0.95, 0.92, 0.90, 0.88]
    groups = ["g1", "g2", "g3", "g4"]
    report = compute_source_eval_report(
        y_true=y_true,
        y_pred=y_pred,
        confs=confs,
        groups=groups,
        class_confidences=["normal"] * 4,
        label_list=["C0", "C1", "C2", "C3"],
        n_boot=100,
        seed=42,
        present_classes_only=True,
    )
    assert report["n"] == 4
    assert report["num_classes_present"] == 2
    assert report["accuracy"] == pytest.approx(1.0)
    assert report["macro_f1"] == pytest.approx(1.0)
    assert report["group_bootstrap_95ci"]["macro_f1"] == [1.0, 1.0]
    assert set(report["per_class"]) == {"C0", "C1"}
    assert "recall_wilson_95ci" in report["per_class"]["C0"]
