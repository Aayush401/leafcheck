"""Unit tests for leafcheck.trainutils."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from leafcheck.trainutils import (
    build_label_index,
    class_weights,
    load_manifest,
    set_seed,
    stratified_subset,
)


def test_build_label_index_sorted_and_stable() -> None:
    """build_label_index returns unique sorted labels independent of input order."""
    rows_a = [
        {"label": "Tomato___healthy"},
        {"label": "Apple___Black_rot"},
        {"label": "Tomato___healthy"},
        {"label": "Corn_(maize)___healthy"},
    ]
    rows_b = list(reversed(rows_a))
    expected = ["Apple___Black_rot", "Corn_(maize)___healthy", "Tomato___healthy"]
    assert build_label_index(rows_a) == expected
    assert build_label_index(rows_b) == expected


def test_class_weights_rarer_gets_higher_weight_and_mean_one() -> None:
    """Rarer classes receive larger weights and the overall mean equals 1.0."""
    w = class_weights([100, 25, 4], power=0.5)
    assert w.shape == (3,)
    assert w[2] > w[1] > w[0]
    assert float(w.mean()) == pytest.approx(1.0, abs=1e-6)
    # 1/sqrt(4)=0.5, 1/sqrt(25)=0.2, 1/sqrt(100)=0.1 -> ratio w[2]/w[0] == 5.0
    assert float(w[2] / w[0]) == pytest.approx(5.0, rel=1e-5)


def test_load_manifest_filters_splits(tmp_path: Path) -> None:
    """load_manifest loads all rows by default or filters cleanly by split name(s)."""
    csv_path = tmp_path / "manifest.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "label", "split"])
        writer.writeheader()
        writer.writerow({"path": "a.jpg", "label": "A", "split": "train"})
        writer.writerow({"path": "b.jpg", "label": "B", "split": "val"})
        writer.writerow({"path": "c.jpg", "label": "A", "split": "test"})

    assert len(load_manifest(csv_path)) == 3
    assert [r["path"] for r in load_manifest(csv_path, splits="train")] == ["a.jpg"]
    assert [r["path"] for r in load_manifest(csv_path, splits=("train", "val"))] == [
        "a.jpg",
        "b.jpg",
    ]


def test_set_seed_reproducible_for_numpy() -> None:
    """set_seed resets NumPy RNG so repeated draws match."""
    set_seed(42)
    draw_a = np.random.rand(5)
    set_seed(42)
    draw_b = np.random.rand(5)
    assert np.array_equal(draw_a, draw_b)


def test_stratified_subset_preserves_classes_and_size() -> None:
    """stratified_subset caps row count deterministically while keeping classes represented."""
    rows = [{"path": f"a_{i}.jpg", "label": "A", "split": "train"} for i in range(20)] + [
        {"path": f"b_{i}.jpg", "label": "B", "split": "train"} for i in range(10)
    ]
    sub1 = stratified_subset(rows, max_n=9, seed=42)
    sub2 = stratified_subset(rows, max_n=9, seed=42)
    assert len(sub1) == 9
    assert sub1 == sub2
    assert {r["label"] for r in sub1} == {"A", "B"}
