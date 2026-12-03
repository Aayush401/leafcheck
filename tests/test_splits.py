"""Unit tests for leafcheck.splits."""

from __future__ import annotations

from collections import defaultdict

import pytest

from leafcheck.splits import make_group_split, validate_splits


def _build_fake_dataset(
    n_classes: int = 3,
    leaves_per_class: int = 20,
    images_per_leaf: int = 3,
) -> tuple[list[str], list[str]]:
    """Create deterministic fake (leaf_ids, labels) with multiple images per leaf."""
    leaf_ids: list[str] = []
    labels: list[str] = []
    for cls_idx in range(n_classes):
        label = f"Class_{cls_idx}"
        for leaf_idx in range(leaves_per_class):
            leaf_id = f"{label}_leaf_{leaf_idx:02d}"
            for _ in range(images_per_leaf):
                leaf_ids.append(leaf_id)
                labels.append(label)
    return leaf_ids, labels


def test_no_leaf_overlap() -> None:
    """Every leaf_id must belong exclusively to either train or val."""
    leaf_ids, labels = _build_fake_dataset(n_classes=3, leaves_per_class=20, images_per_leaf=3)
    splits = make_group_split(leaf_ids, labels, val_frac=0.15, seed=42)

    leaf_splits: dict[str, set[str]] = defaultdict(set)
    for leaf_id, split in zip(leaf_ids, splits, strict=True):
        leaf_splits[leaf_id].add(split)

    assert all(len(seen) == 1 for seen in leaf_splits.values())
    train_leaves = {lid for lid, seen in leaf_splits.items() if seen == {"train"}}
    val_leaves = {lid for lid, seen in leaf_splits.items() if seen == {"val"}}
    assert train_leaves.isdisjoint(val_leaves)
    assert len(train_leaves) + len(val_leaves) == 60


def test_every_class_has_at_least_one_val_leaf() -> None:
    """Even small classes must receive at least 1 leaf in validation and 1 in train."""
    leaf_ids, labels = _build_fake_dataset(n_classes=4, leaves_per_class=3, images_per_leaf=2)
    splits = make_group_split(leaf_ids, labels, val_frac=0.15, seed=42)

    val_leaves_by_class: dict[str, set[str]] = defaultdict(set)
    train_leaves_by_class: dict[str, set[str]] = defaultdict(set)
    for leaf_id, label, split in zip(leaf_ids, labels, splits, strict=True):
        if split == "val":
            val_leaves_by_class[label].add(leaf_id)
        else:
            train_leaves_by_class[label].add(leaf_id)

    for label in set(labels):
        assert len(val_leaves_by_class[label]) >= 1
        assert len(train_leaves_by_class[label]) >= 1


def test_same_seed_gives_same_result() -> None:
    """Calling make_group_split with the same seed must be deterministic."""
    leaf_ids, labels = _build_fake_dataset(n_classes=3, leaves_per_class=20, images_per_leaf=2)
    splits_a = make_group_split(leaf_ids, labels, val_frac=0.15, seed=42)
    splits_b = make_group_split(leaf_ids, labels, val_frac=0.15, seed=42)
    assert splits_a == splits_b


def test_different_seed_gives_different_result() -> None:
    """Different seeds should produce different validation leaf selections."""
    leaf_ids, labels = _build_fake_dataset(n_classes=3, leaves_per_class=20, images_per_leaf=2)
    splits_a = make_group_split(leaf_ids, labels, val_frac=0.15, seed=42)
    splits_b = make_group_split(leaf_ids, labels, val_frac=0.15, seed=99)
    assert splits_a != splits_b


def test_val_frac_roughly_respected() -> None:
    """The fraction of validation leaves should closely match val_frac."""
    leaf_ids, labels = _build_fake_dataset(n_classes=3, leaves_per_class=40, images_per_leaf=2)
    target_frac = 0.15
    splits = make_group_split(leaf_ids, labels, val_frac=target_frac, seed=42)

    val_leaves = {lid for lid, s in zip(leaf_ids, splits, strict=True) if s == "val"}
    all_leaves = set(leaf_ids)
    actual_frac = len(val_leaves) / len(all_leaves)
    assert actual_frac == pytest.approx(target_frac, abs=0.05)


def test_validate_splits_catches_leakage() -> None:
    """validate_splits should fail loudly if a leaf leaks across splits."""
    leaf_ids = ["leaf_1", "leaf_1", "leaf_2", "leaf_3"]
    labels = ["A", "A", "A", "A"]
    splits = ["train", "val", "train", "test"]

    with pytest.raises(AssertionError, match="multiple splits"):
        validate_splits(
            leaf_ids=leaf_ids,
            labels=labels,
            splits=splits,
            expected_train_val_count=3,
            expected_test_count=1,
        )
