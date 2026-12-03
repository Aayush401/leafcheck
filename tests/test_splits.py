"""Unit tests for leafcheck.splits."""

from __future__ import annotations

from collections import defaultdict

import pytest

from leafcheck.splits import (
    SPLIT_NAMES,
    compute_class_confidence,
    make_group_split,
    validate_splits,
)


def _build_fake_dataset(
    n_classes: int = 3,
    groups_per_class: int = 20,
    images_per_group: int = 3,
) -> tuple[list[str], list[str]]:
    """Create deterministic fake (group_ids, labels) with multiple images per group."""
    group_ids: list[str] = []
    labels: list[str] = []
    for cls_idx in range(n_classes):
        label = f"Class_{cls_idx}"
        for grp_idx in range(groups_per_class):
            gid = f"leaf:{label}:::{grp_idx}"
            for _ in range(images_per_group):
                group_ids.append(gid)
                labels.append(label)
    return group_ids, labels


def test_no_group_spread_across_splits() -> None:
    """Every group_id must belong exclusively to a single split."""
    group_ids, labels = _build_fake_dataset(n_classes=3, groups_per_class=20, images_per_group=4)
    splits = make_group_split(group_ids, labels, fracs=(0.70, 0.15, 0.15), seed=42)

    group_splits: dict[str, set[str]] = defaultdict(set)
    for gid, split_name in zip(group_ids, splits, strict=True):
        group_splits[gid].add(split_name)

    assert all(len(seen) == 1 for seen in group_splits.values())
    assert len(group_splits) == 60
    assert set(splits) <= set(SPLIT_NAMES)


def test_every_class_appears_in_all_splits() -> None:
    """Every class with >= 3 groups must appear in train, val, and test."""
    # Include an imbalanced class with 3 groups where two groups are tiny and one is huge.
    group_ids = [
        "g_small_0",
        "g_small_1",
        "g_small_2",
        "g_small_2",
        "g_small_2",
        "g_small_2",
        "g_small_2",
    ]
    labels = ["SmallClass"] * len(group_ids)

    extra_gids, extra_labels = _build_fake_dataset(
        n_classes=2, groups_per_class=10, images_per_group=2
    )
    group_ids.extend(extra_gids)
    labels.extend(extra_labels)

    splits = make_group_split(group_ids, labels, fracs=(0.70, 0.15, 0.15), seed=42)

    class_splits: dict[str, set[str]] = defaultdict(set)
    for label, split_name in zip(labels, splits, strict=True):
        class_splits[label].add(split_name)

    for label in set(labels):
        assert class_splits[label] == {"train", "val", "test"}


def test_same_seed_gives_same_result() -> None:
    """Calling make_group_split with the same seed must be deterministic."""
    group_ids, labels = _build_fake_dataset(n_classes=3, groups_per_class=20, images_per_group=2)
    splits_a = make_group_split(group_ids, labels, fracs=(0.70, 0.15, 0.15), seed=42)
    splits_b = make_group_split(group_ids, labels, fracs=(0.70, 0.15, 0.15), seed=42)
    assert splits_a == splits_b


def test_different_seed_gives_different_result() -> None:
    """Different seeds must produce different group assignments."""
    group_ids, labels = _build_fake_dataset(n_classes=3, groups_per_class=20, images_per_group=2)
    splits_a = make_group_split(group_ids, labels, fracs=(0.70, 0.15, 0.15), seed=42)
    splits_b = make_group_split(group_ids, labels, fracs=(0.70, 0.15, 0.15), seed=99)
    assert splits_a != splits_b


def test_split_fractions_roughly_respected() -> None:
    """Image proportions across train/val/test should closely match (0.70, 0.15, 0.15)."""
    group_ids, labels = _build_fake_dataset(n_classes=3, groups_per_class=40, images_per_group=3)
    splits = make_group_split(group_ids, labels, fracs=(0.70, 0.15, 0.15), seed=42)

    n = len(splits)
    assert splits.count("train") / n == pytest.approx(0.70, abs=0.04)
    assert splits.count("val") / n == pytest.approx(0.15, abs=0.04)
    assert splits.count("test") / n == pytest.approx(0.15, abs=0.04)


def test_validate_splits_catches_leakage() -> None:
    """validate_splits should fail loudly if a group leaks across splits."""
    group_ids = ["g1", "g1", "g2", "g3"]
    labels = ["A", "A", "A", "A"]
    splits = ["train", "val", "train", "test"]

    with pytest.raises(AssertionError, match="more than one split"):
        validate_splits(group_ids=group_ids, labels=labels, splits=splits)


def test_class_with_fewer_than_three_groups_goes_to_train_only() -> None:
    """Classes with < 3 groups must go entirely to train and pass validate_splits."""
    group_ids = [
        "tiny1_g0",
        "tiny1_g0",
        "tiny2_g0",
        "tiny2_g1",
        "ok_g0",
        "ok_g1",
        "ok_g2",
        "ok_g3",
        "ok_g4",
        "ok_g5",
    ]
    labels = [
        "Tiny1",
        "Tiny1",
        "Tiny2",
        "Tiny2",
        "Normal",
        "Normal",
        "Normal",
        "Normal",
        "Normal",
        "Normal",
    ]

    splits = make_group_split(group_ids, labels, fracs=(0.70, 0.15, 0.15), seed=42)
    assert [s for lbl, s in zip(labels, splits, strict=True) if lbl == "Tiny1"] == [
        "train",
        "train",
    ]
    assert [s for lbl, s in zip(labels, splits, strict=True) if lbl == "Tiny2"] == [
        "train",
        "train",
    ]
    assert {s for lbl, s in zip(labels, splits, strict=True) if lbl == "Normal"} == {
        "train",
        "val",
        "test",
    }
    validate_splits(group_ids=group_ids, labels=labels, splits=splits)


def test_validate_splits_rejects_small_class_outside_train() -> None:
    """validate_splits fails if a < 3-group class is placed into val or test."""
    with pytest.raises(AssertionError, match="train only"):
        validate_splits(
            group_ids=["g0", "g1"],
            labels=["Tiny", "Tiny"],
            splits=["train", "val"],
        )


def test_class_confidence_low_below_ten_groups() -> None:
    """Classes with fewer than 10 groups get 'low' confidence; >= 10 get 'normal'."""
    group_ids = [f"low_g{i}" for i in range(9)] + [f"norm_g{i}" for i in range(10)]
    labels = ["LowClass"] * 9 + ["NormalClass"] * 10
    confidence = compute_class_confidence(group_ids, labels, min_groups=10)
    assert confidence == {"LowClass": "low", "NormalClass": "normal"}
