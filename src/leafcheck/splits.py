"""Pure group-splitting utilities for LeafCheck datasets."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np


def make_group_split(
    leaf_ids: Sequence[str],
    labels: Sequence[Any],
    val_frac: float = 0.15,
    seed: int = 42,
) -> list[str]:
    """Split rows into 'train' and 'val' grouped by leaf_id per class.

    Args:
        leaf_ids: Sequence of leaf identifiers, one per image/row.
        labels: Sequence of class labels, one per image/row.
        val_frac: Target fraction of unique leaves per class to place in validation (0 < val_frac < 1).
        seed: Random seed passed to ``numpy.random.default_rng``.

    Returns:
        A list of ``"train"`` or ``"val"`` strings matching the input order.
    """
    if len(leaf_ids) != len(labels):
        raise ValueError(
            f"leaf_ids and labels must have the same length (got {len(leaf_ids)} and {len(labels)})."
        )
    if not leaf_ids:
        raise ValueError("Cannot split an empty dataset.")
    if not (0.0 < val_frac < 1.0):
        raise ValueError(f"val_frac must be strictly between 0 and 1 (got {val_frac}).")

    leaf_to_label: dict[str, Any] = {}
    class_leaves: dict[Any, set[str]] = defaultdict(set)

    for leaf_id, label in zip(leaf_ids, labels, strict=True):
        existing_label = leaf_to_label.get(leaf_id)
        if existing_label is not None and existing_label != label:
            raise ValueError(
                f"leaf_id {leaf_id!r} appears under multiple labels "
                f"({existing_label!r} and {label!r})."
            )
        leaf_to_label[leaf_id] = label
        class_leaves[label].add(leaf_id)

    rng = np.random.default_rng(seed)
    val_leaves: set[str] = set()

    for label in sorted(class_leaves, key=str):
        leaves = sorted(class_leaves[label])
        n_leaves = len(leaves)
        if n_leaves < 2:
            raise ValueError(
                f"Class {label!r} has only {n_leaves} unique leaf; at least 2 are required "
                "to populate both train and val splits."
            )

        n_val = max(1, min(n_leaves - 1, round(n_leaves * val_frac)))
        chosen_indices = rng.choice(n_leaves, size=n_val, replace=False)
        for idx in chosen_indices:
            val_leaves.add(leaves[int(idx)])

    return ["val" if leaf_id in val_leaves else "train" for leaf_id in leaf_ids]


def validate_splits(
    leaf_ids: Sequence[str],
    labels: Sequence[Any],
    splits: Sequence[str],
    expected_train_val_count: int,
    expected_test_count: int,
) -> None:
    """Assert split integrity across train, val, and test.

    Checks that:
    - Every split name is one of ``"train"``, ``"val"``, or ``"test"``.
    - No ``leaf_id`` appears in more than one split.
    - Every class appears in all three splits.
    - Row counts add up to the expected official train and test totals.
    """
    if not (len(leaf_ids) == len(labels) == len(splits)):
        raise AssertionError(
            "Input lengths do not match: "
            f"leaf_ids={len(leaf_ids)}, labels={len(labels)}, splits={len(splits)}."
        )

    valid_splits = {"train", "val", "test"}
    leaf_splits: dict[str, set[str]] = defaultdict(set)
    class_splits: dict[Any, set[str]] = defaultdict(set)
    split_counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}

    for leaf_id, label, split_name in zip(leaf_ids, labels, splits, strict=True):
        if split_name not in valid_splits:
            raise AssertionError(f"Unexpected split name: {split_name!r}.")
        split_counts[split_name] += 1
        leaf_splits[leaf_id].add(split_name)
        class_splits[label].add(split_name)

    leaked_leaves = {
        leaf_id: sorted(seen) for leaf_id, seen in leaf_splits.items() if len(seen) > 1
    }
    if leaked_leaves:
        sample = list(leaked_leaves.items())[:5]
        raise AssertionError(
            f"Found {len(leaked_leaves)} leaf_id(s) appearing in multiple splits; sample: {sample}"
        )

    missing_classes = {
        label: sorted(valid_splits - seen)
        for label, seen in class_splits.items()
        if seen != valid_splits
    }
    if missing_classes:
        sample = list(missing_classes.items())[:5]
        raise AssertionError(
            f"Some classes are missing from one or more splits; sample: {sample}"
        )

    actual_train_val = split_counts["train"] + split_counts["val"]
    if actual_train_val != expected_train_val_count:
        raise AssertionError(
            f"train + val row count mismatch: got {actual_train_val}, "
            f"expected {expected_train_val_count}."
        )
    if split_counts["test"] != expected_test_count:
        raise AssertionError(
            f"test row count mismatch: got {split_counts['test']}, "
            f"expected {expected_test_count}."
        )
    total_rows = split_counts["train"] + split_counts["val"] + split_counts["test"]
    if total_rows != len(splits):
        raise AssertionError(f"Total row count mismatch: got {total_rows}, expected {len(splits)}.")
