"""Pure group-splitting utilities for LeafCheck datasets."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np

SPLIT_NAMES = ("train", "val", "test")


def make_group_split(
    group_ids: Sequence[str],
    labels: Sequence[Any],
    fracs: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> list[str]:
    """Split rows into 'train', 'val', and 'test' by whole groups per class.

    For each class, unique groups are shuffled with ``numpy.random.default_rng(seed)`` and
    assigned greedily to the split with the largest remaining image-count deficit. Whenever
    a class has 3 or more groups, each split is guaranteed at least 1 group.
    """
    if len(group_ids) != len(labels):
        raise ValueError(
            f"group_ids and labels must have the same length (got {len(group_ids)} and "
            f"{len(labels)})."
        )
    if not group_ids:
        raise ValueError("Cannot split an empty dataset.")
    if len(fracs) != 3 or any(f <= 0.0 for f in fracs) or abs(sum(fracs) - 1.0) > 1e-6:
        raise ValueError(f"fracs must be 3 positive numbers summing to 1.0 (got {fracs}).")

    group_to_label: dict[str, Any] = {}
    class_group_sizes: dict[Any, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for group_id, label in zip(group_ids, labels, strict=True):
        if not group_id:
            raise ValueError("Every row must have a non-empty group_id.")
        existing_label = group_to_label.get(group_id)
        if existing_label is not None and existing_label != label:
            raise ValueError(
                f"group_id {group_id!r} appears under multiple labels "
                f"({existing_label!r} and {label!r})."
            )
        group_to_label[group_id] = label
        class_group_sizes[label][group_id] += 1

    rng = np.random.default_rng(seed)
    group_to_split: dict[str, str] = {}

    for label in sorted(class_group_sizes, key=str):
        sizes_map = class_group_sizes[label]
        groups = sorted(sizes_map)
        n_groups = len(groups)

        if n_groups < 3:
            for gid in groups:
                group_to_split[gid] = "train"
            continue

        perm = rng.permutation(n_groups)
        shuffled_groups = [groups[int(i)] for i in perm]

        total_images = sum(sizes_map.values())
        deficits = [total_images * f for f in fracs]
        group_counts = [0, 0, 0]

        for pos, gid in enumerate(shuffled_groups):
            remaining_groups = n_groups - pos
            empty_indices = [i for i, c in enumerate(group_counts) if c == 0]

            # Reserve final slots for any empty split when the class has >= 3 groups.
            if n_groups >= 3 and empty_indices and remaining_groups <= len(empty_indices):
                candidates = empty_indices
            else:
                candidates = [0, 1, 2]

            best_idx = max(
                candidates,
                key=lambda i: (round(deficits[i], 12), -group_counts[i], -i),
            )
            group_to_split[gid] = SPLIT_NAMES[best_idx]
            deficits[best_idx] -= sizes_map[gid]
            group_counts[best_idx] += 1

    return [group_to_split[gid] for gid in group_ids]


def validate_splits(
    group_ids: Sequence[str | None],
    labels: Sequence[Any],
    splits: Sequence[str],
) -> None:
    """Assert split integrity across train, val, and test."""
    if not (len(group_ids) == len(labels) == len(splits)):
        raise AssertionError(
            "Input lengths do not match: "
            f"group_ids={len(group_ids)}, labels={len(labels)}, splits={len(splits)}."
        )

    valid_splits = set(SPLIT_NAMES)
    group_splits: dict[str, set[str]] = defaultdict(set)
    class_splits: dict[Any, set[str]] = defaultdict(set)
    class_groups: dict[Any, set[str]] = defaultdict(set)

    for idx, (group_id, label, split_name) in enumerate(
        zip(group_ids, labels, splits, strict=True)
    ):
        if not group_id:
            raise AssertionError(f"Row {idx} has no group_id.")
        if split_name not in valid_splits:
            raise AssertionError(f"Unexpected split name: {split_name!r}.")
        group_splits[group_id].add(split_name)
        class_splits[label].add(split_name)
        class_groups[label].add(group_id)

    leaked_groups = {
        gid: sorted(seen) for gid, seen in group_splits.items() if len(seen) > 1
    }
    if leaked_groups:
        sample = list(leaked_groups.items())[:5]
        raise AssertionError(
            f"Found {len(leaked_groups)} group_id(s) in more than one split; sample: {sample}"
        )

    missing_classes = {
        label: sorted(valid_splits - seen)
        for label, seen in class_splits.items()
        if len(class_groups[label]) >= 3 and seen != valid_splits
    }
    if missing_classes:
        sample = list(missing_classes.items())[:5]
        raise AssertionError(
            f"Some classes are missing from one or more splits; sample: {sample}"
        )

    bad_small_classes = {
        label: sorted(seen)
        for label, seen in class_splits.items()
        if len(class_groups[label]) < 3 and seen != {"train"}
    }
    if bad_small_classes:
        sample = list(bad_small_classes.items())[:5]
        raise AssertionError(
            f"Classes with < 3 groups must go to train only; sample: {sample}"
        )


def compute_class_confidence(
    group_ids: Sequence[str],
    labels: Sequence[Any],
    min_groups: int = 10,
) -> dict[Any, str]:
    """Return 'low' for classes with fewer than min_groups unique groups, else 'normal'."""
    if len(group_ids) != len(labels):
        raise ValueError(
            f"group_ids and labels must have the same length (got {len(group_ids)} and "
            f"{len(labels)})."
        )
    class_groups: dict[Any, set[str]] = defaultdict(set)
    for gid, label in zip(group_ids, labels, strict=True):
        class_groups[label].add(gid)

    return {
        label: ("low" if len(groups) < min_groups else "normal")
        for label, groups in class_groups.items()
    }
