"""Pure standard-library helpers for PlantVillage leaf-group assignment and leakage checks."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import PurePosixPath
from typing import Any

_TRAILING_NUMBER_RE = re.compile(r"^(.+?)\s+(\d+)$")


def parse_path(path: str) -> tuple[str, str, str, int | None]:
    """Parse a PlantVillage split line into (class_name, short_name, prefix, number).

    Expected format: ``raw/color/<Class>/<uuid>___<Name> <number>.JPG`` or
    ``raw/color/<Class>/<Name> <number>.JPG``.
    """
    normalized = path.strip().replace("\\", "/")
    parts = [p for p in normalized.split("/") if p]
    if len(parts) != 4 or parts[0] != "raw" or parts[1] != "color":
        raise ValueError(
            f"Expected path of the form 'raw/color/<Class>/<file>', got {path!r}."
        )

    class_name = parts[2]
    stem = PurePosixPath(parts[3]).stem
    if "___" in stem:
        _, short_name = stem.split("___", 1)
    else:
        short_name = stem

    match = _TRAILING_NUMBER_RE.match(short_name.strip())
    if match:
        prefix = match.group(1).strip().lower()
        number: int | None = int(match.group(2))
    else:
        prefix = short_name.strip().lower()
        number = None

    return class_name, short_name, prefix, number


def assign_leaf_groups(
    rows: Sequence[Mapping[str, Any]],
    leaf_map: Mapping[str, Sequence[str]],
    class_aliases: Mapping[str, str] | None = None,
) -> list[tuple[str | None, str | None]]:
    """Assign verified leaf-map groups to rows.

    Returns a list of ``("leaf:<mapclass>:::<leaf number>", "leafmap")`` tuples, or
    ``(None, None)`` when a row's lowercased ``short_name`` is absent from ``leaf_map``.
    Raises ``ValueError`` if a key exists in ``leaf_map`` but has zero or multiple entries
    matching the row's class (after applying ``class_aliases``).
    """
    aliases = dict(class_aliases or {})
    normalized_map: dict[str, Sequence[str]] = {}
    for key, entries in leaf_map.items():
        lower_key = key.lower()
        if lower_key in normalized_map and normalized_map[lower_key] != entries:
            raise ValueError(f"Conflicting case-insensitive keys in leaf_map for {lower_key!r}.")
        normalized_map[lower_key] = entries

    assignments: list[tuple[str | None, str | None]] = []
    for row in rows:
        short_name = str(row["short_name"])
        row_class = str(row.get("class_name") or row["label"])
        short_key = short_name.lower()

        entries = normalized_map.get(short_key)
        if entries is None:
            assignments.append((None, None))
            continue

        matches: list[str] = []
        for entry in entries:
            if ":::" not in entry:
                raise ValueError(
                    f"Invalid leaf_map entry {entry!r} for key {short_key!r}; expected ':::'."
                )
            map_class, _ = entry.split(":::", 1)
            resolved_class = aliases.get(map_class, map_class)
            if resolved_class == row_class:
                matches.append(entry)

        if not matches:
            raise ValueError(
                f"leaf_map key {short_key!r} exists for class(es) {list(entries)!r}, "
                f"none of which match photo class {row_class!r} (aliases={aliases!r})."
            )
        if len(matches) > 1:
            raise ValueError(
                f"leaf_map key {short_key!r} has multiple entries matching class {row_class!r}: "
                f"{matches!r}."
            )

        assignments.append((f"leaf:{matches[0]}", "leafmap"))

    return assignments


def assign_proxy_groups(
    rows: Sequence[Mapping[str, Any]],
    gap: int = 20,
    max_block: int = 250,
    class_max_block_override: Mapping[str, int] | None = None,
) -> list[tuple[str, str]]:
    """Assign proximity-based proxy groups to rows without a leaf-map entry.

    Rows with a parsable integer ``number`` are sorted by ``(class, prefix, number)`` and
    cut into a new block whenever ``class``/``prefix`` changes, ``number - prev > gap``, or
    the current block reaches ``effective_max_block`` (from ``class_max_block_override``
    if present for that class, otherwise ``max_block``). Rows with ``number is None``
    each get a unique singleton proxy group.
    """
    if gap < 0:
        raise ValueError(f"gap must be >= 0 (got {gap}).")
    if max_block < 1:
        raise ValueError(f"max_block must be >= 1 (got {max_block}).")

    overrides = dict(class_max_block_override or {})
    for cls_name, cap in overrides.items():
        if cap < 1:
            raise ValueError(f"Override max_block for {cls_name!r} must be >= 1 (got {cap}).")

    numbered: list[tuple[int, str, str, int]] = []
    unnumbered: list[tuple[int, str, str]] = []

    for idx, row in enumerate(rows):
        row_class = str(row.get("class_name") or row["label"])
        prefix = str(row["prefix"])
        number = row["number"]
        if number is None:
            unnumbered.append((idx, row_class, prefix))
        else:
            numbered.append((idx, row_class, prefix, int(number)))

    numbered.sort(key=lambda item: (item[1], item[2], item[3], item[0]))

    results: list[tuple[str, str] | None] = [None] * len(rows)

    prev_key: tuple[str, str] | None = None
    prev_num = 0
    block_count = 0
    k = 0

    for idx, row_class, prefix, num in numbered:
        key = (row_class, prefix)
        effective_max = overrides.get(row_class, max_block)
        if key != prev_key:
            k = 0
            block_count = 0
        elif (num - prev_num) > gap or block_count >= effective_max:
            k += 1
            block_count = 0

        results[idx] = (f"proxy:{row_class}:{prefix}:{k}", "proxy")
        block_count += 1
        prev_key = key
        prev_num = num

    unnumbered_counts: dict[tuple[str, str], int] = defaultdict(int)
    for idx, row_class, prefix in unnumbered:
        key = (row_class, prefix)
        u_idx = unnumbered_counts[key]
        unnumbered_counts[key] += 1
        results[idx] = (f"proxy:{row_class}:{prefix}:unnumbered_{u_idx}", "proxy")

    return [item for item in results if item is not None]


def estimate_proxy_leakage(
    matched_rows: Sequence[Mapping[str, Any]],
    gap: int = 20,
    max_block: int = 250,
    fracs: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seeds: Sequence[int] | int = 20,
    split_fn: Callable[..., list[str]] | None = None,
) -> float:
    """Estimate % of matched photos whose true leaf leaks across splits under proxy grouping."""
    if not matched_rows:
        raise ValueError("matched_rows must not be empty.")

    if split_fn is None:
        from leafcheck.splits import make_group_split

        split_fn = make_group_split

    proxy_assignments = assign_proxy_groups(matched_rows, gap=gap, max_block=max_block)
    proxy_group_ids = [gid for gid, _ in proxy_assignments]
    labels = [str(row.get("label") or row["class_name"]) for row in matched_rows]
    true_leaves = [str(row["group_id"]) for row in matched_rows]

    seed_list = list(range(seeds)) if isinstance(seeds, int) else list(seeds)
    if not seed_list:
        raise ValueError("seeds must not be empty.")

    total_photos = len(matched_rows)
    leakage_pcts: list[float] = []

    for seed in seed_list:
        assigned_splits = split_fn(proxy_group_ids, labels, fracs=fracs, seed=seed)
        leaf_splits: dict[str, set[str]] = defaultdict(set)
        for true_leaf, split_name in zip(true_leaves, assigned_splits, strict=True):
            leaf_splits[true_leaf].add(split_name)

        leaked_leaves = {leaf for leaf, seen in leaf_splits.items() if len(seen) > 1}
        leaked_photos = sum(1 for true_leaf in true_leaves if true_leaf in leaked_leaves)
        leakage_pcts.append(100.0 * leaked_photos / total_photos)

    return sum(leakage_pcts) / len(leakage_pcts)


def compute_leakage_metrics(
    matched_leakage_pct: float,
    num_proxy_photos: int,
    total_photos: int,
) -> dict[str, float]:
    """Scale matched-photo leakage % to estimated leaked photos across the full dataset."""
    if total_photos <= 0:
        raise ValueError(f"total_photos must be > 0 (got {total_photos}).")
    if num_proxy_photos < 0:
        raise ValueError(f"num_proxy_photos must be >= 0 (got {num_proxy_photos}).")

    rate = matched_leakage_pct / 100.0
    est_leaked_photos = rate * num_proxy_photos
    est_leaked_pct_all = 100.0 * est_leaked_photos / total_photos
    return {
        "matched_leakage_rate": rate,
        "matched_leakage_pct": matched_leakage_pct,
        "est_leaked_photos": est_leaked_photos,
        "est_leaked_pct_all": est_leaked_pct_all,
    }


def check_leakage_guardrail(est_leaked_pct_all: float, max_pct_all: float = 0.5) -> None:
    """Raise RuntimeError if estimated dataset-wide proxy leakage exceeds max_pct_all."""
    if est_leaked_pct_all > max_pct_all:
        raise RuntimeError(
            f"Estimated proxy leakage across all photos is {est_leaked_pct_all:.4f}%, "
            f"exceeding the {max_pct_all:.2f}% limit."
        )


def compute_two_part_leakage(
    rate_default: float,
    rate_override: float,
    num_proxy_default: int,
    num_proxy_override: int,
    total_photos: int,
) -> dict[str, float]:
    """Compute headline (default-cap), override-cap, and all-in leakage estimates."""
    if total_photos <= 0:
        raise ValueError(f"total_photos must be > 0 (got {total_photos}).")
    if num_proxy_default < 0 or num_proxy_override < 0:
        raise ValueError("Proxy photo counts must be >= 0.")

    est_leaked_headline = rate_default * num_proxy_default
    est_leaked_override = rate_override * num_proxy_override
    est_leaked_all_in = est_leaked_headline + est_leaked_override

    return {
        "rate_default": rate_default,
        "rate_override": rate_override,
        "num_proxy_default": float(num_proxy_default),
        "num_proxy_override": float(num_proxy_override),
        "est_leaked_headline": est_leaked_headline,
        "est_leaked_override": est_leaked_override,
        "est_leaked_all_in": est_leaked_all_in,
        "est_leaked_headline_pct": 100.0 * est_leaked_headline / total_photos,
        "est_leaked_override_pct": 100.0 * est_leaked_override / total_photos,
        "est_leaked_all_in_pct": 100.0 * est_leaked_all_in / total_photos,
    }


def check_headline_leakage_guardrail(
    est_leaked_headline_pct: float,
    max_pct: float = 0.5,
) -> None:
    """Stop with RuntimeError if the headline leakage percent exceeds max_pct."""
    if est_leaked_headline_pct > max_pct:
        raise RuntimeError(
            f"Headline proxy leakage is {est_leaked_headline_pct:.4f}% of all photos, "
            f"exceeding the {max_pct:.2f}% limit."
        )
