"""Build reproducible leaf-grouped train/val/test split manifests (v2) for PlantVillage."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

EXPECTED_TOTAL_PHOTOS = 54_305
EXPECTED_NUM_CLASSES = 38
SPLIT_FRACS = (0.70, 0.15, 0.15)
CLASS_ALIASES = {"Apple_Frogeye Spot": "Apple___Black_rot"}
MAX_PROXY_LEAKAGE_PCT = 1.0
MIN_TEST_WARNING_THRESHOLD = 10


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Build leaf-grouped PlantVillage manifests (splits_v2) via huggingface_hub."
    )
    parser.add_argument(
        "--out",
        default="manifests",
        help="Output directory for splits_v2.csv and splits_v2_meta.json (default: manifests).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for greedy group splitting (default: 42).",
    )
    parser.add_argument(
        "--proxy-gap",
        type=int,
        default=10,
        help="Max number gap before starting a new proxy group (default: 10).",
    )
    parser.add_argument(
        "--proxy-max",
        type=int,
        default=60,
        help="Max photos per proxy group block (default: 60).",
    )
    parser.add_argument(
        "--dataset",
        default="mohanty/PlantVillage",
        help="Hugging Face dataset repository ID (default: mohanty/PlantVillage).",
    )
    return parser.parse_args(argv)


def _split_crop_disease(class_name: str) -> tuple[str, str]:
    """Split a PlantVillage class name like 'Apple___Black_rot' into (crop, disease)."""
    if "___" in class_name:
        crop, disease = class_name.split("___", 1)
        return crop, disease
    return class_name, ""


def _read_split_lines(
    split_file: Path,
    official_split: str,
    parse_path_fn: Any,
) -> list[dict[str, Any]]:
    """Read and parse all non-empty image paths from a split text file."""
    rows: list[dict[str, Any]] = []
    with split_file.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            class_name, short_name, prefix, number = parse_path_fn(line)
            crop, disease = _split_crop_disease(class_name)
            has_uuid_prefix = "___" in PurePosixPath(line.replace("\\", "/")).stem
            rows.append(
                {
                    "path": line,
                    "label": class_name,
                    "class_name": class_name,
                    "crop": crop,
                    "disease": disease,
                    "short_name": short_name,
                    "prefix": prefix,
                    "number": number,
                    "has_uuid_prefix": has_uuid_prefix,
                    "official_split": official_split,
                    "group_id": None,
                    "group_type": None,
                    "split": None,
                }
            )
    return rows


def _format_class_split_table(
    per_class_splits: dict[str, dict[str, int]],
    per_class_types: dict[str, dict[str, int]],
) -> str:
    """Format a summary table of leafmap/proxy and train/val/test counts per class."""
    classes = sorted(per_class_splits)
    width = max([len("Class"), *(len(c) for c in classes)])
    header = (
        f"{'Class':<{width}}  {'leafmap':>7}  {'proxy':>7}  "
        f"{'train':>7}  {'val':>7}  {'test':>7}  {'total':>7}"
    )
    divider = "-" * len(header)
    lines = [header, divider]

    totals = {"leafmap": 0, "proxy": 0, "train": 0, "val": 0, "test": 0}
    for cls_name in classes:
        lm = per_class_types[cls_name]["leafmap"]
        px = per_class_types[cls_name]["proxy"]
        tr = per_class_splits[cls_name]["train"]
        va = per_class_splits[cls_name]["val"]
        te = per_class_splits[cls_name]["test"]
        tot = tr + va + te
        totals["leafmap"] += lm
        totals["proxy"] += px
        totals["train"] += tr
        totals["val"] += va
        totals["test"] += te
        lines.append(
            f"{cls_name:<{width}}  {lm:>7}  {px:>7}  "
            f"{tr:>7}  {va:>7}  {te:>7}  {tot:>7}"
        )

    grand_total = totals["train"] + totals["val"] + totals["test"]
    lines.append(divider)
    lines.append(
        f"{'TOTAL':<{width}}  {totals['leafmap']:>7}  {totals['proxy']:>7}  "
        f"{totals['train']:>7}  {totals['val']:>7}  {totals['test']:>7}  {grand_total:>7}"
    )
    return "\n".join(lines)


def _compute_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute summary counts, shared official leaves, and per-class tables."""
    per_class_types: dict[str, dict[str, int]] = defaultdict(
        lambda: {"leafmap": 0, "proxy": 0}
    )
    per_class_splits: dict[str, dict[str, int]] = defaultdict(
        lambda: {"train": 0, "val": 0, "test": 0}
    )
    group_type_counts = {"leafmap": 0, "proxy": 0}
    groups_by_type: dict[str, set[str]] = {"leafmap": set(), "proxy": set()}
    split_images = {"train": 0, "val": 0, "test": 0}
    split_groups: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    official_leaf_splits: dict[str, set[str]] = defaultdict(set)
    unnumbered_proxy_count = 0

    for row in rows:
        label = row["label"]
        gtype = row["group_type"]
        gid = row["group_id"]
        split_name = row["split"]

        group_type_counts[gtype] += 1
        groups_by_type[gtype].add(gid)
        per_class_types[label][gtype] += 1

        split_images[split_name] += 1
        split_groups[split_name].add(gid)
        per_class_splits[label][split_name] += 1

        if gtype == "leafmap":
            official_leaf_splits[gid].add(row["official_split"])
        elif row["number"] is None:
            unnumbered_proxy_count += 1

    zero_leafmap_classes = sorted(
        cls_name for cls_name, counts in per_class_types.items() if counts["leafmap"] == 0
    )
    authors_shared_leaves = sum(
        1 for seen in official_leaf_splits.values() if len(seen) > 1
    )

    return {
        "group_type_counts": group_type_counts,
        "unnumbered_proxy_photos": unnumbered_proxy_count,
        "zero_leafmap_classes": zero_leafmap_classes,
        "num_groups": {
            "total": len(groups_by_type["leafmap"] | groups_by_type["proxy"]),
            "leafmap": len(groups_by_type["leafmap"]),
            "proxy": len(groups_by_type["proxy"]),
        },
        "authors_shared_matched_leaves": authors_shared_leaves,
        "splits": {
            s: {"images": split_images[s], "groups": len(split_groups[s])}
            for s in ("train", "val", "test")
        },
        "per_class_group_types": {k: dict(per_class_types[k]) for k in sorted(per_class_types)},
        "per_class_splits": {k: dict(per_class_splits[k]) for k in sorted(per_class_splits)},
    }


def main(argv: list[str] | None = None) -> None:
    """Download split metadata files from Hugging Face Hub and build splits_v2 manifests."""
    args = parse_args(argv)

    src_dir = Path(__file__).resolve().parents[1] / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    import huggingface_hub
    import numpy as np
    from huggingface_hub import HfApi, hf_hub_download

    from leafcheck.leafgroups import (
        assign_leaf_groups,
        assign_proxy_groups,
        estimate_proxy_leakage,
        parse_path,
    )
    from leafcheck.splits import make_group_split, validate_splits

    sha = HfApi().dataset_info(args.dataset).sha
    train_txt = Path(
        hf_hub_download(
            repo_id=args.dataset,
            filename="splits/color_train.txt",
            repo_type="dataset",
            revision=sha,
        )
    )
    test_txt = Path(
        hf_hub_download(
            repo_id=args.dataset,
            filename="splits/color_test.txt",
            repo_type="dataset",
            revision=sha,
        )
    )
    leaf_map_path = Path(
        hf_hub_download(
            repo_id=args.dataset,
            filename="leaf_grouping/leaf-map.json",
            repo_type="dataset",
            revision=sha,
        )
    )

    rows = _read_split_lines(train_txt, "train", parse_path) + _read_split_lines(
        test_txt, "test", parse_path
    )
    classes = sorted({r["label"] for r in rows})
    if len(rows) != EXPECTED_TOTAL_PHOTOS:
        raise RuntimeError(
            f"Expected {EXPECTED_TOTAL_PHOTOS} total photos, found {len(rows)}."
        )
    if len(classes) != EXPECTED_NUM_CLASSES:
        raise RuntimeError(
            f"Expected {EXPECTED_NUM_CLASSES} classes, found {len(classes)}."
        )

    leaf_map = json.loads(leaf_map_path.read_text(encoding="utf-8"))
    leaf_assignments = assign_leaf_groups(rows, leaf_map, class_aliases=CLASS_ALIASES)

    unmatched_indices: list[int] = []
    matched_rows: list[dict[str, Any]] = []
    for idx, (row, (gid, gtype)) in enumerate(zip(rows, leaf_assignments, strict=True)):
        if gid is not None:
            row["group_id"] = gid
            row["group_type"] = gtype
            matched_rows.append(row)
        else:
            unmatched_indices.append(idx)

    unmatched_rows = [rows[idx] for idx in unmatched_indices]
    proxy_assignments = assign_proxy_groups(
        unmatched_rows, gap=args.proxy_gap, max_block=args.proxy_max
    )
    for idx, (gid, gtype) in zip(unmatched_indices, proxy_assignments, strict=True):
        rows[idx]["group_id"] = gid
        rows[idx]["group_type"] = gtype

    missing_group = [r["path"] for r in rows if not r["group_id"] or not r["group_type"]]
    if missing_group:
        raise RuntimeError(
            f"{len(missing_group)} photo(s) have no group; sample: {missing_group[:5]}"
        )

    leakage_pct = estimate_proxy_leakage(
        matched_rows,
        gap=args.proxy_gap,
        max_block=args.proxy_max,
        fracs=SPLIT_FRACS,
        seeds=range(20),
    )
    if leakage_pct > MAX_PROXY_LEAKAGE_PCT:
        raise RuntimeError(
            f"Estimated proxy leakage {leakage_pct:.3f}% exceeds {MAX_PROXY_LEAKAGE_PCT:.1f}%."
        )

    group_ids = [str(r["group_id"]) for r in rows]
    labels = [str(r["label"]) for r in rows]
    assigned_splits = make_group_split(group_ids, labels, fracs=SPLIT_FRACS, seed=args.seed)
    for row, split_name in zip(rows, assigned_splits, strict=True):
        row["split"] = split_name

    validate_splits(group_ids, labels, assigned_splits)

    stats = _compute_stats(rows)
    for cls_name, counts in stats["per_class_splits"].items():
        if counts["test"] < MIN_TEST_WARNING_THRESHOLD:
            print(
                f"WARNING: Class {cls_name!r} has only {counts['test']} test photos "
                f"(< {MIN_TEST_WARNING_THRESHOLD}).",
                file=sys.stderr,
            )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "splits_v2.csv"
    fieldnames = [
        "path",
        "label",
        "crop",
        "disease",
        "group_id",
        "group_type",
        "official_split",
        "split",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in fieldnames})

    meta = {
        "dataset": args.dataset,
        "dataset_commit_sha": sha,
        "parameters": {
            "proxy_gap": args.proxy_gap,
            "proxy_max": args.proxy_max,
            "fracs": list(SPLIT_FRACS),
            "class_aliases": CLASS_ALIASES,
            "leakage_seeds": 20,
        },
        "seed": args.seed,
        "date": datetime.now(UTC).isoformat(),
        "total_photos": len(rows),
        "num_classes": len(classes),
        "estimated_proxy_leakage_pct": round(leakage_pct, 4),
        **stats,
        "library_versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "huggingface_hub": huggingface_hub.__version__,
        },
    }
    meta_path = out_dir / "splits_v2_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(f"Dataset: {args.dataset} @ {sha}")
    print(
        f"Photos: {len(rows)} total | leafmap={stats['group_type_counts']['leafmap']} | "
        f"proxy={stats['group_type_counts']['proxy']} "
        f"(unnumbered={stats['unnumbered_proxy_photos']})"
    )
    print(
        f"Groups: {stats['num_groups']['total']} total | "
        f"leafmap={stats['num_groups']['leafmap']} | proxy={stats['num_groups']['proxy']}"
    )
    print(
        f"Classes with ZERO leafmap photos ({len(stats['zero_leafmap_classes'])}): "
        f"{stats['zero_leafmap_classes']}"
    )
    print(
        f"Authors' train/test shared matched leaves: {stats['authors_shared_matched_leaves']}"
    )
    print(f"Estimated proxy leakage (20 seeds): {leakage_pct:.3f}%")
    no_uuid_by_class = Counter(r["label"] for r in rows if not r["has_uuid_prefix"])
    print(
        f"Photos without '<uuid>___' prefix: {sum(no_uuid_by_class.values())} total | "
        f"top 10 classes: {no_uuid_by_class.most_common(10)}"
    )
    print()
    print(_format_class_split_table(stats["per_class_splits"], stats["per_class_group_types"]))
    print()
    print(f"Wrote {csv_path}")
    print(f"Wrote {meta_path}")


if __name__ == "__main__":
    main()
