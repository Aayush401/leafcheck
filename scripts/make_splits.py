"""Build reproducible train/val/test split manifests for PlantVillage."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

METADATA_COLUMNS = ("label", "crop", "disease", "leaf_id")
SPLIT_NAMES = ("train", "val", "test")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Create group-aware train/val/test split manifests for PlantVillage."
    )
    parser.add_argument(
        "--out",
        default="manifests",
        help="Output directory for splits_v1.csv and splits_v1_meta.json (default: manifests).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for validation leaf sampling (default: 42).",
    )
    parser.add_argument(
        "--val-frac",
        type=float,
        default=0.15,
        help="Fraction of official train leaves per class assigned to val (default: 0.15).",
    )
    parser.add_argument(
        "--dataset",
        default="mohanty/PlantVillage",
        help="Hugging Face dataset identifier (default: mohanty/PlantVillage).",
    )
    parser.add_argument(
        "--config",
        default="color",
        help="Hugging Face dataset configuration name (default: color).",
    )
    return parser.parse_args(argv)


def _extract_metadata_rows(ds_split: Any, official_split: str) -> list[dict[str, Any]]:
    """Extract only metadata columns from a dataset split without decoding images."""
    missing = [col for col in METADATA_COLUMNS if col not in ds_split.column_names]
    if missing:
        raise ValueError(
            f"Official split {official_split!r} is missing required columns: {missing}. "
            f"Available columns: {ds_split.column_names}"
        )

    # Selecting only metadata columns drops the image column before any row access/decoding.
    meta_ds = ds_split.select_columns(list(METADATA_COLUMNS))
    columns_as_str: dict[str, list[str]] = {}
    for col in METADATA_COLUMNS:
        feature = meta_ds.features.get(col)
        raw_values = meta_ds[col]
        if hasattr(feature, "int2str"):
            columns_as_str[col] = [feature.int2str(int(v)) for v in raw_values]
        else:
            columns_as_str[col] = [str(v) for v in raw_values]

    n_rows = len(meta_ds)
    return [
        {
            "row_index": idx,
            "official_split": official_split,
            "label": columns_as_str["label"][idx],
            "crop": columns_as_str["crop"][idx],
            "disease": columns_as_str["disease"][idx],
            "leaf_id": columns_as_str["leaf_id"][idx],
        }
        for idx in range(n_rows)
    ]


def _format_class_split_table(rows: list[dict[str, Any]]) -> str:
    """Build a readable table showing image counts per class and split."""
    counts: dict[str, dict[str, int]] = defaultdict(lambda: {"train": 0, "val": 0, "test": 0})
    for row in rows:
        counts[row["label"]][row["split"]] += 1

    classes = sorted(counts)
    class_width = max([len("Class"), *(len(c) for c in classes)])
    header = (
        f"{'Class':<{class_width}}  {'train':>7}  {'val':>7}  {'test':>7}  {'total':>7}"
    )
    divider = "-" * len(header)
    lines = [header, divider]

    totals = {"train": 0, "val": 0, "test": 0}
    for label in classes:
        c_train = counts[label]["train"]
        c_val = counts[label]["val"]
        c_test = counts[label]["test"]
        c_total = c_train + c_val + c_test
        totals["train"] += c_train
        totals["val"] += c_val
        totals["test"] += c_test
        lines.append(
            f"{label:<{class_width}}  {c_train:>7}  {c_val:>7}  {c_test:>7}  {c_total:>7}"
        )

    grand_total = totals["train"] + totals["val"] + totals["test"]
    lines.append(divider)
    lines.append(
        f"{'TOTAL':<{class_width}}  {totals['train']:>7}  {totals['val']:>7}  "
        f"{totals['test']:>7}  {grand_total:>7}"
    )
    return "\n".join(lines)


def _summarize_splits(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Compute image, unique leaf, and unique class counts per split and overall."""
    summary: dict[str, dict[str, int]] = {}
    for split_name in SPLIT_NAMES:
        split_rows = [r for r in rows if r["split"] == split_name]
        summary[split_name] = {
            "images": len(split_rows),
            "leaves": len({r["leaf_id"] for r in split_rows}),
            "classes": len({r["label"] for r in split_rows}),
        }
    summary["total"] = {
        "images": len(rows),
        "leaves": len({r["leaf_id"] for r in rows}),
        "classes": len({r["label"] for r in rows}),
    }
    return summary


def main(argv: list[str] | None = None) -> None:
    """Load PlantVillage metadata, build grouped splits, validate, and write manifests."""
    args = parse_args(argv)

    src_dir = Path(__file__).resolve().parents[1] / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    import datasets
    import huggingface_hub
    import numpy as np
    from datasets import load_dataset
    from huggingface_hub import HfApi

    from leafcheck.splits import make_group_split, validate_splits

    revision_used: str | None = None
    try:
        dataset_dict = load_dataset(args.dataset, args.config)
    except Exception as exc:
        msg = str(exc).lower()
        if "dataset scripts are no longer supported" in msg or "trust_remote_code" in msg:
            print(
                "Dataset script loading is not supported by this version of `datasets`; "
                "retrying with revision='refs/convert/parquet'.",
                file=sys.stderr,
            )
            revision_used = "refs/convert/parquet"
            dataset_dict = load_dataset(args.dataset, args.config, revision=revision_used)
        else:
            raise

    for required_split in ("train", "test"):
        if required_split not in dataset_dict:
            raise ValueError(
                f"Expected official split {required_split!r} in dataset {args.dataset!r}, "
                f"found {list(dataset_dict.keys())}."
            )

    train_rows = _extract_metadata_rows(dataset_dict["train"], official_split="train")
    test_rows = _extract_metadata_rows(dataset_dict["test"], official_split="test")

    train_splits = make_group_split(
        leaf_ids=[r["leaf_id"] for r in train_rows],
        labels=[r["label"] for r in train_rows],
        val_frac=args.val_frac,
        seed=args.seed,
    )
    for row, split_name in zip(train_rows, train_splits, strict=True):
        row["split"] = split_name
    for row in test_rows:
        row["split"] = "test"

    all_rows = train_rows + test_rows
    validate_splits(
        leaf_ids=[r["leaf_id"] for r in all_rows],
        labels=[r["label"] for r in all_rows],
        splits=[r["split"] for r in all_rows],
        expected_train_val_count=len(train_rows),
        expected_test_count=len(test_rows),
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "splits_v1.csv"
    fieldnames = ["row_index", "official_split", "label", "crop", "disease", "leaf_id", "split"]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    effective_revision = revision_used or "main"
    dataset_info = HfApi().dataset_info(args.dataset, revision=effective_revision)
    meta = {
        "dataset": args.dataset,
        "config": args.config,
        "revision": effective_revision,
        "dataset_commit_sha": dataset_info.sha,
        "seed": args.seed,
        "val_frac": args.val_frac,
        "date": datetime.now(UTC).isoformat(),
        "counts": _summarize_splits(all_rows),
        "library_versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "datasets": datasets.__version__,
            "huggingface_hub": huggingface_hub.__version__,
        },
    }
    meta_path = out_dir / "splits_v1_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {csv_path} ({len(all_rows)} rows)")
    print(f"Wrote {meta_path}")
    print()
    print(_format_class_split_table(all_rows))


if __name__ == "__main__":
    main()
