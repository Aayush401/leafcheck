"""Build combined PlantVillage + PlantDoc v3 split manifest and metadata JSON."""

from __future__ import annotations

import argparse
import csv
import json
import platform
from pathlib import Path
from typing import Any

import numpy as np

from leafcheck.classmap import MAPPING_ASSUMPTIONS, PLANTDOC_TO_PV
from leafcheck.manifest_v3 import V3_COLUMNS, build_manifest_v3


def _load_valid_labels(labels_path: Path) -> list[str]:
    raw = json.loads(labels_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        return [str(raw[k]["label"]) for k in sorted(raw, key=lambda x: int(x))]
    return [str(item["label"]) for item in raw]


def _load_plantdoc_sha(summary_path: Path | None) -> str:
    if summary_path is None or not summary_path.is_file():
        return "unknown"
    try:
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        return str(payload.get("plantdoc_commit_sha", "unknown"))
    except (OSError, ValueError, TypeError):
        return "unknown"


def main() -> int:
    """CLI entrypoint to generate manifests/splits_v3.csv and manifests/splits_v3_meta.json."""
    parser = argparse.ArgumentParser(description="Build manifests/splits_v3.csv from v2 + PlantDoc.")
    parser.add_argument("--splits-v2", default="manifests/splits_v2.csv")
    parser.add_argument("--plantdoc-index", required=True)
    parser.add_argument("--labels", default="models/labels.json")
    parser.add_argument(
        "--prepare-summary",
        default=None,
        help="Optional prepare_plantdoc_summary.json path to record plantdoc_commit_sha.",
    )
    parser.add_argument("--out", default="manifests/splits_v3.csv")
    parser.add_argument("--meta-out", default="manifests/splits_v3_meta.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-frac", type=float, default=0.12)
    parser.add_argument("--min-clusters-for-val", type=int, default=5)
    parser.add_argument("--max-hamming", type=int, default=6)
    args = parser.parse_args()

    v2_path = Path(args.splits_v2)
    pd_index_path = Path(args.plantdoc_index)
    labels_path = Path(args.labels)

    with v2_path.open("r", encoding="utf-8", newline="") as f:
        v2_rows = list(csv.DictReader(f))
    with pd_index_path.open("r", encoding="utf-8", newline="") as f:
        pd_rows = list(csv.DictReader(f))

    pv_labels = _load_valid_labels(labels_path)
    out_rows, stats = build_manifest_v3(
        v2_rows=v2_rows,
        plantdoc_rows=pd_rows,
        pv_labels=pv_labels,
        seed=args.seed,
        val_frac=args.val_frac,
        min_clusters_for_val=args.min_clusters_for_val,
        max_hamming=args.max_hamming,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(V3_COLUMNS))
        writer.writeheader()
        writer.writerows(out_rows)

    summary_path = Path(args.prepare_summary) if args.prepare_summary else None
    meta: dict[str, Any] = {
        "seed": args.seed,
        "parameters": {
            "val_frac": args.val_frac,
            "min_clusters_for_val": args.min_clusters_for_val,
            "max_hamming": args.max_hamming,
            "splits_v2": str(v2_path),
            "plantdoc_index": str(pd_index_path),
        },
        "plantdoc_commit_sha": _load_plantdoc_sha(summary_path),
        "mapping": PLANTDOC_TO_PV,
        "mapping_assumptions": MAPPING_ASSUMPTIONS,
        "counts": {
            "total_rows": stats.total_rows,
            "pv_rows": stats.pv_rows,
            "pd_total_rows": stats.pd_total_rows,
            "pd_clusters": stats.pd_clusters,
            "pd_excluded_test": stats.pd_excluded_test,
            "by_source_and_split": stats.counts_by_source_split,
            "plantdoc_by_class": stats.pd_counts_by_class,
        },
        "library_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
    }
    meta_path = Path(args.meta_out)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"Wrote {out_path} ({stats.total_rows} rows) and {meta_path}")
    print(f"PlantDoc test excluded (near-duplicate <= {args.max_hamming} in train): {stats.pd_excluded_test}")
    print("\nPlantDoc counts per mapped class:")
    for cls_name, counts in stats.pd_counts_by_class.items():
        print(
            f"  {cls_name}: train={counts['train']} val={counts['val']} "
            f"test={counts['test']} excluded={counts['excluded']}"
        )
    print("\nTotals by source and split:")
    for src_name, splits_map in stats.counts_by_source_split.items():
        print(f"  {src_name}: {splits_map}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
