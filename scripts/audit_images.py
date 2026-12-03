"""Audit exact MD5 duplicates, label noise, and near-duplicate dhashes against train."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

THRESHOLDS = (0, 2, 4)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Check exact MD5 duplicates and dhash near-duplicates between splits."
    )
    parser.add_argument(
        "--audit",
        default="data/audit/image_audit.csv",
        help="Path to image_audit.csv (default: data/audit/image_audit.csv).",
    )
    parser.add_argument(
        "--manifest",
        default="manifests/splits_v2.csv",
        help="Path to split manifest CSV (default: manifests/splits_v2.csv).",
    )
    parser.add_argument(
        "--out",
        default="data/audit",
        help="Output directory for audit_summary.json and near_dup_flagged.csv.",
    )
    return parser.parse_args(argv)


def _summarize_subset(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute counts and percentages at thresholds <=0, <=2, <=4 for a slice of rows."""
    n = len(rows)
    out: dict[str, Any] = {"total": n}
    for thr in THRESHOLDS:
        cnt = sum(1 for r in rows if r["nn_dist"] <= thr)
        pct = round(100.0 * cnt / n, 2) if n else 0.0
        out[f"le_{thr}"] = {"count": cnt, "pct": pct}
    return out


def _group_summary(rows: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    """Summarize near-duplicate stats grouped by a row field."""
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets[str(row[key])].append(row)
    return {k: _summarize_subset(buckets[k]) for k in sorted(buckets)}


def _top_classes(rows: list[dict[str, Any]], n_top: int = 10) -> list[dict[str, Any]]:
    """Return the n_top classes sorted by <=4 near-duplicate percentage descending."""
    by_cls = _group_summary(rows, "label")
    ranked = sorted(
        ({"label": cls_name, **stats} for cls_name, stats in by_cls.items()),
        key=lambda item: (item["le_4"]["pct"], item["le_4"]["count"], item["label"]),
        reverse=True,
    )
    return ranked[:n_top]


def _print_subset_line(name: str, stats: dict[str, Any]) -> None:
    """Print one readable line for a subset's <=0, <=2, <=4 near-duplicate counts."""
    n = stats["total"]
    parts = [
        f"<={t}: {stats[f'le_{t}']['count']}/{n} ({stats[f'le_{t}']['pct']:.2f}%)"
        for t in THRESHOLDS
    ]
    print(f"  {name}: " + " | ".join(parts))


def main(argv: list[str] | None = None) -> None:
    """Run exact and near-duplicate audits and write summary JSON and flagged CSV."""
    args = parse_args(argv)

    src_dir = Path(__file__).resolve().parents[1] / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from leafcheck.imgaudit import find_near_duplicates
    from leafcheck.leafgroups import parse_path

    with Path(args.manifest).open("r", encoding="utf-8", newline="") as f:
        manifest_by_path = {row["path"]: row for row in csv.DictReader(f)}

    with Path(args.audit).open("r", encoding="utf-8", newline="") as f:
        audit_rows = list(csv.DictReader(f))

    joined_rows: list[dict[str, Any]] = []
    for arow in audit_rows:
        path = arow["path"]
        mrow = manifest_by_path.get(path, {})
        try:
            _, _, _, num = parse_path(path)
            is_unnumbered = num is None
        except ValueError:
            is_unnumbered = False

        joined_rows.append(
            {
                "path": path,
                "split": mrow.get("split") or arow["split"],
                "label": mrow.get("label") or arow["label"],
                "group_type": mrow.get("group_type") or arow["group_type"],
                "class_confidence": mrow.get("class_confidence") or arow["class_confidence"],
                "md5": arow.get("md5", ""),
                "dhash": arow.get("dhash", ""),
                "is_unnumbered": is_unnumbered,
            }
        )

    md5_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in joined_rows:
        if row["md5"]:
            md5_groups[row["md5"]].append(row)

    cross_split_md5s: list[dict[str, Any]] = []
    label_noise_md5s: list[dict[str, Any]] = []
    for md5_hex, members in md5_groups.items():
        if len(members) < 2:
            continue
        splits_seen = sorted({m["split"] for m in members})
        labels_seen = sorted({m["label"] for m in members})
        if len(splits_seen) > 1:
            cross_split_md5s.append(
                {
                    "md5": md5_hex,
                    "splits": splits_seen,
                    "labels": labels_seen,
                    "paths": [m["path"] for m in members],
                }
            )
        if len(labels_seen) > 1:
            label_noise_md5s.append(
                {
                    "md5": md5_hex,
                    "labels": labels_seen,
                    "splits": splits_seen,
                    "paths": [m["path"] for m in members],
                }
            )

    train_rows = [r for r in joined_rows if r["split"] == "train" and r["dhash"]]
    if not train_rows:
        raise RuntimeError("No readable train images with dhash found in audit CSV.")
    train_hashes = [int(r["dhash"], 16) for r in train_rows]

    eval_summaries: dict[str, Any] = {}
    flagged_rows: list[dict[str, Any]] = []

    for eval_split in ("val", "test"):
        q_rows = [r for r in joined_rows if r["split"] == eval_split and r["dhash"]]
        q_hashes = [int(r["dhash"], 16) for r in q_rows]
        min_dists, min_idxs = find_near_duplicates(q_hashes, train_hashes, max_dist=4)

        enriched: list[dict[str, Any]] = []
        for row, dist, ref_idx in zip(q_rows, min_dists.tolist(), min_idxs.tolist(), strict=True):
            nearest_train_path = train_rows[ref_idx]["path"]
            item = {**row, "nn_dist": int(dist), "nearest_train_path": nearest_train_path}
            enriched.append(item)
            if int(dist) <= 4:
                flagged_rows.append(
                    {
                        "path": row["path"],
                        "split": eval_split,
                        "nearest_train_path": nearest_train_path,
                        "distance": int(dist),
                    }
                )

        unnumbered_rows = [r for r in enriched if r["is_unnumbered"]]
        corn_healthy_rows = [r for r in enriched if r["label"] == "Corn_(maize)___healthy"]

        eval_summaries[eval_split] = {
            "overall": _summarize_subset(enriched),
            "by_group_type": _group_summary(enriched, "group_type"),
            "by_class_confidence": _group_summary(enriched, "class_confidence"),
            "top_10_classes": _top_classes(enriched, n_top=10),
            "unnumbered_photos": _summarize_subset(unnumbered_rows),
            "corn_healthy": _summarize_subset(corn_healthy_rows),
        }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    flagged_csv_path = out_dir / "near_dup_flagged.csv"
    with flagged_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["path", "split", "nearest_train_path", "distance"]
        )
        writer.writeheader()
        writer.writerows(flagged_rows)

    summary = {
        "total_audited_rows": len(joined_rows),
        "exact_duplicates": {
            "cross_split_md5_count": len(cross_split_md5s),
            "cross_split_md5s": cross_split_md5s,
            "label_noise_md5_count": len(label_noise_md5s),
            "label_noise_md5s": label_noise_md5s,
        },
        "near_duplicates": eval_summaries,
        "near_dup_flagged_count": len(flagged_rows),
    }
    summary_path = out_dir / "audit_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("=== Exact MD5 Duplicates ===")
    print(f"Cross-split MD5 groups: {len(cross_split_md5s)}")
    print(f"Label-noise MD5 groups (different labels with same MD5): {len(label_noise_md5s)}")
    for item in label_noise_md5s:
        print(f"  LABEL NOISE md5={item['md5']} labels={item['labels']} paths={item['paths']}")

    print("\n=== Near Duplicates vs TRAIN (dhash Hamming distance) ===")
    for split_name in ("val", "test"):
        s = eval_summaries[split_name]
        print(f"\n[{split_name.upper()}]")
        _print_subset_line("overall", s["overall"])
        for gtype, stats in s["by_group_type"].items():
            _print_subset_line(f"group_type={gtype}", stats)
        for conf, stats in s["by_class_confidence"].items():
            _print_subset_line(f"class_confidence={conf}", stats)
        _print_subset_line("unnumbered_photos", s["unnumbered_photos"])
        _print_subset_line("Corn_(maize)___healthy", s["corn_healthy"])
        print("  Top 10 classes by <=4 share:")
        for cls_item in s["top_10_classes"]:
            _print_subset_line(f"    {cls_item['label']}", cls_item)

    print(f"\nFlagged {len(flagged_rows)} val/test photos with distance <= 4 -> {flagged_csv_path}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
