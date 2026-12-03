"""Extract the largest off-diagonal validation confusions from val_confusion.csv."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Write and print the top off-diagonal validation confusions."
    )
    parser.add_argument(
        "--confusion",
        default="reports/stage3/val_confusion.csv",
        help="Path to val_confusion.csv (default: reports/stage3/val_confusion.csv).",
    )
    parser.add_argument(
        "--labels",
        default="reports/stage3/labels.json",
        help="Path to labels.json (default: reports/stage3/labels.json).",
    )
    parser.add_argument(
        "--out",
        default="reports/stage3/val_top_confusions.csv",
        help="Output CSV path (default: reports/stage3/val_top_confusions.csv).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=15,
        help="Number of largest off-diagonal confusions to keep (default: 15).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Load confusion matrix + labels, write top confusions CSV, and print a summary table."""
    args = parse_args(argv)

    src_dir = Path(__file__).resolve().parents[1] / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from leafcheck.metrics import top_confusions

    labels_raw = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    expected_labels = [labels_raw[str(i)]["label"] for i in range(len(labels_raw))]

    with Path(args.confusion).open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))

    if len(rows) < 2:
        raise RuntimeError(f"Confusion CSV {args.confusion} is empty or missing rows.")

    col_labels = rows[0][1:]
    row_labels = [r[0] for r in rows[1:]]
    if col_labels != expected_labels or row_labels != expected_labels:
        raise RuntimeError(
            "Class names in val_confusion.csv do not match labels.json order."
        )

    cm = np.asarray([[int(v) for v in r[1:]] for r in rows[1:]], dtype=np.int64)
    top = top_confusions(cm, expected_labels, top_k=args.top_k)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["true_class", "predicted_class", "count", "share_of_true"]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(top)

    true_w = max([len("true_class"), *(len(str(r["true_class"])) for r in top)])
    pred_w = max([len("predicted_class"), *(len(str(r["predicted_class"])) for r in top)])
    print(
        f"{'true_class':<{true_w}}  {'predicted_class':<{pred_w}}  {'count':>5}  {'share':>7}"
    )
    print("-" * (true_w + pred_w + 18))
    for item in top:
        share_pct = 100.0 * float(item["share_of_true"])  # type: ignore[arg-type]
        print(
            f"{item['true_class']:<{true_w}}  {item['predicted_class']:<{pred_w}}  "
            f"{item['count']:>5}  {share_pct:>6.2f}%"
        )
    print(f"\nWrote {len(top)} rows to {out_path}")


if __name__ == "__main__":
    main()
