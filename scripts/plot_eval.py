"""Generate confusion matrix and per-class F1 plots for Stage 5 test results."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Plot row-normalised confusion matrix and per-class F1 bar chart."
    )
    parser.add_argument("--confusion", default="reports/stage5/test_confusion.csv")
    parser.add_argument("--metrics", default="reports/stage5/test_metrics.json")
    parser.add_argument("--out", default="reports/stage5")
    return parser.parse_args(argv)


def format_short_label(label: str) -> str:
    """Turn 'Tomato___Late_blight' into readable 'Tomato: Late blight'."""
    if "___" in label:
        crop, disease = label.split("___", 1)
    else:
        crop, disease = label, ""
    crop_clean = crop.replace("_(", " (").replace("_", " ").strip()
    disease_clean = disease.replace("_", " ").strip()
    if disease_clean:
        return f"{crop_clean}: {disease_clean}"
    return crop_clean


def main(argv: list[str] | None = None) -> None:
    """Read Stage 5 confusion CSV and metrics JSON and save confusion & F1 PNG plots."""
    args = parse_args(argv)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    with Path(args.confusion).open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    if len(rows) < 2:
        raise RuntimeError(f"Confusion CSV {args.confusion} is empty.")

    labels = rows[0][1:]
    cm = np.asarray([[int(v) for v in r[1:]] for r in rows[1:]], dtype=np.float64)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0)
    short_labels = [format_short_label(lbl) for lbl in labels]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Row-normalised 38x38 confusion matrix heatmap
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-normalised recall")
    ticks = np.arange(len(short_labels))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(short_labels, rotation=90, fontsize=7)
    ax.set_yticklabels(short_labels, fontsize=7)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Test Confusion Matrix (Row-Normalised)")
    fig.tight_layout()
    cm_png = out_dir / "confusion_matrix.png"
    fig.savefig(cm_png, dpi=200)
    plt.close(fig)

    # 2. Horizontal per-class F1 bar chart sorted by F1
    metrics = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
    per_class = metrics["per_class"]
    items = sorted(
        (
            (
                lbl,
                float(info["f1"]),
                int(info["support"]),
                str(info["class_confidence"]),
            )
            for lbl, info in per_class.items()
        ),
        key=lambda x: (x[1], x[0]),
    )

    bar_labels = [f"{format_short_label(lbl)} (n={sup})" for lbl, _, sup, _ in items]
    f1_vals = [f1 for _, f1, _, _ in items]
    colors = ["#e67e22" if conf == "low" else "#2c7fb8" for _, _, _, conf in items]

    fig_h = max(8.0, 0.32 * len(items))
    fig, ax = plt.subplots(figsize=(11, fig_h))
    y_pos = np.arange(len(items))
    ax.barh(y_pos, f1_vals, color=colors)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(bar_labels, fontsize=8)
    ax.set_xlim(0.0, 1.05)
    ax.set_xlabel("Test F1 score")
    ax.set_title("Per-Class Test F1 (Sorted Ascending)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(
        handles=[
            Patch(facecolor="#2c7fb8", label="normal confidence"),
            Patch(facecolor="#e67e22", label="low confidence (<10 groups)"),
        ],
        loc="lower right",
    )
    fig.tight_layout()
    f1_png = out_dir / "per_class_f1.png"
    fig.savefig(f1_png, dpi=200)
    plt.close(fig)

    print(f"Wrote {cm_png} and {f1_png}")


if __name__ == "__main__":
    main()
