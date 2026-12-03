"""Summarize Stage 4 training sweep + ONNX benchmark results and apply the selection rule."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

F1_MARGIN = 0.005
MAX_RSS_MB = 200.0
DEPLOY_SEED = 42


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Aggregate Stage 4 sweep and ONNX benchmark outputs and select a winner."
    )
    parser.add_argument("--runs-root", default="runs/sweep")
    parser.add_argument("--bench", default="reports/stage4/bench_results.csv")
    parser.add_argument("--out", default="reports/stage4")
    parser.add_argument("--stage3-summary", default="reports/stage3/train_summary.json")
    return parser.parse_args(argv)


def _fmt_stat(values: list[float]) -> tuple[float, float | str, float, float]:
    """Return (mean, sample_std_or_na, min, max) using ddof=1 only when n >= 3."""
    arr = np.asarray(values, dtype=np.float64)
    mean_val = round(float(arr.mean()), 6)
    min_val = round(float(arr.min()), 6)
    max_val = round(float(arr.max()), 6)
    std_val: float | str = round(float(arr.std(ddof=1)), 6) if len(arr) >= 3 else "n/a"
    return mean_val, std_val, min_val, max_val


def build_model_summaries(
    runs: list[dict[str, Any]],
    bench_by_key: dict[tuple[str, int], dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Group run and benchmark metrics by model; return summaries and any n<3 notes."""
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for run in runs:
        by_model[str(run["model"])].append(run)

    summaries: list[dict[str, Any]] = []
    notes: list[str] = []

    for model_name in sorted(by_model):
        model_runs = sorted(by_model[model_name], key=lambda r: int(r["seed"]))
        n = len(model_runs)
        if n < 3:
            notes.append(
                f"Model {model_name!r} has only {n} run(s) (< 3); sample std marked 'n/a'."
            )

        acc_mean, acc_std, acc_min, acc_max = _fmt_stat(
            [float(r["val_accuracy"]) for r in model_runs]
        )
        f1_mean, f1_std, f1_min, f1_max = _fmt_stat(
            [float(r["val_macro_f1"]) for r in model_runs]
        )
        sec_per_epoch = float(
            np.mean([float(r["train_seconds"]) / max(1, int(r["epochs"])) for r in model_runs])
        )
        params = int(model_runs[0]["params"])

        b_rows = [
            bench_by_key[(model_name, int(r["seed"]))]
            for r in model_runs
            if (model_name, int(r["seed"])) in bench_by_key
        ]

        def _mean_bench(field: str, matched: list[dict[str, Any]] = b_rows) -> float | None:
            if not matched:
                return None
            return round(float(np.mean([float(b[field]) for b in matched])), 4)

        summaries.append(
            {
                "model": model_name,
                "runs": n,
                "val_accuracy_mean": acc_mean,
                "val_accuracy_std": acc_std,
                "val_accuracy_min": acc_min,
                "val_accuracy_max": acc_max,
                "val_macro_f1_mean": f1_mean,
                "val_macro_f1_std": f1_std,
                "val_macro_f1_min": f1_min,
                "val_macro_f1_max": f1_max,
                "params": params,
                "onnx_mb": _mean_bench("onnx_mb"),
                "latency_median_ms": _mean_bench("latency_median_ms"),
                "latency_p95_ms": _mean_bench("latency_p95_ms"),
                "rss_mb": _mean_bench("rss_mb"),
                "sec_per_epoch": round(sec_per_epoch, 2),
            }
        )

    return summaries, notes


def select_winner(
    model_summaries: list[dict[str, Any]],
    f1_margin: float = F1_MARGIN,
    max_rss_mb: float = MAX_RSS_MB,
) -> dict[str, Any]:
    """Apply the pre-registered Stage 4 model selection rule."""
    if not model_summaries:
        return {
            "winner": None,
            "best_val_macro_f1_mean": None,
            "f1_eligible": [],
            "passing_candidates": [],
            "reason": "No model summaries available.",
        }

    best_f1 = max(float(row["val_macro_f1_mean"]) for row in model_summaries)
    f1_eligible = [
        row
        for row in model_summaries
        if round(best_f1 - float(row["val_macro_f1_mean"]), 12) <= f1_margin
    ]
    passing = [
        row
        for row in f1_eligible
        if row.get("rss_mb") is not None
        and float(row["rss_mb"]) <= max_rss_mb
        and row.get("latency_median_ms") is not None
        and row.get("onnx_mb") is not None
    ]

    if not passing:
        return {
            "winner": None,
            "best_val_macro_f1_mean": best_f1,
            "f1_eligible": [r["model"] for r in f1_eligible],
            "passing_candidates": [],
            "reason": (
                f"No model met both val_macro_f1_mean >= {best_f1 - f1_margin:.6f} "
                f"and rss_mb <= {max_rss_mb:.1f} MB."
            ),
        }

    ranked = sorted(
        passing,
        key=lambda r: (
            float(r["latency_median_ms"]),
            float(r["onnx_mb"]),
            str(r["model"]),
        ),
    )
    winner = ranked[0]
    return {
        "winner": winner["model"],
        "deployed_checkpoint": f"{winner['model']}__s{DEPLOY_SEED}",
        "best_val_macro_f1_mean": best_f1,
        "f1_eligible": [r["model"] for r in f1_eligible],
        "passing_candidates": [r["model"] for r in ranked],
        "winner_metrics": winner,
        "reason": (
            f"Selected {winner['model']!r}: val_macro_f1_mean={winner['val_macro_f1_mean']:.6f} "
            f"(within {f1_margin} of best {best_f1:.6f}), rss_mb={winner['rss_mb']} <= "
            f"{max_rss_mb}, lowest latency_median_ms={winner['latency_median_ms']} ms "
            f"(onnx_mb={winner['onnx_mb']} MB). Deployed checkpoint: seed {DEPLOY_SEED}."
        ),
    }


def _format_markdown_table(
    summaries: list[dict[str, Any]],
    selection: dict[str, Any],
) -> str:
    """Render sweep_summary.md table and selection summary."""
    headers = [
        "model",
        "runs",
        "val_acc (mean +/- std)",
        "val_macro_f1 (mean +/- std)",
        "params",
        "onnx_mb",
        "lat_med_ms",
        "lat_p95_ms",
        "rss_mb",
        "sec/epoch",
    ]
    lines = [
        "# Stage 4 Sweep Summary",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for s in summaries:
        acc_str = f"{s['val_accuracy_mean']:.4f} +/- {s['val_accuracy_std']}"
        f1_str = f"{s['val_macro_f1_mean']:.4f} +/- {s['val_macro_f1_std']}"
        lines.append(
            "| "
            + " | ".join(
                [
                    str(s["model"]),
                    str(s["runs"]),
                    acc_str,
                    f1_str,
                    str(s["params"]),
                    str(s["onnx_mb"]),
                    str(s["latency_median_ms"]),
                    str(s["latency_p95_ms"]),
                    str(s["rss_mb"]),
                    str(s["sec_per_epoch"]),
                ]
            )
            + " |"
        )
    lines.extend(["", "## Selection Result", "", selection["reason"], ""])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    """Load run summaries and ONNX benchmarks, write CSV/MD summaries, and print winner."""
    args = parse_args(argv)
    runs_root = Path(args.runs_root)
    summary_files = sorted(runs_root.glob("*/train_summary.json"))
    if not summary_files:
        raise RuntimeError(f"No train_summary.json files found under {runs_root}.")

    runs: list[dict[str, Any]] = []
    for path in summary_files:
        data = json.loads(path.read_text(encoding="utf-8"))
        run_args = data["args"]
        runs.append(
            {
                "model": str(run_args["model"]),
                "seed": int(data["seed"]),
                "epochs": int(run_args.get("epochs", 8)),
                "best_epoch": int(data["best_epoch"]),
                "val_accuracy": float(data["best_val_accuracy"]),
                "val_macro_f1": float(data["best_val_macro_f1"]),
                "params": int(data["num_parameters"]),
                "train_seconds": float(data["total_train_time_sec"]),
            }
        )

    bench_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    bench_path = Path(args.bench)
    if bench_path.is_file():
        with bench_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                bench_by_key[(row["model"], int(row["seed"]))] = row

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    runs_csv = out_dir / "sweep_runs.csv"
    run_fields = [
        "model",
        "seed",
        "best_epoch",
        "val_accuracy",
        "val_macro_f1",
        "params",
        "train_seconds",
    ]
    with runs_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=run_fields)
        writer.writeheader()
        for r in runs:
            writer.writerow({k: r[k] for k in run_fields})

    summaries, notes = build_model_summaries(runs, bench_by_key)
    for note in notes:
        print(f"NOTE: {note}")

    summary_csv = out_dir / "sweep_summary.csv"
    summary_fields = [
        "model",
        "runs",
        "val_accuracy_mean",
        "val_accuracy_std",
        "val_accuracy_min",
        "val_accuracy_max",
        "val_macro_f1_mean",
        "val_macro_f1_std",
        "val_macro_f1_min",
        "val_macro_f1_max",
        "params",
        "onnx_mb",
        "latency_median_ms",
        "latency_p95_ms",
        "rss_mb",
        "sec_per_epoch",
    ]
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summaries)

    selection = select_winner(summaries)
    md_path = out_dir / "sweep_summary.md"
    md_path.write_text(_format_markdown_table(summaries, selection), encoding="utf-8")

    print("\n=== Stage 4 Model Summaries ===")
    for s in summaries:
        print(
            f"  {s['model']}: runs={s['runs']} | "
            f"val_acc={s['val_accuracy_mean']:.4f} (std={s['val_accuracy_std']}, "
            f"min={s['val_accuracy_min']:.4f}, max={s['val_accuracy_max']:.4f}) | "
            f"val_macro_f1={s['val_macro_f1_mean']:.4f} (std={s['val_macro_f1_std']}, "
            f"min={s['val_macro_f1_min']:.4f}, max={s['val_macro_f1_max']:.4f}) | "
            f"onnx={s['onnx_mb']}MB | lat_med={s['latency_median_ms']}ms "
            f"p95={s['latency_p95_ms']}ms | rss={s['rss_mb']}MB | "
            f"sec/epoch={s['sec_per_epoch']}"
        )

    print("\n=== Selection Rule ===")
    print(selection["reason"])

    stage3_path = Path(args.stage3_summary)
    if stage3_path.is_file():
        s3 = json.loads(stage3_path.read_text(encoding="utf-8"))
        s3_acc = float(s3["best_val_accuracy"])
        s3_f1 = float(s3["best_val_macro_f1"])
        eff_s42 = next(
            (r for r in runs if r["model"] == "efficientnet_b0.ra_in1k" and r["seed"] == 42),
            None,
        )
        if eff_s42 is not None:
            print(
                "\n=== Reproducibility Delta (EfficientNet-B0 seed 42 vs Stage 3) ===\n"
                f"  Stage 3: acc={s3_acc:.4f}, macro_f1={s3_f1:.4f}\n"
                f"  Stage 4: acc={eff_s42['val_accuracy']:.4f} "
                f"(delta {eff_s42['val_accuracy'] - s3_acc:+.4f}), "
                f"macro_f1={eff_s42['val_macro_f1']:.4f} "
                f"(delta {eff_s42['val_macro_f1'] - s3_f1:+.4f})"
            )

    print(f"\nWrote {runs_csv}, {summary_csv}, and {md_path}")


if __name__ == "__main__":
    main()
