"""Unit tests for scripts/summarize_sweep.py aggregation and selection rule."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


def _load_summarize_sweep():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "summarize_sweep.py"
    spec = importlib.util.spec_from_file_location("summarize_sweep", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_build_model_summaries_mean_std_and_lt3_handling() -> None:
    """ddof=1 sample std is computed when n >= 3 and set to 'n/a' when n < 3."""
    mod = _load_summarize_sweep()
    runs = [
        {
            "model": "model_3",
            "seed": s,
            "epochs": 8,
            "best_epoch": 8,
            "val_accuracy": acc,
            "val_macro_f1": f1,
            "params": 1000,
            "train_seconds": 80.0,
        }
        for s, acc, f1 in [(42, 0.90, 0.88), (43, 0.92, 0.90), (44, 0.94, 0.92)]
    ] + [
        {
            "model": "model_2",
            "seed": s,
            "epochs": 8,
            "best_epoch": 8,
            "val_accuracy": acc,
            "val_macro_f1": f1,
            "params": 500,
            "train_seconds": 40.0,
        }
        for s, acc, f1 in [(42, 0.91, 0.89), (43, 0.93, 0.91)]
    ]

    bench = {
        ("model_3", s): {
            "onnx_mb": "10.0",
            "latency_median_ms": "5.0",
            "latency_p95_ms": "6.0",
            "rss_mb": "120.0",
        }
        for s in (42, 43, 44)
    }
    summaries, notes = mod.build_model_summaries(runs, bench)
    by_name = {s["model"]: s for s in summaries}

    m3 = by_name["model_3"]
    assert m3["runs"] == 3
    assert m3["val_accuracy_mean"] == pytest.approx(0.92)
    assert m3["val_accuracy_std"] == pytest.approx(float(np.std([0.90, 0.92, 0.94], ddof=1)))
    assert m3["val_macro_f1_min"] == pytest.approx(0.88)
    assert m3["val_macro_f1_max"] == pytest.approx(0.92)
    assert m3["sec_per_epoch"] == pytest.approx(10.0)

    m2 = by_name["model_2"]
    assert m2["runs"] == 2
    assert m2["val_accuracy_std"] == "n/a"
    assert m2["val_macro_f1_std"] == "n/a"
    assert len(notes) == 1 and "model_2" in notes[0]


def test_selection_rule_within_and_outside_margin_and_memory_cap() -> None:
    """Verify 0.005 F1 margin, >200 MB RSS exclusion, and outside-0.005 exclusion."""
    mod = _load_summarize_sweep()
    candidates = [
        # Best F1, passes RSS, slower
        {
            "model": "best_slow",
            "val_macro_f1_mean": 0.9950,
            "rss_mb": 150.0,
            "latency_median_ms": 12.0,
            "onnx_mb": 16.0,
        },
        # Within 0.005 (0.9950 - 0.9910 = 0.0040 <= 0.005), passes RSS, faster -> WINNER
        {
            "model": "within_fast",
            "val_macro_f1_mean": 0.9910,
            "rss_mb": 140.0,
            "latency_median_ms": 6.0,
            "onnx_mb": 10.0,
        },
        # Just outside 0.005 (0.9950 - 0.9899 = 0.0051 > 0.005), even faster -> EXCLUDED
        {
            "model": "outside_faster",
            "val_macro_f1_mean": 0.9899,
            "rss_mb": 100.0,
            "latency_median_ms": 3.0,
            "onnx_mb": 5.0,
        },
        # Within 0.005 and fastest, but exceeds 200 MB RSS -> EXCLUDED
        {
            "model": "over_rss",
            "val_macro_f1_mean": 0.9940,
            "rss_mb": 205.0,
            "latency_median_ms": 4.0,
            "onnx_mb": 12.0,
        },
    ]

    result = mod.select_winner(candidates)
    assert result["winner"] == "within_fast"
    assert result["deployed_checkpoint"] == "within_fast__s42"
    assert set(result["f1_eligible"]) == {"best_slow", "within_fast", "over_rss"}
    assert set(result["passing_candidates"]) == {"best_slow", "within_fast"}


def test_selection_rule_tie_goes_to_smaller_onnx_mb() -> None:
    """Equal latency_median_ms breaks in favour of smaller onnx_mb."""
    mod = _load_summarize_sweep()
    candidates = [
        {
            "model": "bigger_onnx",
            "val_macro_f1_mean": 0.9950,
            "rss_mb": 140.0,
            "latency_median_ms": 5.0,
            "onnx_mb": 18.0,
        },
        {
            "model": "smaller_onnx",
            "val_macro_f1_mean": 0.9930,
            "rss_mb": 140.0,
            "latency_median_ms": 5.0,
            "onnx_mb": 9.5,
        },
    ]
    result = mod.select_winner(candidates)
    assert result["winner"] == "smaller_onnx"


def test_selection_rule_no_model_passes() -> None:
    """When all F1-eligible candidates exceed 200 MB RSS, no winner is picked."""
    mod = _load_summarize_sweep()
    candidates = [
        {
            "model": "heavy_a",
            "val_macro_f1_mean": 0.9950,
            "rss_mb": 220.0,
            "latency_median_ms": 5.0,
            "onnx_mb": 15.0,
        },
        {
            "model": "light_too_weak",
            "val_macro_f1_mean": 0.9800,
            "rss_mb": 110.0,
            "latency_median_ms": 2.0,
            "onnx_mb": 4.0,
        },
    ]
    result = mod.select_winner(candidates)
    assert result["winner"] is None
    assert result["passing_candidates"] == []


def test_summarize_sweep_cli_writes_outputs(tmp_path: Path) -> None:
    """End-to-end summarize_sweep.main writes sweep_runs.csv, sweep_summary.csv, and .md."""
    mod = _load_summarize_sweep()
    runs_root = tmp_path / "runs"
    for model, f1_base, lat in [("m_fast", 0.992, "4.0"), ("m_slow", 0.994, "9.0")]:
        for seed in (42, 43, 44):
            rdir = runs_root / f"{model}__s{seed}"
            rdir.mkdir(parents=True)
            (rdir / "train_summary.json").write_text(
                json.dumps(
                    {
                        "args": {"model": model, "epochs": 8},
                        "seed": seed,
                        "best_epoch": 8,
                        "best_val_accuracy": 0.995,
                        "best_val_macro_f1": f1_base,
                        "num_parameters": 1000,
                        "total_train_time_sec": 80.0,
                    }
                ),
                encoding="utf-8",
            )

    bench_csv = tmp_path / "bench_results.csv"
    with bench_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "seed", "onnx_mb", "latency_median_ms", "latency_p95_ms", "rss_mb"])
        for model, lat in [("m_fast", "4.0"), ("m_slow", "9.0")]:
            for seed in (42, 43, 44):
                writer.writerow([model, seed, "10.0", lat, "11.0", "130.0"])

    out_dir = tmp_path / "out"
    mod.main(
        [
            "--runs-root",
            str(runs_root),
            "--bench",
            str(bench_csv),
            "--out",
            str(out_dir),
            "--stage3-summary",
            str(tmp_path / "missing_stage3.json"),
        ]
    )

    assert (out_dir / "sweep_runs.csv").is_file()
    assert (out_dir / "sweep_summary.csv").is_file()
    assert (out_dir / "sweep_summary.md").is_file()
    assert "m_fast" in (out_dir / "sweep_summary.md").read_text(encoding="utf-8")
