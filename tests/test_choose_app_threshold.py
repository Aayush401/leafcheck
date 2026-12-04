"""Unit tests for scripts/choose_app_threshold.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


def _load_choose_app_threshold():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "choose_app_threshold.py"
    spec = importlib.util.spec_from_file_location("choose_app_threshold", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_select_app_threshold_qualifies_and_picks_smallest() -> None:
    """When multiple thresholds qualify, select_app_threshold returns the smallest one."""
    mod = _load_choose_app_threshold()
    candidates = [
        {"threshold": 0.80, "ood_overall_accept": 0.14, "val_coverage": 0.91},
        {"threshold": 0.50, "ood_overall_accept": 0.55, "val_coverage": 0.99},
        {"threshold": 0.70, "ood_overall_accept": 0.24, "val_coverage": 0.98},
        {"threshold": 0.60, "ood_overall_accept": 0.31, "val_coverage": 0.99},
    ]
    assert mod.select_app_threshold(candidates) == pytest.approx(0.70)


def test_select_app_threshold_none_when_nobody_qualifies() -> None:
    """Returns None when no threshold satisfies both OOD <= 30% and val coverage >= 90%."""
    mod = _load_choose_app_threshold()
    candidates = [
        {"threshold": 0.50, "ood_overall_accept": 0.50, "val_coverage": 0.99},
        {"threshold": 0.70, "ood_overall_accept": 0.35, "val_coverage": 0.95},
        {"threshold": 0.80, "ood_overall_accept": 0.15, "val_coverage": 0.85},
    ]
    assert mod.select_app_threshold(candidates) is None


def test_select_app_threshold_boundary_ties() -> None:
    """Exact boundary values (0.30 OOD and 0.90 val coverage) qualify, picking smallest."""
    mod = _load_choose_app_threshold()
    candidates = [
        {"threshold": 0.75, "ood_overall_accept": 0.20, "val_coverage": 0.95},
        {"threshold": 0.70, "ood_overall_accept": 0.30, "val_coverage": 0.90},
    ]
    assert mod.select_app_threshold(candidates) == pytest.approx(0.70)


def test_choose_app_threshold_cli_with_custom_results_and_out(tmp_path: Path) -> None:
    """Passing --results and --out picks sibling val_threshold_table.csv and writes output."""
    import json

    mod = _load_choose_app_threshold()
    res_path = tmp_path / "robustness_results.json"
    val_csv = tmp_path / "val_threshold_table.csv"
    out_path = tmp_path / "app_threshold_v2.json"

    res_path.write_text(
        json.dumps(
            {
                "ood_sets": [
                    {"name": "noise", "n": 100, "accept_rates": {"0.50": 0.60, "0.70": 0.20}},
                    {"name": "solid", "n": 100, "accept_rates": {"0.50": 0.50, "0.70": 0.10}},
                ]
            }
        ),
        encoding="utf-8",
    )
    val_csv.write_text(
        "threshold,coverage,accepted_accuracy\n0.50,0.99,0.985\n0.70,0.94,0.996\n",
        encoding="utf-8",
    )

    mod.main(["--results", str(res_path), "--out", str(out_path)])
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["app_threshold"] == pytest.approx(0.70)
