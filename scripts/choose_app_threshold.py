"""Apply the Stage 6 post-hoc second threshold rule on validation and synthetic OOD reports."""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

MAX_OOD_ACCEPT = 0.30
MIN_VAL_COVERAGE = 0.90
RULE_NOTE = (
    "post-hoc rule added on 4 Dec 2026 after the first rule (0.30) was found degenerate; "
    "chosen on validation and synthetic OOD only; test predictions not used"
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Select app_threshold from validation coverage and OOD acceptance."
    )
    parser.add_argument("--results", default="reports/stage6/robustness_results.json")
    parser.add_argument(
        "--val-table",
        default=None,
        help="Optional val_threshold_table.csv path; defaults to sibling CSV next to --results.",
    )
    parser.add_argument("--out", default="reports/stage6/app_threshold.json")
    return parser.parse_args(argv)


def select_app_threshold(
    candidates: Sequence[dict[str, Any]],
    max_ood_accept: float = MAX_OOD_ACCEPT,
    min_val_coverage: float = MIN_VAL_COVERAGE,
) -> float | None:
    """Return the smallest threshold with ood_overall_accept <= 30% and val_coverage >= 90%."""
    ordered = sorted(candidates, key=lambda row: float(row["threshold"]))
    for row in ordered:
        ood_acc = float(row["ood_overall_accept"])
        val_cov = float(row["val_coverage"])
        if ood_acc <= max_ood_accept and val_cov >= min_val_coverage:
            return float(row["threshold"])
    return None


def _load_val_rows(results: dict[str, Any], results_path: Path, val_table_arg: str | None) -> dict[float, dict[str, Any]]:
    """Load validation threshold rows from explicit CSV, sibling CSV, or embedded table."""
    csv_path = Path(val_table_arg) if val_table_arg is not None else (results_path.parent / "val_threshold_table.csv")
    if csv_path.is_file():
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            return {round(float(r["threshold"]), 2): r for r in csv.DictReader(f)}
    if val_table_arg is not None:
        raise FileNotFoundError(f"Validation threshold table not found: {csv_path}")
    embedded = results.get("threshold_selection", {}).get("table", [])
    if not embedded:
        raise RuntimeError(f"No validation threshold table found near {results_path}.")
    return {round(float(r["threshold"]), 2): r for r in embedded}


def main(argv: list[str] | None = None) -> None:
    """Read Stage 6/v2 reports, apply the second threshold rule, and write app_threshold JSON."""
    args = parse_args(argv)

    results_path = Path(args.results)
    results = json.loads(results_path.read_text(encoding="utf-8"))
    val_rows = _load_val_rows(results, results_path, args.val_table)

    ood_sets = results.get("ood_sets", [])
    if not ood_sets:
        raise RuntimeError(f"No ood_sets found in {args.results}.")

    ood_keys = sorted(ood_sets[0]["accept_rates"].keys(), key=float)
    candidates: list[dict[str, Any]] = []

    for thr_key in ood_keys:
        thr = round(float(thr_key), 2)
        if thr not in val_rows:
            continue
        vrow = val_rows[thr]
        val_cov = float(vrow["coverage"])
        val_acc_raw = vrow["accepted_accuracy"]
        val_acc = float(val_acc_raw) if val_acc_raw not in ("", "None", None) else None

        total_ood = sum(int(s["n"]) for s in ood_sets)
        weighted_ood = sum(int(s["n"]) * float(s["accept_rates"][thr_key]) for s in ood_sets)
        ood_overall = weighted_ood / total_ood if total_ood > 0 else 0.0

        qualifies = ood_overall <= MAX_OOD_ACCEPT and val_cov >= MIN_VAL_COVERAGE
        candidates.append(
            {
                "threshold": thr,
                "val_coverage": round(val_cov, 6),
                "val_accepted_accuracy": round(val_acc, 6) if val_acc is not None else None,
                "ood_overall_accept": round(ood_overall, 6),
                "ood_by_set": {
                    s["name"]: round(float(s["accept_rates"][thr_key]), 6) for s in ood_sets
                },
                "qualifies": qualifies,
            }
        )

    chosen = select_app_threshold(
        candidates, max_ood_accept=MAX_OOD_ACCEPT, min_val_coverage=MIN_VAL_COVERAGE
    )
    selected_metrics = next((c for c in candidates if c["threshold"] == chosen), None)

    payload = {
        "app_threshold": chosen,
        "rule": {
            "max_ood_acceptance": MAX_OOD_ACCEPT,
            "min_val_coverage": MIN_VAL_COVERAGE,
        },
        "selected_metrics": selected_metrics,
        "candidates": candidates,
        "note": RULE_NOTE,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"app_threshold = {chosen}")
    print(f"Rule: OOD overall <= {100 * MAX_OOD_ACCEPT:.0f}% AND val coverage >= {100 * MIN_VAL_COVERAGE:.0f}%")
    if selected_metrics is not None:
        print(
            f"Selected: thr={selected_metrics['threshold']:.2f} | "
            f"val_coverage={100 * selected_metrics['val_coverage']:.2f}% | "
            f"val_accepted_acc={selected_metrics['val_accepted_accuracy']} | "
            f"ood_overall={100 * selected_metrics['ood_overall_accept']:.2f}%"
        )
    else:
        print("Selected: null (no threshold satisfied both criteria).")
    print(f"Note: {RULE_NOTE}")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
