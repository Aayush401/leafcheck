"""Pre-registered v1 vs v2 deployment decision rule (validation metrics only)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

REQUIRED_PD_ACC_GAIN = 0.05
MIN_PV_VAL_MACRO_F1 = 0.9894
FLOAT_TOL = 1e-12


def decide_v2_deployment(
    v1_metrics: dict[str, Any],
    v2_metrics: dict[str, Any],
    *,
    required_pd_gain: float = REQUIRED_PD_ACC_GAIN,
    min_pv_macro_f1: float = MIN_PV_VAL_MACRO_F1,
) -> dict[str, Any]:
    """Apply the pre-registered v2 protocol decision rule on validation metrics only."""
    v1_pd = v1_metrics["by_source"]["plantdoc"]
    v1_pv = v1_metrics["by_source"]["plantvillage"]
    v2_pd = v2_metrics["by_source"]["plantdoc"]
    v2_pv = v2_metrics["by_source"]["plantvillage"]

    v1_pd_acc = float(v1_pd["accuracy"])
    v2_pd_acc = float(v2_pd["accuracy"])
    v1_pv_f1 = float(v1_pv["macro_f1"])
    v2_pv_f1 = float(v2_pv["macro_f1"])

    pd_delta = v2_pd_acc - v1_pd_acc
    required_pd_acc = v1_pd_acc + required_pd_gain

    passes_pd_gain = (v2_pd_acc + FLOAT_TOL) >= required_pd_acc
    passes_pv_floor = (v2_pv_f1 + FLOAT_TOL) >= min_pv_macro_f1
    decision = "deploy_v2" if (passes_pd_gain and passes_pv_floor) else "deploy_v1"

    return {
        "decision": decision,
        "deploy_version": "v2" if decision == "deploy_v2" else "v1",
        "rule": {
            "required_plantdoc_val_accuracy_gain": required_pd_gain,
            "required_plantdoc_val_accuracy": round(required_pd_acc, 6),
            "min_plantvillage_val_macro_f1": min_pv_macro_f1,
        },
        "checks": {
            "passes_plantdoc_gain": passes_pd_gain,
            "passes_plantvillage_floor": passes_pv_floor,
        },
        "v1": {
            "plantdoc_val_accuracy": v1_pd_acc,
            "plantdoc_val_macro_f1": float(v1_pd["macro_f1"]),
            "plantvillage_val_accuracy": float(v1_pv["accuracy"]),
            "plantvillage_val_macro_f1": v1_pv_f1,
        },
        "v2": {
            "plantdoc_val_accuracy": v2_pd_acc,
            "plantdoc_val_macro_f1": float(v2_pd["macro_f1"]),
            "plantvillage_val_accuracy": float(v2_pv["accuracy"]),
            "plantvillage_val_macro_f1": v2_pv_f1,
        },
        "deltas": {
            "plantdoc_val_accuracy_delta": round(pd_delta, 6),
            "plantvillage_val_macro_f1_delta": round(v2_pv_f1 - v1_pv_f1, 6),
        },
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint reading v1 & v2 val_by_source.json and writing decision_v2.json."""
    parser = argparse.ArgumentParser(description="Apply pre-registered v1 vs v2 decision rule.")
    parser.add_argument("--v1", required=True, help="Path to v1 val_by_source.json.")
    parser.add_argument("--v2", required=True, help="Path to v2 val_by_source.json.")
    parser.add_argument("--out", default="decision_v2.json", help="Output decision JSON path.")
    args = parser.parse_args(argv)

    v1_payload = json.loads(Path(args.v1).read_text(encoding="utf-8"))
    v2_payload = json.loads(Path(args.v2).read_text(encoding="utf-8"))
    result = decide_v2_deployment(v1_payload, v2_payload)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print(f"v1 PlantDoc val acc:      {result['v1']['plantdoc_val_accuracy']:.6f}")
    print(f"v2 PlantDoc val acc:      {result['v2']['plantdoc_val_accuracy']:.6f}")
    print(f"PlantDoc gain delta:      {result['deltas']['plantdoc_val_accuracy_delta']:+.6f} "
          f"(required >= {result['rule']['required_plantdoc_val_accuracy_gain']:.2f}; "
          f"target >= {result['rule']['required_plantdoc_val_accuracy']:.6f}) -> "
          f"{result['checks']['passes_plantdoc_gain']}")
    print(f"v1 PlantVillage val F1:   {result['v1']['plantvillage_val_macro_f1']:.6f}")
    print(f"v2 PlantVillage val F1:   {result['v2']['plantvillage_val_macro_f1']:.6f} "
          f"(required >= {result['rule']['min_plantvillage_val_macro_f1']:.4f}) -> "
          f"{result['checks']['passes_plantvillage_floor']}")
    print(f"Decision: {result['decision']} (deploy {result['deploy_version']})")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
