"""Fast unit tests (no torch/onnxruntime) for repeat expansion, source metrics, and v2 decision."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from leafcheck.trainutils import compute_metrics_by_source, expand_plantdoc_train_rows


def _load_script_module(name: str, rel_path: str):
    path = Path(__file__).resolve().parents[1] / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_expand_plantdoc_train_rows_repeats_only_plantdoc_train() -> None:
    """PlantDoc train rows repeat N times; PlantVillage and val rows stay 1x."""
    rows = [
        {"path": "pv_tr.jpg", "label": "A", "split": "train", "source": "plantvillage"},
        {"path": "pv_nosrc.jpg", "label": "A", "split": "train"},
        {"path": "pd_tr.jpg", "label": "B", "split": "train", "source": "plantdoc"},
        {"path": "pd_val.jpg", "label": "B", "split": "val", "source": "plantdoc"},
    ]
    out = expand_plantdoc_train_rows(rows, repeat=4)
    paths = [r["path"] for r in out]
    assert paths.count("pv_tr.jpg") == 1
    assert paths.count("pv_nosrc.jpg") == 1
    assert paths.count("pd_tr.jpg") == 4
    assert paths.count("pd_val.jpg") == 1

    with pytest.raises(ValueError, match="repeat must be >= 1"):
        expand_plantdoc_train_rows(rows, repeat=0)


def test_compute_metrics_by_source_uses_present_classes_per_source() -> None:
    """Per-source macro-F1 averages only present classes; combined averages all n_classes."""
    # 4 total classes (0..3).
    # plantvillage has classes 0 and 1 (both 100% accurate -> per-source macro-F1 = 1.0).
    # plantdoc has only class 2 (1/2 correct -> F1 on class 2 = 2/3, ignored absent classes).
    y_true = np.array([0, 1, 2, 2])
    y_pred = np.array([0, 1, 2, 3])
    sources = ["plantvillage", "plantvillage", "plantdoc", "plantdoc"]

    res = compute_metrics_by_source(y_true, y_pred, sources, n_classes=4)
    assert res["combined"]["n"] == 4
    assert res["combined"]["n_classes_present"] == 3
    assert res["combined"]["accuracy"] == pytest.approx(0.75)
    # Combined macro-F1 over ALL 4 classes: (1.0 + 1.0 + 2/3 + 0.0) / 4
    assert res["combined"]["macro_f1"] == pytest.approx((1.0 + 1.0 + 2.0 / 3.0) / 4.0)

    pv = res["by_source"]["plantvillage"]
    assert pv["n"] == 2
    assert pv["n_classes_present"] == 2
    assert pv["accuracy"] == pytest.approx(1.0)
    assert pv["macro_f1"] == pytest.approx(1.0)

    pd = res["by_source"]["plantdoc"]
    assert pd["n"] == 2
    assert pd["n_classes_present"] == 1
    assert pd["accuracy"] == pytest.approx(0.5)
    assert pd["macro_f1"] == pytest.approx(2.0 / 3.0)


@pytest.mark.parametrize(
    ("v1_pd_acc", "v2_pd_acc", "v2_pv_f1", "expected_decision"),
    [
        (0.60, 0.72, 0.9920, "deploy_v2"),  # passes both easily
        (0.60, 0.65, 0.9894, "deploy_v2"),  # exact boundary ties (tests IEEE-754 + 0.05)
        (0.60, 0.6499, 0.9950, "deploy_v1"),  # fails PlantDoc +0.05 gain
        (0.60, 0.75, 0.9893, "deploy_v1"),  # fails PlantVillage 0.9894 floor
        (0.60, 0.62, 0.9800, "deploy_v1"),  # fails both
    ],
)
def test_decide_v2_deployment_rule(
    v1_pd_acc: float,
    v2_pd_acc: float,
    v2_pv_f1: float,
    expected_decision: str,
) -> None:
    """Pre-registered v2 decision rule handles pass, fail-one, fail-both, and exact ties."""
    mod = _load_script_module("decide_v2", "scripts/decide_v2.py")
    v1 = {
        "by_source": {
            "plantdoc": {"accuracy": v1_pd_acc, "macro_f1": 0.55},
            "plantvillage": {"accuracy": 0.9963, "macro_f1": 0.9944},
        }
    }
    v2 = {
        "by_source": {
            "plantdoc": {"accuracy": v2_pd_acc, "macro_f1": 0.62},
            "plantvillage": {"accuracy": 0.9950, "macro_f1": v2_pv_f1},
        }
    }
    out = mod.decide_v2_deployment(v1, v2)
    assert out["decision"] == expected_decision
    assert out["deploy_version"] == ("v2" if expected_decision == "deploy_v2" else "v1")


def test_train_cli_accepts_v2_args_without_loading_torch() -> None:
    """train.parse_args accepts --plantdoc-repeat and --aug presets cleanly."""
    train_mod = _load_script_module("train", "scripts/train.py")
    default_args = train_mod.parse_args([])
    assert default_args.plantdoc_repeat == 1
    assert default_args.aug == "basic"

    v2_args = train_mod.parse_args(
        ["--manifest", "manifests/splits_v3.csv", "--plantdoc-repeat", "4", "--aug", "strong"]
    )
    assert v2_args.plantdoc_repeat == 4
    assert v2_args.aug == "strong"
