"""Fast CLI & lock-guard tests for generalised eval_test.py and robustness.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


def _load_script(name: str, rel_path: str):
    path = Path(__file__).resolve().parents[1] / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_eval_test_cli_args_and_custom_lock_guard(tmp_path: Path) -> None:
    """eval_test supports --manifest/--sources/--lock/--out/--tag and obeys custom --lock."""
    mod = _load_script("eval_test", "scripts/eval_test.py")

    args = mod.parse_args(
        [
            "--model",
            "models/leafcheck_v2_mnv3s_s42.onnx",
            "--manifest",
            "manifests/splits_v3.csv",
            "--sources",
            "plantdoc",
            "plantvillage",
            "--lock",
            str(tmp_path / "lock_v2.json"),
            "--out",
            str(tmp_path / "out_v2"),
            "--tag",
            "v2",
        ]
    )
    assert args.manifest == "manifests/splits_v3.csv"
    assert args.sources == ["plantdoc", "plantvillage"]
    assert args.tag == "v2"
    assert mod._normalize_sources_filter(["all"]) is None
    assert mod._normalize_sources_filter(["plantdoc"]) == {"plantdoc"}
    assert mod._normalize_sources_filter(["plantvillage,plantdoc"]) == {
        "plantvillage",
        "plantdoc",
    }

    custom_lock = tmp_path / "lock_v2.json"
    custom_lock.write_text('{"locked": true}\n', encoding="utf-8")
    with pytest.raises(RuntimeError, match="already evaluated"):
        mod.main(["--lock", str(custom_lock), "--out", str(tmp_path / "out_v2")])


def test_robustness_test_pred_is_optional_and_accepts_v3_manifest() -> None:
    """robustness.parse_args defaults --test-pred to None and accepts manifests/splits_v3.csv."""
    mod = _load_script("robustness", "scripts/robustness.py")
    default_args = mod.parse_args([])
    assert default_args.test_pred is None

    v3_args = mod.parse_args(
        [
            "--model",
            "models/leafcheck_v2_mnv3s_s42.onnx",
            "--manifest",
            "manifests/splits_v3.csv",
            "--out",
            "reports/v2",
        ]
    )
    assert v3_args.manifest == "manifests/splits_v3.csv"
    assert v3_args.test_pred is None
