"""Unit tests for scripts/run_sweep.py skip and resume logic."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


def _load_run_sweep():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_sweep.py"
    spec = importlib.util.spec_from_file_location("run_sweep", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_should_skip_run_checks_train_summary(tmp_path: Path) -> None:
    """should_skip_run returns True only when train_summary.json exists."""
    mod = _load_run_sweep()
    run_dir = tmp_path / "effnet__s42"
    assert not mod.should_skip_run(run_dir)

    run_dir.mkdir()
    (run_dir / "best.pt").write_bytes(b"stub")
    assert not mod.should_skip_run(run_dir)

    (run_dir / "train_summary.json").write_text("{}", encoding="utf-8")
    assert mod.should_skip_run(run_dir)


def test_execute_sweep_skips_done_and_stops_on_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """execute_sweep skips completed runs, runs pending ones, and stops on first failure."""
    mod = _load_run_sweep()
    out_root = tmp_path / "sweep"
    done_dir = mod.run_dir_for(out_root, "m1", 42)
    done_dir.mkdir(parents=True)
    (done_dir / "train_summary.json").write_text("{}", encoding="utf-8")

    calls: list[list[str]] = []

    def fake_run(cmd: list[str], check: bool = False) -> SimpleNamespace:
        _ = check
        calls.append(cmd)
        if "43" in cmd:
            return SimpleNamespace(returncode=2)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(mod.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError, match="m1__s43"):
        mod.execute_sweep(
            manifest="manifests/splits_v2.csv",
            img_dir="data/plantvillage",
            out_root=out_root,
            models=["m1", "m2"],
            seeds=[42, 43, 44],
            epochs=8,
        )

    assert len(calls) == 1
    status = json.loads((out_root / "sweep_status.json").read_text(encoding="utf-8"))
    assert status["counts"] == {"done": 0, "skipped": 1, "failed": 1}
    assert [r["status"] for r in status["runs"]] == ["skipped", "failed"]
