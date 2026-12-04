"""Unit tests for scripts/bench_onnx.py pure helper functions."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


def _load_bench_onnx():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "bench_onnx.py"
    spec = importlib.util.spec_from_file_location("bench_onnx", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_parse_proc_status_memory_mb_sample() -> None:
    """parse_proc_status_memory_mb parses VmHWM and VmRSS in kB accurately to MB."""
    mod = _load_bench_onnx()
    sample = (
        "Name:\tpython3\n"
        "State:\tR (running)\n"
        "VmPeak:\t  210000 kB\n"
        "VmSize:\t  195000 kB\n"
        "VmHWM:\t  131072 kB\n"
        "VmRSS:\t  102400 kB\n"
        "Threads:\t1\n"
    )
    res = mod.parse_proc_status_memory_mb(sample)
    assert res["vm_hwm_mb"] == pytest.approx(128.0)
    assert res["vm_rss_mb"] == pytest.approx(100.0)


def test_parse_proc_status_memory_mb_missing_field_raises() -> None:
    """Missing VmHWM or VmRSS must raise ValueError."""
    mod = _load_bench_onnx()
    with pytest.raises(ValueError, match="Missing"):
        mod.parse_proc_status_memory_mb("Name:\tpython3\nVmRSS:\t10240 kB\n")


def test_bench_onnx_does_not_use_resource_getrusage() -> None:
    """Ensure resource.getrusage is no longer used anywhere in bench_onnx.py."""
    script_text = (Path(__file__).resolve().parents[1] / "scripts" / "bench_onnx.py").read_text(
        encoding="utf-8"
    )
    assert "getrusage" not in script_text
