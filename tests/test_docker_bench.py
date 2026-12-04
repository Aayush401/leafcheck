"""Unit tests for pure helper functions in scripts/docker_bench.py (no Docker daemon)."""

from __future__ import annotations

import importlib.util
import io
from pathlib import Path

import pytest
from PIL import Image


def _load_docker_bench():
    path = Path(__file__).resolve().parents[1] / "scripts" / "docker_bench.py"
    spec = importlib.util.spec_from_file_location("docker_bench", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_parse_mem_usage_mb_units() -> None:
    """parse_mem_usage_mb handles MiB, GiB, KiB, and MB strings accurately."""
    mod = _load_docker_bench()
    assert mod.parse_mem_usage_mb("95.3MiB / 512MiB") == pytest.approx(95.3)
    assert mod.parse_mem_usage_mb("1.2GiB / 2GiB") == pytest.approx(1.2 * 1024.0)
    assert mod.parse_mem_usage_mb("512KiB / 512MiB") == pytest.approx(0.5)
    assert mod.parse_mem_usage_mb("100MB / 512MB") == pytest.approx(
        100.0 * (1000.0**2) / (1024.0**2)
    )

    with pytest.raises(ValueError, match="Could not parse"):
        mod.parse_mem_usage_mb("not-a-size / 512MiB")


def test_percentile_interpolation_and_errors() -> None:
    """percentile computes exact median, p95, single-item, and empty errors."""
    mod = _load_docker_bench()
    assert mod.percentile([42.0], 95.0) == pytest.approx(42.0)
    assert mod.percentile([10.0, 20.0, 30.0, 40.0], 50.0) == pytest.approx(25.0)
    assert mod.percentile([0.0, 100.0], 95.0) == pytest.approx(95.0)

    with pytest.raises(ValueError, match="at least one"):
        mod.percentile([], 50.0)


def test_build_multipart_body_and_synthetic_jpeg() -> None:
    """build_multipart_body emits valid headers/bytes and JPEG generator makes 640x480 RGB."""
    mod = _load_docker_bench()
    jpg = mod.generate_synthetic_leaf_jpeg(640, 480, seed=42)
    assert len(jpg) > 5000
    with Image.open(io.BytesIO(jpg)) as img:
        assert img.size == (640, 480)
        assert img.mode == "RGB"

    body, ctype = mod.build_multipart_body("file", "leaf.jpg", b"\xff\xd8\xff", boundary="abc123")
    assert ctype == "multipart/form-data; boundary=abc123"
    assert body.startswith(b"--abc123\r\n")
    assert b'name="file"; filename="leaf.jpg"' in body
    assert b"Content-Type: image/jpeg\r\n\r\n\xff\xd8\xff\r\n--abc123--\r\n" in body


def test_docker_not_available_returns_clean_exit_code(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """main() handles missing/stopped Docker cleanly with exit code 1."""
    mod = _load_docker_bench()

    def _fail_docker(*_args, **_kwargs):
        raise mod.DockerNotAvailableError("Docker daemon is not running.")

    monkeypatch.setattr(mod, "_run_docker", _fail_docker)
    code = mod.main([])
    captured = capsys.readouterr()
    assert code == 1
    assert "Docker daemon is not running" in captured.err


def test_evaluate_bench_failures_rules() -> None:
    """evaluate_bench_failures catches OOMKilled, unready /health, and non-200 /predict."""
    mod = _load_docker_bench()
    assert (
        mod.evaluate_bench_failures(
            oom_killed=False,
            health_ready=True,
            predict_statuses=[200, 200, 200],
            ui_status=200,
        )
        == []
    )

    oom_reasons = mod.evaluate_bench_failures(
        oom_killed=True, health_ready=True, predict_statuses=[200], ui_status=200
    )
    assert any("OOMKilled" in r for r in oom_reasons)

    health_reasons = mod.evaluate_bench_failures(
        oom_killed=False, health_ready=False, predict_statuses=[], ui_status=200
    )
    assert any("/health" in r for r in health_reasons)

    pred_reasons = mod.evaluate_bench_failures(
        oom_killed=False, health_ready=True, predict_statuses=[200, 503, 500], ui_status=200
    )
    assert any("non-200" in r and "503" in r for r in pred_reasons)


def test_main_exits_nonzero_on_oom_or_non200_predict(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """main() returns exit code 1 when container is OOMKilled or /predict returns 503."""
    import subprocess

    mod = _load_docker_bench()
    monkeypatch.chdir(tmp_path)

    def _fake_docker(args: list[str], **_kwargs) -> subprocess.CompletedProcess[str]:
        if args[0] == "info":
            return subprocess.CompletedProcess(args, 0, stdout="26.0.0\n", stderr="")
        if args[0] == "inspect" and "{{.State.OOMKilled}}" in args[-1]:
            return subprocess.CompletedProcess(args, 0, stdout="true 137\n", stderr="")
        if args[0] == "inspect":
            return subprocess.CompletedProcess(args, 0, stdout="true 0\n", stderr="")
        if args[0] == "stats":
            return subprocess.CompletedProcess(args, 0, stdout="490MiB / 512MiB\n", stderr="")
        if args[0] == "exec":
            return subprocess.CompletedProcess(args, 0, stdout="536870912\n", stderr="")
        if args[0] == "image":
            return subprocess.CompletedProcess(args, 0, stdout="520MB\n", stderr="")
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    monkeypatch.setattr(mod, "_run_docker", _fake_docker)
    monkeypatch.setattr(mod, "_http_get", lambda *_a, **_k: (200, 0.01))
    monkeypatch.setattr(mod, "_http_post_predict", lambda *_a, **_k: (503, 0.05, None))

    exit_code = mod.main(["--requests", "1"])
    assert exit_code == 1
    assert (tmp_path / "reports" / "docker" / "bench_0.1cpu.json").is_file()
