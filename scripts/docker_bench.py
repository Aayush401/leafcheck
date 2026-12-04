"""Benchmark the LeafCheck Docker container under constrained CPU and RAM limits."""

from __future__ import annotations

import argparse
import io
import json
import random
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from uuid import uuid4

from PIL import Image, ImageDraw

CONTAINER_NAME = "leafcheck-bench"
_UNIT_TO_MIB = {
    "b": 1.0 / (1024.0 * 1024.0),
    "kib": 1.0 / 1024.0,
    "mib": 1.0,
    "gib": 1024.0,
    "tib": 1024.0 * 1024.0,
    "kb": 1000.0 / (1024.0 * 1024.0),
    "mb": (1000.0**2) / (1024.0**2),
    "gb": (1000.0**3) / (1024.0**2),
    "tb": (1000.0**4) / (1024.0**2),
}
_MEM_TOKEN_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([a-zA-Z]+)\s*$")


class DockerNotAvailableError(RuntimeError):
    """Raised when Docker CLI is missing or the Docker daemon is not running."""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line benchmark arguments."""
    parser = argparse.ArgumentParser(
        description="Benchmark LeafCheck Docker image under CPU/memory limits."
    )
    parser.add_argument("--cpus", type=float, default=0.1)
    parser.add_argument("--memory", default="512m")
    parser.add_argument("--image", default="leafcheck:local")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--requests", type=int, default=20)
    return parser.parse_args(argv)


def parse_mem_usage_mb(mem_usage: str) -> float:
    """Parse Docker stats MemUsage string (e.g. '95.3MiB / 512MiB') into MiB."""
    used_part = mem_usage.split("/", 1)[0].strip()
    match = _MEM_TOKEN_RE.match(used_part)
    if not match:
        raise ValueError(f"Could not parse Docker MemUsage token: {mem_usage!r}")
    value = float(match.group(1))
    unit = match.group(2).lower()
    if unit not in _UNIT_TO_MIB:
        raise ValueError(f"Unknown memory unit {match.group(2)!r} in {mem_usage!r}")
    return value * _UNIT_TO_MIB[unit]


def percentile(values: Sequence[float], q: float) -> float:
    """Compute linear-interpolated percentile q in [0, 100] with standard library only."""
    if not values:
        raise ValueError("percentile() requires at least one value.")
    if q < 0.0 or q > 100.0:
        raise ValueError(f"q must be in [0, 100], got {q}.")
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * (q / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def build_multipart_body(
    field_name: str,
    filename: str,
    content: bytes,
    *,
    content_type: str = "image/jpeg",
    boundary: str | None = None,
) -> tuple[bytes, str]:
    """Build a multipart/form-data HTTP request body and its Content-Type header."""
    bnd = boundary or uuid4().hex
    parts = [
        f"--{bnd}\r\n".encode("ascii"),
        (
            f'Content-Disposition: form-data; name="{field_name}"; '
            f'filename="{filename}"\r\n'
        ).encode(),
        f"Content-Type: {content_type}\r\n\r\n".encode("ascii"),
        content,
        f"\r\n--{bnd}--\r\n".encode("ascii"),
    ]
    return b"".join(parts), f"multipart/form-data; boundary={bnd}"


def generate_synthetic_leaf_jpeg(
    width: int = 640,
    height: int = 480,
    *,
    seed: int = 42,
) -> bytes:
    """Generate a synthetic noisy green-gradient 640x480 JPEG with brown leaf-like spots."""
    rng = random.Random(seed)
    base_w, base_h = max(16, width // 4), max(16, height // 4)
    raw = bytearray(base_w * base_h * 3)
    idx = 0
    for y in range(base_h):
        yf = y / max(1, base_h - 1)
        for x in range(base_w):
            xf = x / max(1, base_w - 1)
            noise = rng.randint(-18, 18)
            r = max(0, min(255, int(35 + 45 * xf + noise)))
            g = max(0, min(255, int(95 + 85 * yf + noise)))
            b = max(0, min(255, int(25 + 30 * (1.0 - xf) + noise)))
            raw[idx] = r
            raw[idx + 1] = g
            raw[idx + 2] = b
            idx += 3

    resample_bilinear = getattr(Image, "Resampling", Image).BILINEAR
    img = Image.frombytes("RGB", (base_w, base_h), bytes(raw)).resize(
        (width, height), resample_bilinear
    )
    draw = ImageDraw.Draw(img)
    for _ in range(14):
        cx = rng.randint(width // 6, width * 5 // 6)
        cy = rng.randint(height // 6, height * 5 // 6)
        rx = rng.randint(12, 38)
        ry = rng.randint(10, 30)
        tone = rng.randint(-15, 15)
        draw.ellipse(
            (cx - rx, cy - ry, cx + rx, cy + ry),
            fill=(110 + tone, 72 + tone, 38 + tone),
        )

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _run_docker(args: list[str], *, check: bool = True, timeout: float = 30.0) -> subprocess.CompletedProcess[str]:
    """Run a docker CLI command with clear daemon/installation error reporting."""
    try:
        proc = subprocess.run(
            ["docker", *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise DockerNotAvailableError(
            "Docker CLI not found on PATH. Install/start Docker Desktop before benchmarking."
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise DockerNotAvailableError(f"Docker command timed out: docker {' '.join(args)}") from exc

    if check and proc.returncode != 0:
        msg = (proc.stderr or proc.stdout).strip()
        if "cannot connect to the docker daemon" in msg.lower() or "is the docker daemon running" in msg.lower():
            raise DockerNotAvailableError(
                f"Docker daemon does not appear to be running: {msg}"
            )
        raise RuntimeError(f"Command failed (`docker {' '.join(args)}`): {msg}")
    return proc


def _read_cgroup_peak_mib(container_name: str) -> tuple[float | None, str | None]:
    """Read cgroup memory peak (v2 memory.peak or v1 memory.max_usage_in_bytes)."""
    candidates = (
        "/sys/fs/cgroup/memory.peak",
        "/sys/fs/cgroup/memory/memory.max_usage_in_bytes",
        "/sys/fs/cgroup/memory.max_usage_in_bytes",
    )
    for cgroup_path in candidates:
        res = _run_docker(["exec", container_name, "cat", cgroup_path], check=False, timeout=5.0)
        if res.returncode == 0:
            raw = res.stdout.strip()
            if raw.isdigit():
                return int(raw) / (1024.0 * 1024.0), cgroup_path
    return None, None


def _build_local_opener() -> urllib.request.OpenerDirector:
    """Build a urllib opener bypassing system HTTP proxies for 127.0.0.1."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def evaluate_bench_failures(
    *,
    oom_killed: bool,
    health_ready: bool,
    predict_statuses: Sequence[int],
    ui_status: int = 200,
) -> list[str]:
    """Return failure reasons if OOMKilled, /health never ready, or /predict returned non-200."""
    reasons: list[str] = []
    if not health_ready:
        reasons.append("Container /health never returned HTTP 200 within timeout.")
    if oom_killed:
        reasons.append("Container was OOMKilled (State.OOMKilled=true).")
    bad_predict = [s for s in predict_statuses if s != 200]
    if bad_predict:
        reasons.append(f"/predict returned non-200 status code(s): {bad_predict}")
    if health_ready and ui_status != 200:
        reasons.append(f"GET / returned non-200 status code: {ui_status}")
    return reasons


def _http_get(opener: urllib.request.OpenerDirector, url: str, timeout: float = 10.0) -> tuple[int, float]:
    t0 = time.perf_counter()
    try:
        with opener.open(url, timeout=timeout) as resp:
            resp.read()
            return int(resp.status), time.perf_counter() - t0
    except urllib.error.HTTPError as exc:
        exc.read()
        return int(exc.code), time.perf_counter() - t0


def _http_post_predict(
    opener: urllib.request.OpenerDirector,
    url: str,
    jpg_bytes: bytes,
    timeout: float = 60.0,
) -> tuple[int, float, float | None]:
    body, ctype = build_multipart_body("file", "synthetic_leaf.jpg", jpg_bytes)
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": ctype},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with opener.open(req, timeout=timeout) as resp:
            status = int(resp.status)
            raw_json = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        wall_sec = time.perf_counter() - t0
        exc.read()
        return int(exc.code), wall_sec, None
    wall_sec = time.perf_counter() - t0
    payload = json.loads(raw_json)
    srv_ms = payload.get("latency_ms")
    return status, wall_sec, (float(srv_ms) if srv_ms is not None else None)


def main(argv: list[str] | None = None) -> int:
    """Run constrained Docker container benchmark and save JSON summary."""
    args = parse_args(argv)
    if args.requests < 1:
        print("Error: --requests must be >= 1.", file=sys.stderr)
        return 1

    try:
        info = _run_docker(["info", "--format", "{{.ServerVersion}}"], check=False, timeout=10.0)
        if info.returncode != 0:
            detail = (info.stderr or info.stdout).strip()
            raise DockerNotAvailableError(
                f"Docker daemon is not running or unreachable ({detail}). Start Docker Desktop first."
            )
    except DockerNotAvailableError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    cpus_str = f"{args.cpus:g}"
    base_url = f"http://127.0.0.1:{args.port}"
    opener = _build_local_opener()
    jpg_bytes = generate_synthetic_leaf_jpeg(640, 480, seed=42)

    # Remove any stale benchmark container.
    _run_docker(["rm", "-f", CONTAINER_NAME], check=False, timeout=15.0)

    stop_event = threading.Event()
    stats_samples_mib: list[float] = []

    def _stats_sampler() -> None:
        while not stop_event.is_set():
            res = _run_docker(
                ["stats", CONTAINER_NAME, "--no-stream", "--format", "{{.MemUsage}}"],
                check=False,
                timeout=10.0,
            )
            if res.returncode == 0 and res.stdout.strip():
                try:
                    stats_samples_mib.append(parse_mem_usage_mb(res.stdout.strip()))
                except ValueError:
                    pass
            stop_event.wait(1.0)

    sampler_thread = threading.Thread(target=_stats_sampler, daemon=True)

    try:
        run_args = [
            "run",
            "-d",
            "--name",
            CONTAINER_NAME,
            "--cpus",
            cpus_str,
            "--memory",
            args.memory,
            "--memory-swap",
            args.memory,
            "-p",
            f"{args.port}:8000",
            args.image,
        ]
        _run_docker(run_args, check=True, timeout=30.0)

        t_boot = time.perf_counter()
        startup_sec: float | None = None
        while time.perf_counter() - t_boot < 300.0:
            state_res = _run_docker(
                ["inspect", CONTAINER_NAME, "--format", "{{.State.Running}} {{.State.ExitCode}}"],
                check=False,
                timeout=5.0,
            )
            if state_res.returncode == 0 and state_res.stdout.strip().startswith("false"):
                logs = _run_docker(["logs", CONTAINER_NAME], check=False, timeout=5.0)
                raise RuntimeError(
                    f"Container exited during startup ({state_res.stdout.strip()}):\n{logs.stderr or logs.stdout}"
                )
            try:
                status, _ = _http_get(opener, f"{base_url}/health", timeout=5.0)
                if status == 200:
                    startup_sec = time.perf_counter() - t_boot
                    break
            except (urllib.error.URLError, TimeoutError, OSError):
                time.sleep(0.5)

        if startup_sec is None:
            print("Error: Timed out after 300s waiting for GET /health == 200.", file=sys.stderr)
            return 1

        ui_status, ui_sec = _http_get(opener, f"{base_url}/", timeout=30.0)

        sampler_thread.start()
        predict_statuses: list[int] = []
        cold_status, cold_wall_sec, cold_srv_ms = _http_post_predict(
            opener, f"{base_url}/predict", jpg_bytes
        )
        predict_statuses.append(cold_status)
        warm_wall_secs: list[float] = []
        warm_srv_mss: list[float] = []
        for _ in range(args.requests):
            w_status, w_sec, s_ms = _http_post_predict(opener, f"{base_url}/predict", jpg_bytes)
            predict_statuses.append(w_status)
            warm_wall_secs.append(w_sec)
            if s_ms is not None:
                warm_srv_mss.append(s_ms)

        stop_event.set()
        sampler_thread.join(timeout=5.0)

        cgroup_peak_mib, cgroup_source = _read_cgroup_peak_mib(CONTAINER_NAME)

        _run_docker(["stop", CONTAINER_NAME], check=False, timeout=20.0)
        inspect_res = _run_docker(
            ["inspect", CONTAINER_NAME, "--format", "{{.State.OOMKilled}} {{.State.ExitCode}}"],
            check=False,
            timeout=10.0,
        )
        oom_killed = False
        exit_code: int | None = None
        if inspect_res.returncode == 0 and inspect_res.stdout.strip():
            parts = inspect_res.stdout.strip().split()
            oom_killed = parts[0].lower() == "true"
            if len(parts) > 1:
                try:
                    exit_code = int(parts[1])
                except ValueError:
                    exit_code = None

        img_ls = _run_docker(
            ["image", "ls", args.image, "--format", "{{.Size}}"],
            check=False,
            timeout=10.0,
        )
        image_size = img_ls.stdout.strip() if img_ls.returncode == 0 else "unknown"

        all_walls = [cold_wall_sec, *warm_wall_secs]
        all_srv = ([cold_srv_ms] if cold_srv_ms is not None else []) + warm_srv_mss
        max_stats_mib = max(stats_samples_mib) if stats_samples_mib else None

        report: dict[str, Any] = {
            "image": args.image,
            "image_size": image_size,
            "limits": {"cpus": args.cpus, "memory": args.memory},
            "startup_sec": round(startup_sec, 3),
            "ui_get_root": {"status": ui_status, "wall_sec": round(ui_sec, 4)},
            "requests": {"cold": 1, "warm": args.requests, "total": 1 + args.requests},
            "predict_wall_sec": {
                "cold": round(cold_wall_sec, 4),
                "median": round(percentile(all_walls, 50), 4),
                "p95": round(percentile(all_walls, 95), 4),
                "max": round(max(all_walls), 4),
                "warm_median": round(percentile(warm_wall_secs, 50), 4),
                "warm_p95": round(percentile(warm_wall_secs, 95), 4),
            },
            "server_latency_ms": {
                "cold": round(cold_srv_ms, 2) if cold_srv_ms is not None else None,
                "median": round(percentile(all_srv, 50), 2) if all_srv else None,
                "p95": round(percentile(all_srv, 95), 2) if all_srv else None,
                "max": round(max(all_srv), 2) if all_srv else None,
            },
            "memory": {
                "docker_stats_max_mib": round(max_stats_mib, 2) if max_stats_mib is not None else None,
                "docker_stats_samples": len(stats_samples_mib),
                "cgroup_peak_mib": round(cgroup_peak_mib, 2) if cgroup_peak_mib is not None else None,
                "cgroup_peak_path": cgroup_source,
            },
            "container_state": {"oom_killed": oom_killed, "exit_code": exit_code},
        }

        out_dir = Path("reports/docker")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"bench_{cpus_str}cpu.json"
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        print("=== Docker Container Benchmark Summary ===")
        print(f"Image: {args.image} (size: {image_size}) | Limits: cpus={cpus_str}, memory={args.memory}")
        print(f"Startup until /health == 200: {startup_sec:.2f} s")
        print(f"UI GET /: status={ui_status} ({ui_sec:.3f} s)")
        print(
            f"/predict wall seconds (n={1 + args.requests}): "
            f"cold={cold_wall_sec:.3f}s | median={report['predict_wall_sec']['median']:.3f}s | "
            f"p95={report['predict_wall_sec']['p95']:.3f}s | max={report['predict_wall_sec']['max']:.3f}s"
        )
        print(
            f"Server latency_ms: cold={report['server_latency_ms']['cold']} | "
            f"median={report['server_latency_ms']['median']} | "
            f"p95={report['server_latency_ms']['p95']}"
        )
        print(
            f"Memory peak: docker_stats_max={report['memory']['docker_stats_max_mib']} MiB | "
            f"cgroup_peak={report['memory']['cgroup_peak_mib']} MiB ({cgroup_source})"
        )
        print(f"Container exit: OOMKilled={oom_killed}, ExitCode={exit_code}")
        print(f"Wrote {out_path}")

        failures = evaluate_bench_failures(
            oom_killed=oom_killed,
            health_ready=True,
            predict_statuses=predict_statuses,
            ui_status=ui_status,
        )
        if failures:
            for msg in failures:
                print(f"FAIL: {msg}", file=sys.stderr)
            return 1
        return 0
    except (DockerNotAvailableError, urllib.error.URLError, TimeoutError, RuntimeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        stop_event.set()
        if sampler_thread.is_alive():
            sampler_thread.join(timeout=2.0)
        _run_docker(["rm", "-f", CONTAINER_NAME], check=False, timeout=15.0)


if __name__ == "__main__":
    raise SystemExit(main())
