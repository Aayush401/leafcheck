"""Measure indicative server RSS under 10 /predict calls and 1 Gradio UI GET /."""

from __future__ import annotations

import io
import socket
import subprocess
import sys
import time

import httpx
import numpy as np
import psutil
from PIL import Image


def _pick_free_port() -> int:
    """Pick an unused local TCP port for the temporary server subprocess."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _make_sample_png_bytes(seed: int) -> bytes:
    """Create a synthetic non-uniform 256x256 RGB PNG image in memory."""
    rng = np.random.default_rng(seed)
    arr = rng.integers(30, 225, size=(256, 256, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _total_rss_mb(proc: psutil.Process) -> float:
    """Sum current RSS in MB for proc and any live child processes."""
    total_bytes = proc.memory_info().rss
    for child in proc.children(recursive=True):
        try:
            total_bytes += child.memory_info().rss
        except psutil.NoSuchProcess:
            continue
    return total_bytes / (1024.0 * 1024.0)


def main() -> int:
    """Start uvicorn in a subprocess, exercise /predict and /, and report peak RSS."""
    port = _pick_free_port()
    base_url = f"http://127.0.0.1:{port}"
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "--factory",
        "leafcheck.api:create_app",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    ps_proc = psutil.Process(proc.pid)
    peak_rss_mb = 0.0

    try:
        with httpx.Client(base_url=base_url, timeout=15.0, trust_env=False) as client:
            deadline = time.monotonic() + 25.0
            ready = False
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    stderr_text = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
                    raise RuntimeError(f"Server exited early ({proc.returncode}):\n{stderr_text}")
                try:
                    peak_rss_mb = max(peak_rss_mb, _total_rss_mb(ps_proc))
                    resp = client.get("/health")
                    if resp.status_code == 200:
                        ready = True
                        break
                except httpx.RequestError:
                    pass
                time.sleep(0.25)

            if not ready:
                raise TimeoutError("Timed out waiting for /health to respond 200.")

            ui_resp = client.get("/")
            if ui_resp.status_code != 200:
                raise RuntimeError(f"GET / returned {ui_resp.status_code}")
            peak_rss_mb = max(peak_rss_mb, _total_rss_mb(ps_proc))

            for i in range(10):
                img_bytes = _make_sample_png_bytes(seed=100 + i)
                pred_resp = client.post(
                    "/predict",
                    files={"file": (f"sample_{i}.png", img_bytes, "image/png")},
                )
                if pred_resp.status_code != 200:
                    raise RuntimeError(f"POST /predict #{i} failed: {pred_resp.status_code} {pred_resp.text}")
                peak_rss_mb = max(peak_rss_mb, _total_rss_mb(ps_proc))

            print(f"Loaded UI GET /: {ui_resp.status_code} ({len(ui_resp.content)} bytes)")
            print("Sent 10 POST /predict requests: all 200 OK")
            print(f"Peak server RSS (psutil): {peak_rss_mb:.2f} MB")
            print("indicative only (Windows); the real number comes from Docker in Stage 10")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        if proc.stderr is not None:
            proc.stderr.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
