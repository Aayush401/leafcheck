# Running LeafCheck in Docker

The container packages **only the v2 ONNX model** (`models/leafcheck_v2_mnv3s_s42.onnx`, `models/app_config.json`, `models/labels.json`) on `python:3.11-slim` with no PyTorch, no dev packages, and a non-root user (`appuser`).

## Build & Run

```bash
docker build -t leafcheck:local .
docker run --rm -p 8000:8000 leafcheck:local
```

Then open http://127.0.0.1:8000/ (Gradio UI), http://127.0.0.1:8000/docs (OpenAPI), or `http://127.0.0.1:8000/health`.

If your host uses another port (such as Render setting `PORT`), pass `-e PORT=10000 -p 10000:10000`.

## Constrained Benchmark (0.1 CPU / 512 MB RAM Emulation)

Ensure Docker Desktop is running, activate `.venv`, and run:

```powershell
python scripts/docker_bench.py --cpus 0.1 --memory 512m --image leafcheck:local --port 8081 --requests 20
```

This writes `reports/docker/bench_0.1cpu.json` with startup time, UI `GET /` time, cold/warm `/predict` latencies, peak `docker stats` memory, cgroup `memory.peak`, OOM status, and image size.

You can also run an unconstrained or 1.0-CPU comparison:

```powershell
python scripts/docker_bench.py --cpus 1.0 --memory 512m --image leafcheck:local --port 8081 --requests 20
```

## Honest Notes

- **Emulation vs Render:** Docker's `--cpus=0.1` is an **emulation** of Render's free tier (`0.1 CPU / 512 MB RAM`, Render docs checked `3 Dec 2026`), not identical hardware or hypervisor scheduling.
- **Measure on Render directly:** Real cold-start and request latencies must be measured against the deployed Render instance itself.
- **v2 model only:** Only `models/leafcheck_v2_mnv3s_s42.onnx` (`models/app_config.json`) is included in the image; the v1 fallback files (`leafcheck_mnv3s_s42.onnx`, `app_config_v1.json`) are excluded via `.dockerignore`.
