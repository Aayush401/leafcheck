# GitHub Actions CI (`ci.yml`)

The workflow in [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) runs automatically on pushes and pull requests to `main` with read-only permissions (`contents: read`), no secrets, and per-ref concurrency cancellation (`cancel-in-progress: true`).

## What the Two Jobs Do

1. **`test` (`ubuntu-latest`, 15 min timeout):**
   - Checks out the code and sets up Python `3.11` with `pip` caching.
   - Installs runtime + dev dependencies (`requirements-dev.txt`) and registers `leafcheck` cleanly (`pip install -e . --no-deps`).
   - Fails immediately on any lint error (`ruff check .`) or test failure (`pytest -q`).

2. **`docker` (`ubuntu-latest`, `needs: test`, 20 min timeout):**
   - Checks out code, sets up Python `3.11`, and installs `Pillow`.
   - Builds `docker build -t leafcheck:local .`.
   - Runs `python scripts/docker_bench.py --cpus 0.1 --memory 512m --requests 10` (emulating Render's free plan) followed by `--cpus 1 --memory 512m --requests 10` as a baseline comparison.
   - Fails if the container is `OOMKilled`, `/health` never returns `200`, or `/predict` returns a non-`200` HTTP status.
   - Appends both JSON benchmark summaries to `$GITHUB_STEP_SUMMARY` with the disclaimer that `--cpus` only emulates Render's free plan on shared cloud hardware and uploads `reports/docker/` as the `docker-bench` artifact (`if-no-files-found: error`).

## Reading the Run Page & Artifact

- **Workflow Summary:** Open any `CI` run in the repository's **Actions** tab and scroll to **Summary** -> **Docker Constrained Runtime Benchmarks** to see image size, cold startup seconds, Gradio `GET /` time, cold/median/p95/max `/predict` wall time, server `latency_ms`, `docker stats` peak MiB, cgroup `memory.peak`, and `OOMKilled` status side-by-side for `0.1` CPU vs `1` CPU.
- **`docker-bench` Artifact:** At the bottom of the same Summary page under **Artifacts**, download `docker-bench.zip`, which contains the raw `bench_0.1cpu.json` and `bench_1cpu.json` files.
