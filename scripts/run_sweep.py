"""Run a resumable multi-model, multi-seed Stage 4 training sweep."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

DEFAULT_MODELS = [
    "efficientnet_b0.ra_in1k",
    "mobilenetv3_small_100.lamb_in1k",
    "mobilenetv3_large_100.ra_in1k",
]
DEFAULT_SEEDS = [42, 43, 44]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run Stage 4 training sweep across models and seeds (resumable)."
    )
    parser.add_argument("--manifest", default="manifests/splits_v2.csv")
    parser.add_argument("--img-dir", default="data/plantvillage")
    parser.add_argument("--out-root", default="runs/sweep")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--epochs", type=int, default=8)
    return parser.parse_args(argv)


def should_skip_run(run_dir: Path) -> bool:
    """Return True if a training run already produced train_summary.json."""
    return (run_dir / "train_summary.json").is_file()


def run_dir_for(out_root: Path, model: str, seed: int) -> Path:
    """Return the canonical run output directory OUT_ROOT/<model>__s<seed>."""
    return out_root / f"{model}__s{seed}"


def _write_status(status_path: Path, payload: dict[str, Any]) -> None:
    """Persist sweep_status.json cleanly."""
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def execute_sweep(
    manifest: str,
    img_dir: str,
    out_root: Path,
    models: list[str],
    seeds: list[int],
    epochs: int,
    train_script: Path | None = None,
) -> dict[str, Any]:
    """Run training subprocesses for every (model, seed), resuming skipped runs."""
    out_root.mkdir(parents=True, exist_ok=True)
    status_path = out_root / "sweep_status.json"
    script_path = train_script or (Path(__file__).resolve().parent / "train.py")

    runs_status: list[dict[str, Any]] = []
    counts = {"done": 0, "skipped": 0, "failed": 0}

    for model in models:
        for seed in seeds:
            run_name = f"{model}__s{seed}"
            run_dir = run_dir_for(out_root, model, seed)

            if should_skip_run(run_dir):
                print(f"[SKIP] {run_name} (train_summary.json already exists)")
                counts["skipped"] += 1
                runs_status.append(
                    {
                        "run": run_name,
                        "model": model,
                        "seed": seed,
                        "out_dir": str(run_dir),
                        "status": "skipped",
                        "elapsed_sec": 0.0,
                    }
                )
                _write_status(status_path, {"counts": counts, "runs": runs_status})
                continue

            cmd = [
                sys.executable,
                str(script_path),
                "--manifest",
                manifest,
                "--img-dir",
                img_dir,
                "--out",
                str(run_dir),
                "--model",
                model,
                "--seed",
                str(seed),
                "--epochs",
                str(epochs),
            ]
            print(f"[RUN] {run_name} -> {' '.join(cmd)}")
            t0 = time.perf_counter()
            proc = subprocess.run(cmd, check=False)
            elapsed = round(time.perf_counter() - t0, 2)

            if proc.returncode != 0:
                counts["failed"] += 1
                runs_status.append(
                    {
                        "run": run_name,
                        "model": model,
                        "seed": seed,
                        "out_dir": str(run_dir),
                        "status": "failed",
                        "elapsed_sec": elapsed,
                        "returncode": proc.returncode,
                    }
                )
                _write_status(status_path, {"counts": counts, "runs": runs_status})
                raise RuntimeError(
                    f"Sweep stopped: run {run_name!r} failed with exit code {proc.returncode} "
                    f"after {elapsed:.2f}s. See {status_path}."
                )

            counts["done"] += 1
            runs_status.append(
                {
                    "run": run_name,
                    "model": model,
                    "seed": seed,
                    "out_dir": str(run_dir),
                    "status": "done",
                    "elapsed_sec": elapsed,
                }
            )
            _write_status(status_path, {"counts": counts, "runs": runs_status})

    summary = {"counts": counts, "runs": runs_status}
    _write_status(status_path, summary)
    return summary


def main(argv: list[str] | None = None) -> None:
    """Parse CLI args and run the model/seed sweep."""
    args = parse_args(argv)
    summary = execute_sweep(
        manifest=args.manifest,
        img_dir=args.img_dir,
        out_root=Path(args.out_root),
        models=args.models,
        seeds=args.seeds,
        epochs=args.epochs,
    )
    print(f"\nSweep finished: {summary['counts']}")


if __name__ == "__main__":
    main()
