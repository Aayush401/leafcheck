"""Export Stage 4 checkpoints to ONNX and benchmark parity, latency, size, and peak RSS."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath
from typing import Any

NUM_CLASSES = 38
PARITY_SAMPLE_COUNT = 64
WARMUP_RUNS = 20
TIMED_RUNS = 200
RSS_INFERENCE_RUNS = 20
BASELINE_RSS_TOKEN = "__baseline__"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Export ONNX models and benchmark parity, CPU latency, size, and RSS."
    )
    parser.add_argument("--runs-root", default="runs/sweep")
    parser.add_argument("--manifest", default="manifests/splits_v2.csv")
    parser.add_argument("--img-dir", default="data/plantvillage")
    parser.add_argument("--out", default="reports/stage4")
    parser.add_argument(
        "--measure-rss",
        default=None,
        help="Internal subprocess mode: measure peak RSS in MB for ONNX path or '__baseline__'.",
    )
    return parser.parse_args(argv)


def _get_peak_rss_mb() -> float:
    """Return process peak RSS in MB (using ru_maxrss in KB on Linux)."""
    if sys.platform.startswith("linux"):
        import resource

        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    if sys.platform == "darwin":
        import resource

        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0)
    return 0.0


def _get_cpu_model() -> str:
    """Read CPU model name from /proc/cpuinfo on Linux, else platform processor."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                _, val = line.split(":", 1)
                name = val.strip()
                if name:
                    return name
    return platform.processor() or platform.machine() or "unknown"


def _make_ort_session(onnx_path: Path) -> Any:
    """Create a single-threaded CPU onnxruntime InferenceSession with ORT_ENABLE_ALL."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])


def _run_measure_rss_mode(target: str) -> None:
    """Measure peak RSS in a clean subprocess (either baseline imports or 20 ONNX runs)."""
    import numpy as np
    import onnxruntime as ort
    from PIL import Image

    _ = (Image.__name__, ort.__version__)

    if target == BASELINE_RSS_TOKEN:
        print(f"{_get_peak_rss_mb():.3f}")
        return

    session = _make_ort_session(Path(target))
    dummy = np.zeros((1, 3, 224, 224), dtype=np.float32)
    for _ in range(RSS_INFERENCE_RUNS):
        session.run(["logits"], {"image": dummy})
    print(f"{_get_peak_rss_mb():.3f}")


def _measure_rss_subprocess(target: str) -> float:
    """Spawn a separate subprocess of this script to measure peak RSS in MB."""
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--measure-rss", target],
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    return float(lines[-1])


def _export_onnx(model: Any, onnx_path: Path) -> str:
    """Export CPU eval model to opset-18 ONNX, falling back to dynamo=False if needed."""
    import onnx
    import torch

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, 224, 224, dtype=torch.float32)
    export_kwargs: dict[str, Any] = {
        "export_params": True,
        "opset_version": 18,
        "input_names": ["image"],
        "output_names": ["logits"],
        "dynamic_axes": {"image": {0: "batch"}, "logits": {0: "batch"}},
    }

    exporter = "default"
    try:
        torch.onnx.export(model, dummy, str(onnx_path), **export_kwargs)
    except (
        RuntimeError,
        ValueError,
        TypeError,
        AssertionError,
        ImportError,
        OSError,
        NotImplementedError,
    ) as exc:
        print(f"Default torch.onnx.export failed ({exc}); retrying with dynamo=False.")
        exporter = "dynamo=False"
        torch.onnx.export(model, dummy, str(onnx_path), dynamo=False, **export_kwargs)

    onnx.checker.check_model(str(onnx_path))
    return exporter


def _load_parity_batch(manifest_path: str, img_dir: Path) -> Any:
    """Load and preprocess 64 evenly spaced validation images (never test)."""
    import numpy as np
    from PIL import Image

    from leafcheck.preprocess import preprocess_pil
    from leafcheck.trainutils import load_manifest

    # SAFETY: test set is reserved for Stage 5
    val_rows = load_manifest(manifest_path, splits="val")
    assert all(r["split"] == "val" for r in val_rows)
    if not val_rows:
        raise RuntimeError(f"No validation rows found in {manifest_path}.")

    step = max(1, len(val_rows) // PARITY_SAMPLE_COUNT)
    sampled = val_rows[::step][:PARITY_SAMPLE_COUNT]
    arrays: list[np.ndarray] = []
    for row in sampled:
        img_path = img_dir.joinpath(*PurePosixPath(row["path"]).parts)
        with Image.open(img_path) as img:
            arrays.append(preprocess_pil(img))
    return np.stack(arrays, axis=0).astype(np.float32, copy=False)


def main(argv: list[str] | None = None) -> None:
    """Export all sweep checkpoints to ONNX, verify parity, and benchmark latency & RSS."""
    args = parse_args(argv)
    if args.measure_rss is not None:
        _run_measure_rss_mode(args.measure_rss)
        return

    src_dir = Path(__file__).resolve().parents[1] / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    import numpy as np
    import onnxruntime as ort
    import timm
    import torch

    runs_root = Path(args.runs_root)
    run_dirs = sorted(
        p for p in runs_root.iterdir() if p.is_dir() and (p / "best.pt").is_file()
    )
    if not run_dirs:
        raise RuntimeError(f"No run folders containing best.pt found under {runs_root}.")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    val_batch = _load_parity_batch(args.manifest, Path(args.img_dir))
    val_tensor = torch.from_numpy(val_batch)
    cpu_model = _get_cpu_model()
    ort_version = ort.__version__
    rss_baseline_mb = _measure_rss_subprocess(BASELINE_RSS_TOKEN)

    results: list[dict[str, Any]] = []

    for run_dir in run_dirs:
        run_name = run_dir.name
        summary_path = run_dir / "train_summary.json"
        if not summary_path.is_file():
            raise RuntimeError(f"Missing train_summary.json in {run_dir}.")

        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        model_name = str(summary["args"]["model"])
        seed = int(summary["seed"])

        ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
        model = timm.create_model(model_name, pretrained=False, num_classes=NUM_CLASSES)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        model.cpu()

        onnx_path = out_dir / f"{run_name}.onnx"
        exporter = _export_onnx(model, onnx_path)
        onnx_mb = onnx_path.stat().st_size / (1024.0 * 1024.0)

        with torch.no_grad():
            torch_logits = model(val_tensor).numpy()

        session = _make_ort_session(onnx_path)
        ort_logits = session.run(["logits"], {"image": val_batch})[0]
        abs_diff = np.abs(torch_logits - ort_logits)
        max_abs_diff = float(np.max(abs_diff))
        mean_abs_diff = float(np.mean(abs_diff))
        argmax_agree = float(
            np.mean(np.argmax(torch_logits, axis=1) == np.argmax(ort_logits, axis=1))
        )

        if argmax_agree < 1.0 or max_abs_diff > 1e-3:
            print(
                f"WARNING: Parity check flagged {run_name}: "
                f"argmax_agree={argmax_agree:.4f}, max_abs_diff={max_abs_diff:.6f}",
                file=sys.stderr,
            )

        single_input = val_batch[:1]
        for _ in range(WARMUP_RUNS):
            session.run(["logits"], {"image": single_input})

        times_ms: list[float] = []
        for _ in range(TIMED_RUNS):
            t0 = time.perf_counter()
            session.run(["logits"], {"image": single_input})
            times_ms.append((time.perf_counter() - t0) * 1000.0)

        lat_median = float(np.percentile(times_ms, 50))
        lat_p95 = float(np.percentile(times_ms, 95))
        rss_mb = _measure_rss_subprocess(str(onnx_path))

        row = {
            "run": run_name,
            "model": model_name,
            "seed": seed,
            "onnx_mb": round(onnx_mb, 3),
            "exporter": exporter,
            "max_abs_diff": f"{max_abs_diff:.6e}",
            "mean_abs_diff": f"{mean_abs_diff:.6e}",
            "argmax_agree": round(argmax_agree, 4),
            "latency_median_ms": round(lat_median, 3),
            "latency_p95_ms": round(lat_p95, 3),
            "rss_mb": round(rss_mb, 2),
            "rss_baseline_mb": round(rss_baseline_mb, 2),
            "cpu_model": cpu_model,
            "ort_version": ort_version,
        }
        results.append(row)
        print(
            f"[BENCH] {run_name}: onnx={row['onnx_mb']:.2f} MB ({exporter}) | "
            f"agree={row['argmax_agree']:.4f} max_diff={max_abs_diff:.2e} | "
            f"med={row['latency_median_ms']:.2f}ms p95={row['latency_p95_ms']:.2f}ms | "
            f"rss={row['rss_mb']:.1f}MB (base={row['rss_baseline_mb']:.1f}MB)"
        )

    csv_path = out_dir / "bench_results.csv"
    fieldnames = [
        "run",
        "model",
        "seed",
        "onnx_mb",
        "exporter",
        "max_abs_diff",
        "mean_abs_diff",
        "argmax_agree",
        "latency_median_ms",
        "latency_p95_ms",
        "rss_mb",
        "rss_baseline_mb",
        "cpu_model",
        "ort_version",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"\nCPU: {cpu_model} | onnxruntime: {ort_version}")
    print(f"Wrote {len(results)} rows to {csv_path}")


if __name__ == "__main__":
    main()
