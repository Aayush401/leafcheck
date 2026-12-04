"""Export Stage 4 checkpoints to ONNX and benchmark parity, latency, size, and memory."""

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
FIXED_BATCH_SIZE = 1
PARITY_SAMPLE_COUNT = 64
WARMUP_RUNS = 20
TIMED_RUNS = 200
RSS_INFERENCE_RUNS = 20
BASELINE_RSS_TOKEN = "__baseline__"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Export ONNX models and benchmark parity, CPU latency, size, and VmHWM."
    )
    parser.add_argument("--runs-root", default="runs/sweep")
    parser.add_argument("--manifest", default="manifests/splits_v2.csv")
    parser.add_argument("--img-dir", default="data/plantvillage")
    parser.add_argument("--out", default="reports/stage4")
    parser.add_argument(
        "--measure-rss",
        default=None,
        help="Internal subprocess mode: measure VmHWM/VmRSS in MB for ONNX path or '__baseline__'.",
    )
    return parser.parse_args(argv)


def parse_proc_status_memory_mb(status_text: str) -> dict[str, float]:
    """Parse VmHWM and VmRSS from /proc/self/status text and return values in MB."""
    parsed_mb: dict[str, float] = {}
    for line in status_text.splitlines():
        if ":" not in line:
            continue
        key, raw_val = line.split(":", 1)
        key = key.strip()
        if key not in ("VmHWM", "VmRSS"):
            continue
        parts = raw_val.strip().split()
        if not parts:
            continue
        value = float(parts[0])
        unit = parts[1].lower() if len(parts) > 1 else "kb"
        if unit == "kb":
            parsed_mb[key] = value / 1024.0
        elif unit == "mb":
            parsed_mb[key] = value
        elif unit == "b":
            parsed_mb[key] = value / (1024.0 * 1024.0)
        else:
            parsed_mb[key] = value / 1024.0

    missing = [k for k in ("VmHWM", "VmRSS") if k not in parsed_mb]
    if missing:
        raise ValueError(f"Missing {missing} in /proc/self/status content.")

    return {
        "vm_hwm_mb": round(parsed_mb["VmHWM"], 3),
        "vm_rss_mb": round(parsed_mb["VmRSS"], 3),
    }


def _read_proc_self_memory_mb() -> dict[str, float]:
    """Read VmHWM and VmRSS from /proc/self/status on Linux."""
    status_path = Path("/proc/self/status")
    if not status_path.is_file():
        raise RuntimeError(
            "/proc/self/status is unavailable on this OS; Linux is required for VmHWM/VmRSS."
        )
    return parse_proc_status_memory_mb(status_path.read_text(encoding="utf-8"))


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
    """Measure VmHWM and VmRSS in a fresh subprocess and print them as JSON."""
    import numpy as np
    import onnxruntime as ort
    from PIL import Image

    _ = (Image.__name__, ort.__version__)

    if target == BASELINE_RSS_TOKEN:
        print(json.dumps(_read_proc_self_memory_mb()))
        return

    session = _make_ort_session(Path(target))
    dummy = np.zeros((FIXED_BATCH_SIZE, 3, 224, 224), dtype=np.float32)
    for _ in range(RSS_INFERENCE_RUNS):
        session.run(["logits"], {"image": dummy})
    print(json.dumps(_read_proc_self_memory_mb()))


def _measure_rss_subprocess(target: str) -> dict[str, float]:
    """Spawn a fresh subprocess of this script to read VmHWM and VmRSS as JSON."""
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--measure-rss", target],
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    return json.loads(lines[-1])


def _export_onnx(model: Any, onnx_path: Path) -> str:
    """Export CPU eval model with fixed batch=1 into a single self-contained ONNX file."""
    import onnx
    import torch

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(FIXED_BATCH_SIZE, 3, 224, 224, dtype=torch.float32)
    export_kwargs: dict[str, Any] = {
        "export_params": True,
        "opset_version": 18,
        "input_names": ["image"],
        "output_names": ["logits"],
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

    # Inline any external weights into one self-contained ONNX file and delete .onnx.data.
    loaded_model = onnx.load(str(onnx_path), load_external_data=True)
    onnx.save(loaded_model, str(onnx_path), save_as_external_data=False)

    ext_data_path = Path(f"{onnx_path}.data")
    if ext_data_path.is_file():
        ext_data_path.unlink()

    remaining_ext = list(onnx_path.parent.glob(f"{onnx_path.name}*.data"))
    if remaining_ext:
        print(
            f"WARNING: External ONNX data file(s) still remain: {[p.name for p in remaining_ext]}",
            file=sys.stderr,
        )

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
    """Export all sweep checkpoints to ONNX, verify parity, and benchmark latency & VmHWM."""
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
    baseline_mem = _measure_rss_subprocess(BASELINE_RSS_TOKEN)
    rss_baseline_mb = baseline_mem["vm_hwm_mb"]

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
        ort_outputs = [
            session.run(["logits"], {"image": val_batch[i : i + 1]})[0]
            for i in range(len(val_batch))
        ]
        ort_logits = np.concatenate(ort_outputs, axis=0)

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
        mem = _measure_rss_subprocess(str(onnx_path))

        row = {
            "run": run_name,
            "model": model_name,
            "seed": seed,
            "batch_size": FIXED_BATCH_SIZE,
            "onnx_mb": round(onnx_mb, 3),
            "exporter": exporter,
            "max_abs_diff": f"{max_abs_diff:.6e}",
            "mean_abs_diff": f"{mean_abs_diff:.6e}",
            "argmax_agree": round(argmax_agree, 4),
            "latency_median_ms": round(lat_median, 3),
            "latency_p95_ms": round(lat_p95, 3),
            "rss_mb": round(mem["vm_hwm_mb"], 2),
            "vm_rss_mb": round(mem["vm_rss_mb"], 2),
            "rss_baseline_mb": round(rss_baseline_mb, 2),
            "cpu_model": cpu_model,
            "ort_version": ort_version,
        }
        results.append(row)
        print(
            f"[BENCH] {run_name}: batch={FIXED_BATCH_SIZE} onnx={row['onnx_mb']:.2f} MB "
            f"({exporter}) | agree={row['argmax_agree']:.4f} max_diff={max_abs_diff:.2e} | "
            f"med={row['latency_median_ms']:.2f}ms p95={row['latency_p95_ms']:.2f}ms | "
            f"VmHWM={row['rss_mb']:.1f}MB VmRSS={row['vm_rss_mb']:.1f}MB "
            f"(base={row['rss_baseline_mb']:.1f}MB)"
        )

    csv_path = out_dir / "bench_results.csv"
    fieldnames = [
        "run",
        "model",
        "seed",
        "batch_size",
        "onnx_mb",
        "exporter",
        "max_abs_diff",
        "mean_abs_diff",
        "argmax_agree",
        "latency_median_ms",
        "latency_p95_ms",
        "rss_mb",
        "vm_rss_mb",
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
