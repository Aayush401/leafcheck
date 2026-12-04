"""Local smoke test and latency benchmark for LeafCheck production inference."""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Run local ONNX inference smoke test.")
    parser.add_argument("--config", default="models/app_config.json")
    parser.add_argument("--runs", type=int, default=50)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Load Classifier, run on 5 synthetic images, and measure local latency and optional RSS."""
    args = parse_args(argv)

    src_dir = Path(__file__).resolve().parents[1] / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from leafcheck.inference import Classifier
    from leafcheck.perturb import gradient, noise_image, solid_color

    clf = Classifier.from_config(args.config)
    samples: list[tuple[str, Image.Image]] = [
        ("solid_color", solid_color(42)),
        ("gradient", gradient(42)),
        ("noise", noise_image(42)),
        ("rgba", Image.new("RGBA", (256, 256), color=(60, 140, 60, 200))),
        ("grayscale", Image.new("L", (256, 256), color=120)),
    ]

    print(
        f"Loaded model_version={clf.model_version} "
        f"(classes={len(clf.labels)}, threshold={clf.threshold:.2f})\n"
    )
    for name, img in samples:
        pred = clf.predict(img)
        flag = " [UNCERTAIN]" if pred.uncertain else ""
        top3_str = ", ".join(f"{lbl} ({p:.4f})" for lbl, _, _, p in pred.top_k)
        print(
            f"  {name:<12} -> {pred.top1_crop}: {pred.top1_disease} "
            f"(conf={pred.confidence:.4f}){flag} | top3: {top3_str}"
        )

    bench_img = samples[0][1]
    for _ in range(5):
        clf.predict(bench_img)

    times_ms: list[float] = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        clf.predict(bench_img)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    med_ms = float(np.percentile(times_ms, 50))
    p95_ms = float(np.percentile(times_ms, 95))
    print(f"\nLaptop latency ({args.runs} runs): median={med_ms:.2f} ms, p95={p95_ms:.2f} ms")

    if importlib.util.find_spec("psutil") is not None:
        import psutil

        rss_mb = psutil.Process().memory_info().rss / (1024.0 * 1024.0)
        print(f"Process RSS (psutil): {rss_mb:.2f} MB")
    else:
        print("psutil not installed; skipping memory measurement.")


if __name__ == "__main__":
    main()
