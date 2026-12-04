"""Run the frozen LeafCheck ONNX model on a local folder of your own photos."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
DEFAULT_RESULTS_JSON = Path("reports/stage6/robustness_results.json")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Predict leaf diseases for images in a local folder with uncertainty flag."
    )
    parser.add_argument("--model", default="models/leafcheck_mnv3s_s42.onnx")
    parser.add_argument("--labels", default="models/labels.json")
    parser.add_argument("--folder", default="my_photos")
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Uncertainty threshold (default: chosen_threshold from Stage 6 JSON, else 0.5).",
    )
    return parser.parse_args(argv)


def _resolve_threshold(explicit: float | None, results_path: Path = DEFAULT_RESULTS_JSON) -> float:
    """Return explicit threshold, else chosen_threshold from Stage 6 results JSON, else 0.5."""
    if explicit is not None:
        return float(explicit)
    if results_path.is_file():
        data = json.loads(results_path.read_text(encoding="utf-8"))
        chosen = data.get("chosen_threshold")
        if chosen is not None:
            return float(chosen)
    return 0.5


def main(argv: list[str] | None = None) -> None:
    """Predict top-3 classes and flag uncertain images in --folder."""
    args = parse_args(argv)

    src_dir = Path(__file__).resolve().parents[1] / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    import numpy as np
    import onnxruntime as ort
    from PIL import Image

    from leafcheck.evalutils import softmax
    from leafcheck.preprocess import preprocess_pil

    threshold = _resolve_threshold(args.threshold)
    folder = Path(args.folder)
    if not folder.is_dir():
        raise RuntimeError(f"Folder does not exist: {folder}")

    image_files = sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
    )
    if not image_files:
        print(f"No .jpg/.jpeg/.png/.webp images found in {folder}.")
        return

    labels_raw = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    label_list = [labels_raw[str(i)]["label"] for i in range(len(labels_raw))]

    session = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    print(f"Folder: {folder} | Model: {args.model} | Threshold: {threshold:.2f}\n")
    for img_path in image_files:
        with Image.open(img_path) as img:
            inp = preprocess_pil(img)[None, ...]
        logits = session.run([output_name], {input_name: inp})[0][0]
        probs = softmax(logits)
        top3_idx = np.argsort(-probs)[:3]
        top3_str = ", ".join(f"{label_list[int(i)]} ({probs[int(i)]:.4f})" for i in top3_idx)
        top1_prob = float(probs[int(top3_idx[0])])
        flag = " [UNCERTAIN]" if top1_prob < threshold else ""
        print(f"{img_path.name}:{flag} {top3_str}")

    print("\nReminder: these are your own photos and must NEVER be committed to Git.")


if __name__ == "__main__":
    main()
