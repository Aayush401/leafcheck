"""Evaluate an ONNX model on split == 'val' broken down by source and combined."""

from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath
from typing import Any


def _load_labels(path: Path) -> list[str]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [str(raw[str(i)]["label"]) for i in range(len(raw))]


def evaluate_val_onnx(
    *,
    model_path: Path,
    labels_path: Path,
    manifest_path: Path,
    img_dir: Path,
    out_path: Path,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Run ONNX inference on split == 'val' only and write val_by_source JSON."""
    import numpy as np
    import onnxruntime as ort
    from PIL import Image

    from leafcheck.metrics import per_class_prf
    from leafcheck.preprocess import preprocess_pil
    from leafcheck.trainutils import compute_metrics_by_source, load_manifest, row_source

    # SAFETY: test and excluded splits must never be loaded here.
    val_rows = load_manifest(manifest_path, splits="val")
    assert all(r["split"] == "val" for r in val_rows)
    assert all(r["split"] not in ("test", "excluded") for r in val_rows)
    if not val_rows:
        raise ValueError(f"No rows with split == 'val' found in {manifest_path}.")

    labels = _load_labels(labels_path)
    label_to_idx = {lbl: idx for idx, lbl in enumerate(labels)}

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    y_true = np.array([label_to_idx[r["label"]] for r in val_rows], dtype=np.int64)
    sources = [row_source(r) for r in val_rows]
    preds_list: list[int] = []

    for start in range(0, len(val_rows), batch_size):
        batch_rows = val_rows[start : start + batch_size]
        batch_tensors = []
        for row in batch_rows:
            img_path = img_dir.joinpath(*PurePosixPath(row["path"]).parts)
            with Image.open(img_path) as img:
                batch_tensors.append(preprocess_pil(img))
        batch_arr = np.stack(batch_tensors, axis=0)
        if batch_arr.shape[0] == 1:
            logits = session.run([output_name], {input_name: batch_arr})[0]
        else:
            # Handle fixed batch=1 ONNX exports cleanly by stepping if needed.
            try:
                logits = session.run([output_name], {input_name: batch_arr})[0]
            except ort.capi.onnxruntime_pybind11_state.InvalidArgument:
                logits = np.concatenate(
                    [
                        session.run([output_name], {input_name: batch_arr[i : i + 1]})[0]
                        for i in range(batch_arr.shape[0])
                    ],
                    axis=0,
                )
        preds_list.extend(np.argmax(logits, axis=1).astype(np.int64).tolist())

    y_pred = np.asarray(preds_list, dtype=np.int64)
    summary = compute_metrics_by_source(y_true, y_pred, sources, len(labels))
    cm_all = summary["cm_combined"]
    _, _, f1_all, support_all = per_class_prf(cm_all)

    payload: dict[str, Any] = {
        "model": str(model_path),
        "labels": str(labels_path),
        "manifest": str(manifest_path),
        "evaluated_split": "val",
        "combined": summary["combined"],
        "by_source": summary["by_source"],
        "per_class": {
            lbl: {"f1": float(f1_all[i]), "support": int(support_all[i])}
            for i, lbl in enumerate(labels)
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(
        f"Combined val (n={payload['combined']['n']}, "
        f"classes={payload['combined']['n_classes_present']}): "
        f"accuracy={payload['combined']['accuracy']:.4f}, "
        f"macro_f1={payload['combined']['macro_f1']:.4f}"
    )
    for src_name, metrics_map in payload["by_source"].items():
        print(
            f"  {src_name} (n={metrics_map['n']}, "
            f"classes={metrics_map['n_classes_present']}): "
            f"accuracy={metrics_map['accuracy']:.4f}, "
            f"macro_f1={metrics_map['macro_f1']:.4f}"
        )
    print(f"Wrote {out_path}")
    return payload


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for val-by-source ONNX evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate ONNX model on split == 'val' by source.")
    parser.add_argument("--model", required=True, help="Path to ONNX model.")
    parser.add_argument("--labels", default="models/labels.json", help="Path to labels.json.")
    parser.add_argument("--manifest", default="manifests/splits_v3.csv")
    parser.add_argument("--img-dir", required=True, help="Root directory for image paths.")
    parser.add_argument("--out", required=True, help="Output path for val_by_source.json.")
    args = parser.parse_args(argv)

    evaluate_val_onnx(
        model_path=Path(args.model),
        labels_path=Path(args.labels),
        manifest_path=Path(args.manifest),
        img_dir=Path(args.img_dir),
        out_path=Path(args.out),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
