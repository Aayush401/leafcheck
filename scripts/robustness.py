"""Run Stage 6 perturbation, synthetic OOD, and validation threshold checks."""

# SAFETY: Test split images must NOT be read in Stage 6.
# Only split == "val" images are opened; Stage 5 test_predictions.csv is read read-only.

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any

OOD_COUNT = 200
OOD_THRESHOLDS = (0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90)
THRESHOLD_GRID = tuple(round(0.30 + 0.05 * i, 2) for i in range(13))
CHANCE_ACC_PCT = 100.0 / 38.0
MAJORITY_BASELINE_PCT = 10.04


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate frozen ONNX model robustness on validation and synthetic OOD sets."
    )
    parser.add_argument("--model", default="models/leafcheck_mnv3s_s42.onnx")
    parser.add_argument("--labels", default="models/labels.json")
    parser.add_argument("--manifest", default="manifests/splits_v2.csv")
    parser.add_argument("--img-dir", default="data/plantvillage")
    parser.add_argument("--out", default="reports/stage6")
    parser.add_argument(
        "--test-pred",
        default=None,
        help="Optional test_predictions.csv for read-only threshold summary; skipped if omitted.",
    )
    return parser.parse_args(argv)


def _predict_pil(session: Any, input_name: str, output_name: str, img: Any) -> tuple[int, float]:
    """Preprocess one PIL image and return (pred_idx, max_softmax_confidence)."""
    import numpy as np

    from leafcheck.evalutils import softmax
    from leafcheck.preprocess import preprocess_pil

    inp = preprocess_pil(img)[None, ...]
    logits = session.run([output_name], {input_name: inp})[0][0]
    probs = softmax(logits)
    pred_idx = int(np.argmax(probs))
    return pred_idx, float(probs[pred_idx])


def main(argv: list[str] | None = None) -> None:
    """Run val clean/perturbation/OOD checks, select threshold on val, and summarize test preds."""
    args = parse_args(argv)

    src_dir = Path(__file__).resolve().parents[1] / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    import numpy as np
    import onnxruntime as ort
    from PIL import Image

    from leafcheck.metrics import accuracy, confusion_matrix, per_class_prf
    from leafcheck.perturb import (
        brightness,
        center_crop,
        checkerboard,
        contrast,
        corners_only,
        gaussian_blur,
        gaussian_noise,
        gradient,
        jpeg,
        noise_image,
        patch_shuffle,
        rotate90,
        solid_color,
        to_grayscale,
    )
    from leafcheck.robust import accept_rate, accepted_accuracy, choose_threshold
    from leafcheck.trainutils import compute_metrics_by_source, load_manifest, row_source

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(args.model, opts, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    labels_raw = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    label_list = [labels_raw[str(i)]["label"] for i in range(len(labels_raw))]
    label_to_idx = {lbl: idx for idx, lbl in enumerate(label_list)}
    n_classes = len(label_list)

    # SAFETY: load ONLY split == "val" rows; never open split == "test" or "excluded" images.
    val_rows = load_manifest(args.manifest, splits="val")
    assert all(r["split"] == "val" for r in val_rows)
    assert all(r["split"] not in ("test", "excluded") for r in val_rows)
    if not val_rows:
        raise RuntimeError(f"No validation rows found in {args.manifest}.")

    img_dir = Path(args.img_dir)

    # 3a. Clean run on ALL validation rows.
    val_preds = np.empty(len(val_rows), dtype=np.int64)
    val_trues = np.empty(len(val_rows), dtype=np.int64)
    val_confs = np.empty(len(val_rows), dtype=np.float64)
    val_sources = [row_source(r) for r in val_rows]

    for idx, row in enumerate(val_rows):
        img_path = img_dir.joinpath(*PurePosixPath(row["path"]).parts)
        with Image.open(img_path) as img:
            pred_idx, conf = _predict_pil(session, input_name, output_name, img)
        val_preds[idx] = pred_idx
        val_trues[idx] = label_to_idx[row["label"]]
        val_confs[idx] = conf

    val_correct = val_preds == val_trues
    val_source_summary = compute_metrics_by_source(val_trues, val_preds, val_sources, n_classes)
    val_clean_acc = float(val_source_summary["combined"]["accuracy"])
    val_clean_f1 = float(val_source_summary["combined"]["macro_f1"])

    # 3b. Fixed deterministic subset (every 4th val row) across 12 perturbation conditions.
    subset_rows = val_rows[::4]
    conditions: list[tuple[str, Callable[[Image.Image], Image.Image]]] = [
        ("clean", lambda im: im.convert("RGB")),
        ("grayscale", to_grayscale),
        ("brightness_0.6", lambda im: brightness(im, 0.6)),
        ("brightness_1.4", lambda im: brightness(im, 1.4)),
        ("contrast_0.6", lambda im: contrast(im, 0.6)),
        ("contrast_1.4", lambda im: contrast(im, 1.4)),
        ("blur_r2", lambda im: gaussian_blur(im, 2.0)),
        ("jpeg_q30", lambda im: jpeg(im, 30)),
        ("rotate90", rotate90),
        ("center_crop_0.6", lambda im: center_crop(im, 0.6)),
        ("noise_sigma25", lambda im: gaussian_noise(im, 25.0, seed=42)),
        ("corners_only", lambda im: corners_only(im, size=64, fill=128)),
    ]

    cond_preds: dict[str, list[int]] = {name: [] for name, _ in conditions}
    cond_confs: dict[str, list[float]] = {name: [] for name, _ in conditions}
    subset_trues = np.asarray([label_to_idx[r["label"]] for r in subset_rows], dtype=np.int64)

    for row in subset_rows:
        img_path = img_dir.joinpath(*PurePosixPath(row["path"]).parts)
        with Image.open(img_path) as img:
            base_rgb = img.convert("RGB")
            for cname, transform in conditions:
                perturbed = transform(base_rgb)
                p_idx, conf = _predict_pil(session, input_name, output_name, perturbed)
                cond_preds[cname].append(p_idx)
                cond_confs[cname].append(conf)

    perturbation_results: list[dict[str, Any]] = []
    clean_sub_acc: float | None = None
    for cname, _ in conditions:
        preds_arr = np.asarray(cond_preds[cname], dtype=np.int64)
        confs_arr = np.asarray(cond_confs[cname], dtype=np.float64)
        cm = confusion_matrix(subset_trues, preds_arr, n_classes)
        _, _, f1_arr, sup = per_class_prf(cm)
        present = sup > 0
        acc_val = accuracy(cm)
        f1_val = float(f1_arr[present].mean()) if present.any() else 0.0
        if clean_sub_acc is None:
            clean_sub_acc = acc_val
        perturbation_results.append(
            {
                "condition": cname,
                "n": len(subset_rows),
                "accuracy": round(acc_val, 6),
                "macro_f1": round(f1_val, 6),
                "mean_confidence": round(float(confs_arr.mean()), 6),
                "accuracy_delta": round(acc_val - clean_sub_acc, 6),
            }
        )

    # 3c. Synthetic OOD sets of 200 images each.
    patch_step = max(1, len(val_rows) // OOD_COUNT)
    patch_source_rows = val_rows[::patch_step][:OOD_COUNT]

    def _run_ood_set(name: str, images: list[Image.Image]) -> tuple[dict[str, Any], np.ndarray]:
        confs = np.empty(len(images), dtype=np.float64)
        for idx, ood_img in enumerate(images):
            _, conf = _predict_pil(session, input_name, output_name, ood_img)
            confs[idx] = conf
        acc_by_thr = {
            f"{thr:.2f}": round(accept_rate(confs, thr), 6) for thr in OOD_THRESHOLDS
        }
        entry = {
            "name": name,
            "n": len(images),
            "mean_confidence": round(float(confs.mean()), 6),
            "accept_rates": acc_by_thr,
        }
        return entry, confs

    ood_patch_imgs: list[Image.Image] = []
    for i, row in enumerate(patch_source_rows):
        img_path = img_dir.joinpath(*PurePosixPath(row["path"]).parts)
        with Image.open(img_path) as im:
            ood_patch_imgs.append(patch_shuffle(im, grid=4, seed=5000 + i))

    ood_sets_raw = [
        ("noise", [noise_image(1000 + i) for i in range(OOD_COUNT)]),
        ("solid_color", [solid_color(2000 + i) for i in range(OOD_COUNT)]),
        ("gradient", [gradient(3000 + i) for i in range(OOD_COUNT)]),
        ("checkerboard", [checkerboard(4000 + i) for i in range(OOD_COUNT)]),
        ("patch_shuffle", ood_patch_imgs),
    ]
    ood_results: list[dict[str, Any]] = []
    ood_confs_map: dict[str, np.ndarray] = {}
    for oname, oimgs in ood_sets_raw:
        entry, oconfs = _run_ood_set(oname, oimgs)
        ood_results.append(entry)
        ood_confs_map[oname] = oconfs

    # 3d. Threshold selection on FULL clean validation set.
    chosen_threshold = choose_threshold(val_confs, val_correct, THRESHOLD_GRID, min_acc=0.995)
    threshold_rows: list[dict[str, Any]] = []
    for thr in THRESHOLD_GRID:
        cov = accept_rate(val_confs, thr)
        acc = accepted_accuracy(val_confs, val_correct, thr)
        threshold_rows.append(
            {
                "threshold": thr,
                "coverage": round(cov, 6),
                "accepted_accuracy": round(acc, 6) if acc is not None else None,
            }
        )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    thr_csv = out_dir / "val_threshold_table.csv"
    with thr_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["threshold", "coverage", "accepted_accuracy"])
        writer.writeheader()
        writer.writerows(threshold_rows)

    # 3e. Optional read-only test summary from saved Stage 5 predictions (NO test image access).
    test_summary: dict[str, Any] | None = None
    if args.test_pred:
        with Path(args.test_pred).open("r", encoding="utf-8", newline="") as f:
            test_pred_rows = list(csv.DictReader(f))
        if not test_pred_rows:
            raise RuntimeError(f"No rows found in {args.test_pred}.")

        test_confs = np.asarray([float(r["confidence"]) for r in test_pred_rows], dtype=np.float64)
        test_correct = np.asarray(
            [r["true_label"] == r["pred_label"] for r in test_pred_rows], dtype=bool
        )

        def _eval_at_tau(tau: float) -> dict[str, Any]:
            acc = accepted_accuracy(test_confs, test_correct, tau)
            return {
                "threshold": tau,
                "coverage": round(accept_rate(test_confs, tau), 6),
                "accepted_accuracy": round(acc, 6) if acc is not None else None,
            }

        test_summary = {
            "n": len(test_pred_rows),
            "at_0.5": _eval_at_tau(0.5),
            "at_0.7": _eval_at_tau(0.7),
            "at_chosen_threshold": (
                _eval_at_tau(chosen_threshold) if chosen_threshold is not None else None
            ),
        }

    ood_at_chosen: dict[str, Any] | None = None
    if chosen_threshold is not None:
        all_ood_confs = np.concatenate(list(ood_confs_map.values()))
        ood_at_chosen = {
            "threshold": chosen_threshold,
            "overall": round(accept_rate(all_ood_confs, chosen_threshold), 6),
            "by_set": {
                oname: round(accept_rate(oconfs, chosen_threshold), 6)
                for oname, oconfs in ood_confs_map.items()
            },
        }

    # Write robustness_results.csv and robustness_results.json
    csv_rows: list[dict[str, Any]] = []
    for item in perturbation_results:
        csv_rows.append(
            {
                "category": "perturbation",
                "name": item["condition"],
                "n": item["n"],
                "accuracy": item["accuracy"],
                "macro_f1": item["macro_f1"],
                "mean_confidence": item["mean_confidence"],
                "accuracy_delta": item["accuracy_delta"],
                "accept_at_chosen": "",
            }
        )
    for item in ood_results:
        csv_rows.append(
            {
                "category": "ood",
                "name": item["name"],
                "n": item["n"],
                "accuracy": "",
                "macro_f1": "",
                "mean_confidence": item["mean_confidence"],
                "accuracy_delta": "",
                "accept_at_chosen": (
                    ood_at_chosen["by_set"][item["name"]] if ood_at_chosen else ""
                ),
            }
        )
    res_csv = out_dir / "robustness_results.csv"
    with res_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "category",
                "name",
                "n",
                "accuracy",
                "macro_f1",
                "mean_confidence",
                "accuracy_delta",
                "accept_at_chosen",
            ],
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    chosen_val_cov = accept_rate(val_confs, chosen_threshold) if chosen_threshold else None
    chosen_val_acc = (
        accepted_accuracy(val_confs, val_correct, chosen_threshold)
        if chosen_threshold
        else None
    )

    payload = {
        "model": args.model,
        "manifest": args.manifest,
        "val_clean_full": {
            "n": len(val_rows),
            "accuracy": round(val_clean_acc, 6),
            "macro_f1": round(val_clean_f1, 6),
            "mean_confidence": round(float(val_confs.mean()), 6),
        },
        "val_clean_by_source": {
            src_name: {
                "n": m["n"],
                "n_classes_present": m["n_classes_present"],
                "accuracy": round(float(m["accuracy"]), 6),
                "macro_f1": round(float(m["macro_f1"]), 6),
            }
            for src_name, m in val_source_summary["by_source"].items()
        },
        "perturbations_val_subset": perturbation_results,
        "ood_sets": ood_results,
        "ood_at_chosen_threshold": ood_at_chosen,
        "chosen_threshold": chosen_threshold,
        "threshold_selection": {
            "min_acc_target": 0.995,
            "grid": list(THRESHOLD_GRID),
            "chosen_val_coverage": round(chosen_val_cov, 6) if chosen_val_cov is not None else None,
            "chosen_val_accepted_accuracy": (
                round(chosen_val_acc, 6) if chosen_val_acc is not None else None
            ),
            "table": threshold_rows,
        },
        "test_readonly_from_stage5": test_summary,
    }
    res_json = out_dir / "robustness_results.json"
    res_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Plain-English summary
    print("=== Stage 6 Robustness & Threshold Summary ===")
    print(
        f"Full clean validation (n={len(val_rows)}): "
        f"acc={val_clean_acc:.4f}, macro_f1={val_clean_f1:.4f}, "
        f"mean_conf={val_confs.mean():.4f}"
    )
    print("\nPerturbation conditions (sorted by accuracy change vs clean subset):")
    for item in sorted(perturbation_results, key=lambda r: r["accuracy_delta"]):
        print(
            f"  {item['condition']:<16} acc={item['accuracy']:.4f} "
            f"(delta={item['accuracy_delta']:+.4f}) | "
            f"macro_f1={item['macro_f1']:.4f} | mean_conf={item['mean_confidence']:.4f}"
        )

    corners_item = next(r for r in perturbation_results if r["condition"] == "corners_only")
    print(
        f"\ncorners_only accuracy={100 * corners_item['accuracy']:.2f}% "
        f"(vs random chance 1/38 = {CHANCE_ACC_PCT:.2f}%, "
        f"majority baseline = {MAJORITY_BASELINE_PCT:.2f}%)"
    )

    if chosen_threshold is not None:
        print(
            f"\nChosen threshold (val min_acc >= 0.995): {chosen_threshold:.2f} | "
            f"val coverage={100 * chosen_val_cov:.2f}%, "
            f"val accepted_acc={chosen_val_acc:.4f}"
        )
        print(
            f"OOD acceptance at {chosen_threshold:.2f} (overall={100 * ood_at_chosen['overall']:.2f}%): "
            + ", ".join(
                f"{k}={100 * v:.1f}%" for k, v in ood_at_chosen["by_set"].items()
            )
        )
    else:
        print("\nChosen threshold: None (no grid threshold achieved accepted val acc >= 0.995).")

    if test_summary is not None:
        print("\nRead-only Stage 5 test numbers:")
        for key in ("at_chosen_threshold", "at_0.5", "at_0.7"):
            ts = test_summary[key]
            if ts is None:
                continue
            print(
                f"  thr={ts['threshold']:.2f}: coverage={100 * ts['coverage']:.2f}%, "
                f"accepted_acc={ts['accepted_accuracy']}"
            )
    else:
        print("\nRead-only test summary skipped (--test-pred not provided).")

    print(f"\nWrote {thr_csv}, {res_csv}, and {res_json}")


if __name__ == "__main__":
    main()
