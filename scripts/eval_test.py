"""Run frozen ONNX evaluation once on the held-out test split (Stage 5)."""

# SAFETY: This is the ONLY script that reads split == "test".
# The test set is evaluated once and the model must not be changed because of the result.

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

LOCK_FILE_PATH = Path("reports/stage5/test_eval_lock.json")
THRESHOLDS = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
PREPROCESSING_DESC = (
    "RGB conversion, PIL BILINEAR resize to 224x224, scale 0..1, "
    "ImageNet mean (0.485, 0.456, 0.406) / std (0.229, 0.224, 0.225), "
    "NCHW float32 (leafcheck.preprocess.preprocess_pil)"
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate frozen ONNX model on split=='test' once and write Stage 5 reports."
    )
    parser.add_argument("--model", default="models/leafcheck_mnv3s_s42.onnx")
    parser.add_argument("--labels", default="models/labels.json")
    parser.add_argument("--manifest", default="manifests/splits_v2.csv")
    parser.add_argument("--img-dir", default="data/plantvillage")
    parser.add_argument("--nearcsv", default="reports/stage2/near_dup_flagged.csv")
    parser.add_argument("--out", default="reports/stage5")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow re-evaluation even if reports/stage5/test_eval_lock.json already exists.",
    )
    return parser.parse_args(argv)


def _subset_metrics(
    y_true: Any,
    y_pred: Any,
    mask: Any,
    n_classes: int,
    confusion_matrix_fn: Any,
    per_class_prf_fn: Any,
    accuracy_fn: Any,
) -> dict[str, Any]:
    """Compute n, accuracy, and macro-F1 (over classes present in the subset)."""
    import numpy as np

    idx = np.asarray(mask, dtype=bool)
    n = int(idx.sum())
    if n == 0:
        return {"n": 0, "num_classes_present": 0, "accuracy": 0.0, "macro_f1": 0.0}

    cm = confusion_matrix_fn(y_true[idx], y_pred[idx], n_classes)
    _, _, f1_arr, sup = per_class_prf_fn(cm)
    present = sup > 0
    macro_f1_val = float(f1_arr[present].mean()) if present.any() else 0.0
    return {
        "n": n,
        "num_classes_present": int(present.sum()),
        "accuracy": round(accuracy_fn(cm), 6),
        "macro_f1": round(macro_f1_val, 6),
    }


def main(argv: list[str] | None = None) -> None:
    """Evaluate frozen ONNX model on test split, write reports, and lock evaluation."""
    args = parse_args(argv)

    src_dir = Path(__file__).resolve().parents[1] / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from leafcheck.evalutils import (
        check_eval_lock,
        ece,
        group_bootstrap,
        sha256_file,
        softmax,
        threshold_table,
        top_confusions,
        wilson_interval,
    )
    from leafcheck.metrics import accuracy, confusion_matrix, macro_f1, per_class_prf
    from leafcheck.preprocess import preprocess_pil
    from leafcheck.trainutils import load_manifest

    # Stop immediately if already evaluated unless --force is given.
    check_eval_lock(LOCK_FILE_PATH, force=args.force)

    import numpy as np
    import onnxruntime as ort
    from PIL import Image

    labels_raw = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    label_list = [labels_raw[str(i)]["label"] for i in range(len(labels_raw))]
    label_to_idx = {lbl: idx for idx, lbl in enumerate(label_list)}
    n_classes = len(label_list)

    # SAFETY: read ONLY split == "test" rows here.
    test_rows = load_manifest(args.manifest, splits="test")
    assert all(r["split"] == "test" for r in test_rows)
    if not test_rows:
        raise RuntimeError(f"No rows with split == 'test' found in {args.manifest}.")

    flagged_paths: set[str] = set()
    near_path = Path(args.nearcsv)
    if near_path.is_file():
        with near_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row["split"] == "test":
                    flagged_paths.add(row["path"])

    session = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    img_dir = Path(args.img_dir)
    predictions: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    y_true_list: list[int] = []
    y_pred_list: list[int] = []
    conf_list: list[float] = []
    groups_list: list[str] = []
    group_types: list[str] = []
    class_confs: list[str] = []
    flagged_flags: list[bool] = []

    for row in test_rows:
        rel_path = row["path"]
        img_path = img_dir.joinpath(*PurePosixPath(rel_path).parts)
        with Image.open(img_path) as img:
            inp = preprocess_pil(img)[None, ...]

        logits = session.run([output_name], {input_name: inp})[0][0]
        probs = softmax(logits)
        pred_idx = int(np.argmax(probs))
        true_label = row["label"]
        true_idx = label_to_idx[true_label]
        pred_label = label_list[pred_idx]
        conf = float(probs[pred_idx])
        top3_idx = np.argsort(-probs)[:3]
        top3_str = "; ".join(f"{label_list[int(i)]}:{probs[int(i)]:.4f}" for i in top3_idx)
        is_flagged = rel_path in flagged_paths

        record = {
            "path": rel_path,
            "true_label": true_label,
            "pred_label": pred_label,
            "confidence": round(conf, 6),
            "top3": top3_str,
            "group_id": row["group_id"],
            "group_type": row["group_type"],
            "class_confidence": row["class_confidence"],
            "flagged_near_dup": is_flagged,
        }
        predictions.append(record)
        if pred_idx != true_idx:
            errors.append(record)

        y_true_list.append(true_idx)
        y_pred_list.append(pred_idx)
        conf_list.append(conf)
        groups_list.append(row["group_id"])
        group_types.append(row["group_type"])
        class_confs.append(row["class_confidence"])
        flagged_flags.append(is_flagged)

    y_true = np.asarray(y_true_list, dtype=np.int64)
    y_pred = np.asarray(y_pred_list, dtype=np.int64)
    confs = np.asarray(conf_list, dtype=np.float64)
    correct = y_true == y_pred

    cm = confusion_matrix(y_true, y_pred, n_classes)
    overall_acc = accuracy(cm)
    overall_macro_f1 = macro_f1(cm)
    prec, rec, f1_arr, support = per_class_prf(cm)
    total_support = int(support.sum())
    weighted_f1 = float(np.sum(f1_arr * support) / total_support) if total_support > 0 else 0.0

    boot_cis = group_bootstrap(
        y_true, y_pred, groups_list, n_boot=1000, seed=42, n_classes=n_classes
    )

    gtype_arr = np.asarray(group_types)
    cconf_arr = np.asarray(class_confs)
    flagged_arr = np.asarray(flagged_flags, dtype=bool)

    subsets = {
        "leafmap_only": _subset_metrics(
            y_true, y_pred, gtype_arr == "leafmap", n_classes,
            confusion_matrix, per_class_prf, accuracy,
        ),
        "proxy_only": _subset_metrics(
            y_true, y_pred, gtype_arr == "proxy", n_classes,
            confusion_matrix, per_class_prf, accuracy,
        ),
        "excluding_near_dup_flagged": _subset_metrics(
            y_true, y_pred, ~flagged_arr, n_classes,
            confusion_matrix, per_class_prf, accuracy,
        ),
        "excluding_low_confidence": _subset_metrics(
            y_true, y_pred, cconf_arr != "low", n_classes,
            confusion_matrix, per_class_prf, accuracy,
        ),
        "low_confidence_only": _subset_metrics(
            y_true, y_pred, cconf_arr == "low", n_classes,
            confusion_matrix, per_class_prf, accuracy,
        ),
    }

    conf_by_label = {r["label"]: r["class_confidence"] for r in test_rows}
    per_class_metrics: dict[str, dict[str, Any]] = {}
    for idx, lbl in enumerate(label_list):
        sup = int(support[idx])
        tp = int(cm[idx, idx])
        lo, hi = wilson_interval(tp, sup, z=1.96)
        per_class_metrics[lbl] = {
            "precision": round(float(prec[idx]), 6),
            "recall": round(float(rec[idx]), 6),
            "f1": round(float(f1_arr[idx]), 6),
            "support": sup,
            "recall_wilson_95ci": [round(lo, 6), round(hi, 6)],
            "class_confidence": conf_by_label[lbl],
        }

    ece_val = ece(confs, correct, bins=10)
    mean_conf_correct = float(confs[correct].mean()) if correct.any() else 0.0
    mean_conf_incorrect = float(confs[~correct].mean()) if (~correct).any() else 0.0
    thr_rows = threshold_table(confs, correct, THRESHOLDS)

    top_15 = top_confusions(cm, label_list, k=15)

    eval_date = datetime.now(UTC).isoformat()
    model_sha = sha256_file(args.model)
    labels_sha = sha256_file(args.labels)
    manifest_sha = sha256_file(args.manifest)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_fields = [
        "path",
        "true_label",
        "pred_label",
        "confidence",
        "top3",
        "group_id",
        "group_type",
        "class_confidence",
        "flagged_near_dup",
    ]
    with (out_dir / "test_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=pred_fields)
        writer.writeheader()
        writer.writerows(predictions)

    with (out_dir / "test_errors.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=pred_fields)
        writer.writeheader()
        writer.writerows(errors)

    with (out_dir / "test_confusion.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true_label", *label_list])
        for row_idx, lbl in enumerate(label_list):
            writer.writerow([lbl, *cm[row_idx].tolist()])

    with (out_dir / "test_top_confusions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["true_class", "predicted_class", "count", "share_of_true"]
        )
        writer.writeheader()
        writer.writerows(top_15)

    metrics_payload = {
        "overall": {
            "n": len(test_rows),
            "errors": len(errors),
            "accuracy": round(overall_acc, 6),
            "macro_f1": round(overall_macro_f1, 6),
            "weighted_f1": round(weighted_f1, 6),
            "group_bootstrap_95ci": {
                "n_boot": 1000,
                "seed": 42,
                "accuracy": [round(x, 6) for x in boot_cis["accuracy_ci"]],
                "macro_f1": [round(x, 6) for x in boot_cis["macro_f1_ci"]],
            },
        },
        "subsets": subsets,
        "per_class": per_class_metrics,
        "calibration": {
            "ece": round(ece_val, 6),
            "bins": 10,
            "mean_conf_correct": round(mean_conf_correct, 6),
            "mean_conf_incorrect": round(mean_conf_incorrect, 6),
            "threshold_table": thr_rows,
            "note": (
                "Training used label smoothing 0.1, which caps typical predicted "
                "confidence below 1.0."
            ),
        },
        "provenance": {
            "model_path": args.model,
            "model_sha256": model_sha,
            "labels_path": args.labels,
            "labels_sha256": labels_sha,
            "manifest_path": args.manifest,
            "manifest_sha256": manifest_sha,
            "date": eval_date,
            "onnxruntime_version": ort.__version__,
            "python_version": sys.version.split()[0],
            "preprocessing": PREPROCESSING_DESC,
        },
    }
    (out_dir / "test_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2) + "\n", encoding="utf-8"
    )

    lock_payload = {
        "date": eval_date,
        "model": args.model,
        "model_sha256": model_sha,
        "manifest_sha256": manifest_sha,
        "n_rows": len(test_rows),
        "forced": bool(args.force),
    }
    lock_text = json.dumps(lock_payload, indent=2) + "\n"
    LOCK_FILE_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOCK_FILE_PATH.write_text(lock_text, encoding="utf-8")
    out_lock = out_dir / LOCK_FILE_PATH.name
    if out_lock.resolve() != LOCK_FILE_PATH.resolve():
        out_lock.write_text(lock_text, encoding="utf-8")

    # Plain-English summary
    acc_ci = boot_cis["accuracy_ci"]
    f1_ci = boot_cis["macro_f1_ci"]
    print("=== Stage 5 Test Evaluation Summary ===")
    print(
        f"Overall (n={len(test_rows)}, errors={len(errors)}): "
        f"accuracy={overall_acc:.4f} (95% CI [{acc_ci[0]:.4f}, {acc_ci[1]:.4f}]) | "
        f"macro_f1={overall_macro_f1:.4f} (95% CI [{f1_ci[0]:.4f}, {f1_ci[1]:.4f}]) | "
        f"weighted_f1={weighted_f1:.4f}"
    )
    print("\nSubsets:")
    for sname, sstats in subsets.items():
        print(
            f"  {sname}: n={sstats['n']} (classes={sstats['num_classes_present']}) | "
            f"acc={sstats['accuracy']:.4f} | macro_f1={sstats['macro_f1']:.4f}"
        )

    worst_5 = sorted(
        ((lbl, m["f1"], m["support"]) for lbl, m in per_class_metrics.items()),
        key=lambda item: (item[1], item[0]),
    )[:5]
    print(f"\nWorst 5 classes by F1: {worst_5}")

    print(
        f"\nCalibration: ECE={ece_val:.4f} | "
        f"mean_conf(correct)={mean_conf_correct:.4f} | "
        f"mean_conf(incorrect)={mean_conf_incorrect:.4f}"
    )
    print("  Note: training used label smoothing 0.1, capping typical confidence below 1.0.")
    for tr in thr_rows:
        print(
            f"  thr>={tr['threshold']:.1f}: coverage={100 * tr['coverage']:.2f}% "
            f"({tr['accepted']}/{tr['total']}), acc={tr['accuracy']:.4f}"
        )

    print("\nTop 10 confusions:")
    for item in top_15[:10]:
        print(
            f"  {item['true_class']} -> {item['predicted_class']}: "
            f"{item['count']} ({100 * float(item['share_of_true']):.2f}%)"
        )
    print(f"\nWrote Stage 5 reports to {out_dir} and lock file to {LOCK_FILE_PATH}")


if __name__ == "__main__":
    main()
