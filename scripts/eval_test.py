"""Run frozen ONNX evaluation once on the held-out test split (Stage 5 & v2)."""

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
        description="Evaluate frozen ONNX model on split=='test' once and write reports."
    )
    parser.add_argument("--model", default="models/leafcheck_mnv3s_s42.onnx")
    parser.add_argument("--labels", default="models/labels.json")
    parser.add_argument("--manifest", default="manifests/splits_v2.csv")
    parser.add_argument(
        "--sources",
        nargs="+",
        default=["all"],
        help="Source filter ('all' or one/more source names such as 'plantvillage' 'plantdoc').",
    )
    parser.add_argument("--img-dir", default="data/plantvillage")
    parser.add_argument("--nearcsv", default="reports/stage2/near_dup_flagged.csv")
    parser.add_argument("--out", default="reports/stage5")
    parser.add_argument(
        "--lock",
        default=str(LOCK_FILE_PATH),
        help="Lock JSON path checked before running and written on completion.",
    )
    parser.add_argument(
        "--tag",
        default="",
        help="Optional run tag recorded in metrics JSON and lock file (e.g. 'v2' or 'v1_plantdoc').",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow re-evaluation even if the lock file already exists.",
    )
    return parser.parse_args(argv)


def _normalize_sources_filter(raw_sources: list[str] | str) -> set[str] | None:
    """Normalize --sources CLI values into a set of source names, or None for all."""
    tokens: list[str] = []
    items = [raw_sources] if isinstance(raw_sources, str) else list(raw_sources)
    for item in items:
        for part in item.split(","):
            cleaned = part.strip().lower()
            if cleaned:
                tokens.append(cleaned)
    if not tokens or "all" in tokens:
        return None
    return set(tokens)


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
        compute_source_eval_report,
        sha256_file,
        softmax,
    )
    from leafcheck.metrics import accuracy, confusion_matrix, per_class_prf
    from leafcheck.preprocess import preprocess_pil
    from leafcheck.trainutils import load_manifest, row_source

    lock_path = Path(args.lock)
    # Stop immediately if already evaluated unless --force is given.
    check_eval_lock(lock_path, force=args.force)

    import numpy as np
    import onnxruntime as ort
    from PIL import Image

    labels_raw = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    label_list = [labels_raw[str(i)]["label"] for i in range(len(labels_raw))]
    label_to_idx = {lbl: idx for idx, lbl in enumerate(label_list)}
    n_classes = len(label_list)

    # SAFETY: read ONLY split == "test" rows here (never excluded).
    all_test_rows = load_manifest(args.manifest, splits="test")
    assert all(r["split"] == "test" for r in all_test_rows)
    assert all(r["split"] != "excluded" for r in all_test_rows)

    source_filter = _normalize_sources_filter(args.sources)
    if source_filter is None:
        test_rows = all_test_rows
    else:
        test_rows = [r for r in all_test_rows if row_source(r).lower() in source_filter]

    if not test_rows:
        raise RuntimeError(
            f"No rows with split == 'test' matching sources={args.sources} in {args.manifest}."
        )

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
    sources_list: list[str] = []
    group_types: list[str] = []
    class_confs: list[str] = []
    flagged_flags: list[bool] = []

    for row in test_rows:
        rel_path = row["path"]
        src_name = row_source(row)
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
            "source": src_name,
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
        sources_list.append(src_name)
        group_types.append(row["group_type"])
        class_confs.append(row["class_confidence"])
        flagged_flags.append(is_flagged)

    y_true = np.asarray(y_true_list, dtype=np.int64)
    y_pred = np.asarray(y_pred_list, dtype=np.int64)
    confs = np.asarray(conf_list, dtype=np.float64)
    src_arr = np.asarray(sources_list)
    unique_sources = sorted(set(sources_list))
    is_multi_source = len(unique_sources) > 1

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_fields = [
        "path",
        "source",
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

    by_source_reports: dict[str, dict[str, Any]] = {}
    for src_name in unique_sources:
        mask = src_arr == src_name
        idx_list = np.flatnonzero(mask).tolist()
        src_groups = [groups_list[i] for i in idx_list]
        src_cconf = [class_confs[i] for i in idx_list]
        report = compute_source_eval_report(
            y_true=y_true[mask],
            y_pred=y_pred[mask],
            confs=confs[mask],
            groups=src_groups,
            class_confidences=src_cconf,
            label_list=label_list,
            thresholds=THRESHOLDS,
            n_boot=1000,
            seed=42,
            present_classes_only=(src_name != "plantvillage" or is_multi_source),
        )
        cm_src = report.pop("cm")
        by_source_reports[src_name] = report

        cm_file = (
            out_dir / f"test_confusion_{src_name}.csv"
            if is_multi_source
            else out_dir / "test_confusion.csv"
        )
        with cm_file.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["true_label", *label_list])
            for row_idx, lbl in enumerate(label_list):
                writer.writerow([lbl, *cm_src[row_idx].tolist()])

        conf_file = (
            out_dir / f"test_top_confusions_{src_name}.csv"
            if is_multi_source
            else out_dir / "test_top_confusions.csv"
        )
        with conf_file.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f, fieldnames=["true_class", "predicted_class", "count", "share_of_true"]
            )
            writer.writeheader()
            writer.writerows(report["top_confusions"])

    eval_date = datetime.now(UTC).isoformat()
    model_sha = sha256_file(args.model)
    labels_sha = sha256_file(args.labels)
    manifest_sha = sha256_file(args.manifest)

    metrics_payload: dict[str, Any] = {
        "tag": args.tag or None,
        "sources_evaluated": unique_sources,
        "by_source": by_source_reports,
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

    if not is_multi_source:
        only_src = unique_sources[0]
        single_rep = by_source_reports[only_src]
        gtype_arr = np.asarray(group_types)
        cconf_arr = np.asarray(class_confs)
        flagged_arr = np.asarray(flagged_flags, dtype=bool)
        metrics_payload["overall"] = {
            "n": single_rep["n"],
            "errors": single_rep["errors"],
            "num_classes_present": single_rep["num_classes_present"],
            "accuracy": single_rep["accuracy"],
            "macro_f1": single_rep["macro_f1"],
            "weighted_f1": single_rep["weighted_f1"],
            "group_bootstrap_95ci": single_rep["group_bootstrap_95ci"],
        }
        metrics_payload["per_class"] = single_rep["per_class"]
        metrics_payload["calibration"] = single_rep["calibration"]
        if only_src == "plantvillage":
            metrics_payload["subsets"] = {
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
    else:
        metrics_payload["note"] = (
            "Per-source reporting only; no pooled headline across sources per EVAL_PROTOCOL_V2.md."
        )

    (out_dir / "test_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2) + "\n", encoding="utf-8"
    )

    lock_payload = {
        "date": eval_date,
        "tag": args.tag or None,
        "model": args.model,
        "model_sha256": model_sha,
        "manifest": args.manifest,
        "manifest_sha256": manifest_sha,
        "sources": unique_sources,
        "n_rows": len(test_rows),
        "forced": bool(args.force),
    }
    lock_text = json.dumps(lock_payload, indent=2) + "\n"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(lock_text, encoding="utf-8")
    if lock_path.resolve() == LOCK_FILE_PATH.resolve():
        out_lock = out_dir / lock_path.name
        if out_lock.resolve() != lock_path.resolve():
            out_lock.write_text(lock_text, encoding="utf-8")

    # Plain-English summary (reported strictly per source when multiple sources exist)
    print("=== Test Evaluation Summary ===")
    for src_name, rep in by_source_reports.items():
        acc_ci = rep["group_bootstrap_95ci"]["accuracy"]
        f1_ci = rep["group_bootstrap_95ci"]["macro_f1"]
        print(
            f"\n[{src_name}] (n={rep['n']}, classes={rep['num_classes_present']}, "
            f"errors={rep['errors']}): "
            f"accuracy={rep['accuracy']:.4f} (95% CI [{acc_ci[0]:.4f}, {acc_ci[1]:.4f}]) | "
            f"macro_f1={rep['macro_f1']:.4f} (95% CI [{f1_ci[0]:.4f}, {f1_ci[1]:.4f}]) | "
            f"weighted_f1={rep['weighted_f1']:.4f}"
        )
        cal = rep["calibration"]
        print(
            f"  Calibration: ECE={cal['ece']:.4f} | "
            f"mean_conf(correct)={cal['mean_conf_correct']:.4f} | "
            f"mean_conf(incorrect)={cal['mean_conf_incorrect']:.4f}"
        )
        worst_5 = sorted(
            ((lbl, m["recall"], m["support"]) for lbl, m in rep["per_class"].items()),
            key=lambda item: (item[1], item[0]),
        )[:5]
        print(f"  Worst 5 classes by recall: {worst_5}")
        print("  Top confusions:")
        for item in rep["top_confusions"][:5]:
            print(
                f"    {item['true_class']} -> {item['predicted_class']}: "
                f"{item['count']} ({100 * float(item['share_of_true']):.2f}%)"
            )

    print(f"\nWrote reports to {out_dir} and lock file to {lock_path}")


if __name__ == "__main__":
    main()
