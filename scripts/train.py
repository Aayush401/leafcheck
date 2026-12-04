"""Stage 3 / v2 training script for LeafCheck (train + val only; never test or excluded)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

BASELINE_REPORT_PATH = Path("reports/stage2/baselines.json")
REFERENCE_LABELS_PATH = Path("models/labels.json")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train LeafCheck classifier on train/val splits (never test or excluded)."
    )
    parser.add_argument("--manifest", default="manifests/splits_v2.csv")
    parser.add_argument("--img-dir", default="data/plantvillage")
    parser.add_argument("--out", default="runs/effnet_b0")
    parser.add_argument("--model", default="efficientnet_b0.ra_in1k")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--plantdoc-repeat",
        type=int,
        default=1,
        help="Repeat each PlantDoc train row N times per epoch (default: 1).",
    )
    parser.add_argument(
        "--aug",
        choices=("basic", "strong"),
        default="basic",
        help="Train augmentation preset: 'basic' (v1) or 'strong' (v2).",
    )
    parser.add_argument(
        "--max-train",
        type=int,
        default=None,
        help="Optional stratified cap on train rows for quick smoke tests.",
    )
    parser.add_argument(
        "--max-val",
        type=int,
        default=None,
        help="Optional stratified cap on val rows for quick smoke tests.",
    )
    return parser.parse_args(argv)


def _get_git_sha() -> str:
    """Return current git commit SHA, or 'unknown' if unavailable."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _load_stage2_baselines(path: Path) -> dict[str, Any]:
    """Load Stage 2 validation baselines JSON if present."""
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "evaluated_split": data.get("evaluated_split"),
        "seed": data.get("seed"),
        "models": data.get("models", {}),
    }


def _build_train_aug(transforms: Any, img_size: int, aug_mode: str) -> Any:
    """Construct torchvision train augmentation pipeline ('basic' or 'strong')."""
    if aug_mode == "basic":
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(img_size, scale=(0.5, 1.0), ratio=(0.9, 1.1)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
            ]
        )
    if aug_mode == "strong":
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(img_size, scale=(0.5, 1.0), ratio=(0.9, 1.1)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(30),
                transforms.RandomApply(
                    [transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))],
                    p=0.3,
                ),
                transforms.RandomGrayscale(p=0.1),
                transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.05),
            ]
        )
    raise ValueError(f"Unsupported --aug preset: {aug_mode!r}")


def _evaluate_predictions(
    model: Any,
    val_loader: Any,
    device: Any,
    use_amp: bool,
) -> tuple[Any, Any]:
    """Run validation inference and return (y_true, y_pred) numpy arrays."""
    import numpy as np
    import torch

    model.eval()
    all_preds: list[Any] = []
    all_targets: list[Any] = []

    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs = inputs.to(device=device, non_blocking=True, memory_format=torch.channels_last)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(inputs)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.append(preds)
            all_targets.append(targets.numpy())

    return np.concatenate(all_targets), np.concatenate(all_preds)


def main(argv: list[str] | None = None) -> None:
    """Train timm model on train split, evaluate on val split only, and save artifacts."""
    args = parse_args(argv)

    src_dir = Path(__file__).resolve().parents[1] / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    import numpy as np
    import timm
    import torch
    import torchvision
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms

    from leafcheck.metrics import per_class_prf
    from leafcheck.preprocess import IMG_SIZE, normalize_array, preprocess_pil
    from leafcheck.trainutils import (
        build_label_index,
        class_weights,
        compute_metrics_by_source,
        expand_plantdoc_train_rows,
        load_manifest,
        row_source,
        set_seed,
        stratified_subset,
    )

    # SAFETY: test and excluded splits must never be loaded or evaluated during training.
    train_rows = load_manifest(args.manifest, splits="train")
    val_rows = load_manifest(args.manifest, splits="val")
    assert all(r["split"] == "train" for r in train_rows)
    assert all(r["split"] == "val" for r in val_rows)
    assert all(r["split"] not in ("test", "excluded") for r in train_rows + val_rows)

    label_list = build_label_index(train_rows)
    if REFERENCE_LABELS_PATH.is_file():
        ref_raw = json.loads(REFERENCE_LABELS_PATH.read_text(encoding="utf-8"))
        ref_labels = [str(ref_raw[str(i)]["label"]) for i in range(len(ref_raw))]
        assert len(ref_labels) == 38, f"Expected 38 labels in {REFERENCE_LABELS_PATH}"
        assert label_list == ref_labels, (
            f"Sorted train labels do not match {REFERENCE_LABELS_PATH} order."
        )
    label_to_idx = {lbl: idx for idx, lbl in enumerate(label_list)}

    label_meta: dict[str, dict[str, str]] = {}
    for row in train_rows:
        lbl = row["label"]
        if lbl not in label_meta:
            label_meta[lbl] = {"label": lbl, "crop": row["crop"], "disease": row["disease"]}

    train_rows = stratified_subset(train_rows, args.max_train, seed=args.seed)
    val_rows = stratified_subset(val_rows, args.max_val, seed=args.seed)
    train_rows = expand_plantdoc_train_rows(train_rows, repeat=args.plantdoc_repeat)
    assert all(r["split"] == "train" for r in train_rows)
    assert all(r["split"] not in ("test", "excluded") for r in train_rows + val_rows)

    set_seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    train_aug = _build_train_aug(transforms, IMG_SIZE, args.aug)
    val_sources = [row_source(row) for row in val_rows]

    img_dir = Path(args.img_dir)

    class _LeafDataset(Dataset[tuple[torch.Tensor, int]]):
        def __init__(self, rows: list[dict[str, str]], is_train: bool) -> None:
            self.rows = rows
            self.is_train = is_train

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
            row = self.rows[idx]
            img_path = img_dir.joinpath(*PurePosixPath(row["path"]).parts)
            with Image.open(img_path) as img:
                if self.is_train:
                    aug_img = train_aug(img.convert("RGB"))
                    arr = normalize_array(np.asarray(aug_img, dtype=np.uint8))
                else:
                    arr = preprocess_pil(img)
            return torch.from_numpy(arr), label_to_idx[row["label"]]

    def _seed_worker(worker_id: int) -> None:
        worker_seed = (torch.initial_seed() + worker_id) % (2**32)
        np.random.seed(worker_seed)
        random.seed(worker_seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    loader_gen = torch.Generator().manual_seed(args.seed)

    train_ds = _LeafDataset(train_rows, is_train=True)
    val_ds = _LeafDataset(val_rows, is_train=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=len(train_ds) >= args.batch_size,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        worker_init_fn=_seed_worker,
        generator=loader_gen,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        worker_init_fn=_seed_worker,
        generator=loader_gen,
    )

    model = timm.create_model(args.model, pretrained=True, num_classes=len(label_list))
    model = model.to(device=device, memory_format=torch.channels_last)

    # Class weights use expanded train counts (including --plantdoc-repeat).
    train_counts_counter = Counter(row["label"] for row in train_rows)
    counts_arr = [max(1, train_counts_counter[lbl]) for lbl in label_list]
    weights = class_weights(counts_arr, power=0.5)
    weight_tensor = torch.tensor(weights, dtype=torch.float32, device=device)

    criterion = torch.nn.CrossEntropyLoss(
        weight=weight_tensor,
        label_smoothing=args.label_smoothing,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    steps_per_epoch = max(1, len(train_loader))
    warmup_steps = steps_per_epoch
    total_steps = max(1, args.epochs * steps_per_epoch)

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if total_steps <= warmup_steps:
            return 1.0
        progress = float(step - warmup_steps) / float(total_steps - warmup_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_csv_path = out_dir / "train_log.csv"
    best_ckpt_path = out_dir / "best.pt"

    with log_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "epoch",
                "train_loss",
                "val_accuracy",
                "val_macro_f1",
                "pv_val_accuracy",
                "pv_val_macro_f1",
                "pd_val_accuracy",
                "pd_val_macro_f1",
                "lr",
                "epoch_sec",
                "imgs_per_sec",
            ]
        )

    best_macro_f1 = -1.0
    best_epoch = 0
    train_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        running_loss = 0.0
        seen_samples = 0

        for inputs, targets in train_loader:
            inputs = inputs.to(device=device, non_blocking=True, memory_format=torch.channels_last)
            targets = targets.to(device=device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(inputs)
                loss = criterion(logits, targets)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            bs = int(targets.size(0))
            running_loss += float(loss.item()) * bs
            seen_samples += bs

        train_loss = running_loss / max(1, seen_samples)
        y_true, y_pred = _evaluate_predictions(model, val_loader, device, use_amp)
        val_summary = compute_metrics_by_source(y_true, y_pred, val_sources, len(label_list))
        combined = val_summary["combined"]
        by_src = val_summary["by_source"]
        val_acc = float(combined["accuracy"])
        val_f1 = float(combined["macro_f1"])
        pv_metrics = by_src.get("plantvillage")
        pd_metrics = by_src.get("plantdoc")

        epoch_sec = time.perf_counter() - epoch_start
        imgs_per_sec = float(seen_samples) / max(1e-6, epoch_sec)
        current_lr = float(optimizer.param_groups[0]["lr"])

        pv_str = (
            f" | pv={pv_metrics['accuracy']:.4f}/{pv_metrics['macro_f1']:.4f}"
            if pv_metrics
            else ""
        )
        pd_str = (
            f" | pd={pd_metrics['accuracy']:.4f}/{pd_metrics['macro_f1']:.4f}"
            if pd_metrics
            else ""
        )
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"train_loss={train_loss:.4f} | val_acc={val_acc:.4f} | "
            f"val_macro_f1={val_f1:.4f}{pv_str}{pd_str} | lr={current_lr:.2e} | "
            f"{epoch_sec:.1f}s ({imgs_per_sec:.1f} img/s)"
        )

        with log_csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    epoch,
                    f"{train_loss:.6f}",
                    f"{val_acc:.6f}",
                    f"{val_f1:.6f}",
                    f"{pv_metrics['accuracy']:.6f}" if pv_metrics else "",
                    f"{pv_metrics['macro_f1']:.6f}" if pv_metrics else "",
                    f"{pd_metrics['accuracy']:.6f}" if pd_metrics else "",
                    f"{pd_metrics['macro_f1']:.6f}" if pd_metrics else "",
                    f"{current_lr:.8e}",
                    f"{epoch_sec:.2f}",
                    f"{imgs_per_sec:.2f}",
                ]
            )

        if val_f1 > best_macro_f1:
            best_macro_f1 = val_f1
            best_epoch = epoch
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "labels": label_list,
                    "config": vars(args),
                    "epoch": epoch,
                    "val_macro_f1": val_f1,
                    "val_accuracy": val_acc,
                },
                best_ckpt_path,
            )

    total_train_sec = time.perf_counter() - train_start

    # Reload the best checkpoint and write final validation artifacts.
    best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["state_dict"])
    final_true, final_pred = _evaluate_predictions(model, val_loader, device, use_amp)
    final_summary = compute_metrics_by_source(final_true, final_pred, val_sources, len(label_list))
    final_cm = final_summary["cm_combined"]
    final_acc = float(final_summary["combined"]["accuracy"])
    final_f1 = float(final_summary["combined"]["macro_f1"])
    final_by_source = {
        src_name: {
            "n": m["n"],
            "n_classes_present": m["n_classes_present"],
            "accuracy": round(float(m["accuracy"]), 4),
            "macro_f1": round(float(m["macro_f1"]), 4),
        }
        for src_name, m in final_summary["by_source"].items()
    }
    prec, rec, f1_per_cls, support = per_class_prf(final_cm)

    labels_payload = {str(idx): label_meta[lbl] for idx, lbl in enumerate(label_list)}
    labels_path = out_dir / "labels.json"
    labels_path.write_text(json.dumps(labels_payload, indent=2) + "\n", encoding="utf-8")

    confusion_path = out_dir / "val_confusion.csv"
    with confusion_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true_label", *label_list])
        for row_idx, lbl in enumerate(label_list):
            writer.writerow([lbl, *final_cm[row_idx].tolist()])

    per_class_metrics = {
        lbl: {
            "precision": round(float(prec[idx]), 4),
            "recall": round(float(rec[idx]), 4),
            "f1": round(float(f1_per_cls[idx]), 4),
            "support": int(support[idx]),
        }
        for idx, lbl in enumerate(label_list)
    }

    stage2_baselines = _load_stage2_baselines(BASELINE_REPORT_PATH)
    num_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    summary = {
        "args": vars(args),
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_val_accuracy": round(final_acc, 4),
        "best_val_macro_f1": round(final_f1, 4),
        "best_val_by_source": final_by_source,
        "per_class": per_class_metrics,
        "stage2_baselines": stage2_baselines,
        "num_parameters": int(num_params),
        "trainable_parameters": int(trainable_params),
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "timm": timm.__version__,
        },
        "gpu_name": gpu_name,
        "total_train_time_sec": round(total_train_sec, 2),
        "git_commit_sha": _get_git_sha(),
    }
    summary_path = out_dir / "train_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    rf_base = stage2_baselines.get("models", {}).get("random_forest", {})
    rf_acc = rf_base.get("accuracy")
    rf_f1 = rf_base.get("macro_f1")
    worst_5 = sorted(
        ((lbl, m["f1"], m["support"]) for lbl, m in per_class_metrics.items()),
        key=lambda item: (item[1], item[0]),
    )[:5]

    print()
    print(
        f"Best epoch {best_epoch}: val_accuracy={final_acc:.4f}, val_macro_f1={final_f1:.4f} "
        f"(total time {total_train_sec:.1f}s on {gpu_name})"
    )
    print(f"Best epoch by source: {final_by_source}")
    if rf_acc is not None and rf_f1 is not None:
        print(
            f"Stage 2 Random Forest baseline: val_accuracy={rf_acc:.4f} "
            f"(delta {final_acc - rf_acc:+.4f}), "
            f"val_macro_f1={rf_f1:.4f} (delta {final_f1 - rf_f1:+.4f})"
        )
    print(f"Worst 5 validation classes by F1: {worst_5}")
    print(f"Wrote {best_ckpt_path}, {labels_path}, {confusion_path}, and {summary_path}")


if __name__ == "__main__":
    main()
