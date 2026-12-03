"""Download PlantVillage data.zip, extract manifest images, and audit/featurise each file."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import statistics
import sys
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

DEFAULT_SHA = "9e97599868962bd0079b8db4b7f1efa9185fa1e7"
DATASET_REPO = "mohanty/PlantVillage"
PROGRESS_EVERY = 5000


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Extract manifest images from PlantVillage data.zip and build audit/features."
    )
    parser.add_argument(
        "--manifest",
        default="manifests/splits_v2.csv",
        help="Path to split manifest CSV (default: manifests/splits_v2.csv).",
    )
    parser.add_argument(
        "--img-dir",
        default="data/plantvillage",
        help="Directory to extract manifest images into (default: data/plantvillage).",
    )
    parser.add_argument(
        "--out",
        default="data/audit",
        help="Output directory for image_audit.csv, features_hist.npz, and summary JSON.",
    )
    parser.add_argument(
        "--sha",
        default=DEFAULT_SHA,
        help=f"Pinned Hugging Face dataset commit SHA (default: {DEFAULT_SHA}).",
    )
    return parser.parse_args(argv)


def _discover_zip_prefix(zip_names: set[str], manifest_paths: list[str]) -> str:
    """Discover the prefix inside data.zip such that <prefix> + manifest_path exists."""
    sample = manifest_paths[0]
    candidates: list[str] = []
    for zname in zip_names:
        if zname == sample:
            candidates.append("")
        elif zname.endswith("/" + sample):
            candidates.append(zname[: len(zname) - len(sample)])

    if not candidates:
        return ""

    return max(
        candidates,
        key=lambda pref: sum(1 for mpath in manifest_paths[:200] if (pref + mpath) in zip_names),
    )


def main(argv: list[str] | None = None) -> None:
    """Download data.zip, verify 100% of manifest paths, extract, and compute audit outputs."""
    args = parse_args(argv)

    src_dir = Path(__file__).resolve().parents[1] / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    import numpy as np
    from huggingface_hub import hf_hub_download
    from PIL import Image, UnidentifiedImageError

    from leafcheck.imgaudit import color_features, dhash64

    manifest_path = Path(args.manifest)
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        manifest_rows = list(csv.DictReader(f))

    if not manifest_rows:
        raise RuntimeError(f"Manifest {manifest_path} is empty.")

    manifest_paths = [row["path"] for row in manifest_rows]
    zip_local_path = Path(
        hf_hub_download(
            repo_id=DATASET_REPO,
            filename="data.zip",
            repo_type="dataset",
            revision=args.sha,
        )
    )

    img_dir = Path(args.img_dir)
    out_dir = Path(args.out)
    img_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir_resolved = img_dir.resolve()

    audit_rows: list[dict[str, Any]] = []
    feat_paths: list[str] = []
    feat_vectors: list[np.ndarray] = []
    unreadable_files: list[dict[str, str]] = []
    size_counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()
    byte_sizes: list[int] = []
    md5_counts: Counter[str] = Counter()

    with zipfile.ZipFile(zip_local_path, "r") as zf:
        file_entries = [info.filename for info in zf.infolist() if not info.is_dir()]
        print("First 5 zip entries:", file_entries[:5])
        zip_name_set = set(file_entries)

        prefix = _discover_zip_prefix(zip_name_set, manifest_paths)
        print(f"Discovered zip prefix: {prefix!r}")

        missing = [mpath for mpath in manifest_paths if (prefix + mpath) not in zip_name_set]
        if missing:
            raise RuntimeError(
                f"Missing {len(missing)} of {len(manifest_paths)} manifest paths in data.zip "
                f"(prefix={prefix!r}). First 10 missing examples: {missing[:10]}"
            )

        total = len(manifest_rows)
        for idx, row in enumerate(manifest_rows):
            rel_path = row["path"]
            rel_posix = PurePosixPath(rel_path)
            if rel_posix.is_absolute() or ".." in rel_posix.parts:
                raise RuntimeError(f"Unsafe relative path in manifest: {rel_path!r}")

            dest = img_dir.joinpath(*rel_posix.parts)
            if not dest.resolve().is_relative_to(img_dir_resolved):
                raise RuntimeError(f"Path escapes --img-dir: {rel_path!r}")

            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(prefix + rel_path, "r") as src_f:
                raw_bytes = src_f.read()
            dest.write_bytes(raw_bytes)

            n_bytes = len(raw_bytes)
            md5_hex = hashlib.md5(raw_bytes).hexdigest()
            byte_sizes.append(n_bytes)
            md5_counts[md5_hex] += 1

            width: int | str = ""
            height: int | str = ""
            mode = ""
            dhash_hex = ""

            try:
                with Image.open(io.BytesIO(raw_bytes)) as img:
                    img.load()
                    width, height = img.size
                    mode = img.mode
                    dhash_hex = f"{dhash64(img):016x}"
                    feats = color_features(img)
                size_counts[f"{width}x{height}"] += 1
                mode_counts[mode] += 1
                feat_paths.append(rel_path)
                feat_vectors.append(feats)
            except (OSError, SyntaxError, UnidentifiedImageError, ValueError) as exc:
                unreadable_files.append({"path": rel_path, "error": f"{type(exc).__name__}: {exc}"})

            audit_rows.append(
                {
                    "path": rel_path,
                    "split": row["split"],
                    "label": row["label"],
                    "group_type": row["group_type"],
                    "class_confidence": row["class_confidence"],
                    "width": width,
                    "height": height,
                    "mode": mode,
                    "bytes": n_bytes,
                    "md5": md5_hex,
                    "dhash": dhash_hex,
                }
            )

            processed = idx + 1
            if processed % PROGRESS_EVERY == 0 or processed == total:
                print(f"Processed {processed}/{total} images...")

    audit_csv_path = out_dir / "image_audit.csv"
    audit_fields = [
        "path",
        "split",
        "label",
        "group_type",
        "class_confidence",
        "width",
        "height",
        "mode",
        "bytes",
        "md5",
        "dhash",
    ]
    with audit_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=audit_fields)
        writer.writeheader()
        writer.writerows(audit_rows)

    features_matrix = (
        np.vstack(feat_vectors).astype(np.float32)
        if feat_vectors
        else np.empty((0, 54), dtype=np.float32)
    )
    npz_path = out_dir / "features_hist.npz"
    np.savez_compressed(
        npz_path,
        paths=np.asarray(feat_paths, dtype=str),
        features=features_matrix,
    )

    dup_md5_groups = sum(1 for cnt in md5_counts.values() if cnt > 1)
    summary = {
        "dataset": DATASET_REPO,
        "dataset_commit_sha": args.sha,
        "zip_prefix": prefix,
        "total_manifest_paths": len(manifest_rows),
        "readable_images": len(feat_paths),
        "unreadable_count": len(unreadable_files),
        "unreadable_files": unreadable_files,
        "image_size_counts": dict(size_counts.most_common()),
        "mode_counts": dict(mode_counts.most_common()),
        "bytes_stats": {
            "min": min(byte_sizes) if byte_sizes else 0,
            "max": max(byte_sizes) if byte_sizes else 0,
            "mean": round(statistics.mean(byte_sizes), 2) if byte_sizes else 0.0,
            "median": statistics.median(byte_sizes) if byte_sizes else 0,
            "total": sum(byte_sizes),
        },
        "distinct_md5_count": len(md5_counts),
        "duplicate_md5_groups": dup_md5_groups,
    }
    summary_path = out_dir / "prepare_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print()
    print(
        f"Prepared {summary['readable_images']}/{summary['total_manifest_paths']} readable images "
        f"(unreadable={summary['unreadable_count']})."
    )
    print(
        f"Distinct MD5s: {summary['distinct_md5_count']} | "
        f"MD5s appearing >1 time: {summary['duplicate_md5_groups']}"
    )
    print(f"Modes: {summary['mode_counts']} | Top sizes: {size_counts.most_common(5)}")
    print(f"Wrote {audit_csv_path}, {npz_path}, and {summary_path}")


if __name__ == "__main__":
    main()
