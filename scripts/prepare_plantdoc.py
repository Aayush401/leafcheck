"""Prepare resized PlantDoc JPEGs, compute hashes/md5, and audit near-duplicates."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

from leafcheck.classmap import PLANTDOC_TO_PV
from leafcheck.imgaudit import dhash64, hamming
from leafcheck.manifest_v3 import cluster_hashes, min_hamming_to_ref

_RESAMPLE_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR
_INDEX_FIELDS = (
    "path",
    "orig_split",
    "orig_class",
    "orig_filename",
    "orig_width",
    "orig_height",
    "md5_of_original",
    "dhash_hex",
)


def safe_ascii_token(name: str, *, fallback: str = "item") -> str:
    """Sanitize arbitrary filename/folder text to ASCII letters, digits, '_' and '-' only."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_-")
    return cleaned or fallback


def get_git_commit_sha(repo_dir: Path) -> str:
    """Return HEAD git commit SHA of repo_dir, or 'unknown' if unavailable."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        sha = proc.stdout.strip()
        return sha or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _summarize_md5_groups(rows: list[dict[str, Any]]) -> dict[str, int]:
    """Count exact-MD5 duplicate groups within train, within test, and across splits."""
    by_md5: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        by_md5[row["md5_of_original"]].append(row["orig_split"])

    dup_groups = {k: v for k, v in by_md5.items() if len(v) > 1}
    within_train = sum(1 for splits in dup_groups.values() if set(splits) == {"train"})
    within_test = sum(1 for splits in dup_groups.values() if set(splits) == {"test"})
    across_splits = sum(1 for splits in dup_groups.values() if len(set(splits)) > 1)
    return {
        "total_duplicate_groups": len(dup_groups),
        "within_train_groups": within_train,
        "within_test_groups": within_test,
        "across_train_test_groups": across_splits,
    }


def prepare_plantdoc(
    src_dir: Path,
    out_img_dir: Path,
    out_dir: Path,
    *,
    img_size: int = 256,
    jpeg_quality: int = 95,
    max_hamming: int = 6,
) -> dict[str, Any]:
    """Process PlantDoc train/ and test/ images into resized JPEGs plus index & audit JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_img_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    dhashes: list[int] = []
    unreadable: list[dict[str, str]] = []
    counts_by_class_split: dict[str, dict[str, int]] = defaultdict(
        lambda: {"train": 0, "test": 0}
    )

    for split_name in ("train", "test"):
        split_root = src_dir / split_name
        if not split_root.is_dir():
            raise FileNotFoundError(f"Expected directory not found: {split_root}")

        class_dirs = sorted([p for p in split_root.iterdir() if p.is_dir()], key=lambda p: p.name)
        for class_dir in class_dirs:
            orig_class = class_dir.name
            if orig_class not in PLANTDOC_TO_PV:
                raise KeyError(
                    f"Unexpected PlantDoc folder {orig_class!r} in {split_name}/ "
                    "not present in PLANTDOC_TO_PV."
                )

            safe_class = safe_ascii_token(orig_class, fallback="class")
            dest_dir = out_img_dir / "plantdoc" / split_name / safe_class
            dest_dir.mkdir(parents=True, exist_ok=True)
            used_names: set[str] = set()

            files = sorted([p for p in class_dir.iterdir() if p.is_file()], key=lambda p: p.name)
            for file_path in files:
                raw_bytes = file_path.read_bytes()
                md5_hex = hashlib.md5(raw_bytes).hexdigest()

                try:
                    with Image.open(io.BytesIO(raw_bytes)) as img:
                        img.load()
                        orig_w, orig_h = img.size
                        rgb = img.convert("RGB")
                except (OSError, SyntaxError, UnidentifiedImageError, ValueError) as exc:
                    unreadable.append(
                        {
                            "orig_split": split_name,
                            "orig_class": orig_class,
                            "orig_filename": file_path.name,
                            "error": str(exc),
                        }
                    )
                    continue

                base_stem = safe_ascii_token(file_path.stem, fallback="img")
                candidate = f"{base_stem}.jpg"
                counter = 1
                while candidate in used_names:
                    candidate = f"{base_stem}__{counter}.jpg"
                    counter += 1
                used_names.add(candidate)

                dest_path = dest_dir / candidate
                resized = rgb.resize((img_size, img_size), _RESAMPLE_BILINEAR)
                resized.save(dest_path, format="JPEG", quality=jpeg_quality)

                dhash_val = dhash64(rgb)
                rel_path = dest_path.relative_to(out_img_dir).as_posix()
                rows.append(
                    {
                        "path": rel_path,
                        "orig_split": split_name,
                        "orig_class": orig_class,
                        "orig_filename": file_path.name,
                        "orig_width": orig_w,
                        "orig_height": orig_h,
                        "md5_of_original": md5_hex,
                        "dhash_hex": f"{dhash_val:016x}",
                    }
                )
                dhashes.append(dhash_val)
                counts_by_class_split[orig_class][split_name] += 1

    index_path = out_dir / "plantdoc_index.csv"
    with index_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(_INDEX_FIELDS))
        writer.writeheader()
        writer.writerows(rows)

    md5_stats = _summarize_md5_groups(rows)

    clusters = cluster_hashes(dhashes, md5s=None, max_dist=max_hamming)
    cluster_members: dict[int, list[int]] = defaultdict(list)
    for idx, cid in enumerate(clusters):
        cluster_members[cid].append(idx)

    multi_clusters = [idxs for idxs in cluster_members.values() if len(idxs) > 1]
    images_in_multi = sum(len(idxs) for idxs in multi_clusters)
    spanning_clusters = sum(
        1
        for idxs in cluster_members.values()
        if len({rows[i]["orig_split"] for i in idxs}) > 1
    )

    train_dhashes = [dhashes[i] for i, r in enumerate(rows) if r["orig_split"] == "train"]
    test_indices = [i for i, r in enumerate(rows) if r["orig_split"] == "test"]
    test_dhashes = [dhashes[i] for i in test_indices]
    min_dists = min_hamming_to_ref(test_dhashes, train_dhashes)
    test_near_dup_indices = [
        test_indices[pos]
        for pos, dist in enumerate(min_dists.tolist())
        if train_dhashes and dist <= max_hamming
    ]
    # Cross-check one sample pair distance with imgaudit.hamming when matches exist.
    if test_near_dup_indices and train_dhashes:
        sample_q = dhashes[test_near_dup_indices[0]]
        if not any(hamming(sample_q, th) <= max_hamming for th in train_dhashes):
            raise AssertionError("Near-duplicate distance consistency check failed.")

    stem_counts = Counter(Path(r["orig_filename"]).stem.lower() for r in rows)
    dup_stems = sum(1 for c in stem_counts.values() if c > 1)
    dup_stem_images = sum(c for c in stem_counts.values() if c > 1)

    commit_sha = get_git_commit_sha(src_dir)
    summary: dict[str, Any] = {
        "src_dir": str(src_dir),
        "out_img_dir": str(out_img_dir),
        "plantdoc_commit_sha": commit_sha,
        "total_images": len(rows),
        "train_images": sum(1 for r in rows if r["orig_split"] == "train"),
        "test_images": len(test_indices),
        "unreadable_count": len(unreadable),
        "unreadable_files": unreadable,
        "counts_by_class_split": {k: dict(v) for k, v in sorted(counts_by_class_split.items())},
        "md5_duplicates": md5_stats,
        "near_duplicates": {
            "max_hamming": max_hamming,
            "total_clusters": len(cluster_members),
            "multi_image_clusters": len(multi_clusters),
            "images_in_multi_image_clusters": images_in_multi,
            "clusters_spanning_train_and_test": spanning_clusters,
            "test_images_with_train_near_dup": len(test_near_dup_indices),
        },
        "stem_duplicates": {
            "duplicate_stem_groups": dup_stems,
            "images_sharing_stem": dup_stem_images,
        },
    }

    summary_path = out_dir / "prepare_plantdoc_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"PlantDoc commit SHA: {commit_sha}")
    print(f"Written index: {index_path} ({len(rows)} readable, {len(unreadable)} unreadable)")
    print("\nCounts per class and split:")
    for cls_name, counts in sorted(counts_by_class_split.items()):
        print(f"  {cls_name}: train={counts['train']}, test={counts['test']}")
    if unreadable:
        print("\nUnreadable files:")
        for bad in unreadable:
            print(f"  {bad['orig_split']}/{bad['orig_class']}/{bad['orig_filename']}: {bad['error']}")
    print(f"\nExact MD5 duplicates: {md5_stats}")
    print(
        "Near-duplicate clusters (Hamming <= "
        f"{max_hamming}): clusters={len(cluster_members)}, "
        f"multi_clusters={len(multi_clusters)}, "
        f"images_in_multi={images_in_multi}, "
        f"spanning_train_test={spanning_clusters}, "
        f"test_near_dup_in_train={len(test_near_dup_indices)}"
    )
    print(
        f"Filename stem duplicates: groups={dup_stems}, images={dup_stem_images}"
    )
    return summary


def main() -> int:
    """CLI entrypoint for PlantDoc dataset preparation and duplicate audit."""
    parser = argparse.ArgumentParser(description="Prepare PlantDoc images and audit duplicates.")
    parser.add_argument("--src", required=True, help="Path to cloned PlantDoc-Dataset repository.")
    parser.add_argument(
        "--out-img",
        default="/kaggle/temp/pv",
        help="Root directory where resized JPEGs are written (default: /kaggle/temp/pv).",
    )
    parser.add_argument("--out", required=True, help="Output directory for index CSV and JSON.")
    args = parser.parse_args()

    np.random.seed(0)
    prepare_plantdoc(
        src_dir=Path(args.src),
        out_img_dir=Path(args.out_img),
        out_dir=Path(args.out),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
