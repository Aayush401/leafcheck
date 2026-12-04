"""Download PlantVillage data.zip and extract only the manifest images, skipping existing files."""

from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path, PurePosixPath

DATASET_REPO = "mohanty/PlantVillage"
DEFAULT_SHA = "9e97599868962bd0079b8db4b7f1efa9185fa1e7"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Extract manifest images from PlantVillage data.zip into --img-dir."
    )
    parser.add_argument(
        "--manifest",
        default="manifests/splits_v2.csv",
        help="Path to split manifest CSV (default: manifests/splits_v2.csv).",
    )
    parser.add_argument(
        "--img-dir",
        default="data/plantvillage",
        help="Destination directory for extracted images (default: data/plantvillage).",
    )
    parser.add_argument(
        "--sha",
        default=DEFAULT_SHA,
        help=f"Pinned Hugging Face dataset commit SHA (default: {DEFAULT_SHA}).",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["all"],
        help="Optional split(s) to extract (e.g. --splits test, or 'all'). Default: all.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Verify all manifest paths in data.zip and extract missing files into --img-dir."""
    args = parse_args(argv)

    src_dir = Path(__file__).resolve().parents[1] / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from huggingface_hub import hf_hub_download

    from leafcheck.trainutils import load_manifest

    splits_filter = None if "all" in args.splits else args.splits
    rows = load_manifest(args.manifest, splits=splits_filter)
    if not rows:
        raise RuntimeError(f"No rows matched splits={args.splits!r} in {args.manifest}.")

    manifest_paths = [row["path"] for row in rows]
    zip_path = Path(
        hf_hub_download(
            repo_id=DATASET_REPO,
            filename="data.zip",
            repo_type="dataset",
            revision=args.sha,
        )
    )

    img_dir = Path(args.img_dir)
    img_dir.mkdir(parents=True, exist_ok=True)
    img_dir_resolved = img_dir.resolve()

    extracted = 0
    skipped = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        info_by_name = {info.filename: info for info in zf.infolist() if not info.is_dir()}
        missing = [p for p in manifest_paths if p not in info_by_name]
        if missing:
            raise RuntimeError(
                f"Missing {len(missing)} of {len(manifest_paths)} manifest paths in data.zip. "
                f"First 10 missing examples: {missing[:10]}"
            )

        for rel_path in manifest_paths:
            rel_posix = PurePosixPath(rel_path)
            if rel_posix.is_absolute() or ".." in rel_posix.parts:
                raise RuntimeError(f"Unsafe relative path in manifest: {rel_path!r}")

            dest = img_dir.joinpath(*rel_posix.parts)
            if not dest.resolve().is_relative_to(img_dir_resolved):
                raise RuntimeError(f"Path escapes --img-dir: {rel_path!r}")

            zinfo = info_by_name[rel_path]
            if dest.exists() and dest.stat().st_size == zinfo.file_size:
                skipped += 1
                continue

            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(zinfo, "r") as src_f, dest.open("wb") as dst_f:
                shutil.copyfileobj(src_f, dst_f)
            extracted += 1

    print(
        f"Manifest paths: {len(manifest_paths)} | "
        f"Extracted: {extracted} | Skipped existing: {skipped}"
    )


if __name__ == "__main__":
    main()
