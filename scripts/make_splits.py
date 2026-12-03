"""Build reproducible leaf-grouped train/val/test split manifests (v2) for PlantVillage."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

EXPECTED_TOTAL_PHOTOS = 54_305
EXPECTED_NUM_CLASSES = 38
SPLIT_FRACS = (0.70, 0.15, 0.15)
CLASS_ALIASES = {"Apple_Frogeye Spot": "Apple___Black_rot"}
CLASS_MAX_BLOCK_OVERRIDE = {
    "Grape___healthy": 100,
    "Tomato___Tomato_mosaic_virus": 100,
}
MAX_PROXY_LEAKAGE_PCT = 0.5
LOW_CONFIDENCE_MIN_GROUPS = 10
MIN_TEST_WARNING_THRESHOLD = 10
TRAIN_SHARE_RANGE = (0.60, 0.80)
EVAL_SHARE_RANGE = (0.08, 0.25)
MAX_UNNUMBERED_WARN_FRAC = 0.20


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Build leaf-grouped PlantVillage manifests (splits_v2) via huggingface_hub."
    )
    parser.add_argument(
        "--out",
        default="manifests",
        help="Output directory for splits_v2.csv and splits_v2_meta.json (default: manifests).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for greedy group splitting (default: 42).",
    )
    parser.add_argument(
        "--proxy-gap",
        type=int,
        default=20,
        help="Max number gap before starting a new proxy group (default: 20).",
    )
    parser.add_argument(
        "--proxy-max",
        type=int,
        default=250,
        help="Max photos per proxy group block (default: 250).",
    )
    parser.add_argument(
        "--dataset",
        default="mohanty/PlantVillage",
        help="Hugging Face dataset repository ID (default: mohanty/PlantVillage).",
    )
    return parser.parse_args(argv)


def _split_crop_disease(class_name: str) -> tuple[str, str]:
    """Split a PlantVillage class name like 'Apple___Black_rot' into (crop, disease)."""
    if "___" in class_name:
        crop, disease = class_name.split("___", 1)
        return crop, disease
    return class_name, ""


def _read_split_lines(
    split_file: Path,
    official_split: str,
    parse_path_fn: Any,
) -> list[dict[str, Any]]:
    """Read and parse all non-empty image paths from a split text file."""
    rows: list[dict[str, Any]] = []
    with split_file.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            class_name, short_name, prefix, number = parse_path_fn(line)
            crop, disease = _split_crop_disease(class_name)
            has_uuid_prefix = "___" in PurePosixPath(line.replace("\\", "/")).stem
            rows.append(
                {
                    "path": line,
                    "label": class_name,
                    "class_name": class_name,
                    "crop": crop,
                    "disease": disease,
                    "short_name": short_name,
                    "prefix": prefix,
                    "number": number,
                    "has_uuid_prefix": has_uuid_prefix,
                    "official_split": official_split,
                    "group_id": None,
                    "group_type": None,
                    "class_confidence": None,
                    "split": None,
                }
            )
    return rows


def _format_class_split_table(per_class: dict[str, dict[str, Any]]) -> str:
    """Format per-class verified/proxy counts, shares, groups, unnumbered, and status."""
    classes = sorted(per_class)
    width = max([len("Class"), *(len(c) for c in classes)])
    header = (
        f"{'Class':<{width}}  {'grp':>4} {'conf':<6} "
        f"{'lm_tr':>5} {'lm_va':>5} {'lm_te':>5}  "
        f"{'px_tr':>5} {'px_va':>5} {'px_te':>5}  "
        f"{'unnum':>5} {'s_px':>4}  "
        f"{'tr%':>5} {'va%':>5} {'te%':>5}  {'status'}"
    )
    divider = "-" * len(header)
    lines = [header, divider]

    tot = {
        "grp": 0,
        "lm_tr": 0,
        "lm_va": 0,
        "lm_te": 0,
        "px_tr": 0,
        "px_va": 0,
        "px_te": 0,
        "unnum": 0,
        "s_px": 0,
        "tr": 0,
        "va": 0,
        "te": 0,
        "all": 0,
    }
    for cls_name in classes:
        info = per_class[cls_name]
        v = info["verified"]
        p = info["proxy"]
        s = info["splits"]
        sh = info["shares"]
        grp = info["groups"]
        conf = info["class_confidence"]
        unnum = info["unnumbered_photos"]
        s_px = info["singleton_proxy_groups"]
        status = info["status"] if info["not_evaluable"] else ""

        tot["grp"] += grp
        tot["lm_tr"] += v["train"]
        tot["lm_va"] += v["val"]
        tot["lm_te"] += v["test"]
        tot["px_tr"] += p["train"]
        tot["px_va"] += p["val"]
        tot["px_te"] += p["test"]
        tot["unnum"] += unnum
        tot["s_px"] += s_px
        tot["tr"] += s["train"]
        tot["va"] += s["val"]
        tot["te"] += s["test"]
        tot["all"] += info["total"]

        lines.append(
            f"{cls_name:<{width}}  {grp:>4} {conf:<6} "
            f"{v['train']:>5} {v['val']:>5} {v['test']:>5}  "
            f"{p['train']:>5} {p['val']:>5} {p['test']:>5}  "
            f"{unnum:>5} {s_px:>4}  "
            f"{100 * sh['train']:>5.1f} {100 * sh['val']:>5.1f} {100 * sh['test']:>5.1f}  "
            f"{status}"
        )

    lines.append(divider)
    tr_pct = 100.0 * tot["tr"] / tot["all"] if tot["all"] else 0.0
    va_pct = 100.0 * tot["va"] / tot["all"] if tot["all"] else 0.0
    te_pct = 100.0 * tot["te"] / tot["all"] if tot["all"] else 0.0
    lines.append(
        f"{'TOTAL':<{width}}  {tot['grp']:>4} {'':<6} "
        f"{tot['lm_tr']:>5} {tot['lm_va']:>5} {tot['lm_te']:>5}  "
        f"{tot['px_tr']:>5} {tot['px_va']:>5} {tot['px_te']:>5}  "
        f"{tot['unnum']:>5} {tot['s_px']:>4}  "
        f"{tr_pct:>5.1f} {va_pct:>5.1f} {te_pct:>5.1f}"
    )
    return "\n".join(lines)


def _compute_stats(
    rows: list[dict[str, Any]],
    confidence_by_class: dict[str, str],
) -> dict[str, Any]:
    """Compute summary counts, per-class verified/proxy split breakdown, and diagnostics."""
    class_verified: dict[str, dict[str, int]] = defaultdict(
        lambda: {"train": 0, "val": 0, "test": 0}
    )
    class_proxy: dict[str, dict[str, int]] = defaultdict(
        lambda: {"train": 0, "val": 0, "test": 0}
    )
    class_groups: dict[str, set[str]] = defaultdict(set)
    class_unnumbered: dict[str, int] = defaultdict(int)
    class_proxy_group_sizes: dict[str, Counter[str]] = defaultdict(Counter)
    group_type_counts = {"leafmap": 0, "proxy": 0}
    groups_by_type: dict[str, set[str]] = {"leafmap": set(), "proxy": set()}
    split_images = {"train": 0, "val": 0, "test": 0}
    split_groups: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    official_leaf_splits: dict[str, set[str]] = defaultdict(set)
    unnumbered_proxy_count = 0

    for row in rows:
        label = row["label"]
        gtype = row["group_type"]
        gid = row["group_id"]
        split_name = row["split"]

        group_type_counts[gtype] += 1
        groups_by_type[gtype].add(gid)
        class_groups[label].add(gid)
        if row["number"] is None:
            class_unnumbered[label] += 1

        if gtype == "leafmap":
            class_verified[label][split_name] += 1
            official_leaf_splits[gid].add(row["official_split"])
        else:
            class_proxy[label][split_name] += 1
            class_proxy_group_sizes[label][gid] += 1
            if row["number"] is None:
                unnumbered_proxy_count += 1

        split_images[split_name] += 1
        split_groups[split_name].add(gid)

    all_classes = sorted({row["label"] for row in rows})
    per_class: dict[str, dict[str, Any]] = {}
    zero_leafmap_classes: list[str] = []
    not_evaluable_classes: list[str] = []
    low_confidence_classes: list[str] = []

    for cls_name in all_classes:
        v = class_verified[cls_name]
        p = class_proxy[cls_name]
        v_tot = v["train"] + v["val"] + v["test"]
        p_tot = p["train"] + p["val"] + p["test"]
        tr = v["train"] + p["train"]
        va = v["val"] + p["val"]
        te = v["test"] + p["test"]
        tot = tr + va + te
        n_groups = len(class_groups[cls_name])
        not_evaluable = n_groups < 3
        confidence = confidence_by_class[cls_name]
        unnumbered = class_unnumbered[cls_name]
        singleton_proxy = sum(
            1 for cnt in class_proxy_group_sizes[cls_name].values() if cnt == 1
        )

        if v_tot == 0:
            zero_leafmap_classes.append(cls_name)
        if not_evaluable:
            not_evaluable_classes.append(cls_name)
        if confidence == "low":
            low_confidence_classes.append(cls_name)

        per_class[cls_name] = {
            "total": tot,
            "groups": n_groups,
            "class_confidence": confidence,
            "not_evaluable": not_evaluable,
            "status": "NOT EVALUABLE" if not_evaluable else "OK",
            "unnumbered_photos": unnumbered,
            "unnumbered_pct": round(100.0 * unnumbered / tot, 2) if tot else 0.0,
            "singleton_proxy_groups": singleton_proxy,
            "verified": {**v, "total": v_tot},
            "proxy": {**p, "total": p_tot},
            "splits": {"train": tr, "val": va, "test": te},
            "shares": {
                "train": round(tr / tot, 4) if tot else 0.0,
                "val": round(va / tot, 4) if tot else 0.0,
                "test": round(te / tot, 4) if tot else 0.0,
            },
        }

    authors_shared_leaves = sum(
        1 for seen in official_leaf_splits.values() if len(seen) > 1
    )

    return {
        "group_type_counts": group_type_counts,
        "unnumbered_proxy_photos": unnumbered_proxy_count,
        "zero_leafmap_classes": zero_leafmap_classes,
        "low_confidence_classes": low_confidence_classes,
        "not_evaluable_classes": not_evaluable_classes,
        "num_groups": {
            "total": len(groups_by_type["leafmap"] | groups_by_type["proxy"]),
            "leafmap": len(groups_by_type["leafmap"]),
            "proxy": len(groups_by_type["proxy"]),
        },
        "authors_shared_matched_leaves": authors_shared_leaves,
        "splits": {
            s: {"images": split_images[s], "groups": len(split_groups[s])}
            for s in ("train", "val", "test")
        },
        "per_class": per_class,
    }


def _emit_class_warnings(per_class: dict[str, dict[str, Any]]) -> None:
    """Print non-fatal warnings for small test sets, skewed shares, <3 groups, and unnumbered."""
    for cls_name, info in per_class.items():
        if info["total"] and (info["unnumbered_photos"] / info["total"]) > MAX_UNNUMBERED_WARN_FRAC:
            print(
                f"WARNING: Class {cls_name!r} has {info['unnumbered_photos']}/{info['total']} "
                f"({info['unnumbered_pct']:.1f}%) unnumbered photos (> 20%).",
                file=sys.stderr,
            )

        if info["not_evaluable"]:
            print(
                f"WARNING: Class {cls_name!r} has only {info['groups']} group(s) (< 3); "
                "all groups placed in train and marked NOT EVALUABLE.",
                file=sys.stderr,
            )
            continue

        test_count = info["splits"]["test"]
        if test_count < MIN_TEST_WARNING_THRESHOLD:
            print(
                f"WARNING: Class {cls_name!r} has only {test_count} test photos "
                f"(< {MIN_TEST_WARNING_THRESHOLD}).",
                file=sys.stderr,
            )

        sh = info["shares"]
        out_of_range = (
            not (TRAIN_SHARE_RANGE[0] <= sh["train"] <= TRAIN_SHARE_RANGE[1])
            or not (EVAL_SHARE_RANGE[0] <= sh["val"] <= EVAL_SHARE_RANGE[1])
            or not (EVAL_SHARE_RANGE[0] <= sh["test"] <= EVAL_SHARE_RANGE[1])
        )
        if out_of_range:
            print(
                f"WARNING: Class {cls_name!r} has skewed split shares "
                f"(train={100 * sh['train']:.1f}%, val={100 * sh['val']:.1f}%, "
                f"test={100 * sh['test']:.1f}%).",
                file=sys.stderr,
            )


def main(argv: list[str] | None = None) -> None:
    """Download split metadata files from Hugging Face Hub and build splits_v2 manifests."""
    args = parse_args(argv)

    src_dir = Path(__file__).resolve().parents[1] / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    import huggingface_hub
    import numpy as np
    from huggingface_hub import HfApi, hf_hub_download

    from leafcheck.leafgroups import (
        assign_leaf_groups,
        assign_proxy_groups,
        check_headline_leakage_guardrail,
        compute_two_part_leakage,
        estimate_proxy_leakage,
        parse_path,
    )
    from leafcheck.splits import compute_class_confidence, make_group_split, validate_splits

    sha = HfApi().dataset_info(args.dataset).sha
    train_txt = Path(
        hf_hub_download(
            repo_id=args.dataset,
            filename="splits/color_train.txt",
            repo_type="dataset",
            revision=sha,
        )
    )
    test_txt = Path(
        hf_hub_download(
            repo_id=args.dataset,
            filename="splits/color_test.txt",
            repo_type="dataset",
            revision=sha,
        )
    )
    leaf_map_path = Path(
        hf_hub_download(
            repo_id=args.dataset,
            filename="leaf_grouping/leaf-map.json",
            repo_type="dataset",
            revision=sha,
        )
    )

    rows = _read_split_lines(train_txt, "train", parse_path) + _read_split_lines(
        test_txt, "test", parse_path
    )
    classes = sorted({r["label"] for r in rows})
    if len(rows) != EXPECTED_TOTAL_PHOTOS:
        raise RuntimeError(
            f"Expected {EXPECTED_TOTAL_PHOTOS} total photos, found {len(rows)}."
        )
    if len(classes) != EXPECTED_NUM_CLASSES:
        raise RuntimeError(
            f"Expected {EXPECTED_NUM_CLASSES} classes, found {len(classes)}."
        )

    leaf_map = json.loads(leaf_map_path.read_text(encoding="utf-8"))
    leaf_assignments = assign_leaf_groups(rows, leaf_map, class_aliases=CLASS_ALIASES)

    unmatched_indices: list[int] = []
    matched_rows: list[dict[str, Any]] = []
    for idx, (row, (gid, gtype)) in enumerate(zip(rows, leaf_assignments, strict=True)):
        if gid is not None:
            row["group_id"] = gid
            row["group_type"] = gtype
            matched_rows.append(row)
        else:
            unmatched_indices.append(idx)

    unmatched_rows = [rows[idx] for idx in unmatched_indices]
    proxy_assignments = assign_proxy_groups(
        unmatched_rows,
        gap=args.proxy_gap,
        max_block=args.proxy_max,
        class_max_block_override=CLASS_MAX_BLOCK_OVERRIDE,
    )
    for idx, (gid, gtype) in zip(unmatched_indices, proxy_assignments, strict=True):
        rows[idx]["group_id"] = gid
        rows[idx]["group_type"] = gtype

    missing_group = [r["path"] for r in rows if not r["group_id"] or not r["group_type"]]
    if missing_group:
        raise RuntimeError(
            f"{len(missing_group)} photo(s) have no group; sample: {missing_group[:5]}"
        )

    override_cap = next(iter(CLASS_MAX_BLOCK_OVERRIDE.values()))
    pct_default = estimate_proxy_leakage(
        matched_rows,
        gap=args.proxy_gap,
        max_block=args.proxy_max,
        fracs=SPLIT_FRACS,
        seeds=range(20),
    )
    pct_override = estimate_proxy_leakage(
        matched_rows,
        gap=args.proxy_gap,
        max_block=override_cap,
        fracs=SPLIT_FRACS,
        seeds=range(20),
    )
    num_proxy_override = sum(
        1 for r in unmatched_rows if r["label"] in CLASS_MAX_BLOCK_OVERRIDE
    )
    num_proxy_default = len(unmatched_rows) - num_proxy_override
    leakage = compute_two_part_leakage(
        rate_default=pct_default / 100.0,
        rate_override=pct_override / 100.0,
        num_proxy_default=num_proxy_default,
        num_proxy_override=num_proxy_override,
        total_photos=len(rows),
    )
    check_headline_leakage_guardrail(
        leakage["est_leaked_headline_pct"], max_pct=MAX_PROXY_LEAKAGE_PCT
    )
    if leakage["est_leaked_all_in_pct"] > MAX_PROXY_LEAKAGE_PCT:
        print(
            f"WARNING: All-in estimated proxy leakage is {leakage['est_leaked_all_in_pct']:.4f}% "
            f"(> {MAX_PROXY_LEAKAGE_PCT:.2f}%), driven by the block-{override_cap} override "
            f"classes {sorted(CLASS_MAX_BLOCK_OVERRIDE)}.",
            file=sys.stderr,
        )

    group_ids = [str(r["group_id"]) for r in rows]
    labels = [str(r["label"]) for r in rows]
    confidence_by_class = compute_class_confidence(
        group_ids, labels, min_groups=LOW_CONFIDENCE_MIN_GROUPS
    )
    assigned_splits = make_group_split(group_ids, labels, fracs=SPLIT_FRACS, seed=args.seed)
    for row, split_name in zip(rows, assigned_splits, strict=True):
        row["class_confidence"] = confidence_by_class[row["label"]]
        row["split"] = split_name

    validate_splits(group_ids, labels, assigned_splits)

    stats = _compute_stats(rows, confidence_by_class)
    _emit_class_warnings(stats["per_class"])

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "splits_v2.csv"
    fieldnames = [
        "path",
        "label",
        "crop",
        "disease",
        "group_id",
        "group_type",
        "class_confidence",
        "official_split",
        "split",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in fieldnames})

    meta = {
        "dataset": args.dataset,
        "dataset_commit_sha": sha,
        "parameters": {
            "proxy_gap": args.proxy_gap,
            "proxy_max": args.proxy_max,
            "class_max_block_override": CLASS_MAX_BLOCK_OVERRIDE,
            "fracs": list(SPLIT_FRACS),
            "class_aliases": CLASS_ALIASES,
            "leakage_seeds": 20,
            "max_headline_leakage_pct": MAX_PROXY_LEAKAGE_PCT,
            "low_confidence_min_groups": LOW_CONFIDENCE_MIN_GROUPS,
        },
        "seed": args.seed,
        "date": datetime.now(UTC).isoformat(),
        "total_photos": len(rows),
        "num_classes": len(classes),
        "leakage": {
            "rate_default": round(leakage["rate_default"], 6),
            "rate_override": round(leakage["rate_override"], 6),
            "num_proxy_default": int(leakage["num_proxy_default"]),
            "num_proxy_override": int(leakage["num_proxy_override"]),
            "est_leaked_headline": round(leakage["est_leaked_headline"], 2),
            "est_leaked_headline_pct": round(leakage["est_leaked_headline_pct"], 4),
            "est_leaked_override": round(leakage["est_leaked_override"], 2),
            "est_leaked_override_pct": round(leakage["est_leaked_override_pct"], 4),
            "est_leaked_all_in": round(leakage["est_leaked_all_in"], 2),
            "est_leaked_all_in_pct": round(leakage["est_leaked_all_in_pct"], 4),
            "override_classes_note": (
                "Override classes are reported separately because their leakage estimate "
                "under the smaller block cap is higher."
            ),
        },
        **stats,
        "library_versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "huggingface_hub": huggingface_hub.__version__,
        },
    }
    meta_path = out_dir / "splits_v2_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(f"Dataset: {args.dataset} @ {sha}")
    print(
        f"Photos: {len(rows)} total | leafmap={stats['group_type_counts']['leafmap']} | "
        f"proxy={stats['group_type_counts']['proxy']} "
        f"(unnumbered={stats['unnumbered_proxy_photos']})"
    )
    print(
        f"Groups: {stats['num_groups']['total']} total | "
        f"leafmap={stats['num_groups']['leafmap']} | proxy={stats['num_groups']['proxy']}"
    )
    print(
        f"Classes with ZERO leafmap photos ({len(stats['zero_leafmap_classes'])}): "
        f"{stats['zero_leafmap_classes']}"
    )
    print(
        f"Low-confidence classes (< {LOW_CONFIDENCE_MIN_GROUPS} groups, "
        f"{len(stats['low_confidence_classes'])}): {stats['low_confidence_classes']}"
    )
    print(
        f"Authors' train/test shared matched leaves: {stats['authors_shared_matched_leaves']}"
    )
    print(
        f"Leakage estimate (20 seeds): rate_default={leakage['rate_default']:.4f}, "
        f"rate_override={leakage['rate_override']:.4f} | "
        f"headline={leakage['est_leaked_headline']:.1f} "
        f"({leakage['est_leaked_headline_pct']:.4f}%), "
        f"override={leakage['est_leaked_override']:.1f} "
        f"({leakage['est_leaked_override_pct']:.4f}%), "
        f"all_in={leakage['est_leaked_all_in']:.1f} "
        f"({leakage['est_leaked_all_in_pct']:.4f}%)"
    )
    print(
        "Note: The two override classes (Grape___healthy, Tomato___Tomato_mosaic_virus) "
        "are reported separately because their leakage estimate is higher."
    )
    no_uuid_by_class = Counter(r["label"] for r in rows if not r["has_uuid_prefix"])
    print(
        f"Photos without '<uuid>___' prefix: {sum(no_uuid_by_class.values())} total | "
        f"top 10 classes: {no_uuid_by_class.most_common(10)}"
    )
    print()
    print(_format_class_split_table(stats["per_class"]))
    print()
    print(f"Wrote {csv_path}")
    print(f"Wrote {meta_path}")


if __name__ == "__main__":
    main()
