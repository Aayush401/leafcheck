"""Fast pure unit tests for PlantDoc mapping, duplicate clustering, and manifest v3 rules."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from leafcheck.classmap import MAPPING_ASSUMPTIONS, PLANTDOC_TO_PV, check_map
from leafcheck.manifest_v3 import V2_COLUMNS, build_manifest_v3, cluster_hashes


def _real_pv_labels() -> list[str]:
    raw = json.loads(Path("models/labels.json").read_text(encoding="utf-8"))
    return [raw[str(i)]["label"] for i in range(len(raw))]


def _make_v2_row(idx: int, label: str, split: str) -> dict[str, str]:
    crop, disease = label.split("___", 1)
    return {
        "path": f"raw/color/{label}/img_{idx}.jpg",
        "label": label,
        "crop": crop,
        "disease": disease,
        "group_id": f"leaf:{label}:::{idx}.0",
        "group_type": "leafmap",
        "class_confidence": "normal",
        "official_split": "train",
        "split": split,
    }


def _make_pd_row(
    idx: int,
    orig_split: str,
    orig_class: str,
    dhash_int: int,
    md5: str | None = None,
) -> dict[str, str]:
    return {
        "path": f"plantdoc/{orig_split}/{orig_class}/img_{idx}.jpg",
        "orig_split": orig_split,
        "orig_class": orig_class,
        "orig_filename": f"orig_{idx}.jpg",
        "orig_width": "256",
        "orig_height": "256",
        "md5_of_original": md5 or f"md5_{idx}",
        "dhash_hex": f"{dhash_int:016x}",
    }


def test_mapping_covers_28_folders_and_targets_valid() -> None:
    """PLANTDOC_TO_PV covers all 28 PlantDoc folders and targets valid PlantVillage labels."""
    assert len(PLANTDOC_TO_PV) == 28
    assert "Bell_pepper leaf spot" in MAPPING_ASSUMPTIONS
    assert "Corn leaf blight" in MAPPING_ASSUMPTIONS

    pv_labels = _real_pv_labels()
    assert len(pv_labels) == 38
    check_map(pv_labels)

    with pytest.raises(ValueError, match="not in pv_labels"):
        check_map(["Apple___healthy"])


def test_clustering_chain_two_clusters_and_exact_md5() -> None:
    """Single linkage merges chains <=6, separates distant clusters, and merges same md5."""
    # Chain A --4 bits-- B --4 bits-- C (A to C is 8 bits > 6, linked via B)
    h_a = 0x0000000000000000
    h_b = 0x000000000000000F  # 4 bits from A
    h_c = 0x00000000000000FF  # 4 bits from B, 8 bits from A

    # Second distinct cluster far away in Hamming space
    h_d = 0xFFFFFFFF00000000
    h_e = 0xFFFFFFFF00000007  # 3 bits from D

    # Exact MD5 duplicate with completely different synthetic hash to verify MD5 unioning
    h_f = 0x0F0F0F0F0F0F0F0F

    clusters = cluster_hashes(
        [h_a, h_b, h_c, h_d, h_e, h_f],
        md5s=["m1", "m2", "m3", "m4", "m5", "m1"],
        max_dist=6,
    )
    assert clusters[0] == clusters[1] == clusters[2]
    assert clusters[3] == clusters[4]
    assert clusters[0] != clusters[3]
    assert clusters[5] == clusters[0]


def test_manifest_v3_test_exclusion_whole_clusters_and_pv_unchanged() -> None:
    """Near-dup test -> excluded; whole clusters intact; <5 clusters has no val; PV unchanged."""
    pv_labels = _real_pv_labels()
    v2_rows = [
        _make_v2_row(0, "Apple___Apple_scab", "train"),
        _make_v2_row(1, "Apple___Apple_scab", "val"),
        _make_v2_row(2, "Tomato___healthy", "test"),
    ]

    # Class 1: "Apple Scab Leaf" with 6 distinct clusters in train + 2 test images
    # (one near-dup of train cluster 0, one far away)
    pd_rows = []
    for c in range(6):
        base_hash = (c + 1) * 0x0101010101010101  # mutually >= 8 bits apart
        # 2 photos per cluster (1 bit apart -> same cluster)
        pd_rows.append(_make_pd_row(c * 2, "train", "Apple Scab Leaf", base_hash))
        pd_rows.append(_make_pd_row(c * 2 + 1, "train", "Apple Scab Leaf", base_hash ^ 0x1))

    # Near-duplicate of train cluster 0 (3 bits away <= 6) -> must be excluded
    pd_rows.append(
        _make_pd_row(100, "test", "Apple Scab Leaf", 0x0101010101010101 ^ 0x7)
    )
    # Far from all train images -> must stay in test
    pd_rows.append(_make_pd_row(101, "test", "Apple Scab Leaf", 0xFFFFFFFFFFFFFFFF))

    # Class 2: "Peach leaf" with only 3 clusters (<5) -> must have 0 val rows
    for c in range(3):
        h = (c + 10) * 0x0011001100110011
        pd_rows.append(_make_pd_row(200 + c, "train", "Peach leaf", h))

    out_a, stats_a = build_manifest_v3(v2_rows, pd_rows, pv_labels, seed=42)
    out_b, _ = build_manifest_v3(v2_rows, pd_rows, pv_labels, seed=42)
    out_diff, _ = build_manifest_v3(v2_rows, pd_rows, pv_labels, seed=99)

    assert out_a == out_b
    # Different seed can change val assignment on the 6-cluster class
    assert [r["split"] for r in out_a] != [r["split"] for r in out_diff]

    # PlantVillage rows preserved verbatim
    pv_out = [{col: r[col] for col in V2_COLUMNS} for r in out_a if r["source"] == "plantvillage"]
    assert pv_out == v2_rows

    # Test exclusion vs kept test
    by_path = {r["path"]: r for r in out_a}
    assert by_path["plantdoc/test/Apple Scab Leaf/img_100.jpg"]["split"] == "excluded"
    assert by_path["plantdoc/test/Apple Scab Leaf/img_101.jpg"]["split"] == "test"
    assert stats_a.pd_excluded_test == 1

    # Apple Scab Leaf (>=5 clusters) has val; Peach leaf (<5 clusters) has no val
    assert stats_a.pd_counts_by_class["Apple___Apple_scab"]["val"] >= 1
    assert stats_a.pd_counts_by_class["Peach___healthy"]["val"] == 0

    # Every multi-image cluster in Apple Scab Leaf has identical split across both images
    group_splits: dict[str, set[str]] = {}
    for r in out_a:
        if r["source"] == "plantdoc" and r["split"] != "excluded":
            group_splits.setdefault(r["group_id"], set()).add(r["split"])
    assert all(len(s) == 1 for s in group_splits.values())
