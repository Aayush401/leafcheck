"""Unit tests for leafcheck.leafgroups."""

from __future__ import annotations

import pytest

from leafcheck.leafgroups import (
    assign_leaf_groups,
    assign_proxy_groups,
    check_headline_leakage_guardrail,
    check_leakage_guardrail,
    compute_leakage_metrics,
    compute_two_part_leakage,
    estimate_proxy_leakage,
    parse_path,
)


def test_parse_path_examples() -> None:
    """parse_path handles uuid prefixes, missing uuid prefixes, spaces, and parentheses."""
    cls1, short1, prefix1, num1 = parse_path(
        "raw/color/Raspberry___healthy/a37f34f7-1234___Mary_HL 9155.JPG"
    )
    assert (cls1, short1, prefix1, num1) == ("Raspberry___healthy", "Mary_HL 9155", "mary_hl", 9155)

    cls2, short2, prefix2, num2 = parse_path(
        "raw/color/Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot/"
        "b12345___GH_HL Leaf 42.JPG"
    )
    assert cls2 == "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot"
    assert short2 == "GH_HL Leaf 42"
    assert prefix2 == "gh_hl leaf"
    assert num2 == 42

    cls3, short3, prefix3, num3 = parse_path(
        "raw/color/Corn_(maize)___Common_rust_/RS_Rust 2234.JPG"
    )
    assert (cls3, short3, prefix3, num3) == (
        "Corn_(maize)___Common_rust_",
        "RS_Rust 2234",
        "rs_rust",
        2234,
    )

    cls4, short4, prefix4, num4 = parse_path(
        "raw/color/Apple___Black_rot/c999___JR_FrgE.S_NoNum.JPG"
    )
    assert (cls4, short4, prefix4, num4) == (
        "Apple___Black_rot",
        "JR_FrgE.S_NoNum",
        "jr_frge.s_nonum",
        None,
    )


def test_parse_path_rejects_invalid_shape() -> None:
    """Paths not matching raw/color/<Class>/<file> must raise ValueError."""
    with pytest.raises(ValueError, match="raw/color/<Class>/<file>"):
        parse_path("other/color/Apple___Black_rot/file 1.JPG")

    with pytest.raises(ValueError, match="raw/color/<Class>/<file>"):
        parse_path("raw/color/Apple___Black_rot")


def test_assign_leaf_groups_lowercase_and_apple_alias() -> None:
    """assign_leaf_groups lowercases short names, applies aliases, and handles missing keys."""
    leaf_map = {
        "rs_early.b 7557": ["Potato___Early_blight:::115.0"],
        "jr_frge.s 101": ["Apple_Frogeye Spot:::12.0"],
    }
    rows = [
        {"class_name": "Potato___Early_blight", "short_name": "RS_Early.B 7557"},
        {"class_name": "Apple___Black_rot", "short_name": "JR_FrgE.S 101"},
        {"class_name": "Tomato___Target_Spot", "short_name": "Com.G_TgS_FL 1"},
    ]

    result = assign_leaf_groups(
        rows,
        leaf_map,
        class_aliases={"Apple_Frogeye Spot": "Apple___Black_rot"},
    )
    assert result == [
        ("leaf:Potato___Early_blight:::115.0", "leafmap"),
        ("leaf:Apple_Frogeye Spot:::12.0", "leafmap"),
        (None, None),
    ]


def test_assign_leaf_groups_raises_on_class_mismatch() -> None:
    """A key that exists in leaf_map for a different class must raise ValueError."""
    leaf_map = {"rs_early.b 7557": ["Potato___Early_blight:::115.0"]}
    rows = [{"class_name": "Tomato___Early_blight", "short_name": "RS_Early.B 7557"}]

    with pytest.raises(ValueError, match="none of which match photo class"):
        assign_leaf_groups(rows, leaf_map, class_aliases={})


def test_assign_leaf_groups_raises_on_duplicate_class_entries() -> None:
    """Multiple entries for the same class under one key must raise ValueError."""
    leaf_map = {
        "rs_early.b 7557": [
            "Potato___Early_blight:::115.0",
            "Potato___Early_blight:::116.0",
        ]
    }
    rows = [{"class_name": "Potato___Early_blight", "short_name": "RS_Early.B 7557"}]

    with pytest.raises(ValueError, match="multiple entries"):
        assign_leaf_groups(rows, leaf_map, class_aliases={})


def test_assign_proxy_groups_cuts_on_gap_and_max_block() -> None:
    """Proxy groups split on gap > 10, max_block limit, prefix change, and unnumbered rows."""
    rows = [
        {"class_name": "Tomato___Target_Spot", "prefix": "ts", "number": 1},
        {"class_name": "Tomato___Target_Spot", "prefix": "ts", "number": 11},  # gap=10 -> same
        {"class_name": "Tomato___Target_Spot", "prefix": "ts", "number": 22},  # gap=11 -> new
        {"class_name": "Tomato___Target_Spot", "prefix": "ts", "number": 23},
        {"class_name": "Tomato___Target_Spot", "prefix": "ts", "number": 24},
        {"class_name": "Tomato___Target_Spot", "prefix": "ts", "number": 25},  # max_block=3 -> new
        {"class_name": "Tomato___Target_Spot", "prefix": "other", "number": 26},  # prefix -> new
        {"class_name": "Tomato___Target_Spot", "prefix": "ts", "number": None},
        {"class_name": "Tomato___Target_Spot", "prefix": "ts", "number": None},
    ]

    assigned = assign_proxy_groups(rows, gap=10, max_block=3)
    gids = [gid for gid, gtype in assigned]
    assert all(gtype == "proxy" for _, gtype in assigned)

    assert gids[0] == gids[1]
    assert gids[2] != gids[1]
    assert gids[2] == gids[3] == gids[4]
    assert gids[5] != gids[4]
    assert gids[6] != gids[5]
    # Unnumbered rows must each receive their own distinct singleton group.
    assert gids[7] != gids[8]
    assert len({gids[7], gids[8]} & set(gids[:7])) == 0


def test_estimate_proxy_leakage_zero_when_blocks_align() -> None:
    """Well-separated true leaves should produce 0.0% proxy leakage."""
    matched_rows = []
    for leaf_idx in range(10):
        base_num = leaf_idx * 100
        for offset in range(4):
            matched_rows.append(
                {
                    "label": "Potato___Early_blight",
                    "prefix": "rs_early.b",
                    "number": base_num + offset,
                    "group_id": f"leaf:Potato___Early_blight:::{leaf_idx}",
                }
            )

    leakage = estimate_proxy_leakage(
        matched_rows, gap=10, max_block=60, fracs=(0.70, 0.15, 0.15), seeds=range(20)
    )
    assert leakage == 0.0


def test_est_leaked_pct_all_arithmetic() -> None:
    """compute_leakage_metrics scales matched-photo leakage rate to proxy photos / total."""
    metrics = compute_leakage_metrics(
        matched_leakage_pct=2.0,
        num_proxy_photos=250,
        total_photos=1000,
    )
    assert metrics["matched_leakage_rate"] == pytest.approx(0.02)
    assert metrics["matched_leakage_pct"] == pytest.approx(2.0)
    assert metrics["est_leaked_photos"] == pytest.approx(5.0)
    assert metrics["est_leaked_pct_all"] == pytest.approx(0.5)


def test_leakage_guardrail_stops_above_half_percent() -> None:
    """check_leakage_guardrail allows <= 0.5% and raises RuntimeError above 0.5%."""
    check_leakage_guardrail(0.50, max_pct_all=0.5)
    with pytest.raises(RuntimeError, match="exceeding the 0.50% limit"):
        check_leakage_guardrail(0.51, max_pct_all=0.5)


def test_class_max_block_override_applies_only_to_override_classes() -> None:
    """Override block cap cuts only the specified classes; others keep max_block."""
    rows = [
        *[
            {"class_name": "Grape___healthy", "prefix": "gh", "number": i}
            for i in range(150)
        ],
        *[
            {"class_name": "Tomato___Tomato_mosaic_virus", "prefix": "tmv", "number": i}
            for i in range(150)
        ],
        *[
            {"class_name": "Corn___Common_rust_", "prefix": "cr", "number": i}
            for i in range(150)
        ],
    ]
    overrides = {"Grape___healthy": 100, "Tomato___Tomato_mosaic_virus": 100}
    assigned = assign_proxy_groups(
        rows, gap=20, max_block=250, class_max_block_override=overrides
    )

    grape_groups = {gid for r, (gid, _) in zip(rows, assigned, strict=True) if r["class_name"] == "Grape___healthy"}
    tmv_groups = {gid for r, (gid, _) in zip(rows, assigned, strict=True) if r["class_name"] == "Tomato___Tomato_mosaic_virus"}
    corn_groups = {gid for r, (gid, _) in zip(rows, assigned, strict=True) if r["class_name"] == "Corn___Common_rust_"}

    assert len(grape_groups) == 2
    assert len(tmv_groups) == 2
    assert len(corn_groups) == 1


def test_two_part_leakage_arithmetic() -> None:
    """compute_two_part_leakage computes headline, override, and all-in counts and percents."""
    res = compute_two_part_leakage(
        rate_default=0.02,
        rate_override=0.05,
        num_proxy_default=200,
        num_proxy_override=40,
        total_photos=1000,
    )
    assert res["est_leaked_headline"] == pytest.approx(4.0)
    assert res["est_leaked_override"] == pytest.approx(2.0)
    assert res["est_leaked_all_in"] == pytest.approx(6.0)
    assert res["est_leaked_headline_pct"] == pytest.approx(0.4)
    assert res["est_leaked_override_pct"] == pytest.approx(0.2)
    assert res["est_leaked_all_in_pct"] == pytest.approx(0.6)


def test_headline_leakage_guardrail_stops_above_half_percent() -> None:
    """Guardrail stops only when headline percent exceeds 0.5%."""
    check_headline_leakage_guardrail(0.50, max_pct=0.5)
    with pytest.raises(RuntimeError, match="Headline proxy leakage"):
        check_headline_leakage_guardrail(0.51, max_pct=0.5)
