"""Pure near-duplicate clustering and v3 manifest construction utilities (no PyTorch)."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from leafcheck.classmap import PLANTDOC_TO_PV, check_map, split_pv_label
from leafcheck.imgaudit import _popcount_u64
from leafcheck.splits import compute_class_confidence

V2_COLUMNS = (
    "path",
    "label",
    "crop",
    "disease",
    "group_id",
    "group_type",
    "class_confidence",
    "official_split",
    "split",
)

V3_COLUMNS = (
    "path",
    "source",
    "label",
    "orig_class",
    "crop",
    "disease",
    "group_id",
    "group_type",
    "class_confidence",
    "official_split",
    "split",
)


class _UnionFind:
    """Disjoint-set structure with path compression and union by rank."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            nxt = self.parent[x]
            self.parent[x] = root
            x = nxt
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def cluster_hashes(
    dhashes: Sequence[int],
    md5s: Sequence[str] | None = None,
    *,
    max_dist: int = 6,
    chunk_size: int = 512,
) -> list[int]:
    """Single-linkage cluster items by dhash Hamming <= max_dist and optional identical md5."""
    n = len(dhashes)
    if md5s is not None and len(md5s) != n:
        raise ValueError(f"dhashes ({n}) and md5s ({len(md5s)}) lengths must match.")
    if max_dist < 0:
        raise ValueError(f"max_dist must be >= 0 (got {max_dist}).")
    if n == 0:
        return []

    uf = _UnionFind(n)
    if md5s is not None:
        first_by_md5: dict[str, int] = {}
        for idx, digest in enumerate(md5s):
            if not digest:
                continue
            prev = first_by_md5.get(digest)
            if prev is None:
                first_by_md5[digest] = idx
            else:
                uf.union(prev, idx)

    hashes_arr = np.asarray(dhashes, dtype=np.uint64)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        q_chunk = hashes_arr[start:end][:, None]
        dists = _popcount_u64(q_chunk ^ hashes_arr[None, :])
        rows_idx, cols_idx = np.where(dists <= max_dist)
        for r_off, c in zip(rows_idx.tolist(), cols_idx.tolist(), strict=True):
            r = start + r_off
            if c > r:
                uf.union(r, c)

    root_to_id: dict[int, int] = {}
    clusters: list[int] = []
    for idx in range(n):
        root = uf.find(idx)
        cid = root_to_id.get(root)
        if cid is None:
            cid = len(root_to_id)
            root_to_id[root] = cid
        clusters.append(cid)
    return clusters


def min_hamming_to_ref(
    query_dhashes: Sequence[int],
    ref_dhashes: Sequence[int],
    *,
    chunk_size: int = 512,
) -> np.ndarray:
    """Compute exact minimum Hamming distance from each query dhash to ref_dhashes."""
    if not query_dhashes:
        return np.empty(0, dtype=np.uint8)
    if not ref_dhashes:
        return np.full(len(query_dhashes), 64, dtype=np.uint8)

    queries = np.asarray(query_dhashes, dtype=np.uint64)
    refs = np.asarray(ref_dhashes, dtype=np.uint64)
    out = np.empty(len(queries), dtype=np.uint8)
    for start in range(0, len(queries), chunk_size):
        end = min(start + chunk_size, len(queries))
        dists = _popcount_u64(queries[start:end][:, None] ^ refs[None, :])
        out[start:end] = dists.min(axis=1)
    return out


@dataclass(frozen=True)
class ManifestV3Stats:
    """Structured summary counts produced when building manifests/splits_v3.csv."""

    total_rows: int
    pv_rows: int
    pd_total_rows: int
    pd_clusters: int
    pd_excluded_test: int
    counts_by_source_split: dict[str, dict[str, int]]
    pd_counts_by_class: dict[str, dict[str, int]]


def _parse_dhash_hex(value: str) -> int:
    text = value.strip().lower().removeprefix("0x")
    return int(text, 16)


def _select_val_clusters_for_class(
    clusters: Sequence[int],
    cluster_sizes: Mapping[int, int],
    *,
    val_frac: float,
    min_clusters_for_val: int,
    rng: np.random.Generator,
) -> set[int]:
    """Select whole clusters closest to val_frac of photos when >= min_clusters_for_val."""
    n_clusters = len(clusters)
    if n_clusters < min_clusters_for_val:
        return set()

    perm = rng.permutation(n_clusters)
    shuffled = [clusters[int(i)] for i in perm]
    total_photos = sum(cluster_sizes[c] for c in shuffled)
    target = max(1.0, val_frac * total_photos)

    chosen: set[int] = set()
    val_photos = 0
    for idx, cid in enumerate(shuffled):
        if len(chosen) >= n_clusters - 1:
            break
        sz = cluster_sizes[cid]
        if idx == 0:
            chosen.add(cid)
            val_photos += sz
            continue
        if val_photos >= target:
            break
        if abs((val_photos + sz) - target) <= abs(val_photos - target):
            chosen.add(cid)
            val_photos += sz
        else:
            break
    return chosen


def validate_v3_manifest(
    rows: Sequence[Mapping[str, str]],
    v2_rows: Sequence[Mapping[str, str]],
    valid_labels: Iterable[str],
) -> None:
    """Assert v3 manifest invariants: PV unchanged, no leaked group_id, valid labels, unique paths."""
    valid_set = set(valid_labels)

    pv_extracted = [
        {col: r[col] for col in V2_COLUMNS}
        for r in rows
        if r["source"] == "plantvillage"
    ]
    v2_norm = [{col: r[col] for col in V2_COLUMNS} for r in v2_rows]
    if pv_extracted != v2_norm:
        raise AssertionError("PlantVillage rows in splits_v3 do not match splits_v2.csv.")

    seen_paths: set[str] = set()
    active_group_splits: dict[str, set[str]] = defaultdict(set)
    for idx, row in enumerate(rows):
        path = row["path"]
        if path in seen_paths:
            raise AssertionError(f"Duplicate path in manifest: {path!r}.")
        seen_paths.add(path)

        label = row["label"]
        if label not in valid_set:
            raise AssertionError(f"Row {idx} has invalid label {label!r}.")

        gid = row["group_id"]
        if not gid:
            raise AssertionError(f"Row {idx} has empty group_id.")

        split_name = row["split"]
        if split_name not in {"train", "val", "test", "excluded"}:
            raise AssertionError(f"Unexpected split value: {split_name!r}.")
        if split_name != "excluded":
            active_group_splits[gid].add(split_name)

    leaked = {gid: sorted(s) for gid, s in active_group_splits.items() if len(s) > 1}
    if leaked:
        sample = list(leaked.items())[:5]
        raise AssertionError(f"Found group_id in multiple active splits; sample: {sample}")


def build_manifest_v3(
    v2_rows: Sequence[Mapping[str, str]],
    plantdoc_rows: Sequence[Mapping[str, Any]],
    pv_labels: Iterable[str],
    *,
    seed: int = 42,
    val_frac: float = 0.12,
    min_clusters_for_val: int = 5,
    max_hamming: int = 6,
) -> tuple[list[dict[str, str]], ManifestV3Stats]:
    """Combine PlantVillage v2 manifest with grouped/deduplicated PlantDoc rows."""
    valid_labels = set(pv_labels)
    check_map(valid_labels)

    sorted_pd = sorted(
        plantdoc_rows,
        key=lambda r: (
            str(r["orig_split"]),
            str(r["orig_class"]),
            str(r.get("orig_filename", "")),
            str(r["path"]),
        ),
    )

    dhashes: list[int] = []
    md5s: list[str] = []
    mapped_labels: list[str] = []
    for r in sorted_pd:
        orig_class = str(r["orig_class"])
        if orig_class not in PLANTDOC_TO_PV:
            raise KeyError(f"Unknown PlantDoc class folder: {orig_class!r}.")
        mapped_labels.append(PLANTDOC_TO_PV[orig_class])
        dhashes.append(_parse_dhash_hex(str(r["dhash_hex"])))
        md5s.append(str(r.get("md5_of_original", "")).strip().lower())

    clusters = cluster_hashes(dhashes, md5s=md5s, max_dist=max_hamming)
    train_indices = [i for i, r in enumerate(sorted_pd) if str(r["orig_split"]) == "train"]
    train_clusters = {clusters[i] for i in train_indices}
    train_dhashes = [dhashes[i] for i in train_indices]
    train_md5s = {md5s[i] for i in train_indices if md5s[i]}

    pd_splits = [""] * len(sorted_pd)
    excluded_count = 0

    test_indices = [i for i, r in enumerate(sorted_pd) if str(r["orig_split"]) == "test"]
    test_dhashes = [dhashes[i] for i in test_indices]
    min_test_dists = min_hamming_to_ref(test_dhashes, train_dhashes)

    for pos, idx in enumerate(test_indices):
        near_dup = bool(train_indices) and (
            int(min_test_dists[pos]) <= max_hamming
            or (bool(md5s[idx]) and md5s[idx] in train_md5s)
            or (clusters[idx] in train_clusters)
        )
        if near_dup:
            pd_splits[idx] = "excluded"
            excluded_count += 1
        else:
            pd_splits[idx] = "test"

    # Assign each orig_train cluster to a single primary class so whole clusters stay intact.
    cluster_label_counts: dict[int, Counter[str]] = defaultdict(Counter)
    cluster_train_sizes: dict[int, int] = defaultdict(int)
    for idx in train_indices:
        cid = clusters[idx]
        cluster_label_counts[cid][mapped_labels[idx]] += 1
        cluster_train_sizes[cid] += 1

    class_to_clusters: dict[str, list[int]] = defaultdict(list)
    for cid, counts in sorted(cluster_label_counts.items()):
        primary_label = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        class_to_clusters[primary_label].append(cid)

    rng = np.random.default_rng(seed)
    val_clusters: set[int] = set()
    for label in sorted(class_to_clusters):
        cids = sorted(class_to_clusters[label])
        chosen = _select_val_clusters_for_class(
            cids,
            cluster_train_sizes,
            val_frac=val_frac,
            min_clusters_for_val=min_clusters_for_val,
            rng=rng,
        )
        val_clusters.update(chosen)

    for idx in train_indices:
        pd_splits[idx] = "val" if clusters[idx] in val_clusters else "train"

    pd_group_ids = [f"pd:{cid}" for cid in clusters]
    pd_confidence = compute_class_confidence(pd_group_ids, mapped_labels, min_groups=10)

    out_rows: list[dict[str, str]] = []
    for row in v2_rows:
        out_rows.append(
            {
                "path": str(row["path"]),
                "source": "plantvillage",
                "label": str(row["label"]),
                "orig_class": str(row["label"]),
                "crop": str(row["crop"]),
                "disease": str(row["disease"]),
                "group_id": str(row["group_id"]),
                "group_type": str(row["group_type"]),
                "class_confidence": str(row["class_confidence"]),
                "official_split": str(row["official_split"]),
                "split": str(row["split"]),
            }
        )

    pd_counts_by_class: dict[str, dict[str, int]] = defaultdict(
        lambda: {"train": 0, "val": 0, "test": 0, "excluded": 0}
    )
    for idx, row in enumerate(sorted_pd):
        label = mapped_labels[idx]
        crop, disease = split_pv_label(label)
        split_name = pd_splits[idx]
        out_rows.append(
            {
                "path": str(row["path"]),
                "source": "plantdoc",
                "label": label,
                "orig_class": str(row["orig_class"]),
                "crop": crop,
                "disease": disease,
                "group_id": pd_group_ids[idx],
                "group_type": "cluster",
                "class_confidence": pd_confidence[label],
                "official_split": str(row["orig_split"]),
                "split": split_name,
            }
        )
        pd_counts_by_class[label][split_name] += 1

    validate_v3_manifest(out_rows, v2_rows, valid_labels)

    counts_by_source_split: dict[str, dict[str, int]] = {
        "plantvillage": {"train": 0, "val": 0, "test": 0, "excluded": 0},
        "plantdoc": {"train": 0, "val": 0, "test": 0, "excluded": 0},
    }
    for r in out_rows:
        counts_by_source_split[r["source"]][r["split"]] += 1

    stats = ManifestV3Stats(
        total_rows=len(out_rows),
        pv_rows=len(v2_rows),
        pd_total_rows=len(sorted_pd),
        pd_clusters=len(set(clusters)),
        pd_excluded_test=excluded_count,
        counts_by_source_split=counts_by_source_split,
        pd_counts_by_class={k: dict(v) for k, v in sorted(pd_counts_by_class.items())},
    )
    return out_rows, stats
