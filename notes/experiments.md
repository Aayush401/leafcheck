# Experiment log

## Template

- **Date:** YYYY-MM-DD
- **Goal:** What you are testing or trying to improve
- **Setup:** Model, dataset, hyperparameters, or script used
- **Result:** Key metrics and observations
- **Next step:** What to try or fix next

## 2026-12-03 — PlantVillage v2 leaf-grouped split tooling

- **Date:** 2026-12-03
- **Goal:** Replace Hugging Face `datasets` script loading with a leak-checked 70/15/15 split manifest built from `mohanty/PlantVillage` split files and `leaf-map.json`.
- **Setup:** Inspected `splits/color_train.txt` (43,596), `splits/color_test.txt` (10,709), and `leaf_grouping/leaf-map.json` (40,328 keys) on Kaggle. Implemented `leafcheck.leafgroups` (`Apple_Frogeye Spot` -> `Apple___Black_rot` alias; proxy fallback with `gap=10`, `max_block=60`), 3-way greedy `make_group_split`, and `scripts/make_splits.py` via `huggingface_hub`.
- **Result:** 40,490 direct matches + 621 alias matches = 41,111 verified `leafmap` photos; 13,194 (~24%) unmatched photos assigned proxy groups. Matched leaves show median span 3 (90th pct 9; 6/7,776 interleaved), and authors' split shares 2 matched leaves.
- **Next step:** Run `scripts/make_splits.py` on Kaggle/networked environment to generate `manifests/splits_v2.csv` and `manifests/splits_v2_meta.json` and check proxy leakage and class counts.

