# LeafCheck v2 Held-Out Test Evaluation Protocol (Written Before Any v2 Test Result)

Pre-registered on 4 Dec 2026 before running any evaluation on v2 held-out test sets.

## Test Sets & Model Scope

- **PlantVillage test (`8,233` images):** Already evaluated once for `v1`. Evaluated **once** for `v2` and **only reported** for transparency (never used for tuning or deployment choices).
- **PlantDoc test (`222` images after `14` near-duplicate exclusions):** Each model (`v1` and `v2`) is evaluated **once**:
  - `v2` on **both** test sets (`PlantVillage` + `PlantDoc`).
  - `v1` on the **PlantDoc** test set only (for direct comparison).

## Metrics Reported (Per Source Only — No Pooled Headline)

Results are reported separately per `source` (`plantvillage` and `plantdoc`), with no pooled test headline across sources:

1. **Accuracy and macro-F1** (macro-F1 averaged strictly over the classes present in that source), each with **95% group-bootstrap confidence intervals** resampling by `group_id`.
2. **Per-class recall** with **Wilson 95% confidence intervals**.
3. **Top confusions** (`test_top_confusions.csv`).
4. **Calibration table** (ECE + confidence thresholds).

## Freeze & Re-run Lock Policy

- **Nothing is modified after seeing test results:** No model weights, uncertainty threshold, or protocol text changes because of test numbers.
- **Lock files:** Each test evaluation writes its own lock JSON (`reports/stage5_v2/lock_v2.json` and `reports/stage5_v2/lock_v1_plantdoc.json`) and stops unless `--force` is supplied; any `--force` re-run is recorded in the lock log.

## Honest Limits to State in README

- PlantDoc test is tiny (`3–10` images per class, producing wide intervals).
- Internet-scraped photos carry unverified underlying copyright (the CC BY 4.0 license claim comes from the PlantDoc authors).
- Any field-style performance claim is limited strictly to what was measured on these images.
- `14` PlantDoc test photos were excluded due to near-duplicates (`Hamming <= 6`) in PlantDoc `train`.
- All `28` PlantDoc folders map onto the same `38` PlantVillage classes (no new crop species added).

## Results (4 Dec 2026), each test set evaluated once

- **v2 (`models/leafcheck_v2_mnv3s_s42.onnx`) on PlantVillage test (`n=8,233`):** accuracy `0.9772` (95% group-bootstrap CI `0.9547-0.9910`), macro-F1 `0.9734` (95% CI `0.9555-0.9884`), weighted-F1 `0.9781`, `188` errors, ECE `0.1402`, mean confidence `0.8414` correct vs `0.6446` incorrect.
- **v2 on PlantDoc test (`n=222`, `27` classes):** accuracy `0.5901` (95% group-bootstrap CI `0.5270-0.6578`), macro-F1 `0.5759` (95% CI `0.5009-0.6299`), weighted-F1 `0.5885`, `91` errors, ECE `0.0790`, mean confidence `0.6619` correct vs `0.4475` incorrect.
- **v1 (`models/leafcheck_mnv3s_s42.onnx`) on PlantDoc test (`n=222`):** accuracy `0.2162` (95% CI `0.1577-0.2703`), macro-F1 `0.1924`, `174` errors, ECE `0.2349`.
- **v1 on PlantVillage test (from Stage 5):** accuracy `0.9879`, macro-F1 `0.9840`.
- **Worst v2 PlantDoc classes by recall:**
  - `Tomato___Leaf_Mold`: `0.167` (`6` photos)
  - `Tomato___Tomato_mosaic_virus`: `0.200` (`10` photos)
  - `Tomato___Early_blight`: `0.222` (`9` photos)
  - `Tomato___Bacterial_spot`: `0.286` (`7` photos)
  - `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot`: `0.333` (`3` photos)
- **Biggest v2 PlantVillage confusions:**
  - `Corn_(maize)___Northern_Leaf_Blight` -> `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot`: `85` photos (`33.46%` of that class; recall `0.6614` on `254` photos)
  - `Tomato___Tomato_Yellow_Leaf_Curl_Virus` -> `Tomato___Bacterial_spot`: `20` photos
- **Assessment:** `v2`'s lab accuracy is about `1.1` points below `v1`; its field-style accuracy is `59.0%`, not strong; the PlantDoc test has only `222` images (`3–10` per class), so per-class numbers are noisy. The model was **not** changed because of these results.
