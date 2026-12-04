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
