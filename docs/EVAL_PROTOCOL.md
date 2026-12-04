# Stage 5 Evaluation Protocol

*(Pre-registered before running test-set evaluation.)*

## Rules & Lock Policy

- **Frozen model:** `models/leafcheck_mnv3s_s42.onnx` (`MobileNetV3-Small`, seed `42`), selected in Stage 4 strictly on validation metrics and CPU/memory benchmarks.
- **Single-use test set:** `split == "test"` (`8,233` photos in `manifests/splits_v2.csv`) is evaluated **once** by `scripts/eval_test.py`.
- **No post-test changes:** We do **not** change the model weights, preprocessing, thresholds, or code in response to test-set results.
- **Lock file & reruns:** Running `scripts/eval_test.py` writes `reports/stage5/test_eval_lock.json`. Any future rerun requires passing `--force` and must be explicitly recorded in this file (with date and reason).

## Metrics & Reference Baselines

- **Primary metric:** Unweighted **macro-F1** across all `38` classes on all `8,233` test photos, with **95% group-bootstrap confidence interval** (`1,000` resamples of whole `group_id`s, `seed=42`).
- **Secondary metrics:**
  - Overall test accuracy (with 95% group-bootstrap CI) and weighted-F1.
  - Subgroup metrics (`n`, accuracy, macro-F1):
    - `leafmap_only` (verified leaf-map groups)
    - `proxy_only` (number-proximity proxy groups)
    - `excluding_near_dup_flagged` (excluding test photos flagged at `dhash <= 4` in `reports/stage2/near_dup_flagged.csv`)
    - `excluding_low_confidence` (`class_confidence != "low"`)
    - `low_confidence_only` (`class_confidence == "low"`)
  - Per-class precision, recall, F1, support, and Wilson 95% CI on recall.
  - Calibration: ECE (`10` bins), mean confidence on correct vs. incorrect predictions, and coverage/accuracy at thresholds `0.4..0.9`.
- **Validation reference (`MobileNetV3-Small`, seed `42`, Stage 4):**
  - Validation accuracy: `0.9963`
  - Validation macro-F1: `0.9944`
  - Test results will be reported side by side with these validation figures.

## Known Limitations & Disclosures

- **Lab-only photographs:** PlantVillage images were captured in controlled lab conditions on plain backgrounds and do not represent real-world field lighting, clutter, or backgrounds.
- **8 classes without verified leaf groups:** `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot`, `Corn_(maize)___Common_rust_`, `Corn_(maize)___Northern_Leaf_Blight`, `Corn_(maize)___healthy`, `Grape___healthy`, `Squash___Powdery_mildew`, `Tomato___Target_Spot`, and `Tomato___Tomato_mosaic_virus` rely entirely on proxy grouping.
- **4 low-confidence classes (`< 10` groups):** `Corn_(maize)___Common_rust_`, `Grape___healthy`, `Tomato___Target_Spot`, and `Tomato___Tomato_mosaic_virus` have small numbers of independent leaf groups and small test sets.
- **Estimated residual leakage:** The `0.448%` headline (`0.492%` all-in) proxy leakage figure is an **estimate** measured on matched photos and assumed to transfer to proxy-grouped classes.
- **Near-duplicate flags:** `34` test photos are flagged as `dhash <= 4` near-duplicates of training photos; both full-test and excluding-flagged results will be reported.
- **Single seed:** Results reflect a single training seed (`42`).

## Rerun Log

*(None yet.)*

## Result (4 Dec 2026), test set evaluated once

- **Model:** `models/leafcheck_mnv3s_s42.onnx` (`n=8,233`, errors `100`).
- **Overall metrics (vs. validation `0.9963` acc / `0.9944` macro-F1):**
  - Accuracy: `0.9879` (95% group-bootstrap CI `0.9715`–`0.9972`)
  - Macro-F1: `0.9840` (95% group-bootstrap CI `0.8886`–`0.9959`)
  - Weighted-F1: `0.9885`
- **Subsets:**
  - `leafmap`-only (`n=6,354`): accuracy `0.9951`, macro-F1 `0.9957`
  - `proxy`-only (`n=1,879`): accuracy `0.9633`, macro-F1 `0.8793`
  - Excluding the `34` flagged near-duplicates: accuracy `0.9879`, macro-F1 `0.9841`
  - Excluding low-confidence classes (`n=7,619`): accuracy `0.9869`, macro-F1 `0.9826`
  - Low-confidence classes only (`n=614`): accuracy `1.0000` (each has only `1–2` test groups; do not over-read)
- **Worst classes by F1:**
  1. Corn Cercospora/Gray leaf spot: `0.6957` (`72` photos)
  2. Corn Northern Leaf Blight: `0.8559` (`254` photos)
  3. Pepper bell Bacterial spot: `0.9792` (`147` photos)
  4. Tomato Septoria leaf spot: `0.9817` (`244` photos)
  5. Tomato Bacterial spot: `0.9829` (`320` photos)
- **Biggest confusion:** Northern Leaf Blight predicted as Cercospora/Gray leaf spot: `63` photos (`24.80%` of that class), accounting for `63` of the `100` total errors. Cause not yet known (similar diseases or a photo session absent from training; both classes use proxy leaf groups).
- **Calibration:**
  - ECE: `0.1430`
  - Mean confidence: `0.8470` for correct vs. `0.6735` for incorrect predictions (confidence is compressed by label smoothing `0.1`).
  - Thresholds: `0.5` → coverage `99.32%`, acc `0.9909`; `0.7` → `97.84%` / `0.9933`; `0.9` → `16.88%` / `0.9892`.
- **Governance & limits:**
  - The model was **not** changed because of these results.
  - The `"uncertain"` threshold for the app will be chosen on **VALIDATION** data in Stage 6, **not** on test data.
  - Results are on lab photos and say nothing about field photos.

