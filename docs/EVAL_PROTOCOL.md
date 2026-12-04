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
