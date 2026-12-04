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

## 2026-12-03 — Proxy sweep and whole-dataset leakage guardrail

- **Date:** 2026-12-03
- **Goal:** Tune proxy grouping parameters (`gap`, `max_block`) and fix the leakage guardrail denominator.
- **Setup:** Measured 20-seed matched-photo leakage on Kaggle across `(gap, max_block)` combinations: `(20, 60) = 4.65%`, `(20, 120) = 2.69%`, `(20, 250) = 1.82%`, `(20, no cap) = 0.83%` (with blocks up to 2,151–2,619 photos). Updated defaults to `gap=20, max_block=250`, switched guardrail to `est_leaked_pct_all <= 0.5%` (scaling matched rate by `num_proxy_photos / 54,305`), added per-class verified/proxy/share reporting, and marked `< 3`-group classes `NOT EVALUABLE` (train-only).
- **Result:** At `(20, 250)`, `1.82%` matched rate over `13,194` proxy photos yields ~`240` estimated leaked photos (`0.44%` of 54,305), passing the `0.5%` guardrail while keeping blocks splittable.
- **Next step:** Re-run `scripts/make_splits.py` on Kaggle to generate `manifests/splits_v2.csv` and `manifests/splits_v2_meta.json`, inspect any class share warnings, and commit the generated manifests.

## 2026-12-03 — Per-class cap override, two-part leakage, and class_confidence

- **Date:** 2026-12-03
- **Goal:** Make `Grape___healthy` and `Tomato___Tomato_mosaic_virus` splittable without inflating the headline leakage estimate, and flag low-group-count and unnumbered classes.
- **Setup:** Measured on Kaggle at `(gap=20, max_block=250)`: `est_leaked_pct_all = 0.4769%` (~259 photos), matched leakage rate `1.9627%`; `Grape___healthy` and `Tomato___Tomato_mosaic_virus` had 2 groups each (`train`-only), `Corn___Common_rust_` had 5, `Tomato___Target_Spot` had 8; 8 classes had zero verified photos (7,887 photos). Added `CLASS_MAX_BLOCK_OVERRIDE` (`100` for the two 2-group classes), two-part leakage reporting (`headline` vs `override` vs `all_in`, guardrail on `headline <= 0.5%`), `class_confidence` (`"low"` if `< 10` groups), and per-class unnumbered / singleton proxy group diagnostics.
- **Result:** Corrected headroom calculation (only ~12 photos below 0.5%, not ~25) and separated override classes in leakage reporting so `headline` stays governed by the 250-cap rate while `all_in` warns if > 0.5%.
- **Next step:** Run `scripts/make_splits.py` on Kaggle to generate `manifests/splits_v2.csv` and `manifests/splits_v2_meta.json`, verify `class_confidence` and leakage outputs, and commit the manifests.

## 2026-12-03 — Final split v2 verification and image-audit tooling

- **Date:** 2026-12-03
- **Goal:** Verify the generated `splits_v2` manifest and create image-audit, near-duplicate, and validation baseline scripts.
- **Setup:** Verified `splits_v2.csv` (`37,882 / 8,190 / 8,233`; `41,111` leafmap, `13,194` proxy; `0.4481%` headline and `0.4920%` all-in estimated leakage; 0 `not_evaluable_classes`; 4 `low` confidence classes; 1,122 unnumbered proxy photos with 568 in `Corn_(maize)___healthy`). Implemented `src/leafcheck/imgaudit.py`, `scripts/prepare_images.py`, `scripts/audit_images.py`, `scripts/baselines.py`, and `tests/test_imgaudit.py`.
- **Result:** All unit tests and Ruff checks pass locally; scripts are ready to run on Kaggle against `data.zip` at commit `9e97599868962bd0079b8db4b7f1efa9185fa1e7`.
- **Next step:** Run `prepare_images.py`, `audit_images.py`, and `baselines.py` on Kaggle and inspect MD5 duplicates, near-duplicates, and validation baseline F1 scores.

## 2026-12-03 — Stage 2 image audit and validation baselines

- **Date:** 2026-12-03
- **Goal:** Audit all 54,305 images for readability, exact/near duplicates, and set simple colour-feature baselines on validation.
- **Setup:** Ran `prepare_images.py`, `audit_images.py`, and `baselines.py` (`seed=42`) on Kaggle using `manifests/splits_v2.csv`. Saved `prepare_summary.json`, `audit_summary.json`, `baselines.json`, and `near_dup_flagged.csv` under `reports/stage2/`.
- **Result:** `54,305/54,305` readable (`256x256`; `54,304` RGB, `1` RGBA); `54,284` distinct MD5s (`21` repeated, `1` cross-split, `0` label conflicts). Near-duplicates (`dhash <= 4`): `val` `20/8,190` (`0.24%`), `test` `34/8,233` (`0.41%`), `0` in low-confidence classes, `1/173` val & `4/178` test unnumbered. Validation baselines (acc / macro-F1): majority `0.1004 / 0.0048`, logistic regression `0.6536 / 0.5569`, random forest `0.7582 / 0.6510`.
- **Next step:** Train deep model (Stage 3/4) converting all images to RGB, targeting well above `75.8%` acc / `0.651` macro-F1, and plan Stage 5 test evaluation both with and without the 34 flagged test photos.

## 2026-12-03 — Stage 3 training pipeline, metrics, and preprocessing

- **Date:** 2026-12-03
- **Goal:** Build the Stage 3 training pipeline (`efficientnet_b0.ra_in1k`) with shared preprocessing, NumPy-only metrics, train-only/val-only safety checks, and local unit tests without installing `torch`/`timm` locally.
- **Setup:** Added `src/leafcheck/preprocess.py` (`224x224` bilinear RGB + ImageNet norm), `src/leafcheck/metrics.py` (`confusion_matrix`, `per_class_prf`, `macro_f1`, `accuracy`), `src/leafcheck/trainutils.py` (`load_manifest`, `build_label_index`, `class_weights`, `set_seed`, `stratified_subset`), `scripts/extract_images.py`, `scripts/train.py`, `docs/MODEL_NOTES.md`, and unit tests (`tests/test_metrics.py`, `tests/test_preprocess.py`, `tests/test_trainutils.py`).
- **Result:** Local tests and Ruff lint pass without `torch`/`timm`/`torchvision` installed; `train.py` enforces that `test` split rows are never loaded and saves `best.pt`, `labels.json`, `val_confusion.csv`, `train_log.csv`, and `train_summary.json` compared against Stage 2 baselines (`0.7582` acc / `0.6510` macro-F1).
- **Next step:** Run `scripts/extract_images.py` and `scripts/train.py` on Kaggle (smoke test first with `--max-train`/`--max-val`, then full 8-epoch run) and review validation macro-F1 and worst classes.

## 2026-12-03 — Stage 3 Run 1 (EfficientNet-B0, seed 42, validation only)

- **Date:** 2026-12-03
- **Goal:** Run the first 8-epoch `efficientnet_b0.ra_in1k` baseline on Kaggle (`train` + `val` only; `test` locked).
- **Setup:** Kaggle Tesla T4, `torch 2.11.0+cu130`, `8` epochs, `batch_size=64`, `lr=5e-4`, `seed=42`, `1351.2 s` total (~`168 s/epoch`, ~`224 img/s`).
- **Result:** Epoch 1 val `0.9811` acc / `0.9712` macro-F1; best epoch 8 val `0.9962` acc / `0.9939` macro-F1 (`+0.2380` / `+0.3429` over Stage 2 Random Forest `0.7582` / `0.6510`). Worst 5 val F1s: `Corn_(maize)___Northern_Leaf_Blight` `0.939` (`111`), `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` `0.9401` (`104`), `Tomato___Target_Spot` `0.9753` (`82`), `Potato___healthy` `0.9787` (`24`), `Tomato___Late_blight` `0.9838` (`276`). Saved `models/efficientnet_b0_run1_best.pt` locally (not in Git) and Stage 3 reports in `reports/stage3/`.
- **Next step:** Inspect `reports/stage3/val_top_confusions.csv`, keep `test` locked until Stage 5, and plan Stage 4/5/6 evaluation (including capture-condition tests and proxy vs. verified comparisons).

## 2026-12-03 — Stage 4 sweep, ONNX benchmark, and pre-registered selection rule

- **Date:** 2026-12-03
- **Goal:** Build automated multi-model/multi-seed sweep, ONNX export + parity + CPU/RSS benchmark, and pre-registered model selection tooling (`validation` only; `test` locked).
- **Setup:** Added `scripts/run_sweep.py` (resumable runner skipping runs with `train_summary.json`), `scripts/bench_onnx.py` (opset-18 ONNX export with `dynamo=False` fallback, 64-image val parity check, single-thread `CPUExecutionProvider` latency, and isolated subprocess peak RSS), `scripts/summarize_sweep.py` (mean/sample std with `ddof=1` for `n >= 3`, pre-registered selection rule within `0.005` macro-F1 and `rss_mb <= 200`, and Stage 3 reproducibility delta), plus tests (`tests/test_sweep.py`, `tests/test_summarize.py`) and Stage 4 pre-registration notes in `docs/MODEL_NOTES.md`.
- **Result:** All Stage 4 tests and Ruff checks pass locally without `torch`, `timm`, or `onnx` installed; ready to run the 3-model × 3-seed sweep on Kaggle.
- **Next step:** Run `scripts/run_sweep.py`, `scripts/bench_onnx.py`, and `scripts/summarize_sweep.py` on Kaggle and inspect `reports/stage4/sweep_summary.md` and `bench_results.csv`.

## 2026-12-04 — Stage 4 Phase A results (1 seed) and bench_onnx.py fixes

- **Date:** 2026-12-04
- **Goal:** Record Stage 4 Phase A (1-seed) results and fix external `.onnx.data` sizing and inherited `ru_maxrss` memory reporting in `scripts/bench_onnx.py`.
- **Setup:** Phase A on Kaggle (`Intel Xeon 2.00 GHz`, `onnxruntime 1.32.0`, 1 thread): `efficientnet_b0.ra_in1k` (`0.9962` / `0.9939`, `14.494`/`16.011` ms, `152.56` s/ep), `mobilenetv3_large_100.ra_in1k` (`0.9966` / `0.9942`, `6.477`/`7.038` ms, `139.6` s/ep), `mobilenetv3_small_100.lamb_in1k` (`0.9963` / `0.9944`, `2.286`/`2.613` ms, `142.81` s/ep); parity `1.0000` (`max_abs_diff` `8.58e-6`, `4.77e-6`, `2.10e-5`); B0 seed-42 delta `0.0000`.
- **Result:** Initial `ru_maxrss` (`819.8 MB` base; `1939.8`/`2525.2 MB` models) and split `.onnx.data` sizes were invalid (causing the selection rule to reject all models). Fixed `bench_onnx.py` to export fixed batch-1 single-file ONNX (`load_external_data=True` -> `save_as_external_data=False`, unlink `.onnx.data`) and read `VmHWM`/`VmRSS` from `/proc/self/status` in a fresh subprocess.
- **Next step:** Re-run `bench_onnx.py` and `summarize_sweep.py` on Kaggle (and multi-seed sweep) to get valid `onnx_mb` and `VmHWM` memory measurements for model selection.

## 2026-12-04 — Stage 4 final selection (MobileNetV3-Small, seed 42)

- **Date:** 2026-12-04
- **Goal:** Re-run ONNX single-file export and `VmHWM` memory benchmarks for the 1-seed Stage 4 sweep and apply the pre-registered selection rule.
- **Setup:** Ran `bench_onnx.py` and `summarize_sweep.py` on Kaggle (`Xeon 2.0 GHz`, `onnxruntime 1.32.0`, 1 thread; baseline process `64.3 MB` VmHWM).
- **Result:** `EfficientNet-B0` (`0.9962` / `0.9939`, `15.87 MB`, `17.247`/`18.903 ms`, `132.38 MB`), `MobileNetV3-Large` (`0.9966` / `0.9942`, `16.461 MB`, `8.073`/`9.243 ms`, `125.75 MB`), `MobileNetV3-Small` (`0.9963` / `0.9944`, `6.17 MB`, `2.791`/`3.187 ms`, `94.75 MB`); ONNX parity `1.0000` (`max_abs_diff` `8.58e-6`, `4.77e-6`, `2.10e-5`). Pre-registered rule selected `MobileNetV3-Small` (`seed=42`, saved to `models/leafcheck_mnv3s_s42.onnx` + `models/labels.json`). Phase B (seeds `43`, `44`) skipped for now.
- **Next step:** Lock in Stage 5 test-set evaluation on the selected `MobileNetV3-Small` (`seed=42`) model, and later measure real constrained-CPU latency in Stage 10 (`docker --cpus=0.1 --memory=512m` and Render).

## 2026-12-04 — Stage 5 test evaluation tooling & protocol

- **Date:** 2026-12-04
- **Goal:** Build one-shot held-out test evaluation, plotting, and error contact-sheet scripts with strict lock enforcement and pre-registered protocol (`docs/EVAL_PROTOCOL.md`).
- **Setup:** Added `--splits` to `scripts/extract_images.py`, implemented pure NumPy/stdlib `src/leafcheck/evalutils.py` (`softmax`, `wilson_interval`, `group_bootstrap`, `ece`, `threshold_table`, `top_confusions`, `sha256_file`, `check_eval_lock`), `scripts/eval_test.py` (lock-checked single evaluation of `split == "test"` on `models/leafcheck_mnv3s_s42.onnx`), `scripts/plot_eval.py`, `scripts/error_sheet.py`, and `tests/test_evalutils.py`. Ignored `reports/stage5/errors_sheet.png` in `.gitignore`.
- **Result:** All Stage 5 unit tests and Ruff checks pass locally without `torch` or running `test` evaluation yet; ready to run `extract_images.py --splits test`, `eval_test.py`, `plot_eval.py`, and `error_sheet.py` on Kaggle.
- **Next step:** Run Stage 5 scripts on Kaggle once, inspect `test_metrics.json`, `test_top_confusions.csv`, and plots, and archive Stage 5 reports.

## 2026-12-04 — Stage 5 test-set evaluation (evaluated once)

- **Date:** 2026-12-04
- **Goal:** Run the single frozen test evaluation on `models/leafcheck_mnv3s_s42.onnx` (`n=8,233`).
- **Setup:** Executed `eval_test.py`, `plot_eval.py`, and `error_sheet.py` on Kaggle (`forced=false`; `test_eval_lock.json` created). Copied reports/plots (excluding `errors_sheet.png`) to `reports/stage5/`.
- **Result:** `100` errors / `8,233` (`accuracy=0.9879`, 95% CI `0.9715–0.9972`; `macro_f1=0.9840`, 95% CI `0.8886–0.9959`; `weighted_f1=0.9885`; vs. val `0.9963` / `0.9944`). Subsets: `leafmap` (`6,354`) `0.9951` / `0.9957`, `proxy` (`1,879`) `0.9633` / `0.8793`, excl. 34 near-dups `0.9879` / `0.9841`, excl. low-conf (`7,619`) `0.9869` / `0.9826`, low-conf only (`614`) `1.0000` (1–2 test groups each). Biggest confusion: `Corn Northern Leaf Blight -> Cercospora/Gray leaf spot` (`63` photos, `24.80%` of class). Calibration: ECE `0.1430`, mean conf `0.8470` correct vs `0.6735` wrong (`0.5` -> `99.32%`/`0.9909`, `0.7` -> `97.84%`/`0.9933`, `0.9` -> `16.88%`/`0.9892`). Model unchanged.
- **Next step:** Choose the app's `"uncertain"` confidence threshold on **validation** data in Stage 6 (not test data), and run Stage 6 capture-condition / robustness checks.

## 2026-12-04 — Stage 6 robustness, OOD, and validation threshold tooling

- **Date:** 2026-12-04
- **Goal:** Build Stage 6 perturbation, background-shortcut (`corners_only`), synthetic OOD, and validation-only threshold selection tooling (`docs/ROBUSTNESS_PROTOCOL.md`), plus `scripts/predict_folder.py`.
- **Setup:** Implemented `src/leafcheck/perturb.py` (10 image perturbations + 5 synthetic OOD generators), `src/leafcheck/robust.py` (`choose_threshold`, `accept_rate`, `accepted_accuracy`), `scripts/robustness.py` (4-thread CPU ONNX on `val` only + read-only Stage 5 test predictions), `scripts/predict_folder.py`, `tests/test_perturb.py`, and `tests/test_robust.py`. Added `my_photos/` to `.gitignore`.
- **Result:** All Stage 6 unit tests and Ruff checks pass locally without `onnxruntime` runs on real images; scripts are ready to run on Kaggle using extracted `val` images and `reports/stage5/test_predictions.csv`.
- **Next step:** Run `scripts/extract_images.py --splits val` and `scripts/robustness.py` on Kaggle, record `chosen_threshold` and perturbation/OOD findings, and archive `reports/stage6/` outputs.

## 2026-12-04 — Stage 6 robustness results & post-hoc app threshold rule

- **Date:** 2026-12-04
- **Goal:** Record Stage 6 validation robustness/OOD findings and apply post-hoc Rule 2 (`OOD <= 30%` and `val coverage >= 90%`) to choose `app_threshold`.
- **Setup:** Ran `robustness.py` on Kaggle (`val` `n=8,190` full, `val[::4]` subset, 5x200 OOD sets) and `scripts/choose_app_threshold.py` locally on `reports/stage6/`.
- **Result:** Full val `0.9962` acc / `0.9943` macro-F1; subset clean `0.9980`. `"relies on colour"` triggered (`grayscale` `0.3389`, `-65.9` pp); `"background shortcut"` not triggered (`corners_only` `0.0840`); blur (`0.8984`), noise (`0.7358`), rotate90 (`0.9521`). Rule 1 chose degenerate `0.30` (`99.89%` val coverage, `70.40%` OOD accept). Post-hoc Rule 2 selected `app_threshold = 0.70` (`98.24%` val coverage, `0.9990` val accepted acc, `23.70%` overall OOD accept; read-only test at `0.70`: `97.84%` coverage / `0.9933` acc). Model unchanged.
- **Next step:** Build serving/API/UI (Stage 7+) using `models/leafcheck_mnv3s_s42.onnx`, `models/labels.json`, and `app_threshold = 0.70`.

## 2026-12-04 — Stage 7 production inference module

- **Date:** 2026-12-04
- **Goal:** Build the PyTorch-free ONNX production inference module (`src/leafcheck/inference.py`), `models/app_config.json`, `scripts/smoke_infer.py`, integration tests, and `docs/INFERENCE.md`.
- **Setup:** Added `models/app_config.json` (`mnv3s-s42-v1`, SHA-256 `c1e889714ca7168b8feed27d392669469a187f69f94ed569b19759e070fd8d19`, `uncertain_threshold=0.7`), `Classifier` + `Prediction` + `pretty_label` + `InvalidImageError` in `src/leafcheck/inference.py` (`LEAFCHECK_THREADS` default 1, `>4000 px` downscaling, `preprocess_pil`), `scripts/smoke_infer.py`, and `tests/test_inference.py`.
- **Result:** Real ONNX model tests and local smoke benchmark pass cleanly with no `torch` dependency.
- **Next step:** Build the FastAPI + Gradio web application and Docker container (Stage 8+) on top of `leafcheck.inference.Classifier`.

## 2026-12-04 — Stage 8 FastAPI service with input validation & concurrency cap

- **Date:** 2026-12-04
- **Goal:** Build the FastAPI HTTP service (`create_app` factory) with bounded streaming upload checks, Pillow decoding/heuristics, non-blocking concurrency cap, and integration tests.
- **Setup:** Pinned `python-multipart==0.0.34` in `requirements.txt`, implemented `src/leafcheck/api.py` (`GET /health`, `POST /predict`, `MAX_UPLOAD_MB=5`, `MAX_CONCURRENCY=2`, `MIN_SIDE=64`, `MIN_STD=8.0`, `MAX_IMAGE_PIXELS=50_000_000`, privacy-safe logging), `tests/test_api.py`, and `docs/API.md`.
- **Result:** All FastAPI `TestClient` checks (`200`, `400`, `413`, `422`, `503` + `Retry-After`) and live `uvicorn` `/health` check pass without PyTorch.
- **Next step:** Build the Gradio UI (Stage 9) and Docker + constrained Render CPU/memory tests (Stage 10).

## 2026-12-04 — Stage 9 Gradio UI mounted on FastAPI

- **Date:** 2026-12-04
- **Goal:** Build the Gradio web UI (`src/leafcheck/ui.py`), extract shared validation checks (`src/leafcheck/validation.py`), mount `/` onto FastAPI (`LEAFCHECK_ENABLE_UI`), and benchmark server memory.
- **Setup:** Installed `psutil` (`requirements-dev.txt`), kept `gradio==6.33.0` (`GRADIO_ANALYTICS_ENABLED=False` before import), moved Pillow/size/contrast/pixel-bomb checks into `src/leafcheck/validation.py`, implemented `build_demo` (`gr.Blocks`, upload-only PIL input, `gr.Label` top-3, status line, limitations, `About this model` accordion, CC BY-SA 3.0 / MIT footer, concurrency limit 2), mounted on `/` after API routes, and added `scripts/measure_app_memory.py` + `tests/test_ui.py`.
- **Result:** Existing API tests, new UI/mounted-route tests, `ruff check .`, and Windows indicative RSS benchmark pass cleanly with no PyTorch.
- **Next step:** Package and benchmark inside Docker under constrained CPU/RAM limits (Stage 10).

## 2026-12-04 — v2 data tooling & pre-registered protocol (PlantDoc)

- **Date:** 2026-12-04
- **Goal:** Build v2 dataset preparation and grouping/manifest tooling for PlantDoc without downloading images locally, and lock the v2 decision rule before any v2 training.
- **Setup:** Added `src/leafcheck/classmap.py` (28-folder `PLANTDOC_TO_PV` mapping + `check_map` + two flagged taxonomy assumptions), `scripts/prepare_plantdoc.py` (256x256 JPEG export, MD5, 64-bit `dhash`, duplicate audit, repo SHA tracking), `src/leafcheck/manifest_v3.py` + `scripts/make_manifest_v3.py` (single-linkage Hamming `<= 6` + MD5 clustering, near-dup `test` -> `excluded`, 12% whole-cluster `val` per class for classes with `>= 5` clusters, `splits_v2` PlantVillage preservation), `tests/test_manifest_v3.py`, and `docs/V2_PROTOCOL.md`. Updated `docs/DATA_LICENSE.md` to record Mendeley Plant Leaves was not used (API returned 0 files).
- **Result:** All synthetic unit tests and `ruff check .` pass locally; Kaggle execution pending.
- **Next step:** Run `prepare_plantdoc.py` and `make_manifest_v3.py` on Kaggle against the cloned `PlantDoc-Dataset` repo and execute v2 training under `docs/V2_PROTOCOL.md`.

## 2026-12-04 — v3 manifest copied & v2 training/eval/decision scripts added

- **Date:** 2026-12-04
- **Goal:** Land the Kaggle-generated `manifests/splits_v3.csv` and reports, extend `scripts/train.py` for v2 training with per-source metrics, add ONNX `eval_val_by_source.py` and `decide_v2.py`, and verify with fast tests.
- **Setup:** Copied `manifests/splits_v3.csv` (`56,883` rows: PlantVillage `54,305` unchanged vs `splits_v2.csv`; PlantDoc `2,578` split `train 2,062 / val 280 / test 222 / excluded 14`), `manifests/splits_v3_meta.json`, and `reports/v2/prepare_plantdoc_summary.json`; added `LICENSE.md` files (CC BY-SA 3.0 + attribution to PlantVillage and PlantDoc). Added `expand_plantdoc_train_rows` and `compute_metrics_by_source` in `src/leafcheck/trainutils.py`, `--plantdoc-repeat` / `--aug {basic,strong}` / `"excluded"` assertion / `models/labels.json` order assertion / per-source val logging in `scripts/train.py`, `scripts/eval_val_by_source.py`, `scripts/decide_v2.py`, and `tests/test_v2_training.py`.
- **Result:** Pending `pytest` + `ruff check .` verification locally (no `torch` installed locally).
- **Next step:** Run v2 training and `eval_val_by_source.py` + `decide_v2.py` on Kaggle and record the validation-only v1 vs v2 decision.

## 2026-12-04 — v2 held-out test evaluation (PlantVillage + PlantDoc)

- **Date:** 2026-12-04
- **Goal:** Run the locked one-time held-out test evaluations for v2 (`PlantVillage` + `PlantDoc`) and v1 (`PlantDoc` only) under `docs/EVAL_PROTOCOL_V2.md`, plus record the v2 validation decision.
- **Setup:** Landed `models/leafcheck_v2_mnv3s_s42.onnx` (`6.17` MB, `2.38` ms 1-thread median, `95.3` MB peak, `1.0000` argmax parity) and `reports/stage5_v2/` (`lock_v2.json`, `lock_v1_plantdoc.json`). Formal pre-registered rule outcome was `v1` (part 1 `+0.4607` passed, part 2 PV val macro-F1 `0.9807 < 0.9894` missed by `0.0087`); deployed `v2` via documented deviation (`docs/V2_PROTOCOL.md`).
- **Result:** On PlantVillage test (`n=8,233`): v2 `0.9772` acc (`0.9547-0.9910`) / `0.9734` macro-F1 (`188` errors, ECE `0.1402`) vs v1 `0.9879` / `0.9840`. On PlantDoc test (`n=222`, `27` classes): v2 `0.5901` acc (`0.5270-0.6578`) / `0.5759` macro-F1 (`91` errors, ECE `0.0790`) vs v1 `0.2162` (`0.1577-0.2703`) / `0.1924` (`174` errors). Model frozen (not modified after test).
- **Next step:** Run v2 robustness and OOD threshold calibration on validation (`docs/ROBUSTNESS_PROTOCOL.md`).

## 2026-12-04 — v2 robustness, OOD checks & app switch

- **Date:** 2026-12-04
- **Goal:** Measure v2 validation robustness and synthetic OOD behaviour, pick threshold cleanly without reading test images, and switch `models/app_config.json` to v2 with v1 kept as fallback (`models/app_config_v1.json`).
- **Setup:** Ran `scripts/robustness.py` on `manifests/splits_v3.csv` (`val` `n=8,470`) and `scripts/choose_app_threshold.py`. Updated `models/app_config.json`, `src/leafcheck/ui.py`, docs, and tests to `mnv3s-v2-s42` (`0.65`).
- **Result:** Clean val acc `0.9739` / macro-F1 `0.9620`; colour-reliance flag NOT triggered (`grayscale` `0.9032`, `-7.2` pp vs clean `0.9750`; `corners_only` `0.0897`). Rule 1 selected `0.65` (`94.75%` val coverage, `0.9953` accepted acc; overall OOD acceptance `44.70%`: `noise 0.0%`, `solid_color 92.5%`, `gradient 93.5%`, `checkerboard 8.5%`, `patch_shuffle 29.0%`); Rule 2 found no qualifying threshold. `0.65` acts as a mild `"Not sure"` filter only.
- **Next step:** Docker packaging and constrained runtime verification (Stage 10).

## 2026-12-04 — Stage 10 Dockerfile & constrained Docker benchmark tooling

- **Date:** 2026-12-04
- **Goal:** Package the v2 production FastAPI + Gradio app into a minimal non-root Docker image and provide a benchmark script emulating Render's free plan (`0.1 CPU / 512 MB RAM`).
- **Setup:** Added `Dockerfile` (`python:3.11-slim`, non-root `appuser`, runtime `requirements.txt` only, `leafcheck_v2_mnv3s_s42.onnx` + `app_config.json` + `labels.json`, `pip install --no-deps .`, `uvicorn --factory leafcheck.api:create_app --host 0.0.0.0 --port ${PORT:-8000}`, Python `urllib` `HEALTHCHECK`), `.dockerignore`, `scripts/docker_bench.py`, `tests/test_docker_bench.py`, and `docs/DOCKER.md` (updated `README.md`).
- **Result:** Pure helper tests and `ruff check .` pass cleanly locally; user will execute `docker build` and `scripts/docker_bench.py` directly.
- **Next step:** Run `docker build -t leafcheck:local .` and `python scripts/docker_bench.py` in Docker, then deploy and measure on Render.

## 2026-12-04 — Stage 11 GitHub Actions CI & Docker bench failure guards

- **Date:** 2026-12-04
- **Goal:** Add `.github/workflows/ci.yml` (`test` + `docker` jobs), harden `scripts/docker_bench.py` to fail cleanly on OOM/unready/non-200 cases, and document CI usage.
- **Setup:** Configured `CI` workflow (`push`/`pull_request` on `main`, `contents: read`, concurrency cancellation, pinned `@v4`/`@v5`, zero secrets), added `evaluate_bench_failures` + strict exit-code handling to `scripts/docker_bench.py` with unit tests in `tests/test_docker_bench.py`, added `docs/CI.md`, and updated `README.md` with the workflow badge and `CI` section.
- **Result:** Local `ruff check .`, `pytest`, and YAML validation pass cleanly without invoking Docker.
- **Next step:** Push to `main` (when ready) to inspect CI `0.1 CPU / 512m` vs `1 CPU / 512m` Docker artifacts and deploy on Render.
















