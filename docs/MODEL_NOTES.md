# Model & Training Notes (Stage 3)

## Pretrained backbone

- **Model:** `efficientnet_b0.ra_in1k` (via `timm`, `num_classes=38`, `pretrained=True`).
- **Model card (checked 3 Dec 2026):**
  - **License:** Apache-2.0
  - **Pretraining data:** ImageNet-1k
- **OPEN POINT:** ImageNet's own terms of use were **not** checked. This matters only if LeafCheck is used commercially; for non-commercial student/research work it is noted as an open item to verify before any commercial release.

## Preprocessing

- **Always convert to RGB:** Because 1 of the 54,305 PlantVillage images is `RGBA` (and future user uploads may be `RGBA` or grayscale), every training, validation, and serving image is converted to `RGB` first.
- **Validation & serving (`src/leafcheck/preprocess.py`):** Resize to `224x224` using Pillow `BILINEAR`, scale pixel values to `0..1`, normalise with ImageNet mean `(0.485, 0.456, 0.406)` and std `(0.229, 0.224, 0.225)`, and arrange as `(3, 224, 224)` `float32` (`C, H, W`). Both training validation and future serving call the exact same `preprocess_pil` function so there is no train/serve skew.

## Training recipe (first-guess hyperparameters — NOT tuned)

All hyperparameters below are initial first-guess choices and have **not** been tuned yet:

- **Augmentations (train only):** `RandomResizedCrop(224, scale=(0.5, 1.0), ratio=(0.9, 1.1))`, `RandomHorizontalFlip`, `RandomVerticalFlip`, `ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02)`, followed by `normalize_array` with the same ImageNet stats.
- **Loss:** `CrossEntropyLoss` with inverse square-root class weights (`power=0.5`, normalised to mean `1.0`) computed from `train` counts, plus `label_smoothing=0.1`.
- **Optimiser & schedule:** `AdamW` (`lr=5e-4`, `weight_decay=0.01`), `batch_size=64`, `epochs=8`, `1` epoch linear warmup followed by cosine decay to `0`.
- **Precision & memory layout:** `torch.amp` `fp16` mixed precision with `GradScaler`, `channels_last` memory format, `drop_last=True` on train, `pin_memory=True`, and fixed seed `42` with deterministic `cuDNN` settings.
- **Checkpoint selection:** Save `best.pt` whenever validation `macro-F1` improves.

## Evaluation rules

- **Why `macro-F1` is the main metric:** PlantVillage classes are imbalanced. Overall accuracy can look high even if the model ignores rare classes, whereas `macro-F1` averages the F1 score equally across all 38 classes.
- **Why the test set is locked until Stage 5:** Using the test split while choosing models or tuning hyperparameters leaks test information into design decisions. `scripts/train.py` loads only `train` and `val` rows and asserts that no `test` rows enter training or validation.
- **Stage 2 validation baselines to beat (`reports/stage2/baselines.json`, `seed=42`):**
  - Majority class: accuracy `0.1004`, macro-F1 `0.0048`
  - Logistic regression (54 colour features): accuracy `0.6536`, macro-F1 `0.5569`
  - Random forest (54 colour features): accuracy `0.7582`, macro-F1 `0.6510`
  - The deep model must clearly beat accuracy **75.8%** and macro-F1 **0.651**.

## Run 1: EfficientNet-B0, seed 42 (measured 3 Dec 2026)

- **Environment & schedule:** Kaggle Tesla T4, `torch 2.11.0+cu130`, `8` epochs, `batch_size=64`, `lr=5e-4`, `seed=42`; total train time `1351.2 s` (~`168 s` per epoch, ~`224 images/s`).
- **Validation results (the test set was NOT used):**
  - Epoch 1: accuracy `0.9811`, macro-F1 `0.9712`.
  - Best epoch `8`: accuracy `0.9962`, macro-F1 `0.9939`.
  - Stage 2 random forest baseline (`0.7582` / `0.6510`): delta `+0.2380` accuracy / `+0.3429` macro-F1.
- **5 worst validation classes by F1:**
  1. `Corn_(maize)___Northern_Leaf_Blight`: `0.939` (`111` photos)
  2. `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot`: `0.9401` (`104` photos)
  3. `Tomato___Target_Spot`: `0.9753` (`82` photos)
  4. `Potato___healthy`: `0.9787` (`24` photos)
  5. `Tomato___Late_blight`: `0.9838` (`276` photos)
- **Honest limits:**
  - Single seed (`42`); hyperparameters are untuned first guesses.
  - Validation was used to pick the best epoch (`8`, which was the last epoch).
  - PlantVillage consists of lab photos on plain backgrounds, so these numbers should not be read as field performance.
  - A colour-statistics model already reached `76%`, so the model may partly rely on capture conditions (hypothesis, to be tested in Stage 6).
  - The three worst-F1 classes with all-proxy leaf groups are corn (`Northern_Leaf_Blight`, `Cercospora_leaf_spot Gray_leaf_spot`) and `Tomato___Target_Spot`; cause unknown, to be examined in Stage 5.
- **Weights file:** Kept locally in `models/` (`models/efficientnet_b0_run1_best.pt`), ignored by Git; retrainable in about 23 minutes.

## Stage 4: model comparison

*(Pre-registered design and selection rule, written before running the Stage 4 sweep.)*

- **Candidates & licenses (checked 3 Dec 2026 on `timm` model cards):**
  1. `efficientnet_b0.ra_in1k` — license `Apache-2.0`
  2. `mobilenetv3_small_100.lamb_in1k` (~`2.55 M` params) — license `Apache-2.0`
  3. `mobilenetv3_large_100.ra_in1k` (~`5.5 M` params) — license `Apache-2.0`
  - **Open point:** All three are pretrained on ImageNet-1k, whose own terms of use remain unchecked (matters only for commercial use).
- **Target deployment environment & latency caveat:**
  - Render's free web service provides `0.1 CPU / 512 MB RAM` (Render docs, checked 3 Dec 2026).
  - Single-thread Kaggle CPU latency ranks the candidates relative to one another, but does **not** predict actual Render latency. Real constrained-CPU latency and memory will be measured in Stage 10 using `docker --cpus=0.1 --memory=512m` and on Render itself.
- **Pre-registered selection rule:**
  - `candidates` = models whose mean validation `macro-F1` is within `0.005` of the best model's mean validation `macro-F1`.
  - Candidates must also satisfy `rss_mb <= 200` (working memory ceiling assumption for a `512 MB` container, to be re-checked in Stage 10).
  - Among passing candidates, select the model with the lowest median CPU latency (`latency_median_ms`); ties break in favour of smaller `onnx_mb`.
  - If no model passes both criteria, no winner is selected.
  - The deployed checkpoint is the `seed=42` run of the winning model.
  - The test set is **not** used anywhere in Stage 4.
- **Fairness caveat:** All candidates run the same untuned recipe (`lr=5e-4`, `8` epochs), which may favour some architectures over others.

## Stage 4 Phase A (4 Dec 2026), 1 seed

- **Environment:** `Intel Xeon 2.00 GHz`, `onnxruntime 1.32.0`, `1` thread (single-thread CPU latency).
- **1-seed validation & latency results:**
  - `efficientnet_b0.ra_in1k`: acc `0.9962` / macro-F1 `0.9939`, median/p95 latency `14.494` / `16.011` ms, `152.56` s per epoch.
  - `mobilenetv3_large_100.ra_in1k`: acc `0.9966` / macro-F1 `0.9942`, median/p95 latency `6.477` / `7.038` ms, `139.6` s per epoch.
  - `mobilenetv3_small_100.lamb_in1k`: acc `0.9963` / macro-F1 `0.9944`, median/p95 latency `2.286` / `2.613` ms, `142.81` s per epoch.
- **ONNX parity (64 validation images):** `argmax` agreement `1.0000` for all three models, with max absolute logit differences `8.58e-6`, `4.77e-6`, and `2.10e-5`.
- **Reproducibility:** `efficientnet_b0.ra_in1k` seed-42 rerun equals Stage 3 Run 1 exactly (`delta 0.0000`).
- **Invalid first memory & size numbers (fixed):** The first memory and ONNX size numbers were **INVALID** (`ru_maxrss` inherited from the parent process, showing `819.8 MB` baseline and `1939.8` / `2525.2 MB` for models; weights were written into external `.onnx.data` files instead of one file) and have been fixed (`VmHWM`/`VmRSS` from `/proc/self/status` in a fresh subprocess, and single-file self-contained fixed-batch-1 ONNX export). The selection rule found no model in Phase A only because of the invalid memory number.
- **Takeaway:** With one seed, all three models are indistinguishable on validation accuracy/macro-F1.

## Stage 4 result (4 Dec 2026), 1 seed

| Model | Val Acc | Val Macro-F1 | ONNX (MB) | Latency median / p95 (ms, 1 thread) | Peak memory VmHWM (MB) |
| --- | --- | --- | --- | --- | --- |
| `efficientnet_b0.ra_in1k` | `0.9962` | `0.9939` | `15.87` | `17.247`, `18.903` | `132.38` |
| `mobilenetv3_large_100.ra_in1k` | `0.9966` | `0.9942` | `16.461` | `8.073`, `9.243` | `125.75` |
| `mobilenetv3_small_100.lamb_in1k` | `0.9963` | `0.9944` | `6.17` | `2.791`, `3.187` | `94.75` |

- **Baseline process (`numpy`, `PIL`, `onnxruntime` only):** `64.3 MB` VmHWM.
- **ONNX parity:** `argmax` agreement `1.0000`, with max absolute logit differences `8.58e-6`, `4.77e-6`, and `2.10e-5`.
- **Selection:** The pre-registered rule selected `MobileNetV3-Small`; deployed checkpoint = seed `42` (`models/leafcheck_mnv3s_s42.onnx`).
- **Limits:**
  - One seed only (`42`); all three models are indistinguishable on accuracy.
  - Phase B (seeds `43` and `44`) was skipped for now and may be added later.
  - Latency was measured on a Kaggle Xeon `2.0 GHz` with `1` thread and does **not** predict Render's `0.1 CPU` (will measure with `docker --cpus=0.1 --memory=512m` and on Render).
  - Latency varied about `20%` between two runs.
  - The first Phase A memory and size numbers were invalid and were fixed.




