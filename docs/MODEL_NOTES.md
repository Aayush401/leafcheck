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

