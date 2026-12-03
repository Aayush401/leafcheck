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
