# LeafCheck Production Inference Guide

## Overview

`src/leafcheck/inference.py` runs the frozen ONNX model (`models/leafcheck_mnv3s_s42.onnx`, `model_version="mnv3s-s42-v1"`) using `onnxruntime`, `Pillow`, and `NumPy` only (no PyTorch).

## Startup Integrity Check

`Classifier.from_config("models/app_config.json")`:
1. Reads `models/app_config.json`.
2. Computes the SHA-256 hash of `models/leafcheck_mnv3s_s42.onnx` and verifies it matches `model_sha256` (`c1e889714ca7168b8feed27d392669469a187f69f94ed569b19759e070fd8d19`), failing immediately if the model file was modified or corrupted.
3. Loads all 38 class entries from `models/labels.json`.
4. Creates an `onnxruntime` CPU session (`CPUExecutionProvider`, `ORT_ENABLE_ALL`, intra-op threads from `LEAFCHECK_THREADS`, defaulting to `1`).

## What `Classifier.predict(image)` Does & Returns

- **Accepted inputs:** A `PIL.Image.Image` or raw image `bytes`. Any `RGBA`, grayscale, or palette (`P`) image is converted to `RGB`, images larger than `4000 px` on a side are downscaled first, and corrupt or non-image bytes raise `InvalidImageError`.
- **Preprocessing:** Uses `leafcheck.preprocess.preprocess_pil` (`224x224` bilinear resize, `0..1` scaling, ImageNet mean/std normalisation) — the exact same function used during validation and test evaluation.
- **Return value (`Prediction`):**
  - `top_k`: top `3` `(label, crop, disease, probability)` entries sorted by descending softmax probability (with `crop` and `disease` formatted cleanly by `pretty_label`).
  - `top1_label`, `top1_crop`, `top1_disease`, `confidence`
  - `uncertain`: `True` when `confidence < threshold` (`0.7`), else `False`
  - `threshold`, `model_version` (`"mnv3s-s42-v1"`)

## The `uncertain` Flag & Its Limits

- `uncertain_threshold = 0.7` was chosen post-hoc on Stage 6 validation (`98.24%` coverage, `99.90%` accepted accuracy) and synthetic OOD data (`23.70%` overall acceptance).
- **Important limit:** Softmax confidence is a **weak non-leaf detector**. Even at threshold `0.70`, synthetic non-leaf images were still accepted as confident predictions in Stage 6:
  - `noise`: `12.0%`
  - `solid_color`: `47.5%`
  - `gradient`: `27.0%`
  - `patch_shuffle`: `29.5%`
  - `checkerboard`: `2.5%`
  - **Overall synthetic OOD:** `23.70%`
- Users and downstream UIs should treat `uncertain=True` as a low-confidence warning, not a guarantee that non-leaf photos will always be rejected.
