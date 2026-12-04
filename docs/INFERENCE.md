# LeafCheck Production Inference Guide

## Overview

`src/leafcheck/inference.py` runs the deployed v2 ONNX model (`models/leafcheck_v2_mnv3s_s42.onnx`, `model_version="mnv3s-v2-s42"`) using `onnxruntime`, `Pillow`, and `NumPy` only (no PyTorch). A v1 fallback configuration is kept at `models/app_config_v1.json` (`leafcheck_mnv3s_s42.onnx`, `mnv3s-s42-v1`, threshold `0.70`).

## Startup Integrity Check

`Classifier.from_config("models/app_config.json")`:
1. Reads `models/app_config.json`.
2. Computes the SHA-256 hash of `models/leafcheck_v2_mnv3s_s42.onnx` and verifies it matches `model_sha256` (`443f37a40d8d02b177f3ee5f38727a3076e6eb1f05bdffe4c145cc57e2afff8a`), failing immediately if the model file was modified or corrupted.
3. Loads all 38 class entries from `models/labels.json`.
4. Creates an `onnxruntime` CPU session (`CPUExecutionProvider`, `ORT_ENABLE_ALL`, intra-op threads from `LEAFCHECK_THREADS`, defaulting to `1`).

## What `Classifier.predict(image)` Does & Returns

- **Accepted inputs:** A `PIL.Image.Image` or raw image `bytes`. Any `RGBA`, grayscale, or palette (`P`) image is converted to `RGB`, images larger than `4000 px` on a side are downscaled first, and corrupt or non-image bytes raise `InvalidImageError`.
- **Preprocessing:** Uses `leafcheck.preprocess.preprocess_pil` (`224x224` bilinear resize, `0..1` scaling, ImageNet mean/std normalisation) — the exact same function used during validation and test evaluation.
- **Return value (`Prediction`):**
  - `top_k`: top `3` `(label, crop, disease, probability)` entries sorted by descending softmax probability (with `crop` and `disease` formatted cleanly by `pretty_label`).
  - `top1_label`, `top1_crop`, `top1_disease`, `confidence`
  - `uncertain`: `True` when `confidence < threshold` (`0.65`), else `False`
  - `threshold`, `model_version` (`"mnv3s-v2-s42"`)

## The `uncertain` Flag & Its Limits

- `uncertain_threshold = 0.65` is the v2 Rule 1 threshold on combined validation (`94.75%` coverage, `99.53%` accepted accuracy); Rule 2 (synthetic OOD `<= 30%` and validation coverage `>= 90%`) found no qualifying threshold for v2.
- **Important limit:** Softmax confidence at `0.65` is a **mild `"Not sure"` filter only, NOT a non-leaf detector** (blank/uniform inputs are blocked separately by the API/UI contrast check). At threshold `0.65`, synthetic OOD inputs were accepted as follows:
  - `noise`: `0.0%`
  - `solid_color`: `92.5%`
  - `gradient`: `93.5%`
  - `checkerboard`: `8.5%`
  - `patch_shuffle`: `29.0%`
  - **Overall synthetic OOD:** `44.70%`
- Users and downstream UIs should treat `uncertain=True` as a low-confidence warning, not a guarantee that non-leaf photos will always be rejected.
