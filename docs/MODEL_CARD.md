# Model Card: LeafCheck `mnv3s-v2-s42`

## Model Overview

- **Model ID:** `mnv3s-v2-s42` ([models/leafcheck_v2_mnv3s_s42.onnx](../models/leafcheck_v2_mnv3s_s42.onnx))
- **Architecture:** `MobileNetV3-Small` (`2.55 M` parameters, `6.17 MB` single-file ONNX)
- **Classes:** `38` PlantVillage crop-disease labels across `14` crops
- **Fallback config:** `v1` ([models/app_config_v1.json](../models/app_config_v1.json))

## Intended Use & Out-of-Scope Use

- **Intended use:** Educational demonstration and portfolio engineering showcase of end-to-end ML evaluation, grouped splitting, FastAPI/Gradio serving, and constrained Docker packaging.
- **Out-of-scope use (NOT intended):** Real-world agricultural diagnosis, pesticide or treatment decisions, screening crop species outside the 14 supported crops, or detecting whether a submitted photo actually shows a leaf. Not a substitute for an agricultural expert.

## Training Data

- **PlantVillage (`CC BY-SA 3.0`):** `54,305` lab photos across 38 classes (`37,882` train / `8,190` val / `8,233` test), grouped by verified leaf ID (`41,111` photos) and estimated proxy groups (`13,194` photos) with `seed 42` (`0.448%` headline / `0.492%` all-in estimated split leakage; dataset commit SHA `9e97599868962bd0079b8db4b7f1efa9185fa1e7`).
- **PlantDoc (`CC BY 4.0`):** Internet-scraped field-style leaf images mapped across `28` folders onto the `38` PlantVillage labels, clustered by single-linkage near-duplicate hashing (`<= 6`), with `14` near-duplicate test photos excluded and `222` test photos retained.
- **Rejected sources:** `PlantSeg` / `PlantWild` (`CC BY-NC-ND`), `LeafNet` (unverified license), `Plant Leaves` (no downloadable files).

## Training Recipe (`v2`)

- **Optimizer & schedule:** `AdamW`, learning rate `5e-4`, `8` epochs, batch size `64`
- **Loss & balancing:** Class-weighted cross-entropy with label smoothing `0.1`; `PlantDoc` train rows repeated `4x` per epoch
- **Augmentation:** Strong augmentation pipeline (vs mild `v1` baseline recipe)
- **Seed:** Single random seed (`42`)

## Evaluation Metrics (Per Source)

| Model | Source | n | Accuracy (95% CI) | Macro-F1 (95% CI) |
| --- | --- | --- | --- | --- |
| **`v2`** | `PlantVillage` test (lab) | 8,233 | `0.9772` (`0.9547–0.9910`) | `0.9734` (`0.9555–0.9884`) |
| **`v2`** | `PlantDoc` test (internet field-style) | 222 | `0.5901` (`0.5270–0.6578`) | `0.5759` (`0.5009–0.6299`) |
| **`v1` (baseline)** | `PlantVillage` test (lab) | 8,233 | `0.9879` (`0.9715–0.9972`) | `0.9840` (`0.8886–0.9959`) |
| **`v1` (baseline)** | `PlantDoc` test (internet field-style) | 222 | `0.2162` (`0.1577–0.2703`) | — |

- Validation baselines: majority class accuracy `0.1004`; random forest on colour statistics `0.7582` accuracy / `0.6510` macro-F1.
- `v1` single-seed validation model comparison (`<= 0.0005` macro-F1 differences not meaningful): `EfficientNet-B0` (`0.9962` / `0.9939`, `15.9 MB`, `17.2 ms`, `132 MB`), `MobileNetV3-Large` (`0.9966` / `0.9942`, `16.5 MB`, `8.1 ms`, `126 MB`), `MobileNetV3-Small` (`0.9963` / `0.9944`, `6.2 MB`, `2.8 ms`, `95 MB`).
- **Documented deviation:** Deployed `v2` despite missing the pre-registered `PlantVillage` validation floor because `v1` reached only `12.9%` on `PlantDoc` validation ([V2_PROTOCOL.md](V2_PROTOCOL.md)).

## Robustness & Calibration

- **Validation subset perturbations (`v2`):** `clean` `0.9750`, `blur` `0.9679`, `rotate 90` `0.9622`, `grayscale` `0.9032` (`v1`: `0.3389`), `noise` `0.8489`.
- **Uncertainty threshold (`0.65`):** Serves only as a mild `"Not sure"` filter; synthetic non-leaf inputs were still accepted at `0.65` (`solid colours 92.5%`, `gradients 93.5%`). Confidence is **not** a non-leaf detector.

## Ethics, Fairness & Failure Modes

- **Closed-set bias:** Restricted strictly to `14` crops (`38` classes). Photos of any other crop or non-plant object always map to one of the 38 classes.
- **Uneven & tiny field-style coverage:** `PlantDoc` test sets have only `3–10` photos per class, leaving per-class field estimates noisy and `Corn Northern Leaf Blight` frequently confused with `Gray leaf spot` (`85` of `254` `PlantVillage` test photos).
- **Lab-to-farm gap:** No real-farm photos were collected or tested; scraped internet photos carry unverified original copyrights.
- **Privacy:** User photos uploaded to the FastAPI / Gradio app are processed in memory and not stored.

## License & Contact

- **Weights License:** **CC BY-SA 3.0** (attribution to PlantVillage and PlantDoc; informational, not legal advice).
- **Code License:** **MIT License**.
- **Repository / Contact:** https://github.com/Aayush401/leafcheck
