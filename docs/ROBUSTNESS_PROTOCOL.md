# Stage 6 Robustness & Threshold Protocol

*(Pre-registered before running Stage 6 robustness checks.)*

## Purpose

Test whether the frozen `MobileNetV3-Small` model (`models/leafcheck_mnv3s_s42.onnx`) relies on colour, lighting, sharpness, framing, or plain background shortcuts, measure how it behaves on synthetic out-of-distribution (OOD) images, and select an `"uncertain"` confidence threshold strictly on the **validation** split.

## Safety & Scope Rules

- **Test split images are NOT read:** `scripts/robustness.py` opens only `split == "val"` images. Stage 5's saved `reports/stage5/test_predictions.csv` is read read-only only to report coverage/accuracy at the chosen threshold (never to select or tune it).
- **Frozen model:** The model weights, architecture, and preprocessing are **not** changed in Stage 6.

## Conditions Tested (Fixed Subset: Every 4th Validation Row)

1. `clean` (unperturbed RGB)
2. `grayscale` (`L` -> `RGB`)
3. `brightness_0.6` and `brightness_1.4`
4. `contrast_0.6` and `contrast_1.4`
5. `blur_r2` (Gaussian blur, radius `2`)
6. `jpeg_q30` (in-memory JPEG quality `30`)
7. `rotate90`
8. `center_crop_0.6` (central 60% resized back to `256x256`)
9. `noise_sigma25` (Gaussian pixel noise `sigma=25`, `seed=42`)
10. `corners_only` (keep four `64x64` corners, fill centre with grey `128`)

## Synthetic OOD Sets (200 Images Each)

- `noise` (uniform random pixels)
- `solid_color` (random solid colour)
- `gradient` (random linear colour gradient)
- `checkerboard` (two-colour checker grid)
- `patch_shuffle` (`4x4` patch-shuffled validation images)

## Threshold Rule

- Grid: `0.30` to `0.90` in steps of `0.05`.
- Rule: Choose the **smallest** threshold on the grid whose accepted predictions on the **full clean validation set** achieve accuracy `>= 0.995` (or `None` if no grid threshold reaches `0.995`).
- `test_predictions.csv` is only read afterwards to report test coverage and accepted accuracy at that validation-chosen threshold (plus `0.5` and `0.7`).

## How to Read the Results

- **Reference baselines:** Random chance across `38` classes is `2.63%` (`1/38`); the Stage 2 majority-class baseline is `10.04%`.
- **Colour shortcut flag:** Flag **"relies on colour"** if `grayscale` accuracy drops by more than `20` percentage points versus `clean` on the same subset.
- **Background shortcut flag:** Flag **"background shortcut present"** if `corners_only` accuracy exceeds `30%`.

## Honest Limits

- Synthetic OOD images (noise, solid colours, gradients, checkerboards, patch shuffles) are weak stand-ins for real-world non-leaf photographs (such as hands, soil, sky, or indoor objects).
- PlantVillage images are lab photos on plain backgrounds and do not test real field robustness.
- The model is **not** modified in this stage regardless of robustness findings.
