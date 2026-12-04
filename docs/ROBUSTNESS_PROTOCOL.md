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

## Results (4 Dec 2026), validation only

- **Full clean validation (`n=8,190`):** accuracy `0.9962`, macro-F1 `0.9943`.
- **Validation subset (every 4th val row):** clean accuracy `0.9980` (differs from full validation because it is a subset).
- **Condition accuracies on the subset:**
  - `corners_only`: `0.0840`
  - `grayscale`: `0.3389`
  - `noise_sigma25`: `0.7358`
  - `blur_r2`: `0.8984`
  - `rotate90`: `0.9521`
  - `center_crop_0.6`: `0.9780`
  - `contrast_0.6`: `0.9922`
  - `contrast_1.4`: `0.9937`
  - `brightness_0.6`: `0.9941`
  - `jpeg_q30`: `0.9941`
  - `brightness_1.4`: `0.9956`
- **Shortcut flags:**
  - **"relies on colour" TRIGGERED:** `grayscale` dropped `65.9` percentage points (`> 20` pp).
  - **"background shortcut" NOT triggered:** `corners_only` accuracy was `8.40%` (vs. chance `2.63%` and majority baseline `10.04%`), though this test is weak because a grey-centre image is out of distribution.
- **Rule 1 & synthetic OOD acceptance:**
  - Rule 1 (smallest threshold with val accepted accuracy `>= 0.995`) chose `0.30` with val coverage `99.89%`, which is degenerate.
  - OOD acceptance at `0.30`: overall `70.40%` (`noise` `100.0%`, `solid_color` `78.5%`, `gradient` `67.5%`, `checkerboard` `29.5%`, `patch_shuffle` `76.5%`).
- **Read-only Stage 5 test predictions:**
  - `thr 0.30`: coverage `99.94%`, acc `0.9883`
  - `thr 0.50`: coverage `99.32%`, acc `0.9910`
  - `thr 0.70`: coverage `97.84%`, acc `0.9933`
- **Conclusions & weaknesses:**
  - `max-softmax` confidence is a weak non-leaf detector.
  - Rule 2 (smallest threshold with overall OOD acceptance `<= 30%` and full val coverage `>= 90%`) was added after seeing Rule 1 fail and before seeing OOD acceptance at other thresholds, so it is **post-hoc**.
  - The model was **not** changed.
  - Known weaknesses: heavy colour reliance; sensitivity to noise, blur, and rotation (training used flips and mild colour jitter only, with no rotation or blur); and no real-world photos were tested.

## v2 results (4 Dec 2026), validation only

- **Full clean validation (`n=8,470`):** accuracy `0.9739`, macro-F1 `0.9620`.
- **Subset condition accuracies:**
  - `corners_only`: `0.0897`
  - `noise_sigma25`: `0.8489`
  - `grayscale`: `0.9032`
  - `center_crop_0.6`: `0.9556`
  - `rotate90`: `0.9622`
  - `blur_r2`: `0.9679`
  - `jpeg_q30`: `0.9684`
  - `contrast_0.6`: `0.9717`
  - `contrast_1.4`: `0.9736`
  - `brightness_0.6`: `0.9740`
  - `clean`: `0.9750`
  - `brightness_1.4`: `0.9750`
- **Shortcut flags:**
  - **Colour-reliance flag NOT triggered:** `grayscale` dropped `7.2` percentage points (versus `v1`'s `65.9` pp drop).
  - **Background-shortcut flag NOT triggered:** `corners_only` accuracy was `8.97%` (weak test).
- **Threshold & synthetic OOD acceptance:**
  - Rule 1 chose `0.65` (validation coverage `94.75%`, accepted accuracy `0.9953`).
  - Rule 2 (OOD acceptance `<= 30%` and validation coverage `>= 90%`) found **no** qualifying threshold.
  - OOD acceptance at `0.65`: overall `44.70%` (`noise` `0.0%`, `solid_color` `92.5%`, `gradient` `93.5%`, `checkerboard` `8.5%`, `patch_shuffle` `29.0%`).
- **Decision:** The app uses `0.65` as a mild `"not sure"` filter only; it is **not** a non-leaf detector, and the blank-image check does the real work for blank inputs.

