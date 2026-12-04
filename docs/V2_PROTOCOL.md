# LeafCheck v2 Training & Evaluation Protocol (Pre-Registered Before Any v2 Result)

Written before any v2 model training or evaluation on 4 Dec 2026.

## Setup & Training Changes from v1

- **Model backbone:** Same `mobilenetv3_small_100.lamb_in1k` architecture (`38` output classes, same label space as v1).
- **Dataset (`manifests/splits_v3.csv`, `56,883` rows total):**
  - PlantVillage (`manifests/splits_v2.csv`): `54,305` rows unchanged (`train`: `37,882`, `val`: `8,190`, `test`: `8,233`).
  - PlantDoc (`github.com/pratikkayal/PlantDoc-Dataset`, commit `5467f6012d78d1c446145d5f582da6096f852ae8`, 28 `train/` folders, 27 `test/` folders mapped via `PLANTDOC_TO_PV`): `2,578` images grouped into `2,502` clusters (`train`: `2,062`, `val`: `280`, `test`: `222`, `excluded`: `14` near-duplicates to train).
  - PlantDoc `train` rows are repeated `4x` per epoch during training.
- **Stronger augmentation:** Random rotation (`30` degrees), blur, random grayscale (`p = 0.1`), and color jitter (`0.4`).
- **Checkpoint selection:** Best epoch is chosen using combined validation macro-F1.

## Decision Rule (Validation Only)

All deployment decisions use **validation metrics only**:

- Deploy **v2** only if **both** conditions hold:
  1. `v2 PlantDoc-validation accuracy >= v1 PlantDoc-validation accuracy + 0.05`
  2. `v2 PlantVillage-validation macro-F1 >= 0.9944 - 0.005` (i.e., `>= 0.9894`, within `0.5` pp of v1's validation macro-F1)
- Otherwise, keep and deploy **v1**.

## Test Split Rules

- **PlantDoc test split (`excluded` filtered out):** Evaluated **once** per model (`v1` and `v2`). Test photos with a near-duplicate (`Hamming <= 6`) in PlantDoc `train` are marked `excluded` in `manifests/splits_v3.csv` and never evaluated.
- **PlantVillage test split:** Already evaluated once for v1 (4 Dec 2026). For v2, PlantVillage test numbers are reported for transparency only and are **never** used for model selection or deployment decisions.

## Known Limits

- **Small PlantDoc sample size:** Only ~2,578 total PlantDoc images; per-class test sets are roughly `4–12` images, yielding wide confidence intervals.
- **Unverified underlying photo copyright:** Internet-scraped photos carry a `CC BY 4.0` claim from the PlantDoc authors; original photo copyrights were not independently verified.
- **Near-duplicate hashing limits:** 64-bit `dhash` clustering (`Hamming <= 6`) catches resized/slightly edited duplicates, **not** sub-crops of different regions of the same original photo.
- **Label mapping assumptions:** Generic PlantDoc folder names required taxonomy assumptions (`Bell_pepper leaf spot` -> `Pepper,_bell___Bacterial_spot`, and `Corn leaf blight` -> `Corn_(maize)___Northern_Leaf_Blight`).
- **Fixed 38-class output:** Mapping 28 PlantDoc folders into the existing 38 classes improves real-photo robustness without adding any new crop species beyond the 14.
- **Aspect ratio:** Both training preparation and inference squash images to square (`256x256` -> `224x224`) without aspect-preserving padding/cropping.

## Decision (4 Dec 2026)

Validation results (`n`: PlantVillage `8,190`, PlantDoc `280`, combined `8,470`):

- **v1 (`models/leafcheck_mnv3s_s42.onnx`):** PlantVillage accuracy `0.9962`, macro-F1 `0.9943`; PlantDoc accuracy `0.1286`, macro-F1 `0.1123`; combined accuracy `0.9675`, macro-F1 `0.9535`.
- **v2 (`models/leafcheck_v2_mnv3s_s42.onnx`):** PlantVillage accuracy `0.9871`, macro-F1 `0.9807`; PlantDoc accuracy `0.5893`, macro-F1 `0.5589`; combined accuracy `0.9739`, macro-F1 `0.9620`.
- **v2 ONNX deployment benchmark:** size `6.17 MB`, 1-thread median latency `2.38 ms`, peak memory `95.3 MB`, parity argmax agreement `1.0000`.

Pre-registered rule check (evaluated **by hand**; `scripts/decide_v2.py` hit a path error on Kaggle):

- **Part 1 — PASSED:** PlantDoc validation accuracy gain `+0.4607` (`0.5893` vs `0.1286`) vs required `+0.05`.
- **Part 2 — FAILED:** PlantVillage validation macro-F1 `0.9807 < 0.9894` (missed the floor by `0.0087`).
- **Formal rule outcome:** `v1`.

**Documented Deviation:** On 4 Dec 2026, after observing these validation numbers, the maintainer decided to deploy **v2** anyway because v1 reaches only `12.86%` accuracy on field-style photos while v2 trades about `1.4` points of lab macro-F1 for a much better field-style result. This is a documented deviation from the pre-registered rule, **not** a pass. `v1` stays in the repository as fallback (`models/leafcheck_mnv3s_s42.onnx`).

**Caveats:**
- PlantDoc validation has only `280` images (wide confidence intervals).
- PlantDoc validation was also used to select v2's best epoch.
- Evaluated on one seed (`42`) and one v2 recipe only.
