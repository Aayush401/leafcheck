# PlantVillage Dataset & Split Notes (v2)

## Measured facts (Kaggle, 3 Dec 2026)

- **Repository (`mohanty/PlantVillage`) files used:**
  - `splits/color_train.txt`: 43,596 lines
  - `splits/color_test.txt`: 10,709 lines
  - `leaf_grouping/leaf-map.json`: dictionary with 40,328 keys
  - **Total:** 54,305 colour images across 38 classes.
- **Path format:** `raw/color/<Class>/<uuid>___<Name> <number>.JPG` (or `raw/color/<Class>/<Name> <number>.JPG` without a `<uuid>___` prefix, e.g. `RS_Rust 2234.JPG`), where `<Class>` is the 3rd path part, `<short name>` is the text after the first `___` in the filename stem (or the whole stem if `___` is absent), `<prefix>` is the lowercased short name without its trailing number, and `<number>` is the trailing integer.
- **Leaf map structure & coverage:**
  - `leaf-map.json` keys are lowercase short names (e.g. `"rs_early.b 7557"`); values are lists like `["Potato___Early_blight:::115.0"]` (`<map class>:::<leaf number>`).
  - Lowercasing our short names matches **40,490** photos directly.
  - **621** photos (all in `Apple___Black_rot`, prefix `JR_FrgE.S`) match a key whose map class is `"Apple_Frogeye Spot"`.
  - **13,194** photos have no key in `leaf-map.json`.
  - **8 classes with zero verified leaf groups (7,887 photos total):**
    1. Corn Cercospora (`Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot`)
    2. Corn Common rust (`Corn_(maize)___Common_rust_`)
    3. Corn Northern Leaf Blight (`Corn_(maize)___Northern_Leaf_Blight`)
    4. Corn healthy (`Corn_(maize)___healthy`)
    5. Grape healthy (`Grape___healthy`)
    6. Squash Powdery mildew (`Squash___Powdery_mildew`)
    7. Tomato Target Spot (`Tomato___Target_Spot`)
    8. Tomato mosaic virus (`Tomato___Tomato_mosaic_virus`)
- **Leaf number structure (measured on matched photos):**
  - Leaves appear as blocks of neighbouring file numbers: median 4 photos per leaf, median number span 3, 90th percentile span 9.
  - Only 6 of 7,776 matched leaves interleave with another leaf.
- **Authors' split leakage:** The authors' own train/test split (`color_train.txt` vs `color_test.txt`) shares 2 matched leaves between train and test.
- **Proxy parameter sweep (measured on Kaggle, 3 Dec 2026, 20-seed average leakage on matched photos):**
  - `(gap=20, max_block=60)`: **4.65%** matched-photo leakage.
  - Leakage is driven by `max_block`, not `gap` (`gap >= 20` behaves the same):
    - `(gap=20, max_block=120)`: **2.69%**
    - `(gap=20, max_block=250)`: **1.9627%** measured on full `splits_v2` run (`est_leaked_pct_all = 0.4769%`, about **259** photos)
    - `(gap=20, no cap)`: **0.83%**, but creates huge blocks of up to 2,151–2,619 photos that cannot be split cleanly across train/val/test.
- **Group counts observed with `(gap=20, max_block=250)`:**
  - `Grape___healthy` and `Tomato___Tomato_mosaic_virus` had only **2 groups** each (all photos placed in `train`, no `val`/`test`).
  - `Corn___Common_rust_` had **5** groups; `Tomato___Target_Spot` had **8** groups.

## Splitting decisions

1. **Class alias (`Apple_Frogeye Spot` -> `Apple___Black_rot`):**
   - *Assumption:* Frogeye spot is the leaf-spot form of apple black rot. Applying this alias connects all 621 `JR_FrgE.S` photos to their verified leaf IDs rather than falling back to proxy grouping.
2. **Proxy groups (`gap=20`, `max_block=250`) and per-class block cap override (`100`):**
   - Unmatched photos are sorted by `(class, prefix, number)` and cut into proxy blocks using `gap=20` and `--proxy-max 250` by default.
   - `CLASS_MAX_BLOCK_OVERRIDE = {"Grape___healthy": 100, "Tomato___Tomato_mosaic_virus": 100}` lowers the cap to `100` for those two classes so they get enough groups to be split across `train`/`val`/`test` instead of collapsing into 2 train-only groups (`NOT EVALUABLE`).
3. **Two-part leakage estimate and guardrail (`headline <= 0.5%`):**
   - **Why the two override classes are reported separately:** Under `max_block=100`, the matched-photo leakage rate is higher than under `max_block=250`. We report both:
     - `est_leaked_headline = rate_default * (proxy photos not in override classes)`
     - `est_leaked_override = rate_override * (proxy photos in override classes)`
     - `est_leaked_all_in = est_leaked_headline + est_leaked_override`
   - The script stops with an error if `est_leaked_headline_pct > 0.5%`, and prints a warning (not an error) if `est_leaked_all_in_pct > 0.5%`.
   - **Correction to my earlier headroom mistake (found on 3 Dec 2026):** With `est_leaked_pct_all = 0.4769%` (~259 photos) and a 0.5% ceiling (~271.5 photos out of 54,305), I initially estimated about 25 extra leaked photos from regrouping, whereas the real headroom under 0.5% was only about **12 photos**.
4. **`class_confidence` column (`low` vs `normal`) and `< 3`-group fallback:**
   - Every row in `splits_v2.csv` carries `class_confidence`: `"low"` if the class has fewer than **10 groups** after regrouping (e.g., `Corn___Common_rust_` with 5 groups, `Tomato___Target_Spot` with 8 groups), else `"normal"`.
   - Any class that still has fewer than 3 groups is placed entirely in `train` and marked `"NOT EVALUABLE"`.
5. **Our own 70/15/15 split instead of the authors' split:**
   - The authors' split has no validation split and shares at least 2 matched leaves between train and test. We build a greedy per-class 70/15/15 (`train`/`val`/`test`) split keeping whole groups together, and keep `official_split` only as an informational column.

## Honest limitations

- **Leakage is an ESTIMATE:** The leakage figures (`rate_default`, `rate_override`, `est_leaked_headline`, `est_leaked_all_in`) are **estimates measured on matched photos** and **assumed to transfer** to the 13,194 proxy-grouped photos, which have no ground-truth leaf map.
- **8 classes with zero verified leaf groups (7,887 photos):** Those classes rely 100% on proxy grouping and are listed explicitly in `manifests/splits_v2_meta.json`.
- **Verified-only reporting:** Verified-only evaluation (`group_type == "leafmap"`) will be reported separately in Stage 5 alongside overall metrics.
- **Lab conditions only:** PlantVillage consists of controlled laboratory photographs on plain backgrounds, which do not represent real-world field lighting, clutter, or backgrounds.

## Final split v2 (measured 3 Dec 2026)

- **Settings:** `gap=20`, `max_block=250`, with per-class override `max_block=100` for `Grape___healthy` and `Tomato___Tomato_mosaic_virus`, `seed=42`.
- **Split sizes (54,305 total):** `37,882` train / `8,190` val / `8,233` test.
- **Group types:** `41,111` `leafmap` photos and `13,194` `proxy` photos.
- **Estimated leakage (20 seeds):** `0.4481%` headline (~243.3 photos) and `0.4920%` all-in (~267.2 photos). This is an **ESTIMATE** measured on matched photos and assumed to transfer to the proxy-grouped families.
- **8 classes with no verified leaf group (`zero_leafmap_classes`):** `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot`, `Corn_(maize)___Common_rust_`, `Corn_(maize)___Northern_Leaf_Blight`, `Corn_(maize)___healthy`, `Grape___healthy`, `Squash___Powdery_mildew`, `Tomato___Target_Spot`, `Tomato___Tomato_mosaic_virus`.
- **4 low-confidence classes (`< 10` groups):** `Corn_(maize)___Common_rust_`, `Grape___healthy`, `Tomato___Target_Spot`, `Tomato___Tomato_mosaic_virus`.
- **Unnumbered proxy photos:** `1,122` proxy photos have no trailing number and each becomes its own singleton group; `568` of those are in `Corn_(maize)___healthy` (**48.9%** of that class), so for those unnumbered photos the split is effectively by photo rather than by leaf.

## Stage 2: image audit and baselines (measured 3 Dec 2026)

- **Image readability, dimensions, modes, and MD5 duplicates:** `54,305` of `54,305` images are readable (`0` unreadable); all are `256x256`; colour modes are `RGB` (`54,304`) and `RGBA` (`1`), so every pipeline must convert images to `RGB`. There are `54,284` distinct MD5 hashes; `21` MD5s appear more than once; `1` MD5 group spans splits; `0` MD5 groups have conflicting labels.
- **Near-duplicate check (`64-bit dhash`, nearest `TRAIN` photo):**
  - `val` (`8,190` photos): `1` (`0.01%`) at distance `<= 0`, `2` (`0.02%`) at `<= 2`, `20` (`0.24%`) at `<= 4`.
  - `test` (`8,233` photos): `1` (`0.01%`) at distance `<= 0`, `1` (`0.01%`) at `<= 2`, `34` (`0.41%`) at `<= 4`.
  - `54` photos total (`20` val + `34` test) are flagged in `reports/stage2/near_dup_flagged.csv`.
  - The four low-confidence classes had `0` flagged photos.
  - Unnumbered photos at distance `<= 4`: `val` `1/173`, `test` `4/178`.
- **Limits:** `dhash` finds near-identical copies, not other photos of the same leaf from a different angle, so this is a floor for leakage, not proof of zero; the flagged pairs were not inspected visually.
- **Baselines on VALIDATION only (`seed=42`):**
  - Majority class: accuracy `0.1004`, macro-F1 `0.0048`.
  - Logistic regression (54 colour features): accuracy `0.6536`, macro-F1 `0.5569`.
  - Random forest (54 colour features): accuracy `0.7582`, macro-F1 `0.6510`.
  - The deep model must clearly beat accuracy `75.8%` and macro-F1 `0.651`.
- **Hypothesis (not proven):** Colour statistics alone reach `76%`, which suggests the classes differ in capture conditions (lighting/background/camera). Stage 6 will test this.
- **Decision:** Keep the split; in Stage 5 report test results on all photos and also without the `34` flagged test photos; macro-F1 is the main metric; convert images to `RGB`.


