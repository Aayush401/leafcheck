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
  - **13,194** photos have no key in `leaf-map.json` (whole crop/disease families, including Squash powdery mildew, corn classes, Tomato Target Spot, and Tomato Yellow Leaf Curl Virus).
- **Leaf number structure (measured on matched photos):**
  - Leaves appear as blocks of neighbouring file numbers: median 4 photos per leaf, median number span 3, 90th percentile span 9.
  - Only 6 of 7,776 matched leaves interleave with another leaf.
- **Authors' split leakage:** The authors' own train/test split (`color_train.txt` vs `color_test.txt`) shares 2 matched leaves between train and test.
- **Proxy parameter sweep (measured on Kaggle, 3 Dec 2026, 20-seed average leakage on matched photos):**
  - `(gap=20, max_block=60)` (old default): **4.65%** matched-photo leakage.
  - Leakage is driven by `max_block`, not `gap` (`gap >= 20` behaves the same):
    - `(gap=20, max_block=120)`: **2.69%**
    - `(gap=20, max_block=250)`: **1.82%**
    - `(gap=20, no cap)`: **0.83%**, but creates huge blocks of up to 2,151–2,619 photos that cannot be split cleanly across train/val/test.

## Splitting decisions

1. **Class alias (`Apple_Frogeye Spot` -> `Apple___Black_rot`):**
   - *Assumption:* Frogeye spot is the leaf-spot form of apple black rot. Applying this alias connects all 621 `JR_FrgE.S` photos to their verified leaf IDs rather than falling back to proxy grouping.
2. **Proxy groups for unmatched photos (`gap=20`, `max_block=250`):**
   - For the 13,194 photos absent from `leaf-map.json`, we sort by `(class, prefix, number)` and start a new proxy group whenever the number gap from the previous photo is `> 20`, the block reaches `250` photos, or the class/prefix changes. Photos without a parsable trailing number each get their own singleton group.
   - `gap=20, max_block=250` balances low leakage (1.82% among matched photos) while keeping block sizes splittable across train/val/test.
3. **Whole-dataset leakage guardrail (`est_leaked_pct_all <= 0.5%`):**
   - **Why the old guardrail used the wrong denominator (my mistake, found on 3 Dec 2026):** The old check compared the matched-photo leakage rate directly against a 1.0% threshold, as if the proxy rule were used on all photos. In reality, the proxy rule is applied only to the ~24% of photos without a `leaf-map.json` entry (`num_proxy_photos`), while the remaining ~76% have verified leaf IDs with zero proxy leakage.
   - The right guardrail scales the 20-seed matched leakage rate by the proxy-grouped count and divides by all 54,305 photos:
     - `est_leaked_photos = (matched_leakage_rate) * num_proxy_photos`
     - `est_leaked_pct_all = 100 * est_leaked_photos / 54,305`
     - At `1.82%` matched rate on `13,194` proxy photos, `est_leaked_photos ≈ 240.1` (`est_leaked_pct_all ≈ 0.44% <= 0.5%`). The script stops if `est_leaked_pct_all > 0.5%`.
4. **Our own 70/15/15 split instead of the authors' split:**
   - The authors' split has no validation split and shares at least 2 matched leaves between train and test (plus unknown sharing in unmatched families). We build our own greedy per-class 70/15/15 (`train` / `val` / `test`) split across all 54,305 photos, keeping whole groups together and preserving `official_split` only as an informational column in `splits_v2.csv`. Classes with fewer than 3 groups are placed entirely in `train` and marked `NOT EVALUABLE`.

## Honest limitations

- **~24% proxy-grouped photos (`13,194 / 54,305`):** About a quarter of the dataset has only a proxy leaf group based on file-number proximity. The leakage estimate is measured on matched photos and **assumed to transfer** to the unmatched proxy families, which cannot be verified directly.
- **Classes with zero verified leaves:** Classes with zero `leafmap` photos rely entirely on proxy groups and are listed explicitly in `manifests/splits_v2_meta.json`.
- **Verified-only reporting:** Because proxy-grouped families carry an estimated (unverified) residual leakage risk, **verified-only evaluation (`group_type == "leafmap"`) will be reported separately in Stage 5** alongside overall metrics.
- **Lab conditions only:** PlantVillage consists of controlled laboratory photographs on plain backgrounds, which do not represent real-world field lighting, clutter, or backgrounds.
