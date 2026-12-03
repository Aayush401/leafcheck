# PlantVillage Dataset & Split Notes (v2)

## Measured facts (Kaggle, 3 Dec 2026)

- **Repository (`mohanty/PlantVillage`) files used:**
  - `splits/color_train.txt`: 43,596 lines
  - `splits/color_test.txt`: 10,709 lines
  - `leaf_grouping/leaf-map.json`: dictionary with 40,328 keys
  - **Total:** 54,305 colour images across 38 classes.
- **Path format:** `raw/color/<Class>/<uuid>___<Name> <number>.JPG` (for example, `raw/color/Raspberry___healthy/a37f34f7-...___Mary_HL 9155.JPG`), where `<Class>` is the 3rd path part, `<short name>` is the text after `___` in the filename stem, `<prefix>` is the lowercased short name without its trailing number, and `<number>` is the trailing integer.
- **Leaf map structure & coverage:**
  - `leaf-map.json` keys are lowercase short names (e.g. `"rs_early.b 7557"`); values are lists like `["Potato___Early_blight:::115.0"]` (`<map class>:::<leaf number>`).
  - Lowercasing our short names matches **40,490** photos directly.
  - **621** photos (all in `Apple___Black_rot`, prefix `JR_FrgE.S`) match a key whose map class is `"Apple_Frogeye Spot"`.
  - **13,194** photos have no key in `leaf-map.json` (whole crop/disease families, including Squash powdery mildew, corn classes, Tomato Target Spot, and Tomato Yellow Leaf Curl Virus).
- **Leaf number structure (measured on matched photos):**
  - Leaves appear as blocks of neighbouring file numbers: median 4 photos per leaf, median number span 3, 90th percentile span 9.
  - Only 6 of 7,776 matched leaves interleave with another leaf.
- **Authors' split leakage:** The authors' own train/test split (`color_train.txt` vs `color_test.txt`) shares 2 matched leaves between train and test.

## Splitting decisions

1. **Class alias (`Apple_Frogeye Spot` -> `Apple___Black_rot`):**
   - *Assumption:* Frogeye spot is the leaf-spot form of apple black rot. Applying this alias connects all 621 `JR_FrgE.S` photos to their verified leaf IDs rather than falling back to proxy grouping.
2. **Proxy groups for unmatched photos (`gap=10`, `max_block=60`):**
   - For the 13,194 photos absent from `leaf-map.json`, we sort by `(class, prefix, number)` and start a new proxy group whenever the number gap from the previous photo is `> 10` (just above the 90th-percentile leaf span of 9), the block reaches `60` photos, or the class/prefix changes. Photos without a parsable trailing number each get their own singleton group.
   - We validate this proxy rule on the matched photos across 20 seeds (`estimate_proxy_leakage`) and abort if estimated leaf leakage exceeds 1.0%.
3. **Our own 70/15/15 split instead of the authors' split:**
   - The authors' split has no validation split and shares at least 2 matched leaves between train and test (plus unknown sharing in unmatched families). We build our own greedy per-class 70/15/15 (`train` / `val` / `test`) split across all 54,305 photos, keeping whole groups together and preserving `official_split` only as an informational column in `splits_v2.csv`.

## Honest limitations

- **~24% proxy-grouped photos (`13,194 / 54,305`):** About a quarter of the dataset has only a proxy leaf group based on file-number proximity. That rule was calibrated on the matched photos, so its true leaf accuracy cannot be verified directly for the unmatched crop/disease families.
- **Classes with zero verified leaves:** Classes with zero `leafmap` photos rely entirely on proxy groups and are listed explicitly in `manifests/splits_v2_meta.json`.
- **Lab conditions only:** PlantVillage consists of controlled laboratory photographs on plain backgrounds, which do not represent real-world field lighting, clutter, or backgrounds.
