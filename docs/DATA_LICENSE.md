# Data License & Provenance

- **Dataset used:** PlantVillage (`"color"` configuration), from Hugging Face [`mohanty/PlantVillage`](https://huggingface.co/datasets/mohanty/PlantVillage)
- **License (checked 3 Dec 2026 on Hugging Face):** [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)
- **Original release (checked 3 Dec 2026):** Hughes & Salathé 2015 (`arXiv:1511.08060`, arXiv PDF `"manuscript_v2"`, page 7 of 13) — images are released under Creative Commons Attribution-ShareAlike 3.0 Unported (CC BY-SA 3.0), with the authors' clarification that algorithms trained on the data fall under the same license.
- **Other copy seen (not used):** The Mendeley / Digital Commons record (`https://data.mendeley.com/datasets/tywbtsjrjv/1`) shows CC0 1.0 and is a supplement to `doi: 10.1016/j.compeleceng.2019.04.011`. It is a re-publication, not the copy we use, so we do not rely on CC0.
- **Citations:**
  - Hughes, D. P., & Salathé, M. (2015). `arXiv:1511.08060`
  - Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). *Frontiers in Plant Science*, `doi: 10.3389/fpls.2016.01419`
- **Date checked:** 3 Dec 2026

## Our commitments

1. **Attribution:** Cite Hughes & Salathé 2015 and Mohanty, Hughes & Salathé 2016 (`doi: 10.3389/fpls.2016.01419`), link https://creativecommons.org/licenses/by-sa/3.0/, and state our changes (image resizing/normalisation and our own train/val/test split manifest).
2. **ShareAlike:** Files in `manifests/` are released under CC BY-SA 3.0. We do not redistribute the full image set. Any sample images shown in the app or README keep attribution and CC BY-SA 3.0.
3. **Model weights & code:** Trained model weights are released under CC BY-SA 3.0, following the dataset authors' clarification that trained algorithms fall under the same license. Source code stays under MIT.
4. **Disclaimer:** This is information, not legal advice; the maintainer is a student, not a lawyer.

## Known limitations

- **Lab photos with plain backgrounds:** Images were captured in controlled laboratory settings against uniform gray/black/white surfaces rather than natural foliage backgrounds.
- **Same leaf photographed several times:** Multiple photos of the same physical leaf exist in the dataset, so splitting randomly by image (instead of grouping by `leaf_id`) causes data leakage.
- **Not representative of field conditions:** Lighting, camera angles, occlusions, mixed symptoms, and outdoor clutter differ substantially from real-world agricultural photos.

## v2 data sources (checked 4 Dec 2026)

- **PlantDoc** (Singh et al., CoDS-COMAD 2020; `github.com/pratikkayal/PlantDoc-Dataset`): License CC BY 4.0 as stated in the authors' GitHub repository; internet-scraped images, 2,598 images, 13 species, 27 classes; images cropped from the same original photo may appear several times (leakage risk, will be grouped). The copyright of the underlying internet photos was not verified by me.
- **Plant Leaves** (Chouhan, Kaul, Singh, Jain, Mendeley Data 2019, `doi 10.17632/hb74ynkjcn.1`): Licence box on the Mendeley page, read by me on 4 Dec 2026: CC BY 4.0; 12 species, healthy vs diseased only; captured in a closed environment. **NOT used:** Mendeley API lists 0 files.
- **Rejected:** PlantSeg and PlantWild (CC BY-NC-ND 4.0: non-commercial, no derivatives); LeafNet (no license stated on its data portal; assembled from various studies).
- **Combined weights:** Released under CC BY-SA 3.0 (PlantVillage share-alike), with attribution to all three sources; this is information, not legal advice.
