# Known Cases & Informal Field Observations

## 4 Dec 2026 — Eggplant leaf with Cercospora leaf spot (informal single observation; no image stored)

- **Observed input:** Eggplant leaf showing Cercospora leaf spot symptoms (crop outside the 14 supported PlantVillage crops).
- **Model output:** Top-1 prediction `"Grape: Black rot"` at `47%` confidence, flagged `"Not sure"` because confidence was below threshold `0.70`.
- **Conclusion:** The model is closed-set: it can only name one of its 38 trained classes, and predictions for unsupported plants are meaningless even if they happen to pass or fall near the threshold.
