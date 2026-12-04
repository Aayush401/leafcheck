# LeafCheck: plant leaf disease classifier (14 crops, 38 classes)

[![CI](https://github.com/Aayush401/leafcheck/actions/workflows/ci.yml/badge.svg)](https://github.com/Aayush401/leafcheck/actions/workflows/ci.yml)

**Live Demo:** https://leafcheck-rd1q.onrender.com/ *(Hosted on Render's free tier, which sleeps after 15 minutes of inactivity; the first page load after sleeping can take about a minute.)*

LeafCheck classifies leaf photos across 14 crops and 38 PlantVillage classes using a quantized-free `6.17 MB` `MobileNetV3-Small` ONNX model served with FastAPI and Gradio (no PyTorch at runtime).
Trained on lab photos (`PlantVillage`) plus internet photos (`PlantDoc`), it reaches `0.9772` accuracy on held-out `PlantVillage` photos and `0.5901` on `PlantDoc` field-style test photos (`n=222`).
Splits are grouped at the leaf and near-duplicate cluster level so photos of the same leaf never leak across train, validation, and test sets.
It runs completely inside `512 MB` RAM under `0.1` emulated CPU with strict upload validation, non-blocking concurrency limits, and no image storage.
It is an educational portfolio demo—**not** a non-leaf detector, closed to the 14 supported crops, and **not** a substitute for agricultural extension or expert diagnosis.

## Results

*(Reported per data source; never pooled into a single headline.)*

### Held-out Test Performance (`v2` vs `v1`)

| Model | Data Source | n | Accuracy (95% CI) | Macro-F1 (95% CI) |
| --- | --- | --- | --- | --- |
| **v2 (`MobileNetV3-Small`, 2.55M params, 6.17 MB ONNX)** | Lab photos (`PlantVillage` test) | 8,233 | `0.9772` (`0.9547–0.9910`) | `0.9734` (`0.9555–0.9884`) |
| **v2 (`MobileNetV3-Small`, 2.55M params, 6.17 MB ONNX)** | Field-style internet photos (`PlantDoc` test) | 222 | `0.5901` (`0.5270–0.6578`) | `0.5759` (`0.5009–0.6299`) |
| **v1 (`MobileNetV3-Small`, PlantVillage only)** | Lab photos (`PlantVillage` test) | 8,233 | `0.9879` (`0.9715–0.9972`) | `0.9840` (`0.8886–0.9959`) |
| **v1 (`MobileNetV3-Small`, PlantVillage only)** | Field-style internet photos (`PlantDoc` test) | 222 | `0.2162` (`0.1577–0.2703`) | — |

> `59%` (`0.5901`) accuracy on field-style photos is limited, and the per-class `PlantDoc` test sets contain only `3–10` images per class.

### Validation Baselines & Model Comparison (`v1` recipe, ONE seed)

*(Differences within `0.0005` validation macro-F1 are not meaningful.)*

| Model / Baseline | Val Accuracy | Val Macro-F1 | ONNX Size | 1-Thread Xeon Latency | Peak RAM |
| --- | --- | --- | --- | --- | --- |
| Majority class baseline | `0.1004` | — | — | — | — |
| Random forest (colour statistics) | `0.7582` | `0.6510` | — | — | — |
| `EfficientNet-B0` | `0.9962` | `0.9939` | `15.9 MB` | `17.2 ms` | `132 MB` |
| `MobileNetV3-Large` | `0.9966` | `0.9942` | `16.5 MB` | `8.1 ms` | `126 MB` |
| `MobileNetV3-Small` (`v1`) | `0.9963` | `0.9944` | `6.2 MB` | `2.8 ms` | `95 MB` |

### Robustness (`v2`, validation subset)

| Condition | Accuracy (`v2`) | Notes |
| --- | --- | --- |
| `clean` | `0.9750` | Unperturbed validation subset |
| `grayscale` | `0.9032` | `v1` scored `0.3389` |
| `noise` | `0.8489` | — |
| `blur` | `0.9679` | — |
| `rotate 90` | `0.9622` | — |

### Serving Benchmark (Docker on GitHub Runner, `--cpus 0.1 --memory 512m`)

Measured across `11` requests; this configuration is an **emulation** of Render's free plan on shared cloud hardware rather than Render hardware itself:

- **Startup to `/health` 200:** `32.1 s`
- **`/predict` wall latency:** median `0.100 s` (`p95 0.148 s`)
- **Peak container memory:** about `155 MiB` (image size `813 MB`, zero OOM)

## Data and Licenses

- **PlantVillage:** **CC BY-SA 3.0** (`Hughes & Salathe 2015`, `Mohanty, Hughes & Salathe 2016`).
- **PlantDoc:** **CC BY 4.0** as stated by the authors (`Singh et al. 2020`); underlying copyright of scraped internet images was not independently verified.
- **Rejected candidates:** `PlantSeg` and `PlantWild` (**CC BY-NC-ND** — non-commercial, no derivatives), `LeafNet` (unverified license), and `Plant Leaves` (no downloadable files returned by its API).
- **Model & Code Licenses:** Trained model weights are released under **CC BY-SA 3.0** (matching PlantVillage share-alike); source code is **MIT**. *This summary is informational, not legal advice.* See [docs/DATA_LICENSE.md](docs/DATA_LICENSE.md).

## How the Split Was Built

- **PlantVillage leaf grouping:** `41,111` photos grouped by verified `leaf_id` maps plus `13,194` photos grouped using estimated proxy blocks, split `37,882` train / `8,190` val / `8,233` test with `seed 42`.
- **Leakage & duplicate checks:** Estimated split leakage on `PlantVillage` is `0.448%` (headline) and `0.492%` (all-in) — explicitly an **estimate**. Near-duplicate `dhash` audit (Hamming distance `<= 4`) flagged `0.24%` in validation and `0.41%` in test.
- **PlantDoc grouping:** Clustered by single-linkage near-duplicate hashing (`<= 6`), excluding `14` test images with near-duplicates in train.

## What Went Wrong and How It Was Handled

1. **Invalid initial size & memory readings fixed:** Early ONNX exports stored weights externally (`.onnx.data`), under-reporting model size, and parent-process `ru_maxrss` distorted memory readings; both were fixed to produce a single self-contained ONNX file measured in isolated subprocesses.
2. **Degenerate threshold rules:** Rule 1 for `v1` chose a degenerate `0.30` threshold, and Rule 2 later found no threshold meeting `<= 30%` synthetic OOD acceptance for `v2`; `v2` uses `0.65` solely as a mild `"Not sure"` filter alongside input contrast checks.
3. **Documented deployment deviation (`v2` over `v1`):** The pre-registered `v2` rule chose `v1` because `v2` missed the `PlantVillage` validation floor, **but `v2` was deployed anyway** as a documented deviation because `v1` scored only `12.9%` (`0.1286`) accuracy on `PlantDoc` validation. See [docs/V2_PROTOCOL.md](docs/V2_PROTOCOL.md).

## Limitations

- Trained on lab and internet-scraped photos; **no real-farm photos were tested**.
- **Closed set of 14 crops (38 classes):** Apple, Blueberry, Cherry, Corn (maize), Grape, Orange, Peach, Pepper (bell), Potato, Raspberry, Soybean, Squash, Strawberry, and Tomato. Any other plant species receives an arbitrary wrong answer.
- **Confidence is not a non-leaf detector:** Even at threshold `0.65`, synthetic non-leaf images were accepted as confident predictions (solid colours `92.5%`, gradients `93.5%` at `0.65`).
- **Known confusion:** `Corn Northern Leaf Blight` is frequently predicted as `Corn Gray leaf spot` (`85` of `254` `PlantVillage` test photos).
- Evaluated with a **single random seed** (`42`); not a substitute for an agronomist or plant pathologist. See [docs/KNOWN_CASES.md](docs/KNOWN_CASES.md) and [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

## Run It

### Local (Windows PowerShell)

```powershell
cd C:\dev\leafcheck
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e . --no-deps
uvicorn --factory leafcheck.api:create_app --port 8000
```

### Docker (`v2` model only)

```bash
docker build -t leafcheck:local .
docker run --rm -p 8000:8000 leafcheck:local
```

### API Endpoints

- `GET /` — Gradio web interface
- `GET /docs` — OpenAPI / Swagger UI
- `GET /health` — Readiness JSON (`status`, `model_version`, `threshold`, `classes`, `crops`)
- `POST /predict` — Multipart image prediction (`file` field):

```powershell
curl.exe -F "file=@leaf.jpg" http://127.0.0.1:8000/predict
```

## Reproduce

- Training and ONNX/test evaluations ran on Kaggle (no dataset images are committed to this repository); dataset commit SHA: `9e97599868962bd0079b8db4b7f1efa9185fa1e7`.
- **Protocols & notes:** [docs/](docs/) (`DATA_LICENSE.md`, `EVAL_PROTOCOL.md`, `EVAL_PROTOCOL_V2.md`, `V2_PROTOCOL.md`, `ROBUSTNESS_PROTOCOL.md`, `MODEL_CARD.md`, `API.md`, `DOCKER.md`, `CI.md`)
- **Split manifests:** [manifests/](manifests/) (`splits_v2.csv`, `splits_v3.csv`, metadata JSONs)
- **Saved reports:** [reports/](reports/) (`stage2/`–`stage6/`, `stage5_v2/`, `v2/`)
- **Pipeline & evaluation scripts:** [scripts/](scripts/) (`prepare_images.py`, `make_splits.py`, `prepare_plantdoc.py`, `make_manifest_v3.py`, `train.py`, `bench_onnx.py`, `eval_test.py`, `robustness.py`, `choose_app_threshold.py`, `docker_bench.py`)

## Repository Layout

```text
leafcheck/
├── .github/workflows/ci.yml   # Lint, unit tests, and 0.1/1 CPU Docker benchmarks
├── docs/                      # Protocols, model card, API/Docker/CI guides
├── manifests/                 # Grouped split manifests (v2, v3) and CC BY-SA 3.0 notice
├── models/                    # Runtime v2 ONNX, v1 fallback, labels.json, app configs
├── reports/                   # Stage 2-6 and v2 validation/test/robustness outputs
├── scripts/                   # Data prep, Kaggle training, evaluation, Docker bench CLI
├── src/leafcheck/             # Inference, validation, FastAPI, Gradio UI, metrics utils
├── tests/                     # Fast unit & integration suite (no PyTorch or Docker needed)
├── Dockerfile                 # Non-root python:3.11-slim production image
├── pyproject.toml             # Packaging metadata, ruff, and pytest configuration
└── requirements*.txt          # Pinned runtime & dev dependencies
```

## Future Work

- Expand crop coverage only using datasets with a verified permissive license.
- Train and evaluate across multiple random seeds.
- Add a dedicated out-of-distribution / non-leaf detector ahead of the classifier.
- Collect and evaluate held-out real-farm field photographs.

## Citations

- Hughes, D. P., & Salathe, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics.* (`arXiv:1511.08060`)
- Mohanty, S. P., Hughes, D. P., & Salathe, M. (2016). *Using deep learning for image-based plant disease detection.* *Frontiers in Plant Science*.
- Singh, D., Jain, N., Jain, P., Kayal, P., Kumawat, S., & Batra, N. (2020). *PlantDoc: A dataset for visual plant disease detection.* *CoDS-COMAD 2020*.
- Howard, A., Sandler, M., Chu, G., Chen, L.-C., Chen, B., Tan, M., Wang, W., Zhu, Y., Pang, R., Vasudevan, V., Le, Q. V., & Adam, H. (2019). *Searching for MobileNetV3.* *ICCV 2019*.
