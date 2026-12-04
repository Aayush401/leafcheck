# LeafCheck

[![CI](https://github.com/Aayush401/leafcheck/actions/workflows/ci.yml/badge.svg)](https://github.com/Aayush401/leafcheck/actions/workflows/ci.yml)

Plant-disease image classifier (38 PlantVillage classes, MobileNetV3-Small ONNX, no PyTorch at runtime). Default deployment runs **v2** (`models/leafcheck_v2_mnv3s_s42.onnx`, `mnv3s-v2-s42`, threshold `0.65`) as a documented deviation from the pre-registered v2 rule (`docs/V2_PROTOCOL.md`), with **v1** kept as fallback (`models/app_config_v1.json`).

Supported crops (14): Apple, Blueberry, Cherry, Corn (maize), Grape, Orange, Peach, Pepper (bell), Potato, Raspberry, Soybean, Squash, Strawberry, Tomato. Other plants are not supported and any answer for them is meaningless.

## How to run

```powershell
cd C:\dev\leafcheck
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e . --no-deps
uvicorn --factory leafcheck.api:create_app --port 8000
```

- **Web UI:** http://127.0.0.1:8000/
- **API Docs:** http://127.0.0.1:8000/docs
- **Health Check:** http://127.0.0.1:8000/health
- **Predict Endpoint:** `POST http://127.0.0.1:8000/predict` (multipart field `file`)

Or run in Docker (v2 model only, non-root `python:3.11-slim`):

```bash
docker build -t leafcheck:local .
docker run --rm -p 8000:8000 leafcheck:local
```

See [docs/API.md](docs/API.md), [docs/UI.md](docs/UI.md), and [docs/DOCKER.md](docs/DOCKER.md) for environment flags, benchmarks, and examples.

## Data

- **PlantVillage (v1 + v2):** Hughes & Salathé 2015 / Mohanty et al. 2016 — CC BY-SA 3.0 (`54,305` rows across 38 classes, 14 crops; lab photos).
- **PlantDoc (used in v2):** Singh et al., CoDS-COMAD 2020 (`github.com/pratikkayal/PlantDoc-Dataset`) — CC BY 4.0 (`2,578` internet-scraped images mapped to 28 of the 38 classes; `14` test near-duplicates excluded).
- **Plant Leaves (not used):** Chouhan, Kaul, Singh, Jain, Mendeley Data 2019 (`doi 10.17632/hb74ynkjcn.1`) — CC BY 4.0 checked, not used because its API returned 0 files.
- *(Rejected for v2: PlantSeg and PlantWild under CC BY-NC-ND 4.0; LeafNet with no stated license.)*
- **Combined weights:** CC BY-SA 3.0 with attribution to PlantVillage and PlantDoc. See [docs/DATA_LICENSE.md](docs/DATA_LICENSE.md) (information only, not legal advice).

## Evaluation Results & Honest Limits

- **v2 test performance (per source):**
  - **Lab photos (PlantVillage test, `n=8,233`):** accuracy `0.9772` (95% group-bootstrap CI `0.9547–0.9910`), macro-F1 `0.9734` (versus v1 `0.9879` / `0.9840`).
  - **Field-style internet photos (PlantDoc test, `n=222`, `27` classes):** accuracy `0.5901` (95% group-bootstrap CI `0.5270–0.6578`), macro-F1 `0.5759` (versus v1 `0.2162` / `0.1924`).
- **Honest limits:**
  - PlantDoc test is tiny (`222` images total, `3–10` per class), so per-class numbers are noisy and confidence intervals are wide; field-style accuracy (`59.0%`) is limited.
  - Internet-scraped PlantDoc photos have unverified underlying copyright (the CC BY 4.0 license claim comes from the PlantDoc authors).
  - Any field-style performance claim is strictly limited to what was measured here; `14` PlantDoc test photos were excluded for near-duplication against train.
  - `28` PlantDoc folders map onto the same `38` PlantVillage classes (no new crop species added).
  - Confidence threshold (`0.65`) is only a mild `"Not sure"` filter and **not** a non-leaf detector. See [docs/EVAL_PROTOCOL_V2.md](docs/EVAL_PROTOCOL_V2.md) and [docs/ROBUSTNESS_PROTOCOL.md](docs/ROBUSTNESS_PROTOCOL.md).

## CI

GitHub Actions (`.github/workflows/ci.yml`) runs on every push and pull request targeting `main`:

1. **`test`:** Lints with `ruff check .` and runs `pytest -q` on Python `3.11`.
2. **`docker`:** Builds `leafcheck:local`, benchmarks startup, memory, and latency under `0.1 CPU / 512m` and `1 CPU / 512m` (`scripts/docker_bench.py`), appends results to the run summary, and uploads `docker-bench`.

See [docs/CI.md](docs/CI.md) for how to read the workflow run page and download artifacts.
