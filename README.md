# LeafCheck

Plant-disease image classifier (38 PlantVillage classes, MobileNetV3-Small ONNX, no PyTorch at runtime).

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

See [docs/API.md](docs/API.md) and [docs/UI.md](docs/UI.md) for environment flags and examples.

## Data

- **PlantVillage (v1):** Hughes & Salathé 2015 / Mohanty et al. 2016 — CC BY-SA 3.0 (38 classes, 14 crops; lab photos).
- **PlantDoc (v2 candidate):** Singh et al., CoDS-COMAD 2020 (`github.com/pratikkayal/PlantDoc-Dataset`) — CC BY 4.0 (2,598 internet-scraped images, 13 species, 27 classes).
- **Plant Leaves (v2 candidate):** Chouhan, Kaul, Singh, Jain, Mendeley Data 2019 (`doi 10.17632/hb74ynkjcn.1`) — CC BY 4.0 (12 species, healthy vs diseased, closed environment).
- *(Rejected for v2: PlantSeg and PlantWild under CC BY-NC-ND 4.0; LeafNet with no stated license.)*
- **Combined weights:** CC BY-SA 3.0 with attribution to all three sources. See [docs/DATA_LICENSE.md](docs/DATA_LICENSE.md) for details (information only, not legal advice).
