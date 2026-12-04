# LeafCheck

Plant-disease image classifier (38 PlantVillage classes, MobileNetV3-Small ONNX, no PyTorch at runtime).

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
