# LeafCheck FastAPI Service (`src/leafcheck/api.py`)

## Running Locally

Start the server using the app factory (model loads once at startup, never at import time):

```powershell
.\.venv\Scripts\Activate.ps1
uvicorn --factory leafcheck.api:create_app --port 8000
```

## Environment Settings

| Variable | Default | Purpose |
| --- | --- | --- |
| `LEAFCHECK_CONFIG` | `models/app_config.json` | Path to model config JSON |
| `LEAFCHECK_THREADS` | `1` | ONNXRuntime intra-op threads |
| `LEAFCHECK_MAX_UPLOAD_MB` | `5` | Max upload size in MB (streams up to limit) |
| `LEAFCHECK_MAX_CONCURRENCY` | `2` | Max simultaneous `/predict` inferences |
| `LEAFCHECK_MIN_SIDE` | `64` | Minimum image width and height (px) |
| `LEAFCHECK_MIN_STD` | `8.0` | Minimum grayscale pixel std (blocks blank/uniform images) |
| `LEAFCHECK_ENABLE_UI` | `1` | Mount Gradio UI at `/` (`0` runs API routes only) |

## Endpoints

### `GET /health`

Returns service and model readiness:

```json
{
  "status": "ok",
  "model_version": "mnv3s-v2-s42",
  "threshold": 0.65,
  "classes": 38,
  "crops": [
    "Apple",
    "Blueberry",
    "Cherry",
    "Corn (maize)",
    "Grape",
    "Orange",
    "Peach",
    "Pepper (bell)",
    "Potato",
    "Raspberry",
    "Soybean",
    "Squash",
    "Strawberry",
    "Tomato"
  ]
}
```

### `POST /predict`

Accepts a multipart form upload under field `file`. Does **not** trust the MIME `Content-Type`; decodes bytes directly with Pillow (`Image.MAX_IMAGE_PIXELS = 50_000_000`) and logs only HTTP status, coarse size class, and latency (never image bytes or filenames).

#### PowerShell Example (`curl.exe`)

```powershell
curl.exe -F "file=@C:\path\to\image.jpg" http://127.0.0.1:8000/predict
```

#### Example JSON Response (`200 OK`)

```json
{
  "model_version": "mnv3s-v2-s42",
  "top1": {
    "label": "Tomato___Late_blight",
    "crop": "Tomato",
    "disease": "Late blight",
    "display": "Tomato: Late blight",
    "probability": 0.892341
  },
  "uncertain": false,
  "threshold": 0.65,
  "top_k": [
    {
      "label": "Tomato___Late_blight",
      "crop": "Tomato",
      "disease": "Late blight",
      "display": "Tomato: Late blight",
      "probability": 0.892341
    },
    {
      "label": "Tomato___Early_blight",
      "crop": "Tomato",
      "disease": "Early blight",
      "display": "Tomato: Early blight",
      "probability": 0.041215
    },
    {
      "label": "Potato___Late_blight",
      "crop": "Potato",
      "disease": "Late blight",
      "display": "Potato: Late blight",
      "probability": 0.019804
    }
  ],
  "latency_ms": 9.42,
  "notes": [
    "Trained on lab photos (PlantVillage); not validated on field photos. Confidence is not a leaf detector."
  ]
}
```

## Status Codes & Error Format

All errors return JSON `{"error": "<code>", "detail": "<message>"}`:

- `200 OK`: Valid prediction returned.
- `400 Bad Request`: Empty upload or bytes not decodable as an image (`invalid_image`).
- `413 Content Too Large`: Upload exceeds `LEAFCHECK_MAX_UPLOAD_MB` or triggers `DecompressionBombError` (`> 50,000,000` pixels).
- `422 Unprocessable Content`: Missing `file` field (`validation_error`, standard FastAPI behaviour), image width or height `< LEAFCHECK_MIN_SIDE` (`image_too_small`), or grayscale standard deviation `< LEAFCHECK_MIN_STD` (`blank_or_uniform_image`).
- `503 Service Unavailable`: More than `LEAFCHECK_MAX_CONCURRENCY` requests in flight (includes `Retry-After: 2` header).

## Honest Limits of Input Checks

- The dimension (`>= 64 px`), pixel-cap (`<= 50M` pixels), and grayscale standard deviation (`>= 8.0`) checks are simple **heuristics**.
- They block blank, uniform, tiny, corrupt, and oversized uploads, **but they do NOT detect whether a photo actually contains a plant leaf**. Non-leaf photos with visual texture can still receive a high confidence score.
