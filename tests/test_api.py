"""FastAPI service integration tests using TestClient and generated images."""

from __future__ import annotations

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from leafcheck.api import STANDARD_NOTES, create_app
from leafcheck.inference import Classifier


@pytest.fixture(scope="module")
def shared_classifier() -> Classifier:
    """Load the ONNX classifier once for all API tests."""
    return Classifier.from_config("models/app_config.json")


@pytest.fixture(scope="module")
def client(shared_classifier: Classifier):
    """Create a module-scoped TestClient with lifespan initialized."""
    app = create_app(classifier=shared_classifier)
    with TestClient(app) as c:
        yield c


def _encode_image(mode: str = "RGB", size: tuple[int, int] = (256, 256), fmt: str = "PNG") -> bytes:
    """Generate a non-uniform synthetic image so std >= MIN_STD."""
    rng = np.random.default_rng(123)
    if mode == "RGBA":
        arr = rng.integers(30, 220, size=(size[1], size[0], 4), dtype=np.uint8)
        img = Image.fromarray(arr, mode="RGBA")
    else:
        arr = rng.integers(30, 220, size=(size[1], size[0], 3), dtype=np.uint8)
        img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_health_endpoint(client: TestClient) -> None:
    """GET /health returns ok status, model_version, threshold, 38 classes, and 14 crops."""
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_version"] == "mnv3s-v2-s42"
    assert body["threshold"] == pytest.approx(0.65)
    assert body["classes"] == 38
    assert isinstance(body["crops"], list)
    assert len(body["crops"]) == 14
    assert "Tomato" in body["crops"]
    assert "Pepper (bell)" in body["crops"]


@pytest.mark.parametrize(
    ("mode", "fmt", "filename"),
    [
        ("RGB", "JPEG", "leaf.jpg"),
        ("RGB", "PNG", "leaf.png"),
        ("RGBA", "PNG", "leaf_rgba.png"),
    ],
)
def test_predict_valid_images_and_schema(
    client: TestClient, mode: str, fmt: str, filename: str
) -> None:
    """Valid JPEG, PNG, and RGBA PNG images return valid predictions and sorted top_k."""
    raw = _encode_image(mode=mode, fmt=fmt)
    resp = client.post("/predict", files={"file": (filename, raw, "application/octet-stream")})
    assert resp.status_code == 200
    body = resp.json()

    assert body["model_version"] == "mnv3s-v2-s42"
    assert isinstance(body["uncertain"], bool)
    assert body["threshold"] == pytest.approx(0.65)
    assert isinstance(body["latency_ms"], float)
    assert body["notes"] == STANDARD_NOTES

    top_k = body["top_k"]
    assert len(top_k) == 3
    for item in top_k:
        assert set(item) == {"label", "crop", "disease", "display", "probability"}
    probs = [item["probability"] for item in top_k]
    assert probs == sorted(probs, reverse=True)
    assert body["top1"] == top_k[0]


def test_predict_determinism(client: TestClient) -> None:
    """Submitting the same image bytes twice produces identical top1 and top_k results."""
    raw = _encode_image(mode="RGB", fmt="PNG")
    r1 = client.post("/predict", files={"file": ("a.png", raw, "image/png")}).json()
    r2 = client.post("/predict", files={"file": ("b.png", raw, "image/png")}).json()
    assert r1["top1"] == r2["top1"]
    assert r1["top_k"] == r2["top_k"]
    assert r1["uncertain"] == r2["uncertain"]


def test_predict_413_over_size_limit(shared_classifier: Classifier) -> None:
    """Uploads exceeding LEAFCHECK_MAX_UPLOAD_MB return HTTP 413 JSON error."""
    tiny_app = create_app(
        classifier=shared_classifier,
        settings={"max_upload_mb": 0.001},
    )
    raw = _encode_image(mode="RGB", fmt="PNG")
    assert len(raw) > 1024
    with TestClient(tiny_app) as c:
        resp = c.post("/predict", files={"file": ("big.png", raw, "image/png")})
    assert resp.status_code == 413
    body = resp.json()
    assert set(body) == {"error", "detail"}


def test_predict_400_on_text_and_truncated_jpeg(client: TestClient) -> None:
    """Non-image text bytes and truncated JPEG bytes both return HTTP 400."""
    r_text = client.post("/predict", files={"file": ("bad.jpg", b"not an image", "image/jpeg")})
    assert r_text.status_code == 400
    assert set(r_text.json()) == {"error", "detail"}

    valid_jpg = _encode_image(mode="RGB", fmt="JPEG")
    truncated_jpg = valid_jpg[: len(valid_jpg) // 3]
    r_trunc = client.post(
        "/predict", files={"file": ("trunc.jpg", truncated_jpg, "image/jpeg")}
    )
    assert r_trunc.status_code == 400
    assert set(r_trunc.json()) == {"error", "detail"}


def test_predict_422_on_small_or_blank_images_and_missing_file(client: TestClient) -> None:
    """32x32 image, solid-colour image, and missing file field return HTTP 422."""
    small_bytes = _encode_image(mode="RGB", size=(32, 32), fmt="PNG")
    r_small = client.post("/predict", files={"file": ("small.png", small_bytes, "image/png")})
    assert r_small.status_code == 422
    assert r_small.json()["error"] == "image_too_small"

    solid_img = Image.new("RGB", (128, 128), color=(100, 140, 90))
    buf = io.BytesIO()
    solid_img.save(buf, format="PNG")
    r_solid = client.post(
        "/predict", files={"file": ("solid.png", buf.getvalue(), "image/png")}
    )
    assert r_solid.status_code == 422
    assert r_solid.json()["error"] == "blank_or_uniform_image"
    assert "blank or uniform" in r_solid.json()["detail"]

    r_missing = client.post("/predict")
    assert r_missing.status_code == 422
    assert set(r_missing.json()) == {"error", "detail"}


def test_predict_503_when_concurrency_exhausted(shared_classifier: Classifier) -> None:
    """When MAX_CONCURRENCY is exhausted, /predict returns 503 with Retry-After."""
    busy_app = create_app(
        classifier=shared_classifier,
        settings={"max_concurrency": 0},
    )
    raw = _encode_image(mode="RGB", fmt="PNG")
    with TestClient(busy_app) as c:
        resp = c.post("/predict", files={"file": ("leaf.png", raw, "image/png")})
    assert resp.status_code == 503
    assert "Retry-After" in resp.headers
    assert resp.json()["error"] == "server_busy"
