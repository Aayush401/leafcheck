"""Gradio UI and mounted FastAPI route tests (fast, no browser required)."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from leafcheck.api import create_app
from leafcheck.inference import Classifier, Prediction, supported_crops_from_labels
from leafcheck.ui import APP_TITLE, build_demo


@pytest.fixture(scope="module")
def shared_classifier() -> Classifier:
    """Load the real ONNX classifier once for all UI tests."""
    return Classifier.from_config("models/app_config.json")


def _sample_pil_image(size: tuple[int, int] = (256, 256)) -> Image.Image:
    """Generate a non-uniform RGB PIL image passing contrast and size checks."""
    rng = np.random.default_rng(7)
    arr = rng.integers(30, 225, size=(size[1], size[0], 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _sample_png_bytes() -> bytes:
    """Encode a sample RGB PNG image into memory bytes."""
    import io

    buf = io.BytesIO()
    _sample_pil_image().save(buf, format="PNG")
    return buf.getvalue()


class _ThresholdOverrideClassifier:
    """Lightweight wrapper around real Classifier overriding only the uncertainty threshold."""

    def __init__(self, inner: Classifier, threshold: float) -> None:
        self._inner = inner
        self._threshold = threshold
        self.model_version = inner.model_version
        self.labels = inner.labels
        self.threshold = threshold

    def predict(self, image: Image.Image) -> Prediction:
        raw = self._inner.predict(image)
        return Prediction(
            top_k=raw.top_k,
            top1_label=raw.top1_label,
            top1_crop=raw.top1_crop,
            top1_disease=raw.top1_disease,
            confidence=raw.confidence,
            uncertain=(raw.confidence < self._threshold),
            threshold=self._threshold,
            model_version=raw.model_version,
        )


def test_ui_predict_valid_image_and_confident_status(shared_classifier: Classifier) -> None:
    """UI predict_fn returns top-3 readable labels and Likely status when above threshold."""
    confident_clf = _ThresholdOverrideClassifier(shared_classifier, threshold=0.0)
    demo = build_demo(classifier=confident_clf)  # type: ignore[arg-type]
    labels, status = demo.predict_fn(_sample_pil_image())

    assert isinstance(labels, dict)
    assert len(labels) == 3
    for name, prob in labels.items():
        assert isinstance(name, str) and "___" not in name
        assert 0.0 <= prob <= 1.0
    assert status.startswith("Likely: ")
    assert "%" in status


def test_ui_predict_uncertain_when_threshold_above_confidence(
    shared_classifier: Classifier,
) -> None:
    """UI predict_fn returns Not sure status when confidence is below threshold."""
    strict_clf = _ThresholdOverrideClassifier(shared_classifier, threshold=1.01)
    demo = build_demo(classifier=strict_clf)  # type: ignore[arg-type]
    labels, status = demo.predict_fn(_sample_pil_image())

    assert isinstance(labels, dict)
    assert len(labels) == 3
    assert status.startswith("Not sure (confidence below 1.01)")
    assert "Also check that your plant is in the supported list." in status


def test_supported_crops_built_from_labels_has_14_entries() -> None:
    """labels.json yields exactly 14 unique formatted crop names dynamically."""
    import json
    from pathlib import Path

    labels_raw = json.loads(Path("models/labels.json").read_text(encoding="utf-8"))
    crops = supported_crops_from_labels(labels_raw)
    assert len(crops) == 14
    assert crops == [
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
        "Tomato",
    ]


def test_ui_predict_blank_tiny_and_busy_messages(shared_classifier: Classifier) -> None:
    """Blank, tiny, missing, and busy states return friendly strings with no tracebacks."""
    demo = build_demo(classifier=shared_classifier)
    blank = Image.new("RGB", (128, 128), color=(120, 120, 120))
    labels_blank, status_blank = demo.predict_fn(blank)
    assert labels_blank is None
    assert "blank or uniform" in status_blank.lower()
    assert "traceback" not in status_blank.lower()

    tiny = _sample_pil_image(size=(32, 32))
    labels_tiny, status_tiny = demo.predict_fn(tiny)
    assert labels_tiny is None
    assert "32x32" in status_tiny

    labels_none, status_none = demo.predict_fn(None)
    assert labels_none is None
    assert "upload" in status_none.lower()

    busy_demo = build_demo(classifier=shared_classifier, settings={"max_concurrency": 0})
    labels_busy, status_busy = busy_demo.predict_fn(_sample_pil_image())
    assert labels_busy is None
    assert "busy" in status_busy.lower()


def test_mounted_ui_and_api_routes_work_together(shared_classifier: Classifier) -> None:
    """GET / serves Gradio title while /health, /predict, and /docs keep working."""
    app = create_app(classifier=shared_classifier, settings={"enable_ui": True})
    with TestClient(app) as client:
        r_root = client.get("/")
        assert r_root.status_code == 200
        assert APP_TITLE in r_root.text
        assert "Supported crops (14):" in r_root.text
        assert "Other plants are not supported and any answer for them is meaningless." in r_root.text
        assert "mnv3s-v2-s42" in r_root.text
        assert "97.7%" in r_root.text
        assert "59.0%" in r_root.text
        assert "0.65" in r_root.text

        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["classes"] == 38

        r_docs = client.get("/docs")
        assert r_docs.status_code == 200

        r_pred = client.post(
            "/predict",
            files={"file": ("leaf.png", _sample_png_bytes(), "image/png")},
        )
        assert r_pred.status_code == 200
        assert len(r_pred.json()["top_k"]) == 3


def test_disable_ui_flag_keeps_api_only(shared_classifier: Classifier) -> None:
    """LEAFCHECK_ENABLE_UI=0 (enable_ui=False) skips mounting Gradio on /."""
    api_only = create_app(classifier=shared_classifier, settings={"enable_ui": False})
    with TestClient(api_only) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/").status_code == 404
