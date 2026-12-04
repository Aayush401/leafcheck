"""Integration and unit tests for leafcheck.inference using the real ONNX model."""

from __future__ import annotations

import io
import json
import shutil
from pathlib import Path

import pytest
from PIL import Image

from leafcheck.evalutils import sha256_file
from leafcheck.inference import Classifier, InvalidImageError, Prediction, pretty_label

CONFIG_PATH = Path("models/app_config.json")
FALLBACK_CONFIG_PATH = Path("models/app_config_v1.json")
MODEL_PATH = Path("models/leafcheck_v2_mnv3s_s42.onnx")
LABELS_PATH = Path("models/labels.json")


@pytest.fixture(scope="module")
def classifier() -> Classifier:
    """Load the production Classifier once for the module so tests stay fast."""
    return Classifier.from_config(CONFIG_PATH)


def test_classifier_loads_38_labels(classifier: Classifier) -> None:
    """Classifier loads cleanly from app_config.json (v2) and fallback v1 config works."""
    assert len(classifier.labels) == 38
    assert classifier.model_version == "mnv3s-v2-s42"
    assert classifier.threshold == pytest.approx(0.65)

    v1_clf = Classifier.from_config(FALLBACK_CONFIG_PATH)
    assert len(v1_clf.labels) == 38
    assert v1_clf.model_version == "mnv3s-s42-v1"
    assert v1_clf.threshold == pytest.approx(0.7)


def test_probabilities_sum_to_one_and_top_k_sorted(classifier: Classifier) -> None:
    """All 38 probabilities sum to 1 within 1e-5 and top_k has 3 sorted entries."""
    img = Image.new("RGB", (256, 256), color=(50, 130, 50))
    probs = classifier.predict_proba(img)
    assert probs.shape == (38,)
    assert float(probs.sum()) == pytest.approx(1.0, abs=1e-5)

    pred = classifier.predict(img)
    assert isinstance(pred, Prediction)
    assert len(pred.top_k) == 3
    top_probs = [p for _, _, _, p in pred.top_k]
    assert top_probs == sorted(top_probs, reverse=True)
    assert pred.confidence == pytest.approx(top_probs[0])
    assert pred.uncertain == (pred.confidence < pred.threshold)


def test_image_modes_large_image_and_bytes_determinism(classifier: Classifier) -> None:
    """RGBA, grayscale, palette, 5000x3000 images, and raw bytes work deterministically."""
    rgba = Image.new("RGBA", (256, 256), color=(60, 140, 60, 180))
    gray = Image.new("L", (256, 256), color=120)
    palette = Image.new("RGB", (256, 256), color=(80, 150, 70)).convert("P")
    huge = Image.new("RGB", (5000, 3000), color=(70, 135, 65))

    for img in (rgba, gray, palette, huge):
        res = classifier.predict(img)
        assert len(res.top_k) == 3
        assert 0.0 <= res.confidence <= 1.0

    buf = io.BytesIO()
    rgba.save(buf, format="PNG")
    raw_bytes = buf.getvalue()
    pred_a = classifier.predict(raw_bytes)
    pred_b = classifier.predict(raw_bytes)
    assert pred_a == pred_b


def test_invalid_bytes_raise_invalid_image_error(classifier: Classifier) -> None:
    """Non-image or empty bytes raise InvalidImageError."""
    with pytest.raises(InvalidImageError):
        classifier.predict(b"not an image at all")
    with pytest.raises(InvalidImageError):
        classifier.predict(b"")


def test_sha256_mismatch_raises(tmp_path: Path) -> None:
    """Tampering with the ONNX file causes Classifier.from_config to raise RuntimeError."""
    bad_onnx = tmp_path / "tampered.onnx"
    shutil.copy2(MODEL_PATH, bad_onnx)
    with bad_onnx.open("ab") as f:
        f.write(b"\x00")

    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    cfg["model_file"] = str(bad_onnx)
    cfg["labels_file"] = str(LABELS_PATH.resolve())
    cfg_path = tmp_path / "app_config.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        Classifier.from_config(cfg_path)


def test_uncertain_flips_with_threshold(tmp_path: Path, classifier: Classifier) -> None:
    """Setting threshold above vs below predicted confidence flips Prediction.uncertain."""
    img = Image.new("RGB", (256, 256), color=(50, 130, 50))
    base_pred = classifier.predict(img)
    conf = base_pred.confidence

    low_thr = max(0.0, conf - 0.05)
    high_thr = min(1.0, conf + 0.05)
    assert low_thr < conf < high_thr

    base_cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    base_cfg["model_file"] = str(MODEL_PATH.resolve())
    base_cfg["model_sha256"] = sha256_file(MODEL_PATH)
    base_cfg["labels_file"] = str(LABELS_PATH.resolve())

    low_cfg_path = tmp_path / "low_cfg.json"
    low_cfg_path.write_text(
        json.dumps({**base_cfg, "uncertain_threshold": low_thr}), encoding="utf-8"
    )
    high_cfg_path = tmp_path / "high_cfg.json"
    high_cfg_path.write_text(
        json.dumps({**base_cfg, "uncertain_threshold": high_thr}), encoding="utf-8"
    )

    assert Classifier.from_config(low_cfg_path).predict(img).uncertain is False
    assert Classifier.from_config(high_cfg_path).predict(img).uncertain is True


def test_pretty_label_formatting() -> None:
    """pretty_label formats PlantVillage crop and disease names cleanly."""
    assert pretty_label("Tomato", "Late_blight") == ("Tomato", "Late blight")
    assert pretty_label("Pepper,_bell", "Bacterial_spot") == ("Pepper, bell", "Bacterial spot")
    assert pretty_label("Corn_(maize)", "Common_rust_") == ("Corn (maize)", "Common rust")
