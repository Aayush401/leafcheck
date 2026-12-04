"""Production ONNX inference module for LeafCheck (onnxruntime, Pillow, NumPy only)."""

from __future__ import annotations

import io
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image, UnidentifiedImageError

from leafcheck.evalutils import sha256_file, softmax
from leafcheck.preprocess import IMG_SIZE, preprocess_pil

MAX_IMAGE_SIDE = 4000
_RESAMPLE_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR


class InvalidImageError(ValueError):
    """Raised when input image bytes or PIL image cannot be decoded."""


@dataclass(frozen=True)
class Prediction:
    """Structured inference result returned by Classifier.predict."""

    top_k: list[tuple[str, str, str, float]]
    top1_label: str
    top1_crop: str
    top1_disease: str
    confidence: float
    uncertain: bool
    threshold: float
    model_version: str


def pretty_label(crop: str, disease: str) -> tuple[str, str]:
    """Format raw PlantVillage crop/disease identifiers into readable strings."""
    clean_crop = " ".join(crop.replace("_", " ").split())
    clean_disease = " ".join(disease.replace("_", " ").split())
    return clean_crop, clean_disease


def format_crop_name(raw_crop: str) -> str:
    """Format a raw PlantVillage crop token into a concise display crop name."""
    cleaned = " ".join(raw_crop.replace("_", " ").split())
    if cleaned == "Cherry (including sour)":
        return "Cherry"
    if ", " in cleaned:
        base, qualifier = cleaned.split(", ", 1)
        return f"{base} ({qualifier})"
    return cleaned


def supported_crops_from_labels(
    labels: list[dict[str, str]] | dict[str, dict[str, str]],
) -> list[str]:
    """Extract sorted unique display crop names from labels metadata."""
    entries = labels.values() if isinstance(labels, dict) else labels
    return sorted({format_crop_name(str(item["crop"])) for item in entries})


def _decode_to_rgb(image: Image.Image | bytes | bytearray | memoryview) -> Image.Image:
    """Validate and decode a PIL image or raw bytes into a downscaled RGB PIL image."""
    if isinstance(image, (bytes, bytearray, memoryview)):
        raw = bytes(image)
        if not raw:
            raise InvalidImageError("Empty image bytes.")
        try:
            with Image.open(io.BytesIO(raw)) as decoded:
                decoded.load()
                rgb = decoded.convert("RGB")
        except (
            OSError,
            SyntaxError,
            UnidentifiedImageError,
            ValueError,
            Image.DecompressionBombError,
        ) as exc:
            raise InvalidImageError(f"Could not decode image bytes: {exc}") from exc
    elif isinstance(image, Image.Image):
        try:
            image.load()
            rgb = image.convert("RGB")
        except (
            OSError,
            SyntaxError,
            UnidentifiedImageError,
            ValueError,
            Image.DecompressionBombError,
        ) as exc:
            raise InvalidImageError(f"Invalid PIL image: {exc}") from exc
    else:
        raise InvalidImageError(
            f"Expected PIL.Image.Image or bytes, got {type(image).__name__}."
        )

    width, height = rgb.size
    if width <= 0 or height <= 0:
        raise InvalidImageError(f"Invalid image dimensions: {rgb.size}.")
    if max(width, height) > MAX_IMAGE_SIDE:
        rgb.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), _RESAMPLE_BILINEAR)
    return rgb


class Classifier:
    """ONNXRuntime-backed leaf disease classifier with SHA-256 verification."""

    def __init__(
        self,
        session: ort.InferenceSession,
        labels: list[dict[str, str]],
        threshold: float,
        top_k: int,
        model_version: str,
        input_size: int = IMG_SIZE,
    ) -> None:
        self.session = session
        self.labels = labels
        self.threshold = float(threshold)
        self.top_k = int(top_k)
        self.model_version = str(model_version)
        self.input_size = int(input_size)
        self.input_name = session.get_inputs()[0].name
        self.output_name = session.get_outputs()[0].name

    @classmethod
    def from_config(cls, config_path: str | Path = "models/app_config.json") -> Classifier:
        """Load app_config.json, verify ONNX SHA-256, load labels, and create ORT session."""
        cfg_path = Path(config_path)
        cfg: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))
        base_dir = cfg_path.parent

        model_path = base_dir / str(cfg["model_file"])
        if not model_path.is_file():
            raise FileNotFoundError(f"ONNX model file not found: {model_path}")

        expected_sha = str(cfg["model_sha256"])
        actual_sha = sha256_file(model_path)
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"ONNX model SHA-256 mismatch for {model_path}: "
                f"expected {expected_sha}, got {actual_sha}."
            )

        labels_path = base_dir / str(cfg["labels_file"])
        labels_raw = json.loads(labels_path.read_text(encoding="utf-8"))
        labels = [labels_raw[str(i)] for i in range(len(labels_raw))]
        if not labels:
            raise RuntimeError(f"Labels file {labels_path} is empty.")

        input_size = int(cfg.get("input_size", IMG_SIZE))
        if input_size != IMG_SIZE:
            raise ValueError(
                f"Configured input_size={input_size} does not match preprocess IMG_SIZE={IMG_SIZE}."
            )

        threads_raw = os.environ.get("LEAFCHECK_THREADS", "1")
        try:
            threads = int(threads_raw)
        except ValueError as exc:
            raise ValueError(f"LEAFCHECK_THREADS must be an integer, got {threads_raw!r}.") from exc
        if threads < 1:
            raise ValueError(f"LEAFCHECK_THREADS must be >= 1, got {threads}.")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])

        return cls(
            session=session,
            labels=labels,
            threshold=float(cfg["uncertain_threshold"]),
            top_k=int(cfg.get("top_k", 3)),
            model_version=str(cfg["model_version"]),
            input_size=input_size,
        )

    def predict_proba(self, image: Image.Image | bytes | bytearray | memoryview) -> np.ndarray:
        """Preprocess an image and return all class softmax probabilities."""
        rgb = _decode_to_rgb(image)
        inp = preprocess_pil(rgb)[None, ...]
        logits = self.session.run([self.output_name], {self.input_name: inp})[0][0]
        return softmax(logits)

    def predict(self, image: Image.Image | bytes | bytearray | memoryview) -> Prediction:
        """Run inference on a PIL image or bytes and return a structured Prediction."""
        probs = self.predict_proba(image)
        k = min(self.top_k, len(self.labels))
        top_indices = np.argsort(-probs)[:k]

        top_k_entries: list[tuple[str, str, str, float]] = []
        for idx in top_indices:
            meta = self.labels[int(idx)]
            crop_pretty, disease_pretty = pretty_label(meta["crop"], meta["disease"])
            top_k_entries.append(
                (meta["label"], crop_pretty, disease_pretty, float(probs[int(idx)]))
            )

        top1_label, top1_crop, top1_disease, confidence = top_k_entries[0]
        return Prediction(
            top_k=top_k_entries,
            top1_label=top1_label,
            top1_crop=top1_crop,
            top1_disease=top1_disease,
            confidence=confidence,
            uncertain=(confidence < self.threshold),
            threshold=self.threshold,
            model_version=self.model_version,
        )
