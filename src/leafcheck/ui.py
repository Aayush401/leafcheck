"""Gradio web UI for LeafCheck (no PyTorch; uses shared validation and ONNX Classifier)."""

from __future__ import annotations

import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import json
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gradio as gr
from PIL import Image

from leafcheck.inference import (
    Classifier,
    InvalidImageError,
    pretty_label,
    supported_crops_from_labels,
)
from leafcheck.validation import MAX_IMAGE_PIXELS, ImageValidationError, validate_pil_image

APP_TITLE = "LeafCheck: plant leaf disease classifier"
LIMITATIONS_TEXT = (
    "Trained on lab photos (PlantVillage, plain backgrounds); not validated on field photos. "
    "Confidence is NOT a leaf detector: non-leaf images can still get a confident answer. "
    "Not a substitute for an expert diagnosis. Photos are processed in memory and not stored."
)
REPO_URL = "https://github.com/Aayush401/leafcheck"


@dataclass(frozen=True)
class UiSettings:
    """Validation and concurrency settings for the Gradio UI."""

    config_path: str = "models/app_config.json"
    max_concurrency: int = 2
    min_side: int = 64
    min_std: float = 8.0
    max_pixels: int = MAX_IMAGE_PIXELS


def _resolve_ui_settings(settings: Any) -> UiSettings:
    """Resolve None, Mapping, or settings object (e.g. ApiSettings) into UiSettings."""
    if settings is None:
        return UiSettings(
            config_path=os.environ.get("LEAFCHECK_CONFIG", "models/app_config.json"),
            max_concurrency=int(os.environ.get("LEAFCHECK_MAX_CONCURRENCY", "2")),
            min_side=int(os.environ.get("LEAFCHECK_MIN_SIDE", "64")),
            min_std=float(os.environ.get("LEAFCHECK_MIN_STD", "8.0")),
        )
    if isinstance(settings, UiSettings):
        return settings
    if isinstance(settings, Mapping):
        return UiSettings(
            config_path=str(settings.get("config_path", "models/app_config.json")),
            max_concurrency=int(settings.get("max_concurrency", 2)),
            min_side=int(settings.get("min_side", 64)),
            min_std=float(settings.get("min_std", 8.0)),
            max_pixels=int(settings.get("max_pixels", MAX_IMAGE_PIXELS)),
        )
    return UiSettings(
        config_path=str(getattr(settings, "config_path", "models/app_config.json")),
        max_concurrency=int(getattr(settings, "max_concurrency", 2)),
        min_side=int(getattr(settings, "min_side", 64)),
        min_std=float(getattr(settings, "min_std", 8.0)),
        max_pixels=int(getattr(settings, "max_pixels", MAX_IMAGE_PIXELS)),
    )


def _peek_model_metadata(
    classifier: Classifier | Callable[[], Classifier] | None,
    config_path: str,
) -> tuple[str, int, float, list[str]]:
    """Read model_version, num_classes, threshold, and crop list without eager ORT load."""
    if classifier is not None and not callable(classifier):
        labels_obj = getattr(classifier, "labels", ())
        crops = supported_crops_from_labels(labels_obj) if labels_obj else []
        return (
            str(getattr(classifier, "model_version", "mnv3s-v2-s42")),
            len(labels_obj) or 38,
            float(getattr(classifier, "threshold", 0.65)),
            crops,
        )
    cfg_file = Path(config_path)
    if cfg_file.is_file():
        try:
            cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            labels_file = cfg_file.parent / str(cfg.get("labels_file", "labels.json"))
            labels_raw = (
                json.loads(labels_file.read_text(encoding="utf-8"))
                if labels_file.is_file()
                else {}
            )
            crops = supported_crops_from_labels(labels_raw) if labels_raw else []
            return (
                str(cfg.get("model_version", "mnv3s-v2-s42")),
                len(labels_raw) or 38,
                float(cfg.get("uncertain_threshold", 0.65)),
                crops,
            )
        except (OSError, ValueError, TypeError, KeyError):
            pass
    return "mnv3s-v2-s42", 38, 0.65, []


def format_status_line(
    crop: str,
    disease: str,
    confidence: float,
    uncertain: bool,
    threshold: float,
) -> str:
    """Format the human-readable single-line status message for UI output."""
    clean_crop, clean_disease = pretty_label(crop, disease)
    display = f"{clean_crop}: {clean_disease}" if clean_disease else clean_crop
    if uncertain:
        return (
            f"Not sure (confidence below {threshold:.2f}). "
            "Try a clearer, close-up photo of one leaf on a plain background. "
            "Also check that your plant is in the supported list."
        )
    return f"Likely: {display} ({confidence * 100:.1f}%)"


def build_demo(
    classifier: Classifier | Callable[[], Classifier] | None = None,
    settings: Any = None,
) -> gr.Blocks:
    """Build the Gradio Blocks UI for LeafCheck with concurrency limit and shared checks."""
    cfg = _resolve_ui_settings(settings)
    semaphore = threading.Semaphore(max(0, cfg.max_concurrency))

    if callable(classifier):
        get_classifier = classifier
    elif classifier is not None:
        given = classifier

        def _return_given() -> Any:
            return given

        get_classifier = _return_given
    else:
        loaded = Classifier.from_config(cfg.config_path)

        def _return_loaded() -> Classifier:
            return loaded

        get_classifier = _return_loaded

    model_version, num_classes, threshold, supported_crops = _peek_model_metadata(
        classifier, cfg.config_path
    )
    if not supported_crops:
        labels_fallback = Path(cfg.config_path).parent / "labels.json"
        if labels_fallback.is_file():
            supported_crops = supported_crops_from_labels(
                json.loads(labels_fallback.read_text(encoding="utf-8"))
            )
    supported_crops_text = (
        f"Supported crops ({len(supported_crops)}): {', '.join(supported_crops)}. "
        "Other plants are not supported and any answer for them is meaningless."
    )

    def predict_ui(image: Image.Image | None) -> tuple[dict[str, float] | None, str]:
        if not semaphore.acquire(blocking=False):
            return None, "Server is busy, please try again shortly."
        try:
            rgb_img = validate_pil_image(
                image,
                min_side=cfg.min_side,
                min_std=cfg.min_std,
                max_pixels=cfg.max_pixels,
            )
            clf = get_classifier()
            pred = clf.predict(rgb_img)

            label_scores: dict[str, float] = {}
            for _lbl, raw_crop, raw_disease, prob in pred.top_k[:3]:
                clean_crop, clean_disease = pretty_label(raw_crop, raw_disease)
                display = f"{clean_crop}: {clean_disease}" if clean_disease else clean_crop
                label_scores[display] = round(float(prob), 6)

            status = format_status_line(
                pred.top1_crop,
                pred.top1_disease,
                pred.confidence,
                pred.uncertain,
                pred.threshold,
            )
            return label_scores, status
        except ImageValidationError as exc:
            return None, f"{exc.detail} Please upload a clearer leaf photo."
        except InvalidImageError:
            return None, "Uploaded file could not be read as an image."
        except Exception:  # noqa: BLE001 - UI boundary must return a friendly message, never a traceback
            return None, "Prediction failed safely. Please try again with a valid leaf photo."
        finally:
            semaphore.release()

    with gr.Blocks(analytics_enabled=False, title=APP_TITLE) as demo:
        gr.Markdown(f"# {APP_TITLE}")
        gr.Markdown(supported_crops_text)
        gr.Markdown(LIMITATIONS_TEXT)

        with gr.Row():
            with gr.Column():
                image_in = gr.Image(
                    type="pil",
                    sources=["upload"],
                    image_mode="RGB",
                    label="Leaf photo",
                )
                with gr.Row():
                    predict_btn = gr.Button("Predict", variant="primary")
                    clear_btn = gr.Button("Clear")

            with gr.Column():
                status_out = gr.Textbox(
                    label="Status",
                    value="",
                    interactive=False,
                    lines=2,
                )
                label_out = gr.Label(
                    num_top_classes=3,
                    label="Top-3 predictions",
                )

        with gr.Accordion("About this model", open=False):
            gr.Markdown(
                "\n".join(
                    [
                        (
                            f"- **Model version:** `{model_version}` ({num_classes} classes, "
                            "MobileNetV3-Small ONNX trained on PlantVillage + PlantDoc)"
                        ),
                        (
                            "- **Lab photos (PlantVillage test, `n=8,233`):** accuracy `97.7%` "
                            "(95% CI `95.5-99.1`), macro-F1 `0.973`"
                        ),
                        (
                            "- **Field-style internet photos (PlantDoc test, `222` images):** "
                            "accuracy `59.0%` (95% CI `52.7-65.8`). Field-style performance is "
                            "limited and per-class results are noisy (`3–10` photos per class)."
                        ),
                        (
                            "- **Weakest known confusion:** *Corn Northern Leaf Blight* vs "
                            "*Corn Gray leaf spot* (`85` of `254` PlantVillage test photos misclassified)"
                        ),
                        (
                            f"- **Uncertainty threshold `{threshold:.2f}`:** Rule 1 validation "
                            "threshold (`94.75%` val coverage, `0.9953` accepted accuracy; synthetic OOD "
                            "acceptance `44.70%`), used as a mild `\"Not sure\"` filter only—not a "
                            "non-leaf detector; the blank-image check handles blank inputs."
                        ),
                    ]
                )
            )

        gr.Markdown(
            "\n".join(
                [
                    "---",
                    (
                        "**Attribution & Licenses:** Dataset derived from PlantVillage "
                        "(Hughes & Salathe 2015; Mohanty, Hughes & Salathe 2016), **CC BY-SA 3.0**. "
                        "Model weights **CC BY-SA 3.0**. Source code **MIT License**: "
                        f"[GitHub ({REPO_URL})]({REPO_URL})."
                    ),
                    (
                        "*No example images are bundled because dataset photos require per-image attribution "
                        "and are not committed to the repository.*"
                    ),
                ]
            )
        )

        predict_btn.click(
            fn=predict_ui,
            inputs=[image_in],
            outputs=[label_out, status_out],
            api_name=False,
        )
        clear_btn.click(
            fn=lambda: (None, None, ""),
            inputs=None,
            outputs=[image_in, label_out, status_out],
            queue=False,
            api_name=False,
        )

    demo.queue(
        default_concurrency_limit=max(1, cfg.max_concurrency),
        max_size=20,
        api_open=False,
    )
    # Expose handler for fast in-process unit testing without Playwright.
    demo.predict_fn = predict_ui  # type: ignore[attr-defined]
    return demo
