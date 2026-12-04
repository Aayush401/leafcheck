"""FastAPI serving layer for LeafCheck (no PyTorch; ONNXRuntime CPU inference)."""

from __future__ import annotations

import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated, Any

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from leafcheck.inference import (
    Classifier,
    InvalidImageError,
    supported_crops_from_labels,
)
from leafcheck.validation import (
    MAX_IMAGE_PIXELS,
    ImageValidationError,
    check_upload_size,
    decode_image_bytes,
    validate_pil_image,
)

logger = logging.getLogger("leafcheck.api")

STANDARD_NOTES = [
    (
        "Trained on lab photos (PlantVillage); not validated on field photos. "
        "Confidence is not a leaf detector."
    )
]


def _parse_bool_env(name: str, default: bool = True) -> bool:
    """Parse boolean environment flag such as 1/0, true/false, yes/no."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


@dataclass(frozen=True)
class ApiSettings:
    """Configuration values for the LeafCheck FastAPI application."""

    config_path: str = "models/app_config.json"
    max_upload_mb: float = 5.0
    max_concurrency: int = 2
    min_side: int = 64
    min_std: float = 8.0
    enable_ui: bool = True

    @property
    def max_upload_bytes(self) -> int:
        """Maximum upload payload size in bytes."""
        return max(1, int(self.max_upload_mb * 1024 * 1024))

    @classmethod
    def from_env(cls) -> ApiSettings:
        """Load API settings from environment variables with safe defaults."""
        return cls(
            config_path=os.environ.get("LEAFCHECK_CONFIG", "models/app_config.json"),
            max_upload_mb=float(os.environ.get("LEAFCHECK_MAX_UPLOAD_MB", "5")),
            max_concurrency=int(os.environ.get("LEAFCHECK_MAX_CONCURRENCY", "2")),
            min_side=int(os.environ.get("LEAFCHECK_MIN_SIDE", "64")),
            min_std=float(os.environ.get("LEAFCHECK_MIN_STD", "8.0")),
            enable_ui=_parse_bool_env("LEAFCHECK_ENABLE_UI", default=True),
        )


class _ApiError(Exception):
    """Structured HTTP error carrying JSON {error, detail} payload."""

    def __init__(
        self,
        status_code: int,
        error: str,
        detail: str,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.error = error
        self.detail = detail
        self.headers = headers or {}


def _resolve_settings(settings: ApiSettings | Mapping[str, Any] | None) -> ApiSettings:
    """Convert None, mapping override, or ApiSettings into a concrete ApiSettings."""
    base = ApiSettings.from_env()
    if settings is None:
        return base
    if isinstance(settings, ApiSettings):
        return settings
    return ApiSettings(
        config_path=str(settings.get("config_path", base.config_path)),
        max_upload_mb=float(settings.get("max_upload_mb", base.max_upload_mb)),
        max_concurrency=int(settings.get("max_concurrency", base.max_concurrency)),
        min_side=int(settings.get("min_side", base.min_side)),
        min_std=float(settings.get("min_std", base.min_std)),
        enable_ui=bool(settings.get("enable_ui", base.enable_ui)),
    )


def _size_bucket(n_bytes: int) -> str:
    """Return a coarse upload size class for privacy-safe request logging."""
    if n_bytes < 100 * 1024:
        return "<100KB"
    if n_bytes < 1024 * 1024:
        return "100KB-1MB"
    if n_bytes <= 5 * 1024 * 1024:
        return "1MB-5MB"
    return ">5MB"


def _format_display(crop: str, disease: str) -> str:
    """Format pretty crop and disease into a single UI label."""
    return f"{crop}: {disease}" if disease else crop


async def _read_bounded_upload(file: UploadFile, max_bytes: int, max_mb: float) -> bytes:
    """Read uploaded bytes up to max_bytes, raising 413 without buffering excess data."""
    chunks: list[bytes] = []
    total = 0
    while True:
        remaining = max_bytes - total
        chunk = await file.read(min(65536, remaining + 1))
        if not chunk:
            break
        total += len(chunk)
        check_upload_size(total, max_bytes=max_bytes, max_mb=max_mb)
        chunks.append(chunk)
    return b"".join(chunks)


def create_app(
    classifier: Classifier | None = None,
    settings: ApiSettings | Mapping[str, Any] | None = None,
) -> FastAPI:
    """Create and configure the LeafCheck FastAPI application."""
    cfg = _resolve_settings(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.settings = cfg
        app.state.semaphore = asyncio.Semaphore(max(0, cfg.max_concurrency))
        app.state.classifier = (
            classifier if classifier is not None else Classifier.from_config(cfg.config_path)
        )
        yield

    app = FastAPI(title="LeafCheck API", version="1.0.0", lifespan=lifespan)

    @app.exception_handler(_ApiError)
    async def _handle_api_error(_request: Request, exc: _ApiError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": exc.error, "detail": exc.detail},
            headers=exc.headers,
        )

    @app.exception_handler(ImageValidationError)
    async def _handle_validation_img_error(
        _request: Request, exc: ImageValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": exc.error_code, "detail": exc.detail},
        )

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"error": "validation_error", "detail": str(exc.errors())},
        )

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_error(
        _request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": f"http_{exc.status_code}", "detail": str(exc.detail)},
        )

    @app.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        clf: Classifier = request.app.state.classifier
        return {
            "status": "ok",
            "model_version": clf.model_version,
            "threshold": clf.threshold,
            "classes": len(clf.labels),
            "crops": supported_crops_from_labels(clf.labels),
        }

    @app.post("/predict")
    async def predict(
        request: Request,
        file: Annotated[UploadFile, File(...)],
    ) -> dict[str, Any]:
        t_start = time.perf_counter()
        sem: asyncio.Semaphore = request.app.state.semaphore
        active_cfg: ApiSettings = request.app.state.settings
        clf: Classifier = request.app.state.classifier
        status_code = 200
        size_class = "unknown"

        if sem.locked():
            status_code = 503
            latency_ms = (time.perf_counter() - t_start) * 1000.0
            logger.info(
                "predict status=%d size_class=%s latency_ms=%.2f",
                status_code,
                size_class,
                latency_ms,
            )
            raise _ApiError(
                503,
                "server_busy",
                "Too many concurrent inference requests; please retry shortly.",
                headers={"Retry-After": "2"},
            )

        await sem.acquire()
        try:
            content_len = request.headers.get("content-length")
            max_bytes = active_cfg.max_upload_bytes
            if (
                content_len is not None
                and content_len.isdigit()
                and int(content_len) > max_bytes + 1024 * 1024
            ):
                raise _ApiError(
                    413,
                    "payload_too_large",
                    f"Request exceeds the {active_cfg.max_upload_mb:g} MB upload limit.",
                )

            raw_bytes = await _read_bounded_upload(
                file, max_bytes=max_bytes, max_mb=active_cfg.max_upload_mb
            )
            size_class = _size_bucket(len(raw_bytes))

            try:
                decoded_rgb = decode_image_bytes(raw_bytes, max_pixels=MAX_IMAGE_PIXELS)
                rgb_img = validate_pil_image(
                    decoded_rgb,
                    min_side=active_cfg.min_side,
                    min_std=active_cfg.min_std,
                    max_pixels=MAX_IMAGE_PIXELS,
                )
            except ImageValidationError as exc:
                raise _ApiError(exc.status_code, exc.error_code, exc.detail) from exc
            except InvalidImageError as exc:
                raise _ApiError(400, "invalid_image", "File is not a decodable image.") from exc

            pred = await asyncio.to_thread(clf.predict, rgb_img)
            latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

            top_k_payload = [
                {
                    "label": lbl,
                    "crop": crop,
                    "disease": disease,
                    "display": _format_display(crop, disease),
                    "probability": round(prob, 6),
                }
                for lbl, crop, disease, prob in pred.top_k
            ]
            return {
                "model_version": pred.model_version,
                "top1": top_k_payload[0],
                "uncertain": pred.uncertain,
                "threshold": pred.threshold,
                "top_k": top_k_payload,
                "latency_ms": latency_ms,
                "notes": list(STANDARD_NOTES),
            }
        except _ApiError as exc:
            status_code = exc.status_code
            raise
        except ImageValidationError as exc:
            status_code = exc.status_code
            raise
        finally:
            sem.release()
            latency_ms = (time.perf_counter() - t_start) * 1000.0
            logger.info(
                "predict status=%d size_class=%s latency_ms=%.2f",
                status_code,
                size_class,
                latency_ms,
            )

    if cfg.enable_ui:
        import gradio as gr

        from leafcheck.ui import build_demo

        demo = build_demo(
            classifier if classifier is not None else (lambda: app.state.classifier),
            cfg,
        )
        app = gr.mount_gradio_app(app, demo, path="/")

    return app
