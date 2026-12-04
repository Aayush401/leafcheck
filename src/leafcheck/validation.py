"""Shared pure image-validation helpers and typed errors for API and Gradio UI."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, UnidentifiedImageError

MAX_IMAGE_PIXELS = 50_000_000


class ImageValidationError(ValueError):
    """Base error raised when uploaded or submitted images fail validation checks."""

    status_code: int = 400
    error_code: str = "invalid_image"

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


class PayloadTooLargeError(ImageValidationError):
    """Raised when the raw upload byte size exceeds the configured limit."""

    status_code = 413
    error_code = "payload_too_large"


class DecompressionBombValidationError(ImageValidationError):
    """Raised when an image exceeds the maximum allowed pixel count."""

    status_code = 413
    error_code = "image_too_large"


class InvalidImageDecodeError(ImageValidationError):
    """Raised when input is missing, empty, or cannot be decoded by Pillow."""

    status_code = 400
    error_code = "invalid_image"


class ImageTooSmallError(ImageValidationError):
    """Raised when image width or height is below the minimum side length."""

    status_code = 422
    error_code = "image_too_small"


class BlankOrUniformImageError(ImageValidationError):
    """Raised when grayscale pixel standard deviation is too low (blank/uniform)."""

    status_code = 422
    error_code = "blank_or_uniform_image"


def check_upload_size(num_bytes: int, *, max_bytes: int, max_mb: float) -> None:
    """Validate that raw payload byte count does not exceed max_bytes."""
    if num_bytes > max_bytes:
        raise PayloadTooLargeError(f"Uploaded file exceeds the {max_mb:g} MB limit.")


def decode_image_bytes(
    raw_bytes: bytes,
    *,
    max_pixels: int = MAX_IMAGE_PIXELS,
) -> Image.Image:
    """Decode raw bytes via Pillow with pixel-bomb protection and return an RGB PIL image."""
    if not raw_bytes:
        raise InvalidImageDecodeError("Uploaded file is empty.")

    Image.MAX_IMAGE_PIXELS = max_pixels
    try:
        with Image.open(io.BytesIO(raw_bytes)) as decoded:
            decoded.load()
            return decoded.convert("RGB")
    except Image.DecompressionBombError as exc:
        raise DecompressionBombValidationError(
            f"Image pixel count exceeds the {max_pixels:,} pixel limit."
        ) from exc
    except (OSError, SyntaxError, UnidentifiedImageError, ValueError) as exc:
        raise InvalidImageDecodeError("File is not a decodable image.") from exc


def validate_pil_image(
    image: Image.Image | None,
    *,
    min_side: int = 64,
    min_std: float = 8.0,
    max_pixels: int = MAX_IMAGE_PIXELS,
) -> Image.Image:
    """Validate an already-decoded PIL image for pixel limit, min dimensions, and non-uniformity."""
    if image is None:
        raise InvalidImageDecodeError("Please upload a leaf photo first.")
    if not isinstance(image, Image.Image):
        raise InvalidImageDecodeError("Input is not a valid image.")

    Image.MAX_IMAGE_PIXELS = max_pixels
    try:
        width, height = image.size
        if width <= 0 or height <= 0:
            raise InvalidImageDecodeError(f"Invalid image dimensions: {width}x{height}.")
        if width * height > max_pixels:
            raise DecompressionBombValidationError(
                f"Image pixel count exceeds the {max_pixels:,} pixel limit."
            )
        image.load()
        rgb = image.convert("RGB")
    except Image.DecompressionBombError as exc:
        raise DecompressionBombValidationError(
            f"Image pixel count exceeds the {max_pixels:,} pixel limit."
        ) from exc
    except ImageValidationError:
        raise
    except (OSError, SyntaxError, UnidentifiedImageError, ValueError) as exc:
        raise InvalidImageDecodeError("File is not a decodable image.") from exc

    if width < min_side or height < min_side:
        raise ImageTooSmallError(f"Image dimensions {width}x{height} are smaller than {min_side}px.")

    gray_std = float(np.asarray(rgb.convert("L"), dtype=np.float32).std())
    if gray_std < min_std:
        raise BlankOrUniformImageError("Image looks blank or uniform.")

    return rgb


def validate_image_bytes(
    raw_bytes: bytes,
    *,
    max_bytes: int,
    max_mb: float,
    min_side: int = 64,
    min_std: float = 8.0,
    max_pixels: int = MAX_IMAGE_PIXELS,
) -> Image.Image:
    """Run all byte-size, Pillow-decoding, dimension, and contrast checks in sequence."""
    check_upload_size(len(raw_bytes), max_bytes=max_bytes, max_mb=max_mb)
    rgb = decode_image_bytes(raw_bytes, max_pixels=max_pixels)
    return validate_pil_image(rgb, min_side=min_side, min_std=min_std, max_pixels=max_pixels)
