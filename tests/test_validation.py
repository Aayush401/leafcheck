"""Unit tests for shared pure image-validation functions and typed errors."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from leafcheck.validation import (
    BlankOrUniformImageError,
    DecompressionBombValidationError,
    ImageTooSmallError,
    InvalidImageDecodeError,
    PayloadTooLargeError,
    check_upload_size,
    validate_image_bytes,
    validate_pil_image,
)


def _rgb_png_bytes(size: tuple[int, int] = (128, 128)) -> bytes:
    rng = np.random.default_rng(11)
    arr = rng.integers(20, 230, size=(size[1], size[0], 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def test_validation_error_hierarchy_and_checks() -> None:
    """Typed errors trigger cleanly for oversized, invalid, tiny, and blank inputs."""
    with pytest.raises(PayloadTooLargeError):
        check_upload_size(2048, max_bytes=1024, max_mb=0.001)

    with pytest.raises(InvalidImageDecodeError):
        validate_image_bytes(b"not-an-image", max_bytes=1024, max_mb=1.0)

    small = _rgb_png_bytes(size=(32, 32))
    with pytest.raises(ImageTooSmallError):
        validate_image_bytes(small, max_bytes=1024 * 1024, max_mb=1.0, min_side=64)

    solid = Image.new("RGB", (100, 100), color=(42, 42, 42))
    with pytest.raises(BlankOrUniformImageError):
        validate_pil_image(solid, min_side=64, min_std=8.0)

    large_stub = Image.new("RGB", (100, 100), color=(10, 20, 30))
    with pytest.raises(DecompressionBombValidationError):
        validate_pil_image(large_stub, max_pixels=5000)

    ok_img = validate_image_bytes(
        _rgb_png_bytes(size=(128, 128)),
        max_bytes=1024 * 1024,
        max_mb=1.0,
    )
    assert ok_img.mode == "RGB"
    assert ok_img.size == (128, 128)
