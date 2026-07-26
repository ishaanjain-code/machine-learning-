"""Unit tests for io_utils (PRD.md AC-10: graceful handling of bad input)."""
import cv2
import numpy as np

from src.io_utils import load_image_from_bytes, load_image_from_path


def test_valid_image_bytes_decode_correctly():
    # Build a tiny real JPEG in memory, then round-trip it through the loader.
    canvas = np.full((20, 20, 3), 200, dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", canvas)
    assert ok
    result = load_image_from_bytes(encoded.tobytes())
    assert result is not None
    assert result.shape[:2] == (20, 20)


def test_garbage_bytes_return_none_not_an_exception():
    garbage = b"this is definitely not an image file, just plain text bytes"
    assert load_image_from_bytes(garbage) is None


def test_empty_bytes_return_none():
    assert load_image_from_bytes(b"") is None


def test_missing_path_returns_none_not_an_exception():
    assert load_image_from_path("/no/such/path/does_not_exist.jpg") is None
