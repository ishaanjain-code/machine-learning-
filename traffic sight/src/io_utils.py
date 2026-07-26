"""Robust image loading helpers.

Isolated from app.py so the "bad input doesn't crash anything" behaviour
(PRD.md AC-10) is unit-testable without needing to drive the Streamlit GUI.
"""
from __future__ import annotations

import cv2
import numpy as np


def load_image_from_bytes(data: bytes) -> np.ndarray | None:
    """Decode raw image bytes (e.g. an uploaded file) into a BGR array.

    Returns ``None`` instead of raising if the bytes aren't a decodable
    image — callers (the GUI) should show a friendly message in that case
    rather than letting an exception crash the app.
    """
    if not data:
        return None
    try:
        buffer = np.frombuffer(data, dtype=np.uint8)
        image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    except Exception:
        return None
    return image  # cv2.imdecode itself returns None on bad/garbage data


def load_image_from_path(path: str) -> np.ndarray | None:
    """Load an image from disk. Returns ``None`` on any failure."""
    try:
        return cv2.imread(str(path))
    except Exception:
        return None
