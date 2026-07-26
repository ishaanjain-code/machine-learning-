"""
src/utils/image_utils.py
========================
Frame conversion and drawing helpers used by the camera pipeline and UI.

All functions are stateless and pure (no side-effects) to simplify testing.
"""

from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np
from PySide6.QtGui import QImage, QPixmap

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------
BGR = np.ndarray          # shape (H, W, 3) uint8, BGR colour order
BoundingBox = Tuple[int, int, int, int]   # (top, right, bottom, left) — dlib order


# ---------------------------------------------------------------------------
# Frame conversion
# ---------------------------------------------------------------------------

def bgr_to_qimage(frame: BGR) -> QImage:
    """
    Convert an OpenCV BGR frame to a ``QImage`` (RGB888).

    Parameters
    ----------
    frame:
        NumPy array with shape (H, W, 3) and dtype uint8.

    Returns
    -------
    QImage

    Raises
    ------
    ValueError
        If the frame has an unexpected shape or dtype.
    """
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(
            f"Expected a (H, W, 3) BGR frame, got shape {getattr(frame, 'shape', None)}"
        )
    if frame.dtype != np.uint8:
        frame = frame.astype(np.uint8)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    bytes_per_line = ch * w
    return QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888).copy()


def bgr_to_pixmap(frame: BGR) -> QPixmap:
    """Convert an OpenCV BGR frame to a ``QPixmap`` (convenience wrapper)."""
    return QPixmap.fromImage(bgr_to_qimage(frame))


def resize_frame(frame: BGR, width: int, height: int) -> BGR:
    """
    Resize *frame* to (*width*, *height*) using INTER_AREA for downscaling.

    Does not modify the original array.
    """
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

# Colour palette (BGR)
COLOUR_KNOWN   = (0, 220, 0)      # green
COLOUR_UNKNOWN = (0, 0, 220)      # red
COLOUR_TEXT_BG = (0, 0, 0)        # black
COLOUR_TEXT_FG = (255, 255, 255)  # white

_FONT            = cv2.FONT_HERSHEY_SIMPLEX
_FONT_SCALE      = 0.55
_FONT_THICKNESS  = 1
_BOX_THICKNESS   = 2


def draw_face_box(
    frame: BGR,
    box: BoundingBox,
    label: str,
    confidence: float,
    emotion: str = "",
    known: bool = True,
) -> BGR:
    """
    Draw a labelled bounding box on *frame* (in-place).

    Parameters
    ----------
    frame:
        BGR frame to annotate.
    box:
        ``(top, right, bottom, left)`` pixel coordinates (dlib convention).
    label:
        Person name or "Unknown".
    confidence:
        Recognition confidence in [0, 1].
    emotion:
        Detected emotion string, e.g. ``"happy"`` (may be empty).
    known:
        Whether the face is recognised; controls box colour.

    Returns
    -------
    BGR
        The same *frame* array (modified in-place and returned for chaining).
    """
    top, right, bottom, left = box
    colour = COLOUR_KNOWN if known else COLOUR_UNKNOWN

    # Bounding box
    cv2.rectangle(frame, (left, top), (right, bottom), colour, _BOX_THICKNESS)

    # Build label text
    conf_pct = int(confidence * 100)
    text_line1 = f"{label} ({conf_pct}%)"
    text_line2 = emotion.capitalize() if emotion else ""

    # Background pill behind label
    (tw, th), baseline = cv2.getTextSize(
        text_line1, _FONT, _FONT_SCALE, _FONT_THICKNESS
    )
    label_y = max(top - 6, th + 6)
    cv2.rectangle(
        frame,
        (left, label_y - th - baseline - 4),
        (left + tw + 4, label_y + baseline),
        colour,
        cv2.FILLED,
    )
    cv2.putText(
        frame,
        text_line1,
        (left + 2, label_y - baseline),
        _FONT,
        _FONT_SCALE,
        COLOUR_TEXT_FG,
        _FONT_THICKNESS,
        cv2.LINE_AA,
    )

    # Emotion sub-label
    if text_line2:
        cv2.putText(
            frame,
            text_line2,
            (left + 2, bottom + th + 6),
            _FONT,
            _FONT_SCALE * 0.85,
            colour,
            _FONT_THICKNESS,
            cv2.LINE_AA,
        )

    return frame


def draw_status_banner(frame: BGR, message: str, recording: bool) -> BGR:
    """
    Draw a semi-transparent status banner at the top of *frame*.

    Parameters
    ----------
    frame:
        BGR frame to annotate (modified in-place).
    message:
        Status text, e.g. ``"Recording  |  14:32:01"``.
    recording:
        If ``True`` a red dot is prepended.

    Returns
    -------
    BGR
    """
    overlay = frame.copy()
    h, w = frame.shape[:2]
    cv2.rectangle(overlay, (0, 0), (w, 32), (30, 30, 30), cv2.FILLED)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    dot = "● " if recording else "○ "
    dot_colour = (0, 0, 220) if recording else (180, 180, 180)
    cv2.putText(frame, dot, (8, 22), _FONT, 0.65, dot_colour, 2, cv2.LINE_AA)

    (dw, _), _ = cv2.getTextSize(dot, _FONT, 0.65, 2)
    cv2.putText(
        frame, message, (8 + dw, 22),
        _FONT, 0.55, COLOUR_TEXT_FG, 1, cv2.LINE_AA,
    )
    return frame


# ---------------------------------------------------------------------------
# Coordinate conversion
# ---------------------------------------------------------------------------

def dlib_box_to_cv(box: BoundingBox) -> Tuple[int, int, int, int]:
    """
    Convert dlib ``(top, right, bottom, left)`` to OpenCV ``(x, y, w, h)``.
    """
    top, right, bottom, left = box
    return left, top, right - left, bottom - top


def scale_boxes(
    boxes: List[BoundingBox],
    from_size: Tuple[int, int],
    to_size: Tuple[int, int],
) -> List[BoundingBox]:
    """
    Scale bounding boxes from one resolution to another.

    Parameters
    ----------
    boxes:
        List of ``(top, right, bottom, left)`` tuples.
    from_size:
        ``(width, height)`` of the source frame.
    to_size:
        ``(width, height)`` of the target frame.

    Returns
    -------
    List[BoundingBox]
    """
    fw, fh = from_size
    tw, th = to_size
    sx, sy = tw / fw, th / fh
    scaled = []
    for (top, right, bottom, left) in boxes:
        scaled.append((
            int(top * sy),
            int(right * sx),
            int(bottom * sy),
            int(left * sx),
        ))
    return scaled
