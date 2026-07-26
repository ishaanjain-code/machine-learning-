"""
src/core/face_recognizer.py
===========================
Real-time multi-face detection and recognition pipeline.

Detection:  OpenCV DNN (res10 SSD, Caffe model) — fast CPU inference.
Recognition: dlib 128-d face encodings via face_recognition library.
             Euclidean distance → confidence score.

The DNN model files are downloaded automatically on first use if missing.
"""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import face_recognition
import numpy as np

from src.core.face_trainer import ENCODINGS_PATH, load_encodings
from src.core.logger import get_logger
from src.utils.image_utils import BoundingBox

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Model paths and URLs
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).resolve().parents[2]
_MODELS_DIR = _ROOT / "models"

_PROTOTXT_PATH = _MODELS_DIR / "deploy.prototxt"
_CAFFEMODEL_PATH = _MODELS_DIR / "res10_300x300_ssd_iter_140000.caffemodel"

_PROTOTXT_URL = (
    "https://raw.githubusercontent.com/opencv/opencv/master/"
    "samples/dnn/face_detector/deploy.prototxt"
)
_CAFFEMODEL_URL = (
    "https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/"
    "res10_300x300_ssd_iter_140000.caffemodel"
)

# Recognition defaults
_DEFAULT_TOLERANCE: float = 0.50    # lower → stricter
_MIN_DNN_CONFIDENCE: float = 0.70   # DNN face detection threshold
_DNN_INPUT_SIZE: Tuple[int, int] = (300, 300)
_DNN_MEAN: Tuple[float, float, float] = (104.0, 177.0, 123.0)
_UNKNOWN_LABEL = "Unknown"


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class FaceResult:
    """Result for a single detected face."""
    box: BoundingBox         # (top, right, bottom, left)
    name: str                # recognised name or "Unknown"
    confidence: float        # 0.0–1.0
    encoding: Optional[np.ndarray] = field(default=None, repr=False)

    @property
    def is_known(self) -> bool:
        return self.name != _UNKNOWN_LABEL


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class FaceRecognizer:
    """
    Detect and recognise all faces in a single BGR frame.

    Parameters
    ----------
    encodings_path:
        Path to the ``encodings.pkl`` produced by :class:`~src.core.face_trainer.FaceTrainer`.
    tolerance:
        Maximum Euclidean distance for a positive match (lower → stricter).
    min_dnn_confidence:
        Minimum DNN detector confidence to accept a bounding box.
    """

    def __init__(
        self,
        encodings_path: Path = ENCODINGS_PATH,
        tolerance: float = _DEFAULT_TOLERANCE,
        min_dnn_confidence: float = _MIN_DNN_CONFIDENCE,
    ) -> None:
        self._tolerance = tolerance
        self._min_dnn_conf = min_dnn_confidence
        self._net: Optional[cv2.dnn.Net] = None

        self._known_names: list[str] = []
        self._known_encodings: list[np.ndarray] = []
        self._encodings_path = encodings_path

        self._ensure_models()
        self._load_net()
        self.reload_encodings()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reload_encodings(self) -> None:
        """Reload face encodings from disk (call after re-training)."""
        self._known_names, self._known_encodings = load_encodings(
            self._encodings_path
        )

    def process_frame(self, frame: np.ndarray) -> List[FaceResult]:
        """
        Detect and recognise all faces in *frame*.

        Parameters
        ----------
        frame:
            BGR frame from OpenCV capture.

        Returns
        -------
        List[FaceResult]
            One entry per detected face (may be empty).
        """
        if frame is None or frame.size == 0:
            return []

        boxes = self._detect_faces(frame)
        if not boxes:
            return []

        return self._recognise(frame, boxes)

    def set_tolerance(self, tolerance: float) -> None:
        """Update recognition tolerance at runtime."""
        self._tolerance = float(tolerance)

    @property
    def has_encodings(self) -> bool:
        """``True`` if at least one encoding is loaded."""
        return bool(self._known_encodings)

    @property
    def known_names(self) -> list[str]:
        """Sorted unique list of enrolled person names."""
        return sorted(set(self._known_names))

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------

    def _detect_faces(self, frame: np.ndarray) -> List[BoundingBox]:
        """
        Run the DNN SSD detector; return ``(top, right, bottom, left)`` boxes.
        """
        if self._net is None:
            return []

        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, _DNN_INPUT_SIZE),
            scalefactor=1.0,
            size=_DNN_INPUT_SIZE,
            mean=_DNN_MEAN,
            swapRB=False,
            crop=False,
        )
        self._net.setInput(blob)
        try:
            detections = self._net.forward()
        except cv2.error as exc:
            log.error("DNN forward pass failed: %s", exc)
            return []

        boxes: List[BoundingBox] = []
        for i in range(detections.shape[2]):
            confidence = float(detections[0, 0, i, 2])
            if confidence < self._min_dnn_conf:
                continue
            x1 = int(detections[0, 0, i, 3] * w)
            y1 = int(detections[0, 0, i, 4] * h)
            x2 = int(detections[0, 0, i, 5] * w)
            y2 = int(detections[0, 0, i, 6] * h)
            # Clamp to frame bounds
            top    = max(0, y1)
            right  = min(w, x2)
            bottom = min(h, y2)
            left   = max(0, x1)
            if bottom > top and right > left:
                boxes.append((top, right, bottom, left))

        return boxes

    # ------------------------------------------------------------------
    # Recognition
    # ------------------------------------------------------------------

    def _recognise(
        self, frame: np.ndarray, boxes: List[BoundingBox]
    ) -> List[FaceResult]:
        """Match detected faces against known encodings."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        try:
            encodings = face_recognition.face_encodings(rgb, boxes)
        except Exception as exc:
            log.warning("face_encodings failed: %s", exc)
            return []

        results: List[FaceResult] = []
        for enc, box in zip(encodings, boxes):
            result = self._match_encoding(enc, box)
            results.append(result)
        return results

    def _match_encoding(
        self, encoding: np.ndarray, box: BoundingBox
    ) -> FaceResult:
        """
        Find the closest known encoding; return a :class:`FaceResult`.

        Confidence is derived as ``1 - (distance / tolerance)`` clamped to [0, 1].
        """
        if not self._known_encodings:
            return FaceResult(
                box=box,
                name=_UNKNOWN_LABEL,
                confidence=0.0,
                encoding=encoding,
            )

        distances = face_recognition.face_distance(self._known_encodings, encoding)
        best_idx = int(np.argmin(distances))
        best_dist = float(distances[best_idx])

        if best_dist <= self._tolerance:
            name = self._known_names[best_idx]
            # Scale confidence: 0 distance → 1.0, tolerance distance → 0.0
            confidence = float(np.clip(1.0 - best_dist / self._tolerance, 0.0, 1.0))
        else:
            name = _UNKNOWN_LABEL
            confidence = 0.0

        return FaceResult(
            box=box,
            name=name,
            confidence=confidence,
            encoding=encoding,
        )

    # ------------------------------------------------------------------
    # Model bootstrap
    # ------------------------------------------------------------------

    def _ensure_models(self) -> None:
        """Download DNN model files if they are missing."""
        _MODELS_DIR.mkdir(parents=True, exist_ok=True)
        self._maybe_download(_PROTOTXT_PATH, _PROTOTXT_URL)
        self._maybe_download(_CAFFEMODEL_PATH, _CAFFEMODEL_URL)

    @staticmethod
    def _maybe_download(dest: Path, url: str) -> None:
        if dest.exists():
            return
        log.info("Downloading %s …", dest.name)
        try:
            urllib.request.urlretrieve(url, dest)  # nosec: fixed internal URL
            log.info("Downloaded %s", dest)
        except Exception as exc:
            log.error("Could not download %s: %s", dest.name, exc)

    def _load_net(self) -> None:
        """Load the Caffe DNN model into OpenCV."""
        if not _PROTOTXT_PATH.exists() or not _CAFFEMODEL_PATH.exists():
            log.warning(
                "DNN model files missing — face detection will be disabled. "
                "Check your internet connection and restart."
            )
            self._net = None
            return
        try:
            self._net = cv2.dnn.readNetFromCaffe(
                str(_PROTOTXT_PATH), str(_CAFFEMODEL_PATH)
            )
            log.info("DNN face detector loaded.")
        except cv2.error as exc:
            log.error("Failed to load DNN model: %s", exc)
            self._net = None
