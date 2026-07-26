"""
src/core/emotion_detector.py
============================
Lightweight emotion detection using DeepFace.

Design choices:
- DeepFace is initialised lazily to avoid slowing application startup.
- Each call crops only the face ROI (not the whole frame) for speed.
- Falls back to "neutral" on any error so the rest of the pipeline is
  never blocked by an emotion inference failure.
- Backend: "opencv" (fastest, no GPU required).  The backend is
  configurable for users with compatible hardware.

Detected emotion labels (FER-2013 classes):
    angry, disgust, fear, happy, sad, surprise, neutral
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from src.core.logger import get_logger
from src.utils.image_utils import BGR, BoundingBox

log = get_logger(__name__)

# Fallback returned when detection fails or is disabled
_FALLBACK_EMOTION = "neutral"

# DeepFace backend: "opencv" is CPU-fast; "retinaface" is more accurate
_DEFAULT_BACKEND = "opencv"

# Minimum face crop dimension (px) — skip detection on tiny faces
_MIN_FACE_PX = 40


class EmotionDetector:
    """
    Detect emotion for a single face ROI extracted from a BGR frame.

    Parameters
    ----------
    backend:
        DeepFace detector backend name.
    enabled:
        If ``False``, :meth:`detect` always returns the fallback emotion
        immediately without importing DeepFace.  Useful for testing or
        low-resource environments.
    """

    def __init__(
        self,
        backend: str = _DEFAULT_BACKEND,
        enabled: bool = True,
    ) -> None:
        self._backend = backend
        self._enabled = enabled
        self._deepface = None   # lazy import

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, frame: BGR, box: BoundingBox) -> str:
        """
        Return the dominant emotion for the face described by *box*.

        Parameters
        ----------
        frame:
            Full BGR frame.
        box:
            ``(top, right, bottom, left)`` bounding box (dlib convention).

        Returns
        -------
        str
            Emotion label (lower-case), e.g. ``"happy"``.
            Returns ``"neutral"`` on any failure.
        """
        if not self._enabled:
            return _FALLBACK_EMOTION

        roi = self._crop_roi(frame, box)
        if roi is None:
            return _FALLBACK_EMOTION

        df = self._get_deepface()
        if df is None:
            return _FALLBACK_EMOTION

        try:
            results = df.analyze(
                img_path=roi,
                actions=["emotion"],
                enforce_detection=False,
                detector_backend=self._backend,
                silent=True,
            )
            # DeepFace returns a list when multiple faces found
            if isinstance(results, list):
                results = results[0]
            emotion: str = results.get("dominant_emotion", _FALLBACK_EMOTION)
            return emotion.lower()
        except Exception as exc:
            log.debug("Emotion detection failed: %s", exc)
            return _FALLBACK_EMOTION

    def set_enabled(self, enabled: bool) -> None:
        """Enable or disable emotion detection at runtime."""
        self._enabled = enabled

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _crop_roi(frame: BGR, box: BoundingBox) -> Optional[np.ndarray]:
        """
        Crop and return the face ROI; ``None`` if the crop is too small.
        """
        top, right, bottom, left = box
        h, w = frame.shape[:2]

        t = max(0, top)
        b = min(h, bottom)
        l = max(0, left)
        r = min(w, right)

        if (b - t) < _MIN_FACE_PX or (r - l) < _MIN_FACE_PX:
            return None

        roi = frame[t:b, l:r]
        if roi.size == 0:
            return None
        return roi

    def _get_deepface(self):
        """Lazy-load DeepFace to avoid slow import at startup."""
        if self._deepface is not None:
            return self._deepface
        try:
            import deepface as df_module
            from deepface import DeepFace
            self._deepface = DeepFace
            log.debug("DeepFace loaded successfully.")
            return self._deepface
        except ImportError:
            log.warning(
                "deepface is not installed — emotion detection disabled. "
                "Install it with: pip install deepface"
            )
            self._enabled = False
            return None
        except Exception as exc:
            log.warning("Could not initialise DeepFace: %s", exc)
            self._enabled = False
            return None
