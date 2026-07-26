"""
Age estimation module for DrowsyGuard.

Uses DeepFace to estimate the age of a face region. Results are cached
per bounding box position to avoid running expensive inference on every
frame when the face region hasn't changed significantly.
"""

import logging
import threading
from typing import Dict, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Cache entries expire after this many frames of activity
_CACHE_TTL_FRAMES = 30


class AgeEstimator:
    """
    Estimates the age of a face crop using DeepFace.

    Runs synchronously by default. Maintains an LRU-style cache keyed on
    bounding box coordinates to avoid redundant inference.
    Falls back gracefully if DeepFace is unavailable.
    """

    def __init__(self) -> None:
        """Initialise the age estimator and attempt to import DeepFace."""
        self._deepface_available = False
        self._lock = threading.Lock()
        # Cache: {bbox_key -> (age, ttl)}
        self._cache: Dict[str, Tuple[Optional[int], int]] = {}
        self._frame_counter = 0
        self._init_deepface()

    def _init_deepface(self) -> None:
        """Attempt to import DeepFace and warm up the age model."""
        try:
            import deepface  # noqa: F401  type: ignore

            self._deepface_available = True
            logger.info("AgeEstimator: DeepFace available")
        except Exception as exc:
            logger.warning("DeepFace not available (%s); age will show 'N/A'", exc)

    def estimate(self, rgb_frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> Optional[int]:
        """
        Estimate age for the face region described by bbox.

        Args:
            rgb_frame: Full RGB frame as a numpy array.
            bbox:      (x, y, w, h) bounding box of the face in pixels.

        Returns:
            Estimated age as an integer, or None if estimation failed.
        """
        self._frame_counter += 1
        cache_key = self._bbox_key(bbox)

        # Return cached result if still valid
        with self._lock:
            if cache_key in self._cache:
                age, ttl = self._cache[cache_key]
                if self._frame_counter - ttl < _CACHE_TTL_FRAMES:
                    return age

        age = self._run_deepface(rgb_frame, bbox)

        with self._lock:
            self._cache[cache_key] = (age, self._frame_counter)
            # Evict old entries
            stale = [
                k for k, (_, ttl) in self._cache.items()
                if self._frame_counter - ttl >= _CACHE_TTL_FRAMES * 2
            ]
            for k in stale:
                del self._cache[k]

        return age

    def _run_deepface(
        self, rgb_frame: np.ndarray, bbox: Tuple[int, int, int, int]
    ) -> Optional[int]:
        """
        Crop the face region and run DeepFace age analysis.

        Args:
            rgb_frame: Full RGB frame.
            bbox:      (x, y, w, h) bounding box.

        Returns:
            Estimated age as integer, or None on failure.
        """
        if not self._deepface_available:
            return None

        x, y, w, h = bbox
        h_frame, w_frame = rgb_frame.shape[:2]

        # Clamp bbox to frame bounds
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(w_frame, x + w)
        y2 = min(h_frame, y + h)

        if x2 <= x1 or y2 <= y1 or (x2 - x1) < 20 or (y2 - y1) < 20:
            logger.debug("Face crop too small for age estimation")
            return None

        try:
            import cv2  # type: ignore
            from deepface import DeepFace  # type: ignore

            crop_rgb = rgb_frame[y1:y2, x1:x2]
            crop_bgr = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR)

            result = DeepFace.analyze(
                img_path=crop_bgr,
                actions=["age"],
                enforce_detection=False,
                silent=True,
            )
            # Result can be a list or a dict depending on DeepFace version
            if isinstance(result, list):
                result = result[0]
            age = int(result.get("age", 0))
            logger.debug("Age estimated: %d", age)
            return age
        except Exception as exc:
            logger.debug("Age estimation failed: %s", exc)
            return None

    @staticmethod
    def _bbox_key(bbox: Tuple[int, int, int, int]) -> str:
        """
        Generate a cache key from a bounding box, rounded to 10-pixel buckets.

        Args:
            bbox: (x, y, w, h) bounding box.

        Returns:
            String key.
        """
        rounded = tuple(round(v / 10) * 10 for v in bbox)
        return str(rounded)
