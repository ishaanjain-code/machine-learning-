"""
Face detection module for DrowsyGuard.

Uses MediaPipe Face Detection to locate all faces in a frame and
returns normalised bounding boxes and detection confidence scores.
"""

import logging
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class FaceDetector:
    """
    Detects human faces in RGB images using MediaPipe Face Detection.

    Supports detecting up to 6 persons per frame (short-range model).
    Falls back to an OpenCV Haar Cascade if MediaPipe is unavailable.
    """

    def __init__(self, min_confidence: float = 0.5) -> None:
        """
        Initialise the face detector.

        Args:
            min_confidence: Minimum detection confidence threshold (0–1).
        """
        self.min_confidence = min_confidence
        self.last_count: int = 0
        self._detector = None
        self._use_mediapipe = False
        self._opencv_cascade: Optional[Any] = None
        self._init_detector()

    def _init_detector(self) -> None:
        """Attempt to initialise MediaPipe Face Detection; fall back to OpenCV."""
        try:
            import mediapipe as mp  # type: ignore

            self._mp_face_detection = mp.solutions.face_detection
            self._detector = self._mp_face_detection.FaceDetection(
                model_selection=1,  # 1 = full-range model for up to ~5m distance
                min_detection_confidence=self.min_confidence,
            )
            self._use_mediapipe = True
            logger.info("FaceDetector: using MediaPipe Face Detection")
        except Exception as exc:  # pragma: no cover
            logger.warning("MediaPipe unavailable (%s); falling back to Haar Cascade", exc)
            self._init_haar_cascade()

    def _init_haar_cascade(self) -> None:
        """Load the OpenCV frontal face Haar Cascade as a fallback detector."""
        try:
            import cv2  # type: ignore

            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self._opencv_cascade = cv2.CascadeClassifier(cascade_path)
            if self._opencv_cascade.empty():
                raise RuntimeError("Haar cascade file not found")
            logger.info("FaceDetector: using OpenCV Haar Cascade (fallback)")
        except Exception as exc:
            logger.error("Could not load any face detector: %s", exc)

    def detect(self, rgb_frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Detect all faces in the given RGB frame.

        Args:
            rgb_frame: H×W×3 numpy array in RGB colour order.

        Returns:
            List of detection dicts, each containing:
                - ``bbox``: (x, y, w, h) in pixel coordinates.
                - ``confidence``: Detection confidence score (0–1).
                - ``id``: Temporary sequential ID for this frame.
        """
        if self._use_mediapipe:
            detections = self._detect_mediapipe(rgb_frame)
        elif self._opencv_cascade is not None:
            detections = self._detect_haar(rgb_frame)
        else:
            detections = []

        self.last_count = len(detections)
        return detections

    def _detect_mediapipe(self, rgb_frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Run MediaPipe Face Detection on an RGB frame.

        Args:
            rgb_frame: RGB numpy array.

        Returns:
            List of detection dicts.
        """
        h, w = rgb_frame.shape[:2]
        results = self._detector.process(rgb_frame)
        detections = []

        if results.detections:
            for idx, det in enumerate(results.detections):
                score = det.score[0] if det.score else 0.0
                bbox_norm = det.location_data.relative_bounding_box
                x = max(0, int(bbox_norm.xmin * w))
                y = max(0, int(bbox_norm.ymin * h))
                bw = min(int(bbox_norm.width * w), w - x)
                bh = min(int(bbox_norm.height * h), h - y)
                detections.append({"bbox": (x, y, bw, bh), "confidence": float(score), "id": idx})

        return detections

    def _detect_haar(self, rgb_frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Run OpenCV Haar Cascade detection on an RGB frame (converted to grey).

        Args:
            rgb_frame: RGB numpy array.

        Returns:
            List of detection dicts.
        """
        import cv2  # type: ignore

        grey = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2GRAY)
        faces = self._opencv_cascade.detectMultiScale(
            grey, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)
        )
        detections = []
        if len(faces):
            for idx, (x, y, fw, fh) in enumerate(faces):
                detections.append({"bbox": (int(x), int(y), int(fw), int(fh)), "confidence": 1.0, "id": idx})
        return detections

    def close(self) -> None:
        """Release MediaPipe resources."""
        if self._detector is not None and self._use_mediapipe:
            try:
                self._detector.close()
            except Exception:
                pass
