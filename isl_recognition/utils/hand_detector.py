"""Hand detection module using MediaPipe for ISL Recognition System.

Wraps MediaPipe Hands solution to detect hand landmarks and extract
hand region-of-interest (ROI) for downstream classification.
"""

from typing import Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np


class HandDetector:
    """Detects hand landmarks and extracts ROI using MediaPipe Hands.

    Provides methods to process frames, draw landmark overlays,
    and crop the hand region for model inference.
    """

    def __init__(
        self,
        max_num_hands: int = 1,
        min_detection_confidence: float = 0.7,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        """Initialize HandDetector with MediaPipe configuration.

        Args:
            max_num_hands: Maximum number of hands to detect.
            min_detection_confidence: Minimum confidence for detection.
            min_tracking_confidence: Minimum confidence for tracking.
        """
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        self.hands = self.mp_hands.Hands(
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            static_image_mode=False,
        )
        self.hands_static = self.mp_hands.Hands(
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            static_image_mode=True,
        )

    def process_frame(
        self, frame: np.ndarray
    ) -> Tuple[np.ndarray, Optional[object]]:
        """Process a video frame to detect hand landmarks.

        Args:
            frame: BGR image array from webcam.

        Returns:
            Tuple of (annotated frame, MediaPipe results object).
            Results is None if processing fails.
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self.hands.process(rgb)
        rgb.flags.writeable = True
        annotated = frame.copy()

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                self.mp_drawing.draw_landmarks(
                    annotated,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_drawing_styles.get_default_hand_landmarks_style(),
                    self.mp_drawing_styles.get_default_hand_connections_style(),
                )
        return annotated, results

    def process_image(
        self, image: np.ndarray
    ) -> Tuple[np.ndarray, Optional[object]]:
        """Process a static image to detect hand landmarks.

        Args:
            image: BGR image array from file upload.

        Returns:
            Tuple of (annotated image, MediaPipe results object).
        """
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.hands_static.process(rgb)
        annotated = image.copy()

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                self.mp_drawing.draw_landmarks(
                    annotated,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_drawing_styles.get_default_hand_landmarks_style(),
                    self.mp_drawing_styles.get_default_hand_connections_style(),
                )
        return annotated, results

    def extract_roi(
        self,
        frame: np.ndarray,
        results: object,
        target_size: Tuple[int, int] = (224, 224),
        padding: float = 0.2,
    ) -> Optional[np.ndarray]:
        """Extract and resize the hand region of interest from a frame.

        Args:
            frame: BGR image array.
            results: MediaPipe hand detection results.
            target_size: Output size (width, height) for the ROI.
            padding: Fractional padding added around the bounding box.

        Returns:
            Resized RGB numpy array of the hand ROI, or None if no hand found.
        """
        if not results or not results.multi_hand_landmarks:
            return None

        h, w = frame.shape[:2]
        landmarks = results.multi_hand_landmarks[0]

        xs = [lm.x for lm in landmarks.landmark]
        ys = [lm.y for lm in landmarks.landmark]

        x_min = max(0, int((min(xs) - padding) * w))
        x_max = min(w, int((max(xs) + padding) * w))
        y_min = max(0, int((min(ys) - padding) * h))
        y_max = min(h, int((max(ys) + padding) * h))

        if x_max <= x_min or y_max <= y_min:
            return None

        roi = frame[y_min:y_max, x_min:x_max]
        roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(roi_rgb, target_size)
        return resized

    def has_hand(self, results: Optional[object]) -> bool:
        """Check whether any hand was detected in results.

        Args:
            results: MediaPipe hand detection results.

        Returns:
            True if at least one hand was detected.
        """
        if results is None:
            return False
        return bool(results.multi_hand_landmarks)

    def close(self) -> None:
        """Release MediaPipe resources."""
        self.hands.close()
        self.hands_static.close()
