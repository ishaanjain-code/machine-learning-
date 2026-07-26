"""ISL model predictor for inference on hand ROI images.

Loads the trained Keras model and label map, runs inference,
and returns class predictions with confidence scores.
"""

import json
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np


class ISLPredictor:
    """Runs inference using the trained ISL recognition model.

    Loads a Keras .h5 model and corresponding label map JSON,
    preprocesses input arrays, and returns top-1 predictions.
    """

    def __init__(
        self,
        model_path: str = "models/isl_model.h5",
        label_map_path: str = "models/label_map.json",
    ) -> None:
        """Initialize predictor with paths to model and label map.

        Args:
            model_path: Path to the trained Keras .h5 model file.
            label_map_path: Path to the JSON label map file.
        """
        self.model_path = model_path
        self.label_map_path = label_map_path
        self.model = None
        self.label_map: Dict[int, str] = {}
        self._last_inference_ms: float = 0.0

    def load_model(self) -> bool:
        """Load the Keras model and label map from disk.

        Returns:
            True if both files loaded successfully, False otherwise.
        """
        if not os.path.exists(self.model_path):
            return False

        if not os.path.exists(self.label_map_path):
            return False

        try:
            # Import TensorFlow/Keras only when needed
            import tensorflow as tf  # noqa: F401
            from tensorflow import keras

            self.model = keras.models.load_model(self.model_path)

            with open(self.label_map_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            # Keys may be strings in JSON; convert to int
            self.label_map = {int(k): v for k, v in raw.items()}
            return True
        except Exception:
            self.model = None
            return False

    def predict(
        self, roi: np.ndarray
    ) -> Optional[Tuple[str, float, List[Tuple[str, float]]]]:
        """Run inference on a preprocessed hand ROI array.

        Args:
            roi: RGB numpy array of shape (224, 224, 3), uint8 or float.

        Returns:
            Tuple of (top_label, confidence, top5_list) where top5_list
            contains (label, confidence) pairs. Returns None if model
            is not loaded or inference fails.
        """
        if self.model is None or not self.label_map:
            return None

        try:
            img = roi.astype(np.float32) / 255.0
            img = np.expand_dims(img, axis=0)  # (1, 224, 224, 3)

            start = time.perf_counter()
            preds = self.model.predict(img, verbose=0)[0]
            self._last_inference_ms = (time.perf_counter() - start) * 1000

            top_idx = int(np.argmax(preds))
            top_conf = float(preds[top_idx])
            top_label = self.label_map.get(top_idx, str(top_idx))

            # Build sorted top-5 list
            sorted_indices = np.argsort(preds)[::-1][:5]
            top5 = [
                (self.label_map.get(int(i), str(i)), float(preds[i]))
                for i in sorted_indices
            ]

            return top_label, top_conf, top5
        except Exception:
            return None

    @property
    def last_inference_ms(self) -> float:
        """Return inference time of the last predict() call in milliseconds.

        Returns:
            Float milliseconds of last inference, 0 if not yet called.
        """
        return self._last_inference_ms

    def is_loaded(self) -> bool:
        """Check whether the model is loaded and ready for inference.

        Returns:
            True if model and label map are loaded.
        """
        return self.model is not None and bool(self.label_map)

    def get_all_labels(self) -> List[str]:
        """Return all class labels in index order.

        Returns:
            List of label strings ordered by class index.
        """
        if not self.label_map:
            return []
        max_idx = max(self.label_map.keys())
        return [self.label_map.get(i, str(i)) for i in range(max_idx + 1)]