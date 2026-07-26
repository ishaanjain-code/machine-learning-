"""
src/core/face_trainer.py
========================
Encode face images from the dataset directory and persist the encodings.

Dataset layout expected::

    dataset/
        Alice Smith/
            photo1.jpg
            photo2.png
            ...
        Bob Jones/
            img1.jpeg
            ...

Each sub-directory name becomes the person's display name.
At least one valid face must be found per person.

Output: ``models/encodings.pkl``

Pickle schema::

    {
        "names":     ["Alice Smith", "Alice Smith", "Bob Jones", ...],
        "encodings": [<128-d ndarray>, <128-d ndarray>, ...],
        "trained_at": "<ISO-8601 timestamp>"
    }
"""

from __future__ import annotations

import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional, Sequence

import cv2
import face_recognition
import numpy as np

from src.core.logger import get_logger
from src.utils.validators import sanitise_path

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = _ROOT / "dataset"
ENCODINGS_PATH = _ROOT / "models" / "encodings.pkl"

# Supported image extensions
_IMG_EXTS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
)

# dlib HOG model is fast; "cnn" is more accurate but GPU-beneficial
_DETECTION_MODEL = "hog"


class TrainingError(RuntimeError):
    """Raised when the training process cannot complete."""


class FaceTrainer:
    """
    Encode all faces in *dataset_dir* and write a pickle to *encodings_path*.

    Parameters
    ----------
    dataset_dir:
        Root of the labelled image dataset.
    encodings_path:
        Destination for the serialised encodings.
    detection_model:
        ``"hog"`` (CPU, default) or ``"cnn"`` (GPU-accelerated).
    progress_callback:
        Optional callable receiving ``(current: int, total: int, name: str)``
        for progress reporting to a UI.
    """

    def __init__(
        self,
        dataset_dir: Path = DATASET_DIR,
        encodings_path: Path = ENCODINGS_PATH,
        detection_model: str = _DETECTION_MODEL,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> None:
        self._dataset_dir = sanitise_path(dataset_dir)
        self._encodings_path = sanitise_path(encodings_path)
        self._model = detection_model
        self._progress_cb = progress_callback

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train(self) -> dict:
        """
        Run the full encoding pipeline.

        Returns
        -------
        dict
            The encodings dict written to disk.

        Raises
        ------
        TrainingError
            If no valid faces are found or the dataset directory is missing.
        """
        if not self._dataset_dir.exists():
            raise TrainingError(
                f"Dataset directory not found: {self._dataset_dir}\n"
                "Create it and add labelled sub-folders of face images."
            )

        person_dirs = sorted(
            d for d in self._dataset_dir.iterdir() if d.is_dir()
        )

        if not person_dirs:
            raise TrainingError(
                f"No person sub-folders found in: {self._dataset_dir}"
            )

        image_paths: list[tuple[str, Path]] = []
        for person_dir in person_dirs:
            name = person_dir.name
            imgs = [
                p for p in person_dir.iterdir()
                if p.suffix.lower() in _IMG_EXTS
            ]
            if not imgs:
                log.warning("No images found for person: %s — skipping.", name)
                continue
            image_paths.extend((name, img) for img in imgs)

        if not image_paths:
            raise TrainingError(
                "No valid images found in any person sub-folder."
            )

        total = len(image_paths)
        log.info("Training on %d image(s) across %d person(s).", total, len(person_dirs))

        names: list[str] = []
        encodings: list[np.ndarray] = []
        skipped = 0

        for idx, (name, img_path) in enumerate(image_paths):
            if self._progress_cb:
                self._progress_cb(idx + 1, total, name)

            enc = self._encode_image(img_path, name)
            if enc is None:
                skipped += 1
                continue
            for e in enc:
                names.append(name)
                encodings.append(e)

        if not encodings:
            raise TrainingError(
                "No faces could be encoded from the dataset. "
                "Check that images contain clearly visible, front-facing faces."
            )

        log.info(
            "Encoding complete: %d face(s) encoded, %d image(s) skipped.",
            len(encodings),
            skipped,
        )

        result = {
            "names": names,
            "encodings": encodings,
            "trained_at": datetime.now(tz=timezone.utc).isoformat(),
        }
        self._persist(result)
        return result

    def get_known_names(self) -> list[str]:
        """
        Return a deduplicated sorted list of names in the saved encodings.

        Returns an empty list if no encodings file exists.
        """
        data = self._load_encodings()
        if data is None:
            return []
        return sorted(set(data.get("names", [])))

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _encode_image(
        self, img_path: Path, name: str
    ) -> Optional[list[np.ndarray]]:
        """
        Load *img_path*, detect faces, and return their 128-d encodings.

        Returns ``None`` if the image cannot be read or no face is found.
        """
        try:
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                log.warning("Cannot read image: %s", img_path)
                return None
            # face_recognition expects RGB
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        except Exception as exc:
            log.warning("Error loading %s: %s", img_path, exc)
            return None

        try:
            boxes = face_recognition.face_locations(rgb, model=self._model)
            if not boxes:
                log.warning("No face detected in %s (%s)", img_path.name, name)
                return None
            encs = face_recognition.face_encodings(rgb, boxes)
            if not encs:
                log.warning("Could not encode face in %s (%s)", img_path.name, name)
                return None
            return encs
        except Exception as exc:
            log.error("Encoding error for %s: %s", img_path, exc)
            return None

    def _persist(self, data: dict) -> None:
        """Write encoding dict to pickle, creating parent dirs as needed."""
        self._encodings_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._encodings_path.with_suffix(".tmp")
        try:
            with open(tmp, "wb") as fh:
                pickle.dump(data, fh, protocol=pickle.HIGHEST_PROTOCOL)
            import os
            os.replace(tmp, self._encodings_path)
            log.info("Encodings saved to %s", self._encodings_path)
        except OSError as exc:
            log.error("Failed to save encodings: %s", exc)
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            raise TrainingError(f"Could not write encodings: {exc}") from exc

    def _load_encodings(self) -> Optional[dict]:
        """Load and return the encodings pickle, or ``None`` on error."""
        if not self._encodings_path.exists():
            return None
        try:
            with open(self._encodings_path, "rb") as fh:
                return pickle.load(fh)  # nosec: controlled internal file
        except Exception as exc:
            log.warning("Could not load encodings: %s", exc)
            return None


# ---------------------------------------------------------------------------
# Convenience loader used by FaceRecognizer
# ---------------------------------------------------------------------------

def load_encodings(path: Path = ENCODINGS_PATH) -> tuple[list[str], list[np.ndarray]]:
    """
    Load the encodings pickle and return ``(names, encodings)``.

    Returns empty lists if the file does not exist or is corrupt.
    """
    if not path.exists():
        log.warning("Encodings file not found: %s — run training first.", path)
        return [], []
    try:
        with open(path, "rb") as fh:
            data: dict = pickle.load(fh)  # nosec: controlled internal file
        names: list[str] = data.get("names", [])
        encs: list[np.ndarray] = data.get("encodings", [])
        log.info(
            "Loaded %d encoding(s) for %d unique person(s) from %s",
            len(encs),
            len(set(names)),
            path,
        )
        return names, encs
    except Exception as exc:
        log.error("Failed to load encodings from %s: %s", path, exc)
        return [], []
