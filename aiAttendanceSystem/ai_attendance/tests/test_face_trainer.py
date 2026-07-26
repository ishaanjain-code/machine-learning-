"""
tests/test_face_trainer.py
==========================
Unit tests for src/core/face_trainer.py

These tests mock face_recognition and cv2 so no real images or GPU are needed.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# face_recognition requires compiled dlib; skip entire module if absent
pytest.importorskip(
    "face_recognition",
    reason="face_recognition / dlib not installed — install cmake then: pip install face-recognition",
)

from src.core.face_trainer import FaceTrainer, TrainingError, load_encodings


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_dataset(tmp_dir: Path, people: dict[str, int]) -> Path:
    """
    Create a fake dataset structure.

    people = {"Alice": 2, "Bob": 3}  → 2 images for Alice, 3 for Bob
    """
    ds = tmp_dir / "dataset"
    for name, count in people.items():
        person_dir = ds / name
        person_dir.mkdir(parents=True)
        for i in range(count):
            (person_dir / f"img{i}.jpg").write_bytes(b"\xff\xd8\xff")  # minimal JPEG header
    return ds


def _fake_encoding() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.random(128).astype(np.float64)


# ---------------------------------------------------------------------------
# TrainingError paths
# ---------------------------------------------------------------------------

class TestTrainingErrors:
    def test_missing_dataset_raises(self, tmp_dir):
        trainer = FaceTrainer(
            dataset_dir=tmp_dir / "nonexistent",
            encodings_path=tmp_dir / "enc.pkl",
        )
        with pytest.raises(TrainingError, match="Dataset directory not found"):
            trainer.train()

    def test_empty_dataset_raises(self, tmp_dir):
        ds = tmp_dir / "dataset"
        ds.mkdir()
        trainer = FaceTrainer(dataset_dir=ds, encodings_path=tmp_dir / "enc.pkl")
        with pytest.raises(TrainingError, match="No person sub-folders"):
            trainer.train()

    def test_no_images_in_dataset_raises(self, tmp_dir):
        ds = tmp_dir / "dataset"
        (ds / "Alice").mkdir(parents=True)  # empty sub-folder
        trainer = FaceTrainer(dataset_dir=ds, encodings_path=tmp_dir / "enc.pkl")
        with pytest.raises(TrainingError, match="No valid images"):
            trainer.train()


# ---------------------------------------------------------------------------
# Successful training (mocked)
# ---------------------------------------------------------------------------

class TestTrainSuccess:
    @patch("src.core.face_trainer.face_recognition.face_encodings")
    @patch("src.core.face_trainer.face_recognition.face_locations")
    @patch("src.core.face_trainer.cv2.cvtColor")
    @patch("src.core.face_trainer.cv2.imread")
    def test_train_produces_pickle(
        self, mock_imread, mock_cvt, mock_locs, mock_encs, tmp_dir
    ):
        ds = _make_dataset(tmp_dir, {"Alice": 2, "Bob": 1})
        enc_path = tmp_dir / "enc.pkl"

        mock_imread.return_value = np.zeros((100, 100, 3), dtype=np.uint8)
        mock_cvt.return_value = np.zeros((100, 100, 3), dtype=np.uint8)
        mock_locs.return_value = [(10, 90, 90, 10)]
        mock_encs.return_value = [_fake_encoding()]

        trainer = FaceTrainer(dataset_dir=ds, encodings_path=enc_path)
        data = trainer.train()

        assert enc_path.exists()
        assert len(data["names"]) == 3          # 2 Alice + 1 Bob
        assert set(data["names"]) == {"Alice", "Bob"}
        assert len(data["encodings"]) == 3
        assert "trained_at" in data

    @patch("src.core.face_trainer.face_recognition.face_encodings")
    @patch("src.core.face_trainer.face_recognition.face_locations")
    @patch("src.core.face_trainer.cv2.cvtColor")
    @patch("src.core.face_trainer.cv2.imread")
    def test_progress_callback_called(
        self, mock_imread, mock_cvt, mock_locs, mock_encs, tmp_dir
    ):
        ds = _make_dataset(tmp_dir, {"Alice": 3})
        enc_path = tmp_dir / "enc.pkl"

        mock_imread.return_value = np.zeros((100, 100, 3), dtype=np.uint8)
        mock_cvt.return_value = np.zeros((100, 100, 3), dtype=np.uint8)
        mock_locs.return_value = [(10, 90, 90, 10)]
        mock_encs.return_value = [_fake_encoding()]

        calls = []
        trainer = FaceTrainer(
            dataset_dir=ds,
            encodings_path=enc_path,
            progress_callback=lambda c, t, n: calls.append((c, t, n)),
        )
        trainer.train()

        assert len(calls) == 3
        assert calls[0] == (1, 3, "Alice")
        assert calls[2] == (3, 3, "Alice")

    @patch("src.core.face_trainer.face_recognition.face_encodings")
    @patch("src.core.face_trainer.face_recognition.face_locations")
    @patch("src.core.face_trainer.cv2.cvtColor")
    @patch("src.core.face_trainer.cv2.imread")
    def test_unreadable_images_skipped(
        self, mock_imread, mock_cvt, mock_locs, mock_encs, tmp_dir
    ):
        ds = _make_dataset(tmp_dir, {"Alice": 2})
        enc_path = tmp_dir / "enc.pkl"

        # First image unreadable, second ok
        mock_imread.side_effect = [None, np.zeros((100, 100, 3), dtype=np.uint8)]
        mock_cvt.return_value = np.zeros((100, 100, 3), dtype=np.uint8)
        mock_locs.return_value = [(10, 90, 90, 10)]
        mock_encs.return_value = [_fake_encoding()]

        trainer = FaceTrainer(dataset_dir=ds, encodings_path=enc_path)
        data = trainer.train()
        assert len(data["encodings"]) == 1

    @patch("src.core.face_trainer.face_recognition.face_encodings")
    @patch("src.core.face_trainer.face_recognition.face_locations")
    @patch("src.core.face_trainer.cv2.cvtColor")
    @patch("src.core.face_trainer.cv2.imread")
    def test_no_face_in_image_skipped(
        self, mock_imread, mock_cvt, mock_locs, mock_encs, tmp_dir
    ):
        ds = _make_dataset(tmp_dir, {"Alice": 2})
        enc_path = tmp_dir / "enc.pkl"

        mock_imread.return_value = np.zeros((100, 100, 3), dtype=np.uint8)
        mock_cvt.return_value = np.zeros((100, 100, 3), dtype=np.uint8)
        # First image: no face. Second: one face.
        mock_locs.side_effect = [[], [(10, 90, 90, 10)]]
        mock_encs.return_value = [_fake_encoding()]

        trainer = FaceTrainer(dataset_dir=ds, encodings_path=enc_path)
        data = trainer.train()
        assert len(data["encodings"]) == 1


# ---------------------------------------------------------------------------
# Pickle persistence
# ---------------------------------------------------------------------------

class TestPicklePersistence:
    @patch("src.core.face_trainer.face_recognition.face_encodings")
    @patch("src.core.face_trainer.face_recognition.face_locations")
    @patch("src.core.face_trainer.cv2.cvtColor")
    @patch("src.core.face_trainer.cv2.imread")
    def test_pickle_reloadable(
        self, mock_imread, mock_cvt, mock_locs, mock_encs, tmp_dir
    ):
        ds = _make_dataset(tmp_dir, {"TestPerson": 1})
        enc_path = tmp_dir / "enc.pkl"

        mock_imread.return_value = np.zeros((100, 100, 3), dtype=np.uint8)
        mock_cvt.return_value = np.zeros((100, 100, 3), dtype=np.uint8)
        mock_locs.return_value = [(10, 90, 90, 10)]
        mock_encs.return_value = [_fake_encoding()]

        trainer = FaceTrainer(dataset_dir=ds, encodings_path=enc_path)
        trainer.train()

        names, encs = load_encodings(enc_path)
        assert names == ["TestPerson"]
        assert len(encs) == 1
        assert encs[0].shape == (128,)


# ---------------------------------------------------------------------------
# load_encodings edge cases
# ---------------------------------------------------------------------------

class TestLoadEncodings:
    def test_missing_file_returns_empty(self, tmp_dir):
        names, encs = load_encodings(tmp_dir / "nonexistent.pkl")
        assert names == []
        assert encs == []

    def test_corrupt_pickle_returns_empty(self, tmp_dir):
        bad = tmp_dir / "bad.pkl"
        bad.write_bytes(b"NOT PICKLE DATA @@@")
        names, encs = load_encodings(bad)
        assert names == []
        assert encs == []

    def test_get_known_names_empty_without_file(self, tmp_dir):
        trainer = FaceTrainer(
            dataset_dir=tmp_dir / "ds",
            encodings_path=tmp_dir / "missing.pkl",
        )
        assert trainer.get_known_names() == []
