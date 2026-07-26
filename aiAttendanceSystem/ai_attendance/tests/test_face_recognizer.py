"""
tests/test_face_recognizer.py
=============================
Unit tests for src/core/face_recognizer.py

OpenCV DNN, face_recognition library, and model downloads are all mocked
so these tests run on any machine without GPU or internet access.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch, PropertyMock

import numpy as np
import pytest

# face_recognition requires compiled dlib; skip entire module if absent
pytest.importorskip(
    "face_recognition",
    reason="face_recognition / dlib not installed — install cmake then: pip install face-recognition",
)

from src.core.face_recognizer import FaceRecognizer, FaceResult, _UNKNOWN_LABEL


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _enc(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.random(128).astype(np.float64)


def _make_recognizer(known_names=None, known_encodings=None, tolerance=0.5):
    """
    Build a FaceRecognizer with mocked model loading and injected encodings.
    """
    with (
        patch.object(FaceRecognizer, "_ensure_models"),
        patch.object(FaceRecognizer, "_load_net"),
        patch.object(FaceRecognizer, "reload_encodings"),
    ):
        rec = FaceRecognizer(tolerance=tolerance)

    rec._known_names = known_names or []
    rec._known_encodings = known_encodings or []
    rec._net = MagicMock()
    return rec


# ---------------------------------------------------------------------------
# has_encodings / known_names
# ---------------------------------------------------------------------------

class TestProperties:
    def test_has_encodings_false_when_empty(self):
        rec = _make_recognizer()
        assert not rec.has_encodings

    def test_has_encodings_true_when_loaded(self):
        rec = _make_recognizer(["Alice"], [_enc()])
        assert rec.has_encodings

    def test_known_names_sorted_unique(self):
        rec = _make_recognizer(
            ["Bob", "Alice", "Alice"],
            [_enc(0), _enc(1), _enc(2)],
        )
        assert rec.known_names == ["Alice", "Bob"]


# ---------------------------------------------------------------------------
# _detect_faces
# ---------------------------------------------------------------------------

class TestDetectFaces:
    def test_returns_empty_on_none_frame(self):
        rec = _make_recognizer()
        assert rec.process_frame(None) == []

    def test_returns_empty_on_empty_frame(self):
        rec = _make_recognizer()
        assert rec.process_frame(np.zeros((0, 0, 3), dtype=np.uint8)) == []

    def test_returns_empty_when_no_net(self):
        rec = _make_recognizer()
        rec._net = None
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        assert rec.process_frame(frame) == []

    def test_dnn_below_confidence_threshold_ignored(self):
        rec = _make_recognizer(min_dnn_confidence=0.7)

        # Fake DNN output: one detection at 0.5 confidence (below threshold)
        det = np.zeros((1, 1, 1, 7), dtype=np.float32)
        det[0, 0, 0, 2] = 0.5   # confidence
        det[0, 0, 0, 3:7] = [0.1, 0.1, 0.9, 0.9]  # bbox

        rec._net.forward.return_value = det
        frame = np.zeros((300, 300, 3), dtype=np.uint8)

        with patch("src.core.face_recognizer.face_recognition.face_encodings", return_value=[]):
            results = rec.process_frame(frame)
        assert results == []

    def test_dnn_above_threshold_accepted(self):
        rec = _make_recognizer(
            known_names=["Alice"],
            known_encodings=[_enc(1)],
        )

        det = np.zeros((1, 1, 1, 7), dtype=np.float32)
        det[0, 0, 0, 2] = 0.95
        det[0, 0, 0, 3:7] = [0.1, 0.1, 0.9, 0.9]

        rec._net.forward.return_value = det
        frame = np.zeros((300, 300, 3), dtype=np.uint8)

        alice_enc = _enc(1)
        with patch("src.core.face_recognizer.face_recognition.face_encodings",
                   return_value=[alice_enc]):
            with patch("src.core.face_recognizer.face_recognition.face_distance",
                       return_value=np.array([0.2])):
                results = rec.process_frame(frame)

        assert len(results) == 1
        assert results[0].name == "Alice"
        assert results[0].is_known


# ---------------------------------------------------------------------------
# _match_encoding
# ---------------------------------------------------------------------------

class TestMatchEncoding:
    def test_unknown_when_no_encodings(self):
        rec = _make_recognizer()
        box = (10, 90, 90, 10)
        result = rec._match_encoding(_enc(0), box)
        assert result.name == _UNKNOWN_LABEL
        assert result.confidence == 0.0

    def test_match_below_tolerance_is_known(self):
        alice = _enc(1)
        rec = _make_recognizer(["Alice"], [alice], tolerance=0.5)
        box = (10, 90, 90, 10)

        with patch("src.core.face_recognizer.face_recognition.face_distance",
                   return_value=np.array([0.2])):
            result = rec._match_encoding(alice, box)

        assert result.name == "Alice"
        assert result.is_known
        assert 0.0 < result.confidence <= 1.0

    def test_match_above_tolerance_is_unknown(self):
        alice = _enc(1)
        rec = _make_recognizer(["Alice"], [alice], tolerance=0.5)
        box = (10, 90, 90, 10)

        with patch("src.core.face_recognizer.face_recognition.face_distance",
                   return_value=np.array([0.8])):
            result = rec._match_encoding(alice, box)

        assert result.name == _UNKNOWN_LABEL
        assert result.confidence == 0.0

    def test_confidence_is_1_at_zero_distance(self):
        alice = _enc(1)
        rec = _make_recognizer(["Alice"], [alice], tolerance=0.5)
        box = (10, 90, 90, 10)

        with patch("src.core.face_recognizer.face_recognition.face_distance",
                   return_value=np.array([0.0])):
            result = rec._match_encoding(alice, box)

        assert result.confidence == pytest.approx(1.0)

    def test_picks_closest_of_multiple_people(self):
        alice = _enc(1)
        bob   = _enc(2)
        rec   = _make_recognizer(["Alice", "Bob"], [alice, bob], tolerance=0.6)
        box   = (10, 90, 90, 10)
        probe = _enc(3)

        # Bob is closer
        with patch("src.core.face_recognizer.face_recognition.face_distance",
                   return_value=np.array([0.55, 0.30])):
            result = rec._match_encoding(probe, box)

        assert result.name == "Bob"

    def test_multiple_faces_returned(self):
        alice = _enc(1)
        rec   = _make_recognizer(["Alice"], [alice], tolerance=0.5)

        det = np.zeros((1, 1, 2, 7), dtype=np.float32)
        det[0, 0, 0, 2] = 0.95
        det[0, 0, 0, 3:7] = [0.1, 0.1, 0.4, 0.4]
        det[0, 0, 1, 2] = 0.92
        det[0, 0, 1, 3:7] = [0.5, 0.5, 0.9, 0.9]
        rec._net.forward.return_value = det

        frame = np.zeros((300, 300, 3), dtype=np.uint8)
        enc_pair = [_enc(1), _enc(2)]

        with patch("src.core.face_recognizer.face_recognition.face_encodings",
                   return_value=enc_pair):
            with patch("src.core.face_recognizer.face_recognition.face_distance",
                       side_effect=[np.array([0.2]), np.array([0.7])]):
                results = rec.process_frame(frame)

        assert len(results) == 2


# ---------------------------------------------------------------------------
# set_tolerance
# ---------------------------------------------------------------------------

class TestSetTolerance:
    def test_tolerance_updates(self):
        rec = _make_recognizer(tolerance=0.5)
        rec.set_tolerance(0.3)
        assert rec._tolerance == pytest.approx(0.3)


# ---------------------------------------------------------------------------
# FaceResult dataclass
# ---------------------------------------------------------------------------

class TestFaceResult:
    def test_is_known_true(self):
        r = FaceResult(box=(0, 1, 1, 0), name="Alice", confidence=0.9)
        assert r.is_known

    def test_is_known_false_for_unknown(self):
        r = FaceResult(box=(0, 1, 1, 0), name=_UNKNOWN_LABEL, confidence=0.0)
        assert not r.is_known
