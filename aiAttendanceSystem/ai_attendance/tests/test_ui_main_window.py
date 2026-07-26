"""
tests/test_ui_main_window.py
============================
UI-level smoke tests for MainWindow.

All camera, recognizer, scheduler, and emotion-detector subsystems are
mocked so these tests run without a physical camera or GPU.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch, PropertyMock

import pytest


# ---------------------------------------------------------------------------
# Skip guard — requires QApplication
# ---------------------------------------------------------------------------
pytest.importorskip("PySide6", reason="PySide6 not installed")

from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt
import sys

# Ensure one QApplication exists for the entire module
_app = QApplication.instance() or QApplication(sys.argv)


# ---------------------------------------------------------------------------
# Patching helpers
# ---------------------------------------------------------------------------

PATCHES = [
    patch("src.ui.main_window.FaceRecognizer"),
    patch("src.ui.main_window.EmotionDetector"),
    patch("src.ui.main_window.AttendanceScheduler"),
    patch("src.ui.camera_widget.CameraThread"),
    patch("src.core.config_manager._instance", None),  # reset singleton
]


def make_window():
    """Create a MainWindow with all IO-heavy subsystems mocked."""
    mocks = [p.start() for p in PATCHES]

    # Patch CameraWidget.start_camera to be a no-op
    with patch("src.ui.main_window.CameraWidget.start_camera"):
        from src.ui.main_window import MainWindow
        win = MainWindow()

    return win, mocks


def stop_patches(mocks):
    for p in PATCHES:
        try:
            p.stop()
        except RuntimeError:
            pass


# ---------------------------------------------------------------------------
# Smoke tests
# ---------------------------------------------------------------------------

class TestMainWindowSmoke:
    def setup_method(self):
        # Reload module to reset any global state
        import importlib
        import src.ui.main_window as mw_mod
        importlib.reload(mw_mod)

    @patch("src.ui.camera_widget.CameraThread")
    @patch("src.ui.main_window.FaceRecognizer")
    @patch("src.ui.main_window.EmotionDetector")
    @patch("src.ui.main_window.AttendanceScheduler")
    @patch("src.ui.main_window.CameraWidget.start_camera")
    def test_window_created(self, mock_cam, mock_sched, mock_emo, mock_rec, mock_thread):
        from src.ui.main_window import MainWindow
        win = MainWindow()
        assert win is not None
        assert win.windowTitle() == "AI Attendance System"
        win.close()

    @patch("src.ui.camera_widget.CameraThread")
    @patch("src.ui.main_window.FaceRecognizer")
    @patch("src.ui.main_window.EmotionDetector")
    @patch("src.ui.main_window.AttendanceScheduler")
    @patch("src.ui.main_window.CameraWidget.start_camera")
    def test_toolbar_actions_present(self, mock_cam, mock_sched, mock_emo, mock_rec, mock_thread):
        from src.ui.main_window import MainWindow
        win = MainWindow()
        action_texts = [a.text() for a in win.findChildren(type(win._act_start))]
        assert any("Start" in t for t in action_texts)
        assert any("Stop" in t for t in action_texts)
        assert any("Export" in t for t in action_texts)
        assert any("Settings" in t for t in action_texts)
        win.close()

    @patch("src.ui.camera_widget.CameraThread")
    @patch("src.ui.main_window.FaceRecognizer")
    @patch("src.ui.main_window.EmotionDetector")
    @patch("src.ui.main_window.AttendanceScheduler")
    @patch("src.ui.main_window.CameraWidget.start_camera")
    def test_start_enables_stop_disables_start(self, mock_cam, mock_sched, mock_emo, mock_rec, mock_thread):
        from src.ui.main_window import MainWindow
        win = MainWindow()
        assert win._act_start.isEnabled()
        assert not win._act_stop.isEnabled()

        win._on_start()

        assert not win._act_start.isEnabled()
        assert win._act_stop.isEnabled()
        win.close()

    @patch("src.ui.camera_widget.CameraThread")
    @patch("src.ui.main_window.FaceRecognizer")
    @patch("src.ui.main_window.EmotionDetector")
    @patch("src.ui.main_window.AttendanceScheduler")
    @patch("src.ui.main_window.CameraWidget.start_camera")
    def test_stop_re_enables_start(self, mock_cam, mock_sched, mock_emo, mock_rec, mock_thread):
        from src.ui.main_window import MainWindow
        win = MainWindow()
        win._on_start()
        win._on_stop()
        assert win._act_start.isEnabled()
        assert not win._act_stop.isEnabled()
        win.close()

    @patch("src.ui.camera_widget.CameraThread")
    @patch("src.ui.main_window.FaceRecognizer")
    @patch("src.ui.main_window.EmotionDetector")
    @patch("src.ui.main_window.AttendanceScheduler")
    @patch("src.ui.main_window.CameraWidget.start_camera")
    def test_detection_results_recorded_during_session(self, mock_cam, mock_sched, mock_emo, mock_rec, mock_thread):
        from src.ui.main_window import MainWindow
        from src.core.face_recognizer import FaceResult
        win = MainWindow()
        win._on_start()

        results = [
            FaceResult(box=(10, 90, 90, 10), name="Alice", confidence=0.9),
        ]
        win._on_detection_results(results)

        assert win._att_manager.record_count() == 1
        win.close()

    @patch("src.ui.camera_widget.CameraThread")
    @patch("src.ui.main_window.FaceRecognizer")
    @patch("src.ui.main_window.EmotionDetector")
    @patch("src.ui.main_window.AttendanceScheduler")
    @patch("src.ui.main_window.CameraWidget.start_camera")
    def test_unknown_face_not_recorded(self, mock_cam, mock_sched, mock_emo, mock_rec, mock_thread):
        from src.ui.main_window import MainWindow
        from src.core.face_recognizer import FaceResult
        win = MainWindow()
        win._on_start()

        results = [
            FaceResult(box=(10, 90, 90, 10), name="Unknown", confidence=0.0),
        ]
        win._on_detection_results(results)

        assert win._att_manager.record_count() == 0
        win.close()

    @patch("src.ui.camera_widget.CameraThread")
    @patch("src.ui.main_window.FaceRecognizer")
    @patch("src.ui.main_window.EmotionDetector")
    @patch("src.ui.main_window.AttendanceScheduler")
    @patch("src.ui.main_window.CameraWidget.start_camera")
    def test_close_event_stops_recording(self, mock_cam, mock_sched, mock_emo, mock_rec, mock_thread):
        from src.ui.main_window import MainWindow
        win = MainWindow()
        win._on_start()
        assert win._recording

        win.close()
        assert not win._recording
