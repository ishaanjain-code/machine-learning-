"""
src/ui/camera_widget.py
=======================
QWidget embedding a live camera feed with face recognition overlay.

Architecture
------------
- ``CameraThread`` (QThread) owns the OpenCV capture loop and the full
  inference pipeline (detection → recognition → emotion).
- Signals carry results back to the main thread; the widget only renders.
- The widget scales the frame to fill its allocated space while preserving
  the aspect ratio.

Signals emitted by CameraThread
--------------------------------
``frame_ready(QImage)``           — annotated frame for display
``detection_results(list)``       — list of FaceResult dicts for this frame
``error_occurred(str)``           — human-readable error message
``camera_opened(bool)``           — True once capture initialised
"""

from __future__ import annotations

import time
from typing import List, Optional

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal, Qt, QSize
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QLabel, QSizePolicy, QVBoxLayout, QWidget

from src.core.attendance_manager import AttendanceManager
from src.core.emotion_detector import EmotionDetector
from src.core.face_recognizer import FaceRecognizer, FaceResult
from src.core.logger import get_logger
from src.utils.image_utils import (
    bgr_to_qimage,
    draw_face_box,
    draw_status_banner,
)

log = get_logger(__name__)

_TARGET_FPS = 20
_FRAME_DELAY = 1.0 / _TARGET_FPS


# ---------------------------------------------------------------------------
# Camera capture + inference thread
# ---------------------------------------------------------------------------

class CameraThread(QThread):
    """
    Background thread that:
    1. Opens the camera via OpenCV.
    2. For each frame: detects faces → recognises → detects emotion.
    3. Annotates the frame and emits ``frame_ready``.
    4. Emits ``detection_results`` with structured results for attendance.
    """

    frame_ready        = Signal(QImage)
    detection_results  = Signal(list)   # List[FaceResult]
    error_occurred     = Signal(str)
    camera_opened      = Signal(bool)

    def __init__(
        self,
        camera_index: int = 0,
        frame_width: int = 1280,
        frame_height: int = 720,
        recognizer: Optional[FaceRecognizer] = None,
        emotion_detector: Optional[EmotionDetector] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._camera_index = camera_index
        self._frame_width  = frame_width
        self._frame_height = frame_height
        self._recognizer   = recognizer
        self._emotion_det  = emotion_detector

        self._running        = False
        self._recording      = False
        self._cap: Optional[cv2.VideoCapture] = None

    # ------------------------------------------------------------------
    # Control
    # ------------------------------------------------------------------

    def set_recording(self, recording: bool) -> None:
        """Toggle whether attendance events are emitted."""
        self._recording = recording

    def stop(self) -> None:
        """Request the thread to exit cleanly."""
        self._running = False

    # ------------------------------------------------------------------
    # QThread.run
    # ------------------------------------------------------------------

    def run(self) -> None:
        self._running = True
        self._cap = cv2.VideoCapture(self._camera_index)

        if not self._cap.isOpened():
            msg = f"Cannot open camera index {self._camera_index}."
            log.error(msg)
            self.error_occurred.emit(msg)
            self.camera_opened.emit(False)
            return

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self._frame_width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._frame_height)
        log.info(
            "Camera opened: index=%d, %dx%d",
            self._camera_index, self._frame_width, self._frame_height,
        )
        self.camera_opened.emit(True)

        frame_interval = _FRAME_DELAY
        last_time = time.monotonic()

        while self._running:
            loop_start = time.monotonic()
            ret, frame = self._cap.read()
            if not ret:
                log.warning("Camera read failed — frame skipped.")
                time.sleep(0.05)
                continue

            results: List[FaceResult] = []

            # Only run expensive inference every frame; recognition model
            # handles its own performance.
            if self._recognizer is not None:
                try:
                    results = self._recognizer.process_frame(frame)
                except Exception as exc:
                    log.debug("Recognition error: %s", exc)

            # Annotate frame
            for r in results:
                emotion = ""
                if self._emotion_det is not None:
                    try:
                        emotion = self._emotion_det.detect(frame, r.box)
                    except Exception:
                        emotion = "neutral"
                draw_face_box(
                    frame, r.box, r.name, r.confidence, emotion, r.is_known
                )

            now_str = time.strftime("%H:%M:%S")
            draw_status_banner(frame, f"{'Recording' if self._recording else 'Idle'}  |  {now_str}", self._recording)

            try:
                qimg = bgr_to_qimage(frame)
                self.frame_ready.emit(qimg)
            except Exception as exc:
                log.debug("Frame conversion error: %s", exc)

            if self._recording and results:
                self.detection_results.emit(results)

            # Pace to target FPS
            elapsed = time.monotonic() - loop_start
            sleep_for = frame_interval - elapsed
            if sleep_for > 0:
                time.sleep(sleep_for)

        if self._cap:
            self._cap.release()
            log.info("Camera released.")


# ---------------------------------------------------------------------------
# Camera widget
# ---------------------------------------------------------------------------

class CameraWidget(QWidget):
    """
    Display widget for the live annotated camera feed.

    Connects to :class:`CameraThread` and scales the received frames to
    fill the widget while preserving aspect ratio.
    """

    # Relay signal so main window can connect attendance logic
    detection_results = Signal(list)

    def __init__(
        self,
        camera_index: int = 0,
        frame_width: int = 1280,
        frame_height: int = 720,
        recognizer: Optional[FaceRecognizer] = None,
        emotion_detector: Optional[EmotionDetector] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)

        self._recognizer    = recognizer
        self._emotion_det   = emotion_detector
        self._camera_index  = camera_index
        self._frame_width   = frame_width
        self._frame_height  = frame_height
        self._thread: Optional[CameraThread] = None

        self._build_ui()

    # ------------------------------------------------------------------
    # UI setup
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        self._label = QLabel("Camera initialising…")
        self._label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._label.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self._label.setMinimumSize(320, 240)
        self._label.setStyleSheet("background: #111; color: #aaa; font-size: 14px;")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._label)

    # ------------------------------------------------------------------
    # Camera control
    # ------------------------------------------------------------------

    def start_camera(self) -> None:
        """Start the camera capture thread."""
        if self._thread and self._thread.isRunning():
            return

        self._thread = CameraThread(
            camera_index=self._camera_index,
            frame_width=self._frame_width,
            frame_height=self._frame_height,
            recognizer=self._recognizer,
            emotion_detector=self._emotion_det,
            parent=self,
        )
        self._thread.frame_ready.connect(self._update_frame)
        self._thread.detection_results.connect(self.detection_results)
        self._thread.error_occurred.connect(self._show_error)
        self._thread.camera_opened.connect(self._on_camera_opened)
        self._thread.start()

    def stop_camera(self) -> None:
        """Stop the camera capture thread gracefully."""
        if self._thread:
            self._thread.stop()
            self._thread.wait(3000)

    def set_recording(self, recording: bool) -> None:
        """Toggle attendance recording on the capture thread."""
        if self._thread:
            self._thread.set_recording(recording)

    def reload_recognizer(self, recognizer: FaceRecognizer) -> None:
        """Hot-swap the recognizer (e.g. after re-training)."""
        if self._thread:
            self._thread._recognizer = recognizer

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _update_frame(self, qimg: QImage) -> None:
        pixmap = QPixmap.fromImage(qimg)
        scaled = pixmap.scaled(
            self._label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._label.setPixmap(scaled)

    def _show_error(self, message: str) -> None:
        self._label.setText(f"⚠ {message}")
        log.error("Camera error: %s", message)

    def _on_camera_opened(self, success: bool) -> None:
        if not success:
            self._label.setText("⚠ Camera unavailable.\nCheck connection and camera index in Settings.")

    # ------------------------------------------------------------------
    # Qt overrides
    # ------------------------------------------------------------------

    def closeEvent(self, event) -> None:
        self.stop_camera()
        super().closeEvent(event)

    def sizeHint(self) -> QSize:
        return QSize(800, 480)
