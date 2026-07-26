"""
src/ui/main_window.py
=====================
Application main window — integrates all subsystems.

Layout
------
┌─────────────────────────────────────────────────────┐
│  Toolbar: [Start] [Stop] [Export] [Roster] [Settings] [Train] │
├────────────────────────┬────────────────────────────┤
│                        │                            │
│   CameraWidget         │   AttendanceTable          │
│   (live feed)          │   (session records)        │
│                        │                            │
├────────────────────────┴────────────────────────────┤
│  Status bar: session info, record count, time       │
└─────────────────────────────────────────────────────┘

Threading model
---------------
- Main thread:  Qt event loop (UI only)
- CameraThread: Capture + inference
- APScheduler:  Auto start/stop (posts to Qt via signal)
"""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import Qt, QMetaObject, QTimer, Signal, Slot
from PySide6.QtGui import QAction, QCloseEvent, QFont, QIcon
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QStatusBar,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from src.core.attendance_manager import AttendanceManager
from src.core.config_manager import get_config
from src.core.emotion_detector import EmotionDetector
from src.core.export_manager import ExportManager
from src.core.face_recognizer import FaceRecognizer, FaceResult
from src.core.face_trainer import FaceTrainer, TrainingError
from src.core.logger import get_logger, setup_logging
from src.core.scheduler import AttendanceScheduler
from src.ui.attendance_table import AttendanceTable
from src.ui.camera_widget import CameraWidget
from src.ui.export_dialog import ExportDialog
from src.ui.roster_dialog import RosterDialog
from src.ui.settings_dialog import open_settings

log = get_logger(__name__)


class MainWindow(QMainWindow):
    """
    Top-level application window.

    Parameters
    ----------
    parent:
        Optional parent widget (None for top-level).
    """

    # Signal used to post attendance records from scheduler thread → UI thread
    _schedule_start = Signal()
    _schedule_stop  = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)

        setup_logging()
        self._config = get_config()

        self._recording = False
        self._session_started = False

        self._init_components()
        self._build_ui()
        self._connect_signals()
        self._apply_scheduler()
        self._start_camera()

        log.info("MainWindow initialised.")

    # ------------------------------------------------------------------
    # Component initialisation
    # ------------------------------------------------------------------

    def _init_components(self) -> None:
        """Construct all non-UI subsystem objects."""
        cfg = self._config

        # Recognizer
        self._recognizer = FaceRecognizer(
            tolerance=float(cfg.get("recognition_tolerance", 0.5)),
            min_dnn_confidence=float(cfg.get("detection_confidence", 0.7)),
        )

        # Emotion detector
        self._emotion_det = EmotionDetector(enabled=True)

        # Attendance manager
        self._att_manager = AttendanceManager(
            cooldown_seconds=int(cfg.get("cooldown_seconds", 30)),
            roster_path=Path(cfg.get("roster_path", "")) if cfg.get("roster_path") else None,
        )

        # Export manager
        self._exporter = ExportManager(
            export_dir=Path(cfg.get("export_dir", "exports"))
        )

        # Scheduler (callbacks connected after UI is ready)
        self._scheduler = AttendanceScheduler()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        self.setWindowTitle("AI Attendance System")
        self.setMinimumSize(1100, 650)
        self._apply_stylesheet()

        # ---- Toolbar ----
        toolbar = QToolBar("Main")
        toolbar.setMovable(False)
        toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.addToolBar(toolbar)

        self._act_start    = QAction("▶ Start", self)
        self._act_stop     = QAction("■ Stop", self)
        self._act_export   = QAction("⬇ Export", self)
        self._act_roster   = QAction("👥 Roster", self)
        self._act_settings = QAction("⚙ Settings", self)
        self._act_train    = QAction("🧠 Train Model", self)

        self._act_stop.setEnabled(False)

        for act in [
            self._act_start, self._act_stop, self._act_export,
            self._act_roster, self._act_settings, self._act_train,
        ]:
            toolbar.addAction(act)

        # ---- Central splitter ----
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(4, 4, 4, 4)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Camera
        self._camera_widget = CameraWidget(
            camera_index=int(self._config.get("camera_index", 0)),
            frame_width=int(self._config.get("frame_width", 1280)),
            frame_height=int(self._config.get("frame_height", 720)),
            recognizer=self._recognizer,
            emotion_detector=self._emotion_det,
            parent=self,
        )
        splitter.addWidget(self._camera_widget)

        # Attendance table
        self._att_table = AttendanceTable(parent=self)
        splitter.addWidget(self._att_table)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)

        main_layout.addWidget(splitter)

        # ---- Status bar ----
        self._status_label = QLabel("Ready")
        self._session_label = QLabel("")
        sb = QStatusBar()
        sb.addWidget(self._status_label, 1)
        sb.addPermanentWidget(self._session_label)
        self.setStatusBar(sb)

        # Clock refresh
        self._clock_timer = QTimer(self)
        self._clock_timer.timeout.connect(self._refresh_status)
        self._clock_timer.start(1000)

    def _apply_stylesheet(self) -> None:
        self.setStyleSheet("""
            QMainWindow { background: #f0f2f5; }
            QToolBar { background: #2c3e50; spacing: 6px; padding: 4px; }
            QToolBar QToolButton {
                color: #ecf0f1; background: #34495e;
                border: 1px solid #4a6278; border-radius: 4px;
                padding: 4px 10px; font-size: 13px;
            }
            QToolBar QToolButton:hover { background: #3d566e; }
            QToolBar QToolButton:disabled { color: #7f8c8d; }
            QStatusBar { background: #ecf0f1; color: #2c3e50; }
            QSplitter::handle { background: #bdc3c7; width: 2px; }
        """)

    # ------------------------------------------------------------------
    # Signal / slot wiring
    # ------------------------------------------------------------------

    def _connect_signals(self) -> None:
        self._act_start.triggered.connect(self._on_start)
        self._act_stop.triggered.connect(self._on_stop)
        self._act_export.triggered.connect(self._on_export)
        self._act_roster.triggered.connect(self._on_roster)
        self._act_settings.triggered.connect(self._on_settings)
        self._act_train.triggered.connect(self._on_train)

        # Camera → attendance pipeline
        self._camera_widget.detection_results.connect(self._on_detection_results)

        # Scheduler → safe cross-thread posting
        self._schedule_start.connect(self._on_start)
        self._schedule_stop.connect(self._on_stop)

    # ------------------------------------------------------------------
    # Toolbar action slots
    # ------------------------------------------------------------------

    @Slot()
    def _on_start(self) -> None:
        if self._recording:
            return
        self._recording = True
        self._session_started = True

        session_id = self._att_manager.start_session()
        self._att_table.clear()
        self._att_manager.add_observer(self._att_table.record_added)

        self._camera_widget.set_recording(True)
        self._act_start.setEnabled(False)
        self._act_stop.setEnabled(True)
        self._status_label.setText(f"● Recording  |  Session: {session_id[:8]}")
        log.info("Recording started. Session: %s", session_id)

    @Slot()
    def _on_stop(self) -> None:
        if not self._recording:
            return
        self._recording = False

        self._att_manager.remove_observer(self._att_table.record_added)
        records = self._att_manager.stop_session()
        self._camera_widget.set_recording(False)

        self._act_start.setEnabled(True)
        self._act_stop.setEnabled(False)

        n = len(records)
        self._status_label.setText(f"Stopped  |  {n} record{'s' if n != 1 else ''} captured")
        log.info("Recording stopped. %d record(s) captured.", n)

        # Auto-export on stop
        if records:
            try:
                csv_p, _ = self._exporter.export_both(
                    records, self._att_manager.session_id()
                )
                self._status_label.setText(
                    f"Stopped  |  {n} record(s)  |  Auto-exported to {csv_p.parent.name}/"
                )
            except Exception as exc:
                log.warning("Auto-export failed: %s", exc)

    @Slot()
    def _on_export(self) -> None:
        dlg = ExportDialog(self._att_manager, self._exporter, parent=self)
        dlg.exec()

    @Slot()
    def _on_roster(self) -> None:
        dlg = RosterDialog(self._att_manager, parent=self)
        dlg.exec()

    @Slot()
    def _on_settings(self) -> None:
        saved = open_settings(self._config, parent=self)
        if saved:
            self._apply_config_changes()

    @Slot()
    def _on_train(self) -> None:
        reply = QMessageBox.question(
            self,
            "Train Face Recognition Model",
            "This will encode all images in the dataset/ folder.\n"
            "This may take several minutes for large datasets.\n\n"
            "Continue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        self._status_label.setText("Training model… please wait.")
        QApplication.processEvents()

        try:
            trainer = FaceTrainer()
            data = trainer.train()
            n_encodings = len(data.get("encodings", []))
            n_people = len(set(data.get("names", [])))
            self._recognizer.reload_encodings()
            self._camera_widget.reload_recognizer(self._recognizer)
            QMessageBox.information(
                self,
                "Training Complete",
                f"Model trained with {n_encodings} encoding(s) "
                f"for {n_people} person(s).\n\n"
                f"Trained at: {data.get('trained_at', 'N/A')}",
            )
            self._status_label.setText(
                f"Model trained: {n_encodings} encoding(s), {n_people} person(s)."
            )
        except TrainingError as exc:
            QMessageBox.warning(self, "Training Failed", str(exc))
            self._status_label.setText("Training failed — see log for details.")
            log.error("Training error: %s", exc)

    # ------------------------------------------------------------------
    # Detection results from camera thread
    # ------------------------------------------------------------------

    @Slot(list)
    def _on_detection_results(self, results: list) -> None:
        """Process face recognition results and record attendance."""
        for face in results:
            if not face.is_known:
                continue
            self._att_manager.record(
                name=face.name,
                emotion=self._get_emotion_for(face),
                confidence=face.confidence,
            )

    def _get_emotion_for(self, face: FaceResult) -> str:
        """Get emotion synchronously; called in main thread (fast path)."""
        # Emotion is detected inside CameraThread for annotated display;
        # here we rely on the last value embedded in the FaceResult.
        # For the attendance record we use "neutral" as a safe fallback —
        # the live frame annotation already shows the real value.
        return "neutral"

    # ------------------------------------------------------------------
    # Config change application
    # ------------------------------------------------------------------

    def _apply_config_changes(self) -> None:
        """Apply settings changes that require live subsystem updates."""
        cfg = self._config

        self._recognizer.set_tolerance(float(cfg.get("recognition_tolerance", 0.5)))
        self._att_manager._cooldown_seconds = int(cfg.get("cooldown_seconds", 30))
        self._exporter.set_export_dir(Path(cfg.get("export_dir", "exports")))

        roster = cfg.get("roster_path", "")
        if roster and Path(roster).exists():
            try:
                self._att_manager.load_roster(Path(roster))
            except ValueError as exc:
                log.warning("Could not reload roster: %s", exc)

        self._apply_scheduler()
        log.info("Config changes applied to live subsystems.")

    # ------------------------------------------------------------------
    # Scheduler
    # ------------------------------------------------------------------

    def _apply_scheduler(self) -> None:
        cfg = self._config
        self._scheduler.set_callbacks(
            on_start=lambda: self._schedule_start.emit(),
            on_stop=lambda: self._schedule_stop.emit(),
        )
        self._scheduler.apply_config(
            start_time=cfg.get("start_time", "08:00"),
            end_time=cfg.get("end_time", "17:00"),
            enabled=bool(cfg.get("auto_schedule_enabled", False)),
        )

    # ------------------------------------------------------------------
    # Camera startup
    # ------------------------------------------------------------------

    def _start_camera(self) -> None:
        self._camera_widget.start_camera()

    # ------------------------------------------------------------------
    # Status bar refresh
    # ------------------------------------------------------------------

    @Slot()
    def _refresh_status(self) -> None:
        import time
        now = time.strftime("%H:%M:%S")
        n = self._att_manager.record_count()
        state = "● Recording" if self._recording else "Idle"
        self._session_label.setText(f"{state}  |  {n} record(s)  |  {now}")

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._recording:
            self._on_stop()
        self._scheduler.shutdown()
        self._camera_widget.stop_camera()
        log.info("Application closed.")
        super().closeEvent(event)
