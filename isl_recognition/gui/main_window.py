"""Main application window for ISL Recognition System.

Assembles all GUI components: tabbed notebook with Video and Upload tabs,
History panel, status bar with clock and time-gate indicator, and the
always-visible Settings button.
"""

import datetime
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Optional

from gui.history_panel import HistoryPanel
from gui.settings_dialog import open_settings
from gui.upload_tab import UploadTab
from gui.video_tab import VideoTab
from model.predictor import ISLPredictor
from utils.config_manager import ConfigManager
from utils.time_guard import TimeGuard


class MainWindow(tk.Tk):
    """Root window for the ISL Recognition System application.

    Initialises the time guard, loads configuration, builds the tab layout,
    and drives the status-bar clock via a recurring after() callback.
    """

    def __init__(self) -> None:
        """Initialize the main application window."""
        super().__init__()
        self.title("ISL Recognition System")
        self.resizable(True, True)

        # Core components
        self._config_manager = ConfigManager()
        cfg = self._config_manager.load_config()

        self._time_guard = TimeGuard(
            start_hour=cfg.get("start_hour", 18),
            end_hour=cfg.get("end_hour", 22),
        )

        self._predictor = ISLPredictor()
        self._model_loaded = self._predictor.load_model()

        if not self._model_loaded:
            messagebox.showwarning(
                "Model Not Found",
                "ISL model not found at models/isl_model.h5\n\n"
                "The app will run in demo mode.\n"
                "Train the model first:\n"
                "  python model/train_model.py --data_dir data/raw --epochs 30",
            )

        self._build_ui()
        self._apply_time_lock()
        self._tick()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self) -> None:
        """Construct all main window widgets."""
        # ── Top bar: title + settings button ─────────────────────────────────
        top_bar = ttk.Frame(self)
        top_bar.pack(fill=tk.X, padx=10, pady=(8, 0))

        ttk.Label(
            top_bar,
            text="🤟 ISL Recognition System",
            font=("Segoe UI", 16, "bold"),
        ).pack(side=tk.LEFT)

        ttk.Button(
            top_bar,
            text="⚙ Settings",
            command=self._open_settings,
            width=12,
        ).pack(side=tk.RIGHT)

        ttk.Separator(self, orient=tk.HORIZONTAL).pack(fill=tk.X, padx=10, pady=6)

        # ── Notebook: Video | Upload ──────────────────────────────────────────
        self._notebook = ttk.Notebook(self)
        self._notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 4))

        self._video_tab = VideoTab(
            self._notebook,
            predictor=self._predictor,
            on_prediction=self._on_prediction_video,
        )
        self._notebook.add(self._video_tab, text="📹 Video")

        self._upload_tab = UploadTab(
            self._notebook,
            predictor=self._predictor,
            on_prediction=self._on_prediction_upload,
        )
        self._notebook.add(self._upload_tab, text="🖼 Upload")

        # ── History panel ─────────────────────────────────────────────────────
        self._history = HistoryPanel(self)
        self._history.pack(fill=tk.BOTH, expand=False, padx=10, pady=(0, 6))

        # ── Status bar ────────────────────────────────────────────────────────
        status_frame = ttk.Frame(self, relief=tk.SUNKEN)
        status_frame.pack(fill=tk.X, side=tk.BOTTOM)

        self._status_time_var = tk.StringVar(value="--:--:--")
        self._status_state_var = tk.StringVar(value="")
        self._status_next_var = tk.StringVar(value="")

        ttk.Label(
            status_frame,
            textvariable=self._status_time_var,
            font=("Segoe UI", 9),
        ).pack(side=tk.LEFT, padx=8, pady=2)

        ttk.Separator(status_frame, orient=tk.VERTICAL).pack(
            side=tk.LEFT, fill=tk.Y, padx=4, pady=2
        )
        ttk.Label(
            status_frame,
            textvariable=self._status_state_var,
            font=("Segoe UI", 9, "bold"),
        ).pack(side=tk.LEFT, padx=4, pady=2)

        ttk.Separator(status_frame, orient=tk.VERTICAL).pack(
            side=tk.LEFT, fill=tk.Y, padx=4, pady=2
        )
        ttk.Label(
            status_frame,
            textvariable=self._status_next_var,
            font=("Segoe UI", 9),
        ).pack(side=tk.LEFT, padx=4, pady=2)

    def _tick(self) -> None:
        """Update status bar every second and refresh time-lock state."""
        now = datetime.datetime.now()
        self._status_time_var.set(now.strftime("%H:%M:%S"))

        if self._time_guard.is_active():
            self._status_state_var.set("ACTIVE ✅")
            self._status_next_var.set("Access open")
        else:
            self._status_state_var.set("LOCKED 🔒")
            self._status_next_var.set(
                f"Next window in: {self._time_guard.countdown_string()}"
            )

        self._apply_time_lock()
        self.after(1000, self._tick)

    def _apply_time_lock(self) -> None:
        """Enable or disable functional tabs based on time gate."""
        active = self._time_guard.is_active()
        state = tk.NORMAL if active else tk.DISABLED

        try:
            if active:
                self._notebook.tab(0, state="normal")
                self._notebook.tab(1, state="normal")
            else:
                self._notebook.tab(0, state="disabled")
                self._notebook.tab(1, state="disabled")
        except tk.TclError:
            pass

    def _open_settings(self) -> None:
        """Show PIN dialog and open settings if authenticated."""
        open_settings(
            parent=self,
            config_manager=self._config_manager,
            on_save=self._on_settings_saved,
        )

    def _on_settings_saved(self, start_hour: int, end_hour: int) -> None:
        """Callback invoked when admin saves new time window settings.

        Args:
            start_hour: New window start hour.
            end_hour: New window end hour.
        """
        self._time_guard.update_window(start_hour, end_hour)
        self._apply_time_lock()

    def _on_prediction_video(self, label: str, confidence: float) -> None:
        """Record a prediction from the video tab to history.

        Args:
            label: Predicted class label.
            confidence: Prediction confidence float.
        """
        self._history.add_prediction("Video", label, confidence)

    def _on_prediction_upload(self, label: str, confidence: float) -> None:
        """Record a prediction from the upload tab to history.

        Args:
            label: Predicted class label.
            confidence: Prediction confidence float.
        """
        self._history.add_prediction("Upload", label, confidence)

    def _on_close(self) -> None:
        """Handle application close: stop video capture and destroy window."""
        try:
            self._video_tab.stop()
        except Exception:
            pass
        self.destroy()
