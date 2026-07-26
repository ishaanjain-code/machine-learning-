"""
src/ui/settings_dialog.py
=========================
Password-protected application settings dialog.

Flow
----
1. User clicks "Settings" in the main window.
2. If a password is configured, a password prompt appears first.
3. On correct password (or if no password set yet), the full settings panel
   opens.
4. First-launch: user is prompted to create a password.

Settings exposed
----------------
- Start / end times for attendance
- Auto-schedule toggle
- Camera index
- Recognition tolerance
- Detection confidence threshold
- Cooldown seconds
- Export directory
- Roster path
- Log level
- Frame resolution
- Change password
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from src.core.config_manager import ConfigManager
from src.core.logger import get_logger

log = get_logger(__name__)


class PasswordGateDialog(QDialog):
    """
    Minimal dialog asking for the settings password.

    Accepted only if the entered password matches the stored hash.
    """

    def __init__(self, config: ConfigManager, parent=None) -> None:
        super().__init__(parent)
        self._config = config
        self.setWindowTitle("Settings — Authentication")
        self.setModal(True)
        self.setMinimumWidth(320)
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Enter the settings password to continue:"))

        self._pwd_edit = QLineEdit()
        self._pwd_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self._pwd_edit.returnPressed.connect(self._accept)
        layout.addWidget(self._pwd_edit)

        self._error_label = QLabel("")
        self._error_label.setStyleSheet("color: red;")
        layout.addWidget(self._error_label)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _accept(self) -> None:
        pwd = self._pwd_edit.text()
        if self._config.verify_password(pwd):
            self.accept()
        else:
            self._error_label.setText("Incorrect password. Try again.")
            self._pwd_edit.clear()
            self._pwd_edit.setFocus()


class SettingsDialog(QDialog):
    """
    Full settings panel (shown after successful authentication).
    """

    def __init__(self, config: ConfigManager, parent=None) -> None:
        super().__init__(parent)
        self._config = config
        self.setWindowTitle("Settings")
        self.setModal(True)
        self.setMinimumSize(520, 500)
        self._build_ui()
        self._load_values()

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)

        tabs = QTabWidget()
        tabs.addTab(self._build_schedule_tab(), "Schedule")
        tabs.addTab(self._build_camera_tab(),   "Camera")
        tabs.addTab(self._build_recog_tab(),    "Recognition")
        tabs.addTab(self._build_files_tab(),    "Files")
        tabs.addTab(self._build_security_tab(), "Security")
        root.addWidget(tabs)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    # --- Tab: Schedule -----------------------------------------------
    def _build_schedule_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)

        self._start_time = QLineEdit()
        self._start_time.setPlaceholderText("HH:MM")
        form.addRow("Daily Start Time:", self._start_time)

        self._end_time = QLineEdit()
        self._end_time.setPlaceholderText("HH:MM")
        form.addRow("Daily End Time:", self._end_time)

        self._auto_schedule = QCheckBox("Enable automatic start / stop")
        form.addRow("", self._auto_schedule)

        return w

    # --- Tab: Camera -------------------------------------------------
    def _build_camera_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)

        self._camera_index = QSpinBox()
        self._camera_index.setRange(0, 9)
        form.addRow("Camera Index:", self._camera_index)

        self._frame_width = QSpinBox()
        self._frame_width.setRange(320, 3840)
        self._frame_width.setSingleStep(160)
        form.addRow("Frame Width (px):", self._frame_width)

        self._frame_height = QSpinBox()
        self._frame_height.setRange(240, 2160)
        self._frame_height.setSingleStep(120)
        form.addRow("Frame Height (px):", self._frame_height)

        return w

    # --- Tab: Recognition --------------------------------------------
    def _build_recog_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)

        self._tolerance = QDoubleSpinBox()
        self._tolerance.setRange(0.01, 1.0)
        self._tolerance.setSingleStep(0.05)
        self._tolerance.setDecimals(2)
        form.addRow(
            "Recognition Tolerance\n(lower = stricter):",
            self._tolerance
        )

        self._det_confidence = QDoubleSpinBox()
        self._det_confidence.setRange(0.01, 1.0)
        self._det_confidence.setSingleStep(0.05)
        self._det_confidence.setDecimals(2)
        form.addRow("Detection Confidence:", self._det_confidence)

        self._cooldown = QSpinBox()
        self._cooldown.setRange(1, 3600)
        self._cooldown.setSuffix(" seconds")
        form.addRow("Duplicate Cooldown:", self._cooldown)

        self._log_level = QComboBox()
        self._log_level.addItems(["DEBUG", "INFO", "WARNING", "ERROR"])
        form.addRow("Log Level:", self._log_level)

        return w

    # --- Tab: Files --------------------------------------------------
    def _build_files_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)

        export_row = QWidget()
        er_layout = QHBoxLayout(export_row)
        er_layout.setContentsMargins(0, 0, 0, 0)
        self._export_dir = QLineEdit()
        er_browse = QPushButton("Browse…")
        er_browse.clicked.connect(self._browse_export_dir)
        er_layout.addWidget(self._export_dir)
        er_layout.addWidget(er_browse)
        form.addRow("Export Directory:", export_row)

        roster_row = QWidget()
        rr_layout = QHBoxLayout(roster_row)
        rr_layout.setContentsMargins(0, 0, 0, 0)
        self._roster_path = QLineEdit()
        rr_browse = QPushButton("Browse…")
        rr_browse.clicked.connect(self._browse_roster)
        rr_layout.addWidget(self._roster_path)
        rr_layout.addWidget(rr_browse)
        form.addRow("Roster CSV:", roster_row)

        return w

    # --- Tab: Security -----------------------------------------------
    def _build_security_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        info = QLabel(
            "The settings password protects this dialog.\n"
            "If you forget it, delete config/config.json to reset all settings."
        )
        info.setWordWrap(True)
        layout.addWidget(info)

        btn = QPushButton("Change Password…")
        btn.setFixedWidth(180)
        btn.clicked.connect(self._change_password)
        layout.addWidget(btn)

        return w

    # ------------------------------------------------------------------
    # Value loading / saving
    # ------------------------------------------------------------------

    def _load_values(self) -> None:
        cfg = self._config
        self._start_time.setText(cfg.get("start_time", "08:00"))
        self._end_time.setText(cfg.get("end_time", "17:00"))
        self._auto_schedule.setChecked(cfg.get("auto_schedule_enabled", False))
        self._camera_index.setValue(int(cfg.get("camera_index", 0)))
        self._frame_width.setValue(int(cfg.get("frame_width", 1280)))
        self._frame_height.setValue(int(cfg.get("frame_height", 720)))
        self._tolerance.setValue(float(cfg.get("recognition_tolerance", 0.5)))
        self._det_confidence.setValue(float(cfg.get("detection_confidence", 0.7)))
        self._cooldown.setValue(int(cfg.get("cooldown_seconds", 30)))
        self._export_dir.setText(str(cfg.get("export_dir", "")))
        self._roster_path.setText(str(cfg.get("roster_path", "")))

        log_level = cfg.get("log_level", "INFO")
        idx = self._log_level.findText(log_level)
        if idx >= 0:
            self._log_level.setCurrentIndex(idx)

    def _save(self) -> None:
        """Validate inputs and persist."""
        errors: list[str] = []

        def safe_set(key, value):
            try:
                self._config.set(key, value)
            except ValueError as exc:
                errors.append(str(exc))

        safe_set("start_time", self._start_time.text().strip())
        safe_set("end_time",   self._end_time.text().strip())
        safe_set("auto_schedule_enabled", self._auto_schedule.isChecked())
        safe_set("camera_index",     self._camera_index.value())
        safe_set("frame_width",      self._frame_width.value())
        safe_set("frame_height",     self._frame_height.value())
        safe_set("recognition_tolerance", self._tolerance.value())
        safe_set("detection_confidence",  self._det_confidence.value())
        safe_set("cooldown_seconds",      self._cooldown.value())
        safe_set("export_dir",    self._export_dir.text().strip())
        safe_set("roster_path",   self._roster_path.text().strip())
        safe_set("log_level",     self._log_level.currentText())

        if errors:
            QMessageBox.warning(self, "Validation Errors", "\n".join(errors))
            return

        log.info("Settings saved.")
        self.accept()

    # ------------------------------------------------------------------
    # Slot helpers
    # ------------------------------------------------------------------

    def _browse_export_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(
            self, "Select Export Directory", self._export_dir.text()
        )
        if path:
            self._export_dir.setText(path)

    def _browse_roster(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Roster CSV", self._roster_path.text(), "CSV Files (*.csv)"
        )
        if path:
            self._roster_path.setText(path)

    def _change_password(self) -> None:
        pwd, ok = QInputDialog.getText(
            self,
            "Change Password",
            "Enter new password:",
            QLineEdit.EchoMode.Password,
        )
        if not ok or not pwd:
            return
        confirm, ok2 = QInputDialog.getText(
            self,
            "Confirm Password",
            "Confirm new password:",
            QLineEdit.EchoMode.Password,
        )
        if not ok2:
            return
        if pwd != confirm:
            QMessageBox.warning(self, "Mismatch", "Passwords do not match.")
            return
        try:
            self._config.set_password(pwd)
            QMessageBox.information(self, "Password Changed", "Password updated successfully.")
        except ValueError as exc:
            QMessageBox.warning(self, "Error", str(exc))


# ---------------------------------------------------------------------------
# Public factory: handles auth gate
# ---------------------------------------------------------------------------

def open_settings(config: ConfigManager, parent=None) -> bool:
    """
    Show the settings dialog with authentication gate.

    If no password is set, prompts the user to create one first.

    Returns
    -------
    bool
        ``True`` if the user saved changes, ``False`` otherwise.
    """
    if not config.is_password_set():
        # First launch — create a password
        ret = QMessageBox.question(
            parent,
            "Set Up Password",
            "No settings password is configured.\n"
            "Would you like to create one now?\n\n"
            "(You can also skip this and access settings without a password.)",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            | QMessageBox.StandardButton.Cancel,
        )
        if ret == QMessageBox.StandardButton.Cancel:
            return False
        if ret == QMessageBox.StandardButton.Yes:
            pwd, ok = QInputDialog.getText(
                parent,
                "Create Password",
                "Enter a settings password:",
                QLineEdit.EchoMode.Password,
            )
            if ok and pwd:
                try:
                    config.set_password(pwd)
                except ValueError as exc:
                    QMessageBox.warning(parent, "Error", str(exc))
                    return False
    else:
        gate = PasswordGateDialog(config, parent)
        if gate.exec() != QDialog.DialogCode.Accepted:
            return False

    dlg = SettingsDialog(config, parent)
    return dlg.exec() == QDialog.DialogCode.Accepted
