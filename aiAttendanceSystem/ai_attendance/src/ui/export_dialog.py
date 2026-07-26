"""
src/ui/export_dialog.py
=======================
Dialog for exporting attendance records to CSV / XLSX.

Allows the user to:
- Choose the output format (CSV, XLSX, or both)
- Override the export directory for this export
- View the generated file paths after export
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
)

from src.core.attendance_manager import AttendanceManager
from src.core.export_manager import ExportManager
from src.core.logger import get_logger

log = get_logger(__name__)


class ExportDialog(QDialog):
    """
    Export dialog.

    Parameters
    ----------
    manager:
        The active :class:`~src.core.attendance_manager.AttendanceManager`.
    exporter:
        The :class:`~src.core.export_manager.ExportManager` instance.
    parent:
        Parent Qt widget.
    """

    def __init__(
        self,
        manager: AttendanceManager,
        exporter: ExportManager,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._manager  = manager
        self._exporter = exporter
        self.setWindowTitle("Export Attendance")
        self.setModal(True)
        self.setMinimumWidth(480)
        self._build_ui()

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)

        # --- Record count info ---
        n = self._manager.record_count()
        info = QLabel(
            f"<b>{n} record{'s' if n != 1 else ''}</b> in the current session."
        )
        root.addWidget(info)

        if n == 0:
            warn = QLabel("⚠ No records to export. Start a session and record attendance first.")
            warn.setWordWrap(True)
            warn.setStyleSheet("color: #856404;")
            root.addWidget(warn)

        # --- Format selection ---
        fmt_group = QGroupBox("Export Format")
        fmt_layout = QVBoxLayout(fmt_group)
        self._fmt_csv  = QRadioButton("CSV (.csv)")
        self._fmt_xlsx = QRadioButton("XLSX (.xlsx)")
        self._fmt_both = QRadioButton("Both CSV and XLSX")
        self._fmt_both.setChecked(True)
        fmt_layout.addWidget(self._fmt_csv)
        fmt_layout.addWidget(self._fmt_xlsx)
        fmt_layout.addWidget(self._fmt_both)
        root.addWidget(fmt_group)

        # --- Directory override ---
        dir_group = QGroupBox("Export Directory")
        dir_layout = QHBoxLayout(dir_group)
        self._dir_edit = QLineEdit()
        self._dir_edit.setPlaceholderText("(use default from settings)")
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse_dir)
        dir_layout.addWidget(self._dir_edit)
        dir_layout.addWidget(browse)
        root.addWidget(dir_group)

        # --- Result label ---
        self._result_label = QLabel("")
        self._result_label.setWordWrap(True)
        self._result_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        root.addWidget(self._result_label)

        # --- Buttons ---
        self._export_btn = QPushButton("Export")
        self._export_btn.setEnabled(n > 0)
        self._export_btn.clicked.connect(self._do_export)

        close_btn = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close_btn.rejected.connect(self.reject)

        btn_row = QHBoxLayout()
        btn_row.addWidget(self._export_btn)
        btn_row.addStretch()
        btn_row.addWidget(close_btn)
        root.addLayout(btn_row)

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _browse_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(
            self, "Select Export Directory", self._dir_edit.text()
        )
        if path:
            self._dir_edit.setText(path)

    def _do_export(self) -> None:
        records = self._manager.get_records()
        session_id = self._manager.session_id()

        # Optionally override directory
        override = self._dir_edit.text().strip()
        if override:
            self._exporter.set_export_dir(Path(override))

        try:
            paths: list[Path] = []

            if self._fmt_csv.isChecked():
                paths.append(self._exporter.export_csv(records, session_id))
            elif self._fmt_xlsx.isChecked():
                paths.append(self._exporter.export_xlsx(records, session_id))
            else:
                csv_p, xlsx_p = self._exporter.export_both(records, session_id)
                paths += [csv_p, xlsx_p]

            msg = "Export successful:\n" + "\n".join(str(p) for p in paths)
            self._result_label.setText(msg)
            self._result_label.setStyleSheet("color: #155724;")
            log.info("Export complete: %s", [str(p) for p in paths])

        except (OSError, ValueError) as exc:
            self._result_label.setText(f"Export failed: {exc}")
            self._result_label.setStyleSheet("color: #721c24;")
            log.error("Export error: %s", exc)
