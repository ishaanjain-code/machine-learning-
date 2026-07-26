"""
src/ui/roster_dialog.py
=======================
Dialog for importing a roster CSV and viewing reconciliation results.

Reconciliation shows:
- Present: in roster AND recorded this session
- Absent:  in roster but NOT recorded
- Extra:   recorded but NOT in roster
"""

from __future__ import annotations

from pathlib import Path
from typing import List

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from src.core.attendance_manager import AttendanceManager
from src.core.logger import get_logger

log = get_logger(__name__)

# Colour coding
_COLOUR_PRESENT = QColor("#c3e6cb")   # green
_COLOUR_ABSENT  = QColor("#f5c6cb")   # red
_COLOUR_EXTRA   = QColor("#ffc107")   # amber


class RosterDialog(QDialog):
    """
    Import roster CSV and view reconciliation against the current session.
    """

    def __init__(self, manager: AttendanceManager, parent=None) -> None:
        super().__init__(parent)
        self._manager = manager
        self.setWindowTitle("Roster & Reconciliation")
        self.setModal(False)
        self.setMinimumSize(640, 480)
        self._build_ui()
        self._refresh_roster()

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)

        # --- Roster import row ---
        import_box = QGroupBox("Roster File")
        import_layout = QHBoxLayout(import_box)
        self._path_edit = QLineEdit()
        self._path_edit.setReadOnly(True)
        self._path_edit.setPlaceholderText("No roster loaded")
        browse_btn = QPushButton("Browse…")
        browse_btn.clicked.connect(self._browse_roster)
        import_layout.addWidget(self._path_edit)
        import_layout.addWidget(browse_btn)
        root.addWidget(import_box)

        # --- Roster members ---
        roster_group = QGroupBox("Roster Members")
        roster_layout = QVBoxLayout(roster_group)
        self._roster_list = QListWidget()
        roster_layout.addWidget(self._roster_list)
        root.addWidget(roster_group)

        # --- Reconciliation ---
        recon_group = QGroupBox("Session Reconciliation")
        recon_layout = QHBoxLayout(recon_group)

        self._present_list = _labelled_list("Present", _COLOUR_PRESENT)
        self._absent_list  = _labelled_list("Absent",  _COLOUR_ABSENT)
        self._extra_list   = _labelled_list("Extra",   _COLOUR_EXTRA)

        recon_layout.addWidget(self._present_list)
        recon_layout.addWidget(self._absent_list)
        recon_layout.addWidget(self._extra_list)
        root.addWidget(recon_group)

        # --- Buttons ---
        btn_row = QHBoxLayout()
        reconcile_btn = QPushButton("Reconcile Now")
        reconcile_btn.clicked.connect(self._reconcile)
        btn_row.addWidget(reconcile_btn)
        btn_row.addStretch()
        close_btn = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close_btn.rejected.connect(self.reject)
        btn_row.addWidget(close_btn)
        root.addLayout(btn_row)

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _browse_roster(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Roster CSV", "", "CSV Files (*.csv)"
        )
        if not path:
            return
        try:
            self._manager.load_roster(Path(path))
            self._path_edit.setText(path)
            self._refresh_roster()
        except ValueError as exc:
            QMessageBox.warning(self, "Roster Error", str(exc))

    def _refresh_roster(self) -> None:
        names = self._manager.roster_names()
        self._roster_list.clear()
        for name in names:
            self._roster_list.addItem(name)
        if not names:
            self._roster_list.addItem("(no roster loaded)")

    def _reconcile(self) -> None:
        if not self._manager.roster_names():
            QMessageBox.information(
                self, "No Roster", "Please import a roster CSV first."
            )
            return
        result = self._manager.reconcile()
        self._populate(
            self._present_list.findChild(QListWidget),
            result["present"],
            _COLOUR_PRESENT,
        )
        self._populate(
            self._absent_list.findChild(QListWidget),
            result["absent"],
            _COLOUR_ABSENT,
        )
        self._populate(
            self._extra_list.findChild(QListWidget),
            result["extra"],
            _COLOUR_EXTRA,
        )

    @staticmethod
    def _populate(
        widget: QListWidget, names: List[str], colour: QColor
    ) -> None:
        widget.clear()
        for name in names:
            item = QListWidgetItem(name)
            item.setBackground(colour)
            widget.addItem(item)
        if not names:
            widget.addItem("—")


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _labelled_list(title: str, colour: QColor) -> QWidget:
    """Return a titled QListWidget wrapped in a QWidget."""
    container = QWidget()
    layout = QVBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)
    label = QLabel(title)
    label.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
    label.setStyleSheet(f"color: {'#155724' if title == 'Present' else '#721c24' if title == 'Absent' else '#856404'};")
    layout.addWidget(label)
    lst = QListWidget()
    lst.setStyleSheet("QListWidget::item { padding: 2px; }")
    layout.addWidget(lst)
    return container
