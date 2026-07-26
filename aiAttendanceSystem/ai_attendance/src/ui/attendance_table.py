"""
src/ui/attendance_table.py
==========================
QTableWidget displaying live attendance records for the current session.

Responsibilities
----------------
- Render records from :class:`~src.core.attendance_manager.AttendanceManager`.
- Colour-code rows by emotion.
- Support clearing (new session) and full-refresh.
- Provide a ``record_added(dict)`` slot for real-time insertion.
"""

from __future__ import annotations

from typing import List

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QLabel,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.core.logger import get_logger

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Column definitions
# ---------------------------------------------------------------------------
_COLUMNS = ["#", "Name", "Time", "Emotion", "Confidence", "Session"]
_COL_IDX   = 0
_COL_NAME  = 1
_COL_TIME  = 2
_COL_EMO   = 3
_COL_CONF  = 4
_COL_SES   = 5

# Emotion → background colour (light palette)
_EMOTION_COLOURS: dict[str, QColor] = {
    "happy":    QColor("#d4edda"),   # green-tint
    "angry":    QColor("#f8d7da"),   # red-tint
    "sad":      QColor("#cce5ff"),   # blue-tint
    "surprise": QColor("#fff3cd"),   # yellow-tint
    "fear":     QColor("#e2d9f3"),   # purple-tint
    "disgust":  QColor("#fde9d9"),   # orange-tint
    "neutral":  QColor("#f8f9fa"),   # near-white
}
_DEFAULT_COLOUR = QColor("#ffffff")


class AttendanceTable(QWidget):
    """
    Scrollable table of attendance records for the active session.

    Parameters
    ----------
    parent:
        Parent Qt widget.
    """

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._build_ui()

    # ------------------------------------------------------------------
    # UI setup
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        # Header label
        title = QLabel("Attendance Log")
        title.setFont(QFont("Segoe UI", 11, QFont.Weight.Bold))
        layout.addWidget(title)

        # Table
        self._table = QTableWidget(0, len(_COLUMNS))
        self._table.setHorizontalHeaderLabels(_COLUMNS)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setAlternatingRowColors(False)   # manual colouring by emotion
        self._table.verticalHeader().setVisible(False)
        self._table.setSortingEnabled(True)
        self._table.setShowGrid(True)
        self._table.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )

        hdr = self._table.horizontalHeader()
        hdr.setSectionResizeMode(_COL_IDX,  QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(_COL_NAME, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(_COL_TIME, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(_COL_EMO,  QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(_COL_CONF, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(_COL_SES,  QHeaderView.ResizeMode.ResizeToContents)

        layout.addWidget(self._table)

        # Summary label
        self._summary = QLabel("No records yet.")
        self._summary.setAlignment(Qt.AlignmentFlag.AlignRight)
        layout.addWidget(self._summary)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def record_added(self, record: dict) -> None:
        """
        Append a new attendance *record* row (slot).

        Safe to call from any thread via Qt signal connection.
        """
        # Temporarily disable sorting to prevent row flicker during insert
        self._table.setSortingEnabled(False)
        row = self._table.rowCount()
        self._table.insertRow(row)

        values = [
            str(row + 1),
            record.get("name", ""),
            record.get("timestamp", ""),
            record.get("emotion", ""),
            f"{record.get('confidence', 0.0):.1%}",
            record.get("session_id", "")[:8],
        ]

        for col, val in enumerate(values):
            item = QTableWidgetItem(val)
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            bg = _EMOTION_COLOURS.get(
                record.get("emotion", "").lower(), _DEFAULT_COLOUR
            )
            item.setBackground(bg)
            self._table.setItem(row, col, item)

        self._table.setSortingEnabled(True)
        self._table.scrollToBottom()
        self._update_summary()

    def load_records(self, records: List[dict]) -> None:
        """Replace all rows with *records* (e.g. when restoring a session)."""
        self._table.setRowCount(0)
        for rec in records:
            self.record_added(rec)

    def clear(self) -> None:
        """Remove all rows."""
        self._table.setRowCount(0)
        self._update_summary()

    def row_count(self) -> int:
        return self._table.rowCount()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _update_summary(self) -> None:
        n = self._table.rowCount()
        self._summary.setText(
            f"{n} record{'s' if n != 1 else ''} this session."
        )
