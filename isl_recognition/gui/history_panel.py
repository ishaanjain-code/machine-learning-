"""History panel for ISL Recognition System.

Provides a scrollable prediction log with CSV export capability.
Stores the last 50 predictions with timestamp, mode, label and confidence.
"""

import csv
import datetime
import tkinter as tk
from tkinter import messagebox, ttk
from typing import List, Tuple


MAX_HISTORY = 50
COLUMNS = ("Timestamp", "Mode", "Label", "Confidence %")


class HistoryPanel(ttk.LabelFrame):
    """Scrollable prediction history panel with CSV export.

    Maintains a rolling log of the last MAX_HISTORY predictions
    and provides an export button for saving to CSV.
    """

    def __init__(self, parent: tk.Widget, **kwargs) -> None:
        """Initialize the history panel.

        Args:
            parent: Parent Tkinter widget.
            **kwargs: Additional keyword arguments passed to LabelFrame.
        """
        super().__init__(parent, text="📋 Prediction History", **kwargs)
        self._records: List[Tuple[str, str, str, str]] = []
        self._build_ui()

    def _build_ui(self) -> None:
        """Build the Treeview and scrollbar widgets."""
        tree_frame = ttk.Frame(self)
        tree_frame.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

        self._tree = ttk.Treeview(
            tree_frame,
            columns=COLUMNS,
            show="headings",
            height=10,
        )
        for col in COLUMNS:
            self._tree.heading(col, text=col)
            self._tree.column(col, width=120, anchor=tk.CENTER)

        vsb = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL, command=self._tree.yview)
        self._tree.configure(yscrollcommand=vsb.set)

        self._tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)

        btn_frame = ttk.Frame(self)
        btn_frame.pack(fill=tk.X, padx=6, pady=(0, 6))

        ttk.Button(
            btn_frame,
            text="Export CSV",
            command=self._export_csv,
        ).pack(side=tk.RIGHT)

        ttk.Button(
            btn_frame,
            text="Clear History",
            command=self._clear,
        ).pack(side=tk.RIGHT, padx=6)

    def add_prediction(self, mode: str, label: str, confidence: float) -> None:
        """Append a new prediction to the history log.

        Inserts the record at the top of the Treeview and trims
        the log to MAX_HISTORY entries.

        Args:
            mode: Source mode, e.g. 'Video' or 'Upload'.
            label: Predicted class label string.
            confidence: Prediction confidence as a float in [0, 1].
        """
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conf_pct = f"{confidence * 100:.1f}%"
        record = (timestamp, mode, label, conf_pct)
        self._records.insert(0, record)

        if len(self._records) > MAX_HISTORY:
            self._records = self._records[:MAX_HISTORY]

        self._tree.insert("", 0, values=record)

        # Remove excess rows from Treeview
        children = self._tree.get_children()
        if len(children) > MAX_HISTORY:
            for item in children[MAX_HISTORY:]:
                self._tree.delete(item)

    def _export_csv(self) -> None:
        """Export history records to predictions_history.csv."""
        if not self._records:
            messagebox.showinfo("No Data", "No predictions to export.")
            return

        path = "predictions_history.csv"
        try:
            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(COLUMNS)
                writer.writerows(self._records)
            messagebox.showinfo("Exported", f"History saved to {path}")
        except OSError as exc:
            messagebox.showerror("Export Failed", f"Could not write file:\n{exc}")

    def _clear(self) -> None:
        """Clear all history records from the panel."""
        self._records.clear()
        for item in self._tree.get_children():
            self._tree.delete(item)

    def get_records(self) -> List[Tuple[str, str, str, str]]:
        """Return a copy of all current history records.

        Returns:
            List of (timestamp, mode, label, confidence_pct) tuples.
        """
        return list(self._records)
