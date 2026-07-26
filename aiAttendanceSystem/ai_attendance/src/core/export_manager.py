"""
src/core/export_manager.py
==========================
Export attendance records to CSV and XLSX files.

Filename convention
-------------------
    attendance_YYYY-MM-DD_HH-MM-SS_<8-char-session-id>.<ext>

All files are written to the configured export directory, which is
created automatically if it does not exist.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import List

import pandas as pd

from src.core.logger import get_logger
from src.utils.validators import ensure_writable_dir, sanitise_path

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_EXPORT_DIR = _ROOT / "exports"

_CSV_EXT  = ".csv"
_XLSX_EXT = ".xlsx"

# Display column order in exported files
_COLUMNS = ["name", "timestamp", "emotion", "confidence", "session_id"]


class ExportManager:
    """
    Write attendance records to CSV / XLSX files.

    Parameters
    ----------
    export_dir:
        Directory where exported files are saved.
    """

    def __init__(self, export_dir: Path = _DEFAULT_EXPORT_DIR) -> None:
        self._export_dir = sanitise_path(export_dir)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def export_csv(
        self,
        records: List[dict],
        session_id: str = "",
    ) -> Path:
        """
        Export *records* to a CSV file.

        Parameters
        ----------
        records:
            List of attendance record dicts.
        session_id:
            Session UUID used to build the unique filename.

        Returns
        -------
        Path
            Absolute path of the written file.

        Raises
        ------
        OSError
            If the file cannot be written.
        ValueError
            If *records* is empty.
        """
        path = self._build_path(session_id, _CSV_EXT)
        df = self._records_to_df(records)
        self._write(df, path, fmt="csv")
        return path

    def export_xlsx(
        self,
        records: List[dict],
        session_id: str = "",
    ) -> Path:
        """
        Export *records* to an XLSX file with formatted headers.

        Parameters
        ----------
        records:
            List of attendance record dicts.
        session_id:
            Session UUID used to build the unique filename.

        Returns
        -------
        Path
            Absolute path of the written file.

        Raises
        ------
        OSError
            If the file cannot be written.
        ValueError
            If *records* is empty.
        """
        path = self._build_path(session_id, _XLSX_EXT)
        df = self._records_to_df(records)
        self._write(df, path, fmt="xlsx")
        return path

    def export_both(
        self,
        records: List[dict],
        session_id: str = "",
    ) -> tuple[Path, Path]:
        """
        Export *records* to both CSV and XLSX.

        Returns
        -------
        tuple[Path, Path]
            ``(csv_path, xlsx_path)``
        """
        csv_path  = self.export_csv(records, session_id)
        xlsx_path = self.export_xlsx(records, session_id)
        return csv_path, xlsx_path

    def set_export_dir(self, path: str | Path) -> None:
        """Change the export directory at runtime."""
        self._export_dir = sanitise_path(path)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_path(self, session_id: str, ext: str) -> Path:
        """Construct a unique file path using the current timestamp."""
        ensure_writable_dir(self._export_dir)
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        # Use first 8 chars of session UUID for brevity
        uid = (session_id or "nosession")[:8]
        filename = f"attendance_{ts}_{uid}{ext}"
        return self._export_dir / filename

    @staticmethod
    def _records_to_df(records: List[dict]) -> pd.DataFrame:
        """Convert records list to a sorted DataFrame."""
        if not records:
            # Return empty DF with correct columns rather than raising
            return pd.DataFrame(columns=_COLUMNS)
        df = pd.DataFrame(records)
        # Ensure all expected columns are present
        for col in _COLUMNS:
            if col not in df.columns:
                df[col] = ""
        df = df[_COLUMNS].copy()
        # Sort by timestamp ascending
        df.sort_values("timestamp", inplace=True, ignore_index=True)
        return df

    def _write(self, df: pd.DataFrame, path: Path, fmt: str) -> None:
        """Write *df* to *path* in the specified *fmt*."""
        try:
            if fmt == "csv":
                df.to_csv(path, index=False, encoding="utf-8-sig")
            elif fmt == "xlsx":
                with pd.ExcelWriter(path, engine="openpyxl") as writer:
                    df.to_excel(writer, index=False, sheet_name="Attendance")
                    # Auto-fit column widths
                    ws = writer.sheets["Attendance"]
                    for col_cells in ws.columns:
                        max_len = max(
                            len(str(cell.value)) if cell.value else 0
                            for cell in col_cells
                        )
                        ws.column_dimensions[
                            col_cells[0].column_letter
                        ].width = min(max_len + 4, 40)
            else:
                raise ValueError(f"Unknown export format: {fmt!r}")

            log.info("Exported %d record(s) to %s", len(df), path)
        except OSError as exc:
            log.error("Export failed (%s): %s", path, exc)
            raise
