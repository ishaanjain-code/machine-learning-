"""
tests/test_export_manager.py
============================
Unit tests for src/core/export_manager.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.core.export_manager import ExportManager, _COLUMNS


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

SAMPLE_RECORDS = [
    {
        "name": "Alice",
        "timestamp": "2024-06-01T09:01:00",
        "emotion": "happy",
        "confidence": 0.95,
        "session_id": "abc12345-0000-0000-0000-000000000000",
    },
    {
        "name": "Bob",
        "timestamp": "2024-06-01T09:02:30",
        "emotion": "neutral",
        "confidence": 0.80,
        "session_id": "abc12345-0000-0000-0000-000000000000",
    },
]


# ---------------------------------------------------------------------------
# CSV export
# ---------------------------------------------------------------------------

class TestExportCSV:
    def test_csv_file_created(self, export_manager, tmp_dir):
        path = export_manager.export_csv(SAMPLE_RECORDS, session_id="abc12345")
        assert path.exists()
        assert path.suffix == ".csv"

    def test_csv_filename_contains_session_prefix(self, export_manager):
        path = export_manager.export_csv(SAMPLE_RECORDS, session_id="deadbeef-aabb")
        assert "deadbeef" in path.name

    def test_csv_filename_unique_per_call(self, export_manager):
        import time
        p1 = export_manager.export_csv(SAMPLE_RECORDS, session_id="s1")
        time.sleep(0.01)
        p2 = export_manager.export_csv(SAMPLE_RECORDS, session_id="s2")
        assert p1 != p2

    def test_csv_contains_all_records(self, export_manager):
        path = export_manager.export_csv(SAMPLE_RECORDS)
        df = pd.read_csv(path)
        assert len(df) == 2
        assert set(df["name"]) == {"Alice", "Bob"}

    def test_csv_column_order(self, export_manager):
        path = export_manager.export_csv(SAMPLE_RECORDS)
        df = pd.read_csv(path)
        assert list(df.columns) == _COLUMNS

    def test_csv_empty_records_creates_header_only(self, export_manager):
        path = export_manager.export_csv([], session_id="empty")
        df = pd.read_csv(path)
        assert len(df) == 0
        assert list(df.columns) == _COLUMNS

    def test_csv_sorted_by_timestamp(self, export_manager):
        records = [
            {**SAMPLE_RECORDS[1]},  # 09:02:30 first
            {**SAMPLE_RECORDS[0]},  # 09:01:00 second
        ]
        path = export_manager.export_csv(records)
        df = pd.read_csv(path)
        assert df.iloc[0]["name"] == "Alice"   # earlier timestamp first


# ---------------------------------------------------------------------------
# XLSX export
# ---------------------------------------------------------------------------

class TestExportXLSX:
    def test_xlsx_file_created(self, export_manager):
        path = export_manager.export_xlsx(SAMPLE_RECORDS, session_id="aabbccdd")
        assert path.exists()
        assert path.suffix == ".xlsx"

    def test_xlsx_contains_correct_data(self, export_manager):
        path = export_manager.export_xlsx(SAMPLE_RECORDS)
        df = pd.read_excel(path, sheet_name="Attendance")
        assert len(df) == 2
        assert "name" in df.columns
        assert "Alice" in df["name"].values

    def test_xlsx_sheet_named_attendance(self, export_manager):
        path = export_manager.export_xlsx(SAMPLE_RECORDS)
        import openpyxl
        wb = openpyxl.load_workbook(path)
        assert "Attendance" in wb.sheetnames

    def test_xlsx_empty_records_creates_file(self, export_manager):
        path = export_manager.export_xlsx([], session_id="empty")
        assert path.exists()
        df = pd.read_excel(path, sheet_name="Attendance")
        assert len(df) == 0


# ---------------------------------------------------------------------------
# Both
# ---------------------------------------------------------------------------

class TestExportBoth:
    def test_export_both_creates_two_files(self, export_manager):
        csv_p, xlsx_p = export_manager.export_both(SAMPLE_RECORDS, "testsid1")
        assert csv_p.exists()
        assert xlsx_p.exists()
        assert csv_p.suffix == ".csv"
        assert xlsx_p.suffix == ".xlsx"

    def test_export_both_unique_names(self, export_manager):
        import time
        csv1, xlsx1 = export_manager.export_both(SAMPLE_RECORDS, "sess1111")
        time.sleep(0.01)
        csv2, xlsx2 = export_manager.export_both(SAMPLE_RECORDS, "sess2222")
        assert csv1 != csv2
        assert xlsx1 != xlsx2


# ---------------------------------------------------------------------------
# Directory management
# ---------------------------------------------------------------------------

class TestDirectoryManagement:
    def test_export_dir_created_if_missing(self, tmp_dir):
        new_dir = tmp_dir / "nested" / "exports"
        mgr = ExportManager(export_dir=new_dir)
        mgr.export_csv(SAMPLE_RECORDS)
        assert new_dir.exists()

    def test_set_export_dir_changes_destination(self, export_manager, tmp_dir):
        new_dir = tmp_dir / "other_exports"
        export_manager.set_export_dir(new_dir)
        path = export_manager.export_csv(SAMPLE_RECORDS)
        assert path.parent == new_dir


# ---------------------------------------------------------------------------
# Confidence formatting
# ---------------------------------------------------------------------------

class TestDataFormatting:
    def test_confidence_preserved_in_csv(self, export_manager):
        path = export_manager.export_csv(SAMPLE_RECORDS)
        df = pd.read_csv(path)
        alice_row = df[df["name"] == "Alice"].iloc[0]
        assert float(alice_row["confidence"]) == pytest.approx(0.95, abs=0.001)
