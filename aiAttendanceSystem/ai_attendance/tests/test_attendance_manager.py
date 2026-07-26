"""
tests/test_attendance_manager.py
================================
Unit tests for src/core/attendance_manager.py
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from src.core.attendance_manager import AttendanceManager


# ---------------------------------------------------------------------------
# Session lifecycle
# ---------------------------------------------------------------------------

class TestSessionLifecycle:
    def test_start_session_returns_uuid(self):
        mgr = AttendanceManager()
        sid = mgr.start_session()
        assert len(sid) == 36  # UUID4 format
        assert "-" in sid

    def test_start_session_clears_previous_records(self):
        mgr = AttendanceManager(cooldown_seconds=0)
        mgr.start_session()
        mgr.record("Alice")
        assert mgr.record_count() == 1

        mgr.start_session()
        assert mgr.record_count() == 0

    def test_stop_session_returns_records_copy(self):
        mgr = AttendanceManager(cooldown_seconds=0)
        mgr.start_session()
        mgr.record("Alice")
        records = mgr.stop_session()
        assert len(records) == 1
        assert records[0]["name"] == "Alice"

    def test_is_active_reflects_state(self):
        mgr = AttendanceManager()
        assert not mgr.is_active()
        mgr.start_session()
        assert mgr.is_active()

    def test_session_id_accessible(self):
        mgr = AttendanceManager()
        sid = mgr.start_session()
        assert mgr.session_id() == sid


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------

class TestRecord:
    def test_record_returns_dict_on_success(self):
        mgr = AttendanceManager(cooldown_seconds=0)
        mgr.start_session()
        rec = mgr.record("Alice", emotion="happy", confidence=0.95)
        assert rec is not None
        assert rec["name"] == "Alice"
        assert rec["emotion"] == "happy"
        assert rec["confidence"] == pytest.approx(0.95, abs=1e-4)

    def test_record_without_session_returns_none(self):
        mgr = AttendanceManager()
        result = mgr.record("Alice")
        assert result is None

    def test_unknown_name_ignored(self):
        mgr = AttendanceManager(cooldown_seconds=0)
        mgr.start_session()
        assert mgr.record("Unknown") is None
        assert mgr.record("") is None

    def test_per_session_dedup_prevents_second_entry(self):
        mgr = AttendanceManager(cooldown_seconds=0)
        mgr.start_session()
        r1 = mgr.record("Alice")
        r2 = mgr.record("Alice")
        assert r1 is not None
        assert r2 is None
        assert mgr.record_count() == 1

    def test_cooldown_prevents_rapid_rerecord(self):
        mgr = AttendanceManager(cooldown_seconds=60)
        mgr.start_session()
        # Override session check by resetting session names to force cooldown path
        # (simulate a scenario where session set is cleared but cooldown is active)
        mgr.record("Alice")
        mgr._session_names.discard("Alice")  # bypass session dedup
        result = mgr.record("Alice")
        assert result is None  # cooldown active

    def test_record_after_cooldown_allowed(self):
        """Once cooldown expires AND session dedup is cleared, recording succeeds."""
        mgr = AttendanceManager(cooldown_seconds=1)
        mgr.start_session()
        mgr.record("Bob")

        # Bypass both guards to simulate a new session tick
        mgr._session_names.discard("Bob")
        from datetime import datetime, timedelta
        mgr._last_seen["Bob"] = datetime.now() - timedelta(seconds=2)

        result = mgr.record("Bob")
        # Now accepted — cooldown elapsed and session dedup cleared
        assert result is not None
        assert result["name"] == "Bob"

    def test_record_stores_session_id(self):
        mgr = AttendanceManager(cooldown_seconds=0)
        sid = mgr.start_session()
        rec = mgr.record("Carol")
        assert rec["session_id"] == sid

    def test_confidence_rounded_to_4dp(self):
        mgr = AttendanceManager(cooldown_seconds=0)
        mgr.start_session()
        rec = mgr.record("Dave", confidence=0.123456789)
        assert rec["confidence"] == pytest.approx(0.1235, abs=1e-4)

    def test_multiple_different_people_all_recorded(self):
        mgr = AttendanceManager(cooldown_seconds=0)
        mgr.start_session()
        for name in ["Alice", "Bob", "Carol"]:
            mgr.record(name)
        assert mgr.record_count() == 3


# ---------------------------------------------------------------------------
# Observers
# ---------------------------------------------------------------------------

class TestObservers:
    def test_observer_called_on_record(self):
        received = []
        mgr = AttendanceManager(cooldown_seconds=0)
        mgr.add_observer(received.append)
        mgr.start_session()
        mgr.record("Alice")
        assert len(received) == 1
        assert received[0]["name"] == "Alice"

    def test_observer_not_called_on_dedup(self):
        received = []
        mgr = AttendanceManager(cooldown_seconds=0)
        mgr.add_observer(received.append)
        mgr.start_session()
        mgr.record("Alice")
        mgr.record("Alice")  # deduped
        assert len(received) == 1

    def test_observer_removal(self):
        received = []

        def my_observer(rec):
            received.append(rec)

        mgr = AttendanceManager(cooldown_seconds=0)
        mgr.add_observer(my_observer)
        mgr.remove_observer(my_observer)
        mgr.start_session()
        mgr.record("Alice")
        assert len(received) == 0

    def test_faulty_observer_does_not_crash(self):
        def bad_observer(rec):
            raise RuntimeError("observer exploded")

        mgr = AttendanceManager(cooldown_seconds=0)
        mgr.add_observer(bad_observer)
        mgr.start_session()
        # Should not raise
        mgr.record("Alice")
        assert mgr.record_count() == 1


# ---------------------------------------------------------------------------
# Roster reconciliation
# ---------------------------------------------------------------------------

class TestRosterReconciliation:
    def test_reconcile_without_roster_returns_empty(self):
        mgr = AttendanceManager(cooldown_seconds=0)
        mgr.start_session()
        result = mgr.reconcile()
        assert result == {"present": [], "absent": [], "extra": []}

    def test_reconcile_correct_buckets(self, roster_csv):
        mgr = AttendanceManager(cooldown_seconds=0)
        mgr.load_roster(roster_csv)
        mgr.start_session()
        mgr.record("Alice")    # in roster → present
        mgr.record("Dave")     # not in roster → extra
        # Bob, Charlie not recorded → absent

        result = mgr.reconcile()
        assert "Alice" in result["present"]
        assert "Bob"   in result["absent"]
        assert "Charlie" in result["absent"]
        assert "Dave"  in result["extra"]

    def test_reconcile_case_insensitive(self, roster_csv):
        mgr = AttendanceManager(cooldown_seconds=0)
        mgr.load_roster(roster_csv)
        mgr.start_session()
        mgr.record("alice")   # matches "Alice" in roster

        result = mgr.reconcile()
        # "alice" lowercase matches roster entry
        assert len(result["present"]) == 1

    def test_invalid_roster_raises(self, tmp_dir):
        mgr = AttendanceManager()
        bad = tmp_dir / "no_name_col.csv"
        bad.write_text("id,department\n1,Engineering\n", encoding="utf-8")
        with pytest.raises(ValueError, match="'name' column"):
            mgr.load_roster(bad)

    def test_missing_roster_file_does_not_crash(self, tmp_dir):
        mgr = AttendanceManager(
            roster_path=tmp_dir / "nonexistent.csv"
        )
        # Should silently skip — no exception
        assert mgr.roster_names() == []


# ---------------------------------------------------------------------------
# Data access
# ---------------------------------------------------------------------------

class TestDataAccess:
    def test_get_records_returns_copy(self):
        mgr = AttendanceManager(cooldown_seconds=0)
        mgr.start_session()
        mgr.record("Alice")
        records = mgr.get_records()
        records.clear()
        assert mgr.record_count() == 1  # original unaffected

    def test_get_dataframe_columns(self):
        mgr = AttendanceManager(cooldown_seconds=0)
        mgr.start_session()
        mgr.record("Alice")
        df = mgr.get_dataframe()
        assert set(["name", "timestamp", "emotion", "confidence", "session_id"]).issubset(
            df.columns
        )

    def test_get_dataframe_empty_session(self):
        mgr = AttendanceManager()
        df = mgr.get_dataframe()
        assert len(df) == 0
        assert "name" in df.columns

    def test_record_count_increments(self):
        mgr = AttendanceManager(cooldown_seconds=0)
        mgr.start_session()
        assert mgr.record_count() == 0
        mgr.record("Alice")
        assert mgr.record_count() == 1
        mgr.record("Bob")
        assert mgr.record_count() == 2
