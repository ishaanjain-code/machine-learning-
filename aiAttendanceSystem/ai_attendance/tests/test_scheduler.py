"""
tests/test_scheduler.py
=======================
Unit tests for src/core/scheduler.py

APScheduler is started and shut down per test; no real clock jobs fire.
We verify job registration and callback routing without waiting for cron triggers.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch, call

import pytest

from src.core.scheduler import AttendanceScheduler, _JOB_START, _JOB_STOP


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sched():
    """Provide a fresh scheduler that is shut down after the test."""
    s = AttendanceScheduler()
    yield s
    s.shutdown()


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------

class TestLifecycle:
    def test_start_makes_scheduler_running(self, sched):
        sched.start()
        assert sched._scheduler.running

    def test_shutdown_stops_scheduler(self, sched):
        sched.start()
        sched.shutdown()
        assert not sched._scheduler.running

    def test_double_start_is_safe(self, sched):
        sched.start()
        sched.start()   # idempotent
        assert sched._scheduler.running

    def test_double_shutdown_is_safe(self, sched):
        sched.start()
        sched.shutdown()
        sched.shutdown()   # idempotent — no exception


# ---------------------------------------------------------------------------
# apply_config
# ---------------------------------------------------------------------------

class TestApplyConfig:
    def test_enabled_registers_two_jobs(self, sched):
        sched.apply_config("08:00", "17:00", enabled=True)
        job_ids = {job.id for job in sched._scheduler.get_jobs()}
        assert _JOB_START in job_ids
        assert _JOB_STOP  in job_ids

    def test_disabled_removes_jobs(self, sched):
        sched.apply_config("08:00", "17:00", enabled=True)
        sched.apply_config("08:00", "17:00", enabled=False)
        job_ids = {job.id for job in sched._scheduler.get_jobs()}
        assert _JOB_START not in job_ids
        assert _JOB_STOP  not in job_ids

    def test_properties_updated(self, sched):
        sched.apply_config("09:30", "18:15", enabled=True)
        assert sched.start_time == "09:30"
        assert sched.end_time   == "18:15"
        assert sched.is_enabled

    def test_enabled_false_sets_is_enabled_false(self, sched):
        sched.apply_config("08:00", "17:00", enabled=False)
        assert not sched.is_enabled

    def test_apply_config_replaces_existing_jobs(self, sched):
        sched.apply_config("08:00", "17:00", enabled=True)
        sched.apply_config("10:00", "18:00", enabled=True)
        jobs = {job.id: job for job in sched._scheduler.get_jobs()}
        # Should still be exactly 2 jobs (replace_existing=True)
        assert len(jobs) == 2


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------

class TestCallbacks:
    def test_set_callbacks_updates_on_start(self, sched):
        mock_start = MagicMock()
        mock_stop  = MagicMock()
        sched.set_callbacks(on_start=mock_start, on_stop=mock_stop)
        assert sched._on_start is mock_start
        assert sched._on_stop  is mock_stop

    def test_set_callbacks_partial_update(self, sched):
        original_stop  = sched._on_stop
        mock_start = MagicMock()
        sched.set_callbacks(on_start=mock_start)
        assert sched._on_start is mock_start
        assert sched._on_stop  is original_stop

    def test_callback_not_called_on_disabled_schedule(self, sched):
        mock_start = MagicMock()
        mock_stop  = MagicMock()
        sched.set_callbacks(on_start=mock_start, on_stop=mock_stop)
        sched.apply_config("08:00", "17:00", enabled=False)
        # No jobs → callbacks never fire (we verify no jobs registered)
        assert not sched._scheduler.get_jobs()

    def test_default_callbacks_are_no_ops(self, sched):
        # Should not raise
        sched._on_start()
        sched._on_stop()


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_midnight_times_accepted(self, sched):
        sched.apply_config("00:00", "23:59", enabled=True)
        jobs = {job.id for job in sched._scheduler.get_jobs()}
        assert _JOB_START in jobs
        assert _JOB_STOP  in jobs

    def test_scheduler_starts_automatically_on_apply_config(self):
        sched = AttendanceScheduler()
        assert not sched._scheduler.running
        sched.apply_config("08:00", "17:00", enabled=True)
        assert sched._scheduler.running
        sched.shutdown()
