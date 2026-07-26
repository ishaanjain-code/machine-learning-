"""
src/core/scheduler.py
=====================
Daily automatic start / stop of attendance recording.

Uses APScheduler with the ``BackgroundScheduler`` so it runs on a daemon
thread and does not block the Qt event loop.

The scheduler fires two callbacks:
- ``on_start()``: Called at the configured start_time each day.
- ``on_stop()``:  Called at the configured end_time each day.

Both callbacks should be Qt-safe (they are invoked from a background thread;
callers must use ``QMetaObject.invokeMethod`` or Qt signals to update UI).

Usage::

    sched = AttendanceScheduler(
        on_start=lambda: print("START"),
        on_stop=lambda: print("STOP"),
    )
    sched.apply_config("08:00", "17:00", enabled=True)
    # ...
    sched.shutdown()
"""

from __future__ import annotations

from typing import Callable, Optional

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger

from src.core.logger import get_logger

log = get_logger(__name__)

_JOB_START = "attendance_start"
_JOB_STOP  = "attendance_stop"


class AttendanceScheduler:
    """
    Wrap APScheduler to automatically start and stop attendance recording.

    Parameters
    ----------
    on_start:
        Callable invoked at the configured start time each day.
    on_stop:
        Callable invoked at the configured end time each day.
    """

    def __init__(
        self,
        on_start: Optional[Callable[[], None]] = None,
        on_stop: Optional[Callable[[], None]] = None,
    ) -> None:
        self._on_start = on_start or (lambda: None)
        self._on_stop  = on_stop  or (lambda: None)

        import datetime as _dt
        try:
            import zoneinfo as _zi
            _tz = _zi.ZoneInfo("UTC")  # safe fallback; user-local time is applied via CronTrigger
        except Exception:
            import pytz as _pytz
            _tz = _pytz.utc

        self._scheduler = BackgroundScheduler(
            job_defaults={"coalesce": True, "max_instances": 1},
            timezone=_tz,
        )
        self._enabled = False
        self._start_time = "08:00"
        self._end_time   = "17:00"

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start the APScheduler background thread (idempotent)."""
        if not self._scheduler.running:
            self._scheduler.start()
            log.info("Attendance scheduler started.")

    def shutdown(self) -> None:
        """Shut down the scheduler gracefully (idempotent)."""
        if self._scheduler.running:
            self._scheduler.shutdown(wait=False)
            log.info("Attendance scheduler shut down.")

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------

    def apply_config(
        self,
        start_time: str,
        end_time: str,
        enabled: bool,
    ) -> None:
        """
        Apply new schedule configuration.

        Parameters
        ----------
        start_time:
            ``"HH:MM"`` string for daily recording start.
        end_time:
            ``"HH:MM"`` string for daily recording stop.
        enabled:
            If ``False``, existing jobs are removed (no auto-trigger).
        """
        self._start_time = start_time
        self._end_time   = end_time
        self._enabled    = enabled

        if not self._scheduler.running:
            self.start()

        self._remove_jobs()

        if enabled:
            self._add_job(_JOB_START, start_time, self._on_start)
            self._add_job(_JOB_STOP,  end_time,   self._on_stop)
            log.info(
                "Auto-schedule enabled: start=%s, stop=%s", start_time, end_time
            )
        else:
            log.info("Auto-schedule disabled.")

    def set_callbacks(
        self,
        on_start: Optional[Callable[[], None]] = None,
        on_stop:  Optional[Callable[[], None]] = None,
    ) -> None:
        """Replace start/stop callbacks and re-schedule if active."""
        if on_start is not None:
            self._on_start = on_start
        if on_stop is not None:
            self._on_stop = on_stop
        if self._enabled:
            self.apply_config(self._start_time, self._end_time, True)

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    @property
    def is_enabled(self) -> bool:
        """``True`` if auto-scheduling is active."""
        return self._enabled

    @property
    def start_time(self) -> str:
        return self._start_time

    @property
    def end_time(self) -> str:
        return self._end_time

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _add_job(self, job_id: str, hhmm: str, func: Callable) -> None:
        hour, minute = map(int, hhmm.split(":"))
        try:
            self._scheduler.add_job(
                func=func,
                trigger=CronTrigger(hour=hour, minute=minute),
                id=job_id,
                replace_existing=True,
            )
            log.debug("Scheduled job '%s' at %s", job_id, hhmm)
        except Exception as exc:
            log.error("Failed to schedule job '%s': %s", job_id, exc)

    def _remove_jobs(self) -> None:
        for job_id in (_JOB_START, _JOB_STOP):
            try:
                self._scheduler.remove_job(job_id)
            except Exception:
                pass  # Job may not exist yet
