"""
src/core/attendance_manager.py
==============================
Manage attendance records for a single session.

Responsibilities
----------------
- Accept recognition events and deduplicate them (per-person cooldown).
- Maintain an ordered in-memory record list.
- Enforce no-duplicate-per-session rule (one entry per person per session).
- Reconcile against an optional roster CSV at session end.
- Emit Qt signals via a lightweight observer pattern so the UI can update.
- Delegate export to :mod:`src.core.export_manager`.

Record schema (dict)
---------------------
{
    "name":       str,        # Recognised person name
    "timestamp":  str,        # ISO-8601 local datetime string
    "emotion":    str,        # Dominant emotion label
    "confidence": float,      # Recognition confidence 0–1
    "session_id": str,        # UUID4 for this session
}
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, List, Optional

import pandas as pd

from src.core.logger import get_logger
from src.utils.validators import sanitise_path

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Type alias for observer callbacks
# ---------------------------------------------------------------------------
RecordObserver = Callable[[dict], None]


class AttendanceManager:
    """
    In-session attendance tracker.

    Parameters
    ----------
    cooldown_seconds:
        Minimum seconds between successive records for the same person.
    roster_path:
        Optional path to a roster CSV with at least a ``name`` column.
    """

    def __init__(
        self,
        cooldown_seconds: int = 30,
        roster_path: Optional[Path] = None,
    ) -> None:
        self._cooldown = timedelta(seconds=max(1, cooldown_seconds))
        self._roster_path = roster_path

        self._session_id: str = ""
        self._records: List[dict] = []
        self._last_seen: dict[str, datetime] = {}  # name → last record time
        self._session_names: set[str] = set()      # names recorded this session
        self._observers: List[RecordObserver] = []

        self._roster_names: set[str] = set()
        if roster_path:
            self._load_roster(roster_path)

    # ------------------------------------------------------------------
    # Session lifecycle
    # ------------------------------------------------------------------

    def start_session(self) -> str:
        """
        Begin a new attendance session.

        Clears per-session state (records, cooldown cache) but retains the
        roster.  Returns the new session UUID.
        """
        self._session_id = str(uuid.uuid4())
        self._records = []
        self._last_seen = {}
        self._session_names = set()
        log.info("Attendance session started: %s", self._session_id)
        return self._session_id

    def stop_session(self) -> List[dict]:
        """
        End the current session.

        Returns
        -------
        List[dict]
            All records captured in this session (copy).
        """
        log.info(
            "Session %s ended with %d record(s).",
            self._session_id,
            len(self._records),
        )
        return list(self._records)

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def record(
        self,
        name: str,
        emotion: str = "neutral",
        confidence: float = 1.0,
    ) -> Optional[dict]:
        """
        Attempt to record attendance for *name*.

        Returns the new record dict if accepted, ``None`` if deduplicated.

        Deduplication rules (both must pass):
        1. Person not already in this session's set.
        2. Cooldown window has elapsed since their last record.
        """
        if not self._session_id:
            log.warning("record() called before start_session() — ignoring.")
            return None

        if not name or name.lower() == "unknown":
            return None

        now = datetime.now()

        # --- Cooldown check ---
        last = self._last_seen.get(name)
        if last is not None and (now - last) < self._cooldown:
            log.debug(
                "Cooldown active for %s (%.1fs remaining).",
                name,
                (self._cooldown - (now - last)).total_seconds(),
            )
            return None

        # --- Per-session duplicate check ---
        if name in self._session_names:
            # Already recorded; update last_seen to reset cooldown timer
            self._last_seen[name] = now
            log.debug("Duplicate suppressed for %s (already in session).", name)
            return None

        rec = {
            "name": name,
            "timestamp": now.isoformat(timespec="seconds"),
            "emotion": emotion,
            "confidence": round(float(confidence), 4),
            "session_id": self._session_id,
        }

        self._records.append(rec)
        self._session_names.add(name)
        self._last_seen[name] = now

        log.info("Attendance recorded: %s | %s | conf=%.2f", name, emotion, confidence)

        for obs in self._observers:
            try:
                obs(rec)
            except Exception as exc:
                log.error("Observer error: %s", exc)

        return rec

    # ------------------------------------------------------------------
    # Observers (lightweight pub/sub for UI updates)
    # ------------------------------------------------------------------

    def add_observer(self, callback: RecordObserver) -> None:
        """Register *callback* to be called on every new record."""
        if callback not in self._observers:
            self._observers.append(callback)

    def remove_observer(self, callback: RecordObserver) -> None:
        """Unregister *callback*."""
        self._observers = [o for o in self._observers if o is not callback]

    # ------------------------------------------------------------------
    # Roster reconciliation
    # ------------------------------------------------------------------

    def load_roster(self, path: str | Path) -> None:
        """
        Load (or replace) the roster from a CSV file.

        The CSV must contain a ``name`` column.  Case-insensitive matching is
        used during reconciliation.

        Raises
        ------
        ValueError
            If the file cannot be read or has no ``name`` column.
        """
        self._load_roster(sanitise_path(path))

    def reconcile(self) -> dict[str, list[str]]:
        """
        Compare session records against the roster.

        Returns
        -------
        dict with keys:
            ``"present"``  — names in roster AND recorded this session.
            ``"absent"``   — names in roster but NOT recorded.
            ``"extra"``    — names recorded but NOT in roster.
        """
        if not self._roster_names:
            log.info("No roster loaded — reconciliation skipped.")
            return {"present": [], "absent": [], "extra": []}

        roster_lower = {n.lower(): n for n in self._roster_names}
        session_lower = {n.lower(): n for n in self._session_names}

        present = [roster_lower[n] for n in roster_lower if n in session_lower]
        absent  = [roster_lower[n] for n in roster_lower if n not in session_lower]
        extra   = [session_lower[n] for n in session_lower if n not in roster_lower]

        log.info(
            "Reconciliation: %d present, %d absent, %d extra.",
            len(present), len(absent), len(extra),
        )
        return {"present": sorted(present), "absent": sorted(absent), "extra": sorted(extra)}

    # ------------------------------------------------------------------
    # Data access
    # ------------------------------------------------------------------

    def get_records(self) -> List[dict]:
        """Return a copy of all records in the current session."""
        return list(self._records)

    def get_dataframe(self) -> pd.DataFrame:
        """Return session records as a :class:`pandas.DataFrame`."""
        if not self._records:
            return pd.DataFrame(
                columns=["name", "timestamp", "emotion", "confidence", "session_id"]
            )
        return pd.DataFrame(self._records)

    def record_count(self) -> int:
        """Number of records in the current session."""
        return len(self._records)

    def session_id(self) -> str:
        """Current session UUID."""
        return self._session_id

    def is_active(self) -> bool:
        """``True`` if a session has been started."""
        return bool(self._session_id)

    def roster_names(self) -> list[str]:
        """Return sorted roster names (empty list if no roster loaded)."""
        return sorted(self._roster_names)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_roster(self, path: Path) -> None:
        if not path.exists():
            log.warning("Roster file not found: %s", path)
            return
        try:
            df = pd.read_csv(path, dtype=str)
            if "name" not in df.columns:
                raise ValueError(f"Roster CSV must have a 'name' column: {path}")
            self._roster_names = set(df["name"].dropna().str.strip())
            log.info("Roster loaded: %d names from %s", len(self._roster_names), path)
        except (pd.errors.ParserError, OSError) as exc:
            log.error("Failed to load roster: %s", exc)
            raise ValueError(f"Could not read roster CSV: {exc}") from exc
