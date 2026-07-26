"""Time guard module for ISL Recognition System.

Controls access to the application based on configurable time windows,
providing countdown timers and status information.
"""

import datetime
from typing import Tuple


class TimeGuard:
    """Enforces time-based access control for the application.

    Compares current time against a configured operational window
    and provides helpers for countdown and status display.
    """

    def __init__(self, start_hour: int = 18, end_hour: int = 22) -> None:
        """Initialize TimeGuard with an operational window.

        Args:
            start_hour: Hour (0-23) when access window opens.
            end_hour: Hour (0-23) when access window closes.
        """
        self.start_hour = start_hour
        self.end_hour = end_hour

    def _get_current_time(self) -> datetime.time:
        """Return current local time. Overridable for testing.

        Returns:
            Current local time as datetime.time object.
        """
        return datetime.datetime.now().time()

    def is_active(self) -> bool:
        """Check whether current time is within the operational window.

        Returns:
            True if inside the window, False otherwise.
        """
        now = self._get_current_time()
        start = datetime.time(self.start_hour, 0, 0)
        end = datetime.time(self.end_hour, 0, 0)

        if start <= end:
            return start <= now < end
        # Handle overnight windows (e.g., 22:00 – 06:00)
        return now >= start or now < end

    def seconds_until_next_window(self) -> int:
        """Calculate seconds remaining until the next window opens.

        Returns:
            Integer number of seconds until the window opens.
            Returns 0 if currently inside the window.
        """
        if self.is_active():
            return 0

        now = datetime.datetime.now()
        start = now.replace(
            hour=self.start_hour, minute=0, second=0, microsecond=0
        )

        if now >= start:
            start += datetime.timedelta(days=1)

        delta = start - now
        return max(0, int(delta.total_seconds()))

    def countdown_string(self) -> str:
        """Return a HH:MM:SS formatted countdown to the next window.

        Returns:
            Formatted countdown string, e.g. '03:45:12'.
        """
        secs = self.seconds_until_next_window()
        hours, remainder = divmod(secs, 3600)
        minutes, seconds = divmod(remainder, 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    def status_string(self) -> str:
        """Return a human-readable status with emoji indicator.

        Returns:
            Status string showing ACTIVE or LOCKED state.
        """
        if self.is_active():
            return "ACTIVE ✅"
        countdown = self.countdown_string()
        return f"LOCKED 🔒 | Next window in: {countdown}"

    def update_window(self, start_hour: int, end_hour: int) -> None:
        """Update the operational window hours.

        Args:
            start_hour: New start hour (0-23).
            end_hour: New end hour (0-23).
        """
        self.start_hour = start_hour
        self.end_hour = end_hour
