"""
src/core/config_manager.py
==========================
Load, validate, persist and password-protect application configuration.

Schema (config/config.json)
---------------------------
{
    "password_hash": "<bcrypt hash or empty string>",
    "start_time": "08:00",
    "end_time": "17:00",
    "auto_schedule_enabled": false,
    "camera_index": 0,
    "recognition_tolerance": 0.5,
    "cooldown_seconds": 30,
    "export_dir": "exports",
    "roster_path": "roster/roster.csv",
    "log_level": "INFO",
    "frame_width": 1280,
    "frame_height": 720,
    "detection_confidence": 0.7
}

Security notes:
- Password is stored as a bcrypt hash; plaintext is never written to disk.
- Config file is read with strict JSON parsing; unexpected keys are ignored.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import bcrypt

from src.core.logger import get_logger
from src.utils.validators import (
    validate_confidence_threshold,
    validate_positive_int,
    validate_time_string,
)

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = _ROOT / "config" / "config.json"

# ---------------------------------------------------------------------------
# Default configuration
# ---------------------------------------------------------------------------
_DEFAULTS: dict[str, Any] = {
    "password_hash": "",          # empty → no password set yet
    "start_time": "08:00",
    "end_time": "17:00",
    "auto_schedule_enabled": False,
    "camera_index": 0,
    "recognition_tolerance": 0.50,
    "cooldown_seconds": 30,
    "export_dir": str(_ROOT / "exports"),
    "roster_path": str(_ROOT / "roster" / "roster.csv"),
    "log_level": "INFO",
    "frame_width": 1280,
    "frame_height": 720,
    "detection_confidence": 0.70,
}


class ConfigManager:
    """
    Thread-safe (read-side) singleton-like config manager.

    Use the module-level :func:`get_config` factory to obtain the
    application-wide instance.
    """

    def __init__(self, config_path: Path = CONFIG_PATH) -> None:
        self._path = config_path
        self._data: dict[str, Any] = {}
        self._load()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(self, key: str, default: Any = None) -> Any:
        """Return the value for *key*, or *default* if missing."""
        return self._data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        """
        Update *key* → *value* in memory **and** persist to disk.

        Raises
        ------
        ValueError
            If the key is unknown or the value fails validation.
        """
        self._validate_pair(key, value)
        self._data[key] = value
        self._save()
        log.debug("Config updated: %s = %r", key, value)

    def get_all(self) -> dict[str, Any]:
        """Return a shallow copy of the entire config dict."""
        return dict(self._data)

    # ------------------------------------------------------------------
    # Password handling
    # ------------------------------------------------------------------

    def is_password_set(self) -> bool:
        """Return ``True`` if a password hash is stored."""
        return bool(self._data.get("password_hash", ""))

    def set_password(self, plaintext: str) -> None:
        """
        Hash *plaintext* with bcrypt and persist.

        Raises
        ------
        ValueError
            If *plaintext* is empty.
        """
        if not plaintext:
            raise ValueError("Password must not be empty.")
        hashed = bcrypt.hashpw(
            plaintext.encode("utf-8"), bcrypt.gensalt(rounds=12)
        )
        self._data["password_hash"] = hashed.decode("utf-8")
        self._save()
        log.info("Settings password updated.")

    def verify_password(self, plaintext: str) -> bool:
        """
        Return ``True`` if *plaintext* matches the stored bcrypt hash.

        Always returns ``False`` if no password is set.
        """
        stored = self._data.get("password_hash", "")
        if not stored:
            return False
        try:
            return bcrypt.checkpw(
                plaintext.encode("utf-8"), stored.encode("utf-8")
            )
        except Exception as exc:
            log.warning("Password verification error: %s", exc)
            return False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load(self) -> None:
        """Load config from disk, falling back to defaults for missing keys."""
        self._data = dict(_DEFAULTS)

        if not self._path.exists():
            log.info("Config file not found — writing defaults to %s", self._path)
            self._save()
            return

        try:
            with open(self._path, "r", encoding="utf-8") as fh:
                on_disk: dict[str, Any] = json.load(fh)
        except (json.JSONDecodeError, OSError) as exc:
            log.warning(
                "Could not read config (%s) — using defaults.", exc
            )
            return

        # Merge: only accept known keys
        for key in _DEFAULTS:
            if key in on_disk:
                self._data[key] = on_disk[key]

        log.debug("Configuration loaded from %s", self._path)

    def _save(self) -> None:
        """Persist current in-memory config to disk."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(self._data, fh, indent=2)
            # Atomic replace
            os.replace(tmp, self._path)
        except OSError as exc:
            log.error("Failed to save config: %s", exc)
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            raise

    @staticmethod
    def _validate_pair(key: str, value: Any) -> None:
        """Raise ``ValueError`` for invalid key/value combinations."""
        if key not in _DEFAULTS:
            raise ValueError(f"Unknown config key: {key!r}")

        validators = {
            "start_time": lambda v: validate_time_string(v),
            "end_time": lambda v: validate_time_string(v),
            "recognition_tolerance": lambda v: validate_confidence_threshold(v),
            "detection_confidence": lambda v: validate_confidence_threshold(v),
            "cooldown_seconds": lambda v: validate_positive_int(v, "cooldown_seconds"),
            "camera_index": lambda v: validate_positive_int(v, "camera_index")
            if int(v) > 0
            else int(v),  # 0 is valid
            "frame_width": lambda v: validate_positive_int(v, "frame_width"),
            "frame_height": lambda v: validate_positive_int(v, "frame_height"),
        }

        if key in validators:
            validators[key](value)


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------
_instance: ConfigManager | None = None


def get_config() -> ConfigManager:
    """
    Return the application-wide :class:`ConfigManager` singleton.

    Creates the instance on first call.
    """
    global _instance
    if _instance is None:
        _instance = ConfigManager()
    return _instance
