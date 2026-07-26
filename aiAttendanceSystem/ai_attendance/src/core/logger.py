"""
src/core/logger.py
==================
Centralized logging configuration for the AI Attendance System.

Features:
- RotatingFileHandler (10 MB × 5 backups)
- Console handler with configurable level
- Single call to get_logger() from any module
- No raw frame data is ever logged (enforced by callers)
"""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
LOG_DIR = Path(__file__).resolve().parents[2] / "logs"
LOG_FILE = LOG_DIR / "attendance.log"

MAX_BYTES: int = 10 * 1024 * 1024   # 10 MB
BACKUP_COUNT: int = 5

_DEFAULT_FILE_LEVEL: int = logging.DEBUG
_DEFAULT_CONSOLE_LEVEL: int = logging.INFO

_FORMATTER = logging.Formatter(
    fmt="%(asctime)s [%(levelname)-8s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

# Guard against double-initialisation when module is re-imported
_initialised: bool = False


def _ensure_log_dir() -> None:
    """Create the log directory if it does not already exist."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)


def setup_logging(
    file_level: int = _DEFAULT_FILE_LEVEL,
    console_level: int = _DEFAULT_CONSOLE_LEVEL,
) -> None:
    """
    Initialise the root logger with rotating-file and console handlers.

    This should be called **once** at application startup (main_window.py or
    scripts/train.py). Subsequent calls are safe (no-ops).

    Parameters
    ----------
    file_level:
        Logging level written to the rotating log file.
    console_level:
        Logging level written to stdout.
    """
    global _initialised
    if _initialised:
        return

    _ensure_log_dir()

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)  # handlers filter individually

    # --- Rotating file handler -------------------------------------------
    try:
        fh = RotatingFileHandler(
            LOG_FILE,
            maxBytes=MAX_BYTES,
            backupCount=BACKUP_COUNT,
            encoding="utf-8",
        )
        fh.setLevel(file_level)
        fh.setFormatter(_FORMATTER)
        root.addHandler(fh)
    except OSError as exc:
        # Fallback: warn on stderr but do not crash the application
        print(f"[WARN] Could not open log file {LOG_FILE}: {exc}", file=sys.stderr)

    # --- Console handler -------------------------------------------------
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(console_level)
    ch.setFormatter(_FORMATTER)
    root.addHandler(ch)

    _initialised = True


def get_logger(name: str) -> logging.Logger:
    """
    Return a named logger.

    Callers should use ``__name__`` as the name so the logger hierarchy
    mirrors the package structure, e.g.::

        log = get_logger(__name__)

    Parameters
    ----------
    name:
        Logger name, typically ``__name__``.

    Returns
    -------
    logging.Logger
    """
    return logging.getLogger(name)
