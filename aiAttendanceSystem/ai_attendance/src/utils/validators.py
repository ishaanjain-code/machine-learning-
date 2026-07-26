"""
src/utils/validators.py
=======================
Input sanitisation and validation helpers.

All functions raise ``ValueError`` with a human-readable message on failure
so callers can display the message directly in the UI.
"""

from __future__ import annotations

import re
from pathlib import Path


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

def sanitise_path(raw: str | Path) -> Path:
    """
    Resolve and return an absolute Path.

    Raises
    ------
    ValueError
        If *raw* is empty or contains null bytes.
    """
    if not raw:
        raise ValueError("Path must not be empty.")
    raw_str = str(raw)
    if "\x00" in raw_str:
        raise ValueError("Path must not contain null bytes.")
    return Path(raw_str).resolve()


def ensure_writable_dir(path: str | Path) -> Path:
    """
    Ensure *path* is a writable directory, creating it if needed.

    Returns
    -------
    Path
        The resolved, verified directory path.

    Raises
    ------
    ValueError
        If the path exists but is not a directory, or is not writable.
    """
    p = sanitise_path(path)
    p.mkdir(parents=True, exist_ok=True)
    if not p.is_dir():
        raise ValueError(f"Path is not a directory: {p}")
    # Quick write-permission probe
    probe = p / ".write_probe"
    try:
        probe.touch()
        probe.unlink()
    except OSError as exc:
        raise ValueError(f"Directory is not writable: {p} — {exc}") from exc
    return p


# ---------------------------------------------------------------------------
# String helpers
# ---------------------------------------------------------------------------

_SAFE_NAME_RE = re.compile(r"^[\w\s\-\.]{1,128}$", re.UNICODE)


def validate_person_name(name: str) -> str:
    """
    Validate and normalise a person's name used as a dataset folder.

    Allows letters (Unicode), digits, spaces, hyphens, underscores, and
    dots — up to 128 characters.

    Returns
    -------
    str
        The stripped name.

    Raises
    ------
    ValueError
        If the name is blank or contains disallowed characters.
    """
    name = name.strip()
    if not name:
        raise ValueError("Name must not be empty.")
    if not _SAFE_NAME_RE.match(name):
        raise ValueError(
            "Name may only contain letters, digits, spaces, hyphens, "
            "underscores, and dots (max 128 chars)."
        )
    return name


def validate_time_string(value: str) -> str:
    """
    Validate a HH:MM time string.

    Returns
    -------
    str
        The original value if valid.

    Raises
    ------
    ValueError
        If the format is wrong or values are out of range.
    """
    value = value.strip()
    match = re.fullmatch(r"(\d{2}):(\d{2})", value)
    if not match:
        raise ValueError(f"Time must be in HH:MM format, got: '{value}'")
    hour, minute = int(match.group(1)), int(match.group(2))
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(
            f"Time out of range (00:00–23:59), got: '{value}'"
        )
    return value


def validate_positive_int(value: int | str, name: str = "Value") -> int:
    """
    Validate that *value* is a positive integer (> 0).

    Parameters
    ----------
    value:
        The integer or string to validate.
    name:
        Label used in the error message.

    Returns
    -------
    int

    Raises
    ------
    ValueError
    """
    try:
        int_val = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be an integer, got: {value!r}")
    if int_val <= 0:
        raise ValueError(f"{name} must be greater than zero, got: {int_val}")
    return int_val


def validate_confidence_threshold(value: float | str) -> float:
    """
    Validate a confidence threshold in the range (0.0, 1.0].

    Returns
    -------
    float

    Raises
    ------
    ValueError
    """
    try:
        fval = float(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"Confidence threshold must be a float, got: {value!r}"
        )
    if not (0.0 < fval <= 1.0):
        raise ValueError(
            f"Confidence threshold must be in (0, 1], got: {fval}"
        )
    return fval
