"""
tests/conftest.py
=================
Shared pytest fixtures for the AI Attendance test suite.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Generator
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# QApplication fixture (session-scoped — one app per test run)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def qapp():
    """Provide a PySide6 QApplication for UI tests."""
    try:
        from PySide6.QtWidgets import QApplication
        import sys
        app = QApplication.instance() or QApplication(sys.argv)
        yield app
    except ImportError:
        pytest.skip("PySide6 not installed")


# ---------------------------------------------------------------------------
# Temporary directory fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def tmp_dir() -> Generator[Path, None, None]:
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


@pytest.fixture
def tmp_config(tmp_dir) -> Generator[Path, None, None]:
    """A temporary config.json populated with defaults."""
    from src.core.config_manager import _DEFAULTS
    cfg_path = tmp_dir / "config.json"
    cfg_path.write_text(json.dumps(_DEFAULTS, indent=2), encoding="utf-8")
    yield cfg_path


# ---------------------------------------------------------------------------
# ConfigManager fixture
# ---------------------------------------------------------------------------
@pytest.fixture
def config_manager(tmp_config):
    """A ConfigManager pointing at a temporary config file."""
    from src.core.config_manager import ConfigManager
    return ConfigManager(config_path=tmp_config)


# ---------------------------------------------------------------------------
# AttendanceManager fixture
# ---------------------------------------------------------------------------
@pytest.fixture
def attendance_manager():
    from src.core.attendance_manager import AttendanceManager
    return AttendanceManager(cooldown_seconds=1)


# ---------------------------------------------------------------------------
# ExportManager fixture
# ---------------------------------------------------------------------------
@pytest.fixture
def export_manager(tmp_dir):
    from src.core.export_manager import ExportManager
    return ExportManager(export_dir=tmp_dir)


# ---------------------------------------------------------------------------
# Dummy BGR frame
# ---------------------------------------------------------------------------
@pytest.fixture
def dummy_frame() -> np.ndarray:
    """A 720×1280 black BGR frame."""
    return np.zeros((720, 1280, 3), dtype=np.uint8)


# ---------------------------------------------------------------------------
# Dummy face encoding
# ---------------------------------------------------------------------------
@pytest.fixture
def dummy_encoding() -> np.ndarray:
    """A random 128-d face encoding."""
    rng = np.random.default_rng(42)
    return rng.random(128).astype(np.float64)


# ---------------------------------------------------------------------------
# Roster CSV
# ---------------------------------------------------------------------------
@pytest.fixture
def roster_csv(tmp_dir) -> Path:
    p = tmp_dir / "roster.csv"
    p.write_text("name\nAlice\nBob\nCharlie\n", encoding="utf-8")
    return p
