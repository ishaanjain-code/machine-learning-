#!/usr/bin/env python3
"""
main.py
=======
Entry point for the AI Attendance System.

Usage::

    python main.py

Or install via setup.py and run::

    ai-attendance
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure package root is on sys.path when run directly
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt

from src.core.logger import setup_logging
from src.ui.main_window import MainWindow


def main() -> int:
    setup_logging()

    app = QApplication(sys.argv)
    app.setApplicationName("AI Attendance System")
    app.setApplicationVersion("1.0.0")
    app.setOrganizationName("Anthropic Demo")

    # High-DPI support
    app.setAttribute(Qt.ApplicationAttribute.AA_UseHighDpiPixmaps, True)

    window = MainWindow()
    window.show()

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
