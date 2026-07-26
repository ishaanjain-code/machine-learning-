"""ISL Recognition System — main entry point.

Single-command launch: python app.py

Bootstraps the Tkinter event loop and opens the main application window.
"""

import os
import sys

# Ensure project root is importable when run from any working directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    """Launch the ISL Recognition System application."""
    from gui.main_window import MainWindow

    app = MainWindow()
    app.mainloop()


if __name__ == "__main__":
    main()
