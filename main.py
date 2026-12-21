"""Entry point for the HCD1 Flight Simulator desktop application."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure hcd1_simulator package root is on sys.path when launched directly
_SIM_ROOT = Path(__file__).resolve().parent
if str(_SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(_SIM_ROOT))

from PySide6.QtWidgets import QApplication

from ui.main_window import MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("HCD1 Flight Simulator")
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
