"""HCD1 Flight Simulator package."""

import sys
from pathlib import Path

__version__ = "0.1.0"

_SIMULATOR_ROOT = str(Path(__file__).resolve().parent)
if _SIMULATOR_ROOT not in sys.path:
    sys.path.append(_SIMULATOR_ROOT)
