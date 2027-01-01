"""Shared pytest configuration.

``runtime_bootstrap`` must be imported before numpy/cv2/scipy so that torch (if
installed) is loaded first; otherwise on Windows the torch import can die with
``OSError: [WinError 127] ... shm.dll`` (libiomp5md/cuDNN DLL clash) and every
torch-dependent feature silently disables itself during the tests.
"""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import runtime_bootstrap  # noqa: E402,F401  (must precede any numpy/cv2/scipy import)
