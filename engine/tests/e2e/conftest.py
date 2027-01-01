"""pytest wiring for the e2e suite; all logic lives in e2e_support.py (a plain module so the
test files can import helpers without clashing with tests/conftest.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from e2e_support import (  # noqa: E402,F401
    _prefetch,
    manifest,
    pytest_collection_modifyitems,
    pytest_configure,
    pytest_generate_tests,
    pytest_terminal_summary,
)
