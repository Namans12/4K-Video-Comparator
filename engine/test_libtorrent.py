import os
import sys

import pytest


def test_libtorrent_import():
    """Smoke test: import libtorrent if available in current environment."""
    conda_dll_path = os.path.join(sys.prefix, "Library", "bin")
    if hasattr(os, "add_dll_directory") and os.path.isdir(conda_dll_path):
        os.add_dll_directory(conda_dll_path)

    libtorrent = pytest.importorskip("libtorrent")
    assert hasattr(libtorrent, "version")
