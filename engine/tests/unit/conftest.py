"""Unit-test isolation: no test may touch the user's real per-user cache (``%LOCALAPPDATA%\\VideoComparator\\cache``)."""

import pytest


@pytest.fixture(autouse=True)
def _isolated_cache(tmp_path, monkeypatch):
    """Point ``VC_CACHE_DIR`` at a per-test folder: it redirects the VideoSuite record cache and the engine's RPU cache."""
    monkeypatch.setenv("VC_CACHE_DIR", str(tmp_path / "vc_cache"))
    # no test may read the owner's real settings file (tests of settings_path() itself delenv this first)
    monkeypatch.setenv("VIDEOSUITE_SETTINGS", str(tmp_path / "no_settings.json"))
