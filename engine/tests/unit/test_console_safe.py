"""The CLI must not die printing a status symbol on a legacy Windows code page (cp1252 stdout)."""

import io
import sys

import video_comparator as vc


def test_symbols_do_not_crash_a_cp1252_stdout(monkeypatch):
    raw = io.BytesIO()
    legacy = io.TextIOWrapper(raw, encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", legacy)
    monkeypatch.setattr(sys, "stderr", io.TextIOWrapper(io.BytesIO(), encoding="cp1252"))
    vc._make_console_safe()
    print("✅ Comparison complete!")           # raised UnicodeEncodeError before
    print("❌ Unexpected error")
    legacy.flush()
    assert b"Comparison complete!" in raw.getvalue()
