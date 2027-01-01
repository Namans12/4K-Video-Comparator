from types import SimpleNamespace
from pathlib import Path

import preflight


def _make_config():
    out = Path("reports_preflight_test")
    return SimpleNamespace(
        enable_gpu=True,
        output_json=str(out / "r.json"),
        output_text=str(out / "r.txt"),
        output_html=str(out / "r.html"),
    )


def test_preflight_reports_missing_ffmpeg_and_ffprobe(monkeypatch):
    cfg = _make_config()
    monkeypatch.setattr(preflight, "find_ffmpeg", lambda **_kwargs: None)
    monkeypatch.setattr(preflight, "find_ffprobe", lambda _ffmpeg=None: None)
    monkeypatch.setattr(preflight.importlib, "import_module", lambda _name: object())
    report = preflight.run_preflight(cfg)
    assert not report.ok
    assert any("ffmpeg not found" in e for e in report.errors)
    assert any("ffprobe not found" in e for e in report.errors)


def test_preflight_warns_when_libvmaf_missing(monkeypatch):
    cfg = _make_config()

    monkeypatch.setattr(preflight, "find_ffmpeg", lambda **_kwargs: "ffmpeg")
    monkeypatch.setattr(preflight, "find_ffprobe", lambda _ffmpeg=None: "ffprobe")
    monkeypatch.setattr(
        preflight,
        "probe_ffmpeg_capabilities",
        lambda _ffmpeg: {"available": True, "libvmaf": False, "cuda": False},
    )
    monkeypatch.setattr(preflight.importlib, "import_module", lambda _name: object())
    monkeypatch.setattr(preflight.os, "access", lambda _path, _mode: True)

    report = preflight.run_preflight(cfg)
    assert report.ok
    assert any("libvmaf" in w for w in report.warnings)


def test_preflight_detects_module_import_failure(monkeypatch):
    cfg = _make_config()
    monkeypatch.setattr(preflight, "find_ffmpeg", lambda **_kwargs: "ffmpeg")
    monkeypatch.setattr(preflight, "find_ffprobe", lambda _ffmpeg=None: "ffprobe")
    monkeypatch.setattr(
        preflight,
        "probe_ffmpeg_capabilities",
        lambda _ffmpeg: {"available": True, "libvmaf": True, "cuda": True},
    )

    def fake_import(name):
        if name == "enhanced_comparator":
            raise ImportError("broken import")
        return object()

    monkeypatch.setattr(preflight.importlib, "import_module", fake_import)
    monkeypatch.setattr(preflight.os, "access", lambda _path, _mode: True)

    report = preflight.run_preflight(cfg)
    assert not report.ok
    assert any("enhanced_comparator" in e for e in report.errors)
