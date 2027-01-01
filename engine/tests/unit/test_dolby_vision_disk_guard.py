"""The Dolby Vision demux fallback must never write a video-sized temp file to a drive that cannot hold it."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import dolby_vision_analyzer as dv
from dolby_vision_analyzer import DolbyVisionAnalyzer


@pytest.fixture
def analyzer():
    a = DolbyVisionAnalyzer()
    a.dovi_tool_path = "dovi_tool"
    return a


def _setup(analyzer, monkeypatch, tmp_path, size=4):
    video = tmp_path / "film.mkv"
    video.write_bytes(b"x" * size)
    calls = {"demux": 0}
    monkeypatch.setattr(analyzer, "_run_cancellable", lambda *a, **k: (1, "Error: Invalid input file type."))
    monkeypatch.setattr(analyzer, "_extract_rpu_via_annexb_pipe", lambda *a, **k: (False, "pipe failed"))

    def demux(_v, hevc):
        calls["demux"] += 1
        Path(hevc).write_bytes(b"hevc")
        return True, ""

    monkeypatch.setattr(analyzer, "_demux_hevc_annexb", demux)
    return video, calls


def test_the_demux_is_skipped_when_the_temp_drive_cannot_hold_it(analyzer, monkeypatch, tmp_path):
    video, calls = _setup(analyzer, monkeypatch, tmp_path, size=50 * 1024 ** 2)
    monkeypatch.setattr(dv.shutil, "disk_usage", lambda p: SimpleNamespace(total=1, used=1, free=10 * 1024 ** 2))
    ok, method, msg = analyzer._extract_rpu_with_fallbacks(video, str(tmp_path / "out.rpu"), None)
    assert ok is False and method == "none" and calls["demux"] == 0
    assert "not enough free disk space" in msg and "pipe failed" in msg


def test_the_demux_still_runs_when_there_is_room(analyzer, monkeypatch, tmp_path):
    video, calls = _setup(analyzer, monkeypatch, tmp_path)
    def run(cmd, ev, timeout_secs=600, poll_interval=2):
        if cmd[2].endswith(".hevc"):
            Path(cmd[4]).write_bytes(b"rpu")
            return 0, ""
        return 1, "bad"

    monkeypatch.setattr(analyzer, "_run_cancellable", run)
    ok, method, _ = analyzer._extract_rpu_with_fallbacks(video, str(tmp_path / "out.rpu"), None)
    assert ok is True and method == "demux_hevc_annexb" and calls["demux"] == 1


@pytest.mark.parametrize("gb,at_least", [(10, 600), (20, 900), (40, 1365), (79, 2700), (300, 7200)])
def test_timeouts_scale_with_the_size_of_the_file(monkeypatch, tmp_path, gb, at_least):
    f = tmp_path / "x.mkv"
    f.write_bytes(b"x")
    monkeypatch.setattr(Path, "stat", lambda self, **k: SimpleNamespace(st_size=int(gb * 1024 ** 3)))
    t = DolbyVisionAnalyzer._estimate_extraction_timeout(f)
    assert t >= at_least * 0.95 and t <= 7200


def test_a_failed_demux_removes_its_partial_stream(analyzer, monkeypatch, tmp_path):
    analyzer.ffmpeg_path = "ffmpeg"
    hevc = tmp_path / "video_annexb.hevc"
    video = tmp_path / "film.mkv"
    video.write_bytes(b"x")

    def boom(cmd, **kw):
        hevc.write_bytes(b"partial" * 1000)
        raise TimeoutError("timed out")

    monkeypatch.setattr(dv, "run_bounded", boom)
    ok, _msg = analyzer._demux_hevc_annexb(video, str(hevc))
    assert ok is False and not hevc.exists()
