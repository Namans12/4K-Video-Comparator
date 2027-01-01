"""Burst frames are picked by their own timestamps: stale / repeated frames after a seek cannot shift them."""

from types import SimpleNamespace

import numpy as np
import pytest

import enhanced_comparator as ec

FPS = 24000 / 1001.0
W, H = 4, 2


def _comparator(start=0.0):
    c = ec.EnhancedVideoComparator.__new__(ec.EnhancedVideoComparator)
    c.logger = SimpleNamespace(debug=lambda *a, **k: None)
    c.FFMPEG_VIDEO_STREAM = "0:v:0"
    c._ffmpeg_input_for = lambda p: p
    c._burst_start_times = {"x.mp4": start}
    return c


def _showinfo(pts_list):
    return "\n".join(f"[Parsed_showinfo_0 @ 0x1] n:{i:3d} pts:{i} pts_time:{t:.6f} duration:1 fmt:yuv420p" for i, t in enumerate(pts_list)).encode()


def _run(frames_idx, start=0.0, drop_pts_of=None):
    """frames_idx: for each OUTPUT frame, the true frame index it shows (repeats = stale frames after the seek)."""
    def fake(cmd, **kw):
        data = b"".join(bytes([i % 250]) * (W * H * 3) for i in frames_idx)
        pts = [i / FPS + start for i in frames_idx]
        return SimpleNamespace(stdout=data, stderr=_showinfo(pts), returncode=0)
    return fake


def test_stale_frames_after_the_seek_do_not_shift_the_burst(monkeypatch):
    """Real case (Dune .mp4 at frame 234612): two stale frames first, then the stream; the .mkv had none."""
    out = [96, 96, 96] + list(range(97, 111))            # three leading repeats of frame 96, then frames 97..110
    monkeypatch.setattr(ec, "run_bounded", _run(out))
    frames = _comparator()._read_frame_burst("ffmpeg", "x.mp4", 100, FPS, 6, W, H)
    assert [int(f[0, 0, 0]) for f in frames] == [101, 102, 103, 104, 105, 106]


def test_a_clean_stream_gives_the_same_frames(monkeypatch):
    out = list(range(96, 112))
    monkeypatch.setattr(ec, "run_bounded", _run(out))
    frames = _comparator()._read_frame_burst("ffmpeg", "x.mp4", 100, FPS, 6, W, H)
    assert [int(f[0, 0, 0]) for f in frames] == [101, 102, 103, 104, 105, 106]


def test_a_stream_start_time_is_taken_into_account(monkeypatch):
    out = [98, 98] + list(range(98, 112))
    monkeypatch.setattr(ec, "run_bounded", _run(out, start=1.001))
    frames = _comparator(start=1.001)._read_frame_burst("ffmpeg", "x.mp4", 100, FPS, 6, W, H)
    assert [int(f[0, 0, 0]) for f in frames] == [101, 102, 103, 104, 105, 106]


def test_a_missing_frame_falls_back_to_the_positional_rule(monkeypatch):
    out = [i for i in range(96, 112) if i != 103]          # frame 103 never arrives
    monkeypatch.setattr(ec, "run_bounded", _run(out))
    comp = _comparator()
    frames = comp._read_frame_burst("ffmpeg", "x.mp4", 100, FPS, 6, W, H)
    m = comp.BURST_SEEK_MARGIN
    assert len(frames) == 6 and [int(f[0, 0, 0]) for f in frames] == out[m + 1:m + 7]


def test_the_command_keeps_the_original_timestamps_and_starts_a_little_early(monkeypatch):
    seen = {}

    def fake(cmd, **kw):
        seen["cmd"] = cmd
        return SimpleNamespace(stdout=b"", stderr=b"", returncode=0)

    monkeypatch.setattr(ec, "run_bounded", fake)
    comp = _comparator(start=2.0)
    comp._read_frame_burst("ffmpeg", "x.mp4", 1000, FPS, 6, W, H)
    cmd = seen["cmd"]
    assert "-copyts" in cmd and "showinfo" in cmd[cmd.index("-vf") + 1]
    expected = (1000 - comp.BURST_SEEK_MARGIN) / FPS + 2.0
    assert float(cmd[cmd.index("-ss") + 1]) == pytest.approx(expected, abs=1e-3)


def test_stream_start_time_is_read_once_per_file(monkeypatch):
    calls = []
    monkeypatch.setattr(ec, "find_ffprobe", lambda *a, **k: "ffprobe")

    def fake(cmd, **kw):
        calls.append(cmd)
        return SimpleNamespace(stdout="1.001000\n", stderr="", returncode=0)

    monkeypatch.setattr(ec, "run_bounded", fake)
    c = ec.EnhancedVideoComparator.__new__(ec.EnhancedVideoComparator)
    assert c._stream_start_time("a.mkv") == pytest.approx(1.001) and c._stream_start_time("a.mkv") == pytest.approx(1.001)
    assert len(calls) == 1
    monkeypatch.setattr(ec, "run_bounded", lambda *a, **k: (_ for _ in ()).throw(OSError("no ffprobe")))
    assert c._stream_start_time("b.mkv") == 0.0


def test_burst_command_sends_every_frame_once(monkeypatch):
    """A frame with a doubled duration must not be repeated in the pipe (it is repeated after showinfo,
    so the timestamp parser cannot see it): ffmpeg must pass every decoded frame through exactly once."""
    seen = {}

    def fake(cmd, **kw):
        seen["cmd"] = cmd
        return SimpleNamespace(stdout=b"", stderr=b"", returncode=0)

    monkeypatch.setattr(ec, "run_bounded", fake)
    _comparator()._read_frame_burst("ffmpeg", "x.mp4", 1000, FPS, 6, W, H)
    cmd = seen["cmd"]
    assert cmd[cmd.index("-fps_mode") + 1] == "passthrough"
    assert cmd.index("-i") < cmd.index("-fps_mode") < cmd.index("-f")
