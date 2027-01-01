"""Remux planner safety: command quoting, measured frame counts, start offsets, ffprobe lookup."""
import ctypes
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import remux_planner as rp

WEIRD = r"C:\x\Tom & Jerry ^ 100% (2024)!\vidéo 'final'.mkv"
OTHER = r"C:\x\Other, Release; (1080p).mkv"
SCRATCH = (r"C:\Users\naman\AppData\Local\Temp\claude\C--Users-naman-Desktop-Video---Claude2"
           r"\28622235-de03-4b12-ac81-e068a0efc253\scratchpad\fix2")


# ----------------------------------------------------------------------- helpers

def _probe(path, *, duration=100.0, fps=24.0, nb_frames=None, fmt_start=0.0, v_start=0.0,
           a_start=0.0, audio_index=1):
    return {
        "path": path, "duration": duration, "start_time": fmt_start, "size": 1,
        "video": [{"index": 0, "codec": "hevc", "width": 3840, "height": 2160, "fps": fps,
                   "nb_frames": nb_frames, "start_time": v_start, "language": "",
                   "title": "", "bitrate_kbps": 20000}],
        "audio": [{"index": audio_index, "codec": "eac3", "language": "eng", "channels": 6,
                   "bitrate_kbps": 640, "start_time": a_start, "title": ""}],
        "subtitle": [], "attachments": [],
    }


def _plan(monkeypatch, pa, pb, counter=None):
    probes = {pa["path"]: pa, pb["path"]: pb}
    monkeypatch.setattr(rp, "probe_file", lambda p: json.loads(json.dumps(probes[p])))
    monkeypatch.setattr(rp, "count_video_packets", counter or (lambda path, idx, **kw: None))
    monkeypatch.setattr(rp, "find_ffmpeg", lambda *a, **k: r"C:\ff\ffmpeg.exe")
    monkeypatch.setattr(rp, "find_ffprobe", lambda *a, **k: r"C:\ff\ffprobe.exe")
    best = {"eng": {"file": pb["path"], "stream_index": pb["audio"][0]["index"],
                    "codec": "eac3", "channels": 6, "score": 90.0, "reasons": ["best"]}}
    return rp.build_remux_plan([pa["path"], pb["path"]], 0, audio_best_per_language=best,
                               preferred_languages=["eng"], include_subtitles=False)


# ------------------------------------------------------ (a) quoting / argv lists

def test_plan_exposes_argv_with_exact_unmangled_paths(monkeypatch):
    plan = _plan(monkeypatch, _probe(WEIRD, nb_frames=2400), _probe(OTHER, nb_frames=2400))
    assert plan.safe, plan.safety_reasons
    assert plan.ffmpeg_argv[0] == r"C:\ff\ffmpeg.exe"
    assert plan.ffmpeg_argv.count(WEIRD) == 1 and plan.ffmpeg_argv.count(OTHER) == 1
    assert plan.ffmpeg_argv[plan.ffmpeg_argv.index(WEIRD) - 1] == "-i"
    assert plan.ffmpeg_argv[-1].endswith(".BESTOF.mkv")
    assert plan.verify_argv[0] == r"C:\ff\ffprobe.exe"


@pytest.mark.parametrize("path", [
    WEIRD, OTHER, r"C:\x\a&b.mkv", r"C:\x\a^b.mkv", r"C:\x\50%.mkv", r"C:\x\hi!.mkv",
    r"C:\x\it's.mkv", "C:\\x\\\u2018smart\u2019.mkv", "C:\\x\\caf\u00e9 \u65e5\u672c.mkv",
    r"C:\x\a,b;c.mkv", "C:\\dir with space\\", r"C:\x\a=b+c.mkv",
])
def test_quoters_never_leave_shell_metacharacters_bare(path):
    ps, cmd = rp.to_powershell([path]), rp.to_cmd([path])
    for rendered in (ps, cmd):
        if any(ch in path for ch in " &^%!(),;'\u2018\u2019"):
            assert rendered[0] in "'\"" and rendered[-1] in "'\"", rendered
    # PowerShell: every single quote inside is doubled
    inner = ps[1:-1] if ps.startswith("'") else ps
    assert "'" not in inner.replace("''", "")


@pytest.mark.skipif(os.name != "nt", reason="CommandLineToArgvW is Windows-only")
def test_cmd_rendering_round_trips_through_the_windows_arg_parser():
    from ctypes import wintypes
    fn = ctypes.windll.shell32.CommandLineToArgvW
    fn.restype = ctypes.POINTER(wintypes.LPWSTR)
    argv = ["ffmpeg", "-i", WEIRD, "-i", OTHER, "C:\\dir with space\\", 'q"uote.mkv',
            r"C:\x\a&b.mkv", ""]
    n = ctypes.c_int()
    res = fn("prog " + rp.to_cmd(argv), ctypes.byref(n))
    assert [res[i] for i in range(n.value)][1:] == argv


@pytest.mark.skipif(shutil.which("pwsh") is None and shutil.which("powershell") is None,
                    reason="PowerShell not available")
def test_powershell_rendering_survives_a_real_powershell():
    exe = shutil.which("pwsh") or shutil.which("powershell")
    args = [WEIRD, OTHER, r"C:\x\a&b.mkv", "C:\\x\\\u2018smart\u2019.mkv", r"C:\x\hi!.mkv"]
    line = "& " + rp.to_powershell([sys.executable, "-c",
                                    "import sys,json;sys.stdout.buffer.write(json.dumps(sys.argv[1:]).encode())"]
                                   + args)
    p = subprocess.run([exe, "-NoProfile", "-NonInteractive", "-Command",
                        "[Console]::OutputEncoding=[Text.Encoding]::UTF8; " + line],
                       capture_output=True)
    assert json.loads(p.stdout.decode("utf-8")) == args, p.stderr


@pytest.mark.skipif(os.name != "nt", reason="cmd.exe is Windows-only")
def test_cmd_rendering_survives_a_real_cmd_exe():
    args = ["C:\\x\\Tom & Jerry ^ (2024)!\\vid\u00e9o 'final'.mkv", r"C:\x\a&b^c.mkv",
            r"C:\x\50 % off.mkv", r"C:\x\a,b;c.mkv"]
    code = "import sys,json;sys.stdout.buffer.write(json.dumps(sys.argv[1:]).encode())"
    line = rp.to_cmd([sys.executable, "-c", code] + args)
    p = subprocess.run('cmd /s /c "' + line + '"', capture_output=True)
    assert json.loads(p.stdout.decode("utf-8")) == args, (p.stdout, p.stderr)


def test_plan_has_both_shell_forms_and_a_note(monkeypatch):
    plan = _plan(monkeypatch, _probe(WEIRD, nb_frames=2400), _probe(OTHER, nb_frames=2400))
    assert "'C:\\x\\Tom & Jerry ^ 100% (2024)!\\vidéo ''final''.mkv'" in plan.ffmpeg_command
    assert '"C:\\x\\Tom & Jerry ^ 100% (2024)!\\vidéo \'final\'.mkv"' in plan.ffmpeg_command_cmd
    assert "PowerShell" in plan.command_note and "cmd.exe" in plan.command_note
    assert any("'%'" in w for w in plan.warnings)           # cmd.exe %VAR% hazard flagged
    report = rp.format_plan_report(plan)
    assert "PowerShell" in report and "cmd.exe" in report


def test_execute_refuses_unsafe_plans():
    plan = rp.RemuxPlan(safe=False, ffmpeg_argv=["ffmpeg"], output_path="x.mkv")
    with pytest.raises(ValueError):
        rp.execute_remux_plan(plan)


def test_execute_runs_argv_without_a_shell(monkeypatch, tmp_path):
    seen = {}

    def fake_run(argv, **kw):
        seen["argv"], seen["kw"] = argv, kw
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(rp, "run_bounded", fake_run)
    plan = rp.RemuxPlan(safe=True, needed=True, ffmpeg_argv=["ffmpeg", "-i", WEIRD],
                        output_path=str(tmp_path / "o.mkv"))
    rp.execute_remux_plan(plan)
    assert seen["argv"] == ["ffmpeg", "-i", WEIRD] and not seen["kw"].get("shell")


# ------------------------------------------------------- (b) frame counts

def test_missing_mkv_frame_counts_are_measured_and_compared(monkeypatch):
    calls = []

    def counter(path, idx, **kw):
        calls.append((path, idx))
        return 2400

    plan = _plan(monkeypatch, _probe(WEIRD), _probe(OTHER), counter)
    assert sorted(p for p, _ in calls) == sorted([WEIRD, OTHER])
    assert plan.safe, plan.safety_reasons
    assert any("frame counts match (2400, measured)" in r for r in plan.safety_reasons)


def test_measured_frame_count_mismatch_is_unsafe(monkeypatch):
    counts = {WEIRD: 2400, OTHER: 2398}
    plan = _plan(monkeypatch, _probe(WEIRD), _probe(OTHER), lambda p, i, **k: counts[p])
    assert not plan.safe
    assert any("frame counts differ (2400 vs 2398)" in r for r in plan.safety_reasons)


def test_unmeasurable_frame_count_refuses_instead_of_assuming(monkeypatch):
    plan = _plan(monkeypatch, _probe(WEIRD), _probe(OTHER), lambda *a, **k: None)
    assert not plan.safe
    assert any("frame count unavailable" in r and "refusing to assume" in r
               for r in plan.safety_reasons)
    assert any("NOT frame-compatible" in w for w in plan.warnings)


def test_one_side_missing_count_is_named(monkeypatch):
    plan = _plan(monkeypatch, _probe(WEIRD, nb_frames=2400), _probe(OTHER),
                 lambda *a, **k: None)
    assert not plan.safe
    # The planner names the file with Path(...).name, which is OS-specific for these Windows-style
    # fixture paths ("Other, Release; (1080p).mkv" on Windows, the whole string on POSIX).
    assert any(f"frame count unavailable for {Path(OTHER).name}" in r for r in plan.safety_reasons)
    assert Path(OTHER).name.endswith("Other, Release; (1080p).mkv")


def test_missing_fps_is_not_assumed_compatible(monkeypatch):
    pb = _probe(OTHER, nb_frames=2400)
    pb["video"][0]["fps"] = None
    plan = _plan(monkeypatch, _probe(WEIRD, nb_frames=2400), pb)
    assert not plan.safe


# ------------------------------------------------------- (c) start offsets

def test_start_offset_within_one_frame_needs_no_itsoffset(monkeypatch):
    plan = _plan(monkeypatch, _probe(WEIRD, nb_frames=2400),
                 _probe(OTHER, nb_frames=2400, v_start=0.03))      # < 1/24 s
    assert plan.safe
    assert "-itsoffset" not in plan.ffmpeg_argv
    assert all(a.itsoffset_s == 0 for a in plan.audio)


def test_start_offset_beyond_a_frame_adds_itsoffset_to_the_audio_input(monkeypatch):
    # B's video starts 0.5 s into its container; A's at the container start.
    plan = _plan(monkeypatch, _probe(WEIRD, nb_frames=2400),
                 _probe(OTHER, nb_frames=2400, fmt_start=0.0, v_start=0.5, a_start=0.5))
    assert plan.safe, plan.safety_reasons
    argv = plan.ffmpeg_argv
    i = argv.index("-itsoffset")
    assert argv[i + 1] == "-0.500" and argv[i + 2] == "-i" and argv[i + 3] == OTHER
    assert argv.index(WEIRD) < i                      # video input is not shifted
    # video from input 0, audio from the shifted input 1
    assert argv[argv.index("-map") + 1] == "0:0" and "1:1" in argv
    assert "-itsoffset" in plan.ffmpeg_command and "-0.500" in plan.ffmpeg_command
    assert "--sync" in plan.mkvmerge_argv


def test_excessive_start_offset_refuses(monkeypatch):
    plan = _plan(monkeypatch, _probe(WEIRD, nb_frames=2400),
                 _probe(OTHER, nb_frames=2400, v_start=30.0))
    assert not plan.safe
    assert any("different edits" in r for r in plan.safety_reasons)


def test_unknown_start_times_refuse(monkeypatch):
    pb = _probe(OTHER, nb_frames=2400)
    pb["start_time"] = None
    plan = _plan(monkeypatch, _probe(WEIRD, nb_frames=2400), pb)
    assert not plan.safe
    assert any("start times unavailable" in r for r in plan.safety_reasons)


def test_compute_input_offset_formula():
    a = _probe("a", fmt_start=0.0, v_start=0.1)
    b = _probe("b", fmt_start=0.0, v_start=0.0)
    assert rp.compute_input_offset(a, b)[0] == pytest.approx(0.1)
    b2 = _probe("b", fmt_start=1.0, v_start=1.0)     # all streams shifted: same alignment
    assert rp.compute_input_offset(_probe("a"), b2)[0] == pytest.approx(0.0)


# ------------------------------------------------------- (d) ffprobe resolution

def test_probe_file_uses_the_resolved_ffprobe(monkeypatch):
    seen = {}
    monkeypatch.setattr(rp, "find_ffprobe", lambda *a, **k: r"C:\tools\ffprobe.exe")

    def fake_run(argv, **kw):
        seen["argv"], seen["kw"] = argv, kw
        return SimpleNamespace(returncode=0, stdout=json.dumps(
            {"format": {"duration": "10", "start_time": "0.0"},
             "streams": [{"index": 0, "codec_type": "video", "codec_name": "hevc", "width": 3840,
                          "height": 2160, "r_frame_rate": "24/1", "start_time": "0.000000"}]}))

    monkeypatch.setattr(rp, "run_bounded", fake_run)
    out = rp.probe_file(WEIRD)
    assert seen["argv"][0] == r"C:\tools\ffprobe.exe" and seen["argv"][-1] == WEIRD
    assert out["start_time"] == 0.0 and out["video"][0]["start_time"] == 0.0


def test_probe_file_without_any_ffprobe_returns_empty_and_plan_says_why(monkeypatch):
    monkeypatch.setattr(rp, "find_ffprobe", lambda *a, **k: None)
    monkeypatch.setattr(rp, "run_bounded",
                        lambda *a, **k: pytest.fail("must not fall back to a bare 'ffprobe'"))
    assert rp.probe_file(WEIRD) == {}
    plan = rp.build_remux_plan([WEIRD, OTHER], 0)
    assert not plan.safe and any("ffprobe missing" in r for r in plan.safety_reasons)


def test_count_video_packets_command_and_timeout(monkeypatch):
    seen = {}
    monkeypatch.setattr(rp, "find_ffprobe", lambda *a, **k: r"C:\tools\ffprobe.exe")

    def fake_run(argv, **kw):
        seen["argv"], seen["kw"] = argv, kw
        return SimpleNamespace(returncode=0, stdout='{"streams":[{"nb_read_packets":"123"}]}')

    monkeypatch.setattr(rp, "run_bounded", fake_run)
    assert rp.count_video_packets(WEIRD, 0) == 123
    assert seen["argv"][0] == r"C:\tools\ffprobe.exe"
    assert "-count_packets" in seen["argv"] and "nb_read_packets" in " ".join(seen["argv"])
    assert seen["kw"]["timeout"] == rp.PACKET_COUNT_TIMEOUT_S

    def timeout(argv, **kw):
        raise subprocess.TimeoutExpired(argv, 1)

    monkeypatch.setattr(rp, "run_bounded", timeout)
    assert rp.count_video_packets(WEIRD, 0) is None


# ------------------------------------------------------- real tiny clip

def test_count_video_packets_on_a_real_tiny_mkv():
    from ffmpeg_locator import find_ffmpeg, find_ffprobe
    ff, fp = find_ffmpeg(), find_ffprobe()
    if not ff or not fp:
        pytest.skip("ffmpeg/ffprobe not installed")
    os.makedirs(SCRATCH, exist_ok=True)
    clip = os.path.join(SCRATCH, "tiny & clip (1)!.mkv")
    r = subprocess.run([ff, "-y", "-v", "error", "-f", "lavfi", "-i",
                        "testsrc=size=64x64:rate=10:duration=1.2", "-pix_fmt", "yuv420p",
                        "-c:v", "libx264", clip], capture_output=True)
    if r.returncode != 0:
        pytest.skip("cannot encode a test clip with this ffmpeg")
    try:
        probe = rp.probe_file(clip)
        assert probe["video"], "probe failed on a path with metacharacters"
        assert probe["video"][0]["start_time"] is not None
        assert rp.count_video_packets(clip, probe["video"][0]["index"]) == 12
    finally:
        try:
            os.remove(clip)
        except OSError:
            pass
