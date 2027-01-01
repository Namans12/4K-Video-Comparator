"""QA round 4: R2 (video bitrate), N09 (variable frame rate), X-FF (the packaged app's own tools)."""
import json
import logging
import os
from types import SimpleNamespace

import pytest

import enhanced_comparator as ec
import ffmpeg_locator as fl
from test_tiebreak_order import _attrs, _tiebreak

EAC3 = {"codec": "eac3", "channels": 6, "bitrate_kbps": 768}
FLAC = {"codec": "flac", "channels": 6, "bitrate_kbps": None}


# ---- R2 ----

@pytest.fixture
def extract(monkeypatch, tmp_path):
    """The real ``MetadataExtractor.extract`` on a file whose video stream states no rate (only the whole file does)."""
    import remux_planner

    def run(audio, size=125_000_000, duration=100.0):                                  # 10,000 kb/s for the whole file
        f = tmp_path / "film.mkv"
        f.write_bytes(b"x")
        monkeypatch.setattr(ec, "MEDIAINFO_AVAILABLE", False)
        monkeypatch.setattr(ec, "get_video_bit_depth", lambda p: 8)
        payload = json.dumps({"streams": [{"codec_name": "h264"}], "format": {"bit_rate": "10000000", "duration": "100"}})
        done = lambda *a, **k: SimpleNamespace(stdout=payload, stderr="", returncode=0)                             # noqa: E731
        monkeypatch.setattr(ec, "run_bounded", done)
        monkeypatch.setattr(ec.subprocess, "run", done)
        monkeypatch.setattr(remux_planner, "probe_file", lambda p: {"size": size, "duration": duration, "audio": audio, "video": {}})
        ex = ec.MetadataExtractor.__new__(ec.MetadataExtractor)
        ex.logger = logging.getLogger("qa4")
        return ex._extract_ffprobe_bitrate_kbps(f), ex.extract(f)
    return run


def test_engine_never_uses_format_rate_as_video_rate(extract):
    probe, meta = extract([EAC3, FLAC])
    assert probe == (0, "unknown") and meta.bitrate_source != "ffprobe_format" and meta.bitrate_kbps != 10000


def test_container_minus_audio_when_all_audio_known(extract):
    _, meta = extract([EAC3, EAC3, EAC3])
    assert (meta.bitrate_kbps, meta.bitrate_source) == (10000 - 3 * 768, "container_minus_audio")


def test_unknown_when_an_audio_rate_is_missing(extract):
    _, meta = extract([EAC3, FLAC])
    assert (meta.bitrate_kbps, meta.bitrate_source) == (0, "unknown")


def test_bitrate_tiebreak_skips_unknown_rate():
    """Pinning: 0 means unknown, so it neither wins nor loses the bitrate tie-break, and it never starves x265."""
    known = _tiebreak(_attrs("Movie.mkv", bitrate=10000), _attrs("Movie.mp4", bitrate=30000))
    assert "BITRATE" in known.hard_rule_triggered                                   # with both rates it does decide
    unknown = _tiebreak(_attrs("Movie.mkv", bitrate=0), _attrs("Movie.mp4", bitrate=30000))
    assert "BITRATE" not in str(unknown.hard_rule_triggered or "")


# ---- N09 ----

def track(**k):
    return SimpleNamespace(**k)


def rate_facts(sample, fps=23.976, avg=None):
    from videosuite.facts import frame_rate_facts, frame_rate_from_track
    return frame_rate_facts(frame_rate_from_track(sample) if sample is not None else None, fps, avg)


def test_vfr_from_mediainfo_mode():
    t = track(frame_rate_mode="VFR", minimum_frame_rate="12.048", maximum_frame_rate="24.390")
    assert rate_facts(t) == {"fps_mode": "vfr", "fps_min": 12.048, "fps_max": 24.39}


def test_cfr_from_mediainfo_mode():
    """RC-E's test_cfr_when_rates_match: equal ffprobe rates alone prove nothing, so MediaInfo has to say it."""
    assert rate_facts(track(frame_rate_mode="CFR"), avg=23.976) == {"fps_mode": "cfr", "fps_min": None, "fps_max": None}
    assert rate_facts(None, avg=23.976)["fps_mode"] is None


UNKNOWN = {"fps_mode": None, "fps_min": None, "fps_max": None}


def test_rates_that_differ_prove_nothing():
    """Fix round 1: only a range shows a variable rate (interlaced and transport stream files differ here too)."""
    assert rate_facts(None, fps=30.0, avg=23.976) == UNKNOWN


@pytest.mark.parametrize("kind,low,high,average", [
    ("an MKV copied to MP4", "23.810", "24.390", 23.976), ("the same at 25 fps", "24.390", "25.641", 25.0),
    ("a transport stream: no range", None, None, 23.976), ("half a range", "12.048", None, 23.976)])
def test_a_constant_file_that_mediainfo_calls_variable_is_unknown(kind, low, high, average):
    assert rate_facts(track(frame_rate_mode="VFR", minimum_frame_rate=low, maximum_frame_rate=high), fps=average) == UNKNOWN, kind


def test_a_range_just_wider_than_a_millisecond_is_variable():
    for low, high in (("22.7", "24.39"), ("23.81", "25.0")):
        assert rate_facts(track(frame_rate_mode="VFR", minimum_frame_rate=low, maximum_frame_rate=high))["fps_mode"] == "vfr"


def test_the_engine_uses_the_same_rule():
    import enhanced_comparator as ec
    from collections import defaultdict

    class Track(defaultdict):
        __getattr__ = dict.get

    probe = ec.MetadataExtractor()
    for low, mode in (("12.048", "vfr"), ("23.810", None)):
        t = Track(None, frame_rate="23.976", frame_rate_mode="VFR", minimum_frame_rate=low, maximum_frame_rate="24.390")
        assert probe._parse_mediainfo_video_track(t)["fps_mode"] == mode


def test_unknown_when_no_signal():
    assert rate_facts(None) == {"fps_mode": None, "fps_min": None, "fps_max": None}


def test_the_record_and_the_facts_line_say_variable():
    from videosuite import cli
    from videosuite.facts import record_from_probe
    probe = {"video": [{"codec": "hevc", "width": 3840, "height": 1600, "fps": 23.976}], "audio": [], "duration": 60.0, "size": 1000}
    rec = record_from_probe("a.mp4", probe, frame_rate={"mode": "vfr", "min": 12.048, "max": 24.39})
    assert rec["video"]["fps_mode"] == "vfr" and rec["facts_version"] == 3
    assert "variable frame rate (12.05 to 24.39 fps)" in cli._facts_line_core(rec)
    assert "fps_mode" not in record_from_probe("a.mp4", probe)["video"]


# ---- X-FF ----

def exe(name):
    return name + (".exe" if os.name == "nt" else "")


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """A PC with its own ffmpeg in the fixed folder and on PATH, and the packaged app's tools folder."""
    paths = {}
    for key, folder in (("fixed", "fixed/bin"), ("path", "onpath"), ("app", "release/tools/ffmpeg/bin")):
        (tmp_path / folder).mkdir(parents=True)
        for tool in ("ffmpeg", "ffprobe"):
            p = tmp_path / folder / exe(tool)
            p.write_bytes(b"x")
            paths[key, tool] = str(p)
    for tool in ("dovi_tool", "mediainfo"):
        p = tmp_path / "release" / "tools" / exe(tool)
        p.write_bytes(b"x")
        paths["app", tool] = str(p)
    monkeypatch.setattr(fl, "PREFERRED_FFMPEG_PATHS", [paths["fixed", "ffmpeg"]])
    monkeypatch.setattr(fl, "PREFERRED_FFPROBE_PATHS", [paths["fixed", "ffprobe"]])
    monkeypatch.setattr(fl, "_APP_DIR", str(tmp_path / "nowhere"))
    monkeypatch.setattr(fl.shutil, "which", lambda n, *a, **k: paths.get(("path", n)))
    monkeypatch.setattr(fl, "probe_ffmpeg_capabilities", lambda p: {"available": True, "libvmaf": "release" not in p, "cuda": "release" not in p})
    for name in ("CONDA_PREFIX", "VIDEOSUITE_TOOLS_DIR", "VIDEOSUITE_OFFLINE"):
        monkeypatch.delenv(name, raising=False)
    paths["tools"] = str(tmp_path / "release" / "tools")
    return paths


def test_packaged_tools_dir_wins_over_hardcoded_paths(machine, monkeypatch):
    monkeypatch.setenv("VIDEOSUITE_TOOLS_DIR", machine["tools"])
    assert fl.find_ffmpeg(prefer_cuda=True, prefer_libvmaf=True) == machine["app", "ffmpeg"]
    assert fl.find_ffprobe() == machine["app", "ffprobe"]
    assert machine["fixed", "ffmpeg"] not in fl._collect_tool_candidates("ffmpeg", fl.PREFERRED_FFMPEG_PATHS)
    assert fl.find_tool("dovi_tool") == machine["app", "dovi_tool"]


def test_offline_run_without_the_folder_uses_path_not_fixed_folders(machine, monkeypatch):
    monkeypatch.setenv("VIDEOSUITE_OFFLINE", "1")
    assert fl.find_ffmpeg() == machine["path", "ffmpeg"] and fl.find_ffprobe() == machine["path", "ffprobe"]


def test_dev_order_unchanged_without_env(machine):
    """Pinning: without the variables the fixed folder still comes first, then PATH."""
    assert fl._collect_tool_candidates("ffmpeg", fl.PREFERRED_FFMPEG_PATHS) == [machine["fixed", "ffmpeg"], machine["path", "ffmpeg"]]
    assert fl.find_ffprobe() == machine["fixed", "ffprobe"]


def test_audio_and_gpu_paths_use_locator(machine, monkeypatch):
    import audio_analyzer as aa
    import dolby_vision_analyzer as dva
    import gpu_accelerator as gpu
    import utils
    monkeypatch.setenv("VIDEOSUITE_TOOLS_DIR", machine["tools"])
    ran = []

    def record(cmd, *a, **k):
        ran.append(cmd[0])
        raise OSError("stop here")

    monkeypatch.setattr(aa, "run_bounded", record)
    for call in (lambda: aa.probe_audio_streams("x.mkv"), lambda: aa._decode_samples("x.mkv", 1, 0.0, 1.0, 48000)):
        try:
            call()
        except OSError:
            pass
    assert ran == [machine["app", "ffprobe"], machine["app", "ffmpeg"]]
    assert dva.DolbyVisionAnalyzer.__new__(dva.DolbyVisionAnalyzer)._find_dovi_tool() == machine["app", "dovi_tool"]
    ran.clear()
    reader = gpu.FFmpegHWDecoder
    monkeypatch.setattr(gpu, "run_bounded", record)
    monkeypatch.setattr(reader, "_hw_decoder_tested", False)
    assert reader.detect_hw_decoder("x.mkv") is None
    assert ran == [machine["app", "ffprobe"]] + [machine["app", "ffmpeg"]] * 2                   # the probe, then two decoders
    ran.clear()
    assert reader.read_frames_ffmpeg("x.mkv", 0, 1, 16, 16, 24.0) == [] and ran == [machine["app", "ffmpeg"]]
    ran.clear()
    monkeypatch.setattr(utils, "run_bounded", record)
    assert utils._bit_depth_from_mediainfo_cli("x.mkv") == 0 and ran == [machine["app", "mediainfo"]]
