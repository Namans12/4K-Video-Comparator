"""Same film, two speeds (24.000 vs 23.976 fps): the video is retimed, never stretched across different cuts."""

import json

import pytest

import remux_planner as rp

NTSC = 24000 / 1001.0
V = r"C:\x\web-dl.mp4"          # 24.000 fps, picture winner
A = r"C:\x\bluray.mkv"          # 23.976 fps, better audio
FRAMES = 283893


def _probe(path, fps, nb_frames=FRAMES, duration=None, audio_index=1):
    return {
        "path": path, "duration": duration if duration is not None else nb_frames / fps, "start_time": 0.0, "size": 1,
        "video": [{"index": 0, "codec": "hevc", "width": 3840, "height": 2076, "fps": fps, "nb_frames": nb_frames,
                   "start_time": 0.0, "language": "", "title": "", "bitrate_kbps": 24000}],
        "audio": [{"index": audio_index, "codec": "truehd", "language": "eng", "channels": 8, "bitrate_kbps": 4000,
                   "start_time": 0.0, "title": ""}],
        "subtitle": [{"index": 3, "codec": "subrip", "language": "eng", "title": ""}], "attachments": [],
    }


def _plan(monkeypatch, pv, pa):
    probes = {pv["path"]: pv, pa["path"]: pa}
    monkeypatch.setattr(rp, "probe_file", lambda p: json.loads(json.dumps(probes[p])))
    monkeypatch.setattr(rp, "count_video_packets", lambda path, idx, **kw: None)
    monkeypatch.setattr(rp, "find_ffmpeg", lambda *a, **k: r"C:\ff\ffmpeg.exe")
    monkeypatch.setattr(rp, "find_ffprobe", lambda *a, **k: r"C:\ff\ffprobe.exe")
    best = {"eng": {"file": pa["path"], "stream_index": 1, "codec": "truehd", "channels": 8, "score": 80.0, "reasons": []}}
    return rp.build_remux_plan([pv["path"], pa["path"]], 0, audio_best_per_language=best, preferred_languages=["eng"])


def test_factor_for_a_pure_speed_change():
    f = rp.compute_retime_factor(_probe(V, 24.0), _probe(A, NTSC))
    assert f == pytest.approx(1.001, rel=1e-9)                            # exactly 24 / (24000/1001)


def test_no_factor_when_the_files_already_match():
    assert rp.compute_retime_factor(_probe(V, NTSC), _probe(A, NTSC)) is None


def test_different_frame_counts_are_different_cuts_and_never_retimed():
    assert rp.compute_retime_factor(_probe(V, 24.0), _probe(A, NTSC, nb_frames=FRAMES - 120)) is None


def test_durations_that_do_not_follow_the_frame_rates_are_not_a_speed_change():
    pv, pa = _probe(V, 24.0), _probe(A, NTSC, duration=FRAMES / NTSC + 30.0)    # 30 s extra: a different edit
    assert rp.compute_retime_factor(pv, pa) is None


def test_a_large_speed_ratio_is_refused():
    assert rp.compute_retime_factor(_probe(V, 30.0), _probe(A, 20.0)) is None


def test_the_plan_is_safe_and_retimes_the_video_input_only(monkeypatch):
    plan = _plan(monkeypatch, _probe(V, 24.0), _probe(A, NTSC))
    assert plan.safe and plan.needed, plan.safety_reasons
    assert plan.video_time_scale == pytest.approx(24.0 / NTSC, rel=1e-6)
    argv = plan.ffmpeg_argv
    i = argv.index("-itsscale")
    assert argv[i + 2] == "-i" and argv[i + 3] == V                             # applies to the video file's input ...
    assert argv.count("-itsscale") == 1 and argv[argv.index(A) - 1] == "-i"      # ... and not to the audio file's
    assert float(argv[i + 1]) == pytest.approx(1.001, rel=1e-9)
    assert argv[argv.index("-map_chapters") + 1] == "-1"                        # chapters belong to the other speed
    assert "-c" in argv and argv[argv.index("-c") + 1] == "copy"                # still a lossless stream copy
    assert any("RETIMED" in line for line in plan.explanation)
    assert any("retimed" in r or "multiplied by" in r for r in plan.safety_reasons)


def test_mkvmerge_form_retimes_to_the_audio_sources_frame_rate(monkeypatch):
    plan = _plan(monkeypatch, _probe(V, 24.0), _probe(A, NTSC))
    mk = plan.mkvmerge_argv
    assert "--default-duration" in mk and mk[mk.index("--default-duration") + 1] == "0:24000/1001p"


def test_the_opposite_direction_slows_nothing_it_speeds_the_video_up(monkeypatch):
    plan = _plan(monkeypatch, _probe(A, NTSC), _probe(V, 24.0))                    # picture from the 23.976 file
    assert plan.safe, plan.safety_reasons
    assert plan.video_time_scale == pytest.approx(NTSC / 24.0, rel=1e-6)           # 0.999


def test_a_matching_pair_is_untouched(monkeypatch):
    plan = _plan(monkeypatch, _probe(V, NTSC), _probe(A, NTSC))
    assert plan.safe and plan.video_time_scale == 1.0 and "-itsscale" not in plan.ffmpeg_argv
    assert plan.ffmpeg_argv[plan.ffmpeg_argv.index("-map_chapters") + 1] == "0"


def test_different_cuts_stay_refused(monkeypatch):
    plan = _plan(monkeypatch, _probe(V, 24.0), _probe(A, NTSC, nb_frames=FRAMES - 300))
    assert plan.safe is False and plan.video_time_scale == 1.0
    assert any("different cuts" in r or "frame counts differ" in r for r in plan.safety_reasons)


def test_mp4_text_subtitles_are_converted_to_srt_for_matroska(monkeypatch):
    pv = _probe(V, 24.0)
    pv["subtitle"] = [{"index": 3, "codec": "mov_text", "language": "eng", "title": ""},
                      {"index": 4, "codec": "mov_text", "language": "eng", "title": "SDH"}]
    plan = _plan(monkeypatch, pv, _probe(A, NTSC))
    argv = plan.ffmpeg_argv
    assert argv[argv.index("-c:s:0") + 1] == "srt" and argv[argv.index("-c:s:1") + 1] == "srt"
    assert any("converted to SRT" in line for line in plan.explanation)


def test_subtitles_that_matroska_accepts_are_copied_untouched(monkeypatch):
    plan = _plan(monkeypatch, _probe(V, 24.0), _probe(A, NTSC))                       # subrip
    assert "-c:s:0" not in plan.ffmpeg_argv
