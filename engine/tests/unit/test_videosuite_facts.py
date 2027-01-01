import json
import subprocess

import pytest

import videosuite.facts as facts
from videosuite.facts import (FACTS_VERSION, build_record, dv_from_signaling, normalise_container, object_audio, parse_claims,
                              parse_frame_side_data, record_from_probe)
from videosuite.playback import hdr_key
from videosuite.record import validate_record


def _probe(**over):
    p = {"path": "x", "duration": 7200.0, "size": 54_000_000_000, "format_name": "matroska,webm",
         "video": [{"index": 0, "codec": "hevc", "profile": "Main 10", "level": 153, "width": 3840, "height": 2160,
                    "fps": 23.976, "pix_fmt": "yuv420p10le", "bit_depth": None, "bitrate_kbps": 0,
                    "color_transfer": "smpte2084", "color_primaries": "bt2020", "color_space": "bt2020nc"}],
         "audio": [{"index": 1, "codec": "truehd", "profile": "Dolby TrueHD + Dolby Atmos", "channels": 8,
                    "language": "eng", "bitrate_kbps": 0, "default": True},
                   {"index": 2, "codec": "eac3", "profile": "", "channels": 6, "language": "eng",
                    "bitrate_kbps": 768, "default": False}],
         "subtitle": [{"index": 3, "codec": "hdmv_pgs_subtitle", "language": "eng", "forced": False, "default": False}]}
    p.update(over)
    return p


# Shapes copied from the real report e_drive_v4/Dune/BENMEN_vs_FRAMESTOR.json (dv_report.video1 / video2), trimmed.
DV81 = {"status": "ok", "profile": 8, "profile_label": "8.1", "profile_variant": None, "base_layer": "HDR10",
        "el_present": False, "max_cll_nits": 910.72, "max_fall_nits": 183.16, "mastering_display_nits": [0.0001, 1000.0]}
DV7MEL = {"status": "ok", "profile": 7, "profile_label": "7 MEL", "profile_variant": "MEL", "base_layer": "HDR10",
          "el_present": True}
SIG81 = {"has_dv": True, "rpu_present": True, "profile": 8, "level": 6, "bl_compatible_id": 1, "el_present": False}
SIG7 = {"has_dv": True, "rpu_present": True, "profile": 7, "level": 6, "bl_compatible_id": 6, "el_present": True}
SIG_OK = dv_from_signaling({"has_dv": True, "rpu_present": True, "profile": 8, "level": 6, "bl_compatible_id": 1, "el_present": False})
NO_SIG = {"has_dv": False, "rpu_present": False, "profile": 0, "level": 0, "bl_compatible_id": 0, "el_present": False}


def test_basic_record_from_probe():
    rec = record_from_probe(r"E:\Dune.2024.2160p.UHD.BluRay.REMUX.DV.TrueHD.Atmos.mkv", _probe(), dv=DV81)
    assert validate_record(rec) == []
    assert rec["facts_version"] == FACTS_VERSION == 3
    assert rec["container"]["format"] == "matroska"
    assert rec["container"]["overall_bitrate_kbps"] == 60000          # 54 GB over 2 h
    v = rec["video"]
    assert (v["codec"], v["width"], v["bit_depth"], v["bitrate_source"]) == ("hevc", 3840, 10, "unknown")   # audio rates unknown: never the container total (M03)
    assert rec["hdr"]["formats"] == ["dolby_vision", "hdr10"]
    dv = rec["hdr"]["dolby_vision"]
    assert (dv["status"], dv["profile"], dv["sub_profile"], dv["base_layer"], dv["el_type"]) == ("ok", 8, "8.1", "hdr10", "none")
    assert rec["hdr"]["max_cll"] == 910.72 and rec["hdr"]["mastering"] == [0.0001, 1000.0]
    assert [a["codec"] for a in rec["audio"]] == ["truehd", "eac3"]
    assert rec["audio"][0]["object_audio"] == "atmos" and rec["audio"][0]["lossless"] is True
    assert rec["audio"][1]["object_audio"] == "unknown"               # E-AC-3 without a profile: not provable either way
    assert rec["subtitles"][0]["format"] == "hdmv_pgs_subtitle"
    assert rec["source"]["tools"] == {"ffprobe": ""}


def test_el_type_comes_from_dovi_tool_never_from_the_file_name():
    rec = record_from_probe(r"E:\Fellowship.of.the.Ring.2160p.mkv", _probe(), dv=DV7MEL)
    assert rec["hdr"]["dolby_vision"]["el_type"] == "MEL"
    plain = record_from_probe(r"E:\Fellowship.of.the.Ring.2160p.mkv", _probe(), dv=None)
    assert plain["hdr"]["dolby_vision"]["el_type"] == "unknown"
    assert plain["hdr"]["dolby_vision"]["status"] == "unknown"


def test_failed_probe_gives_a_valid_record_marked_failed():
    rec = record_from_probe(r"E:\broken.mkv", {})
    assert rec["source"]["probe_coverage"] == "failed"
    assert validate_record(rec) == []
    assert rec["audio"] == [] and rec["video"]["codec"] is None


def test_no_audio_and_no_video_streams_do_not_crash():
    assert record_from_probe("a.mkv", _probe(audio=[]))["audio"] == []
    assert record_from_probe("a.mkv", _probe(video=[]))["source"]["probe_coverage"] == "failed"


# ---- Dolby Vision, tier 1: the container's signalling ----

def test_dv_from_signaling_profile_8_1():
    dv = dv_from_signaling(SIG81)
    assert (dv["status"], dv["profile"], dv["profile_label"], dv["base_layer"], dv["el_present"], dv["profile_variant"]) == ("ok", 8, "8.1", "HDR10", False, None)
    assert (dv["signaled_profile"], dv["signaled_level"], dv["signaled_bl_compatible_id"], dv["rpu_present_flag"]) == (8, 6, 1, True)
    rec = record_from_probe("a.mkv", _probe(), dv=dv)
    block = rec["hdr"]["dolby_vision"]
    assert (block["status"], block["sub_profile"], block["base_layer"], block["el_type"]) == ("ok", "8.1", "hdr10", "none")
    assert hdr_key(rec) == "dv_p8_1"


def test_dv_from_signaling_profile_7_with_an_enhancement_layer_is_unknown_and_treated_as_fel():
    dv = dv_from_signaling(SIG7)
    assert (dv["profile"], dv["profile_label"], dv["base_layer"], dv["el_present"]) == (7, "7", "HDR10", True)
    rec = record_from_probe("a.mkv", _probe(), dv=dv)
    assert rec["hdr"]["dolby_vision"]["el_type"] == "unknown" and hdr_key(rec) == "dv_p7_fel"      # the worse case until RPU says MEL


def test_dv_from_signaling_other_profiles_and_no_dv():
    p5 = dv_from_signaling({"has_dv": True, "rpu_present": True, "profile": 5, "level": 6, "bl_compatible_id": 0, "el_present": False})
    assert (p5["status"], p5["profile_label"], p5["base_layer"]) == ("ok", "5", None)
    assert hdr_key(record_from_probe("a.mkv", _probe(), dv=p5)) == "dv_p5"
    assert dv_from_signaling(dict(SIG81, bl_compatible_id=4))["profile_label"] == "8.4" and dv_from_signaling(dict(SIG81, bl_compatible_id=4))["base_layer"] == "HLG"
    assert dv_from_signaling(dict(SIG81, bl_compatible_id=2))["profile_label"] == "8.2" and dv_from_signaling(dict(SIG81, bl_compatible_id=2))["base_layer"] == "SDR"
    assert dv_from_signaling(dict(SIG81, bl_compatible_id=0))["profile_label"] == "8"
    none = dv_from_signaling(NO_SIG)
    assert none["status"] == "no_dv" and "profile" not in none
    assert record_from_probe("a.mkv", _probe(), dv=none)["hdr"]["formats"] == ["hdr10"]
    missing = dv_from_signaling(dict(SIG81, rpu_present=False))              # the engine's own rule: rpu_present_flag=0 is "no RPU"
    assert missing["status"] == "rpu_missing" and "dolby_vision" not in record_from_probe("a.mkv", _probe(), dv=missing)["hdr"]["formats"]
    assert dv_from_signaling(None)["status"] == "no_dv"


def _sidedata(**over):
    rec = {"side_data_type": "DOVI configuration record", "dv_version_major": 1, "dv_profile": 8, "dv_level": 6,
           "rpu_present_flag": 1, "el_present_flag": 0, "bl_present_flag": 1, "dv_bl_signal_compatibility_id": 1}
    rec.update(over)
    return {"streams": [{"side_data_list": [{"side_data_type": "Mastering display metadata"}, rec]}]}


def _fake_ffprobe(monkeypatch, run, exe="ffprobe"):
    """Patch the analyzer (only for its ffprobe path) and the bounded runner; tier 1 runs its own ffprobe call."""
    import bounded_subprocess
    import dolby_vision_analyzer

    class Analyzer:
        ffprobe_path = exe

    monkeypatch.setattr(dolby_vision_analyzer, "DolbyVisionAnalyzer", Analyzer)
    monkeypatch.setattr(bounded_subprocess, "run_bounded", run)


def test_default_dv_reader_is_tier_one_and_deep_mode_extracts_the_rpu(monkeypatch, capsys):
    calls = []

    class FakeAnalyzer:
        ffprobe_path = "ffprobe"

        def inspect(self, path):
            calls.append(("inspect", str(path)))
            return "inspection"

    import dolby_vision_analyzer
    monkeypatch.setattr(dolby_vision_analyzer, "DolbyVisionAnalyzer", FakeAnalyzer)
    monkeypatch.setattr(dolby_vision_analyzer, "describe_inspection", lambda i: {"status": "ok", "profile": 7, "profile_label": "7 FEL",
                                                                                 "profile_variant": "FEL", "base_layer": "HDR10", "el_present": True})
    import bounded_subprocess

    def fake_run(cmd, **kw):
        calls.append(("signal", cmd[-1]))
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(_sidedata()), stderr="")

    monkeypatch.setattr(bounded_subprocess, "run_bounded", fake_run)
    assert facts.dv_tier1("film.mkv")["profile_label"] == "8.1" and calls == [("signal", "film.mkv")]
    assert capsys.readouterr().err == ""
    deep = facts.dv_tier2("film.mkv")
    assert deep["profile_label"] == "7 FEL" and calls[-1] == ("inspect", "film.mkv")
    assert "reading the RPU of film.mkv" in capsys.readouterr().err                     # the slow tier announces itself


def test_dv_readers_return_none_when_the_analyzer_raises_or_has_no_ffprobe(monkeypatch):
    import dolby_vision_analyzer

    class Boom:
        ffprobe_path = "ffprobe"

        def inspect(self, path):
            raise RuntimeError("boom")

    _fake_ffprobe(monkeypatch, lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(_sidedata()), stderr=""))
    monkeypatch.setattr(dolby_vision_analyzer, "DolbyVisionAnalyzer", Boom)   # tier 1 succeeds, the RPU step raises
    assert facts.dv_tier2("a.mkv") is None
    _fake_ffprobe(monkeypatch, lambda cmd, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
    assert facts.dv_tier1("a.mkv") is None

    class NoTool(Boom):
        ffprobe_path = None

    monkeypatch.setattr(dolby_vision_analyzer, "DolbyVisionAnalyzer", NoTool)
    assert facts.dv_tier1("a.mkv") is None                                  # cannot tell "no DV" from "could not look"


def _deep_with(monkeypatch, tier1, inspected):
    """Run dv_tier2 with a canned tier-1 answer and a fake analyzer whose inspect() gives ``inspected``; return (result, inspect_calls)."""
    import dolby_vision_analyzer
    calls = []

    class FakeAnalyzer:
        def inspect(self, path):
            calls.append(str(path))
            return inspected

    monkeypatch.setattr(facts, "dv_tier1", lambda p: tier1)
    monkeypatch.setattr(dolby_vision_analyzer, "DolbyVisionAnalyzer", FakeAnalyzer)
    monkeypatch.setattr(dolby_vision_analyzer, "describe_inspection", lambda i: i)
    return facts.dv_tier2("film.mkv"), calls


def test_deep_dv_with_a_failed_signalling_look_is_unknown_and_never_reads_the_rpu(monkeypatch, capsys):
    out, calls = _deep_with(monkeypatch, None, {"status": "ok", "profile": 7})
    assert out is None and calls == [] and capsys.readouterr().err == ""


def test_deep_dv_on_a_file_without_dolby_vision_skips_the_rpu_step(monkeypatch, capsys):
    no_dv = {"status": "no_dv"}
    out, calls = _deep_with(monkeypatch, no_dv, {"status": "ok", "profile": 7})
    assert out is no_dv and calls == [] and capsys.readouterr().err == ""


def test_deep_dv_never_trusts_a_no_dv_answer_from_the_analyzer(monkeypatch, capsys):
    sig = {"status": "ok", "profile": 8, "profile_label": "8.1"}
    out, calls = _deep_with(monkeypatch, sig, {"status": "no_dv"})                # the analyzer also says no_dv for a failed look
    assert out is sig and calls == ["film.mkv"] and "reading the RPU of film.mkv" in capsys.readouterr().err


def test_deep_dv_returns_the_rpu_result_when_signalling_and_rpu_both_succeed(monkeypatch):
    deep = {"status": "ok", "profile": 7, "profile_label": "7 FEL"}
    out, calls = _deep_with(monkeypatch, {"status": "ok", "profile": 7, "profile_label": "7"}, deep)
    assert out is deep and calls == ["film.mkv"]


def test_tier_one_runs_its_own_bounded_ffprobe_and_a_failed_look_is_never_no_dv(monkeypatch):
    seen = []

    def run(cmd, **kw):
        seen.append((cmd, kw))
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(_sidedata()), stderr="")

    _fake_ffprobe(monkeypatch, run)
    assert facts.dv_tier1("film one.mkv")["status"] == "ok"
    cmd, kw = seen[0]
    assert cmd[:6] == ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries"] and cmd[-1] == "film one.mkv"
    assert "dv_bl_signal_compatibility_id" in cmd[6] and cmd[-3:-1] == ["-of", "json"] and kw["timeout"] == 20

    def timeout(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, 20)

    _fake_ffprobe(monkeypatch, timeout)
    assert facts.dv_tier1("a.mkv") is None                                  # a timeout is "could not look", not "no Dolby Vision"
    _fake_ffprobe(monkeypatch, lambda cmd, **kw: (_ for _ in ()).throw(OSError("drive spun down")))
    assert facts.dv_tier1("a.mkv") is None
    _fake_ffprobe(monkeypatch, lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, stdout="{}", stderr="boom"))
    assert facts.dv_tier1("a.mkv") is None                                  # non-zero exit
    for bad in ("not json", "", "[]", '{"streams": []}', '{"streams": null}', "{}"):
        _fake_ffprobe(monkeypatch, lambda cmd, bad=bad, **kw: subprocess.CompletedProcess(cmd, 0, stdout=bad, stderr=""))
        assert facts.dv_tier1("a.mkv") is None, bad                         # invalid JSON, or no video stream to look at
    _fake_ffprobe(monkeypatch, lambda cmd, **kw: pytest.fail("ffprobe must not run without an ffprobe path"), exe=None)
    assert facts.dv_tier1("a.mkv") is None                                  # ffprobe missing


def test_tier_one_success_without_a_dovi_record_is_no_dv_and_with_one_is_the_usual_mapping(monkeypatch):
    def reply(payload):
        return lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")

    _fake_ffprobe(monkeypatch, reply({"streams": [{}]}))                    # what ffprobe prints for a plain HDR10 file
    assert facts.dv_tier1("a.mkv")["status"] == "no_dv"
    _fake_ffprobe(monkeypatch, reply({"streams": [{"side_data_list": [{"side_data_type": "Mastering display metadata"}]}]}))
    assert facts.dv_tier1("a.mkv")["status"] == "no_dv"
    _fake_ffprobe(monkeypatch, reply(_sidedata()))
    dv = facts.dv_tier1("a.mkv")
    assert (dv["status"], dv["profile"], dv["profile_label"], dv["base_layer"]) == ("ok", 8, "8.1", "HDR10")
    _fake_ffprobe(monkeypatch, reply(_sidedata(rpu_present_flag=0)))
    assert facts.dv_tier1("a.mkv")["status"] == "rpu_missing"
    _fake_ffprobe(monkeypatch, reply(_sidedata(dv_profile=7, el_present_flag=1, dv_bl_signal_compatibility_id=6)))
    assert hdr_key(record_from_probe("a.mkv", _probe(), dv=facts.dv_tier1("a.mkv"))) == "dv_p7_fel"


def test_a_failed_default_dv_look_leaves_the_record_unknown_so_it_is_not_cached(tmp_path, monkeypatch):
    f = tmp_path / "film.mkv"
    f.write_bytes(b"x")

    def timeout(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, 20)

    _fake_ffprobe(monkeypatch, timeout)
    rec = build_record(str(f), probe_fn=lambda p: _probe(), hdr10plus_fn=lambda p: None)    # default dv reader = tier 1
    assert rec["video"]["codec"] == "hevc"
    assert rec["hdr"]["dolby_vision"]["status"] == "unknown" and "dolby_vision" not in rec["hdr"]["formats"]
    _fake_ffprobe(monkeypatch, lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout='{"streams": [{}]}', stderr=""))
    assert build_record(str(f), probe_fn=lambda p: _probe(), hdr10plus_fn=lambda p: None)["hdr"]["dolby_vision"]["status"] == "no_dv"


# ---- HDR10+ and static HDR metadata from a three-frame sample ----

SAMPLE_HDR10PLUS = {"frames": [{"side_data_list": [
    {"side_data_type": "HDR Dynamic Metadata SMPTE2094-40 (HDR10+)", "application_version": 1},
    {"side_data_type": "Content light level metadata", "max_content": 1000, "max_average": 400},
    {"side_data_type": "Mastering display metadata", "min_luminance": "50/10000", "max_luminance": "10000000/10000"}]}, {}, {}]}
SAMPLE_PLAIN_HDR10 = {"frames": [{"side_data_list": [{"side_data_type": "Mastering display metadata", "min_luminance": "1/10000",
                                                      "max_luminance": "40000000/10000"}]}, {"side_data_list": []}]}


def test_hdr10plus_sample_parsing():
    plus = parse_frame_side_data(SAMPLE_HDR10PLUS)
    assert (plus["status"], plus["max_cll"], plus["max_fall"], plus["mastering"], plus["frames"]) == ("confirmed", 1000.0, 400.0, [0.005, 1000.0], 3)
    plain = parse_frame_side_data(SAMPLE_PLAIN_HDR10)
    assert plain["status"] == "not_found_in_sample" and plain["mastering"] == [0.0001, 4000.0] and plain["max_cll"] is None
    assert parse_frame_side_data({"frames": []})["status"] == "not_scanned"
    assert parse_frame_side_data(None)["status"] == "not_scanned" and parse_frame_side_data({"frames": "x"})["status"] == "not_scanned"
    assert parse_frame_side_data({"frames": [{"side_data_list": [{"side_data_type": "dynamic HDR10+ metadata"}]}]})["status"] == "confirmed"


def test_hdr10plus_and_light_levels_reach_the_record_but_the_dv_values_win():
    rec = record_from_probe("a.mkv", _probe(), dv=None, hdr10plus=parse_frame_side_data(SAMPLE_HDR10PLUS))
    assert rec["hdr"]["hdr10plus"]["status"] == "confirmed" and rec["hdr"]["formats"] == ["hdr10", "hdr10plus"]
    assert (rec["hdr"]["max_cll"], rec["hdr"]["max_fall"], rec["hdr"]["mastering"]) == (1000.0, 400.0, [0.005, 1000.0])
    both = record_from_probe("a.mkv", _probe(), dv=DV81, hdr10plus=parse_frame_side_data(SAMPLE_HDR10PLUS))
    assert both["hdr"]["max_cll"] == 910.72 and both["hdr"]["formats"] == ["dolby_vision", "hdr10", "hdr10plus"]
    none = record_from_probe("a.mkv", _probe(), hdr10plus=parse_frame_side_data(SAMPLE_PLAIN_HDR10))
    assert none["hdr"]["hdr10plus"]["status"] == "not_found_in_sample" and "hdr10plus" not in none["hdr"]["formats"]
    assert record_from_probe("a.mkv", _probe())["hdr"]["hdr10plus"]["status"] == "not_scanned"
    assert record_from_probe("a.mkv", _probe(), hdr10plus={"status": "bogus"})["hdr"]["hdr10plus"]["status"] == "not_scanned"


def test_bounded_scan_sample_sizes_are_kept_in_the_record():
    # QA round 3, M10/N07: the record says how much was read, so no screen can call a 3 frame sample a full scan.
    plus = record_from_probe("a.mkv", _probe(), dv=SIG_OK, hdr10plus=parse_frame_side_data(SAMPLE_HDR10PLUS))
    assert validate_record(plus) == []
    h = plus["hdr"]["hdr10plus"]
    assert (h["status"], h["frames_scanned"], h["slices_scanned"], h["stop_reason"]) == ("confirmed", 3, 1, "first_frames_only")
    d = plus["hdr"]["dolby_vision"]
    assert (d["frames_scanned"], d["stop_reason"]) == (0, "signalling_only")          # tier 1 reads no RPU frame
    none_found = record_from_probe("a.mkv", _probe(), hdr10plus=parse_frame_side_data(SAMPLE_PLAIN_HDR10))["hdr"]["hdr10plus"]
    assert (none_found["status"], none_found["frames_scanned"], none_found["slices_scanned"]) == ("not_found_in_sample", 2, 1)
    failed = record_from_probe("a.mkv", _probe(), dv=None)["hdr"]
    assert (failed["hdr10plus"]["frames_scanned"], failed["hdr10plus"]["slices_scanned"], failed["hdr10plus"]["stop_reason"]) == (0, 0, "not_read")
    assert (failed["dolby_vision"]["frames_scanned"], failed["dolby_vision"]["stop_reason"]) == (None, "not_read")
    sdr = record_from_probe("a.mkv", _probe(video=[dict(_probe()["video"][0], color_transfer="bt709")]))["hdr"]["hdr10plus"]
    assert (sdr["frames_scanned"], sdr["slices_scanned"], sdr["stop_reason"]) == (0, 0, "not_pq")
    avc = record_from_probe("a.mkv", _probe(video=[dict(_probe()["video"][0], codec="h264")]))["hdr"]["dolby_vision"]
    assert (avc["frames_scanned"], avc["stop_reason"]) == (0, "not_hevc")
    deep = record_from_probe("a.mkv", _probe(), dv=dict(DV81, rpu_frames=172000, total_frames=172800))["hdr"]["dolby_vision"]
    assert (deep["frames_scanned"], deep["stop_reason"]) == (172800, "whole_file")
    unknown_count = record_from_probe("a.mkv", _probe(), hdr10plus={"status": "confirmed"})["hdr"]["hdr10plus"]
    assert unknown_count["frames_scanned"] is None and unknown_count["stop_reason"] == "first_frames_only"


def test_sample_sizes_add_no_record_section_key_and_keep_facts_version():
    rec = record_from_probe("a.mkv", _probe(), dv=SIG_OK, hdr10plus=parse_frame_side_data(SAMPLE_HDR10PLUS))
    assert rec["facts_version"] == FACTS_VERSION == 3
    assert set(rec["hdr"]) == {"formats", "mastering", "max_cll", "max_fall", "hdr10plus", "dolby_vision", "realism"}


def test_detect_hdr10plus_runs_a_short_bounded_ffprobe_and_never_raises(monkeypatch):
    import bounded_subprocess
    import remux_planner
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"], seen["kw"] = cmd, kw
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(SAMPLE_HDR10PLUS), stderr="")

    monkeypatch.setattr(remux_planner, "_ffprobe_exe", lambda: "ffprobe")
    monkeypatch.setattr(bounded_subprocess, "run_bounded", fake_run)
    assert facts.detect_hdr10plus("a.mkv")["status"] == "confirmed"
    cmd = seen["cmd"]
    assert cmd[cmd.index("-read_intervals") + 1] == "%+#3" and "-show_frames" in cmd and cmd[-1] == "a.mkv" and seen["kw"]["timeout"] == 30
    monkeypatch.setattr(bounded_subprocess, "run_bounded", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, stdout="", stderr="bad"))
    assert facts.detect_hdr10plus("a.mkv")["status"] == "not_scanned"
    monkeypatch.setattr(bounded_subprocess, "run_bounded", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout="not json", stderr=""))
    assert facts.detect_hdr10plus("a.mkv")["status"] == "not_scanned"

    def boom(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, 30)

    monkeypatch.setattr(bounded_subprocess, "run_bounded", boom)
    assert facts.detect_hdr10plus("a.mkv")["status"] == "not_scanned"
    monkeypatch.setattr(remux_planner, "_ffprobe_exe", lambda: None)
    assert facts.detect_hdr10plus("a.mkv")["status"] == "not_scanned"


def test_ffprobe_version_is_the_first_line_cached_and_empty_on_failure(monkeypatch):
    import bounded_subprocess
    import remux_planner
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="ffprobe version N-120361-g829680f96a-20250723 Copyright (c) 2007-2025\nbuilt with gcc\n", stderr="")

    facts.ffprobe_version.cache_clear()
    monkeypatch.setattr(remux_planner, "_ffprobe_exe", lambda: "ffprobe")
    monkeypatch.setattr(bounded_subprocess, "run_bounded", fake_run)
    try:
        assert facts.ffprobe_version().startswith("ffprobe version N-120361")
        facts.ffprobe_version()
        assert len(calls) == 1 and calls[0][-1] == "-version"                   # cached for the process
        facts.ffprobe_version.cache_clear()
        monkeypatch.setattr(remux_planner, "_ffprobe_exe", lambda: None)
        assert facts.ffprobe_version() == ""
        facts.ffprobe_version.cache_clear()
        monkeypatch.setattr(remux_planner, "_ffprobe_exe", lambda: "ffprobe")
        monkeypatch.setattr(bounded_subprocess, "run_bounded", lambda cmd, **kw: (_ for _ in ()).throw(OSError("gone")))
        assert facts.ffprobe_version() == ""
    finally:
        facts.ffprobe_version.cache_clear()


# ---- claims ----

def test_claims_are_parsed_with_word_boundaries():
    c = parse_claims("Movie.2024.2160p.WEB-DL.DV.HDR10+.DDP5.1.Atmos.mkv")
    assert c["claimed_resolution"] == "2160p" and c["claimed_resolution_weak"] is False
    assert c["source_class"] == "web-dl" and c["source_class_spec"] == "webdl"
    assert "dolby_vision" in c["claimed_hdr"] and "hdr10plus" in c["claimed_hdr"] and c["claimed_audio"] == ["atmos"]
    ma = parse_claims("Movie.1080p.BluRay.DTS-HD.MA.7.1.x264-GRP.mkv")
    assert ma["claimed_audio"] == [] and ma["claimed_hdr"] == []        # "MA" is not a platform, "DTS-HD" is not Atmos
    assert parse_claims("Advent.2024.2160p.mkv")["claimed_hdr"] == []      # "dv" inside a word is not Dolby Vision
    assert "dolby_vision" not in parse_claims("Individual.Moves.2160p.mkv")["claimed_hdr"]
    assert "dolby_vision" in parse_claims("Film.DoVi.mkv")["claimed_hdr"] and "dolby_vision" in parse_claims("Film Dolby Vision.mkv")["claimed_hdr"]


def test_an_explicit_pixel_height_beats_4k_and_uhd_marketing_words():
    c = parse_claims("Movie.4K.Restoration.1080p.BluRay.x264-GRP.mkv")
    assert (c["claimed_resolution"], c["claimed_resolution_weak"]) == ("1080p", False)
    uhd = parse_claims("Movie.UHD.BluRay.1080p.x265-GRP.mkv")
    assert (uhd["claimed_resolution"], uhd["claimed_resolution_weak"]) == ("1080p", False)
    assert parse_claims("Movie.UHD.BluRay.2160p.mkv")["claimed_resolution"] == "2160p"
    assert parse_claims("Movie.UHD.BluRay.2160p.mkv")["claimed_resolution_weak"] is False
    weak = parse_claims("Movie.4K.WEB-DL.mkv")
    assert (weak["claimed_resolution"], weak["claimed_resolution_weak"]) == ("2160p", True)
    assert parse_claims("Movie.UHD.mkv")["claimed_resolution_weak"] is True
    assert parse_claims("Movie.720p.mkv")["claimed_resolution"] == "720p" and parse_claims("Movie.DVDRip.480p.mkv")["claimed_resolution"] == "480p"
    none = parse_claims("Movie.mkv")
    assert none["claimed_resolution"] is None and none["claimed_resolution_weak"] is False
    assert parse_claims("Movie.x264-GRP4k.mkv")["claimed_resolution"] is None             # no word boundary: not a claim


def test_source_classes_keep_the_engine_value_and_map_to_the_spec_vocabulary():
    for name, raw, spec in (("Movie.REMUX.mkv", "remux", "remux"), ("Movie.WEBRip.mkv", "webrip", "webrip"),
                            ("Movie.HDTV.mkv", "hdtv", "unknown"), ("Movie.mkv", "unknown", "unknown")):
        c = parse_claims(name)
        assert (c["source_class"], c["source_class_spec"]) == (raw, spec)


def test_parse_claims_only_swallows_import_errors(monkeypatch):
    import axis_scoring

    def broken(name):
        raise ZeroDivisionError("a real bug must not hide as 'unknown'")

    monkeypatch.setattr(axis_scoring, "classify_release_name", broken)
    with pytest.raises(ZeroDivisionError):
        parse_claims("Movie.REMUX.mkv")
    import sys
    monkeypatch.setitem(sys.modules, "axis_scoring", None)                       # import fails: ImportError -> unknown
    assert parse_claims("Movie.REMUX.mkv")["source_class"] == "unknown"


# ---- bit depth ----

@pytest.mark.parametrize("entry, expected", [
    ({"pix_fmt": "yuv420p10le"}, 10), ({"pix_fmt": "yuv420p12le"}, 12), ({"pix_fmt": "p010le"}, 10), ({"pix_fmt": "p012le"}, 12),
    ({"pix_fmt": "yuv420p"}, 8), ({"pix_fmt": "yuvj420p"}, 8), ({"pix_fmt": "yuv444p16le"}, 16), ({"pix_fmt": "gray10le"}, 10),
    ({"pix_fmt": ""}, 8), ({}, 8), ({"bit_depth": "10"}, 10), ({"bit_depth": 12, "pix_fmt": "yuv420p"}, 12),
    ({"bit_depth": "abc", "pix_fmt": "yuv420p10le"}, 10), ({"bit_depth": None, "pix_fmt": "p210le"}, 10),
])
def test_bit_depth(entry, expected):
    assert facts.bit_depth(entry) == expected


def test_probe_with_only_a_pix_fmt_still_gets_a_bit_depth():
    probe = _probe()
    probe["video"][0].update({"bit_depth": None, "pix_fmt": "yuv420p10le"})
    assert record_from_probe("a.mkv", probe)["video"]["bit_depth"] == 10
    probe["video"][0].update({"pix_fmt": "p010le"})
    assert record_from_probe("a.mkv", probe)["video"]["bit_depth"] == 10


def test_helpers():
    assert normalise_container("mov,mp4,m4a,3gp,3g2,mj2") == "mp4"
    assert normalise_container("matroska,webm") == "matroska"
    assert normalise_container("") == "unknown"
    assert object_audio("eac3", "Dolby Digital Plus + Dolby Atmos") == "atmos"
    assert object_audio("dts", "DTS-HD MA + DTS:X") == "dtsx"
    assert object_audio("ac3", "") == "none"


# ---- build_record ----

def test_build_record_uses_injected_probe_dv_and_hdr10plus(tmp_path):
    f = tmp_path / "Film 2160p.mkv"
    f.write_bytes(b"x" * 10)
    rec = build_record(str(f), probe_fn=lambda p: _probe(size=10), dv_fn=lambda p: DV81, hdr10plus_fn=lambda p: parse_frame_side_data(SAMPLE_HDR10PLUS))
    assert rec["container"]["size_bytes"] == 10 and rec["hdr"]["dolby_vision"]["sub_profile"] == "8.1"
    assert rec["hdr"]["hdr10plus"]["status"] == "confirmed" and rec["facts_version"] == FACTS_VERSION
    assert rec["source"]["tools"] == {"ffprobe": ""}                      # an injected probe is not ffprobe
    again = build_record(str(f), probe_fn=lambda p: _probe(size=10), dv_fn=lambda p: DV81, hdr10plus_fn=lambda p: None)
    assert again["id"] == rec["id"] and again["hdr"]["hdr10plus"]["status"] == "not_scanned"


def test_the_default_probe_records_the_ffprobe_version(tmp_path, monkeypatch):
    import remux_planner
    f = tmp_path / "Film.mkv"
    f.write_bytes(b"x")
    monkeypatch.setattr(remux_planner, "probe_file", lambda p: _probe(size=1))
    monkeypatch.setattr(facts, "ffprobe_version", lambda: "ffprobe version 7.1")
    rec = build_record(str(f), dv_fn=lambda p: None, hdr10plus_fn=lambda p: None)
    assert rec["source"]["tools"] == {"ffprobe": "ffprobe version 7.1"}


def test_dv_is_only_inspected_for_hevc_and_hdr10plus_only_for_pq_video(tmp_path):
    f = tmp_path / "h264.mkv"
    f.write_bytes(b"x")
    probe = _probe()
    probe["video"][0]["codec"] = "h264"
    called = []
    build_record(str(f), probe_fn=lambda p: probe, dv_fn=lambda p: called.append(("dv", p)) or DV81, hdr10plus_fn=lambda p: called.append(("plus", p)))
    assert called == [("plus", str(f))]                                    # PQ video is sampled whatever its codec
    sdr = _probe()
    sdr["video"][0]["color_transfer"] = "bt709"
    called.clear()
    build_record(str(f), probe_fn=lambda p: sdr, dv_fn=lambda p: called.append("dv") or None, hdr10plus_fn=lambda p: called.append("plus"))
    assert called == ["dv"]


def test_deep_dv_selects_the_rpu_reader_and_the_default_selects_the_signalling_reader(tmp_path, monkeypatch):
    f = tmp_path / "Film.mkv"
    f.write_bytes(b"x")
    used = []
    monkeypatch.setattr(facts, "dv_tier1", lambda p: used.append("tier1") or None)
    monkeypatch.setattr(facts, "dv_tier2", lambda p: used.append("tier2") or None)
    build_record(str(f), probe_fn=lambda p: _probe(), hdr10plus_fn=lambda p: None)
    build_record(str(f), probe_fn=lambda p: _probe(), hdr10plus_fn=lambda p: None, deep_dv=True)
    build_record(str(f), probe_fn=lambda p: _probe(), hdr10plus_fn=lambda p: None, dv_fn=lambda p: None, deep_dv=True)       # an injected reader wins
    assert used == ["tier1", "tier2"]


# ---- mark_partial (C9) ----

def _partial_base(duration_s=7200.0, bitrate_source="container_estimate"):
    from vs_helpers import make_record
    rec = make_record(name="x.mkv.__probe__.mkv", size_bytes=1024, duration_s=duration_s)
    rec["video"]["bitrate_source"] = bitrate_source
    rec["video"]["bitrate_kbps"] = 1
    return rec


def test_mark_partial_sets_source_container_bitrate_and_claims():
    rec = facts.mark_partial(_partial_base(), probed_bytes=1024, real_size=30_000_000_000, real_name="Movie.2160p.DV.mkv", coverage="head")
    assert rec["source"]["partial"] is True and rec["source"]["probe_coverage"] == "head" and rec["source"]["probed_bytes"] == 1024
    assert rec["source"]["real_name"] == "Movie.2160p.DV.mkv"
    assert rec["source"]["caveats"] == [facts.PARTIAL_CAVEATS["head"], "duration and bitrate come from the container header and are not verified",
                                        "HDR10+ and Dolby Vision were read from the first frames only"]
    assert facts.PARTIAL_CAVEATS["head_tail"] == "only the start and the end of the file were downloaded and probed"
    assert rec["container"]["size_bytes"] == 30_000_000_000 and rec["container"]["overall_bitrate_kbps"] == 33333
    assert rec["video"]["bitrate_kbps"] is None and rec["video"]["bitrate_source"] == "unknown"   # audio rate unknown (M03)
    assert rec["claims"]["release_name"] == "Movie.2160p.DV.mkv"
    assert validate_record(rec) == []


def test_mark_partial_keeps_a_measured_video_bitrate():
    rec = facts.mark_partial(_partial_base(bitrate_source="stream"), probed_bytes=1, real_size=10_000_000, real_name="a.mkv", coverage="head")
    assert rec["video"]["bitrate_kbps"] == 1 and rec["container"]["overall_bitrate_kbps"] == 11


def test_mark_partial_with_no_listed_audio_is_unknown_unless_the_header_lists_every_track():
    ts = _partial_base()
    ts["container"]["format"], ts["audio"] = "mpegts", []
    rec = facts.mark_partial(ts, probed_bytes=1, real_size=30_000_000_000, real_name="a.ts", coverage="head_tail")
    assert rec["video"]["bitrate_kbps"] is None and rec["video"]["bitrate_source"] == "unknown"
    mkv = _partial_base()
    mkv["audio"] = []
    rec = facts.mark_partial(mkv, probed_bytes=1, real_size=30_000_000_000, real_name="a.mkv", coverage="head")
    assert rec["video"]["bitrate_source"] == "container_minus_audio"


@pytest.mark.parametrize("duration", [None, 0, 0.0])
def test_mark_partial_without_a_duration_has_no_bitrate(duration):
    rec = facts.mark_partial(_partial_base(duration_s=duration), probed_bytes=1, real_size=5000, real_name="a.mkv", coverage="head")
    assert rec["container"]["overall_bitrate_kbps"] is None and rec["video"]["bitrate_kbps"] is None


# ---- mark_partial, fix round 1 ----

def test_mark_partial_survives_a_real_size_too_large_for_a_float():
    rec = facts.mark_partial(_partial_base(), probed_bytes=1, real_size=10 ** 400, real_name="a.mkv", coverage="head")
    assert rec["container"]["overall_bitrate_kbps"] is None and rec["video"]["bitrate_kbps"] is None
    assert rec["container"]["size_bytes"] == 10 ** 400


def test_mark_partial_keeps_a_failed_probe_failed():
    base = _partial_base()
    base["source"]["probe_coverage"] = "failed"
    rec = facts.mark_partial(base, probed_bytes=1, real_size=5000, real_name="a.mkv", coverage="head")
    assert rec["source"]["probe_coverage"] == "failed" and rec["source"]["partial"] is True and rec["source"]["real_name"] == "a.mkv"


def test_mark_partial_gives_no_bitrate_for_a_head_only_transport_stream():
    base = _partial_base()
    base["container"]["format"] = "mpegts"
    rec = facts.mark_partial(base, probed_bytes=1024, real_size=30_000_000_000, real_name="a.ts", coverage="head")
    assert rec["container"]["overall_bitrate_kbps"] is None and rec["video"]["bitrate_kbps"] is None
    assert rec["container"]["size_bytes"] == 30_000_000_000
    caveats = rec["source"]["caveats"]
    assert len(caveats) == 3 and caveats[0] == facts.PARTIAL_CAVEATS["head"]
    assert "transport stream" in caveats[1] and "bitrate is unknown" in caveats[1] and "not verified" not in caveats[1]
    assert caveats[2] == "HDR10+ and Dolby Vision were read from the first frames only"


def test_mark_partial_keeps_the_bitrate_of_a_head_tail_transport_stream_and_of_other_containers():
    ts = _partial_base()
    ts["container"]["format"] = "mpegts"
    rec = facts.mark_partial(ts, probed_bytes=1, real_size=30_000_000_000, real_name="a.ts", coverage="head_tail")
    assert rec["container"]["overall_bitrate_kbps"] == 33333 and "not verified" in rec["source"]["caveats"][1]
    mp4 = _partial_base()
    mp4["container"]["format"] = "mp4"
    rec = facts.mark_partial(mp4, probed_bytes=1, real_size=30_000_000_000, real_name="a.mp4", coverage="head")
    assert rec["container"]["overall_bitrate_kbps"] == 33333


# ---- QA round 2026-12-14 (E2): video bitrate is never the container total (M03, D2, D1, M07) ----

def _qa_probe(video_kbps=None, audio_kbps=(768,), transfer="bt709", duration=1000.0):
    return {"format_name": "matroska", "duration": duration,
            "video": [{"codec": "hevc", "width": 3840, "height": 2160, "fps": 24.0, "color_transfer": transfer, "bitrate_kbps": video_kbps}],
            "audio": [{"index": i + 1, "codec": "eac3", "channels": 6, "language": "eng", "bitrate_kbps": k} for i, k in enumerate(audio_kbps)],
            "subtitle": []}


def test_local_file_without_a_video_rate_gets_total_minus_audio_marked_estimate():
    rec = facts.record_from_probe("a.mkv", _qa_probe(), size_bytes=1_250_000_000)          # 10000 kb/s total
    assert rec["container"]["overall_bitrate_kbps"] == 10000
    assert rec["video"]["bitrate_kbps"] == 9232 and rec["video"]["bitrate_source"] == "container_minus_audio"


def test_local_file_with_an_unknown_audio_rate_has_an_unknown_video_rate():
    rec = facts.record_from_probe("a.mkv", _qa_probe(audio_kbps=(768, None)), size_bytes=1_250_000_000)
    assert rec["video"]["bitrate_kbps"] is None and rec["video"]["bitrate_source"] == "unknown"
    rec = facts.record_from_probe("a.mkv", _qa_probe(audio_kbps=(20000,)), size_bytes=1_250_000_000)   # audio larger than the total
    assert rec["video"]["bitrate_kbps"] is None and rec["video"]["bitrate_source"] == "unknown"


def test_a_stream_rate_is_kept_as_is():
    rec = facts.record_from_probe("a.mkv", _qa_probe(video_kbps=24200), size_bytes=3_125_000_000)
    assert rec["video"]["bitrate_kbps"] == 24200 and rec["video"]["bitrate_source"] == "stream"


def test_a_stated_rate_above_the_whole_files_rate_is_a_wrong_label():
    """The Sixth Sense, GalaxyRG: the label says 22857 kb/s, the whole file has 3001."""
    probe = _qa_probe(video_kbps=22857, audio_kbps=(384,), duration=6443.48)
    rec = facts.record_from_probe("a.mkv", probe, size_bytes=2_417_340_666)
    assert rec["video"]["bitrate_kbps"] == 2617 and rec["video"]["bitrate_source"] == "container_minus_audio"
    head = facts.record_from_probe("a.mkv", probe, size_bytes=1024, whole_file=False)
    assert head["video"]["bitrate_kbps"] == 22857                                                   # a head proves nothing yet
    rec = facts.mark_partial(head, probed_bytes=1024, real_size=2_417_340_666, real_name="b.mkv", coverage="head")
    assert rec["video"]["bitrate_kbps"] == 2617 and rec["video"]["bitrate_source"] == "container_minus_audio"


def test_a_true_label_of_a_partial_file_is_kept():
    head = facts.record_from_probe("a.mkv", _qa_probe(video_kbps=9232), size_bytes=1024, whole_file=False)
    rec = facts.mark_partial(head, probed_bytes=1024, real_size=1_250_000_000, real_name="b.mkv", coverage="head")
    assert rec["video"]["bitrate_kbps"] == 9232 and rec["video"]["bitrate_source"] == "stream"


def test_a_cached_record_with_an_impossible_rate_is_read_again(tmp_path):
    from videosuite.pipeline import load_or_build_record
    film = tmp_path / "a.mkv"
    film.write_bytes(b"x" * 1000)
    st, built = film.stat(), []

    def build(path, kbps):
        built.append(kbps)
        rec = facts.record_from_probe(path, _qa_probe(transfer="bt709"), size_bytes=st.st_size, mtime_ns=st.st_mtime_ns)
        rec["container"]["overall_bitrate_kbps"] = 3001
        rec["video"].update(codec="h264", bitrate_kbps=kbps, bitrate_source="stream")
        return rec

    load_or_build_record(str(film), lambda p: build(p, 22857), tmp_path / "c")
    assert load_or_build_record(str(film), lambda p: build(p, 2617), tmp_path / "c")["video"]["bitrate_kbps"] == 2617
    assert load_or_build_record(str(film), lambda p: build(p, 1), tmp_path / "c")["video"]["bitrate_kbps"] == 2617
    assert built == [22857, 2617]


def test_a_wrong_dolby_digital_label_gives_way_to_the_sounds_own_rate():
    from remux_planner import _audio_kbps
    assert _audio_kbps("eac3", "4607985", "384000") == 384
    assert _audio_kbps("eac3", "768000", "768000") == 768 and _audio_kbps("eac3", "1536000", "1024000") == 1536
    assert _audio_kbps("dts", "4200000", "1509000") == 4200 and _audio_kbps("truehd", "4200000", None) == 4200
    assert _audio_kbps("aac", None, "256000") == 256


def test_mark_partial_subtracts_known_audio_from_the_real_total():
    rec = facts.record_from_probe("a.mkv", _qa_probe(duration=8700.65), size_bytes=1024)
    rec = facts.mark_partial(rec, probed_bytes=1024, real_size=13_687_435_930, real_name="b.mkv", coverage="head")
    assert rec["video"]["bitrate_kbps"] == 11817 and rec["video"]["bitrate_source"] == "container_minus_audio"
    rec = facts.record_from_probe("a.mkv", _qa_probe(duration=8700.65, audio_kbps=(None,)), size_bytes=1024)
    rec = facts.mark_partial(rec, probed_bytes=1024, real_size=13_687_435_930, real_name="b.mkv", coverage="head")
    assert rec["video"]["bitrate_kbps"] is None and rec["video"]["bitrate_source"] == "unknown"


def test_partial_sdr_has_no_hdr10plus_caveat_but_hdr_keeps_it():
    sdr = facts.mark_partial(facts.record_from_probe("a.mkv", _qa_probe(), size_bytes=1024), probed_bytes=1024, real_size=10**9, real_name="b.mkv", coverage="head")
    assert len(sdr["source"]["caveats"]) == 2 and not any("HDR10+" in c for c in sdr["source"]["caveats"])
    pq = facts.mark_partial(facts.record_from_probe("a.mkv", _qa_probe(transfer="smpte2084"), size_bytes=1024), probed_bytes=1024, real_size=10**9, real_name="b.mkv", coverage="head")
    assert any("HDR10+" in c for c in pq["source"]["caveats"])


def test_record_keeps_the_transfer_only_when_it_was_read():
    assert facts.record_from_probe("a.mkv", _qa_probe(transfer="bt709"), size_bytes=1)["video"]["color_transfer"] == "bt709"
    assert "color_transfer" not in facts.record_from_probe("a.mkv", _qa_probe(transfer=""), size_bytes=1)["video"]


def test_bps_eng_tag_is_read_as_the_stream_rate():
    from remux_planner import _bps_tag
    assert _bps_tag({"BPS-eng": "24200000"}) == "24200000"
    assert _bps_tag({"bps": "5", "BPS-eng": "9"}) == "5"
    assert _bps_tag({"title": "x"}) is None and _bps_tag(None) is None
