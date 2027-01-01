import json

import remux_planner


class _Proc:
    returncode = 0

    def __init__(self, out):
        self.stdout = out


def test_probe_file_exposes_playback_fields(monkeypatch):
    data = {
        "format": {"duration": "10.0", "size": "1000", "format_name": "matroska,webm"},
        "streams": [
            {"index": 0, "codec_type": "video", "codec_name": "hevc", "profile": "Main 10", "level": 153,
             "width": 3840, "height": 2160, "r_frame_rate": "24000/1001", "pix_fmt": "yuv420p10le",
             "color_transfer": "smpte2084", "color_primaries": "bt2020", "color_space": "bt2020nc",
             "bits_per_raw_sample": "10"},
            {"index": 1, "codec_type": "audio", "codec_name": "truehd", "profile": "Dolby TrueHD + Dolby Atmos",
             "channels": 8, "tags": {"language": "eng"}},
            {"index": 2, "codec_type": "subtitle", "codec_name": "hdmv_pgs_subtitle"},
        ],
    }
    monkeypatch.setattr(remux_planner, "_ffprobe_exe", lambda: "ffprobe")
    monkeypatch.setattr(remux_planner, "run_bounded", lambda *a, **k: _Proc(json.dumps(data)))
    out = remux_planner.probe_file(r"C:\x.mkv")
    assert out["format_name"] == "matroska,webm"
    v = out["video"][0]
    assert (v["profile"], v["level"], v["color_transfer"], v["bit_depth"]) == ("Main 10", 153, "smpte2084", 10)
    assert v["color_primaries"] == "bt2020" and v["color_space"] == "bt2020nc"
    assert out["audio"][0]["profile"] == "Dolby TrueHD + Dolby Atmos"
    assert out["subtitle"][0]["codec"] == "hdmv_pgs_subtitle"
    assert v["width"] == 3840 and out["audio"][0]["channels"] == 8      # existing keys untouched


def test_probe_file_missing_new_fields_are_safe(monkeypatch):
    data = {"format": {}, "streams": [{"index": 0, "codec_type": "video", "codec_name": "h264", "width": 1280,
                                       "height": 720, "r_frame_rate": "25/1"}]}
    monkeypatch.setattr(remux_planner, "_ffprobe_exe", lambda: "ffprobe")
    monkeypatch.setattr(remux_planner, "run_bounded", lambda *a, **k: _Proc(json.dumps(data)))
    v = remux_planner.probe_file("y.mp4")["video"][0]
    assert v["profile"] == "" and v["color_transfer"] == "" and v["bit_depth"] is None


def test_real_hevc_probe_has_no_bits_per_raw_sample_so_the_pix_fmt_gives_the_depth(monkeypatch):
    # real ffprobe never emits bits_per_raw_sample for HEVC; pix_fmt carries the depth
    from videosuite.facts import record_from_probe
    data = {"format": {"duration": "10.0", "size": "1000", "format_name": "matroska,webm"},
            "streams": [{"index": 0, "codec_type": "video", "codec_name": "hevc", "profile": "Main 10", "level": 153, "width": 3840,
                         "height": 2160, "r_frame_rate": "24000/1001", "pix_fmt": "yuv420p10le", "color_transfer": "smpte2084"}]}
    monkeypatch.setattr(remux_planner, "_ffprobe_exe", lambda: "ffprobe")
    monkeypatch.setattr(remux_planner, "run_bounded", lambda *a, **k: _Proc(json.dumps(data)))
    probe = remux_planner.probe_file("z.mkv")
    assert probe["video"][0]["bit_depth"] is None and probe["video"][0]["pix_fmt"] == "yuv420p10le"
    assert record_from_probe("z.mkv", probe)["video"]["bit_depth"] == 10
