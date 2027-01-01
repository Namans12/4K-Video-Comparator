"""Excerpt safety, catalogue selection, and preservation contracts (no owner media)."""
import copy
import math
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from videosuite.calibration import excerpt as ex
from videosuite.calibration.catalogue import load_catalogue
from videosuite.record import new_record


def record(path="source.mkv", size=1000):
    rec = new_record(path, size)
    rec["container"].update(format="matroska", duration_s=100, overall_bitrate_kbps=8000)
    rec["video"].update(codec="h264", profile="High")
    rec["audio"] = [
        dict(index=1, codec="aac", profile="LC", lang="eng", default=False, object_audio="none"),
        dict(index=2, codec="ac3", profile="", lang="hin", default=True, object_audio="none"),
    ]
    rec["subtitles"] = [dict(index=3, format="subrip"), dict(index=4, format="subrip")]
    return rec


DOVI = dict(side_data_type="DOVI configuration record", dv_version_major=1, dv_version_minor=0,
            dv_profile=8, dv_level=1, rpu_present_flag=1, el_present_flag=0,
            bl_present_flag=1, dv_bl_signal_compatibility_id=1)


def facts(duration=45, dv=False):
    video = dict(index=0, codec_type="video", codec_name="h264", profile="High")
    if dv:
        video["side_data_list"] = [dict(DOVI)]
    return {"streams": [video,
            dict(index=1, codec_type="audio", codec_name="aac", profile="LC", tags={"language": "eng"}, disposition={"default": 0}),
            dict(index=2, codec_type="audio", codec_name="ac3", tags={"language": "hin"}, disposition={"default": 1}),
            dict(index=3, codec_type="subtitle", codec_name="subrip"),
            dict(index=4, codec_type="subtitle", codec_name="subrip")],
            "format": {"duration": str(duration)}}


@pytest.mark.parametrize("duration,kbps,target,cap,expected", [
    (100, 8000, 45, ex.MAX_EXCERPT_BYTES, (40, 45)),
    (20, 8000, 45, ex.MAX_EXCERPT_BYTES, (8, 12)),
    (10, 8000, 45, ex.MAX_EXCERPT_BYTES, (4, 6)),
    (100, 8000, 3, ex.MAX_EXCERPT_BYTES, (40, 10)),
    (100, 8000, 45, 8_000_000, (40, 6.4)),
    (100, 8000, 45, 2_000_000, None),
    (100, 8000, 45, 1_999_999, None),
    (3, 8000, 45, ex.MAX_EXCERPT_BYTES, None),
    (100, 8000, 45, 50_000_000, (40, 40)),
    (100, 800_000, 45, ex.MAX_EXCERPT_BYTES, (40, 0.8 * ex.MAX_EXCERPT_BYTES / 100_000_000)),
])
def test_window_cap_precedes_floor_and_end(duration, kbps, target, cap, expected):
    rec = record()
    rec["container"].update(duration_s=duration, overall_bitrate_kbps=kbps)
    actual = ex.excerpt_window(rec, target_s=target, max_bytes=cap)
    assert actual == expected
    if actual:
        start, length = actual
        assert start + length <= duration
        assert length * kbps * 1000 / 8 <= cap


@pytest.mark.parametrize("field", ["duration_s", "overall_bitrate_kbps"])
@pytest.mark.parametrize("value", [None, 0, -1, math.nan, math.inf, "unknown", True])
def test_window_unknown_facts_are_unavailable(field, value):
    rec = record()
    rec["container"][field] = value
    assert ex.excerpt_window(rec) is None


def test_command_is_argument_list_with_hard_stop(tmp_path):
    src, dst = tmp_path / "source & % Кирилл.mkv", tmp_path / "out" / "cut & %.mkv"
    cmd = ex.excerpt_command(src, dst, 40, 45, max_bytes=12345, ffmpeg="ffmpeg-custom")
    assert cmd[0] == "ffmpeg-custom" and all(isinstance(x, str) for x in cmd)
    assert cmd.index("-ss") < cmd.index("-i")
    for option, value in [("-i", str(src)), ("-map", "0"), ("-c", "copy"),
                          ("-avoid_negative_ts", "make_zero"), ("-fs", "12345")]:
        assert cmd[cmd.index(option) + 1] == value
    assert "-n" in cmd and cmd[-1] == str(dst)


@pytest.mark.parametrize("suffix", [".mp4", ".m4v", ".mov", ".MP4", ".mkv"])
def test_command_preserves_dovi_for_destination_container(tmp_path, suffix):
    src = tmp_path / "source.mkv"
    dst = tmp_path / "out" / ("cut" + suffix)
    expected = [
        "ffmpeg-custom", "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
        "-ss", "40", "-i", str(src), "-t", "45", "-map", "0", "-c", "copy",
        "-avoid_negative_ts", "make_zero", "-fs", "12345",
    ]
    if suffix != ".mkv":
        expected += ["-strict", "unofficial"]
    expected.append(str(dst))
    assert ex.excerpt_command(src, dst, 40, 45, max_bytes=12345,
                              ffmpeg="ffmpeg-custom") == expected


@pytest.mark.parametrize("destination", ["source", "sibling", "existing"])
def test_output_preflight_preserves_existing_files(tmp_path, destination):
    src = tmp_path / "input" / "source.mkv"
    src.parent.mkdir()
    src.write_bytes(b"owner")
    out = tmp_path / "out"
    out.mkdir()
    dst = {"source": src, "sibling": src.with_name("other.mkv"), "existing": out / "exists.mkv"}[destination]
    if destination == "existing":
        dst.write_bytes(b"owner")
    with pytest.raises(ex.ExcerptUnavailable):
        ex.excerpt_command(src, dst, 0, 10)
    with pytest.raises(ex.ExcerptUnavailable):
        ex.cut_excerpt(src, dst, (0, 10), record(), runner=lambda *a, **k: pytest.fail("ran"), disk_free=lambda _: 10**12)
    assert src.read_bytes() == b"owner"
    if destination == "existing":
        assert dst.read_bytes() == b"owner"


def test_source_smallest_ties_and_unknown_size():
    records = [record("z.mkv", 10), record("a.mkv", 10), record("small.mkv", 1), record("unknown.mkv", None)]
    records[2]["audio"] = []
    chosen = ex.select_source(records, {"audio_codec": "aac", "min_audio_tracks": 2})
    assert chosen is records[1]
    assert ex.select_source(records, {"audio_codec": "flac"}) is None
    assert ex.select_source(records, {"typo": True}) is None


@pytest.mark.parametrize("selector", [
    {"audio_codec": "ac3"}, {"audio_default_codec": "ac3"}, {"default_audio_codec": "ac3"},
    {"container": "matroska"}, {"subtitle_format": "subrip"}, {"subtitle_codec": "subrip"},
    {"hdr_key": "sdr"}, {"min_audio_tracks": 2}, {"object_audio": "none"},
])
def test_interface_selectors(selector):
    rec = record()
    assert ex.select_source([rec], selector) is rec


def test_audio_selectors_must_match_the_same_track():
    rec = record()
    rec["audio"][0].update(codec="eac3", object_audio="atmos", profile="Dolby Atmos")
    assert ex.select_source([rec], {"audio_codec": "eac3", "atmos": True, "default": True}) is None
    rec["audio"][0]["default"] = True
    assert ex.select_source([rec], {"audio_codec": "eac3", "atmos": True, "default": True}) is rec
    assert ex.select_source([rec], {"audio_codec": "ac3", "profile": "Dolby Atmos"}) is None


def test_default_and_compatibility_selectors():
    rec = record()
    rec["audio"][1]["codec"] = "truehd"
    selector = {"default_audio_codec": "truehd", "compatibility_audio": True}
    assert ex.select_source([rec], selector) is rec
    rec["audio"][0]["codec"] = "flac"
    assert ex.select_source([rec], selector) is None


@pytest.mark.parametrize("container,profile,accepted", [
    ("matroska", "DTS", True), ("matroska", "DTS-HD MA", True),
    ("mp4", "DTS", False), ("mp4", "DTS-HD MA", False),
])
def test_compatibility_audio_respects_dts_container_support(container, profile, accepted):
    rec = record()
    rec["container"]["format"] = container
    rec["audio"][0].update(codec="dts", profile=profile)
    rec["audio"][1]["codec"] = "truehd"
    chosen = ex.select_source([rec], {"default_audio_codec": "truehd", "compatibility_audio": True})
    assert chosen is (rec if accepted else None)


def test_dts_profile_uses_playback_audio_key():
    rec = record()
    rec["audio"][0].update(codec="dts", profile="DTS-HD MA")
    assert ex.select_source([rec], {"audio_codec": "dts_hd", "profile": "DTS-HD MA"}) is rec


def test_verified_dv_selection_never_uses_fel_fallback():
    rec = record()
    dv = rec["hdr"]["dolby_vision"]
    dv.update(status="ok", profile=7, el_present=True)
    assert ex.select_source([rec], {"el_type": "FEL"}) is None
    assert ex.select_source([rec], {"dv_profile": 7, "verify_el": True}) is None
    dv["el_type"] = "FEL"
    assert ex.select_source([rec], {"el_type": "FEL"}) is rec
    assert ex.select_source([rec], {"dv_profile": 7, "verify_el": True}) is rec
    dv["status"] = "unknown"
    assert ex.select_source([rec], {"el_type": "FEL"}) is None


def test_verified_hdr10plus_selection():
    rec = record()
    rec["hdr"]["formats"] = ["hdr10plus"]
    assert ex.select_source([rec], {"hdr10plus_verified": True}) is None
    assert ex.select_source([rec], {"hdr10plus": True, "verified": True}) is None
    rec["hdr"]["hdr10plus"]["status"] = "confirmed"
    assert ex.select_source([rec], {"hdr10plus_verified": True}) is rec
    assert ex.select_source([rec], {"hdr10plus": True, "verified": True}) is rec


def test_every_bundled_selector_key_is_supported():
    keys = {key for t in load_catalogue()["tests"] if t["source"]["kind"] == "excerpt"
            for key in t["source"]["selector"]}
    interface = {"audio_codec", "audio_default_codec", "object_audio", "hdr_key", "el_type",
                 "hdr10plus_verified", "container", "subtitle_format", "min_audio_tracks"}
    assert keys | interface == ex.SUPPORTED_SELECTOR_KEYS


@pytest.fixture
def cutting(tmp_path):
    source = tmp_path / "input" / "source.mkv"
    source.parent.mkdir()
    source.write_bytes(b"owner source")
    destination = tmp_path / "out" / "cut.mkv"
    destination.parent.mkdir()
    calls, data = [], facts()
    def run(argv, **kwargs):
        calls.append((argv, kwargs))
        Path(argv[-1]).write_bytes(b"excerpt")
        return SimpleNamespace(returncode=0, stderr="")
    def probe(path):
        return facts(100) if path == source else copy.deepcopy(data)
    return source, destination, record(str(source)), calls, data, run, probe


def test_cut_verified_file_and_harness_injection(cutting):
    src, dst, rec, calls, data, run, probe = cutting
    frees = []
    def free(path):
        frees.append(path)
        return ex.MAX_EXCERPT_BYTES
    assert ex.cut_excerpt(src, dst, (40, 45), rec, runner=run, probe=probe,
                          dovi_check=lambda _: pytest.fail("non-DV check"), disk_free=free, timeout=123) == dst
    assert frees == [dst.parent]
    assert dst.read_bytes() == b"excerpt" and src.read_bytes() == b"owner source"
    assert calls[0][1]["timeout"] == 123 and not calls[0][1].get("shell", False)
    assert list(dst.parent.iterdir()) == [dst]


@pytest.mark.parametrize("mutate", [
    lambda f: f["streams"][0].update(codec_name="hevc"),
    lambda f: f["streams"][0].update(profile="Main"),
    lambda f: f["streams"].pop(1),
    lambda f: f["streams"].insert(1, dict(f["streams"][1])),
    lambda f: f["streams"].__setitem__(slice(1, 3), list(reversed(f["streams"][1:3]))),
    lambda f: f["streams"][1]["tags"].update(language="fra"),
    lambda f: f["streams"][2]["disposition"].update(default=0),
    lambda f: f["streams"][1].update(codec_name="mp3"),
    lambda f: f["streams"].pop(),
    lambda f: f["format"].update(duration="40.49"),
    lambda f: f["format"].update(duration="nan"),
    lambda f: f.clear(),
])
def test_cut_rejects_mismatches_and_removes_output(cutting, mutate):
    src, dst, rec, calls, data, run, probe = cutting
    mutate(data)
    with pytest.raises(ex.ExcerptUnavailable):
        ex.cut_excerpt(src, dst, (40, 45), rec, runner=run, probe=probe, disk_free=lambda _: 10**12)
    assert not dst.exists() and list(dst.parent.iterdir()) == []


@pytest.mark.parametrize("duration,accepted", [(40.5, True), (40.4999, False)])
def test_truncation_threshold(cutting, duration, accepted):
    src, dst, rec, calls, data, run, probe = cutting
    data["format"]["duration"] = str(duration)
    if accepted:
        ex.cut_excerpt(src, dst, (40, 45), rec, runner=run, probe=probe, disk_free=lambda _: 10**12)
    else:
        with pytest.raises(ex.ExcerptUnavailable, match="duration|truncat"):
            ex.cut_excerpt(src, dst, (40, 45), rec, runner=run, probe=probe, disk_free=lambda _: 10**12)
        assert not dst.exists()


@pytest.mark.parametrize("failure", ["oversize", "empty", "exit", "timeout", "probe", "low_space"])
def test_cut_failure_cleanup_and_hard_cap(cutting, failure):
    src, dst, rec, calls, data, base_run, probe = cutting
    def run(argv, **kw):
        result = base_run(argv, **kw)
        if failure == "oversize":
            Path(argv[-1]).write_bytes(b"x" * 101)
        if failure == "empty":
            Path(argv[-1]).write_bytes(b"")
        if failure == "exit":
            result.returncode, result.stderr = 1, "ffmpeg error"
        if failure == "timeout":
            raise subprocess.TimeoutExpired(argv, 1)
        return result
    def checked_probe(path):
        if failure == "probe":
            raise ValueError("bad probe")
        return probe(path)
    with pytest.raises(ex.ExcerptUnavailable):
        ex.cut_excerpt(src, dst, (40, 45), rec, runner=run, probe=checked_probe,
                       disk_free=lambda _: 99 if failure == "low_space" else 10**12, max_bytes=100)
    assert not dst.exists() and list(dst.parent.iterdir()) == []
    if failure == "low_space":
        assert calls == []


@pytest.mark.parametrize("failure", [None, "config", "no_config", "source_no_config", "rpu", "missing_tool"])
def test_dv_requires_equal_configuration_and_extractable_rpus(cutting, failure):
    src, dst, rec, calls, data, run, base_probe = cutting
    rec["hdr"]["dolby_vision"].update(status="ok", profile=8, sub_profile="8.1", base_layer="hdr10")
    data["streams"][0]["side_data_list"] = [dict(DOVI)]
    if failure == "config":
        data["streams"][0]["side_data_list"][0]["dv_level"] = 2
    if failure == "no_config":
        data["streams"][0].pop("side_data_list")
    def probe(path):
        result = base_probe(path)
        if path == src:
            result['streams'][0]['side_data_list'] = [dict(DOVI)]
        if failure == "source_no_config" and path == src:
            result["streams"][0].pop("side_data_list")
        return result
    checked = []
    def dovi(path):
        checked.append(path)
        if failure == "missing_tool":
            raise FileNotFoundError("dovi_tool")
        return failure != "rpu"
    kwargs = dict(runner=run, probe=probe, dovi_check=dovi, disk_free=lambda _: 10**12)
    if failure is None:
        assert ex.cut_excerpt(src, dst, (40, 45), rec, **kwargs) == dst
        assert len(checked) == 1
    else:
        with pytest.raises(ex.ExcerptUnavailable):
            ex.cut_excerpt(src, dst, (40, 45), rec, **kwargs)
        assert not dst.exists() and list(dst.parent.iterdir()) == []


def test_missing_default_dovi_tool_is_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(ex.shutil, "which", lambda _: None)
    with pytest.raises(ex.ExcerptUnavailable, match="dovi_tool"):
        ex.default_dovi_check(tmp_path / "excerpt.mkv")


def test_remux_window_reserves_twenty_percent():
    rec = record()
    rec['container']['overall_bitrate_kbps'] = 85_000
    _, length = ex.excerpt_window(rec)
    assert 10 <= length < 45
    assert length * 85_000 * 125 <= 0.8 * ex.MAX_EXCERPT_BYTES


@pytest.mark.parametrize('failure', [None, 'config', 'rpu', 'video_count'])
def test_source_probe_controls_dv_and_video_preservation(cutting, failure):
    src, dst, rec, calls, data, run, base_probe = cutting
    data['streams'][0]['side_data_list'] = [dict(DOVI)]
    def probe(path):
        result = base_probe(path)
        if path == src:
            result['streams'][0]['side_data_list'] = [dict(DOVI)]
            if failure == 'video_count':
                result['streams'].append(dict(result['streams'][0]))
        elif failure == 'config':
            result['streams'][0].pop('side_data_list')
        return result
    checked = []
    def dovi(path):
        checked.append(path)
        return failure != 'rpu'
    kwargs = dict(runner=run, probe=probe, dovi_check=dovi, disk_free=lambda _: 10**12)
    if failure is None:
        ex.cut_excerpt(src, dst, (40, 45), rec, **kwargs)
        assert len(checked) == 1
    else:
        with pytest.raises(ex.ExcerptUnavailable):
            ex.cut_excerpt(src, dst, (40, 45), rec, **kwargs)
        assert not dst.exists() and list(dst.parent.iterdir()) == []


def test_video_count_checked_without_dv_configuration(cutting):
    src, dst, rec, calls, data, run, base_probe = cutting
    def probe(path):
        result = base_probe(path)
        if path == src:
            result['streams'].append(dict(result['streams'][0]))
        return result
    with pytest.raises(ex.ExcerptUnavailable, match='Video stream count'):
        ex.cut_excerpt(src, dst, (40, 45), rec, runner=run, probe=probe,
                       disk_free=lambda _: 10**12)
    assert not dst.exists() and list(dst.parent.iterdir()) == []
