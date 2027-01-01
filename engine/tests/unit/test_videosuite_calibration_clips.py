"""Contract tests for the small, isolated calibration clip builder."""
import json
import subprocess
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

from videosuite.calibration import clips
from videosuite.calibration.catalogue import load_catalogue


def facts(recipe):
    video = {"codec_type": "video", "codec_name": "av1" if recipe == "av1" else "hevc" if recipe.startswith("dv_") else "h264", "width": 640, "height": 360}
    if recipe.startswith("dv_"):
        video["side_data_list"] = [{"side_data_type": "DOVI configuration record", "dv_profile": 8, "dv_level": 1, "dv_bl_signal_compatibility_id": 1, "rpu_present_flag": 1, "bl_present_flag": 1, "el_present_flag": 0}]
    streams = [video]
    if recipe in ("opus", "pcm", "truehd_only"):
        streams.append({"codec_type": "audio", "codec_name": {"opus": "opus", "pcm": "pcm_s24le", "truehd_only": "truehd"}[recipe], "channels": 6})
    count = 38 if recipe == "subtitles_38" else 1 if recipe in ("srt_mkv", "mov_text_mp4") else 0
    streams.extend({"codec_type": "subtitle", "codec_name": "mov_text" if recipe == "mov_text_mp4" else "subrip"} for _ in range(count))
    return {"streams": streams, "format": {"duration": "8.0", "format_name": "mov,mp4,m4a,3gp,3g2,mj2" if recipe.endswith("mp4") else "matroska,webm"}}


def fake_runner(recipe, calls, fail=None):
    def run(argv, **kwargs):
        calls.append((argv, kwargs))
        assert isinstance(argv, list) and all(isinstance(x, str) for x in argv)
        assert not kwargs.get("shell", False)
        if fail == "timeout":
            raise subprocess.TimeoutExpired(argv, 1)
        if fail == "exit":
            return SimpleNamespace(returncode=1, stdout="", stderr="encoder unavailable")
        if "-show_streams" in argv:
            return SimpleNamespace(returncode=0, stdout=json.dumps({} if fail == "verify" else facts(recipe)), stderr="")
        Path(argv[-1]).write_bytes(b"clip")
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    return run


def test_catalogue_ids():
    assert set(clips.recipe_ids()) == {t["source"]["recipe"] for t in load_catalogue()["tests"] if t["source"]["kind"] == "invented"}


@pytest.mark.parametrize("recipe", ["av1", "dv_p8_1_mkv", "dv_p8_1_mp4", "mov_text_mp4", "opus", "pcm", "srt_mkv", "subtitles_38", "truehd_only"])
def test_steps_are_pure_and_build_stages_are_injected(tmp_path, recipe):
    out = tmp_path / ("тест & %.mp4" if recipe.endswith("mp4") else "тест & %.mkv")
    work = tmp_path / "private"
    steps = clips.recipe_steps(recipe, out, work)
    assert not work.exists() and not out.exists()
    assert clips.tools_for(recipe) == (["ffmpeg", "dovi_tool"] if recipe.startswith("dv_") else ["ffmpeg"])
    for argv in steps:
        assert isinstance(argv, list) and all(isinstance(x, str) for x in argv)
        for arg in argv[1:]:
            if Path(arg).is_absolute():
                assert Path(arg).is_relative_to(tmp_path)
    calls, boxes = [], []
    def writer(src, dst, box):
        boxes.append(box)
        dst.write_bytes(src.read_bytes())
    assert clips.build_clip(recipe, out, runner=fake_runner(recipe, calls), which=lambda tool: tool, box_writer=writer, log=lambda _: None) == out
    assert out.read_bytes() == b"clip"
    assert len(calls) == len(steps) + 1
    assert len(boxes) == int(recipe.startswith("dv_"))
    assert list(tmp_path.iterdir()) == [out]
    assert calls[-1][0][-1] != str(out)  # verified privately before publication


@pytest.mark.parametrize("missing", ["ffmpeg", "ffprobe", "dovi_tool"])
def test_missing_tool_preflight(tmp_path, missing):
    calls = []
    with pytest.raises(clips.ClipUnavailable, match=missing):
        clips.build_clip("dv_p8_1_mkv", tmp_path / "x.mkv", which=lambda tool: None if tool == missing else tool, runner=lambda *a, **k: calls.append(a))
    assert calls == [] and list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("failure", ["exit", "timeout", "verify"])
def test_failure_cleans_private_files(tmp_path, failure):
    with pytest.raises(clips.ClipUnavailable):
        clips.build_clip("av1", tmp_path / "x.mkv", which=lambda tool: tool, runner=fake_runner("av1", [], failure), log=lambda _: None)
    assert list(tmp_path.iterdir()) == []


def test_existing_output_and_unknown_recipe(tmp_path):
    out = tmp_path / "x.mkv"
    out.write_bytes(b"owner")
    with pytest.raises(clips.ClipUnavailable, match="exist"):
        clips.build_clip("av1", out, runner=lambda *a, **k: pytest.fail("ran"))
    assert out.read_bytes() == b"owner"
    with pytest.raises(clips.ClipUnavailable, match="recipe"):
        clips.recipe_steps("unknown", out, tmp_path)


@pytest.mark.parametrize("recipe,mutate", [
    ("truehd_only", lambda f: f["streams"].append(dict(f["streams"][1]))),
    ("opus", lambda f: f["streams"][1].update(channels=2)),
    ("subtitles_38", lambda f: f["streams"].pop()),
    ("dv_p8_1_mp4", lambda f: f["streams"][0].pop("side_data_list")),
    ("dv_p8_1_mkv", lambda f: f["format"].update(format_name="mp4")),
    ("av1", lambda f: f["format"].update(duration="1")),
])
def test_verification_rejects_wrong_facts(tmp_path, recipe, mutate):
    data = facts(recipe)
    mutate(data)
    base = fake_runner(recipe, [])
    def run(argv, **kw):
        result = base(argv, **kw)
        if "-show_streams" in argv:
            result.stdout = json.dumps(data)
        return result
    with pytest.raises(clips.ClipUnavailable):
        clips.build_clip(recipe, tmp_path / "x", runner=run, which=lambda tool: tool, box_writer=lambda src, dst, box: dst.write_bytes(b"clip"), log=lambda _: None)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("stage", range(6))
def test_dv_late_failure_cleans_every_stage(tmp_path, stage):
    base = fake_runner("dv_p8_1_mkv", [])
    calls = []
    def run(argv, **kw):
        calls.append(argv)
        if len(calls) - 1 == stage:
            return SimpleNamespace(returncode=1, stdout="", stderr="stage failure")
        return base(argv, **kw)
    with pytest.raises(clips.ClipUnavailable, match="stage failure"):
        clips.build_clip("dv_p8_1_mkv", tmp_path / "x.mkv", runner=run, which=lambda tool: tool,
                         box_writer=lambda src, dst, box: dst.write_bytes(b"clip"), log=lambda _: None)
    assert list(tmp_path.iterdir()) == []


def test_box_writer_failure_cleans_private_files(tmp_path):
    def broken(*args):
        raise ValueError("corrupt box")
    with pytest.raises(clips.ClipUnavailable, match="corrupt box"):
        clips.build_clip("dv_p8_1_mp4", tmp_path / "x.mp4", runner=fake_runner("dv_p8_1_mp4", []),
                         which=lambda tool: tool, box_writer=broken, log=lambda _: None)
    assert list(tmp_path.iterdir()) == []


def test_publication_does_not_replace_concurrent_file(tmp_path):
    out = tmp_path / "x.mkv"
    base = fake_runner("av1", [])
    def run(argv, **kw):
        if "-show_streams" in argv:
            out.write_bytes(b"concurrent owner")
        return base(argv, **kw)
    with pytest.raises(clips.ClipUnavailable):
        clips.build_clip("av1", out, runner=run, which=lambda tool: tool, log=lambda _: None)
    assert list(tmp_path.iterdir()) == [out]
    assert out.read_bytes() == b"concurrent owner"


def test_vendored_box_preserves_media_and_grows_ancestors(tmp_path):
    def box(kind, payload):
        return struct.pack(">I", len(payload) + 8) + kind + payload
    sample = box(b"hvc1", bytes(78))
    tree = box(b"stsd", bytes(4) + struct.pack(">I", 1) + sample)
    for kind in (b"stbl", b"minf", b"mdia", b"trak", b"moov"):
        tree = box(kind, tree)
    media = box(b"mdat", b"media unchanged")
    src, dst = tmp_path / "plain.mp4", tmp_path / "dv.mp4"
    src.write_bytes(media + tree)
    record = clips._dv_box()
    clips.add_dv_config_box(src, dst, record)
    result = dst.read_bytes()
    assert result[:len(media)] == media
    assert len(result) == len(media + tree) + len(record)
    assert result.endswith(record)
    assert struct.unpack_from(">I", result, len(media))[0] == len(tree) + len(record)
    assert src.read_bytes() == media + tree
    src.write_bytes(tree + media)
    with pytest.raises(ValueError, match="moov after mdat"):
        clips.add_dv_config_box(src, dst, record)
