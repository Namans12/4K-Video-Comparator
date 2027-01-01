"""Opt-in calibration proof using real tools and isolated, tiny generated media.

Run with VIDEOSUITE_E2E=1, VC_RUN_E2E=1 and pytest -rA -s for branch reports.
The CLI has no excerpt-validation command: negative checks exercise its cutter
with real ffmpeg outputs, never fabricated probe JSON or subprocess results.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import pytest

from videosuite import __version__


ROOT = Path(__file__).resolve().parents[2]
DEVICE = "sony_bravia_8_ii"
PLAYER = "builtin_usb"
KEY = f"{DEVICE}/{PLAYER}"
pytestmark = pytest.mark.skipif(
    os.environ.get("VIDEOSUITE_E2E") != "1",
    reason="set VIDEOSUITE_E2E=1 to run tiny real-tool calibration branches",
)


def _write_json(path, document):
    path.write_bytes((json.dumps(document, indent=2) + "\n").encode("utf-8"))


def _snapshot(folder):
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in folder.rglob("*") if p.is_file()}


def _signature(probe):
    streams = probe["streams"]
    return {
        "video": [(s["codec_name"], s.get("profile")) for s in streams
                  if s["codec_type"] == "video"],
        "audio": [(s["codec_name"], s.get("tags", {}).get("language", ""),
                   s["disposition"]["default"]) for s in streams
                  if s["codec_type"] == "audio"],
        "subtitles": [s["codec_name"] for s in streams if s["codec_type"] == "subtitle"],
    }


@pytest.fixture(scope="module")
def calibration(tmp_path_factory):
    missing = [name for name in ("ffmpeg", "ffprobe") if not shutil.which(name)]
    if missing:
        pytest.skip("calibration branches unavailable: missing " + ", ".join(missing))
    started = time.monotonic()
    root = tmp_path_factory.mktemp("calibration-e2e")
    # Reject a caller-supplied --basetemp inside the repository or owner media drive.
    assert ROOT not in root.resolve().parents, "calibration tmp folder must be outside the repo"
    assert root.drive.lower() not in {"d:", "e:"}, "use a temporary directory on the system drive"
    media, state = root / "media", root / "state"
    media.mkdir()
    state.mkdir()
    settings, store, cache = state / "settings.json", state / "calibration.json", root / "cache"
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONUTF8="1",
               VIDEOSUITE_SETTINGS=str(settings), VIDEOSUITE_CALIBRATION=str(store),
               VC_CACHE_DIR=str(cache))
    _write_json(settings, {"schema": "videosuite-settings/1",
                          "devices": {DEVICE: {"audio_output": "tv_speakers",
                                               "usb_filesystem": "exfat"}},
                          "rule_overrides": []})

    def run(argv, **kwargs):
        result = subprocess.run([str(a) for a in argv], cwd=root, env=env,
                                capture_output=True, text=True, encoding="utf-8",
                                errors="replace", timeout=40, **kwargs)
        assert result.returncode == 0, f"{argv}\n{result.stdout}\n{result.stderr}"
        return result

    def cli(*args):
        result = run([sys.executable, "-m", "videosuite", *args, "--json"])
        doc = json.loads(result.stdout)
        assert doc["tool_version"] == __version__
        return doc

    def probe(path):
        return json.loads(run(["ffprobe", "-v", "error", "-show_streams", "-show_format",
                               "-of", "json", path]).stdout)

    subtitle = media / "sentence.srt"
    subtitle.write_bytes(b"1\n00:00:00,000 --> 00:00:12,000\nCalibration sentence.\n")
    mkv, mp4 = media / "two languages.mkv", media / "text subtitle.mp4"
    run(["ffmpeg", "-v", "error", "-nostdin", "-n", "-f", "lavfi", "-i",
         "testsrc2=size=160x90:rate=24:duration=12", "-f", "lavfi", "-i",
         "sine=frequency=440:sample_rate=48000:duration=12", "-f", "lavfi", "-i",
         "sine=frequency=880:sample_rate=48000:duration=12", "-i", subtitle,
         "-map", "0:v", "-map", "1:a", "-map", "2:a", "-map", "3:s",
         "-c:v", "libx264", "-preset", "ultrafast", "-g", "24", "-c:a:0", "eac3",
         "-c:a:1", "ac3", "-metadata:s:a:0", "language=eng", "-metadata:s:a:1",
         "language=hin", "-disposition:a:0", "default", "-disposition:a:1", "0",
         "-c:s", "srt", mkv])
    run(["ffmpeg", "-v", "error", "-nostdin", "-n", "-i", mkv, "-map", "0:v",
         "-map", "0:a:0", "-map", "0:s", "-c", "copy", "-c:s", "mov_text", mp4])
    # T02 needs TrueHD, whereas the required plain E-AC-3 source cannot match T01's Atmos selector.
    truehd = media / "truehd compatibility.mkv"
    run(["ffmpeg", "-v", "error", "-nostdin", "-n", "-i", mkv, "-map", "0",
         "-c", "copy", "-c:a:0", "truehd", "-strict", "-2", truehd])
    sources = [mkv, mp4, truehd]
    flags = ["--no-cache", "--cache-dir", str(cache)]
    plan = cli("calibrate", "plan", *sources, "--player", PLAYER, *flags)
    tests = {t["test"]: t for t in plan["tests"]}
    assert tests["T02"]["source"]["status"] == "ready"
    assert tests["T01"]["source"]["status"] == "needs_real_file"
    assert all(tests[t]["source"]["status"] == "ready" for t in ("T07", "T08", "T12", "T13"))
    selected = ["T02", "T07", "T08", "T12", "T13"]
    dv = bool(shutil.which("dovi_tool"))
    if dv:
        selected += ["T04", "T05"]
    else:
        assert tests["T04"]["source"]["status"] == "unavailable"
        print("BRANCH SKIPPED: DV 8.1 MKV/MP4 and RPU extraction: dovi_tool missing")
    built = cli("calibrate", "build", *sources, "--player", PLAYER, "--tests",
                ",".join(selected), "--yes", "--out", root / "kit", *flags)
    assert not built["unavailable"], built["unavailable"]
    descriptors = {d["test"]: d for d in built["descriptors"]}
    assert set(descriptors) == set(selected)
    assert all(d["player"] == PLAYER for d in descriptors.values())
    assert not list((root / "kit").glob(".staging-*"))
    assert not cache.exists(), "--no-cache must not create a record cache"
    data = dict(root=root, media=media, settings=settings, store=store, cache=cache,
                cli=cli, probe=probe, run=run, sources=sources, flags=flags, built=built,
                descriptors=descriptors, dv=dv)
    print("BRANCH RAN: generated E-AC-3/AC-3 two-language SRT MKV, E-AC-3/mov_text MP4; "
          "CLI plan/build AV1, Opus 5.1, SRT, mov_text, TrueHD stream-copy excerpt")
    yield data
    elapsed = time.monotonic() - started
    print(f"BRANCH runtime: {elapsed:.2f}s (budget 90s)")
    assert elapsed < 90, f"tiny calibration workflow exceeded 90s: {elapsed:.2f}s"


def test_generated_kit_and_stream_copy_preservation(calibration):
    c = calibration
    from videosuite.calibration.excerpt import cut_excerpt, excerpt_window

    expected = [("eac3", "eng", 1), ("ac3", "hin", 0)]
    assert _signature(c["probe"](c["sources"][0]))["audio"] == expected
    assert _signature(c["probe"](c["sources"][0]))["subtitles"] == ["subrip"]
    assert _signature(c["probe"](c["sources"][1]))["audio"] == expected[:1]
    assert _signature(c["probe"](c["sources"][1]))["subtitles"] == ["mov_text"]
    records = c["cli"]("facts", *c["sources"], *c["flags"])["records"]
    excerpts = c["root"] / "excerpts"
    excerpts.mkdir()
    for source, record in zip(c["sources"][:2], records[:2]):
        dst = excerpts / source.name
        window = excerpt_window(record)
        assert window and window[0] == pytest.approx(record["container"]["duration_s"] * .4)
        cut_excerpt(source, dst, window, record, disk_free=lambda p: shutil.disk_usage(p).free)
        actual = c["probe"](dst)
        assert _signature(actual) == _signature(c["probe"](source))
        assert float(actual["format"]["duration"]) >= .9 * window[1]
    for tid, descriptor in c["descriptors"].items():
        path = c["root"] / "kit" / descriptor["file"]
        verification = descriptor["source"]["verification"]
        assert verification["status"] == "verified"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == verification["sha256"]
        signature = _signature(c["probe"](path))
        if tid == "T02":
            assert signature == _signature(c["probe"](c["sources"][2]))
        elif tid == "T07":
            assert signature["video"][0][0] == "av1"
        elif tid == "T08":
            audio = [s for s in c["probe"](path)["streams"] if s["codec_type"] == "audio"]
            assert len(audio) == 1 and audio[0]["codec_name"] == "opus" and audio[0]["channels"] == 6
        elif tid in ("T12", "T13"):
            assert signature["subtitles"] == ["subrip" if tid == "T12" else "mov_text"]
    print("BRANCH RAN: ffprobe proved excerpt codec/profile, ordered codecs/languages/default flags, subtitles")


@pytest.mark.parametrize("damage", ["tampered", "truncated"])
def test_damaged_excerpt_rejected(calibration, damage):
    from videosuite.calibration.excerpt import ExcerptUnavailable, cut_excerpt, excerpt_window

    c = calibration
    record = c["cli"]("facts", c["sources"][0], *c["flags"])["records"][0]
    folder = c["root"] / damage
    folder.mkdir()
    destination = folder / "rejected.mkv"

    def damaged_runner(argv, **kwargs):
        argv = list(argv)
        if damage == "tampered":
            index = argv.index("-map")
            argv[index:index + 2] = ["-map", "0:v", "-map", "0:a:0", "-map", "0:s"]
        else:
            argv[argv.index("-t") + 1] = "0.5"
        result = subprocess.run(argv, **kwargs)
        assert result.returncode == 0, result.stderr
        if damage == "truncated":
            # Real ffmpeg remux with a short cue preserves subtitle count and shortens duration.
            staged = Path(argv[-1])
            short = folder / "short.srt"
            short.write_bytes(b"1\n00:00:00,000 --> 00:00:00,200\nShort.\n")
            replacement = folder / "short.mkv"
            c["run"](["ffmpeg", "-v", "error", "-nostdin", "-n", "-i", staged,
                      "-i", short, "-map", "0:v", "-map", "0:a", "-map", "1:s",
                      "-c", "copy", replacement])
            os.replace(replacement, staged)
        return result

    reason = "Audio tracks changed" if damage == "tampered" else "duration is truncated"
    with pytest.raises(ExcerptUnavailable, match=reason):
        cut_excerpt(c["sources"][0], destination, excerpt_window(record), record,
                    runner=damaged_runner, disk_free=lambda p: shutil.disk_usage(p).free)
    assert not destination.exists()
    assert not list(folder.glob(".excerpt-*"))
    print(f"BRANCH RAN: {damage} real excerpt rejected ({reason}); unpublished output removed")


def test_session_apply_conditions_undo_and_readonly_report(calibration):
    c = calibration
    cli, kit = c["cli"], c["built"]["kit_id"]
    opus = c["root"] / "kit" / c["descriptors"]["T08"]["file"]

    def score():
        return cli("score", opus, "--device", DEVICE, "--player", PLAYER, *c["flags"])

    original = score()
    original_settings = c["settings"].read_bytes()
    session = cli("calibrate", "session", "--kit-file", c["built"]["descriptor_path"],
                  "--tv-software", "synthetic-e2e-1", "--audio-output", "tv_speakers", "--usb-fs", "exfat")
    assert session["kit_id"] == kit
    recorded = cli("calibrate", "record", "--kit", kit, "--test", "T08", "--player", PLAYER,
                   "--outcome", "silent", "--note", "Synthetic outcome for software testing; no TV playback claim")
    assert recorded["answer"]["conditions"]["audio_output"] == "tv_speakers"
    status = cli("calibrate", "status", "--kit", kit)
    assert status["summary"]["done"] == 1 and not status["recovery_required"]
    snapshot = _snapshot(c["root"])
    preview = cli("calibrate", "apply", "--kit", kit, "--preview")
    assert _snapshot(c["root"]) == snapshot
    change = next(d for d in preview["changes"] if d["test"] == "T08")
    assert change["action"] == "veto" and change["rule"] == "audio.opus"
    applied = cli("calibrate", "apply", "--kit", kit, "--revision", preview["revision"],
                  "--confirm-veto", change["id"])
    assert applied["applied"]
    assert c["settings"].with_suffix(".json.bak").read_bytes() == original_settings
    settings = json.loads(c["settings"].read_text("utf-8"))
    override, = settings["rule_overrides"]
    assert override["owner_statement"] is True
    assert override["value"][1] == "owner" and override["value"][3] == "owner_test"
    assert override["when"] == {"audio_output": "tv_speakers"}
    after = score()
    before_playback = original["records"][0]["playback"][KEY]
    after_playback = after["records"][0]["playback"][KEY]
    assert after_playback["effective_audio"] != before_playback["effective_audio"]
    assert after_playback["verdict"] == "WONT_PLAY"
    assert any(i["code"] == "no_decodable_audio" and i["confidence"] == "owner"
               for i in after_playback["issues"])
    assert after["settings"]["inactive"] == [] and not after["settings"]["errors"]
    snapshot = _snapshot(c["root"])
    report = cli("calibrate", "report", "--kit", kit, opus, "--device", DEVICE,
                 "--player", PLAYER, *c["flags"])
    assert report["kit_active"] and report["files"][0]["changed"]
    assert report["files"][0]["before"]["effective_audio"] == before_playback["effective_audio"]
    assert report["files"][0]["after"]["effective_audio"] == after_playback["effective_audio"]
    assert _snapshot(c["root"]) == snapshot, "report must not change media, state, backups or cache"
    settings["devices"][DEVICE]["audio_output"] = "soundbar"
    _write_json(c["settings"], settings)
    inactive = score()
    assert any(i["rule"] == "audio.opus" and "measured under other settings" in i["reason"]
               for i in inactive["settings"]["inactive"])
    assert inactive["records"][0]["playback"][KEY]["effective_audio"] == before_playback["effective_audio"]
    settings["devices"][DEVICE]["audio_output"] = "tv_speakers"
    _write_json(c["settings"], settings)
    undone = cli("calibrate", "apply", "--undo", kit)
    assert undone["applied"] and score() == original
    snapshot = _snapshot(c["root"])
    report = cli("calibrate", "report", "--kit", kit, opus, "--device", DEVICE,
                 "--player", PLAYER, *c["flags"])
    assert not report["kit_active"]
    assert _snapshot(c["root"]) == snapshot
    assert not c["cache"].exists()
    print("BRANCH RAN: session/record/status, read-only preview, confirmed owner veto, score audio change, "
          "audio_output inactive JSON, undo exact score JSON restoration, report read-only active/inactive")


@pytest.mark.parametrize("tid", ["T04", "T05"])
def test_dolby_vision_invented_clips_and_verified_excerpt(calibration, tid):
    c = calibration
    if not c["dv"]:
        pytest.skip("DV 8.1 MKV/MP4 generation and RPU extraction require dovi_tool")
    from videosuite.calibration.excerpt import (
        cut_excerpt, default_dovi_check, excerpt_window,
    )

    source = c["root"] / "kit" / c["descriptors"][tid]["file"]
    facts = c["probe"](source)
    video, = [s for s in facts["streams"] if s["codec_type"] == "video"]
    config, = [s for s in video["side_data_list"] if s["side_data_type"] == "DOVI configuration record"]
    assert config["dv_profile"] == 8 and config["dv_bl_signal_compatibility_id"] == 1
    assert config["rpu_present_flag"] == 1 and config["el_present_flag"] == 0
    assert default_dovi_check(source)
    print(f"BRANCH RAN: {tid} invented DV 8.1 clip and actual RPU extraction")
    record = c["cli"]("facts", source, *c["flags"])["records"][0]
    folder = c["root"] / f"dv-excerpt-{tid}"
    folder.mkdir()
    destination = folder / source.name
    assert cut_excerpt(source, destination, excerpt_window(record), record,
                       disk_free=lambda p: shutil.disk_usage(p).free) == destination
    actual_video = next(s for s in c["probe"](destination)["streams"] if s["codec_type"] == "video")
    actual_configs = [s for s in actual_video["side_data_list"]
                      if s["side_data_type"] == "DOVI configuration record"]
    assert actual_configs == [config]
    assert default_dovi_check(destination)
    print(f"BRANCH RAN: {tid} DV excerpt kept DOVI record and extractable RPUs")
