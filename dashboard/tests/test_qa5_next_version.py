"""The next version (items 1, 13, 16, 19, 23, 24): the language rule, film lengths, subtitle files and Make best of both."""
from __future__ import annotations

import array
import os
import random
import shutil
import subprocess
import wave

import pytest

import best_of_both as bob
import comparison_reports
import comparison_routes
import comparison_runs
import film_length
import main
import proc_guard
from comparison_contracts import ContractError, validate_run_request
from fastapi.testclient import TestClient
from jobs import jobs


def track(codec="eac3", channels=6, lang="eng", kbps=640, index=1, **over):
    return dict(index=index, codec=codec, channels=channels, lang=lang, bitrate_kbps=kbps, profile="", lossless=False, **over)


def record(i, audio, *, path=None, seconds=6000.0, subtitles=(), size=1000, fmt="matroska"):
    return dict(id=i, source=dict(path=path or f"C:\\films\\{i}.mkv"), container=dict(format=fmt, duration_s=seconds, size_bytes=size),
                audio=audio, subtitles=list(subtitles))


def pair(a, b, lead=0, weak=False):
    return dict(ids=[a, b], lead=lead, weak=weak, clear=True, areas=[])


# ── language ──
@pytest.mark.parametrize("tracks,expected", [([["eng"], ["hin"]], "eng"), ([["hin"], ["tam", "hin"]], "hin"), ([["tam"], [""]], "eng"), ([["en-US"], ["hi"]], "eng"), ([["hi"]], "hin")])
def test_english_if_any_version_has_it_else_hindi(tracks, expected):
    assert bob.language([record(str(n), [track(lang=l) for l in langs]) for n, langs in enumerate(tracks)]) == expected


def test_auto_language_is_accepted_and_the_run_starts_with_a_real_code():
    request = dict(input_kind="files", results="overall", depth="quick", paths=["C:\\a.mkv", "C:\\b.mkv"])
    assert validate_run_request({**request, "lang": "auto"})["lang"] == "auto"
    assert validate_run_request(request)["lang"] == "eng"
    with pytest.raises(ContractError):
        validate_run_request({**request, "lang": "automatic"})


# ── lengths ──
def test_a_missing_minute_counts_and_another_speed_does_not():
    gap = film_length.missing_seconds
    assert gap(dict(seconds=9763.8, frames=234098), dict(seconds=11762.7, frames=282024)) == pytest.approx(1998.9)
    assert gap(dict(seconds=11688.3, frames=280239), dict(seconds=11762.7, frames=282024)) == pytest.approx(74.4, abs=0.1)
    assert gap(dict(seconds=6000, frames=144000), dict(seconds=5760, frames=144000)) is None          # 24 and 25 pictures a second
    assert gap(dict(seconds=6000, frames=None), dict(seconds=6059, frames=None)) is None
    assert gap(dict(seconds=95, frames=None), dict(seconds=100, frames=None)) == 5                    # 5% of a short clip


def test_the_picture_length_wins_over_a_long_extra_track(monkeypatch):
    read = {"C:\\films\\a.mkv": dict(seconds=6000.0, frames=None), "C:\\films\\b.mkv": dict(seconds=6001.0, frames=None)}
    monkeypatch.setattr(film_length, "read_picture", lambda _tool, path: read[path])
    a, b = record("a", []), record("b", [], seconds=6300.0)
    assert film_length.shorter([a, b], "ffprobe") == []
    assert film_length.shorter([a, b], "ffprobe", local=False) == [dict(id="a", than="b", seconds=300.0)]


# ── what the report adds ──
def test_the_report_facts_for_the_short_answer():
    seen = comparison_reports._seen(dict(picture_facts=dict(brightness=[81.0, 93.5]), hdr_assessment=dict(video1=dict(verdict="limited"), video2=dict(verdict="sdr")),
        axis_results=[dict(name="neural_quality", active=False, inactive_reason="Not measured: the check gave no result for both files"), dict(name="grain", active=False, inactive_reason="Too similar")]))
    assert seen == dict(brightness=[81.0, 93.5], hdr=["limited", "sdr"], not_measured=["neural_quality"])
    assert comparison_reports._seen({}) == {}


# ── the offer ──
GOOD, POOR = [track(kbps=640)], [track("aac", 2, kbps=128)]


def test_the_offer_needs_the_better_picture_and_the_better_sound_in_two_files():
    a, b = record("a", POOR), record("b", GOOD)
    assert bob.offer([a, b], [pair("a", "b")], "eng") == dict(picture="a", sound="b", shorter=None, seconds=None)
    assert bob.offer([a, b], [pair("a", "b", lead=1)], "eng") is None                                  # one file has both
    assert bob.offer([a, b], [pair("a", "b", lead=None)], "eng") is None
    assert bob.offer([a, b], [pair("a", "b", weak=True)], "eng") is None
    assert bob.offer([a, b], [pair("a", "b")], "hin") is None                                          # not in the wanted language
    assert bob.offer([a, b], [pair("a", "b")], "eng", no_picture=["a"]) is None                        # its picture does not open on the TV


def test_a_file_that_fits_goes_before_another_version_of_the_film():
    a, b, c = record("a", POOR), record("b", [track(kbps=1024)]), record("c", GOOD)
    cut = [dict(id="b", than="a", seconds=1980.0)]
    pairs = [pair("a", "b"), pair("a", "c"), pair("b", "c", None)]
    assert bob.offer([a, b, c], pairs, "eng", cut)["sound"] == "c"
    assert bob.offer([a, b], pairs[:1], "eng", cut) == dict(picture="a", sound="b", shorter="b", seconds=1980.0)


def test_only_sound_the_tv_is_known_to_play_is_taken():
    own = record("a", [track("ac3", 6, kbps=384)])
    for odd in (track("truehd", 8, kbps=4000), track("dts", 6, kbps=3000) | dict(profile="DTS-HD MA"), track("flac", 6, kbps=2500)):
        assert bob.offer([own, record("b", [odd])], [pair("a", "b")], "eng") is None
    silent = record("a", [track("truehd", 8, kbps=4000)])
    assert bob.offer([silent, record("b", [track("ac3", 6, kbps=640)])], [pair("a", "b")], "eng")["sound"] == "b"


@pytest.mark.parametrize("name,movie", [("2. Troy - Director's Cut (2004) UpScaled 2160p", "Troy - Director's Cut (2004)"), ("Heat (1995) (2160p BluRay)", "Heat (1995)"), ("Heat.1995.1080p", "Heat (1995)"), ("True.Detective.S01E01.720p", "True Detective S01E01"),
                                        ("2012.2009.1080p", "2012 (2009)"), ("Home video", "Home video")])
def test_the_name_of_the_new_file(name, movie):
    assert bob.movie_name(f"D:\\x\\{name}.mkv") == movie


# ── the real thing, on small made films ──
FFMPEG = shutil.which("ffmpeg")
needs_ffmpeg = pytest.mark.skipif(FFMPEG is None or shutil.which("ffprobe") is None, reason="ffmpeg is not on PATH")
LENGTH = 215


def _film(folder, name, sound_at, *, codec=("ac3", "192k"), speed=1.0, seconds=LENGTH):
    """A tiny film whose sound changes its loudness at random (the same way every time), starting ``sound_at`` s into that sound."""
    rng, rate = random.Random(7), 4000
    levels = [rng.choice((60, 400, 2500, 9000)) for _ in range(2 * (LENGTH + 40))]
    wav = os.path.join(folder, name + ".wav")
    with wave.open(wav, "wb") as f:
        f.setparams((1, 2, rate, 0, "NONE", ""))
        start, total = int(sound_at * rate), seconds * rate
        f.writeframes(array.array("h", [levels[int((start + i) * speed) // (rate // 2)] * (1 if i % 7 < 3 else -1) for i in range(total)]).tobytes())
    path = os.path.join(folder, name + ".mkv")
    subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=s=64x64:r=5:d={seconds}", "-i", wav, "-map", "0:v", "-map", "1:a", "-c:v", "libx264",
                    "-preset", "ultrafast", "-c:a", codec[0], "-b:a", codec[1], "-ar", "48000", "-ac", "2", "-metadata:s:a:0", "language=eng", path], check=True, timeout=100)
    os.remove(wav)
    return path


@pytest.fixture(scope="module")
def films(tmp_path_factory):
    if FFMPEG is None:
        pytest.skip("ffmpeg is not on PATH")
    folder = str(tmp_path_factory.mktemp("films"))
    return dict(folder=folder, picture=_film(folder, "Film.2001.a", 3.0), late=_film(folder, "late", 4.2, codec=("aac", "96k")), early=_film(folder, "early", 1.0, codec=("eac3", "192k")),
                drift=_film(folder, "drift", 3.0, speed=1.002), short=_film(folder, "short", 3.0, seconds=LENGTH - 20))


def _make(films, other, cancelled=lambda: False, tell=lambda **now: None):
    a, b = (record(i, [track("ac3", 2)], path=films[i], seconds=LENGTH, size=os.path.getsize(films[i])) for i in ("picture", other))
    with proc_guard.owner("test-job"):
        return bob.make(bob.make_plan(a, b, "eng"), films["picture"], films[other], tell=tell, cancelled=cancelled)


@needs_ffmpeg
@pytest.mark.parametrize("other,shift", [("late", -1.2), ("early", 2.0)])
def test_the_new_file_has_both_and_is_in_time(films, other, shift):
    before = sorted(os.listdir(films["folder"]))
    steps = []
    made = _make(films, other, tell=lambda **now: steps.append(now["step"]))
    try:
        assert made["name"] == "Film (2001) (Best of both).mkv" and made["shift"] == pytest.approx(shift, abs=0.03)
        assert abs(bob.check_timing("ffmpeg", (films["picture"], 1), (made["path"], 1), LENGTH, places=3, reach=2.0)) <= bob.IN_TIME
        assert list(dict.fromkeys(steps)) == ["timing", "copying", "checking"]
    finally:
        os.remove(made["path"])
    assert sorted(os.listdir(films["folder"])) == before


@needs_ffmpeg
@pytest.mark.parametrize("other,why", [("drift", "slowly drifts"), ("short", "different versions")])
def test_sound_that_would_not_fit_is_refused_and_leaves_nothing(films, other, why):
    before = sorted(os.listdir(films["folder"]))
    with pytest.raises(bob.Refused, match=why):
        _make(films, other)
    assert sorted(os.listdir(films["folder"])) == before


@needs_ffmpeg
def test_cancel_and_a_failed_check_remove_the_new_file(films, monkeypatch):
    before, flag = sorted(os.listdir(films["folder"])), []
    with pytest.raises(bob.Cancelled):
        _make(films, "late", cancelled=lambda: bool(flag), tell=lambda **now: flag.append(1) if now["step"] == "copying" else None)
    assert sorted(os.listdir(films["folder"])) == before
    real = bob._long_tool
    monkeypatch.setattr(bob, "_long_tool", lambda args, *more: real(args, *more) if "-y" in args else subprocess.CompletedProcess(args, 0, "0,v,MD5=" + "0" * 32, ""))
    with pytest.raises(bob.CheckFailed):
        _make(films, "late")
    assert sorted(os.listdir(films["folder"])) == before


# ── the routes ──
@pytest.fixture
def finished(films, monkeypatch, tmp_path):
    fresh = comparison_runs.RunStore()
    fresh.configure(data_root=tmp_path / "data")
    monkeypatch.setattr(comparison_runs, "store", fresh)
    paths = [films["picture"], films["late"]]
    run_id = fresh.create(validate_run_request(dict(input_kind="files", results="overall", depth="full", paths=paths, lang="auto")))
    records = [record("picture", [track("ac3", 2)], path=paths[0], seconds=LENGTH, size=os.path.getsize(paths[0])),
               record("late", [track("aac", 2)], path=paths[1], seconds=LENGTH, size=os.path.getsize(paths[1]))]
    fresh.private(run_id).update(snapshot=dict(records=records), best_of_both=dict(picture="picture", sound="late", shorter=None, seconds=None))
    stats = [os.stat(p) for p in paths]
    fresh.update(run_id, stage="done", candidates=[dict(candidate_id=f"c{n}", kind="file", path=p, uri=None, file_index=None, status="ready", record_id=r["id"], reason=None,
                                                        size=s.st_size, mtime_ns=s.st_mtime_ns) for n, (p, r, s) in enumerate(zip(paths, records, stats))])
    return run_id


@needs_ffmpeg
def test_make_best_of_both_over_the_routes(finished, films, monkeypatch):
    client, url, shown = TestClient(main.app, base_url="http://localhost"), f"/comparison/runs/{finished}/best-of-both", []
    monkeypatch.setattr(comparison_routes, "_show_in_folder", shown.append)
    offer = client.get(url).json()
    assert offer["name"] == "Film (2001) (Best of both).mkv" and offer["enough_space"] is True and offer["job_id"] is None and "folder" not in offer
    assert client.post(url + "/show", json={}).status_code == 404
    job_id = client.post(url, json={}).json()["job_id"]
    job = jobs.get(job_id)
    assert (job["status"], job["step"], job["results"]["name"]) == ("done", "done", offer["name"])
    assert client.get(url).json()["job_id"] == job_id and client.post(url + "/show", json={}).json() == {"ok": True}
    os.remove(shown[0])


@needs_ffmpeg
def test_no_offer_without_space_or_after_a_file_changed(finished, films, monkeypatch):
    client, url = TestClient(main.app, base_url="http://localhost"), f"/comparison/runs/{finished}/best-of-both"
    monkeypatch.setattr(bob.shutil, "disk_usage", lambda _folder: shutil._ntuple_diskusage(10**12, 10**12 - 10**6, 10**6))
    assert client.get(url).json()["enough_space"] is False and client.post(url, json={}).status_code == 409
    monkeypatch.undo()


@needs_ffmpeg
def test_a_file_that_changed_or_is_gone_is_not_combined(finished, monkeypatch):
    snap = comparison_runs.store.get(finished)
    snap["candidates"][1]["size"] += 1
    comparison_runs.store.update(finished, candidates=snap["candidates"])
    assert TestClient(main.app, base_url="http://localhost").get(f"/comparison/runs/{finished}/best-of-both").status_code == 404


def test_subtitle_files_next_to_the_film_are_noticed(monkeypatch, tmp_path):
    film = tmp_path / "Film.mkv"
    for name in ("Film.mkv", "Film.en.srt", "FILM.SRT", "Other.srt", "Film.txt"):
        (tmp_path / name).write_bytes(b"")
    private = dict(snapshot=dict(records=[record("a", [], path=str(film))]))
    fake = type("S", (), dict(get=lambda _s, _i: dict(request=dict(input_kind="files"), job_id="x"), private=lambda _s, _i: private))()
    monkeypatch.setattr(comparison_runs, "store", fake)
    comparison_runs._about_files("run-x")
    assert private["subtitle_files"] == [dict(id="a", names=["FILM.SRT", "Film.en.srt"])] and private["shorter"] == []
