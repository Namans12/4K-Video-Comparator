"""Is the bigger file worth its size: which pairs are checked, what the check says, and that it can never cost the answer."""
import copy
import shutil
import subprocess

import pytest

import comparison_contracts as cc
import comparison_runs as cr
import jobs as jobs_module
import size_choice as sc
from test_comparison_runs import FakeSuite, request, run_to_end, seams  # noqa: F401


def record(ident, size, **video):
    return dict(id=ident, container=dict(size_bytes=size, duration_s=8850.4), hdr=dict(formats=[], dolby_vision=dict(status="no_dv")),
                video={**dict(width=1920, height=804, fps=24.0, color_transfer="bt709"), **video})


PAIR = dict(ids=["s", "b"], lead=1, clear=True, weak=False, areas=[dict(key="detail_preservation", values=[15.0, 19.0], better=1)])
SMALL, BIG = record("s", 3_169_036_390), record("b", 9_414_223_447)


def test_the_owners_two_files_are_checked():
    assert sc.worth_checking(SMALL, BIG, PAIR)
    assert sc.worth_checking(SMALL, BIG, dict(PAIR, lead=None))                 # even overall, but not the same picture


@pytest.mark.parametrize("small,big,pair", [
    (SMALL, BIG, None), (SMALL, BIG, dict(PAIR, weak=True)), (SMALL, BIG, dict(PAIR, lead=0)),
    (SMALL, BIG, dict(PAIR, lead=None, areas=[dict(key="x", values=[1.0, 1.0], better=None)])),
    (record("s", 8_000_000_000), BIG, PAIR), (record("s", 100_000_000), record("b", 900_000_000), PAIR),
    (record("s", 3e9, width=1280, height=536), BIG, PAIR), (record("s", 3e9, fps=25.0), BIG, PAIR), (record("s", None), BIG, PAIR),
    (SMALL, record("b", 9e9, color_transfer="smpte2084"), PAIR),
    (dict(SMALL, hdr=dict(formats=["hdr10"], dolby_vision=dict(status="no_dv"))), BIG, PAIR),
    (dict(SMALL, hdr=dict(formats=[], dolby_vision=dict(status="dv"))), BIG, PAIR),
    (dict(SMALL, container=dict(size_bytes=3e9, duration_s=8700.0)), BIG, PAIR),
])
def test_pairs_the_check_is_not_made_for(small, big, pair):
    assert not sc.worth_checking(small, big, pair)


def test_answer_needs_enough_moments_and_most_of_them_recoloured(monkeypatch):
    rows = []
    monkeypatch.setattr(sc, "_spot", lambda f, s, b, at, *_: rows.pop() if rows else None)
    go = lambda: sc.measure("ffmpeg", "s", "b", duration=1000, fps=24, width=1920, height=804)       # noqa: E731
    spot = lambda score, look: dict(at=1, score=score, look=look, bands=0.2, brighter=18.4)         # noqa: E731
    rows[:] = [spot(97, 0.0)] * 5
    assert go() is None
    rows[:] = [spot(97, 0.0)] * 7 + [spot(90, 0.0)]
    assert go() == dict(typical=96.1, worst=90, bands=0.2, scenes=8, look=None)
    rows[:] = [spot(97, 0.0)] * 7 + [spot(95, 15.0)]                            # only some scenes were changed
    assert go()["look"] == 18
    monkeypatch.setattr(sc, "_spot", lambda *a: 1 / 0)
    assert go() is None


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_real_ffmpeg_tells_a_careful_copy_from_a_poor_one_and_sees_a_changed_look(tmp_path, monkeypatch):
    def make(name, source, *args):
        path = str(tmp_path / name)
        done = subprocess.run(["ffmpeg", "-v", "error", "-y", *source, *args, "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p10le", path], capture_output=True, text=True)
        if done.returncode:
            pytest.skip("this ffmpeg cannot make the clip")
        return path
    tmp = tmp_path / "O'Neil नमन"                                                # a user name ffmpeg's own quoting trips over
    tmp.mkdir()
    monkeypatch.setattr(sc.tempfile, "tempdir", str(tmp))
    film = make("a.mkv", ["-f", "lavfi", "-i", "mandelbrot=s=640x360:r=24", "-t", "24"], "-crf", "4")
    good, poor = make("g.mkv", ["-i", film], "-crf", "12"), make("p.mkv", ["-i", film], "-crf", "42")
    look = make("l.mkv", ["-i", film], "-vf", "lutyuv=y=val*0.8", "-crf", "4")
    tint = make("t.mkv", ["-i", film], "-vf", "lutyuv=u=val+24:v=val-24", "-crf", "4")
    measure = lambda small, big: sc.measure("ffmpeg", small, big, duration=24, fps=24, width=640, height=360)        # noqa: E731
    fine, bad, changed, tinted = measure(good, film), measure(poor, film), measure(good, look), measure(good, tint)
    if fine is None:
        pytest.skip("this ffmpeg has no libvmaf")
    assert fine["typical"] > 94 and fine["look"] is None and bad["typical"] < fine["typical"] - 10
    assert changed["look"] < -10
    assert tinted["look"] is not None and abs(tinted["look"]) < 3               # the colours alone


def test_cancel_stops_the_running_tools_and_a_slow_pair_has_a_limit(monkeypatch):
    import threading
    stopped, stop = [], threading.Event()
    monkeypatch.setattr(sc, "_spot", lambda *a: stop.wait(10) and None)
    monkeypatch.setattr(sc.proc_guard, "cancel_tools", lambda job: (stopped.append(job), stop.set()))
    with sc.proc_guard.owner("job-1"):
        assert sc.measure("ffmpeg", "s", "b", duration=1000, fps=24, width=1920, height=804, cancel=lambda: True) is None
        begun = []
        asked = iter([False] * 3)
        monkeypatch.setattr(sc, "_spot", lambda *a: begun.append(1) or stop.wait(10) and None)
        stop.clear()
        assert sc.measure("ffmpeg", "s", "b", duration=1000, fps=24, width=1920, height=804, cancel=lambda: next(asked, True)) is None
    assert stopped[0] == "job-1" and 0 < len(begun) <= 3
    monkeypatch.setattr(sc, "_LIMIT", -1)
    monkeypatch.setattr(sc, "_spot", lambda *a: pytest.fail("past the limit"))
    assert sc.measure("ffmpeg", "s", "b", duration=1000, fps=24, width=1920, height=804) is None


def checked(monkeypatch, measure):
    monkeypatch.setattr(sc, "worth_checking", lambda *a: True)
    monkeypatch.setattr(cr.shutil, "which", lambda name: "ffmpeg")
    monkeypatch.setattr(sc, "measure", measure)


def full(monkeypatch, measure):
    checked(monkeypatch, measure)
    client = FakeSuite()
    original = client.compare

    def compare(paths, out_dir, *args, **kwargs):
        import json
        import os
        doc = original(paths, out_dir, *args, **kwargs)
        for pair in doc["pairs"]:
            body = dict(video1=dict(filename=os.path.basename(pair["a"])), video2=dict(filename=os.path.basename(pair["b"])), comparison=dict(axis_results=[]))
            open(pair["report"], "w", encoding="utf-8").write(json.dumps(body))
        return doc
    client.compare = compare
    run_id, job_id = run_to_end(request("both", "full"), client)
    return run_id, jobs_module.jobs.get(job_id)


FOUND = dict(typical=94.7, worst=90.1, bands=1.0, scenes=10, look=18)


def test_a_full_run_carries_the_check_and_keeps_every_answer(seams, monkeypatch):
    run_id, job = full(monkeypatch, lambda *a, **k: dict(FOUND))
    result = cr.store.result(run_id)
    assert job["status"] == "done" and len(result["size_checks"]) == len(result["pair_areas"]) > 0
    assert {k: v for k, v in result["size_checks"][0].items() if k != "ids"} == FOUND
    assert cc.validate_run_result(result) == result
    bad = copy.deepcopy(result)
    bad["size_checks"][0]["look"] = "yes"
    with pytest.raises(cc.ContractError):
        cc.validate_run_result(bad)


@pytest.mark.parametrize("measure", [lambda *a, **k: None, lambda *a, **k: 1 / 0])
def test_no_check_and_a_failed_check_cost_nothing(seams, monkeypatch, measure):
    run_id, job = full(monkeypatch, measure)
    result = cr.store.result(run_id)
    assert job["status"] == "done" and "size_checks" not in result and result["overall"] and result["device"]


def test_cancel_during_the_check_cancels_the_run(seams, monkeypatch):
    def measure(*a, cancel, **k):
        jobs_module.jobs.request_cancel(cr.store.list_all()[0]["job_id"])
        assert cancel()
    run_id, _ = full(monkeypatch, measure)
    assert cr.store.get(run_id)["stage"] == "cancelled"


def test_an_estimate_is_never_checked(seams, monkeypatch):
    checked(monkeypatch, lambda *a, **k: pytest.fail("an estimate reads no picture"))
    run_id, _ = run_to_end(request("both", "quick"), FakeSuite())
    assert "size_checks" not in cr.store.result(run_id)
