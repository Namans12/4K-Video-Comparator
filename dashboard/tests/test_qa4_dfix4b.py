"""QA round 4, DFIX4-B: the Dashboard side of the engine fixes, and two leftovers of the partial HDR10+ reader."""
from __future__ import annotations

import json
import os
import struct
import threading
import time
import zlib
from pathlib import Path

import pytest

import analysis
import comparison_contracts as cc
import comparison_reports as reports
import comparison_runs as cr
import hdr10plus_scan as hs
import magnet
import magnet_suite
import main
import suite_client
from suite_client import SuiteArgumentError, get_suite_client
from test_comparison_runs import FakeSuite, request, run_to_end, seams  # noqa: F401
from test_qa4_hdr10plus import HVCC, _el, _mp4, _nal, _partial, reader  # noqa: F401
from test_suite_routes import FakeClient, fixture_doc


# ── N1, N2: the partial HDR10+ reader ────────────────────────────────────────────────────────────────────────────────

def _packed_mkv(method=None, settings=b"", conf=HVCC, encrypted=False, clusters=4, frames=5):
    """An MKV whose HEVC track is packed: header stripping (3), zlib (0) or something this reader does not know."""
    def pack(frame):
        return frame[len(settings):] if method == 3 else zlib.compress(frame) if method == 0 else frame
    packing = b""
    if method is not None:
        body = _el(b"\x50\x33", b"\1") if encrypted else _el(b"\x50\x34", (_el(b"\x42\x54", bytes([method])) if method else b"")
                                                             + (_el(b"\x42\x55", settings) if settings else b""))
        packing = _el(b"\x6d\x80", _el(b"\x62\x40", body))
    entry = _el(b"\xae", _el(b"\xd7", b"\x01") + _el(b"\x86", b"V_MPEGH/ISO/HEVC") + _el(b"\x63\xa2", conf) + packing)
    data = _el(b"\x1a\x45\xdf\xa3", b"") + b"\x18\x53\x80\x67\x01" + b"\xff" * 7 + _el(b"\x16\x54\xae\x6b", entry)
    starts = []
    for c in range(clusters):
        starts.append(len(data))
        data += _el(b"\x1f\x43\xb6\x75", b"".join(_el(b"\xa3", b"\x81\0\0\x80" + pack(_nal(c * frames + i))) for i in range(frames)))
    return data, starts


@pytest.mark.parametrize("method,settings", [(3, b"\0\0\0"), (0, b"")], ids=["header stripping", "zlib"])
def test_n2_packed_mkv_frames_are_unpacked_before_they_are_read(tmp_path, reader, method, settings):
    data, starts = _packed_mkv(method, settings)
    places = [("head", 0, starts[1]), ("mid-1", starts[2], starts[3])]
    out = hs.scan_hdr10_plus(_partial(tmp_path / "x.mkv", data, places), 8700.0, read_all=True, places=places, real_size=len(data))
    assert out["places_checked"] == ["head", "mid-1"] and out["deep"] == "all_places"
    assert [n[-10:] for n in reader[1][1:]] == [b"frame%05d" % i for i in range(10, 15)]


@pytest.mark.parametrize("deep", [True, False])
def test_n2_a_packing_this_reader_does_not_know_still_reads_the_start_with_ffmpeg(tmp_path, reader, monkeypatch, deep):
    data, starts = _packed_mkv(2)                                         # LZO
    seen = []

    def ffmpeg(tool, path, start, out, timeout=None):
        seen.append(start)
        Path(out).write_bytes(b"\0\0\0\1" + _nal(0)[4:])
        return True
    monkeypatch.setattr(hs, "_extract_slice", ffmpeg)
    monkeypatch.setattr(hs, "run_command", lambda argv, **k: (Path(argv[-1]).write_bytes(b"\0\0\0\1" + _nal(0)[4:]), {"returncode": 0})[1])
    places = [("head", 0, starts[1]), ("mid-1", starts[2], starts[3])]
    out = hs.scan_hdr10_plus(_partial(tmp_path / "x.mkv", data, places), 8700.0, read_all=deep, places=places, real_size=len(data))
    assert "head" in out["places_checked"] and "mid-1" not in out["places_checked"]
    assert out["status"] != "error"


def test_n1_an_empty_mp4_frame_is_not_downloaded_never_no_hdr10plus(tmp_path):
    out = tmp_path / "o.hevc"
    setup = {"params": b"\0\0\0\1\x40\x01VPS", "nal_len": 4}
    assert hs._write_frames([_nal(1), b"", _nal(2)], setup, str(out)) is False
    assert hs._write_frames([_nal(1), _nal(2)], setup, str(out)) is True


def test_n2_a_fragmented_mp4_start_is_still_read_by_ffmpeg(tmp_path, reader, monkeypatch):
    seen = []
    monkeypatch.setattr(hs, "_extract_slice", lambda tool, path, start, out, timeout=None: (
        seen.append(start), Path(out).write_bytes(b"\0\0\0\1" + _nal(0)[4:]), True)[-1])
    path = tmp_path / "x.mp4"
    path.write_bytes(struct.pack(">I", 16) + b"ftypiso5" + bytes(4) + bytes(5000))       # no sample index
    places = [("head", 0, 2000), ("mid-1", 3000, 4000)]
    out = hs.scan_hdr10_plus(str(path), 8700.0, read_all=True, places=places, real_size=5016)
    assert out["places_checked"] == ["head"] and seen == [0.0]


# ── fix round 1: I2, I3, M2 ──────────────────────────────────────────────────────────────────────────────────────────

class _Counted:
    """Stands in for the output file: it counts and keeps nothing."""
    size = 0
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def write(self, data): self.size += len(data)


def _counted(monkeypatch):
    import builtins
    out = _Counted()
    monkeypatch.setattr(hs, "open", lambda path, mode="r", **k: out if str(path).endswith(".hevc") else builtins.open(path, mode, **k), raising=False)
    return out


def _bomb_mkv(frame_bytes, frames):
    """A small MKV whose zlib frames each unpack to one large picture NAL."""
    packed = zlib.compress(struct.pack(">I", frame_bytes) + b"\x02\x01" + bytes(frame_bytes - 2), 9)
    data, starts = _packed_mkv(0, clusters=1, frames=1)
    return data[:starts[0]] + _el(b"\x1f\x43\xb6\x75", b"".join(_el(b"\xa3", b"\x81\0\0\x80" + packed) for _ in range(frames)))


@pytest.mark.parametrize("frame_mb,frames", [(8, 60), (40, 2)], ids=["many frames", "one huge frame"])
def test_i2_a_place_that_unpacks_to_more_than_the_limit_is_not_read_fully(tmp_path, reader, monkeypatch, frame_mb, frames):
    data = _bomb_mkv(frame_mb * 2 ** 20, frames)
    assert len(data) < 2 ** 20
    (tmp_path / "x.mkv").write_bytes(data)
    out = _counted(monkeypatch)
    monkeypatch.setattr(hs, "_scan_slice", lambda *a, **k: {"frames": 0, "first_scene": None})
    result = hs.scan_hdr10_plus(str(tmp_path / "x.mkv"), 8700.0, places=[("head", 0, len(data))], real_size=len(data))
    assert out.size <= hs.PER_SLICE_BYTE_LIMIT and (frames > 2 or out.size < hs.FRAME_MAX_BYTES)
    assert result["status"] == "error" and result["places_checked"] == []              # never "negative"


def test_i3_the_search_never_walks_the_same_clusters_twice():
    steps = [0]

    def check():
        steps[0] += 1
    counts = []
    for clusters in (500, 1000):
        steps[0] = 0
        assert hs._mkv_frames(b"\x1f\x43\xb6\x75\x80" * clusters, 1, check) == []
        counts.append(steps[0])
    assert counts[1] <= 2.1 * counts[0]
    # a run without frames is stepped over, and the frames after it are still found
    data, starts = _packed_mkv()
    assert len(hs._mkv_frames(b"\x1f\x43\xb6\x75\x80" * 50 + b"junk" + data[starts[0]:], 1)) == 20


def _endless(check):
    while True:
        check()
        time.sleep(0.001)


def test_i3_the_time_limit_works_inside_one_place(tmp_path, reader, monkeypatch):
    data, starts = _packed_mkv()
    (tmp_path / "x.mkv").write_bytes(data)
    monkeypatch.setattr(hs, "PLACES_BUDGET_S", 0.05)
    monkeypatch.setattr(hs, "_mkv_frames", lambda buf, track, check: _endless(check))
    places = [("head", 0, starts[1]), ("mid-1", starts[2], starts[3])]
    out = hs.scan_hdr10_plus(str(tmp_path / "x.mkv"), 8700.0, read_all=True, places=places, real_size=len(data))
    assert out["status"] == "error" and out["stop_reason"] == "extraction_failed" and out["deep"] == "some_places"


@pytest.mark.parametrize("how", ["quit", "cancel"])
def test_i3_quit_and_cancel_end_the_scan_inside_one_place(tmp_path, reader, monkeypatch, how):
    data, _starts = _packed_mkv()
    (tmp_path / "x.mkv").write_bytes(data)
    inside, cancelled, guard = threading.Event(), threading.Event(), analysis.proc_guard.WorkerRegistry()
    monkeypatch.setattr(analysis.proc_guard, "workers", guard)
    monkeypatch.setattr(hs, "_mkv_frames", lambda buf, track, check: (inside.set(), _endless(check)))
    monkeypatch.setattr(analysis, "_analyze_file_inner", lambda path, *a, cancelled: hs.scan_hdr10_plus(
        path, 8700.0, places=[("head", 0, len(data))], real_size=len(data), cancelled=cancelled))
    run = threading.Thread(target=lambda: analysis.analyze_file(str(tmp_path / "x.mkv"), cancel_check=cancelled.is_set), daemon=True)
    run.start()
    assert inside.wait(5)
    if how == "quit":
        guard.signal()
        assert guard.wait_all(5)
    else:
        cancelled.set()
    run.join(5)
    assert not run.is_alive() and guard.ids() == []


@pytest.mark.parametrize("found,status", [(39, "confirmed"), (0, "error")])
def test_m2_ffmpeg_reads_a_start_with_one_damaged_frame_and_finding_none_proves_nothing(tmp_path, reader, monkeypatch, found, status):
    data, starts = _packed_mkv(clusters=2)
    bad = bytearray(data)
    at = data.index(b"frame00003") - 6                        # the length of the fourth frame
    bad[at:at + 4] = b"\xff" * 4
    (tmp_path / "x.mkv").write_bytes(bytes(bad))
    monkeypatch.setattr(hs, "_extract_slice", lambda tool, path, start, out, timeout=None: bool(Path(out).write_bytes(b"\0\0\0\1x")))
    monkeypatch.setattr(hs, "_scan_slice", lambda *a, **k: {"frames": found, "first_scene": None})
    out = hs.scan_hdr10_plus(str(tmp_path / "x.mkv"), 8700.0, places=[("head", 0, len(data))], real_size=len(data))
    assert out["status"] == status and out["frames"] == found


# ── X-FF, B1: the engine's tools and the downloaded size ─────────────────────────────────────────────────────────────

def test_xff_every_engine_process_gets_the_release_tools_folder(tmp_path, monkeypatch):
    import app_host
    import multiprocessing.connection
    import suite_version
    from types import SimpleNamespace
    from starlette.datastructures import State
    app = main.app
    for name, value in (("user_middleware", list(app.user_middleware)), ("middleware_stack", None), ("state", State())):
        monkeypatch.setattr(app, name, value)
    monkeypatch.setattr(app.router, "routes", list(app.router.routes))
    (tmp_path / "dashboard/dist").mkdir(parents=True)
    (tmp_path / "dashboard/dist/index.html").write_text("built")
    release = dict(install_root=str(tmp_path), dashboard_root=str(tmp_path / "dashboard"), suite_root=str(tmp_path / "suite"),
                   suite_python=str(tmp_path / "suite/python.exe"), dashboard_python=str(tmp_path / "dashboard/pythonw.exe"), release_root=str(tmp_path),
                   _identity=dict(install_id="i", build_id="b", session_id="a" * 32, pipe_name=r"\\.\pipe\VideoSuite-test", control_secret="b" * 64))
    for name in ("VIDEOSUITE_PYTHON", "VIDEOSUITE_ROOT", "VIDEOSUITE_TOOLS_DIR"):
        monkeypatch.setenv(name, "prior")
    silent = SimpleNamespace(send_bytes=lambda data: None, close=lambda: None)
    monkeypatch.setattr(multiprocessing.connection, "PipeConnection", lambda handle: silent)
    monkeypatch.setattr(app_host, "bind_loopback", lambda: SimpleNamespace(getsockname=lambda: ("127.0.0.1", 1), close=lambda: None))
    monkeypatch.setattr(app_host, "preflight", lambda *a: [])
    monkeypatch.setattr(suite_client, "get_suite_client", lambda: object())
    monkeypatch.setattr(suite_version, "ensure", lambda *a, **k: dict(status="ok", message="ok"))
    seen = []
    monkeypatch.setattr(app_host, "run_bound", lambda app, sock, ready: seen.append(os.environ["VIDEOSUITE_TOOLS_DIR"]))
    app_host.serve(tmp_path, release, 123)
    assert seen == [str(tmp_path / "tools")]


def test_b1_probed_bytes_argument():
    args = suite_client._partial_args(1000, "m.mkv", "head", 400)
    assert args[-1] == "--probed-bytes=400"
    assert not [a for a in suite_client._partial_args(1000, "m.mkv", "head") if "probed" in a]
    for bad in (-1, 1001, True, "4", 1.5):
        with pytest.raises(SuiteArgumentError):
            suite_client._partial_args(1000, "m.mkv", "head", bad)


@pytest.mark.parametrize("ext,sent", [(".mkv", magnet.HEAD_BYTES), (".mp4", magnet.HEAD_BYTES + magnet.TAIL_BYTES)])
def test_b1_an_analyze_magnet_sends_what_it_really_downloaded(monkeypatch, ext, sent):
    """The real entry builder of ``fetch_magnet_metadata`` and the real scorer; only the torrent and the engine are fakes."""
    import types
    from test_magnet_session import _FakeLtFull
    calls = []

    class Engine:
        def score_partial(self, path, **kwargs):
            calls.append(kwargs)
            return {"tool_version": "0.7.0", "records": [{"source": {}, "best_player": {}}]}
    monkeypatch.setattr(magnet, "_load_libtorrent", lambda: _FakeLtFull(ext))
    monkeypatch.setattr(magnet, "_check_temp_disk_space", lambda p: None)
    monkeypatch.setattr(magnet.time, "sleep", lambda s: None)
    monkeypatch.setattr(magnet.proc_guard, "run_tool", lambda *a, **kw: types.SimpleNamespace(returncode=0))
    monkeypatch.setattr(magnet, "tail_is_present", lambda *a: True)
    monkeypatch.setattr(magnet, "analyze_file", lambda *a, **kw: {"score": 5})
    monkeypatch.setattr(magnet_suite.suite_version, "ensure", lambda c: {"tool_version": "0.7.0", "capabilities": ["score_partial"]})
    magnet.set_partial_scorer(lambda e, emit, cancel: magnet_suite.score_partials(e, emit, cancel, client_factory=Engine))
    try:
        magnet.fetch_magnet_metadata("magnet:?xt=urn:btih:" + "0" * 40)
    finally:
        magnet.set_partial_scorer(None)
    assert [c.get("probed_bytes") for c in calls] == [sent]


@pytest.mark.parametrize("got", [None, 0, 1001, True])
def test_b1_an_unusable_count_is_not_sent(got):
    assert magnet_suite._downloaded(dict(real_size=1000, downloaded_bytes=got)) == {}


# ── R1, P3, P8: names and what a pair's report says ──────────────────────────────────────────────────────────────────

def test_r1_names_get_the_nearest_folder_that_differs_and_never_a_path():
    assert reports.display_names([r"D:\One\Film\Movie.mkv", r"D:\Two\Film\MOVIE.mkv", r"D:\Two\Film\Movie.mp4"]) == [
        "Movie.mkv (in One)", "MOVIE.mkv (in Two)", "Movie.mp4"]
    assert reports.display_names([r"D:\a\x.mkv", r"D:\b\y.mkv"]) == ["x.mkv", "y.mkv"]


# The same cases as in src/suite/qa4b.test.tsx: both sides must give the same names.
TWINS = [([r"D:\One\F1\Movie.mkv", r"D:\One\F2\Movie.mkv", r"D:\Two\F1\Movie.mkv", r"D:\Two\F2\Movie.mkv"],
          ["Movie.mkv (in One, F1)", "Movie.mkv (in One, F2)", "Movie.mkv (in Two, F1)", "Movie.mkv (in Two, F2)"]),
         ([r"D:\One\F1\Movie.mkv", r"D:\One\F2\Movie.mkv", r"D:\Two\F1\movie.mkv"],
          ["Movie.mkv (in One, F1)", "Movie.mkv (in F2)", "movie.mkv (in Two)"]),
         ([r"D:\A\B\Movie.mkv", r"D:\B\B\Movie.mkv", r"D:\C\C\A\Movie.mkv"],
          ["Movie.mkv (in A, version 1)", "Movie.mkv (in B)", "Movie.mkv (in A, version 2)"])]


@pytest.mark.parametrize("paths,names", TWINS)
def test_m4_every_twin_gets_the_folders_that_tell_it_apart(paths, names):
    assert reports.display_names(paths) == names


REPORT = {
    "video1": {"filename": "Movie.mkv", "folder": "Web"}, "video2": {"filename": "movie.mkv", "folder": "Blu-ray"},
    "comparison": {
        "axis_results": [{"name": "detail_preservation", "display_name": "Detail"}],
        "category_winners": {"banding": {"display_even": True}},
        "measured_at": {"detail": "1920x800", "other": "native", "note": "The detail checks compared both pictures at 1920x800."},
        "picture_leans": {"trusted": False, "why": "too mixed (Video 1 won 1 axis)",
                          "axes": [{"axis": "detail_preservation", "label": "Detail Preservation", "leader": "video1", "v1": 9.5, "v2": 8.5, "margin_pct": 11.8}],
                          "metrics": [{"metric": "banding", "label": "Banding", "leader": "video2", "v1": 1.0, "v2": 1.01, "margin_pct": 1.0},
                                      {"metric": "bad", "label": "Bad", "leader": "nobody"}]}},
}


def test_p8_p3_a_report_gives_its_leans_the_size_note_and_told_apart_names(tmp_path):
    path = tmp_path / "r.json"
    path.write_text(json.dumps(REPORT), encoding="utf-8")
    note = reports.pair_note(reports.read_pair(path))
    assert note["names"] == ["Movie.mkv (in Web)", "movie.mkv (in Blu-ray)"]
    assert note["measured_at"] == "The detail checks compared both pictures at 1920x800."
    assert note["leans"]["why"] == "too mixed (Video 1 won 1 axis)"
    assert [(c["kind"], c["label"], c["better"], c["even"]) for c in note["leans"]["checks"]] == [
        ("axis", "Detail", 0, False), ("metric", "Banding", 1, True)]


@pytest.mark.parametrize("text", ["not json", "[]", json.dumps({"video1": {"filename": "a.mkv"}, "video2": {"filename": "b.mkv"}, "comparison": {}}),
                                  json.dumps({"video1": None, "comparison": {"picture_leans": "x", "measured_at": 3}})])
def test_old_or_broken_reports_add_nothing(tmp_path, text):
    path = tmp_path / "r.json"
    path.write_text(text, encoding="utf-8")
    assert reports.pair_note(reports.read_pair(path, ["a.mkv", "b.mkv"])) is None


class LeaningSuite(FakeSuite):
    def compare(self, paths, out_dir, mode="fast", top=4, **kwargs):
        doc = super().compare(paths, out_dir, mode, top, **kwargs)
        for n, pair in enumerate(p for p in doc["pairs"] if p["report"]):
            body = json.loads(json.dumps(REPORT))
            body["video1"]["filename"], body["video2"]["filename"] = pair["b"], pair["a"]       # the reverse of a/b
            if n:
                body["comparison"] = {}
            Path(pair["report"]).write_text(json.dumps(body), encoding="utf-8")
        return doc


def test_p8_a_run_result_carries_the_notes_and_ids_in_the_reports_own_order(seams):
    run_id, _ = run_to_end(request("overall", "full"), LeaningSuite())
    result = cr.store.result(run_id)
    assert cc.validate_run_result(result) == result
    ids = {Path(c["path"]).name: c["record_id"] for c in result["snapshot"]["candidates"]}
    [note] = result["pair_notes"]
    assert note["names"] == ["B.mkv", "A.mkv"] and note["ids"] == [ids["B.mkv"], ids["A.mkv"]]
    for ref in result["reports"]:
        assert ref["pair_ids"] == [ids[n] for n in ref["pair"]]


def test_a_result_without_notes_has_no_new_key(seams):
    run_id, _ = run_to_end(request("overall", "full"), FakeSuite())
    result = cr.store.result(run_id)
    assert "pair_notes" not in result
    old = json.loads(json.dumps(result))
    for ref in old["reports"]:
        ref.pop("pair_ids", None)
    assert cc.validate_run_result(old) == old


def _job(client, fake, url, body):
    main.app.dependency_overrides[get_suite_client] = lambda: fake
    try:
        return client.get(f"/job/{client.post(url, json=body).json()['job_id']}").json()
    finally:
        main.app.dependency_overrides.pop(get_suite_client, None)


def test_p8_r1_suite_jobs_carry_the_notes_and_the_names_of_twin_files(client, tmp_path, monkeypatch):
    monkeypatch.delenv("VIDEOLYZER_ALLOWED_ROOTS", raising=False)
    files = []
    for folder, name in (("One", "Movie.mkv"), ("Two", "movie.mkv")):
        (tmp_path / folder).mkdir()
        files.append(tmp_path / folder / name)
        files[-1].write_bytes(b"x")
    fake = FakeClient()
    report = tmp_path / "r.json"
    report.write_text(json.dumps(REPORT), encoding="utf-8")
    doc = fixture_doc("compare.json")
    doc["pairs"] = [{"a": "Movie.mkv", "b": "movie.mkv", "report": str(report)}]
    fake.results["compare"] = doc
    paths = [str(f) for f in files]
    job = _job(client, fake, "/suite/compare", {"paths": paths, "out_dir": str(tmp_path / "out"), "mode": "fast", "top": 2})
    assert [n["names"] for n in job["results"]["pair_notes"]] == [["Movie.mkv (in Web)", "movie.mkv (in Blu-ray)"]]
    job = _job(client, fake, "/suite/rank", {"paths": paths, "reports_dir": str(tmp_path)})
    assert job["results"]["names"] == {cc.record_id(p, 1, os.stat(p).st_mtime_ns): t for p, t in zip(paths, ["Movie.mkv (in One)", "movie.mkv (in Two)"])}
