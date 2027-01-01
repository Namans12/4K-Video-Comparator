import json
import os
from pathlib import Path

import pytest

from videosuite import pixel
from videosuite.pixel import ROOT, compute_engine_tag, ordered_pair, pair_meta, pair_report_name, pixel_command, run_pair


def _media(tmp_path, name, data=b"x"):
    d = tmp_path / "media"
    d.mkdir(exist_ok=True)
    f = d / name
    f.write_bytes(data)
    return str(f)


def _under(path, folder):
    return os.path.normcase(os.path.abspath(path)).startswith(os.path.normcase(os.path.abspath(folder)) + os.sep)


def test_command_is_an_argument_list_and_handles_spaces_and_unicode(tmp_path):
    v1 = r"E:\00. SORT\Dune Part Two (2024)\01. Dune ñ.mp4"
    cmd = pixel_command(v1, r"E:\b b.mkv", tmp_path / "w", "fast", python="PY")
    assert cmd[0] == "PY" and cmd[1].endswith("video_comparator.py")
    assert v1 in cmd and "--fast" in cmd and "--no-remux-plan" in cmd and "--accurate" not in cmd
    assert "--accurate" in pixel_command("a", "b", tmp_path, "accurate", python="PY") and "--fast" not in pixel_command("a", "b", tmp_path, "accurate", python="PY")


def test_command_never_writes_reports_into_the_repo_folder(tmp_path):
    work = tmp_path / "x.work"
    cmd = pixel_command("a", "b", work, "fast", python="PY")
    for flag in ("--output-json", "--output-text", "--output-html"):
        target = cmd[cmd.index(flag) + 1]
        assert _under(target, work) and not _under(target, ROOT), (flag, target)
    assert [Path(cmd[cmd.index(f) + 1]).name for f in ("--output-json", "--output-text", "--output-html")] == ["report.json", "report.txt", "report.html"]


def test_releases_of_one_film_that_differ_only_at_the_end_get_different_report_names(tmp_path):
    a = _media(tmp_path, "02. Dune.Part.Two.2024.UHD.BluRay.2160p.TrueHD.Atmos.7.1.DV.HEVC.REMUX-FraMeSToR.mkv", b"1")
    b = _media(tmp_path, "02. Dune.Part.Two.2024.UHD.BluRay.2160p.TrueHD.Atmos.7.1.DV.HEVC.REMUX-OTHERGRP.mkv", b"2")
    c = _media(tmp_path, "01. Dune.Part.Two.2024.2160p.BluRay.REMUX.DV.HDR.ENG.LATINO.DDP5.1.H265.MP4-BEN.THE.MEN.mp4", b"3")
    assert pair_report_name(a, c) != pair_report_name(b, c)
    assert pair_report_name(a, c, "fast") != pair_report_name(a, c, "accurate")      # a fast report must not satisfy an accurate run
    assert pair_report_name(a, c) == pair_report_name(a, c)


def test_the_report_name_follows_the_documented_shape_and_is_order_independent(tmp_path):
    a, b = _media(tmp_path, "A film (2024).mkv"), _media(tmp_path, "B film.mkv")
    name = pair_report_name(a, b, "fast")
    stem1, stem2, rest = name[:-5].split("_vs_")[0], name[:-5].split("_vs_")[1].rsplit("_fast_", 1)[0], name[:-5].rsplit("_fast_", 1)[1]
    assert (stem1, stem2) == ("A film (2024)", "B film") and len(rest) == 10 and all(ch in "0123456789abcdef" for ch in rest)
    assert pair_report_name(b, a, "fast") == name and ordered_pair(b, a) == ordered_pair(a, b)
    assert ordered_pair(a, b) == (os.path.abspath(a), os.path.abspath(b))


def test_the_report_name_changes_with_size_mtime_mode_and_engine(tmp_path):
    a, b = _media(tmp_path, "A.mkv", b"1"), _media(tmp_path, "B.mkv", b"2")
    base = pair_report_name(a, b, "fast")
    Path(a).write_bytes(b"12")
    bigger = pair_report_name(a, b, "fast")
    assert bigger != base
    os.utime(a, ns=(10**18, 10**18))
    assert pair_report_name(a, b, "fast") != bigger                                  # a touched file is a different input
    assert pair_report_name(a, b, "fast", engine_tag="deadbeef") != pair_report_name(a, b, "fast", engine_tag="cafebabe")
    assert len(pair_report_name(r"01. Dune: Part/Two?.mp4", "b" * 200 + ".mkv")) < 90


def test_the_name_is_filesystem_safe_and_short(tmp_path):
    n = pair_report_name(_media(tmp_path, "01. Dune; Part Two.mp4"), "b" * 200 + ".mkv")
    assert n.endswith(".json") and len(n) < 90 and not any(c in n for c in '<>:"/\\|?*')
    assert "_vs_" in pair_report_name(r"01. Dune: Part/Two?.mp4", r"..\x.mkv")


def test_engine_tag_follows_the_comparator_code_files(tmp_path):
    for name in ("video_comparator.py", "enhanced_comparator.py"):
        (tmp_path / name).write_text("a", encoding="utf-8")
    tag = compute_engine_tag(tmp_path)
    assert len(tag) == 8 and tag == compute_engine_tag(tmp_path) and tag != compute_engine_tag(tmp_path / "nowhere")
    (tmp_path / "video_comparator.py").write_text("changed", encoding="utf-8")
    assert compute_engine_tag(tmp_path) != tag
    assert len(pixel.ENGINE_TAG) == 8 and pair_meta("a", "b", "fast")["engine_tag"] == pixel.ENGINE_TAG


def test_engine_files_match_the_transitive_import_closure():
    # plus videosuite/facts.py: the engine takes its video rate from there, and the closure only follows top-level files
    assert pixel.engine_import_closure(ROOT) + ["videosuite/facts.py"] == list(pixel.ENGINE_FILES)
    assert len(pixel.ENGINE_FILES) == 34


def test_engine_tag_tracks_content_not_mtime_or_line_endings(tmp_path):
    (tmp_path / "videosuite").mkdir()
    for name in pixel.ENGINE_FILES:
        (tmp_path / name).write_bytes(b"first\nsecond\n")
    tag = compute_engine_tag(tmp_path)
    assert tag == compute_engine_tag(tmp_path, tuple(reversed(pixel.ENGINE_FILES)))
    target = tmp_path / "decision_engine.py"
    os.utime(target, ns=(10**18, 10**18))
    assert compute_engine_tag(tmp_path) == tag
    target.write_bytes(b"first\r\nsecond\r\n")
    assert compute_engine_tag(tmp_path) == tag
    target.write_bytes(b"changed\nsecond\n")
    assert compute_engine_tag(tmp_path) != tag
    target.write_bytes(b"first\nsecond\n")
    assert compute_engine_tag(tmp_path) == tag
    (tmp_path / "videosuite" / "facts.py").write_bytes(b"changed\nsecond\n")
    assert compute_engine_tag(tmp_path) != tag


def test_engine_import_closure_follows_nested_absolute_imports_and_cycles(tmp_path):
    (tmp_path / "entry.py").write_text("import alpha.part\ndef f():\n    from beta import value\n", encoding="utf-8")
    (tmp_path / "alpha.py").write_text("try:\n    import beta\nexcept ImportError:\n    import external\n", encoding="utf-8")
    (tmp_path / "beta.py").write_text("import entry\nfrom . import ignored\n", encoding="utf-8")
    (tmp_path / "ignored.py").write_text("", encoding="utf-8")
    assert pixel.engine_import_closure(tmp_path, "entry") == ["alpha.py", "beta.py", "entry.py"]


def _fake_runner(valid=True, rc=0, calls=None):
    def run(cmd, **kw):
        assert kw["env"]["PYTHONDONTWRITEBYTECODE"] == "1"
        if calls is not None:
            calls.append((cmd, kw))
        out = Path(cmd[cmd.index("--output-json") + 1])
        out.write_text(json.dumps({"comparison": {"winner": "tie"}}) if valid else "{broken", encoding="utf-8")
        Path(cmd[cmd.index("--output-text") + 1]).write_text("t", encoding="utf-8")
        Path(cmd[cmd.index("--output-html") + 1]).write_text("h", encoding="utf-8")

        class R:
            returncode = rc
        return R()
    return run


def test_run_pair_works_in_a_work_folder_moves_the_json_last_and_writes_a_sidecar(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "0")
    a, b = _media(tmp_path, "a.mkv", b"1"), _media(tmp_path, "b.mkv", b"22")
    moves = []
    real_replace = os.replace
    monkeypatch.setattr(pixel.os, "replace", lambda s, d: (moves.append(Path(d).suffix) if not str(d).endswith(".meta.json") else None, real_replace(s, d))[1])   # the sidecar's own atomic replace is not a report move
    out = tmp_path / "out"
    p = run_pair(a, b, out, "fast", runner=_fake_runner(), python="PY")
    assert p and p.exists() and p.parent == out and moves == [".txt", ".html", ".json"]           # the JSON is last
    assert sorted(f.name for f in out.iterdir()) == sorted([p.name, p.with_suffix(".txt").name, p.with_suffix(".html").name,
                                                             p.with_suffix(".meta.json").name, p.with_suffix(".log").name])
    meta = json.loads(p.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert meta["mode"] == "fast" and meta["engine_tag"] == pixel.ENGINE_TAG and isinstance(meta["finished_at"], float)
    assert [(f["path"], f["size"]) for f in meta["files"]] == [(os.path.abspath(a), 1), (os.path.abspath(b), 2)]
    assert all(isinstance(f["mtime_ns"], int) for f in meta["files"])
    assert not list(out.glob("*.work")) and not list(out.glob("*.partial.*"))


def test_run_pair_runs_the_engine_in_the_repo_with_utf8_and_never_leaves_files_in_it(tmp_path):
    a, b = _media(tmp_path, "a.mkv"), _media(tmp_path, "b.mkv")
    before = sorted(os.listdir(ROOT))
    calls = []
    run_pair(a, b, tmp_path / "out", "fast", runner=_fake_runner(calls=calls), python="PY")
    cmd, kw = calls[0]
    assert kw["cwd"] == str(ROOT) and kw["env"]["PYTHONUTF8"] == "1" and kw["env"]["PYTHONIOENCODING"] == "utf-8"
    assert not any(_under(cmd[cmd.index(f) + 1], ROOT) for f in ("--output-json", "--output-text", "--output-html"))
    assert sorted(os.listdir(ROOT)) == before


def test_pairs_are_always_run_in_path_order_with_absolute_paths(tmp_path, monkeypatch):
    a, b = _media(tmp_path, "a.mkv"), _media(tmp_path, "b.mkv")
    calls = []
    p1 = run_pair(b, a, tmp_path / "out", "fast", runner=_fake_runner(calls=calls), python="PY")
    cmd = calls[0][0]
    assert (cmd[2], cmd[3]) == (os.path.abspath(a), os.path.abspath(b))
    p2 = run_pair(a, b, tmp_path / "out", "fast", runner=_fake_runner(calls=calls), python="PY")
    assert p1 == p2 and len(calls) == 1                                             # (A, B) and (B, A) are the same report
    monkeypatch.chdir(tmp_path / "media")
    run_pair("b.mkv", "a.mkv", tmp_path / "out2", "fast", runner=_fake_runner(calls=calls), python="PY")
    assert os.path.isabs(calls[-1][0][2]) and os.path.isabs(calls[-1][0][3])


def test_a_finished_report_is_reused_only_while_the_files_and_the_engine_are_unchanged(tmp_path):
    a, b = _media(tmp_path, "a.mkv", b"1"), _media(tmp_path, "b.mkv", b"2")
    calls = []
    p = run_pair(a, b, tmp_path, "fast", runner=_fake_runner(calls=calls), python="PY")
    assert run_pair(a, b, tmp_path, "fast", runner=_fake_runner(calls=calls), python="PY") == p and len(calls) == 1
    side = p.with_suffix(".meta.json")
    stored = json.loads(side.read_text(encoding="utf-8"))
    stored["files"][0]["mtime_ns"] += 1                                             # the sidecar no longer matches the files
    side.write_text(json.dumps(stored), encoding="utf-8")
    run_pair(a, b, tmp_path, "fast", runner=_fake_runner(calls=calls), python="PY")
    assert len(calls) == 2
    side.unlink()                                                                    # a report without a sidecar cannot be vouched for
    run_pair(a, b, tmp_path, "fast", runner=_fake_runner(calls=calls), python="PY")
    assert len(calls) == 3
    Path(a).write_bytes(b"changed")                                                  # a replaced file gets a new report, not the old one
    q = run_pair(a, b, tmp_path, "fast", runner=_fake_runner(calls=calls), python="PY")
    assert len(calls) == 4 and q != p and p.exists() and q.exists()
    stored = json.loads(q.with_suffix(".meta.json").read_text(encoding="utf-8"))
    stored["engine_tag"] = "00000000"                                                # the engine changed since
    q.with_suffix(".meta.json").write_text(json.dumps(stored), encoding="utf-8")
    run_pair(a, b, tmp_path, "fast", runner=_fake_runner(calls=calls), python="PY")
    assert len(calls) == 5


def test_fast_then_accurate_runs_the_engine_twice(tmp_path):
    a, b = _media(tmp_path, "a.mkv"), _media(tmp_path, "b.mkv")
    calls = []
    fast = run_pair(a, b, tmp_path / "o", "fast", runner=_fake_runner(calls=calls), python="PY")
    accurate = run_pair(a, b, tmp_path / "o", "accurate", runner=_fake_runner(calls=calls), python="PY")
    assert fast != accurate and len(calls) == 2
    assert "--fast" in calls[0][0] and "--accurate" in calls[1][0]
    assert json.loads(accurate.with_suffix(".meta.json").read_text(encoding="utf-8"))["mode"] == "accurate"
    assert run_pair(a, b, tmp_path / "o", "accurate", runner=_fake_runner(calls=calls), python="PY") == accurate and len(calls) == 2


def test_run_pair_failure_leaves_no_report_and_no_work_folder(tmp_path):
    a, b = _media(tmp_path, "a.mkv"), _media(tmp_path, "b.mkv")
    out = tmp_path / "out"
    assert run_pair(a, b, out, "fast", runner=_fake_runner(valid=False), python="PY") is None
    assert run_pair(a, b, out, "fast", runner=_fake_runner(rc=1), python="PY") is None
    assert run_pair(a, b, out, "fast", runner=lambda cmd, **kw: type("R", (), {"returncode": 0})(), python="PY") is None     # no report written at all
    assert not list(out.glob("*.json")) and not list(out.glob("*.txt")) and not list(out.glob("*.html")) and not list(out.glob("*.work"))


def test_a_failed_rerun_does_not_leave_the_previous_unverifiable_report_behind(tmp_path):
    a, b = _media(tmp_path, "a.mkv"), _media(tmp_path, "b.mkv")
    p = run_pair(a, b, tmp_path, "fast", runner=_fake_runner(), python="PY")
    p.with_suffix(".meta.json").unlink()
    assert run_pair(a, b, tmp_path, "fast", runner=_fake_runner(rc=1), python="PY") is None
    assert not p.exists() and not list(tmp_path.glob("*.json")) and not list(tmp_path.glob("*.work"))


def test_the_sidecar_is_written_atomically_with_no_temp_file_left(tmp_path):
    a, b = _media(tmp_path, "a.mkv"), _media(tmp_path, "b.mkv")
    out = tmp_path / "out"
    p = run_pair(a, b, out, "fast", runner=_fake_runner(), python="PY")
    assert not [f for f in out.iterdir() if ".tmp" in f.name]
    assert json.loads(p.with_suffix(".meta.json").read_text(encoding="utf-8"))["mode"] == "fast"


def test_a_failing_sidecar_replace_leaves_no_half_sidecar_no_temp_and_no_json(tmp_path, monkeypatch):
    a, b = _media(tmp_path, "a.mkv"), _media(tmp_path, "b.mkv")
    out = tmp_path / "out"
    real_replace = os.replace

    def flaky(src, dst):
        if str(dst).endswith(".meta.json"):
            raise PermissionError("sidecar locked")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", flaky)
    with pytest.raises(OSError):
        run_pair(a, b, out, "fast", runner=_fake_runner(), python="PY")
    assert not list(out.glob("*.meta.json")) and not [f for f in out.iterdir() if ".tmp" in f.name]
    assert not list(out.glob("*.json")) and not list(out.glob("*.work"))                 # the JSON is moved last: no report without its sidecar


def test_a_runner_that_raises_still_cleans_up(tmp_path):
    a, b = _media(tmp_path, "a.mkv"), _media(tmp_path, "b.mkv")

    def boom(cmd, **kw):
        raise OSError("python vanished")

    with pytest.raises(OSError):
        run_pair(a, b, tmp_path / "out", "fast", runner=boom, python="PY")
    assert not list((tmp_path / "out").glob("*.work"))


# ---- progress lines from the engine log (C10) ----

def test_read_progress_reads_only_complete_lines_and_resumes_from_the_offset(tmp_path):
    log = tmp_path / "x.log"
    first = b"[0%] Starting\nsome other line\n[15%] Analyzing frame pairs...\n"
    log.write_bytes(first + b"[2")
    offset, found = pixel.read_progress(log, 0)
    assert offset == len(first) and found == (15, "Analyzing frame pairs...")
    with open(log, "ab") as fh:
        fh.write(b"5%] Analyzed 1/69\r\n")
    offset2, found2 = pixel.read_progress(log, offset)
    assert found2 == (25, "Analyzed 1/69") and offset2 == log.stat().st_size
    assert pixel.read_progress(log, offset2) == (offset2, None)                      # nothing new
    log.write_bytes(b"no progress here\n[abc%] nope\n")
    assert pixel.read_progress(log, 0) == (len(b"no progress here\n[abc%] nope\n"), None)
    assert pixel.read_progress(tmp_path / "missing.log", 0) == (0, None)
    log.write_bytes(b"[250%] x\n")
    assert pixel.read_progress(log, 0)[1] == (100, "x")


def _progress_runner(text=b"[10%] Loading\n[50%] Analyzing frame pairs...\n", sleep=0.0):
    def run(cmd, **kw):
        out = kw["stdout"]
        if text:
            out.write(text.decode("utf-8"))
            out.flush()
        if sleep:
            import time
            time.sleep(sleep)
        Path(cmd[cmd.index("--output-json") + 1]).write_text(json.dumps({"comparison": {"winner": "tie"}}), encoding="utf-8")

        class R:
            returncode = 0
        return R()
    return run


def test_run_pair_reports_the_last_engine_percent_through_on_progress(tmp_path):
    a, b = _media(tmp_path, "a.mkv", b"1"), _media(tmp_path, "b.mkv", b"22")
    calls = []
    p = run_pair(a, b, tmp_path / "out", "fast", runner=_progress_runner(), python="PY", on_progress=lambda pct, msg, e: calls.append((pct, msg, e)))
    assert p is not None and calls
    pct, msg, elapsed = calls[-1]
    assert (pct, msg) == (50, "Analyzing frame pairs...") and elapsed >= 0


def test_a_silent_long_pair_sends_a_still_running_heartbeat(tmp_path):
    a, b = _media(tmp_path, "a.mkv", b"1"), _media(tmp_path, "b.mkv", b"22")
    ticks = [0.0]

    def clock():
        ticks[0] += 400.0
        return ticks[0]

    calls = []
    run_pair(a, b, tmp_path / "out", "fast", runner=_progress_runner(text=b"", sleep=0.3), python="PY",
             on_progress=lambda pct, msg, e: calls.append((pct, msg, e)), progress_poll_s=0.05, clock=clock)
    assert any(c[0] is None and c[1] == "still running" and c[2] >= 0 for c in calls)


def test_a_reused_report_never_calls_on_progress(tmp_path):
    a, b = _media(tmp_path, "a.mkv", b"1"), _media(tmp_path, "b.mkv", b"22")
    run_pair(a, b, tmp_path / "out", "fast", runner=_progress_runner(), python="PY")
    calls = []
    p = run_pair(a, b, tmp_path / "out", "fast", runner=_progress_runner(), python="PY", on_progress=lambda *x: calls.append(x))
    assert p is not None and calls == []


def test_a_failing_progress_callback_never_breaks_the_pair(tmp_path):
    a, b = _media(tmp_path, "a.mkv", b"1"), _media(tmp_path, "b.mkv", b"22")

    def boom(pct, msg, elapsed):
        raise RuntimeError("callback failed")

    assert run_pair(a, b, tmp_path / "out", "fast", runner=_progress_runner(), python="PY", on_progress=boom) is not None


def test_cli_and_pixel_use_one_pair_order():
    import itertools
    from videosuite import cli, pixel
    names = ["C:/m/Film.2160p.iT.mkv", "C:/m/Film.2160p.WEB.mkv", "C:/m/Film.2160p.iT.mp4"]
    keep = sorted(names, key=pixel.path_order_key)
    for a, b in itertools.combinations(keep, 2):
        assert pixel.ordered_pair(a, b) == (os.path.abspath(a), os.path.abspath(b))
        assert pixel.ordered_pair(b, a) == (os.path.abspath(a), os.path.abspath(b))


def test_cli_compare_feeds_each_pair_to_the_pixel_pass_in_pixel_order(monkeypatch, tmp_path):
    """Drives the real compare command: a case-sensitive sort (`WEB` before `iT`) would put the files the other way round."""
    import argparse
    from vs_helpers import make_record
    from videosuite import cli, pixel
    first, second = "C:/m/Film.2160p.iT.WEB-DL.mkv", "C:/m/Film.2160p.WEB.h265.mkv"
    recs = []
    for i, path in enumerate((second, first)):                     # hand them over in the "wrong" order
        r = make_record(name=os.path.basename(path))
        r["id"], r["source"]["path"] = f"id{i}", path
        recs.append(r)
    seen = []
    monkeypatch.setattr(cli, "run_pair", lambda a, b, *args, **kw: seen.append((a, b)) or tmp_path / "r.json")
    args = argparse.Namespace(all_candidates=True, top=5, mode="fast", out=str(tmp_path), json=False)
    assert cli._cmd_compare(args, recs, None, None, {}) == 0
    assert [tuple(os.path.abspath(x) for x in pair) for pair in seen] == [pixel.ordered_pair(first, second)]
    assert pixel.ordered_pair(first, second) == pixel.ordered_pair(second, first)
    assert os.path.abspath(seen[0][0]) == os.path.abspath(first)
