import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from videosuite import __version__, cli
from videosuite.device_profile import ProfileError
from vs_helpers import make_record

ROOT = Path(__file__).resolve().parents[2]
P81 = dict(profile=8, sub_profile="8.1", el_type="none", base_layer="hdr10", el_present=False)
FEL = dict(profile=7, sub_profile="7", el_type="unknown", base_layer="hdr10", el_present=True)
TRUEHD = ("truehd", 8, "Dolby TrueHD + Dolby Atmos", True, "atmos")
DDP = ("eac3", 6, "Dolby Digital Plus + Dolby Atmos", False, "atmos")
TV = "sony_bravia_8_ii/builtin_usb"
ALL_PLAYERS = ["galaxy_tab_s9_ultra/vlc", "galaxy_tab_s9_ultra/samsung_video", "sony_bravia_8_ii/builtin_usb", "sony_bravia_8_ii/kodi",
               "sony_bravia_8_ii/just_player", "vivobook_pro_16x/vlc", "vivobook_pro_16x/windows_player"]            # profile files in name order, players in file order


def _builder(table):
    return lambda path: table[path]


def _files(tmp_path, names):
    out = []
    for n in names:
        d = tmp_path / n.split("|")[0]
        d.mkdir(exist_ok=True)
        f = d / n.split("|")[1]
        f.write_bytes(b"x")
        out.append(str(f))
    return out


def _report(n1, n2, winner, cls, s1, s2, stage=""):
    return {"video1": {"filename": n1}, "video2": {"filename": n2},
            "comparison": {"winner": winner, "classification": cls, "video1_score": s1, "video2_score": s2, "decision_stage": stage}}


def _write_report(folder, name, *args, **kw):
    folder.mkdir(exist_ok=True)
    (folder / name).write_text(json.dumps(_report(*args, **kw)), encoding="utf-8")


@pytest.fixture
def p7_plays(monkeypatch):
    """These tests are about the text of a file that plays with a loss: here the TV shows profile 7 as HDR10."""
    real = cli.load_profiles

    def load(*a, **k):
        profiles = real(*a, **k)
        rule = next(p for p in profiles["sony_bravia_8_ii"]["players"] if p["id"] == "builtin_usb")["hdr_map"]["dv_p7_fel"]
        rule.update(out="hdr10", risk="none", qoe=60, conf="forum", note="example", src="plex_forum_bravia_dv")
        return profiles

    monkeypatch.setattr(cli, "load_profiles", load)


def _json(capsys):
    return json.loads(capsys.readouterr().out)


def _run(argv, table, capsys, **kw):
    rc = cli.main(argv, build_fn=_builder(table), **kw)
    cap = capsys.readouterr()
    return rc, cap.out, cap.err


# ---- facts ----

def test_version_json_handshake_needs_no_probe_paths_or_cache(capsys, monkeypatch):
    import platform
    from videosuite import pixel
    from videosuite.facts import FACTS_VERSION

    def forbidden(*args, **kwargs):
        pytest.fail("version must not probe, gather paths or access the cache")

    for name in ("_ffprobe_available", "_gather_paths", "load_or_build_record"):
        monkeypatch.setattr(cli, name, forbidden)
    assert cli.main(["version", "--json"]) == 0
    doc = _json(capsys)
    assert doc["schema"] == "videosuite-version/1"
    assert doc["tool_version"] == __version__ == "0.7.0"
    assert doc["schemas"] == {name: f"videosuite-{name}/1" for name in
                              ("facts", "score", "rank", "compare", "devices", "version", "settings", "compare-plan", "record-snapshot", "quick")} | {"record": "media-record/1"}
    assert doc["facts_version"] == FACTS_VERSION
    assert doc["engine_tag"] == pixel.ENGINE_TAG
    assert doc["engine_files"] == list(pixel.ENGINE_FILES)
    assert doc["rules_versions"] == {"galaxy_tab_s9_ultra": 3, "sony_bravia_8_ii": 3, "vivobook_pro_16x": 3}
    assert doc["python"] == platform.python_version()
    assert doc["capabilities"] == cli.CAPABILITIES == ["devices", "version", "device_quality", "best_player", "guards", "settings", "score_partial", "pair_progress", "calibration", "offline_payload", "compare_all", "compare_plan", "neutral_only", "record_snapshot", "quick_recommendations"]
    assert set(doc["settings"]) == {"path", "loaded", "errors", "applied_count"}
    assert doc["settings"]["loaded"] is False and doc["settings"]["applied_count"] == 0


def test_version_reports_broken_profiles_and_still_succeeds(capsys, monkeypatch):
    def broken():
        raise ProfileError("x.json: bad")

    monkeypatch.setattr(cli, "load_profiles", broken)
    assert cli.main(["version", "--json"]) == 0
    doc = _json(capsys)
    assert doc["rules_versions"] == {} and doc["profiles_error"] == "x.json: bad"
    assert set(doc["settings"]) == {"path", "loaded", "errors", "applied_count"}


def test_version_text_is_one_line(capsys):
    assert cli.main(["version"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1 and lines[0].startswith("videosuite 0.7.0 (engine ")
    assert ", Python " in lines[0] and ", facts version 3); settings: " in lines[0]
    assert lines[0].endswith(" (not found)")

def test_facts_json_is_a_versioned_object_with_records(tmp_path, capsys):
    (f,) = _files(tmp_path, ["d|Film.mkv"])
    rc = cli.main(["facts", f, "--json"], build_fn=_builder({f: make_record(name=f)}))
    doc = _json(capsys)
    assert rc == 0 and doc["schema"] == "videosuite-facts/1" and doc["tool_version"] == __version__
    assert isinstance(doc["records"], list) and doc["records"][0]["source"]["path"] == f and doc["records"][0]["facts_version"] == 3


def test_facts_text_is_one_line_per_file_and_names_a_failed_probe(tmp_path, capsys):
    ok, bad = _files(tmp_path, ["d|Film.mkv", "d|Broken.mkv"])
    broken = make_record(name=bad)
    broken["source"]["probe_coverage"] = "failed"
    rc, out, err = _run(["facts", ok, bad], {ok: make_record(name=ok, dv=P81, audio=[TRUEHD, DDP]), bad: broken}, capsys)
    lines = out.strip().splitlines()
    assert rc == 0 and "hevc 3840x2160 10-bit, HDR dolby_vision+hdr10 (DV 8.1, no enhancement layer), truehd 8ch+eac3 6ch, trust 100" in lines[0]
    assert lines[1].startswith("Broken.mkv: could not be probed") and "None" not in lines[1]


def test_non_latin_file_names_do_not_crash_a_cp1252_pipe(tmp_path, monkeypatch):
    (f,) = _files(tmp_path, ["d|Фильм 2160p.mkv"])
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="cp1252"))       # what a subprocess pipe gives on Windows
    assert cli.main(["facts", f], build_fn=_builder({f: make_record(name=f)})) == 0
    sys.stdout.flush()
    assert "Фильм 2160p.mkv" in raw.getvalue().decode("utf-8")


def test_non_latin_file_names_survive_a_real_cp1252_subprocess_pipe(tmp_path):
    f = tmp_path / "日本語 Фильм ñ.mkv"
    f.write_bytes(b"x")
    code = ("import sys\nsys.path[:0] = [sys.argv[1], sys.argv[2]]\nfrom vs_helpers import make_record\nfrom videosuite import cli\n"
            "sys.exit(cli.main(sys.argv[3:], build_fn=lambda p: make_record(name=p)))")
    env = dict(os.environ, PYTHONIOENCODING="cp1252", PYTHONUTF8="0", VC_CACHE_DIR=str(tmp_path / "cache"),
               LC_ALL="C.UTF-8", LANG="C.UTF-8")      # a UTF-8 locale for the non-Latin file name on POSIX (a C locale would break it)
    for extra in ([], ["--json"]):
        res = subprocess.run([sys.executable, "-c", code, str(ROOT), str(ROOT / "tests" / "unit"), "facts", str(f)] + extra,
                             capture_output=True, env=env, timeout=120)
        assert res.returncode == 0, res.stderr.decode("utf-8", "replace")
        assert "日本語 Фильм ñ.mkv" in res.stdout.decode("utf-8")


# ---- input handling ----

def test_unreadable_files_exit_3_and_directories_are_not_files(tmp_path, capsys):
    assert cli.main(["facts", str(tmp_path / "missing.mkv")], build_fn=_builder({})) == 3
    assert "not found" in capsys.readouterr().err
    folder = tmp_path / "Folder.mkv"
    folder.mkdir()
    rc = cli.main(["facts", str(folder)], build_fn=_builder({}))
    assert rc == 3 and "not a file" in capsys.readouterr().err


def test_paths_are_made_absolute_and_a_missing_ffprobe_is_exit_4(tmp_path, monkeypatch, capsys):
    (f,) = _files(tmp_path, ["d|Film.mkv"])
    monkeypatch.chdir(tmp_path / "d")
    seen = []
    assert cli.main(["facts", "Film.mkv"], build_fn=lambda p: seen.append(p) or make_record(name=p)) == 0
    assert seen == [os.path.abspath("Film.mkv")]
    import remux_planner
    monkeypatch.setattr(remux_planner, "_ffprobe_exe", lambda: None)
    assert cli.main(["facts", f]) == 4
    assert "ffprobe was not found" in capsys.readouterr().err
    assert cli.main(["facts", f], build_fn=lambda p: make_record(name=p)) == 0                  # an injected builder needs no ffprobe


def test_list_file_adds_paths_one_per_line_in_utf8(tmp_path, capsys):
    a, b, c = _files(tmp_path, ["d|A.mkv", "d|Б ñ.mkv", "d|C.mkv"])
    lst = tmp_path / "list.txt"
    lst.write_text("﻿" + a + "\n\n  " + b + "  \n" + c + "\n", encoding="utf-8")
    table = {p: make_record(name=p) for p in (a, b, c)}
    rc, out, err = _run(["facts", "--list", str(lst), "--json"], table, capsys)
    assert rc == 0 and [Path(r["source"]["path"]).name for r in json.loads(out)["records"]] == ["A.mkv", "Б ñ.mkv", "C.mkv"]
    rc, out, err = _run(["facts", a, "--list", str(lst), "--json"], table, capsys)
    assert len(json.loads(out)["records"]) == 3                                                   # a path named twice is one file
    assert cli.main(["facts", "--list", str(tmp_path / "nope.txt")], build_fn=_builder(table)) == 2
    assert "cannot read --list file" in capsys.readouterr().err
    assert cli.main(["facts"], build_fn=_builder(table)) == 2 and "at least one file" in capsys.readouterr().err


def test_deep_dv_cache_options_and_the_isolated_cache(tmp_path, monkeypatch, capsys):
    (f,) = _files(tmp_path, ["d|Film.mkv"])
    built = []

    def fake_build(path, deep_dv=False):
        built.append(deep_dv)
        return make_record(name=path)

    monkeypatch.setattr(cli, "build_record", fake_build)
    monkeypatch.setattr(cli, "_ffprobe_available", lambda: True)
    cache = tmp_path / "mycache"
    assert cli.main(["facts", f, "--json", "--cache-dir", str(cache)]) == 0 and cli.main(["facts", f, "--json", "--deep-dv", "--cache-dir", str(cache)]) == 0
    assert built == [False, True]
    assert len(list(cache.glob("*.json"))) == 1 and len(list((cache / "deep").glob("*.json"))) == 1       # the two kinds never mix
    capsys.readouterr()
    assert cli.main(["facts", f, "--json", "--no-cache", "--cache-dir", str(tmp_path / "nocache")]) == 0
    assert not (tmp_path / "nocache").exists()
    assert not list(Path(os.environ["VC_CACHE_DIR"]).rglob("*.json"))                             # the default cache is the per-test folder


# ---- score ----

def test_score_json_lists_every_player_by_default_and_respects_filters(tmp_path, capsys):
    (f,) = _files(tmp_path, ["d|Film.mkv"])
    rec = make_record(name=f, dv=P81)
    rc = cli.main(["score", f, "--json"], build_fn=_builder({f: rec}))
    doc = _json(capsys)
    assert rc == 0 and doc["schema"] == "videosuite-score/1" and doc["tool_version"] == __version__
    assert list(doc["records"][0]["playback"]) == ALL_PLAYERS
    cli.main(["score", f, "--device", "sony_bravia_8_ii", "--json"], build_fn=_builder({f: rec}))
    assert list(_json(capsys)["records"][0]["playback"]) == ["sony_bravia_8_ii/builtin_usb", "sony_bravia_8_ii/kodi", "sony_bravia_8_ii/just_player"]
    cli.main(["score", f, "--device", "sony_bravia_8_ii", "--player", "kodi", "--json"], build_fn=_builder({f: rec}))
    assert list(_json(capsys)["records"][0]["playback"]) == ["sony_bravia_8_ii/kodi"]
    cli.main(["score", f, "--device", "sony_bravia_8_ii", "--player", "all", "--json"], build_fn=_builder({f: rec}))
    assert len(_json(capsys)["records"][0]["playback"]) == 3


def test_score_attaches_a_best_player_hint_per_device_with_two_or_more_players(tmp_path, capsys):
    (f,) = _files(tmp_path, ["d|Film.mkv"])
    rec = make_record(name=f, dv=P81)
    assert cli.main(["score", f, "--json"], build_fn=_builder({f: rec})) == 0
    best = _json(capsys)["records"][0]["best_player"]
    assert set(best) == {"sony_bravia_8_ii", "galaxy_tab_s9_ultra", "vivobook_pro_16x"}
    for dev, hint in best.items():
        assert set(hint) == {"player", "label", "verdict", "score", "default_player", "switch", "reason"}
    assert best["sony_bravia_8_ii"]["default_player"] == "builtin_usb"
    cli.main(["score", f, "--device", "sony_bravia_8_ii", "--player", "kodi", "--json"], build_fn=_builder({f: rec}))
    assert _json(capsys)["records"][0]["best_player"] == {}                 # one evaluated player: nothing to recommend
    assert cli.main(["score", f], build_fn=_builder({f: rec})) == 0
    assert "Best player per device:" in capsys.readouterr().out


def test_bad_device_player_and_profiles_exit_2_with_a_message_never_a_traceback(tmp_path, capsys, monkeypatch):
    (f,) = _files(tmp_path, ["d|Film.mkv"])
    t = {f: make_record(name=f)}
    assert cli.main(["score", f, "--device", "nope"], build_fn=_builder(t)) == 2
    assert "unknown device 'nope'" in capsys.readouterr().err
    assert cli.main(["score", f, "--device", "sony_bravia_8_ii", "--player", "nope"], build_fn=_builder(t)) == 2
    assert "unknown player" in capsys.readouterr().err
    assert cli.main(["score", f, "--player", "kodi"], build_fn=_builder(t)) == 2
    assert "--player needs a specific --device" in capsys.readouterr().err

    def broken(*a, **k):
        raise ProfileError("galaxy.json: audio.ac3: bad rule")

    monkeypatch.setattr(cli, "load_profiles", broken)
    assert cli.main(["score", f], build_fn=_builder(t)) == 2
    assert "bad rule" in capsys.readouterr().err
    with pytest.raises(SystemExit):                                                                # argparse's own usage errors stay argparse's
        cli.main(["score", f, "--fs", "ext4"], build_fn=_builder(t))


def test_score_text_shows_the_table_the_issues_with_confidence_and_the_verification(tmp_path, capsys, p7_plays):
    a, b = _files(tmp_path, ["d|A.mkv", "d|B.mkv"])
    ra = make_record(name=a, dv=FEL, audio=[TRUEHD, DDP], claims={"claimed_hdr": ["dolby_vision"]})
    rb = make_record(name=b, dv=P81, audio=[TRUEHD], claims={"claimed_hdr": ["dolby_vision"]})
    rb["hdr"]["dolby_vision"]["status"] = "no_dv"                                                  # claims DV, measured not DV: a veto
    rc, out, err = _run(["score", a, b, "--device", "sony_bravia_8_ii", "--player", "builtin_usb"], {a: ra, b: rb}, capsys)
    assert rc == 0
    assert "Sony USB media player (built-in)" in out
    lines = out.splitlines()
    title = next(l for l in lines if l.endswith("[sony_bravia_8_ii/builtin_usb]"))
    assert lines[lines.index(title) - 1] == "" and " - Sony USB media player (built-in)  [sony_bravia_8_ii/builtin_usb]" in title
    header = next(line for line in lines if line.startswith("file"))
    assert header.split() == ["file", "verdict", "score", "range", "evidence", "you", "will", "see", "you", "will", "hear", "subtitles"]
    assert "PLAYS_DEGRADED" in out and "HDR10 (Dolby Vision layer ignored)" in out and "EAC3 6ch (Atmos bed only)" in out and "WONT_PLAY" in out
    for row in lines[lines.index(header) + 1:lines.index(header) + 3]:
        assert row.split()[-1] == "-"                                                                # no subtitles in the file
    assert "  A.mkv:" in lines and "  B.mkv:" in lines
    assert "    [warn/forum] Dolby Vision is not used on this player" in out
    assert "    hint: dovi_tool mode 2" in out
    assert "    [veto/official] this player cannot decode any audio track" in out
    a_block = lines[lines.index("  A.mkv:") + 1:lines.index("  B.mkv:")]
    assert any(l.startswith("    [info/forum] the least certain rule used is") for l in a_block)
    order = [{"veto": 0, "warn": 1, "risk": 2, "info": 3}[l.split("[")[1].split("/")[0]] for l in a_block if l.startswith("    [")]
    assert order == sorted(order) and order[0] == 1 and order[-1] == 3
    assert "B.mkv: [error] fake_dv" in out and "B.mkv: VERIFICATION VETO (fake_dv)" in out
    assert "A.mkv" not in out.split("Verification:")[1]                                              # A has nothing to report
    assert [l for l in lines if l.strip()][-1] == cli.EVIDENCE_LEGEND and lines[-2] == ""
    assert out.index("Verification:") < out.index(cli.EVIDENCE_LEGEND)


def test_evidence_legend_names_the_six_words_in_order():
    assert cli.EVIDENCE_LEGEND == ("Evidence (weakest rule used): official = the maker's documentation; owner = tested by you; "
                                   "reviewed = a professional review; forum = user reports; inferred = our deduction; unknown = no information. "
                                   "A score range (for example 69-99) means the result is uncertain.")
    for word in cli.CONFIDENCE:
        assert f"{word} = " in cli.EVIDENCE_LEGEND


def test_score_text_says_a_large_file_needs_exfat_or_ntfs_when_no_fs_is_given(tmp_path, capsys):
    (f,) = _files(tmp_path, ["d|Big.mkv"])
    rec = make_record(name=f, size_bytes=25 * 1024 ** 3)
    rc, out, err = _run(["score", f, "--device", "sony_bravia_8_ii", "--player", "builtin_usb"], {f: rec}, capsys)
    assert rc == 0 and "    [info/official] the file is over 4 GB: the USB drive must be exFAT or NTFS" in out


def test_score_text_subtitles_column_shows_the_choice_a_dash_or_none_usable(tmp_path, capsys):
    a, b, c = _files(tmp_path, ["d|Srt.mkv", "d|Pgs.mkv", "d|Plain.mkv"])
    table = {a: make_record(name=a, subtitles=["subrip"]), b: make_record(name=b, subtitles=["hdmv_pgs_subtitle"]), c: make_record(name=c)}
    rc, out, err = _run(["score", a, b, c, "--device", "sony_bravia_8_ii", "--player", "builtin_usb"], table, capsys)
    rows = {l.split()[0]: l for l in out.splitlines() if l.split() and l.split()[0] in ("Srt.mkv", "Pgs.mkv", "Plain.mkv") and not l.endswith(":")}
    assert rows["Srt.mkv"].endswith("subrip") and rows["Pgs.mkv"].endswith("none usable") and rows["Plain.mkv"].endswith(" -")


def test_score_text_collapses_hdr_uncertain_lines_unless_verbose(tmp_path, capsys):
    (f,) = _files(tmp_path, ["d|Film.mkv"])
    rec = make_record(name=f)                                                                      # SDR on Kodi: an uncertain (forum) rule
    args = ["score", f, "--device", "sony_bravia_8_ii", "--player", "kodi"]
    assert cli.main(args + ["--json"], build_fn=_builder({f: rec})) == 0
    issues = _json(capsys)["records"][0]["playback"]["sony_bravia_8_ii/kodi"]["issues"]
    assert [i["code"] for i in issues].count("hdr_uncertain") == 1
    rc, out, err = _run(args, {f: rec}, capsys)
    assert rc == 0 and "the picture path rests on" not in out and "    [info/forum] the HDR picture path is not verified on this player (--verbose gives the reason)" in out
    assert cli.EVIDENCE_LEGEND in out
    rc, out2, err = _run(args + ["--verbose"], {f: rec}, capsys)
    assert rc == 0 and "the picture path rests on" in out2 and "is not verified on this player" not in out2


def test_lang_and_fs_options_reach_the_evaluator(tmp_path, capsys):
    (f,) = _files(tmp_path, ["d|Film.mkv"])
    rec = make_record(name=f, size_bytes=70_000_000_000, audio=[("eac3", 6, "", False, "none", "fre"), ("eac3", 6, "", False, "none", "eng")])
    cli.main(["score", f, "--device", "sony_bravia_8_ii", "--player", "builtin_usb", "--fs", "fat32", "--lang", "fr", "--json"], build_fn=_builder({f: rec}))
    res = _json(capsys)["records"][0]["playback"][TV]
    assert res["verdict"] == "WONT_PLAY" and res["audio_language"] == "fre"


# ---- rank ----

def test_rank_json_is_a_versioned_object_and_fuses_quality_and_playback(tmp_path, capsys):
    a, b = _files(tmp_path, ["x|A.mkv", "y|B.mkv"])
    reports = tmp_path / "reports"
    _write_report(reports, "A_vs_B.json", "A.mkv", "B.mkv", "video1", "hard_win", 60, 50)
    ra = make_record(name=a, dv=FEL, audio=[TRUEHD])                                      # TV: silent
    rb = make_record(name=b, dv=P81)
    rc = cli.main(["rank", a, b, "--reports", str(reports), "--device", "sony_bravia_8_ii", "--player", "builtin_usb", "--json"],
                  build_fn=_builder({a: ra, b: rb}))
    out = _json(capsys)
    tv = out["devices"][TV]
    assert rc == 0 and out["schema"] == "videosuite-rank/1" and out["tool_version"] == __version__
    assert [r["label"] for r in out["quality"]] == ["A.mkv", "B.mkv"]
    assert [r["label"] for r in tv["ranking"]] == ["B.mkv"] and [r["label"] for r in tv["will_not_play"]] == ["A.mkv"]
    assert tv["will_not_play"][0]["why"].startswith("A.mkv will not play: ") and tv["ranking"][0]["ranking_score"] is not None


def test_every_json_command_honours_its_contract(tmp_path, capsys):
    a, b, c = _files(tmp_path, ["x|A.mkv", "y|B.mkv", "z|C.mkv"])
    table = {a: make_record(name=a, dv=P81, size_bytes=1), b: make_record(name=b, size_bytes=2), c: make_record(name=c, size_bytes=3)}
    reports = tmp_path / "reports"
    _write_report(reports, "A_vs_B.json", "A.mkv", "B.mkv", "video1", "hard_win", 60, 50)

    def doc(argv):
        assert cli.main(argv + ["--json"], build_fn=_builder(table), runner=_ok_runner) == 0
        out = _json(capsys)
        assert out["schema"] == f"videosuite-{argv[0]}/1" and out["tool_version"] == __version__
        return out

    facts = doc(["facts", a, b])
    assert isinstance(facts["records"], list) and all(r["schema"] == "media-record/1" for r in facts["records"])
    score = doc(["score", a, b, "--device", "vivobook_pro_16x"])
    assert isinstance(score["records"], list) and all(isinstance(r["playback"], dict) and r["playback"] for r in score["records"])
    rank = doc(["rank", a, b, c, "--reports", str(reports), "--device", "vivobook_pro_16x"])
    types = {"quality": list, "same_picture_groups": list, "not_compared": list, "missing_pairs": list, "devices": dict, "weights": dict}
    assert all(isinstance(rank[k], t) for k, t in types.items())
    assert {"id", "label", "games", "margin", "quality_score", "rank"} <= set(rank["quality"][0])
    assert rank["not_compared"] == ["C.mkv"] and rank["missing_pairs"] == [["A.mkv", "C.mkv"], ["B.mkv", "C.mkv"]]
    for key, dev in rank["devices"].items():
        assert key in ("vivobook_pro_16x/vlc", "vivobook_pro_16x/windows_player")
        assert {"ranking", "will_not_play", "not_compared", "crossing", "crossing_note"} <= set(dev)
        assert all({"label", "device_rank", "device_score", "ranking_score", "verdict", "reasons", "why", "effective_hdr"} <= set(r) for r in dev["ranking"])
    compare = doc(["compare", a, b, "--out", str(tmp_path / "out")])
    assert {"mode", "estimate", "shortlist", "dropped", "pairs", "failed"} <= set(compare)
    assert compare["failed"] == 0 and isinstance(compare["pairs"], list) and set(compare["pairs"][0]) == {"a", "b", "report"}


def test_rank_ignores_unrelated_unreadable_oversized_partial_and_foreign_reports(tmp_path, capsys, monkeypatch):
    a, b = _files(tmp_path, ["x|A.mkv", "y|B.mkv"])
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "a.json").write_text('{"hello": 1}', encoding="utf-8")
    (reports / "b.json").write_text("[1, 2]", encoding="utf-8")
    (reports / "c.json").write_bytes(b"\xff\xfe\x00garbage\x80")                           # not UTF-8
    (reports / "d.json").write_text(json.dumps(_report("A.mkv", "B.mkv", "tie", "tie", 1, 1)).replace('"A.mkv"', '["A.mkv"]'), encoding="utf-8")
    _write_report(reports, "e.json", "Other1.mkv", "Other2.mkv", "video1", "hard_win", 60, 50)
    _write_report(reports, "A_vs_B_fast_1.partial.json", "A.mkv", "B.mkv", "video1", "hard_win", 90, 10)
    _write_report(reports, "A_vs_B_fast_1.meta.json", "A.mkv", "B.mkv", "video1", "hard_win", 90, 10)
    table = {a: make_record(name=a), b: make_record(name=b)}
    rc = cli.main(["rank", a, b, "--reports", str(reports), "--device", "sony_bravia_8_ii", "--json"], build_fn=_builder(table))
    out = _json(capsys)
    assert rc == 0 and out["missing_pairs"] == [["A.mkv", "B.mkv"]] and [q["quality_score"] for q in out["quality"]] == [None, None]
    _write_report(reports, "big.json", "A.mkv", "B.mkv", "video1", "hard_win", 60, 50)
    monkeypatch.setattr(cli, "MAX_REPORT_BYTES", 10)                                          # every report is now "too big"
    cli.main(["rank", a, b, "--reports", str(reports), "--device", "sony_bravia_8_ii", "--json"], build_fn=_builder(table))
    assert _json(capsys)["missing_pairs"] == [["A.mkv", "B.mkv"]]
    monkeypatch.setattr(cli, "MAX_REPORT_BYTES", 50 * 1024 * 1024)
    cli.main(["rank", a, b, "--reports", str(reports), "--device", "sony_bravia_8_ii", "--json"], build_fn=_builder(table))
    assert _json(capsys)["missing_pairs"] == []                                               # now only big.json counts


def test_load_pair_reports_reads_mode_and_time_from_the_sidecar(tmp_path):
    reports = tmp_path / "r"
    _write_report(reports, "A_vs_B_accurate_abc.json", "A.mkv", "B.mkv", "video1", "hard_win", 60, 50)
    (reports / "A_vs_B_accurate_abc.meta.json").write_text(json.dumps({"mode": "accurate", "finished_at": 1234.5, "files": [], "engine_tag": "x"}), encoding="utf-8")
    _write_report(reports, "C_vs_D_fast_def.json", "C.mkv", "D.mkv", "tie", "equivalence", 60, 60)                 # no sidecar: the name says fast
    _write_report(reports, "E_vs_F.json", "E.mkv", "F.mkv", "tie", "tie", 60, 60)                                  # old report: unknown mode
    (reports / "G_vs_H.json").write_text(json.dumps(_report("G.mkv", "H.mkv", "tie", "tie", 1, 1)), encoding="utf-8")
    (reports / "G_vs_H.meta.json").write_text("{not json", encoding="utf-8")
    items = {i["name1"]: i for i in cli.load_pair_reports(reports)}
    assert set(items) == {"A.mkv", "C.mkv", "E.mkv", "G.mkv"}
    assert items["A.mkv"]["pair"]["mode"] == "accurate" and items["A.mkv"]["mtime"] == 1234.5 and items["A.mkv"]["pair"]["mtime"] == 1234.5
    assert items["C.mkv"]["pair"]["mode"] == "fast" and items["C.mkv"]["mtime"] > 1e9
    assert items["E.mkv"]["pair"]["mode"] is None and items["G.mkv"]["pair"]["mode"] is None
    assert set(items["A.mkv"]) == {"name1", "name2", "pair", "mtime", "files"}
    assert cli.load_pair_reports(tmp_path / "nowhere") == []


# ---- stale pair reports (the sidecar must match the current files and the engine) ----

def _sidecar(reports, report_name, files, mode, engine_tag=None, finished_at=None):
    """Write ``<report>.meta.json`` as pixel.run_pair does; ``files`` are (path, size, mtime_ns) triples (or None for no key)."""
    from videosuite import pixel
    meta = {"mode": mode, "engine_tag": engine_tag or pixel.ENGINE_TAG, "finished_at": finished_at or 1000.0}
    if files is not None:
        meta["files"] = [{"path": p, "size": s, "mtime_ns": m} for p, s, m in files]
    (reports / report_name).with_suffix(".meta.json").write_text(json.dumps(meta), encoding="utf-8")


def _state(path, size=None, mtime_ns=None):
    st = os.stat(path)
    return (path, st.st_size if size is None else size, st.st_mtime_ns if mtime_ns is None else mtime_ns)


def _rank(argv_files, reports, table, capsys, *extra):
    cli.main(["rank"] + list(argv_files) + ["--reports", str(reports), "--device", "sony_bravia_8_ii", "--json"] + list(extra), build_fn=_builder(table))
    return _json(capsys)


def test_load_pair_reports_returns_the_sidecar_file_list_or_none(tmp_path):
    reports = tmp_path / "r"
    _write_report(reports, "A_vs_B_fast_1.json", "A.mkv", "B.mkv", "video1", "hard_win", 60, 50)
    files = [("C:/m/A.mkv", 1, 2), ("C:/m/B.mkv", 3, 4)]
    _sidecar(reports, "A_vs_B_fast_1.json", files, "fast")
    _write_report(reports, "C_vs_D_fast_1.json", "C.mkv", "D.mkv", "tie", "tie", 1, 1)                    # no sidecar
    items = {i["name1"]: i for i in cli.load_pair_reports(reports)}
    assert items["A.mkv"]["files"] == [{"path": p, "size": s, "mtime_ns": m} for p, s, m in files]
    assert items["C.mkv"]["files"] is None


@pytest.mark.parametrize("files", [None, [], "nope", [{"path": "x", "size": 1}], [{"path": 1, "size": 1, "mtime_ns": 1}], ["x"]])
def test_load_pair_reports_treats_an_invalid_file_list_as_no_list(tmp_path, files):
    reports = tmp_path / "r"
    _write_report(reports, "A_vs_B_fast_1.json", "A.mkv", "B.mkv", "video1", "hard_win", 60, 50)
    meta = {"mode": "fast", "engine_tag": "x", "finished_at": 5.0}
    if files is not None:
        meta["files"] = files
    (reports / "A_vs_B_fast_1.meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (item,) = cli.load_pair_reports(reports)
    assert item["files"] is None and item["mtime"] == 5.0


def test_a_report_made_from_a_file_of_another_size_is_ignored_and_the_fresh_fast_report_decides(tmp_path, capsys):
    a, b = _files(tmp_path, ["x|A.mkv", "y|B.mkv"])
    reports = tmp_path / "reports"
    table = {a: make_record(name=a), b: make_record(name=b)}
    _write_report(reports, "A_vs_B_accurate_1.json", "A.mkv", "B.mkv", "video2", "hard_win", 50, 60)               # B wins, but about an old A
    _sidecar(reports, "A_vs_B_accurate_1.json", [_state(a, size=999), _state(b)], "accurate")
    _write_report(reports, "A_vs_B_fast_2.json", "A.mkv", "B.mkv", "video1", "hard_win", 60, 50)                  # A wins, matches the files now
    _sidecar(reports, "A_vs_B_fast_2.json", [_state(a), _state(b)], "fast")
    out = _rank([a, b], reports, table, capsys)
    assert [q["label"] for q in out["quality"]] == ["A.mkv", "B.mkv"]                                         # the fast report, not the accurate one
    assert out["stale_reports"] == [{"name1": "A.mkv", "name2": "B.mkv", "mode": "accurate", "reason": "file changed"}]
    assert out["legacy_reports"] == [] and out["missing_pairs"] == []


def test_a_changed_mtime_or_a_moved_file_makes_a_report_stale(tmp_path, capsys):
    a, b = _files(tmp_path, ["x|A.mkv", "y|B.mkv"])
    reports = tmp_path / "reports"
    table = {a: make_record(name=a), b: make_record(name=b)}
    _write_report(reports, "A_vs_B_fast_1.json", "A.mkv", "B.mkv", "video1", "hard_win", 60, 50)
    _sidecar(reports, "A_vs_B_fast_1.json", [_state(a, mtime_ns=1), _state(b)], "fast")
    out = _rank([a, b], reports, table, capsys)
    assert [s["reason"] for s in out["stale_reports"]] == ["file changed"] and out["not_compared"] == ["A.mkv", "B.mkv"]
    _sidecar(reports, "A_vs_B_fast_1.json", [(str(tmp_path / "elsewhere" / "A.mkv"),) + _state(a)[1:], _state(b)], "fast")   # same name, size and time, other folder
    assert [s["reason"] for s in _rank([a, b], reports, table, capsys)["stale_reports"]] == ["file changed"]


def test_a_sidecar_that_matches_the_current_files_is_used(tmp_path, capsys):
    a, b = _files(tmp_path, ["x|A.mkv", "y|B.mkv"])
    reports = tmp_path / "reports"
    table = {a: make_record(name=a), b: make_record(name=b)}
    _write_report(reports, "A_vs_B_fast_1.json", "A.mkv", "B.mkv", "video2", "hard_win", 50, 60)
    _sidecar(reports, "A_vs_B_fast_1.json", [_state(a), _state(b)], "fast")
    out = _rank([a, b], reports, table, capsys)
    assert [q["label"] for q in out["quality"]] == ["B.mkv", "A.mkv"] and out["stale_reports"] == [] and out["legacy_reports"] == []


@pytest.mark.parametrize("files", [[], None])
def test_a_sidecar_without_a_usable_file_list_is_legacy_and_still_used(tmp_path, capsys, files):
    a, b = _files(tmp_path, ["x|A.mkv", "y|B.mkv"])
    reports = tmp_path / "reports"
    table = {a: make_record(name=a), b: make_record(name=b)}
    _write_report(reports, "A_vs_B_accurate_1.json", "A.mkv", "B.mkv", "video2", "hard_win", 50, 60)
    _sidecar(reports, "A_vs_B_accurate_1.json", files, "accurate", engine_tag="long-gone")                       # no list: no staleness check at all
    out = _rank([a, b], reports, table, capsys)
    assert [q["label"] for q in out["quality"]] == ["B.mkv", "A.mkv"]
    assert out["stale_reports"] == [] and out["legacy_reports"] == [{"name1": "A.mkv", "name2": "B.mkv"}]


def test_a_report_without_any_sidecar_is_legacy_too(tmp_path, capsys):
    a, b = _files(tmp_path, ["x|A.mkv", "y|B.mkv"])
    reports = tmp_path / "reports"
    _write_report(reports, "A_vs_B.json", "A.mkv", "B.mkv", "video1", "hard_win", 60, 50)
    out = _rank([a, b], reports, {a: make_record(name=a), b: make_record(name=b)}, capsys)
    assert out["legacy_reports"] == [{"name1": "A.mkv", "name2": "B.mkv"}] and out["stale_reports"] == [] and out["missing_pairs"] == []


def test_a_report_from_another_engine_is_stale(tmp_path, capsys):
    a, b = _files(tmp_path, ["x|A.mkv", "y|B.mkv"])
    reports = tmp_path / "reports"
    table = {a: make_record(name=a), b: make_record(name=b)}
    _write_report(reports, "A_vs_B_fast_1.json", "A.mkv", "B.mkv", "video1", "hard_win", 60, 50)
    _sidecar(reports, "A_vs_B_fast_1.json", [_state(a), _state(b)], "fast", engine_tag="0ldengin")
    out = _rank([a, b], reports, table, capsys)
    assert out["stale_reports"] == [{"name1": "A.mkv", "name2": "B.mkv", "mode": "fast", "reason": "engine changed"}]
    assert out["not_compared"] == ["A.mkv", "B.mkv"] and out["missing_pairs"] == [["A.mkv", "B.mkv"]]


def test_rank_marks_a_sidecar_with_the_old_metadata_engine_tag_stale(tmp_path, capsys):
    import hashlib
    from videosuite import pixel

    parts = []
    for name in ("video_comparator.py", "enhanced_comparator.py"):
        st = (ROOT / name).stat()
        parts.append(f"{st.st_size}:{st.st_mtime_ns}")
    old_tag = hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:8]
    assert old_tag != pixel.ENGINE_TAG
    a, b = _files(tmp_path, ["x|A.mkv", "y|B.mkv"])
    reports = tmp_path / "reports"
    _write_report(reports, "old_fast_1.json", "A.mkv", "B.mkv", "video1", "hard_win", 60, 50)
    _sidecar(reports, "old_fast_1.json", [_state(a), _state(b)], "fast", engine_tag=old_tag)
    out = _rank([a, b], reports, {a: make_record(name=a), b: make_record(name=b)}, capsys)
    assert [report["reason"] for report in out["stale_reports"]] == ["engine changed"]


def test_the_input_order_does_not_change_which_reports_are_stale(tmp_path, capsys):
    a, b, c = _files(tmp_path, ["x|A.mkv", "y|B.mkv", "z|C.mkv"])
    reports = tmp_path / "reports"
    table = {p: make_record(name=p) for p in (a, b, c)}
    _write_report(reports, "A_vs_B_fast_1.json", "A.mkv", "B.mkv", "video1", "hard_win", 60, 50)
    _sidecar(reports, "A_vs_B_fast_1.json", [_state(a, size=999), _state(b)], "fast")
    _write_report(reports, "B_vs_C_fast_1.json", "B.mkv", "C.mkv", "video1", "hard_win", 60, 50)
    _sidecar(reports, "B_vs_C_fast_1.json", [_state(b), _state(c)], "fast")
    results = []
    for order in ([a, b, c], [c, b, a], [b, c, a]):
        out = _rank(order, reports, table, capsys)
        results.append((out["stale_reports"], sorted(q["label"] for q in out["quality"] if q["games"]), out["legacy_reports"]))
    assert results[0] == results[1] == results[2]
    assert results[0][0] == [{"name1": "A.mkv", "name2": "B.mkv", "mode": "fast", "reason": "file changed"}] and results[0][1] == ["B.mkv", "C.mkv"]


def test_a_report_about_files_outside_the_inputs_is_not_judged(tmp_path, capsys):
    a, b = _files(tmp_path, ["x|A.mkv", "y|B.mkv"])
    reports = tmp_path / "reports"
    _write_report(reports, "A_vs_Z_fast_1.json", "A.mkv", "Z.mkv", "video1", "hard_win", 60, 50)
    _sidecar(reports, "A_vs_Z_fast_1.json", [_state(a, size=999), ("C:/m/Z.mkv", 1, 1)], "fast", engine_tag="0ldengin")
    out = _rank([a, b], reports, {a: make_record(name=a), b: make_record(name=b)}, capsys)
    assert out["stale_reports"] == [] and out["legacy_reports"] == []


def test_rank_text_says_how_many_stale_reports_were_ignored(tmp_path, capsys):
    a, b = _files(tmp_path, ["x|A.mkv", "y|B.mkv"])
    reports = tmp_path / "reports"
    _write_report(reports, "A_vs_B_fast_1.json", "A.mkv", "B.mkv", "video1", "hard_win", 60, 50)
    _sidecar(reports, "A_vs_B_fast_1.json", [_state(a, size=999), _state(b)], "fast")
    rc, out, err = _run(["rank", a, b, "--reports", str(reports), "--device", "sony_bravia_8_ii"], {a: make_record(name=a), b: make_record(name=b)}, capsys)
    assert rc == 0 and "ignored 1 stale report(s)" in out
    _sidecar(reports, "A_vs_B_fast_1.json", [_state(a), _state(b)], "fast")
    rc, out, err = _run(["rank", a, b, "--reports", str(reports), "--device", "sony_bravia_8_ii"], {a: make_record(name=a), b: make_record(name=b)}, capsys)
    assert rc == 0 and "stale" not in out


def test_both_orders_and_both_modes_of_one_pair_count_once_and_the_accurate_report_wins(tmp_path, capsys):
    a, b = _files(tmp_path, ["x|A.mkv", "y|B.mkv"])
    reports = tmp_path / "reports"
    _write_report(reports, "A_vs_B_accurate_11111111.json", "A.mkv", "B.mkv", "video2", "hard_win", 50, 60)       # B wins
    _write_report(reports, "A_vs_B_fast_22222222.json", "A.mkv", "B.mkv", "video1", "hard_win", 60, 50)           # A wins
    _write_report(reports, "B_vs_A_fast_33333333.json", "B.mkv", "A.mkv", "video2", "hard_win", 50, 60)           # A wins, reversed order
    table = {a: make_record(name=a), b: make_record(name=b)}
    assert cli.main(["rank", a, b, "--reports", str(reports), "--device", "sony_bravia_8_ii", "--json"], build_fn=_builder(table)) == 0
    out = _json(capsys)
    assert [q["label"] for q in out["quality"]] == ["B.mkv", "A.mkv"] and [q["games"] for q in out["quality"]] == [1, 1]
    (reports / "A_vs_B_accurate_11111111.json").unlink()
    cli.main(["rank", a, b, "--reports", str(reports), "--device", "sony_bravia_8_ii", "--json"], build_fn=_builder(table))
    after = _json(capsys)
    assert [q["label"] for q in after["quality"]] == ["A.mkv", "B.mkv"] and [q["games"] for q in after["quality"]] == [1, 1]


def test_the_newest_report_wins_among_reports_of_the_same_mode(tmp_path, capsys):
    a, b = _files(tmp_path, ["x|A.mkv", "y|B.mkv"])
    reports = tmp_path / "reports"
    _write_report(reports, "old_fast_1.json", "A.mkv", "B.mkv", "video1", "hard_win", 60, 50)
    _write_report(reports, "new_fast_2.json", "A.mkv", "B.mkv", "video2", "hard_win", 50, 60)
    (reports / "old_fast_1.meta.json").write_text(json.dumps({"mode": "fast", "finished_at": 100.0}), encoding="utf-8")
    (reports / "new_fast_2.meta.json").write_text(json.dumps({"mode": "fast", "finished_at": 200.0}), encoding="utf-8")
    cli.main(["rank", a, b, "--reports", str(reports), "--device", "sony_bravia_8_ii", "--json"], build_fn=_builder({a: make_record(name=a), b: make_record(name=b)}))
    assert [q["label"] for q in _json(capsys)["quality"]] == ["B.mkv", "A.mkv"]


def test_bad_scores_in_a_report_warn_on_stderr(tmp_path, capsys):
    a, b = _files(tmp_path, ["x|A.mkv", "y|B.mkv"])
    reports = tmp_path / "reports"
    _write_report(reports, "A_vs_B.json", "A.mkv", "B.mkv", "video1", "hard_win", None, None)
    rc, out, err = _run(["rank", a, b, "--reports", str(reports), "--device", "sony_bravia_8_ii", "--json"], {a: make_record(name=a), b: make_record(name=b)}, capsys)
    assert rc == 0 and "no usable scores" in err


def test_rank_text_output_has_every_section(tmp_path, capsys, p7_plays):
    a, b, c, d = _files(tmp_path, ["x|A.mkv", "y|B.mkv", "z|C.mkv", "w|D.mkv"])
    reports = tmp_path / "reports"
    _write_report(reports, "A_vs_B.json", "A.mkv", "B.mkv", "video1", "hard_win", 60, 55)
    _write_report(reports, "A_vs_C.json", "A.mkv", "C.mkv", "tie", "equivalence", 60, 60)
    ra = make_record(name=a, dv=FEL, audio=[TRUEHD, DDP])                         # TV: degraded
    rb = make_record(name=b, dv=P81)
    rc_ = make_record(name=c, audio=[TRUEHD])                                      # TV: will not play
    rd = make_record(name=d, claims={"claimed_hdr": ["dolby_vision"]})              # never compared; claims DV, measured none
    rc, out, err = _run(["rank", a, b, c, d, "--reports", str(reports), "--device", "sony_bravia_8_ii", "--player", "builtin_usb"],
                        {a: ra, b: rb, c: rc_, d: rd}, capsys)
    assert rc == 0
    assert out.startswith("Ranking share (device-neutral; 50 = even; relative to this set of files, not a picture grade):") and "not compared yet: D.mkv" in out
    assert "will not play: C.mkv: this player cannot decode any audio track" in out
    assert "  crossing point: A.mkv leads in the comparisons" in out or "  crossing point: B.mkv leads in the comparisons" in out
    assert "not compared (no picture data): D.mkv (playback" in out
    assert "pair(s) have no comparison report yet; run: python -m videosuite compare" in out
    assert "[sony_bravia_8_ii/builtin_usb]" in out
    assert "D.mkv: VERIFICATION VETO (fake_dv)" in out
    lines = out.splitlines()
    assert [l for l in lines if l.strip()][-1] == cli.EVIDENCE_LEGEND and lines[-2] == ""


def test_facts_text_spells_out_the_enhancement_layer(tmp_path, capsys):
    a, b, c = _files(tmp_path, ["d|P81.mkv", "d|Mel.mkv", "d|Odd.mkv"])
    mel = dict(FEL, el_type="MEL")
    odd = dict(FEL, el_type="weird")
    table = {a: make_record(name=a, dv=P81), b: make_record(name=b, dv=mel), c: make_record(name=c, dv=odd)}
    rc, out, err = _run(["facts", a, b, c], table, capsys)
    assert rc == 0 and "layer none" not in out and "no enhancement layer" in out and "(DV 7, MEL)" in out and "(DV 7, weird)" in out
    assert cli.LAYER_TEXT == {"none": "no enhancement layer", "FEL": "FEL", "MEL": "MEL", "unknown": "enhancement layer unknown"}


def test_rank_text_explains_why_the_device_order_differs_from_the_picture_order(tmp_path, capsys, p7_plays):
    a, b = _files(tmp_path, ["x|A.mkv", "y|B.mkv"])
    reports = tmp_path / "reports"
    _write_report(reports, "A_vs_B.json", "A.mkv", "B.mkv", "video1", "hard_win", 51, 50)                # A wins by a hard rule, 65/35
    ra = make_record(name=a, dv=FEL, audio=[TRUEHD, DDP])
    rb = make_record(name=b, dv=P81, subtitles=["subrip"], container="mp4")
    rc, out, err = _run(["rank", a, b, "--reports", str(reports), "--device", "sony_bravia_8_ii", "--player", "builtin_usb", "--wq", "0.3", "--wp", "0.7"],
                        {a: ra, b: rb}, capsys)
    assert rc == 0
    lines = [line for line in out.splitlines() if line.startswith("  why: ")]
    assert len(lines) == 1                                                                         # one text for the swapped pair
    assert lines[0].startswith("  why: A.mkv leads in the comparisons (ranking share 65 vs 35), but B.mkv ranks higher on this device: playback 94 vs 78 (Dolby Vision is not used")
    table = [line.split() for line in out.splitlines() if line.startswith(("1  B.mkv", "2  A.mkv"))]
    assert [row[1] for row in table] == ["B.mkv", "A.mkv"]
    assert "  crossing point: A.mkv leads in the comparisons (ranking share 65 vs 35); B.mkv stays ahead only while its playback score is more than 13 points higher" in out


def test_rank_refuses_duplicate_basenames_and_the_same_path_twice(tmp_path, capsys):
    a, b = _files(tmp_path, ["x|Same.mkv", "y|Same.mkv"])
    table = {a: make_record(name=a), b: make_record(name=b)}
    rc = cli.main(["rank", a, b, "--reports", str(tmp_path)], build_fn=_builder(table))
    assert rc == 2 and "same file name" in capsys.readouterr().err
    assert cli.main(["rank", a, a, "--reports", str(tmp_path)], build_fn=_builder(table)) == 2
    assert "listed twice" in capsys.readouterr().err
    assert cli.main(["rank", a, "--reports", str(tmp_path / "nowhere")], build_fn=_builder(table)) == 2
    assert "--reports folder not found" in capsys.readouterr().err


@pytest.mark.parametrize("flags", [["--wq", "-1"], ["--wp", "nan"], ["--wq", "inf"], ["--wq", "0", "--wp", "0"]])
def test_weights_must_be_finite_non_negative_and_not_both_zero(tmp_path, capsys, flags):
    (a,) = _files(tmp_path, ["x|A.mkv"])
    assert cli.main(["rank", a, "--reports", str(tmp_path)] + flags, build_fn=_builder({a: make_record(name=a)})) == 2
    assert "--w" in capsys.readouterr().err


# ---- compare ----

def _ok_runner(cmd, **kw):
    out = cmd[cmd.index("--output-json") + 1]
    Path(out).write_text(json.dumps({"comparison": {"winner": "tie"}}), encoding="utf-8")
    Path(cmd[cmd.index("--output-text") + 1]).write_text("t", encoding="utf-8")
    Path(cmd[cmd.index("--output-html") + 1]).write_text("h", encoding="utf-8")

    class R:
        returncode = 0
    return R()


def test_compare_runs_each_shortlisted_pair_once_and_prints_the_estimate_and_next_step(tmp_path, capsys):
    a, b, c = _files(tmp_path, ["x|A.mkv", "y|B.mkv", "z|C.mkv"])
    table = {a: make_record(name=a, size_bytes=1), b: make_record(name=b, size_bytes=2), c: make_record(name=c, size_bytes=3)}
    seen = []

    def runner(cmd, **kw):
        seen.append(cmd)
        return _ok_runner(cmd, **kw)

    rc, out, err = _run(["compare", a, b, c, "--out", str(tmp_path / "o"), "--top", "3"], table, capsys, runner=runner)
    assert rc == 0 and len(seen) == 3
    assert "3 file(s) shortlisted, 3 pair(s), roughly 12 minutes (fast; rough estimate)" in out
    assert "--deep-dv" not in out                                     # QA round 3, N11: no command switch in owner guidance
    assert "A.mkv vs B.mkv: done" in out and "Next: python -m videosuite rank FILES --reports" in out and "compare --mode accurate on the top two" in out


def test_compare_estimate_with_the_dolby_vision_read_names_it_in_words(tmp_path, capsys):
    a, b = _files(tmp_path, ["x|A.mkv", "y|B.mkv"])
    table = {a: make_record(name=a, size_bytes=1), b: make_record(name=b, size_bytes=2)}
    rc, out, err = _run(["compare", a, b, "--out", str(tmp_path / "o"), "--deep-dv"], table, capsys, runner=_ok_runner)
    line = next(l for l in out.splitlines() if "shortlisted" in l)
    assert rc == 0 and line.startswith("2 file(s) shortlisted, 1 pair(s), roughly ") and "(fast; rough estimate; " in line
    assert "--" not in line and "reading the Dolby Vision metadata adds several minutes per file" in line


def test_compare_guards_duplicates_the_same_file_twice_and_vetoed_files(tmp_path, capsys):
    a, b = _files(tmp_path, ["x|Same.mkv", "y|Same.mkv"])
    table = {a: make_record(name=a), b: make_record(name=b)}
    seen = []
    assert cli.main(["compare", a, b, "--out", str(tmp_path / "o")], build_fn=_builder(table), runner=lambda *x, **k: seen.append(x)) == 2
    assert "same file name" in capsys.readouterr().err
    assert cli.main(["compare", a, a, "--out", str(tmp_path / "o")], build_fn=_builder(table), runner=lambda *x, **k: seen.append(x)) == 2
    assert "listed twice" in capsys.readouterr().err and seen == []
    c, d = _files(tmp_path, ["x|C.mkv", "y|D.mkv"])
    fake = make_record(name=c, size_bytes=5, claims={"claimed_hdr": ["dolby_vision"]})                  # claims Dolby Vision, measured none
    rc, out, err = _run(["compare", c, d, "--out", str(tmp_path / "o")], {c: fake, d: make_record(name=d, size_bytes=6)}, capsys, runner=_ok_runner)
    assert rc == 0 and "skipped C.mkv: verification veto: fake_dv" in out and "1 file(s) shortlisted, 0 pair(s)" in out


def test_compare_fast_then_accurate_runs_the_engine_twice_and_a_failure_is_exit_1(tmp_path, capsys):
    a, b = _files(tmp_path, ["x|A.mkv", "y|B.mkv"])
    table = {a: make_record(name=a, size_bytes=1), b: make_record(name=b, size_bytes=2)}
    seen = []

    def runner(cmd, **kw):
        seen.append("--accurate" if "--accurate" in cmd else "--fast")
        return _ok_runner(cmd, **kw)

    for mode in ("fast", "accurate", "accurate"):
        assert cli.main(["compare", a, b, "--out", str(tmp_path / "o"), "--mode", mode], build_fn=_builder(table), runner=runner) == 0
    assert seen == ["--fast", "--accurate"]                                                       # the third call is satisfied by the second
    capsys.readouterr()

    def failing(cmd, **kw):
        class R:
            returncode = 1
        return R()

    rc, out, err = _run(["compare", a, b, "--out", str(tmp_path / "o2")], table, capsys, runner=failing)
    assert rc == 1 and "A.mkv vs B.mkv: FAILED" in out


def test_compare_json_keeps_stdout_clean_and_a_top_of_zero_is_one(tmp_path, capsys):
    a, b, c = _files(tmp_path, ["x|A.mkv", "y|B.mkv", "z|C.mkv"])
    table = {a: make_record(name=a, size_bytes=1), b: make_record(name=b, size_bytes=2), c: make_record(name=c, size_bytes=3)}
    rc, out, err = _run(["compare", a, b, c, "--out", str(tmp_path / "o"), "--json", "--top", "0"], table, capsys, runner=_ok_runner)
    doc = json.loads(out)                                                                         # progress went to stderr
    assert rc == 0 and "shortlisted" in err and doc["schema"] == "videosuite-compare/1"
    assert len(doc["shortlist"]) <= 2 and all(d["reason"] for d in doc["dropped"])


def _three(tmp_path):
    a, b, c = _files(tmp_path, ["x|A.mkv", "y|B.mkv", "z|C.mkv"])
    return (a, b, c), {a: make_record(name=a, size_bytes=1), b: make_record(name=b, size_bytes=2), c: make_record(name=c, size_bytes=3)}


def test_compare_out_that_is_an_existing_file_is_exit_2_with_no_traceback_and_before_any_work(tmp_path, capsys):
    (a, b, c), table = _three(tmp_path)
    out = tmp_path / "not_a_folder"
    out.write_text("x", encoding="utf-8")
    built = []
    rc = cli.main(["compare", a, b, c, "--out", str(out)], build_fn=lambda p: built.append(p) or table[p], runner=_ok_runner)
    err = capsys.readouterr().err
    assert rc == 2 and "--out" in err and "Traceback" not in err and built == []             # checked before the (slow) records are built


@pytest.mark.skipif(os.name != "nt", reason="drive letters exist only on Windows; on POSIX 'Q:\\reports' is a valid folder name")
def test_compare_out_on_a_drive_that_does_not_exist_is_exit_2(tmp_path, capsys):
    (a, b, c), table = _three(tmp_path)
    letter = next(ch for ch in "QRSTUVWXYZ" if not os.path.exists(ch + ":\\"))
    rc, out, err = _run(["compare", a, b, c, "--out", letter + ":\\reports"], table, capsys, runner=_ok_runner)
    assert rc == 2 and "--out" in err and "Traceback" not in err


def test_compare_creates_a_missing_out_folder(tmp_path, capsys):
    (a, b, c), table = _three(tmp_path)
    target = tmp_path / "new" / "deeper"
    rc, out, err = _run(["compare", a, b, c, "--out", str(target), "--top", "3"], table, capsys, runner=_ok_runner)
    assert rc == 0 and target.is_dir() and list(target.glob("*.json"))


def test_an_os_error_for_one_pair_fails_only_that_pair_and_stays_off_stdout_json(tmp_path, capsys):
    (a, b, c), table = _three(tmp_path)
    calls = []

    def runner(cmd, **kw):
        calls.append(cmd)
        if len(calls) == 1:
            raise PermissionError("report locked by another program")
        return _ok_runner(cmd, **kw)

    rc, out, err = _run(["compare", a, b, c, "--out", str(tmp_path / "o"), "--top", "3", "--json"], table, capsys, runner=runner)
    doc = json.loads(out)
    assert rc == 1 and len(calls) == 3 and doc["failed"] == 1
    assert [p["report"] is None for p in doc["pairs"]] == [True, False, False]
    assert all(set(p) == {"a", "b", "report"} for p in doc["pairs"])
    assert "report locked by another program" in err and "Traceback" not in err
    assert "locked" not in out


def test_an_os_error_for_one_pair_is_marked_failed_in_text_mode(tmp_path, capsys):
    (a, b, c), table = _three(tmp_path)
    calls = []

    def runner(cmd, **kw):
        calls.append(cmd)
        if len(calls) == 1:
            raise OSError("disk full")
        return _ok_runner(cmd, **kw)

    rc, out, err = _run(["compare", a, b, c, "--out", str(tmp_path / "o"), "--top", "3"], table, capsys, runner=runner)
    assert rc == 1 and len(calls) == 3 and out.count(": FAILED") == 1 and out.count(": done") == 2
    assert "disk full" in err and "disk full" not in out


def test_python_dash_m_videosuite_runs_and_prints_usage_errors():
    res = subprocess.run([sys.executable, "-m", "videosuite", "--help"], capture_output=True, cwd=ROOT, timeout=120,
                         env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    out = res.stdout.decode("utf-8")
    assert res.returncode == 0 and all(c in out for c in ("facts", "score", "rank", "compare"))
    bare = subprocess.run([sys.executable, "-m", "videosuite"], capture_output=True, cwd=ROOT, timeout=120)
    assert bare.returncode == 2


def test_python_dash_m_prefers_the_package_root_over_the_callers_folder(tmp_path):
    marker = tmp_path / "decoy_imported.txt"
    decoy = tmp_path / "decoy"
    decoy.mkdir()
    for name in ("remux_planner", "axis_scoring", "dolby_vision_analyzer"):         # engine modules the CLI imports lazily
        (decoy / f"{name}.py").write_text(f"open({str(marker)!r}, 'a').write({name!r})\nraise ImportError('decoy engine module')\n", encoding="utf-8")
    film = tmp_path / "Film.2160p.mkv"
    film.write_bytes(b"x")
    res = subprocess.run([sys.executable, "-m", "videosuite", "facts", str(film), "--no-cache"], capture_output=True, cwd=decoy, timeout=120,
                         env=dict(os.environ, PYTHONPATH=str(ROOT), PYTHONIOENCODING="utf-8", VC_CACHE_DIR=str(tmp_path / "vc_cache")))
    assert not marker.exists(), "an engine module was imported from the caller's folder"
    assert res.returncode in (0, 3, 4)                                                   # ffprobe may be missing; the point is the import order


# ---- devices ----

_RULE_SECTIONS = ("video_codecs", "containers", "hdr_map", "audio", "subtitles", "limits", "behaviour")


def _devices_doc(capsys, *extra):
    assert cli.main(["devices", "--json", *extra]) == 0
    return _json(capsys)


def test_devices_json_honours_its_contract_and_lists_the_bundled_devices(capsys):
    from videosuite.device_profile import CONFIDENCE, load_profiles
    doc = _devices_doc(capsys)
    assert doc["schema"] == "videosuite-devices/1" and doc["tool_version"] == __version__
    assert {d["id"] for d in doc["devices"]} == {"sony_bravia_8_ii", "galaxy_tab_s9_ultra", "vivobook_pro_16x"}
    for d in doc["devices"]:
        assert set(d) == {"id", "label", "rules_version", "verified_by_owner", "display", "players", "settings"}
        assert isinstance(d["id"], str) and isinstance(d["label"], str) and isinstance(d["display"], dict)
        assert isinstance(d["verified_by_owner"], bool) and d["rules_version"] is not None
        assert d["players"]
        for p in d["players"]:
            assert set(p) == {"id", "label", "default", "rule_counts", "overrides"}
            assert isinstance(p["id"], str) and isinstance(p["label"], str) and isinstance(p["default"], bool)
            assert set(p["rule_counts"]) == set(CONFIDENCE)
            assert all(isinstance(n, int) and not isinstance(n, bool) and n >= 0 for n in p["rule_counts"].values())
    assert [d["id"] for d in doc["devices"]] == list(load_profiles())


def test_devices_has_exactly_one_default_player_and_counts_every_rule(capsys):
    from videosuite.device_profile import load_profiles
    profiles = load_profiles()
    for d in _devices_doc(capsys)["devices"]:
        assert sum(1 for p in d["players"] if p["default"]) == 1
        prof = profiles[d["id"]]
        assert [p["id"] for p in d["players"]] == [p["id"] for p in prof["players"]]
        for p, src in zip(d["players"], prof["players"]):
            assert sum(p["rule_counts"].values()) == sum(len(src[s]) for s in _RULE_SECTIONS) > 0
            assert p["default"] == src["default"] and p["label"] == src["label"]


def test_devices_text_is_one_line_per_player_and_needs_no_ffprobe_or_files(capsys, monkeypatch):
    from videosuite import cli as cli_mod
    monkeypatch.setattr(cli_mod, "_ffprobe_available", lambda: False)                               # must not matter: no exit 4
    assert cli.main(["devices"]) == 0
    out = capsys.readouterr().out
    n_players = sum(len(d["players"]) for d in _devices_doc(capsys)["devices"])
    lines = [line for line in out.splitlines() if line.strip()]
    assert lines[0].startswith("settings: ") and len(lines) == n_players + 1                      # the settings line, then one line per player
    lines = lines[1:]
    assert any("sony_bravia_8_ii/builtin_usb" in line and "(default)" in line for line in lines)


def test_devices_with_a_broken_profile_exits_2_without_a_traceback(capsys, monkeypatch):
    def broken(*a, **k):
        raise ProfileError("galaxy.json: audio.ac3: bad rule")

    monkeypatch.setattr(cli, "load_profiles", broken)
    assert cli.main(["devices"]) == 2
    err = capsys.readouterr().err
    assert "bad rule" in err and "Traceback" not in err
    assert cli.main(["devices", "--json"]) == 2 and capsys.readouterr().out == ""


def _builtin_counts(doc):
    tv = next(d for d in doc["devices"] if d["id"] == "sony_bravia_8_ii")
    return next(p for p in tv["players"] if p["id"] == "builtin_usb")


def test_devices_counts_behaviour_rules_in_the_six_confidence_keys(capsys, monkeypatch, tmp_path):
    from videosuite.device_profile import CONFIDENCE
    assert "behaviour" in cli._RULE_SECTIONS
    before = _builtin_counts(_devices_doc(capsys))["rule_counts"]
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"schema": "videosuite-settings/1", "rule_overrides": [
        {"device": "sony_bravia_8_ii", "player": "builtin_usb", "rule": "behaviour.audio_track_selection",
         "value": ["default", "owner", "tested", "owner_test"], "reason": "owner test", "owner_statement": True}]}), encoding="utf-8")
    monkeypatch.setenv("VIDEOSUITE_SETTINGS", str(settings))
    player = _builtin_counts(_devices_doc(capsys))
    assert set(player["rule_counts"]) == set(CONFIDENCE)
    assert player["rule_counts"]["owner"] == before["owner"] + 1
    assert player["rule_counts"]["inferred"] == before["inferred"] - 1
    assert sum(player["rule_counts"].values()) == sum(before.values())
    assert [o["rule"] for o in player["overrides"]] == ["behaviour.audio_track_selection"]


def test_devices_tolerates_a_player_without_a_behaviour_section(capsys, monkeypatch):
    from videosuite.device_profile import load_profiles
    real = load_profiles

    def without_behaviour(*a, **k):
        profiles = real(*a, **k)
        for prof in profiles.values():
            for pl in prof["players"]:
                pl.pop("behaviour", None)
        return profiles
    monkeypatch.setattr(cli, "load_profiles", without_behaviour)
    doc = _devices_doc(capsys)
    assert all(set(p["rule_counts"]) == {"official", "owner", "reviewed", "forum", "inferred", "unknown"}
               for d in doc["devices"] for p in d["players"])


# ---- device-aware format credit (C2) ----

def _format_report(folder, n1, n2, winner, m1, m2, rule="DYNAMIC_RANGE: DOLBY_VISION > HDR10", name="A_vs_B.json"):
    rep = _report(n1, n2, winner, "hard_win", m1, m2, stage="hard_rules")
    if rule:
        rep["comparison"]["hard_rule_applied"] = rule
    folder.mkdir(exist_ok=True)
    (folder / name).write_text(json.dumps(rep), encoding="utf-8")


def _format_credit_setup(tmp_path, rule="DYNAMIC_RANGE: DOLBY_VISION > HDR10", m1=60.0, m2=70.0, a_kwargs=None):
    a, b = _files(tmp_path, ["x|A.mkv", "y|B.mkv"])
    reports = tmp_path / "reports"
    _format_report(reports, "A.mkv", "B.mkv", "video1", m1, m2, rule)
    ra = make_record(name=a, **(a_kwargs or dict(dv=P81, audio=[DDP])))
    rb = make_record(name=b, audio=[DDP])
    return a, b, reports, {a: ra, b: rb}


def _order(dev):
    return [r["label"] for r in dev["ranking"]]


def test_format_credit_counts_only_where_the_device_can_show_the_format(tmp_path, capsys):
    a, b, reports, table = _format_credit_setup(tmp_path)
    rc, out, err = _run(["rank", a, b, "--reports", str(reports), "--json"], table, capsys)
    doc = json.loads(out)
    assert rc == 0
    assert [q["label"] for q in doc["quality"]] == ["A.mkv", "B.mkv"] and [q["quality_score"] for q in doc["quality"]] == [65.0, 35.0]
    tab = doc["devices"]["galaxy_tab_s9_ultra/vlc"]
    assert _order(tab) == ["B.mkv", "A.mkv"]
    assert {r["label"]: r["quality_score"] for r in tab["ranking"]} == {"A.mkv": 40.5, "B.mkv": 59.5}
    assert {r["label"]: r["neutral_quality_score"] for r in tab["ranking"]} == {"A.mkv": 65.0, "B.mkv": 35.0}
    assert {r["label"]: r["neutral_quality_rank"] for r in tab["ranking"]} == {"A.mkv": 1, "B.mkv": 2}
    assert tab["quality_basis"] == "device"
    assert tab["format_credit_removed"] == [{"a": "A.mkv", "b": "B.mkv", "rule": "DYNAMIC_RANGE", "shown_as": "hdr10",
                                             "measured": [60.0, 70.0], "winner": "B.mkv"}]
    lap = doc["devices"]["vivobook_pro_16x/vlc"]
    assert _order(lap) == ["B.mkv", "A.mkv"] and lap["format_credit_removed"][0]["shown_as"] == "sdr"
    for key in ("sony_bravia_8_ii/builtin_usb", "sony_bravia_8_ii/kodi"):                # a Dolby Vision display: the difference is visible
        tv = doc["devices"][key]
        assert tv["quality_basis"] == "neutral" and tv["format_credit_removed"] == [] and _order(tv) == ["A.mkv", "B.mkv"]
        assert {r["label"]: r["quality_score"] for r in tv["ranking"]} == {"A.mkv": 65.0, "B.mkv": 35.0}


def test_hdr10_plus_credit_counts_on_the_player_that_shows_it_and_not_on_the_tv(tmp_path, capsys):
    a, b, reports, table = _format_credit_setup(tmp_path, rule="DYNAMIC_RANGE: HDR10_PLUS > HDR10",
                                                a_kwargs=dict(formats=["hdr10", "hdr10plus"], audio=[DDP]))
    doc = json.loads(_run(["rank", a, b, "--reports", str(reports), "--json"], table, capsys)[1])
    tv = doc["devices"]["sony_bravia_8_ii/builtin_usb"]
    assert _order(tv) == ["B.mkv", "A.mkv"] and tv["format_credit_removed"][0]["shown_as"] == "hdr10"
    sv = doc["devices"]["galaxy_tab_s9_ultra/samsung_video"]
    assert _order(sv)[0] == "A.mkv" and sv["quality_basis"] == "neutral"


def test_a_legacy_report_without_the_rule_ranks_the_same_on_every_device(tmp_path, capsys):
    a, b, reports, table = _format_credit_setup(tmp_path, rule=None)
    doc = json.loads(_run(["rank", a, b, "--reports", str(reports), "--json"], table, capsys)[1])
    assert [q["label"] for q in doc["quality"]] == ["A.mkv", "B.mkv"]
    for key, dev in doc["devices"].items():
        assert dev["quality_basis"] == "neutral" and dev["format_credit_removed"] == [], key
        assert _order(dev) == ["A.mkv", "B.mkv"], key                                   # the neutral order
        assert {r["label"]: r["quality_score"] for r in dev["ranking"]} == {"A.mkv": 65.0, "B.mkv": 35.0}, key


def _credit_lines(out):
    return [line for line in out.splitlines() if line.startswith("  format credit not counted")]


_TAB_VLC = ["--device", "galaxy_tab_s9_ultra", "--player", "vlc"]


def test_rank_text_says_which_format_credit_was_not_counted_and_why(tmp_path, capsys):
    a, b, reports, table = _format_credit_setup(tmp_path)
    rc, out, err = _run(["rank", a, b, "--reports", str(reports)] + _TAB_VLC, table, capsys)
    assert rc == 0
    assert _credit_lines(out) == ["  format credit not counted on this player (both files look the same here): A.mkv vs B.mkv "
                                  "(DYNAMIC_RANGE; both shown as HDR10; measured picture 60.0 vs 70.0, B.mkv is ahead)"]
    assert "  note: " not in out                                                       # no head-to-head conflict here
    folder = tmp_path / "tie"
    folder.mkdir()
    a, b, reports, table = _format_credit_setup(folder, m2=60.6)                         # measured scores inside the tie gap
    out = _run(["rank", a, b, "--reports", str(reports)] + _TAB_VLC, table, capsys)[1]
    assert _credit_lines(out) == ["  format credit not counted on this player (both files look the same here): A.mkv vs B.mkv "
                                  "(DYNAMIC_RANGE; both shown as HDR10; measured picture 60.0 vs 60.6, a tie)"]


def test_rank_text_names_a_missing_measurement(tmp_path, capsys):
    # a null video1_score would make the whole report a tie (no hard win to demote); DV_QUALITY takes its measured values
    # from axis_avg_score_*, and a missing one is the real way a demoted pair lacks a measurement
    a, b, reports, table = _format_credit_setup(tmp_path, rule="DV_QUALITY: 80/100 vs 40/100 (better)", m1=80.0, m2=40.0)
    rep_path = reports / "A_vs_B.json"
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    rep["comparison"].update(axis_avg_score_v1=None, axis_avg_score_v2=61.0)
    rep_path.write_text(json.dumps(rep), encoding="utf-8")
    out = _run(["rank", a, b, "--reports", str(reports)] + _TAB_VLC, table, capsys)[1]
    assert _credit_lines(out) == ["  format credit not counted on this player (both files look the same here): A.mkv vs B.mkv "
                                  "(DV_QUALITY; both shown as HDR10; no measured scores, so a tie)"]


def test_rank_reports_a_file_that_beat_another_head_to_head_but_ranks_below_it(tmp_path, capsys):
    a, b, c = _files(tmp_path, ["x|A.mkv", "y|B.mkv", "z|C.mkv"])
    reports = tmp_path / "reports"
    _write_report(reports, "A_vs_B.json", "A.mkv", "B.mkv", "video1", "hard_win", 60.5, 60.0, stage="hard_rules")
    _write_report(reports, "A_vs_C.json", "A.mkv", "C.mkv", "video1", "soft_preference", 60.0, 60.0)
    _write_report(reports, "B_vs_C.json", "B.mkv", "C.mkv", "video1", "hard_win", 70.0, 55.0, stage="hard_rules")
    table = {p: make_record(name=p, audio=[DDP]) for p in (a, b, c)}
    argv = ["rank", a, b, c, "--reports", str(reports), "--device", "sony_bravia_8_ii", "--player", "builtin_usb"]
    rc, out, err = _run(argv, table, capsys)
    assert rc == 0
    assert ("  note: A.mkv beat B.mkv head to head but ranks below it overall "
            "(quality scores are averages over all pairs of this set)") in out.splitlines()
    doc = json.loads(_run(argv + ["--json"], table, capsys)[1])
    assert doc["head_to_head_conflicts"] == [{"winner": "A.mkv", "ranked_above": "B.mkv"}]


def test_a_dolby_vision_win_over_hdr10_plus_is_demoted_where_the_player_shows_the_winner_lower(tmp_path, capsys):
    # A = DV 8.1 (rule winner, measured 60), B = HDR10+ (measured 70); Samsung Video shows A as HDR10 and B as HDR10+
    a, b, reports, table = _format_credit_setup(tmp_path, rule="DYNAMIC_RANGE: DOLBY_VISION > HDR10_PLUS")
    table[b] = make_record(name=b, formats=["hdr10", "hdr10plus"], audio=[DDP])
    doc = json.loads(_run(["rank", a, b, "--reports", str(reports), "--json"], table, capsys)[1])
    sv = doc["devices"]["galaxy_tab_s9_ultra/samsung_video"]
    assert sv["quality_basis"] == "device" and _order(sv) == ["B.mkv", "A.mkv"]
    assert sv["format_credit_removed"] == [{"a": "A.mkv", "b": "B.mkv", "rule": "DYNAMIC_RANGE", "shown_as": "hdr10",
                                            "measured": [60.0, 70.0], "winner": "B.mkv"}]
    tv = doc["devices"]["sony_bravia_8_ii/builtin_usb"]                                  # A shown as Dolby Vision, B as HDR10: kept
    assert tv["quality_basis"] == "neutral" and tv["format_credit_removed"] == [] and _order(tv) == ["A.mkv", "B.mkv"]
    out = _run(["rank", a, b, "--reports", str(reports), "--device", "galaxy_tab_s9_ultra", "--player", "samsung_video"], table, capsys)[1]
    assert _credit_lines(out) == ["  format credit not counted on this player (it does not show the winner's advantage): A.mkv vs B.mkv "
                                  "(DYNAMIC_RANGE; shown as HDR10 and HDR10+; measured picture 60.0 vs 70.0, B.mkv is ahead)"]


# ---- partial downloads: --real-size, --real-name, --coverage (C9) ----

REAL_SIZE = 30_000_000_000
REAL_NAME = "Movie.2160p.DV.WEB-DL.mkv"


def _partial_file(tmp_path, name="x.mkv.__probe__.mkv", size=1024):
    d = tmp_path / "partial"
    d.mkdir(exist_ok=True)
    f = d / name
    f.write_bytes(b"x" * size)
    return str(f)


def _partial_record(path):
    rec = make_record(name=path, size_bytes=1024, duration_s=7200.0)
    rec["video"]["bitrate_source"] = "container_estimate"
    rec["video"]["bitrate_kbps"] = 1
    rec["audio"][0]["bitrate_kbps"] = 640
    return rec


def _score_partial(tmp_path, capsys, *extra, name=REAL_NAME, f=None):
    f = f or _partial_file(tmp_path)
    argv = ["score", f, "--real-size", str(REAL_SIZE)] + (["--real-name", name] if name else []) + list(extra)
    rc = cli.main(argv, build_fn=_builder({f: _partial_record(f)}))
    cap = capsys.readouterr()
    return rc, cap.out, cap.err


def test_score_a_partial_file_uses_the_real_size_name_and_marks_the_record(tmp_path, capsys):
    rc, out, err = _score_partial(tmp_path, capsys, "--json")
    rec = json.loads(out)["records"][0]
    assert rc == 0 and rec["source"]["partial"] is True and rec["source"]["probe_coverage"] == "head"
    assert rec["source"]["probed_bytes"] == 1024 and rec["source"]["real_name"] == REAL_NAME
    assert rec["container"]["size_bytes"] == REAL_SIZE and rec["container"]["overall_bitrate_kbps"] == 33333
    assert rec["video"]["bitrate_kbps"] == 32693 and rec["video"]["bitrate_source"] == "container_minus_audio"   # real-size total minus audio, never the total
    assert rec["claims"]["release_name"] == REAL_NAME and "dolby_vision" in rec["claims"]["claimed_hdr"]
    assert len(rec["source"]["caveats"]) == 3 and rec["source"]["caveats"][0] == "only the start of the file was downloaded and probed"
    assert len(rec["playback"]) == 7
    for key, res in rec["playback"].items():
        (issue,) = [i for i in res["issues"] if i["code"] == "partial_probe"]
        assert issue["severity"] == "info" and issue["confidence"] == "n/a" and issue["message"].startswith("facts come from a partial download: only the start")
        assert "HDR10+ and Dolby Vision were read from the first frames only" in issue["message"]


def test_a_complete_file_has_no_partial_keys_and_no_partial_issue(tmp_path, capsys):
    (f,) = _files(tmp_path, ["d|Film.mkv"])
    assert cli.main(["score", f, "--json"], build_fn=_builder({f: make_record(name=f)})) == 0
    rec = _json(capsys)["records"][0]
    assert "partial" not in rec["source"]
    assert all(i["code"] != "partial_probe" for res in rec["playback"].values() for i in res["issues"])


def test_a_partial_record_is_never_read_from_or_written_to_the_cache(tmp_path, capsys):
    cache = tmp_path / "cache"
    cache.mkdir()
    rc, out, err = _score_partial(tmp_path, capsys, "--cache-dir", str(cache), "--json")
    assert rc == 0 and list(cache.rglob("*")) == []


def test_partial_text_label_is_the_real_name(tmp_path, capsys):
    rc, out, err = _score_partial(tmp_path, capsys)
    assert rc == 0 and REAL_NAME in out and "__probe__" not in out


def test_partial_label_without_real_name_is_the_file_name(tmp_path, capsys):
    rc, out, err = _score_partial(tmp_path, capsys, name=None)
    assert rc == 0 and "x.mkv.__probe__.mkv" in out


def test_the_real_size_decides_the_fat32_verdict(tmp_path, capsys):
    rc, out, err = _score_partial(tmp_path, capsys, "--fs", "fat32", "--device", "sony_bravia_8_ii", "--json")
    rec = json.loads(out)["records"][0]
    assert rc == 0 and {r["verdict"] for r in rec["playback"].values()} == {"WONT_PLAY"}


_BAD_NAME = "--real-name must be a plain file name"


@pytest.mark.parametrize("extra, message", [
    (["--real-size", "0"], "--real-size must be 1 or more"),
    (["--real-size", "-5"], "--real-size must be 1 or more"),
    (["--real-name", "A.mkv"], "--real-name and --coverage describe a partial file and need --real-size"),
    (["--coverage", "head"], "--real-name and --coverage describe a partial file and need --real-size"),
    (["--real-size", "5000", "--deep-dv"], "--deep-dv needs the complete file; it cannot be used with --real-size"),
    (["--real-size", "5000", "--real-name", "  "], _BAD_NAME),
    (["--real-size", "5000", "--real-name", "a/b.mkv"], _BAD_NAME),
    (["--real-size", "5000", "--real-name", "a\\b.mkv"], _BAD_NAME),
    (["--real-size", "5000", "--real-name", "a\nb.mkv"], _BAD_NAME),
    (["--real-size", "5000", "--real-name", "a\x1fb.mkv"], _BAD_NAME),
    (["--real-size", "5000", "--real-name", "a\x85b.mkv"], _BAD_NAME),
    (["--real-size", "5000", "--real-name", "a" + chr(0x2028) + "b.mkv"], _BAD_NAME),
    (["--real-size", "5000", "--real-name", "a" + chr(0x2029) + "b.mkv"], _BAD_NAME),
    (["--real-size", "5000", "--real-name", "n" * 252 + ".mkv"], _BAD_NAME),
])
def test_partial_options_that_do_not_make_sense_exit_2_before_any_probe(tmp_path, capsys, extra, message):
    f = _partial_file(tmp_path)
    calls = []

    def build(p):
        calls.append(p)
        return _partial_record(p)

    for cmd in ("score", "facts"):
        assert cli.main([cmd, f, *extra], build_fn=build) == 2
        err = capsys.readouterr().err
        assert err.startswith("videosuite: ") and message in err and "Traceback" not in err
    assert calls == []


def test_a_real_name_of_exactly_255_characters_is_accepted(tmp_path, capsys):
    rc, out, err = _score_partial(tmp_path, capsys, "--json", name="n" * 251 + ".mkv")
    assert rc == 0 and len(json.loads(out)["records"][0]["source"]["real_name"]) == 255


def test_real_size_needs_exactly_one_path(tmp_path, capsys):
    a, b = _partial_file(tmp_path, "a.mkv"), _partial_file(tmp_path, "b.mkv")
    calls = []
    build = lambda p: calls.append(p)                                                              # noqa: E731
    message = "--real-size describes ONE partial file; give exactly one path"
    assert cli.main(["score", a, b, "--real-size", "5000"], build_fn=build) == 2
    assert message in capsys.readouterr().err
    assert cli.main(["facts", "--real-size", "5000"], build_fn=build) == 2
    assert message in capsys.readouterr().err
    listing = tmp_path / "files.txt"
    listing.write_text(f"{a}\n{b}\n", encoding="utf-8")
    assert cli.main(["facts", a, "--list", str(listing), "--real-size", "5000"], build_fn=build) == 2
    assert message in capsys.readouterr().err
    assert calls == []


def test_real_size_smaller_than_the_file_on_disk_exits_2(tmp_path, capsys):
    f = _partial_file(tmp_path, size=2048)
    assert cli.main(["score", f, "--real-size", "1024"], build_fn=lambda p: pytest.fail("probed")) == 2
    assert "--real-size is smaller than the file on disk" in capsys.readouterr().err
    assert cli.main(["facts", f, "--real-size", "2048", "--json"], build_fn=_builder({f: _partial_record(f)})) == 0     # equal is fine


@pytest.mark.parametrize("cmd", ["rank", "compare"])
def test_rank_and_compare_do_not_have_the_partial_options(tmp_path, cmd):
    f = _partial_file(tmp_path)
    extra = ["--reports", str(tmp_path)] if cmd == "rank" else ["--out", str(tmp_path / "out")]
    for opt in (["--real-size", "5"], ["--real-name", "A.mkv"], ["--coverage", "head"]):
        with pytest.raises(SystemExit) as e:                                                       # argparse's own usage error
            cli.main([cmd, f, *extra, *opt], build_fn=_builder({f: _partial_record(f)}))
        assert e.value.code == 2


def test_a_real_name_with_ampersand_percent_quotes_and_a_leading_dash_works_and_is_the_label(tmp_path, capsys):
    name = "-Tom & Jerry (2021) 100%.mkv"
    f = _partial_file(tmp_path)
    assert cli.main(["score", f, "--real-size", "5000", f"--real-name={name}", "--json"], build_fn=_builder({f: _partial_record(f)})) == 0
    assert json.loads(capsys.readouterr().out)["records"][0]["source"]["real_name"] == name
    assert cli.main(["facts", f, "--real-size", "5000", f"--real-name={name}"], build_fn=_builder({f: _partial_record(f)})) == 0
    assert capsys.readouterr().out.startswith(name + ":")
    assert cli.main(["score", f, "--real-size", "5000", f"--real-name={name}"], build_fn=_builder({f: _partial_record(f)})) == 0
    assert name in capsys.readouterr().out


def test_a_cyrillic_real_name_round_trips(tmp_path, capsys):
    name = "Фильм 2160p DV.mkv"
    f = _partial_file(tmp_path)
    assert cli.main(["score", f, "--real-size", "5000", f"--real-name={name}", "--json"], build_fn=_builder({f: _partial_record(f)})) == 0
    rec = json.loads(capsys.readouterr().out)["records"][0]
    assert rec["source"]["real_name"] == name and rec["claims"]["release_name"] == name


def test_coverage_head_tail_is_recorded_and_the_first_caveat_mentions_the_end(tmp_path, capsys):
    rc, out, err = _score_partial(tmp_path, capsys, "--coverage", "head_tail", "--json")
    src = json.loads(out)["records"][0]["source"]
    assert rc == 0 and src["probe_coverage"] == "head_tail"
    assert src["caveats"][0] == "only the start and the end of the file were downloaded and probed"


def test_facts_text_says_the_download_is_partial(tmp_path, capsys):
    f = _partial_file(tmp_path)
    assert cli.main(["facts", f, "--real-size", str(REAL_SIZE)], build_fn=_builder({f: _partial_record(f)})) == 0
    line = capsys.readouterr().out.splitlines()[0]
    assert line.endswith("[partial download: probed 0 MiB of 27.9 GiB, head]")


def test_coverage_head_tail_with_a_real_size_is_accepted_and_a_bad_coverage_is_refused(tmp_path, capsys):
    f = _partial_file(tmp_path)
    assert cli.main(["facts", f, "--real-size", "5000", "--coverage", "head_tail", "--json"], build_fn=_builder({f: _partial_record(f)})) == 0
    src = json.loads(capsys.readouterr().out)["records"][0]["source"]
    assert src["probe_coverage"] == "head_tail" and src["partial"] is True and src["probed_bytes"] == 1024
    with pytest.raises(SystemExit) as e:
        cli.main(["facts", f, "--real-size", "5000", "--coverage", "middle"], build_fn=_builder({f: _partial_record(f)}))
    assert e.value.code == 2


# ---- partial downloads, fix round 1 ----

@pytest.mark.parametrize("cmd", ["score", "facts"])
def test_a_huge_real_size_exits_2_without_a_traceback(tmp_path, capsys, cmd):
    f = _partial_file(tmp_path)
    assert cli.main([cmd, f, "--real-size", "1" + "0" * 400], build_fn=lambda p: pytest.fail("probed")) == 2
    err = capsys.readouterr().err
    assert err.startswith("videosuite: ") and "--real-size is too large" in err and "Traceback" not in err


def test_real_size_of_exactly_two_to_the_fiftieth_is_accepted_and_one_more_is_refused(tmp_path, capsys):
    f = _partial_file(tmp_path)
    assert cli.main(["facts", f, "--real-size", str(2 ** 50)], build_fn=_builder({f: _partial_record(f)})) == 0
    assert "of 1048576.0 GiB" in capsys.readouterr().out
    assert cli.main(["score", f, "--real-size", str(2 ** 50), "--json"], build_fn=_builder({f: _partial_record(f)})) == 0
    capsys.readouterr()
    assert cli.main(["score", f, "--real-size", str(2 ** 50 + 1)], build_fn=lambda p: pytest.fail("probed")) == 2
    assert "--real-size is too large" in capsys.readouterr().err


@pytest.mark.parametrize("bad", [
    "x" + chr(0x7f), "a" + chr(0x80) + "b.mkv", "a" + chr(0x9f) + "b.mkv",
    "a" + chr(0x202a) + "b.mkv", "a" + chr(0x202e) + "vkm.exe", "a" + chr(0x2066) + "b.mkv", "a" + chr(0x2069) + "b.mkv",
])
def test_real_name_refuses_delete_c1_controls_and_bidi_controls(tmp_path, capsys, bad):
    f = _partial_file(tmp_path)
    assert cli.main(["score", f, "--real-size", "5000", "--real-name", bad], build_fn=lambda p: pytest.fail("probed")) == 2
    assert "--real-name must be a plain file name" in capsys.readouterr().err


def test_real_name_accepts_a_non_breaking_space_and_other_printable_characters(tmp_path, capsys):
    f = _partial_file(tmp_path)
    name = "Caf" + chr(0xe9) + chr(0xa0) + "2160p.mkv"
    assert cli.main(["facts", f, "--real-size", "5000", f"--real-name={name}", "--json"], build_fn=_builder({f: _partial_record(f)})) == 0
    assert json.loads(capsys.readouterr().out)["records"][0]["source"]["real_name"] == name


def test_cli_source_stays_ascii():
    text = (ROOT / "videosuite" / "cli.py").read_text(encoding="utf-8")
    assert all(ord(c) < 128 for c in text)


def _progress_runner(cmd, **kw):
    kw["stdout"].write("[10%] Loading\n[50%] Analyzing frame pairs...\n")
    kw["stdout"].flush()
    return _ok_runner(cmd, **kw)


def test_compare_json_reports_per_pair_progress_on_stderr_only(tmp_path, capsys):
    a, b = _files(tmp_path, ["x|A.mkv", "y|B.mkv"])
    table = {a: make_record(name=a, size_bytes=1), b: make_record(name=b, size_bytes=2)}
    rc, out, err = _run(["compare", a, b, "--out", str(tmp_path / "o"), "--json"], table, capsys, runner=_progress_runner)
    doc = json.loads(out)                                                                         # stdout is still exactly one document
    assert rc == 0 and doc["schema"] == "videosuite-compare/1" and doc["failed"] == 0
    assert "[1/1] A.mkv vs B.mkv: started (fast)" in err
    assert "[1/1] A.mkv vs B.mkv: 50% Analyzing frame pairs..." in err and "min elapsed" in err


def test_compare_text_mode_prints_progress_on_stdout_with_an_eta(tmp_path, capsys):
    a, b = _files(tmp_path, ["x|A.mkv", "y|B.mkv"])
    table = {a: make_record(name=a, size_bytes=1), b: make_record(name=b, size_bytes=2)}
    rc, out, err = _run(["compare", a, b, "--out", str(tmp_path / "o")], table, capsys, runner=_progress_runner)
    assert rc == 0 and "[1/1] A.mkv vs B.mkv: started (fast)" in out and "A.mkv vs B.mkv: done" in out
    assert "[1/1] A.mkv vs B.mkv: 50% Analyzing frame pairs... (0 min elapsed, about 1 min left)" in out


# ---- Plan 4A C9: --fs reaches the settings merge (R5); calibrate apply is registered ----

def _when_settings(tmp_path, monkeypatch, when):
    path = tmp_path / "suite" / "settings.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema": "videosuite-settings/1", "devices": {"sony_bravia_8_ii": {"usb_filesystem": "exfat"}},
                                "rule_overrides": [{"device": "sony_bravia_8_ii", "player": "builtin_usb", "rule": "audio.opus",
                                                    "value": ["silent", "owner", "kit test", "owner_test"], "reason": "kit k1",
                                                    "owner_statement": True, "kit": "k1", "applied_at": "2026-10-17T10:00:00+00:00",
                                                    "when": when}]}), encoding="utf-8")
    monkeypatch.setenv("VIDEOSUITE_SETTINGS", str(path))
    return path


def test_profiles_and_settings_passes_the_cli_fs_to_the_merge(tmp_path, monkeypatch):
    from videosuite import settings as suite_settings
    seen = []
    real = suite_settings.apply_settings
    monkeypatch.setattr(suite_settings, "apply_settings", lambda p, l, cli_fs=None: (seen.append(cli_fs), real(p, l, cli_fs=cli_fs))[1])
    cli._profiles_and_settings()
    cli._profiles_and_settings("fat32")
    (f,) = _files(tmp_path, ["d|Film.mkv"])
    assert cli.main(["score", f, "--fs", "ntfs", "--json"], build_fn=lambda p: make_record(name=p)) == 0
    assert seen == [None, "fat32", "ntfs"]


def test_a_saved_exfat_calibration_entry_is_inactive_under_fs_fat32(tmp_path, monkeypatch, capsys):
    _when_settings(tmp_path, monkeypatch, {"usb_filesystem": "exfat"})
    (f,) = _files(tmp_path, ["d|Film.mkv"])
    table = {f: make_record(name=f, size_bytes=1_000_000_000, audio=[("opus", 2, "", False, "none")])}
    argv = ["score", f, "--device", "sony_bravia_8_ii", "--player", "builtin_usb", "--json"]
    rc, out, err = _run(argv, table, capsys)
    active = json.loads(out)["records"][0]["playback"][TV]
    assert rc == 0 and active["verdict"] == "WONT_PLAY" and "measured under other settings" not in err
    assert json.loads(out)["settings"]["inactive"] == []
    rc, out, err = _run(argv + ["--fs", "fat32"], table, capsys)
    inactive = json.loads(out)["records"][0]["playback"][TV]
    assert rc == 0 and inactive["verdict"] != "WONT_PLAY" and "measured under other settings" not in err  # B3 fix F5: quiet
    settings_block = json.loads(out)["settings"]                                       # still visible to the owner in JSON
    assert settings_block["errors"] == [] and [(i["rule"], i["player"]) for i in settings_block["inactive"]] == [
        ("audio.opus", "builtin_usb")]
    assert "now usb_filesystem fat32" in settings_block["inactive"][0]["reason"]
    monkeypatch.setenv("VIDEOSUITE_SETTINGS", str(tmp_path / "none.json"))
    rc, out, _ = _run(argv + ["--fs", "fat32"], table, capsys)
    assert json.loads(out)["records"][0]["playback"][TV] == inactive                  # equals the no-entry result


def test_calibrate_apply_parser_is_registered():
    parser = cli._build_parser()
    args = parser.parse_args(["calibrate", "apply", "--kit", "K", "--preview", "--json"])
    assert (args.calibrate_cmd, args.kit, args.preview, args.undo) == ("apply", "K", True, None)
    args = parser.parse_args(["calibrate", "apply", "--kit", "K", "--revision", "R", "--confirm-veto", "T03:kodi:audio.truehd,T08:kodi:audio.opus"])
    assert args.revision == "R" and args.confirm_veto == "T03:kodi:audio.truehd,T08:kodi:audio.opus"
    args = parser.parse_args(["calibrate", "apply", "--undo", "K", "--json"])
    assert args.undo == "K" and args.kit is None


# ---- Plan 4B: one reusable actual-emitter entry for the Dashboard's checked-in fixtures (U4) ----

PLAN4B_FIXTURES = ("version", "compare_plan", "compare_all", "rank_overall", "rank_device", "quick_overall",
                   "quick_device", "quick_both", "quick_partial", "quick_just_player_alternatives")


def _canonical(doc):
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def test_plan4b_emitter_reexports_the_b1_emitters_unchanged(tmp_path, monkeypatch):
    from test_videosuite_comparison_plan import emit_rank_documents
    from test_videosuite_quick import emit_quick_documents
    docs = emit_plan4b_documents(tmp_path / "all")
    assert tuple(docs) == PLAN4B_FIXTURES
    (tmp_path / "rank").mkdir()
    monkeypatch.setenv("VIDEOSUITE_SETTINGS", str(tmp_path / "rank" / "no_settings.json"))
    rank = emit_rank_documents(tmp_path / "rank")
    for name, key in (("compare_plan", "plan"), ("compare_all", "compare"), ("rank_overall", "rank_overall"),
                      ("rank_device", "rank_device")):
        expected = json.loads(_canonical(rank[key]).replace(_canonical(str(tmp_path / "rank"))[1:-1], "<SCRATCH>"))
        assert docs[name] == expected, name
    quick = emit_quick_documents(tmp_path / "quick")
    partial = emit_quick_documents(tmp_path / "partial", partial=True)
    assert docs["quick_overall"] == quick["overall"] and docs["quick_device"] == quick["device"]
    assert docs["quick_just_player_alternatives"] == quick["both"]
    assert docs["quick_both"]["selected"] == quick["both"]["selected"]
    assert list(docs["quick_both"]["devices"]) == ["sony_bravia_8_ii/just_player"]
    assert docs["quick_both"]["alternatives"] == []
    assert docs["quick_partial"] == partial["both"]
    assert all(doc["tool_version"] == __version__ for doc in docs.values())


def test_plan4b_emitter_has_no_transient_paths_and_keeps_real_identities(tmp_path):
    from videosuite.record import record_id
    from videosuite.record_snapshot import make_record_snapshot
    docs = emit_plan4b_documents(tmp_path)
    text = _canonical(docs)
    assert str(tmp_path) not in text and str(tmp_path).replace("\\", "\\\\") not in text
    plan = docs["compare_plan"]
    for c, r in zip(plan["candidates"], plan["records"]):
        assert r["id"] == c["id"] == record_id(c["path"], c["size"], c["mtime_ns"])
    assert plan["records_digest"] == make_record_snapshot(plan["records"], plan["candidates"])["records_digest"]
    assert docs["compare_all"]["records_digest"] == docs["rank_device"]["records_digest"] == plan["records_digest"]
    alt = docs["quick_just_player_alternatives"]
    assert alt["selected"] == {"device": "sony_bravia_8_ii", "player": "just_player"}
    assert [(a["device"], a["player"]) for a in alt["alternatives"]] == [("sony_bravia_8_ii", "builtin_usb"),
                                                                        ("sony_bravia_8_ii", "kodi")]


def test_plan4b_emitter_two_processes_match_and_semantic_mutation_drifts(tmp_path):
    code = ("import json,sys; from pathlib import Path; from test_videosuite_cli import emit_plan4b_documents; "
            "print(json.dumps(emit_plan4b_documents(Path(sys.argv[1]), mutate=sys.argv[2]=='1'), "
            "sort_keys=True, ensure_ascii=False))")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), str(Path(__file__).parent)]), PYTHONIOENCODING="utf-8")
    outputs = []
    for name, mutation in (("one", "0"), ("two", "0"), ("changed", "1")):
        proc = subprocess.run([sys.executable, "-c", code, str(tmp_path / name), mutation], env=env, cwd=str(ROOT),
                              capture_output=True, encoding="utf-8", timeout=120)
        assert proc.returncode == 0, proc.stderr
        outputs.append(json.loads(proc.stdout))
    assert outputs[0] == outputs[1]
    assert outputs[2]["compare_plan"]["records_digest"] != outputs[0]["compare_plan"]["records_digest"]
    from videosuite.record_snapshot import make_record_snapshot
    changed = outputs[2]["compare_plan"]
    assert changed["records_digest"] == make_record_snapshot(changed["records"], changed["candidates"])["records_digest"]


def _scrub_prefix(value, prefix):
    """Replace ONLY a transient scratch/report-root prefix of a string value (never ids, digests or input paths)."""
    if isinstance(value, str):
        return "<SCRATCH>" + value[len(prefix):] if value.startswith(prefix) else value
    if isinstance(value, list):
        return [_scrub_prefix(item, prefix) for item in value]
    if isinstance(value, dict):
        return {key: _scrub_prefix(item, prefix) for key, item in value.items()}
    return value


def emit_plan4b_documents(root, *, mutate=False):
    """Every Plan 4B Dashboard fixture from the actual CLI emitters under the shared deterministic harness.

    Reuses the U1-U3 emitters (virtual inputs C:\plan4b-fixture-inputs\A/B/C.mkv with fixed sizes/mtimes, fixed
    facts, fixed pair outcomes and clock). ``mutate`` changes one semantic fact (A's known HDR) before any record id,
    candidate or digest is built, so the real emitters recompute everything from the changed input."""
    import contextlib
    from unittest.mock import patch
    import test_videosuite_comparison_plan as plan_module
    import test_videosuite_quick as quick_module
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    original = plan_module.fixed_records
    records = (lambda m=False: original(True)) if mutate else original
    documents = {}
    with patch.object(plan_module, "fixed_records", records), patch.object(quick_module, "fixed_records", records):
        version_root = root / "version"
        version_root.mkdir()
        with patch.dict(os.environ, VIDEOSUITE_SETTINGS=str(version_root / "no_settings.json"),
                        VIDEOSUITE_CALIBRATION=str(version_root / "no_calibration.json")):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                assert cli.main(["version", "--json"]) == 0
        documents["version"] = _scrub_prefix(json.loads(out.getvalue()), str(version_root))
        full_root = root / "full"
        full_root.mkdir()
        with patch.dict(os.environ, VIDEOSUITE_SETTINGS=str(full_root / "no_settings.json"),
                        VIDEOSUITE_CALIBRATION=str(full_root / "no_calibration.json")):
            full = plan_module.emit_rank_documents(full_root)
        for name, key in (("compare_plan", "plan"), ("compare_all", "compare"), ("rank_overall", "rank_overall"),
                          ("rank_device", "rank_device")):
            documents[name] = _scrub_prefix(full[key], str(full_root))
        quick = quick_module.emit_quick_documents(root / "quick")
        single = quick_module.emit_quick_documents(root / "single", include_alternatives=False)
        partial = quick_module.emit_quick_documents(root / "partial", partial=True)
    documents.update(quick_overall=quick["overall"], quick_device=quick["device"], quick_both=single["both"],
                     quick_partial=partial["both"], quick_just_player_alternatives=quick["both"])
    return {name: documents[name] for name in PLAN4B_FIXTURES}
