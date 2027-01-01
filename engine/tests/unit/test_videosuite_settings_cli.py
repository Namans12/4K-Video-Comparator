"""Task C8: the owner's settings reach the CLI (file system default, JSON ``settings`` block, devices overrides, text lines)."""

import json
from pathlib import Path

from videosuite import cli
from videosuite.device_profile import CONFIDENCE, ProfileError, load_profiles
from vs_helpers import make_record

SCHEMA = "videosuite-settings/1"
TV = "sony_bravia_8_ii/builtin_usb"
OWNER_MKV = ["dolby_vision", "none", 100, "owner", "Dolby Vision logo shown in the owner's test", "owner_test"]
P81 = dict(profile=8, sub_profile="8.1", el_type="none", base_layer="hdr10", el_present=False)
BIG = 70_000_000_000


def _files(tmp_path, names):
    out = []
    for n in names:
        d = tmp_path / n.split("|")[0]
        d.mkdir(exist_ok=True)
        f = d / n.split("|")[1]
        f.write_bytes(b"x")
        out.append(str(f))
    return out


def _use(tmp_path, monkeypatch, obj, name="owner_settings.json"):
    """Write a settings file (a dict becomes JSON, a string is written as is) and point VIDEOSUITE_SETTINGS at it."""
    p = tmp_path / name
    p.write_text(obj if isinstance(obj, str) else json.dumps(obj), encoding="utf-8")
    monkeypatch.setenv("VIDEOSUITE_SETTINGS", str(p))
    return p


def _tv_settings(**device):
    return {"schema": SCHEMA, "devices": {"sony_bravia_8_ii": device}}


def _override_settings(value=None, reason="owner test 2026-11-02", **extra):
    ov = {"device": "sony_bravia_8_ii", "player": "builtin_usb", "rule": "hdr_map.dv_p8_1@matroska",
          "value": value or OWNER_MKV, "reason": reason, **extra}
    return {"schema": SCHEMA, "rule_overrides": [ov]}


def _run(argv, table, capsys, **kw):
    rc = cli.main(argv, build_fn=lambda p: table[p], **kw)
    cap = capsys.readouterr()
    return rc, cap.out, cap.err


def _ok_runner(cmd, **kw):
    out = cmd[cmd.index("--output-json") + 1]
    Path(out).write_text(json.dumps({"comparison": {"winner": "tie"}}), encoding="utf-8")
    Path(cmd[cmd.index("--output-text") + 1]).write_text("t", encoding="utf-8")
    Path(cmd[cmd.index("--output-html") + 1]).write_text("h", encoding="utf-8")

    class R:
        returncode = 0
    return R()


def _score_json(f, capsys, *extra, size=BIG):
    rc, out, err = _run(["score", f, "--device", "sony_bravia_8_ii", "--player", "builtin_usb", "--json", *extra],
                        {f: make_record(name=f, size_bytes=size)}, capsys)
    assert rc == 0
    return json.loads(out), err


def _tv_row(doc):
    return doc["records"][0]["playback"][TV]


# ---- 1. a broken settings file never changes a result or the exit code ----

def test_a_broken_settings_file_warns_and_changes_nothing(tmp_path, capsys, monkeypatch):
    (f,) = _files(tmp_path, ["d|Film.mkv"])
    base, base_err = _score_json(f, capsys)                                   # no settings file at all
    assert base["settings"]["loaded"] is False and base["settings"]["errors"] == [] and base_err == ""
    path = _use(tmp_path, monkeypatch, "{ this is not json")
    doc, err = _score_json(f, capsys)
    assert doc["settings"]["loaded"] is False and doc["settings"]["path"] == str(path)
    assert len(doc["settings"]["errors"]) == 1 and "cannot read settings" in doc["settings"]["errors"][0]
    assert err.count("videosuite: settings: ") == 1 and doc["settings"]["errors"][0] in err
    assert doc["records"] == base["records"]                                   # identical to a run without a file


# ---- 2. the file system default ----

def test_settings_exfat_removes_the_fat32_veto_and_is_reported_as_from_settings(tmp_path, capsys, monkeypatch):
    (f,) = _files(tmp_path, ["d|Film.mkv"])
    _use(tmp_path, monkeypatch, _tv_settings(usb_filesystem="exfat"))
    doc, err = _score_json(f, capsys)
    row = _tv_row(doc)
    assert err == "" and "fat32_limit" not in {i["code"] for i in row["issues"]} and row["verdict"] != "WONT_PLAY"
    assert row["usb_filesystem"] == "exfat" and row["usb_filesystem_source"] == "settings" and row["audio_output"] is None
    cli_doc, _ = _score_json(f, capsys, "--fs", "fat32")
    cli_row = _tv_row(cli_doc)
    assert cli_row["verdict"] == "WONT_PLAY" and "fat32_limit" in {i["code"] for i in cli_row["issues"]}
    assert cli_row["usb_filesystem"] == "fat32" and cli_row["usb_filesystem_source"] == "cli"


def test_without_a_file_system_the_source_is_none(tmp_path, capsys):
    (f,) = _files(tmp_path, ["d|Film.mkv"])
    row = _tv_row(_score_json(f, capsys)[0])
    assert row["usb_filesystem"] is None and row["usb_filesystem_source"] is None and row["audio_output"] is None


def test_audio_output_is_reported_on_each_playback_result(tmp_path, capsys, monkeypatch):
    (f,) = _files(tmp_path, ["d|Film.mkv"])
    _use(tmp_path, monkeypatch, _tv_settings(audio_output="avr"))
    assert _tv_row(_score_json(f, capsys)[0])["audio_output"] == "avr"


# ---- 3. the settings block in every JSON command ----

def test_every_json_command_carries_the_settings_block(tmp_path, capsys, monkeypatch):
    a, b = _files(tmp_path, ["x|A.mkv", "y|B.mkv"])
    table = {a: make_record(name=a, size_bytes=1), b: make_record(name=b, size_bytes=2)}
    reports = tmp_path / "reports"
    reports.mkdir()
    path = _use(tmp_path, monkeypatch, _tv_settings(usb_filesystem="ntfs"))
    keys = {"path", "loaded", "errors", "applied_count", "inactive"}                  # B3 fix F5: inactive is additive
    for argv in (["score", a, b], ["rank", a, b, "--reports", str(reports)], ["compare", a, b, "--out", str(tmp_path / "o")]):
        rc, out, err = _run(argv + ["--json"], table, capsys, runner=_ok_runner)
        doc = json.loads(out)
        assert rc == 0 and set(doc["settings"]) == keys, argv[0]
        assert doc["settings"] == {"path": str(path), "loaded": True, "errors": [], "applied_count": 0, "inactive": []}
    assert cli.main(["devices", "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert set(doc["settings"]) == keys and doc["settings"]["loaded"] is True and doc["settings"]["path"] == str(path)


def test_facts_json_has_no_settings_block(tmp_path, capsys):
    (f,) = _files(tmp_path, ["d|Film.mkv"])
    rc, out, err = _run(["facts", f, "--json"], {f: make_record(name=f)}, capsys)
    assert rc == 0 and "settings" not in json.loads(out)


# ---- 4. devices --json: per-device settings and per-player overrides ----

def _devices_doc(capsys):
    assert cli.main(["devices", "--json"]) == 0
    return json.loads(capsys.readouterr().out)


def _player(doc, dev, pid):
    d = next(d for d in doc["devices"] if d["id"] == dev)
    return d, next(p for p in d["players"] if p["id"] == pid)


def test_devices_json_lists_the_owner_override_and_counts_after_it(tmp_path, capsys, monkeypatch):
    base = _devices_doc(capsys)
    _, base_p = _player(base, "sony_bravia_8_ii", "builtin_usb")
    assert base_p["overrides"] == [] and base_p["rule_counts"]["owner"] == 3      # what the owner saw on the TV ships with the app
    for d in base["devices"]:
        assert d["settings"] == {"usb_filesystem": None, "audio_output": None}
    _use(tmp_path, monkeypatch, {**_override_settings(owner_statement=True),
                                 "devices": {"sony_bravia_8_ii": {"usb_filesystem": "exfat", "audio_output": "soundbar"}}})
    doc = _devices_doc(capsys)
    dev, p = _player(doc, "sony_bravia_8_ii", "builtin_usb")
    assert p["overrides"] == [{"rule": "hdr_map.dv_p8_1@matroska", "source": "rule_overrides", "reason": "owner test 2026-11-02",
                               "confidence": "owner"}]
    assert p["rule_counts"]["owner"] == 4 and sum(p["rule_counts"].values()) == sum(base_p["rule_counts"].values())
    assert p["rule_counts"]["inferred"] == base_p["rule_counts"]["inferred"] - 1                    # it replaced an inferred rule
    assert dev["settings"] == {"usb_filesystem": "exfat", "audio_output": "soundbar"}
    assert doc["settings"]["applied_count"] == 1
    for other in doc["devices"]:
        for q in other["players"]:
            if (other["id"], q["id"]) != ("sony_bravia_8_ii", "builtin_usb"):
                assert q["overrides"] == [] or q["id"] == "kodi"                                    # the soundbar setting may touch Kodi's audio


def test_a_refused_override_leaves_the_counts_alone_and_warns_on_stderr(tmp_path, capsys, monkeypatch):
    _, base_p = _player(_devices_doc(capsys), "sony_bravia_8_ii", "builtin_usb")
    official = ["dolby_vision", "none", 100, "official", "claimed official", "owner_test"]
    _use(tmp_path, monkeypatch, _override_settings(value=official))
    assert cli.main(["devices", "--json"]) == 0
    cap = capsys.readouterr()
    doc = json.loads(cap.out)
    _, p = _player(doc, "sony_bravia_8_ii", "builtin_usb")
    assert p["rule_counts"] == base_p["rule_counts"] and p["overrides"] == []
    assert doc["settings"]["applied_count"] == 0 and len(doc["settings"]["errors"]) == 1
    assert "cannot claim official evidence" in doc["settings"]["errors"][0]
    assert cap.err.count("videosuite: settings: ") == 1 and "cannot claim official evidence" in cap.err


# ---- 5. text lines ----

def test_devices_text_names_the_settings_file_and_the_overridden_player(tmp_path, capsys, monkeypatch):
    path = tmp_path / "no_settings.json"                                                           # the autouse fixture's path
    assert cli.main(["devices"]) == 0
    first = capsys.readouterr().out.splitlines()[0]
    assert first == f"settings: {path} (not found; defaults in use)"
    path = _use(tmp_path, monkeypatch, _override_settings(owner_statement=True))
    assert cli.main(["devices"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == f"settings: {path} (loaded)"
    assert any(line.startswith("sony_bravia_8_ii/builtin_usb") and line.endswith("(1 rule(s) set by your settings)") for line in lines)
    assert sum("rule(s) set by your settings" in line for line in lines) == 1


def test_devices_text_says_when_the_settings_file_could_not_be_used(tmp_path, capsys, monkeypatch):
    path = _use(tmp_path, monkeypatch, "{ not valid json")
    assert cli.main(["devices"]) == 0                                                              # a broken file never changes the exit code
    cap = capsys.readouterr()
    assert cap.out.splitlines()[0] == f"settings: {path} (could not be used; defaults in use)"
    assert "videosuite: settings:" in cap.err                                                      # the problem itself goes to stderr
    assert not any("rule(s) set by your settings" in line for line in cap.out.splitlines())


def test_score_text_prints_the_file_system_and_where_it_came_from(tmp_path, capsys, monkeypatch):
    (f,) = _files(tmp_path, ["d|Film.mkv"])
    table = {f: make_record(name=f, size_bytes=BIG)}
    argv = ["score", f, "--device", "sony_bravia_8_ii", "--player", "builtin_usb"]
    rc, out, err = _run(argv, table, capsys)
    assert rc == 0 and "USB drive file system" not in out                                           # unknown: no line
    _use(tmp_path, monkeypatch, _tv_settings(usb_filesystem="exfat"))
    rc, out, err = _run(argv, table, capsys)
    lines = out.splitlines()
    heading = next(i for i, line in enumerate(lines) if line.endswith(f"[{TV}]"))
    assert lines[heading + 1] == "  USB drive file system: exFAT (from your settings)"
    rc, out, err = _run(argv + ["--fs", "fat32"], table, capsys)
    assert "  USB drive file system: FAT32 (--fs)" in out.splitlines() and "exFAT" not in out


# ---- 6. a broken bundled profile still exits 2 ----

def test_a_broken_profile_still_exits_2_in_every_command(tmp_path, capsys, monkeypatch):
    (f,) = _files(tmp_path, ["d|Film.mkv"])

    def broken(*a, **k):
        raise ProfileError("galaxy.json: audio.ac3: bad rule")

    monkeypatch.setattr(cli, "load_profiles", broken)
    assert cli.main(["score", f], build_fn=lambda p: make_record(name=p)) == 2
    assert "bad rule" in capsys.readouterr().err
    assert cli.main(["devices"]) == 2
    assert "bad rule" in capsys.readouterr().err


def test_profiles_and_settings_returns_merged_profiles_and_the_report(tmp_path, monkeypatch):
    _use(tmp_path, monkeypatch, _tv_settings(usb_filesystem="ntfs"))
    profiles, report = cli._profiles_and_settings()
    assert list(profiles) == list(load_profiles()) and profiles["sony_bravia_8_ii"]["settings"]["usb_filesystem"] == "ntfs"
    assert set(report) == {"path", "loaded", "errors", "applied", "inactive"} and report["loaded"] is True
    assert set(CONFIDENCE) >= {"owner"}


# ---- 7. B3 fix F5: an entry measured under other conditions is listed in "inactive", not an error ----

def test_an_inactive_calibration_entry_is_in_the_json_inactive_list_and_never_on_stderr(tmp_path, capsys, monkeypatch):
    a, b = _files(tmp_path, ["x|A.mkv", "y|B.mkv"])
    table = {a: make_record(name=a, size_bytes=1), b: make_record(name=b, size_bytes=2)}
    reports = tmp_path / "reports"
    reports.mkdir()
    entry = {"device": "sony_bravia_8_ii", "player": "builtin_usb", "rule": "audio.opus",
             "value": ["silent", "owner", "kit test", "owner_test"], "reason": "kit k1", "owner_statement": True,
             "kit": "k1", "applied_at": "2026-10-17T10:00:00+00:00", "when": {"audio_output": "tv_speakers"}}
    _use(tmp_path, monkeypatch, {**_tv_settings(audio_output="avr"), "rule_overrides": [entry]})
    expected = [{"rule": "audio.opus", "device": "sony_bravia_8_ii", "player": "builtin_usb",
                 "reason": "owner_settings.json: rule_overrides[0]: audio.opus was measured under other settings "
                           "(audio_output tv_speakers; now audio_output avr); it is not used"}]
    for argv in (["score", a, b], ["rank", a, b, "--reports", str(reports)], ["compare", a, b, "--out", str(tmp_path / "o")]):
        rc, out, err = _run(argv + ["--json"], table, capsys, runner=_ok_runner)
        doc = json.loads(out)
        assert rc == 0 and doc["settings"]["errors"] == [] and doc["settings"]["inactive"] == expected, argv[0]
        assert "videosuite: settings:" not in err and "measured under other settings" not in err, argv[0]
    assert cli.main(["devices", "--json"]) == 0
    cap = capsys.readouterr()
    doc = json.loads(cap.out)
    assert doc["settings"]["inactive"] == expected and doc["settings"]["errors"] == [] and cap.err == ""
    assert cli.main(["devices"]) == 0                                                             # text: the file is loaded
    assert capsys.readouterr().out.splitlines()[0].endswith("(loaded)")


def test_an_invalid_entry_out_of_condition_is_still_an_error_on_stderr(tmp_path, capsys, monkeypatch):
    (f,) = _files(tmp_path, ["d|Film.mkv"])
    entry = {"device": "sony_bravia_8_ii", "player": "builtin_usb", "rule": "audio.opus",
             "value": ["silent", "official", "claimed", "owner_test"], "reason": "kit k1",
             "kit": "k1", "applied_at": "2026-10-17T10:00:00+00:00", "when": {"audio_output": "tv_speakers"}}
    _use(tmp_path, monkeypatch, {**_tv_settings(audio_output="avr"), "rule_overrides": [entry]})
    doc, err = _score_json(f, capsys)
    assert doc["settings"]["inactive"] == []
    assert len(doc["settings"]["errors"]) == 1 and "cannot claim official evidence" in doc["settings"]["errors"][0]
    assert err.count("videosuite: settings: ") == 1 and "cannot claim official evidence" in err
