"""Owner settings core (C7): file, loader, merge and rule overrides with an honest evidence rule.

Every settings file is written into ``tmp_path`` and loaded with ``load_settings(path)``; the player under test always comes
from the MERGED profiles (``apply_settings``), never from a module constant.
"""

import copy
import json
from pathlib import Path

import pytest

from videosuite import device_profile as dp
from videosuite import settings as st
from videosuite.device_profile import ProfileError, get_player, load_profile, load_profiles
from videosuite.playback import evaluate
from vs_helpers import make_record

ROOT = Path(__file__).resolve().parents[2]
DEVICES = ROOT / "videosuite" / "devices"
SCHEMA = "videosuite-settings/1"
P81 = dict(profile=8, sub_profile="8.1", el_type="none", base_layer="hdr10", el_present=False)
TRUEHD = ("truehd", 8, "Dolby TrueHD + Dolby Atmos", True, "atmos")
DDP = ("eac3", 6, "Dolby Digital Plus + Dolby Atmos", False, "atmos")

OWNER_MKV = ["dolby_vision", "none", 100, "owner", "Dolby Vision logo shown in the owner's test", "owner_test"]
GOOD_OVERRIDE = {"device": "sony_bravia_8_ii", "player": "builtin_usb", "rule": "hdr_map.dv_p8_1@matroska",
                 "value": ["dolby_vision", "none", 90, "reviewed", "owner read it from a forum", "owner_settings"],
                 "reason": "a valid companion override"}


def _write(tmp_path, obj, name="settings.json"):
    p = tmp_path / name
    p.write_text(obj if isinstance(obj, str) else json.dumps(obj), encoding="utf-8")
    return p


def _settings(**kw):
    return {"schema": SCHEMA, **kw}


def _merge(tmp_path, obj):
    """(merged profiles, report) for a settings object written to tmp_path."""
    loaded = st.load_settings(_write(tmp_path, obj))
    return st.apply_settings(load_profiles(), loaded)


def _player(profiles, device, pid=None):
    return get_player(profiles[device], pid)


def _override(rule, value, reason="owner test", device="sony_bravia_8_ii", player="builtin_usb", **extra):
    return {"device": device, "player": player, "rule": rule, "value": value, "reason": reason, **extra}


def _codes(res):
    return {i["code"] for i in res["issues"]}


# ---------------------------------------------------------------- 1. missing file

def test_decode_objects_owner_override_loads_and_applies_without_errors(tmp_path):
    override = _override("audio.eac3", ["decode_objects", "owner", "tested", "owner_test"], owner_statement=True)
    loaded = st.load_settings(_write(tmp_path, _settings(rule_overrides=[override])))
    assert loaded["errors"] == []
    merged, report = st.apply_settings(load_profiles(), loaded)
    assert report["errors"] == [] and len(report["applied"]) == 1
    assert _player(merged, "sony_bravia_8_ii")["audio"]["eac3"]["mode"] == "decode_objects"
    result = evaluate(make_record(audio=[DDP]), merged["sony_bravia_8_ii"])
    assert result["effective_audio"] == "EAC3 6ch (Atmos objects)"


def test_a_missing_file_loads_nothing_and_changes_nothing(tmp_path):
    loaded = st.load_settings(tmp_path / "nope.json")
    assert loaded["loaded"] is False and loaded["errors"] == [] and loaded["path"] == str(tmp_path / "nope.json")
    base = load_profiles()
    merged, report = st.apply_settings(base, loaded)
    assert report["applied"] == [] and report["errors"] == [] and report["loaded"] is False
    for pid, profile in merged.items():
        assert profile["settings"] == {"usb_filesystem": None, "audio_output": None}
        assert {k: v for k, v in profile.items() if k != "settings"} == base[pid]
    assert all("settings" not in p for p in base.values())                    # the input is never mutated


def test_apply_settings_never_mutates_the_profiles_it_is_given(tmp_path):
    base = load_profiles()
    snapshot = copy.deepcopy(base)
    _merge(tmp_path, _settings(devices={"vivobook_pro_16x": {"players": {"windows_player": {"store_extensions": {"hevc": True}}}}},
                               rule_overrides=[_override("hdr_map.dv_p8_1@matroska", OWNER_MKV, owner_statement=True)]))
    assert base == snapshot


# ---------------------------------------------------------------- 2. BOM and the example file

def test_a_utf8_bom_file_with_the_example_content_loads_without_errors(tmp_path):
    text = (ROOT / "videosuite" / "settings.example.json").read_text(encoding="utf-8")
    p = tmp_path / "bom.json"
    p.write_bytes(b"\xef\xbb\xbf" + text.encode("utf-8"))
    loaded = st.load_settings(p)
    assert loaded["loaded"] is True and loaded["errors"] == []
    assert loaded["data"]["devices"]["sony_bravia_8_ii"]["usb_filesystem"] == "exfat"


def test_the_example_file_loads_and_applies_with_zero_errors_against_the_bundled_profiles():
    example = ROOT / "videosuite" / "settings.example.json"
    loaded = st.load_settings(example)
    assert loaded["loaded"] is True and loaded["errors"] == []
    merged, report = st.apply_settings(load_profiles(), loaded)
    assert report["errors"] == [] and report["loaded"] is True
    assert merged["sony_bravia_8_ii"]["settings"] == {"usb_filesystem": "exfat", "audio_output": "tv_speakers"}
    assert merged["vivobook_pro_16x"]["settings"] == {"usb_filesystem": None, "audio_output": None}
    win = _player(merged, "vivobook_pro_16x", "windows_player")
    assert win["video_codecs"]["hevc"]["status"] == "ok" and win["video_codecs"]["av1"]["status"] == "ok"
    assert [a["rule"] for a in report["applied"]] == ["video_codecs.hevc", "video_codecs.av1"]


# ---------------------------------------------------------------- 3. unreadable files

def test_invalid_json_wrong_schema_a_list_and_a_big_file_are_reported_and_never_raise(tmp_path):
    bad = _write(tmp_path, "{not json", "a.json")
    r = st.load_settings(bad)
    assert r["loaded"] is False and r["data"] == {"devices": {}, "rule_overrides": []}
    assert len(r["errors"]) == 1 and r["errors"][0].startswith("a.json: cannot read settings: ")

    r = st.load_settings(_write(tmp_path, {"schema": "videosuite-settings/2"}, "b.json"))
    assert r["loaded"] is False
    assert r["errors"] == ["b.json: schema must be 'videosuite-settings/1' (found 'videosuite-settings/2'); the file is ignored"]
    r = st.load_settings(_write(tmp_path, {"devices": {}}, "b2.json"))
    assert r["loaded"] is False and r["errors"] == ["b2.json: schema must be 'videosuite-settings/1' (found None); the file is ignored"]

    r = st.load_settings(_write(tmp_path, [1, 2], "c.json"))
    assert r["loaded"] is False and r["errors"] == ["c.json: settings must be a JSON object"]

    big = tmp_path / "d.json"
    big.write_text(json.dumps(_settings()) + " " * (2 * 1024 * 1024), encoding="utf-8")
    r = st.load_settings(big)
    assert r["loaded"] is False and r["errors"] == ["d.json: settings file is larger than 1 MB; it is ignored"]

    (tmp_path / "e.json").write_bytes(b"\xff\xfe\x00bad")
    r = st.load_settings(tmp_path / "e.json")
    assert r["loaded"] is False and r["errors"][0].startswith("e.json: cannot read settings: ")
    r = st.load_settings(tmp_path)                                              # a directory: unreadable, not a crash
    assert r["loaded"] is False and r["errors"] and "cannot read settings" in r["errors"][0]


def test_an_unloaded_file_leaves_the_profiles_untouched_and_reports_its_errors(tmp_path):
    loaded = st.load_settings(_write(tmp_path, "{oops", "z.json"))
    merged, report = st.apply_settings(load_profiles(), loaded)
    assert report["loaded"] is False and report["errors"] == loaded["errors"] and report["applied"] == []
    assert all(p["settings"] == {"usb_filesystem": None, "audio_output": None} for p in merged.values())


# ---------------------------------------------------------------- 4. partial files

def test_unknown_keys_and_bad_values_are_listed_and_the_rest_is_applied(tmp_path):
    obj = _settings(colour="red", devices={
        "sony_bravia_8_ii": {"usb_filesystem": "ext4", "audio_output": "avr", "volume": 11},
        "vivobook_pro_16x": {"usb_filesystem": "ntfs", "audio_output": "headphones"}})
    loaded = st.load_settings(_write(tmp_path, obj, "s.json"))
    assert loaded["loaded"] is True
    assert "s.json: unknown key 'colour' (typo?)" in loaded["errors"]
    assert "s.json: devices.sony_bravia_8_ii.usb_filesystem must be one of fat32, exfat, ntfs" in loaded["errors"]
    assert "s.json: unknown key 'volume' in devices.sony_bravia_8_ii (typo?)" in loaded["errors"]
    assert "s.json: devices.vivobook_pro_16x.audio_output must be one of tv_speakers, soundbar, avr" in loaded["errors"]
    assert len(loaded["errors"]) == 4
    merged, report = st.apply_settings(load_profiles(), loaded)
    assert merged["sony_bravia_8_ii"]["settings"] == {"usb_filesystem": None, "audio_output": "avr"}
    assert merged["vivobook_pro_16x"]["settings"] == {"usb_filesystem": "ntfs", "audio_output": None}
    assert report["errors"] == loaded["errors"]


def test_an_unknown_device_and_an_unknown_player_are_reported_by_apply_settings(tmp_path):
    obj = _settings(devices={"toaster": {"usb_filesystem": "fat32"},
                             "sony_bravia_8_ii": {"players": {"winamp": {"store_extensions": {"hevc": True}}}}})
    merged, report = _merge(tmp_path, obj)
    name = "settings.json"
    known = sorted(load_profiles())
    assert f"{name}: devices.toaster: no such device (known: {known})" in report["errors"]
    assert f"{name}: devices.sony_bravia_8_ii.players.winamp: no such player" in report["errors"]
    assert len(report["errors"]) == 2 and report["applied"] == []
    assert all(p["settings"]["usb_filesystem"] is None for p in merged.values())


def test_loader_errors_for_the_shapes_of_the_file(tmp_path):
    obj = _settings(devices={"d": {"players": {"p": {"store_extensions": {"hevc": "yes"}}}}}, rule_overrides="nope")
    r = st.load_settings(_write(tmp_path, obj, "t.json"))
    assert "t.json: devices.d.players.p.store_extensions.hevc must be true or false" in r["errors"]
    assert "t.json: rule_overrides must be a list" in r["errors"]
    r = st.load_settings(_write(tmp_path, _settings(devices=[1], rule_overrides=[3, {"device": "d"}]), "u.json"))
    assert r["loaded"] is True and r["errors"]                                  # odd shapes are errors, never exceptions
    assert r["data"]["rule_overrides"] == []


# ---------------------------------------------------------------- 5. store extensions

def test_store_extensions_make_the_windows_player_plays_well(tmp_path):
    rec = make_record(audio=[("aac", 2, "", False, "none")])
    base = load_profiles()
    lap0, win0 = base["vivobook_pro_16x"], get_player(base["vivobook_pro_16x"], "windows_player")
    assert evaluate(rec, lap0, win0)["verdict"] == "RISKY"
    merged, report = _merge(tmp_path, _settings(devices={"vivobook_pro_16x": {"players": {"windows_player": {"store_extensions": {"hevc": True}}}}}))
    assert report["errors"] == []
    lap, win = merged["vivobook_pro_16x"], _player(merged, "vivobook_pro_16x", "windows_player")
    rule = win["video_codecs"]["hevc"]
    assert (rule["status"], rule["conf"], rule["src"]) == ("ok", "owner", "owner_settings")
    assert rule["note"] == "HEVC Video Extensions installed (owner settings); playback itself is not yet tested"
    assert win["sources"]["owner_settings"] == str(tmp_path / "settings.json")
    res = evaluate(rec, lap, win)
    assert res["verdict"] == "PLAYS_WELL" and "video_codecs_risky" not in _codes(res)
    assert report["applied"] == [{"device": "vivobook_pro_16x", "player": "windows_player", "rule": "video_codecs.hevc",
                                  "source": "store_extensions", "reason": "HEVC Video Extensions installed (owner settings)",
                                  "confidence": "owner"}]
    assert base["vivobook_pro_16x"]["players"][1]["video_codecs"]["hevc"]["status"] == "risky"     # the input stays as it was


def test_store_extensions_false_changes_nothing_and_an_undeclared_codec_is_an_error(tmp_path):
    merged, report = _merge(tmp_path, _settings(devices={"vivobook_pro_16x": {"players": {
        "windows_player": {"store_extensions": {"hevc": False}},
        "vlc": {"store_extensions": {"hevc": True}}}}}))
    assert _player(merged, "vivobook_pro_16x", "windows_player")["video_codecs"]["hevc"]["status"] == "risky"
    assert _player(merged, "vivobook_pro_16x", "vlc")["video_codecs"]["hevc"]["status"] == "ok"
    assert report["errors"] == ["settings.json: devices.vivobook_pro_16x.players.vlc.store_extensions.hevc: "
                                "this player declares no Store extension for hevc"]
    assert report["applied"] == []
    merged, report = _merge(tmp_path, _settings(devices={"vivobook_pro_16x": {"players": {"windows_player": {"store_extensions": {"vp9": True}}}}}))
    assert any("this player declares no Store extension for vp9" in e for e in report["errors"])


# ---------------------------------------------------------------- 6. audio output

def test_audio_output_avr_makes_truehd_usable_on_kodi_only(tmp_path):
    rec = make_record(dv=P81, audio=[TRUEHD])
    base_kodi = get_player(load_profiles()["sony_bravia_8_ii"], "kodi")
    assert evaluate(rec, load_profiles()["sony_bravia_8_ii"], base_kodi)["verdict"] == "RISKY"
    merged, report = _merge(tmp_path, _settings(devices={"sony_bravia_8_ii": {"audio_output": "avr"}}))
    tv = merged["sony_bravia_8_ii"]
    assert tv["settings"] == {"usb_filesystem": None, "audio_output": "avr"}
    kodi = _player(merged, "sony_bravia_8_ii", "kodi")
    res = evaluate(rec, tv, kodi)
    assert res["effective_audio"].startswith("TRUEHD 8ch")
    assert "audio_unverified" not in _codes(res) and "no_decodable_audio" not in _codes(res) and res["verdict"] != "RISKY"
    assert kodi["audio"]["truehd"]["mode"] == "passthrough" and kodi["audio"]["dts_hd"]["mode"] == "passthrough"
    assert report["applied"] == [
        {"device": "sony_bravia_8_ii", "player": "kodi", "rule": "audio.truehd", "source": "audio_output",
         "reason": "audio output is avr (owner settings)", "confidence": "forum"},
        {"device": "sony_bravia_8_ii", "player": "kodi", "rule": "audio.dts_hd", "source": "audio_output",
         "reason": "audio output is avr (owner settings)", "confidence": "inferred"}]
    builtin = _player(merged, "sony_bravia_8_ii")
    assert builtin["audio"]["truehd"]["mode"] == "silent"                       # no audio_by_output there: unchanged


def test_tv_speakers_or_no_settings_keep_the_bundled_audio_rules(tmp_path):
    rec = make_record(dv=P81, audio=[TRUEHD])
    for obj in (_settings(devices={"sony_bravia_8_ii": {"audio_output": "tv_speakers"}}), _settings()):
        merged, report = _merge(tmp_path, obj)
        kodi = _player(merged, "sony_bravia_8_ii", "kodi")
        assert evaluate(rec, merged["sony_bravia_8_ii"], kodi)["verdict"] == "RISKY" and report["applied"] == []
    assert merged["sony_bravia_8_ii"]["settings"] == {"usb_filesystem": None, "audio_output": None}


# ---------------------------------------------------------------- 7. overrides, valid

def test_a_deliberate_owner_override_changes_the_mkv_dolby_vision_score(tmp_path):
    rec = make_record(dv=P81, audio=[DDP])
    tv0 = load_profiles()["sony_bravia_8_ii"]
    before = evaluate(rec, tv0)["score"]
    ov = _override("hdr_map.dv_p8_1@matroska", OWNER_MKV, reason="owner test 2026-11-02", owner_statement=True)
    merged, report = _merge(tmp_path, _settings(rule_overrides=[ov]))
    assert report["errors"] == []
    tv = merged["sony_bravia_8_ii"]
    rule = _player(merged, "sony_bravia_8_ii")["hdr_map"]["dv_p8_1@matroska"]            # split at the FIRST dot: the key keeps '@matroska'
    assert (rule["out"], rule["qoe"], rule["conf"], rule["src"]) == ("dolby_vision", 100, "owner", "owner_test")
    after = evaluate(rec, tv)
    assert after["score"] == 94.0 and after["score"] > before and after["evidence"] != "inferred"
    assert report["applied"] == [{"device": "sony_bravia_8_ii", "player": "builtin_usb", "rule": "hdr_map.dv_p8_1@matroska",
                                  "source": "rule_overrides", "reason": "owner test 2026-11-02", "confidence": "owner"}]
    assert load_profiles()["sony_bravia_8_ii"]["players"][0]["hdr_map"]["dv_p8_1@matroska"]["conf"] == "inferred"


def test_a_limits_override_is_validated_by_the_limit_validator(tmp_path):
    rec = make_record(dv=P81)
    rec["video"]["fps"] = 50.0
    tv0 = load_profiles()["sony_bravia_8_ii"]
    assert "limit_fps" not in _codes(evaluate(rec, tv0))
    ov = _override("limits.max_fps", [30, "owner", "owner saw stutter above 30 fps", "owner_test"], owner_statement=True)
    merged, report = _merge(tmp_path, _settings(rule_overrides=[ov]))
    assert report["errors"] == [] and report["applied"][0]["rule"] == "limits.max_fps"
    assert _player(merged, "sony_bravia_8_ii")["limits"]["max_fps"] == {"value": 30, "conf": "owner", "note": "owner saw stutter above 30 fps",
                                                                       "src": "owner_test"}
    res = evaluate(rec, merged["sony_bravia_8_ii"])
    assert "limit_fps" in _codes(res) and res["verdict"] == "RISKY"
    bad = _override("limits.max_fps", [0, "owner", "x", "owner_test"], owner_statement=True)
    merged, report = _merge(tmp_path, _settings(rule_overrides=[bad]))
    assert len(report["errors"]) == 1 and "rule_overrides[0]" in report["errors"][0] and "max_fps" in report["errors"][0]
    assert report["applied"] == [] and _player(merged, "sony_bravia_8_ii")["limits"]["max_fps"]["value"] == 60
    inf = _override("limits.max_fps", [float("inf"), "owner", "x", "owner_test"], owner_statement=True)
    text = json.dumps(_settings(rule_overrides=[inf]))                         # json.dumps writes the bare token Infinity
    merged, report = _merge(tmp_path, text)
    assert len(report["errors"]) == 1 and "max_fps" in report["errors"][0] and report["applied"] == []


def test_a_reviewed_override_with_the_settings_source_is_applied_and_listed(tmp_path):
    merged, report = _merge(tmp_path, _settings(rule_overrides=[GOOD_OVERRIDE]))
    assert report["errors"] == []
    builtin = _player(merged, "sony_bravia_8_ii")
    assert builtin["hdr_map"]["dv_p8_1@matroska"]["conf"] == "reviewed" and builtin["sources"]["owner_settings"] == str(tmp_path / "settings.json")
    assert report["applied"][0]["confidence"] == "reviewed" and report["applied"][0]["reason"] == "a valid companion override"


# ---------------------------------------------------------------- 8. overrides, refused

REFUSED = [
    ("official", _override("hdr_map.dv_p8_1@matroska", ["dolby_vision", "none", 100, "official", "x", "sony_help_video"]),
     "an override cannot claim official evidence"),
    ("owner without statement", _override("hdr_map.dv_p8_1@matroska", OWNER_MKV),
     'confidence owner needs "owner_statement": true (your own deliberate statement that you tested this)'),
    ("owner, wrong src", _override("hdr_map.dv_p8_1@matroska", ["dolby_vision", "none", 100, "owner", "x", "sony_help_video"], owner_statement=True),
     "confidence owner needs src owner_test or owner_settings"),
    ("statement with forum", _override("hdr_map.dv_p8_1@matroska", ["dolby_vision", "none", 100, "forum", "x", "owner_settings"], owner_statement=True),
     "owner_statement is only used with confidence owner"),
    ("banana", _override("hdr_map.dv_p8_1@matroska", ["dolby_vision", "none", 100, "banana", "x", "owner_settings"]),
     "confidence 'banana' is not one of"),
    ("unknown key", _override("hdr_map.dv_p9", ["dolby_vision", "none", 100, "inferred", "x", "owner_settings"]),
     "unknown key 'dv_p9' in hdr_map"),
    ("filesystem", _override("filesystem.fat32_max_bytes", [1, "inferred", "x", "owner_settings"]),
     "rule must be <section>.<key> with section one of"),
    ("weights", _override("weights.video", [1, "inferred", "x", "owner_settings"]), "rule must be <section>.<key> with section one of"),
    ("no dot", _override("hdr_map", ["dolby_vision", "none", 100, "inferred", "x", "owner_settings"]),
     "rule must be <section>.<key> with section one of"),
    ("no reason", {k: v for k, v in _override("limits.max_fps", [30, "inferred", "x", "owner_settings"]).items() if k != "reason"},
     "needs a non-empty reason"),
    ("blank reason", _override("limits.max_fps", [30, "inferred", "x", "owner_settings"], reason="  "), "needs a non-empty reason"),
    ("unknown player", _override("limits.max_fps", [30, "inferred", "x", "owner_settings"], player="winamp"), "no such player"),
    ("unknown device", _override("limits.max_fps", [30, "inferred", "x", "owner_settings"], device="toaster"), "no such device"),
]


@pytest.mark.parametrize("label,bad,text", REFUSED, ids=[r[0] for r in REFUSED])
def test_a_refused_override_is_reported_skipped_and_does_not_stop_a_valid_one(tmp_path, label, bad, text):
    good = dict(GOOD_OVERRIDE)
    merged, report = _merge(tmp_path, _settings(rule_overrides=[bad, good]))
    joined = "\n".join(report["errors"])
    assert text in joined, (label, report["errors"])
    assert "rule_overrides[0]" in joined                                        # the position in the file
    assert [a["reason"] for a in report["applied"]] == ["a valid companion override"]
    builtin = _player(merged, "sony_bravia_8_ii")
    assert builtin["hdr_map"]["dv_p8_1@matroska"]["conf"] == "reviewed"          # the valid one applied
    assert builtin["limits"]["max_fps"]["value"] == 60 and builtin["hdr_map"]["dv_p8_1@matroska"]["qoe"] == 90


def test_the_exact_refusal_texts(tmp_path):
    name = "settings.json"
    cases = {
        0: f"{name}: rule_overrides[0]: an override cannot claim official evidence",
        1: f'{name}: rule_overrides[0]: confidence owner needs "owner_statement": true (your own deliberate statement that you tested this)',
        2: f"{name}: rule_overrides[0]: confidence owner needs src owner_test or owner_settings",
        3: f"{name}: rule_overrides[0]: owner_statement is only used with confidence owner",
    }
    for idx, expected in cases.items():
        _, report = _merge(tmp_path, _settings(rule_overrides=[REFUSED[idx][1]]))
        assert report["errors"] == [expected], idx
    allowed = ", ".join(repr(s) for s in st.OVERRIDE_SECTIONS)
    _, report = _merge(tmp_path, _settings(rule_overrides=[REFUSED[6][1]]))
    assert report["errors"] == [f"{name}: rule_overrides[0]: rule must be <section>.<key> with section one of [{allowed}]"]


def test_loader_errors_for_override_entries(tmp_path):
    bad = _settings(rule_overrides=[
        {"device": "d", "player": "p", "rule": "limits.max_fps", "value": [1, "inferred", "", ""], "reason": "r", "owner_statement": "yes"},
        {"device": "d", "player": "p", "rule": "limits.max_fps", "value": [1, "inferred", "", ""], "reason": "r", "colour": 1},
        {"device": "d", "player": "p", "rule": "limits.max_fps", "value": [1, "inferred", "", ""]}])
    r = st.load_settings(_write(tmp_path, bad, "o.json"))
    assert "o.json: rule_overrides[0]: owner_statement must be true or false" in r["errors"]
    assert "o.json: unknown key 'colour' in rule_overrides[1] (typo?)" in r["errors"]
    assert "o.json: rule_overrides[2] needs a non-empty reason" in r["errors"]
    assert r["loaded"] is True and r["data"]["rule_overrides"] == []             # all three dropped


# ---------------------------------------------------------------- 9. veto honesty and ordering

def test_only_a_deliberate_owner_statement_can_make_an_override_veto(tmp_path):
    rec = make_record(audio=[DDP])
    weak = _override("audio.eac3", ["silent", "forum", "owner saw no sound", "owner_settings"], player="kodi")        # Kodi's own rule is only inferred
    merged, report = _merge(tmp_path, _settings(rule_overrides=[weak]))
    assert report["errors"] == [] and report["applied"][0]["confidence"] == "forum"
    res = evaluate(rec, merged["sony_bravia_8_ii"], _player(merged, "sony_bravia_8_ii", "kodi"))
    assert not [i for i in res["issues"] if i["severity"] == "veto"] and res["verdict"] != "WONT_PLAY"
    assert "no_decodable_audio" in _codes(res)                                   # still reported, as a risk

    strong = _override("audio.eac3", ["silent", "owner", "owner saw no sound", "owner_settings"], owner_statement=True)
    merged, report = _merge(tmp_path, _settings(rule_overrides=[strong]))
    assert report["errors"] == []
    res = evaluate(rec, merged["sony_bravia_8_ii"])
    vetoes = [i for i in res["issues"] if i["severity"] == "veto"]
    assert len(vetoes) == 1 and vetoes[0]["confidence"] == "owner" and res["verdict"] == "WONT_PLAY"


def test_the_later_of_two_overrides_of_the_same_rule_wins_and_both_are_listed(tmp_path):
    first = _override("limits.max_hevc_level", [120, "inferred", "first guess", "owner_settings"], reason="first")     # the bundled one is inferred
    second = _override("limits.max_hevc_level", [150, "inferred", "second guess", "owner_settings"], reason="second")
    merged, report = _merge(tmp_path, _settings(rule_overrides=[first, second]))
    assert report["errors"] == []
    assert _player(merged, "sony_bravia_8_ii")["limits"]["max_hevc_level"]["value"] == 150
    assert [a["reason"] for a in report["applied"]] == ["first", "second"]
    assert all(a["rule"] == "limits.max_hevc_level" and a["source"] == "rule_overrides" for a in report["applied"])


def _replace_text(rule, conf):
    return f'settings.json: rule_overrides[0]: {rule} overrides an {conf} rule; that needs confidence owner and "owner_statement": true'


def test_an_override_that_replaces_official_evidence_must_be_a_deliberate_owner_statement(tmp_path):
    rec = make_record(dv=P81, audio=[TRUEHD])
    weak = _override("audio.truehd", ["decode", "forum", "x", "owner_settings"])
    merged, report = _merge(tmp_path, _settings(rule_overrides=[weak]))
    assert report["errors"] == [_replace_text("audio.truehd", "official")] and report["applied"] == []
    res = evaluate(rec, merged["sony_bravia_8_ii"])
    assert res["verdict"] == "WONT_PLAY" and issue_of(res, "no_decodable_audio")["confidence"] == "official"

    wide = _override("limits.max_width", [100000, "inferred", "x", "owner_settings"])            # the official 3840 guard
    merged, report = _merge(tmp_path, _settings(rule_overrides=[wide]))
    assert report["errors"] == [_replace_text("limits.max_width", "official")]
    assert _player(merged, "sony_bravia_8_ii")["limits"]["max_width"]["value"] == 3840
    # a more specific key shadows the official rule, so it is a replacement too; every section is covered
    shadow = _override("audio.truehd@matroska", ["decode", "forum", "x", "owner_settings"])
    assert _merge(tmp_path, _settings(rule_overrides=[shadow]))[1]["errors"] == [_replace_text("audio.truehd@matroska", "official")]
    dv = _override("hdr_map.hdr10", ["hdr10", "none", 85, "reviewed", "x", "owner_settings"])
    assert _merge(tmp_path, _settings(rule_overrides=[dv]))[1]["errors"] == [_replace_text("hdr_map.hdr10", "official")]
    cont = _override("containers.matroska", ["risky", "inferred", "x", "owner_settings"])
    assert _merge(tmp_path, _settings(rule_overrides=[cont]))[1]["errors"] == [_replace_text("containers.matroska", "official")]

    deliberate = _override("audio.truehd", ["decode", "owner", "owner heard TrueHD", "owner_settings"], owner_statement=True)
    merged, report = _merge(tmp_path, _settings(rule_overrides=[deliberate]))
    assert report["errors"] == [] and report["applied"][0]["confidence"] == "owner"
    assert evaluate(rec, merged["sony_bravia_8_ii"])["verdict"] != "WONT_PLAY"


def test_an_override_cannot_weaken_an_owner_rule_and_weak_rules_stay_easy_to_replace(tmp_path):
    ext = {"vivobook_pro_16x": {"players": {"windows_player": {"store_extensions": {"hevc": True}}}}}
    weak = _override("video_codecs.hevc", ["risky", "forum", "x", "owner_settings"], device="vivobook_pro_16x", player="windows_player")
    merged, report = _merge(tmp_path, _settings(devices=ext, rule_overrides=[weak]))
    assert report["errors"] == [_replace_text("video_codecs.hevc", "owner")]
    assert _player(merged, "vivobook_pro_16x", "windows_player")["video_codecs"]["hevc"]["status"] == "ok"
    # the default limits are inferred, so a player without its own limit can be changed by a weak override
    tab = _override("limits.max_width", [8000, "inferred", "x", "owner_settings"], device="galaxy_tab_s9_ultra", player=None)
    tab["player"] = next(p["id"] for p in load_profiles()["galaxy_tab_s9_ultra"]["players"] if p["default"])
    merged, report = _merge(tmp_path, _settings(rule_overrides=[tab]))
    assert report["errors"] == [] and len(report["applied"]) == 1


def issue_of(res, code):
    return next(i for i in res["issues"] if i["code"] == code)


def test_a_huge_integer_is_an_error_and_never_a_crash(tmp_path):
    big = 10 ** 400
    ov = _override("limits.max_width", [big, "owner", "x", "owner_test"], owner_statement=True)
    merged, report = _merge(tmp_path, _settings(rule_overrides=[ov]))                  # must not raise OverflowError
    assert len(report["errors"]) == 1 and "rule_overrides[0]" in report["errors"][0] and "max_width" in report["errors"][0]
    assert report["applied"] == [] and _player(merged, "sony_bravia_8_ii")["limits"]["max_width"]["value"] == 3840
    errors = []
    assert dp._expand_limit("w", "max_hevc_level", [big, "inferred", "", "inference"], {}, errors) is None and len(errors) == 1
    errors = []
    assert dp._expand_limit("w", "max_fps", [big, "inferred", "", "inference"], {}, errors) is None and len(errors) == 1


def test_long_values_are_cut_in_error_texts():
    srcs = {"s": "http://x"}
    huge = "x" * 900_000
    cases = [
        dp.expand_rule("w", "audio", "truehd", ["silent", "forum", "n", huge], srcs),
        dp.expand_rule("w", "audio", "truehd", ["silent", huge, "n", "s"], srcs),
        dp.expand_rule("w", "audio", "truehd", [huge, "forum", "n", "s"], srcs),
        dp.expand_rule("w", "hdr_map", huge, ["sdr", "none", 70, "forum", "n", "s"], srcs),
        dp.expand_rule("w", "limits", huge, [1, "forum", "n", "s"], srcs),
        dp.expand_rule("w", "limits", "max_fps", [1, huge, "n", "s"], srcs),
        dp.expand_rule("w", "limits", "max_fps", [1, "forum", "n", huge], srcs),
        dp.expand_rule("w", huge, "max_fps", [1, "forum", "n", "s"], srcs)]
    for out, errors in cases:
        assert out is None and errors
        assert all(len(e) < 600 for e in errors), [len(e) for e in errors]
    assert any("..." in e for _, errors in cases for e in errors)


def test_a_name_with_control_characters_cannot_forge_a_second_error_line(tmp_path):
    evil = "x\nsettings.json: schema must be forged\r "
    obj = _settings(devices={evil: {"usb_filesystem": "nope", "volume": 1, "players": {evil: {"store_extensions": {evil: 1}}}}})
    loaded = st.load_settings(_write(tmp_path, obj))
    assert loaded["errors"] and all(e.isprintable() for e in loaded["errors"])
    merged, report = st.apply_settings(load_profiles(), loaded)
    assert report["errors"] and all(e.isprintable() and e.startswith("settings.json: ") for e in report["errors"])
    ov = _override("limits.max_fps", [1, "inferred", "", "owner_settings"], device=evil, player=evil)
    merged, report = _merge(tmp_path, _settings(rule_overrides=[ov]))
    assert report["errors"] and all(e.isprintable() for e in report["errors"])


def test_a_path_that_cannot_be_opened_for_any_reason_is_reported_not_raised(tmp_path):
    r = st.load_settings(tmp_path / "bad\x00name.json")
    assert r["loaded"] is False and len(r["errors"]) == 1 and "cannot read settings" in r["errors"][0] and r["errors"][0].isprintable()


# ---------------------------------------------------------------- 11. paths

ENV = ("VIDEOSUITE_SETTINGS", "LOCALAPPDATA", "XDG_DATA_HOME")


def _clean_env(monkeypatch):
    for name in ENV:
        monkeypatch.delenv(name, raising=False)


def test_the_settings_path_is_the_environment_override_when_set(tmp_path, monkeypatch):
    _clean_env(monkeypatch)
    monkeypatch.setenv("VIDEOSUITE_SETTINGS", str(tmp_path / "x.json"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "ignored"))
    assert st.settings_path() == tmp_path / "x.json"
    monkeypatch.setenv("VIDEOSUITE_SETTINGS", "")                               # empty counts as not set
    assert st.settings_path() == tmp_path / "ignored" / "VideoComparator" / "suite" / "settings.json"


def test_the_settings_directory_prefers_localappdata_then_xdg_then_home(tmp_path, monkeypatch):
    _clean_env(monkeypatch)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert st.settings_dir() == tmp_path / "VideoComparator" / "suite"
    assert st.settings_path() == tmp_path / "VideoComparator" / "suite" / "settings.json"
    _clean_env(monkeypatch)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    assert st.settings_path() == tmp_path / "VideoComparator" / "suite" / "settings.json"
    monkeypatch.setenv("LOCALAPPDATA", "")                                      # empty LOCALAPPDATA falls through to XDG
    assert st.settings_dir() == tmp_path / "VideoComparator" / "suite"
    _clean_env(monkeypatch)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    assert st.settings_path() == tmp_path / ".local" / "share" / "VideoComparator" / "suite" / "settings.json"


def test_the_settings_module_has_no_backslash_path_literal():
    source = (ROOT / "videosuite" / "settings.py").read_text(encoding="utf-8")
    assert "\\" not in source                                                   # no backslash at all: paths are built with pathlib


def test_the_autouse_fixture_points_the_settings_at_an_empty_place(tmp_path):
    assert st.settings_path() == tmp_path / "no_settings.json" and not st.settings_path().exists()
    assert st.load_settings()["loaded"] is False                                # no argument: the (isolated) default path


# ---------------------------------------------------------------- 12. profile loader additions and expand_rule

def _profile_with(tmp_path, edit, device="sony_bravia_8_ii", player=1):
    raw = json.loads((DEVICES / f"{device}.json").read_text(encoding="utf-8"))
    edit(raw["players"][player])
    p = tmp_path / f"{device}.json"
    p.write_text(json.dumps(raw), encoding="utf-8")
    return p


def test_the_bundled_profiles_declare_the_store_extensions_and_the_avr_audio_rules():
    profiles = load_profiles()
    win = get_player(profiles["vivobook_pro_16x"], "windows_player")
    assert win["store_extensions"] == {"hevc": "HEVC Video Extensions", "av1": "AV1 Video Extension"}
    kodi = get_player(profiles["sony_bravia_8_ii"], "kodi")
    assert set(kodi["audio_by_output"]) == {"avr"}
    assert (kodi["audio_by_output"]["avr"]["truehd"]["mode"], kodi["audio_by_output"]["avr"]["truehd"]["conf"],
            kodi["audio_by_output"]["avr"]["truehd"]["src"]) == ("passthrough", "forum", "kodi_forum_android_tv")
    assert (kodi["audio_by_output"]["avr"]["dts_hd"]["mode"], kodi["audio_by_output"]["avr"]["dts_hd"]["conf"]) == ("passthrough", "inferred")
    for p in profiles.values():
        for pl in p["players"]:
            assert isinstance(pl["store_extensions"], dict) and isinstance(pl["audio_by_output"], dict)
    assert get_player(profiles["vivobook_pro_16x"], "vlc")["store_extensions"] == {}
    assert get_player(profiles["galaxy_tab_s9_ultra"])["audio_by_output"] == {}


def test_loader_errors_for_store_extensions(tmp_path):
    def bad(value):
        return _profile_with(tmp_path, lambda pl: pl.__setitem__("store_extensions", value), "vivobook_pro_16x", 1)
    with pytest.raises(ProfileError, match=r"store_extensions\.bogus.*unknown codec"):
        load_profile(bad({"bogus": "x"}))
    with pytest.raises(ProfileError, match=r"store_extensions\.hevc must be a non-empty string"):
        load_profile(bad({"hevc": ""}))
    with pytest.raises(ProfileError, match=r"store_extensions\.hevc must be a non-empty string"):
        load_profile(bad({"hevc": 5}))
    with pytest.raises(ProfileError, match=r"store_extensions must be an object"):
        load_profile(bad(["hevc"]))


def test_loader_errors_for_audio_by_output(tmp_path):
    rule = ["passthrough", "forum", "n", "kodi_forum_android_tv"]

    def bad(value):
        return _profile_with(tmp_path, lambda pl: pl.__setitem__("audio_by_output", value))
    with pytest.raises(ProfileError, match=r"audio_by_output.*unknown output 'headphones'"):
        load_profile(bad({"headphones": {"truehd": rule}}))
    with pytest.raises(ProfileError, match=r"audio_by_output\.avr.*audio\.truehd.*mode 'shout'"):
        load_profile(bad({"avr": {"truehd": ["shout", "forum", "n", "kodi_forum_android_tv"]}}))
    with pytest.raises(ProfileError, match=r"audio_by_output\.avr.*unknown key 'truehdd'"):
        load_profile(bad({"avr": {"truehdd": rule}}))
    with pytest.raises(ProfileError, match=r"audio_by_output must be an object"):
        load_profile(bad([1]))
    with pytest.raises(ProfileError, match=r"audio_by_output\.avr must be an object"):
        load_profile(bad({"avr": [1]}))
    ok = load_profile(bad({"soundbar": {"dts@matroska": ["decode", "inferred", "n", "inference"]}}))        # container suffix allowed
    assert ok["players"][1]["audio_by_output"]["soundbar"]["dts@matroska"]["mode"] == "decode"


def test_expand_rule_checks_all_six_sections():
    srcs = {"s": "http://x"}
    good = {
        "video_codecs": ("hevc", ["ok", "reviewed", "n", "s"]),
        "containers": ("matroska", ["ok", "official", "n", "s"]),
        "hdr_map": ("dv_p8_1@matroska", ["dolby_vision", "none", 100, "forum", "n", "s"]),
        "audio": ("dts@mp4", ["silent", "official", "n", "s"]),
        "subtitles": ("subrip", ["supported", "forum", "n", "s"]),
        "limits": ("max_fps", [30, "forum", "n", "s"])}
    for section, (key, rule) in good.items():
        out, errors = dp.expand_rule("w", section, key, rule, srcs)
        assert errors == [] and out is not None, section
    assert dp.expand_rule("w", "limits", "max_fps", [30, "forum", "n", "s"], srcs)[0] == {"value": 30, "conf": "forum", "note": "n", "src": "s"}
    assert dp.expand_rule("w", "hdr_map", "dv_p8_1", good["hdr_map"][1], srcs)[0]["qoe"] == 100
    out, errors = dp.expand_rule("w", "hdr_map", "dv_p9", good["hdr_map"][1], srcs)
    assert out is None and errors == [f"w: unknown key 'dv_p9' in hdr_map (typo? known: {list(dp.HDR_KEYS)})"]
    out, errors = dp.expand_rule("w", "video_codecs", "hevc@mp4", good["video_codecs"][1], srcs)
    assert out is None and "cannot carry a container suffix" in errors[0]
    out, errors = dp.expand_rule("w", "audio", "truehd", ["bogus", "forum", "n", "s"], srcs)
    assert out is None and errors and "w: audio.truehd" in errors[0]
    out, errors = dp.expand_rule("w", "limits", "max_fps", [0, "forum", "n", "s"], srcs)
    assert out is None and errors == ["w: limits.max_fps: value must be a number above 0 (a whole number for max_fps)"]
    out, errors = dp.expand_rule("w", "weights", "video", [1], srcs)
    assert out is None and len(errors) == 1 and "weights" in errors[0]
    out, errors = dp.expand_rule("w", "audio", "truehd", ["silent", "forum", "n", "elsewhere"], srcs)
    assert out is None and "needs a src" in errors[0]


# ---------------------------------------------------------------- 13. behaviour overrides (Plan 4A C2)

_SELECTION_RULE = "behaviour.audio_track_selection"
_OWNER_DEFAULT = ["default", "owner", "the TV started silent on the TrueHD default track", "owner_test"]


def test_behaviour_is_an_override_section():
    assert "behaviour" in st.OVERRIDE_SECTIONS
    out, errors = dp.expand_rule("w", "behaviour", "audio_track_selection", ["default", "forum", "n", "s"], {"s": "http://x"})
    assert errors == [] and out == {"value": "default", "conf": "forum", "note": "n", "src": "s"}


def test_an_owner_behaviour_override_into_an_absent_section_applies_and_changes_the_result(tmp_path):
    rec = make_record(audio=[TRUEHD, ("ac3", 6, "", False, "none")])
    profiles = copy.deepcopy(load_profiles())
    _player(profiles, "sony_bravia_8_ii")["behaviour"].clear()
    assert _player(profiles, "sony_bravia_8_ii")["behaviour"] == {}
    loaded = st.load_settings(_write(tmp_path, _settings(rule_overrides=[
        _override(_SELECTION_RULE, _OWNER_DEFAULT, owner_statement=True)])))
    merged, report = st.apply_settings(profiles, loaded)
    assert report["errors"] == [] and [a["rule"] for a in report["applied"]] == [_SELECTION_RULE]
    rule = _player(merged, "sony_bravia_8_ii")["behaviour"]["audio_track_selection"]
    assert (rule["value"], rule["conf"], rule["src"]) == ("default", "owner", "owner_test")
    assert "default_audio_silent" in _codes(evaluate(rec, merged["sony_bravia_8_ii"]))
    assert "default_audio_silent" not in _codes(evaluate(rec, profiles["sony_bravia_8_ii"]))


def test_a_behaviour_override_works_on_a_player_without_the_key(tmp_path):
    profiles = load_profiles()
    for pl in profiles["sony_bravia_8_ii"]["players"]:
        del pl["behaviour"]                                            # a hand-built profile that never had the section
    loaded = st.load_settings(_write(tmp_path, _settings(rule_overrides=[
        _override(_SELECTION_RULE, ["default", "inferred", "n", "inference"])])))
    merged, report = st.apply_settings(profiles, loaded)
    assert report["errors"] == [] and _player(merged, "sony_bravia_8_ii")["behaviour"]["audio_track_selection"]["value"] == "default"


def test_behaviour_overrides_obey_the_evidence_rule(tmp_path):
    name = "settings.json"
    unchanged = copy.deepcopy(_player(load_profiles(), "sony_bravia_8_ii")["behaviour"])
    cases = [
        (["default", "official", "n", "owner_settings"], f"{name}: rule_overrides[0]: an override cannot claim official evidence", {}),
        (_OWNER_DEFAULT, f'{name}: rule_overrides[0]: confidence owner needs "owner_statement": true '
                         "(your own deliberate statement that you tested this)", {}),
        (["default", "owner", "n", "inference"], f"{name}: rule_overrides[0]: confidence owner needs src owner_test or owner_settings",
         {"owner_statement": True}),
        (["first", "inferred", "n", "inference"], "behaviour.audio_track_selection", {}),
        (["default", "unknown", "n", ""], "behaviour.audio_track_selection", {}),
        ("default", "behaviour.audio_track_selection", {}),
    ]
    for value, text, extra in cases:
        merged, report = _merge(tmp_path, _settings(rule_overrides=[_override(_SELECTION_RULE, value, **extra)]))
        assert len(report["errors"]) == 1 and text in report["errors"][0], (value, report["errors"])
        assert report["applied"] == [] and _player(merged, "sony_bravia_8_ii")["behaviour"] == unchanged
    _, report = _merge(tmp_path, _settings(rule_overrides=[_override("behaviour.track_choice", ["default", "inferred", "n", "inference"])]))
    assert len(report["errors"]) == 1 and "unknown key 'track_choice' in behaviour" in report["errors"][0]


def test_a_weaker_behaviour_override_cannot_replace_an_owner_behaviour_rule(tmp_path):
    first = _override(_SELECTION_RULE, _OWNER_DEFAULT, owner_statement=True)
    second = _override(_SELECTION_RULE, ["best", "forum", "n", "owner_settings"])
    merged, report = _merge(tmp_path, _settings(rule_overrides=[first, second]))
    assert len(report["errors"]) == 1 and "overrides an owner rule" in report["errors"][0]
    assert _player(merged, "sony_bravia_8_ii")["behaviour"]["audio_track_selection"]["value"] == "default"


# ---------------------------------------------------------------- 14. calibration marks and scoring-time conditions (Plan 4A C9, R5)

_OWNER_OPUS = ["silent", "owner", "kit test T08", "owner_test"]


def _kit_entry(when, value=None, rule="audio.opus", **extra):
    return _override(rule, value or _OWNER_OPUS, owner_statement=True, kit="k1", applied_at="2026-10-17T10:00:00+00:00",
                     when=when, **extra)


def _devices(audio=None, fs=None):
    entry = {}
    if audio:
        entry["audio_output"] = audio
    if fs:
        entry["usb_filesystem"] = fs
    return {"sony_bravia_8_ii": entry}


def test_kit_applied_at_and_when_are_accepted_and_returned(tmp_path):
    loaded = st.load_settings(_write(tmp_path, _settings(rule_overrides=[_kit_entry({"audio_output": "tv_speakers"})])))
    assert loaded["errors"] == []
    kept = loaded["data"]["rule_overrides"][0]
    assert kept["kit"] == "k1" and kept["applied_at"] == "2026-10-17T10:00:00+00:00"
    assert kept["when"] == {"audio_output": "tv_speakers"}
    plain = st.load_settings(_write(tmp_path, _settings(rule_overrides=[_override("audio.opus", ["decode", "inferred", "n", "inference"])]),
                                    "plain.json"))["data"]["rule_overrides"][0]
    assert plain["kit"] is None and plain["applied_at"] is None and plain["when"] is None


@pytest.mark.parametrize("extra,text", [
    ({"when": "tv_speakers"}, "when must be an object"),
    ({"when": {"audio_output": None}}, "when.audio_output"),
    ({"when": {"audio_output": "hifi"}}, "when.audio_output"),
    ({"when": {"usb_filesystem": "ext4"}}, "when.usb_filesystem"),
    ({"when": {"tv_software": "1.0"}}, "unknown condition"),
    ({"kit": ""}, "kit must be"),
    ({"kit": 5}, "kit must be"),
    ({"applied_at": 5}, "applied_at must be"),
])
def test_bad_calibration_marks_are_errors_and_the_entry_is_dropped(tmp_path, extra, text):
    entry = _override("audio.opus", _OWNER_OPUS, owner_statement=True, **extra)
    loaded = st.load_settings(_write(tmp_path, _settings(devices=_devices("tv_speakers"), rule_overrides=[entry])))
    assert loaded["data"]["rule_overrides"] == []
    assert any(text in e for e in loaded["errors"]), loaded["errors"]


def test_effective_conditions_come_from_the_settings_and_the_cli_fs_first(tmp_path):
    loaded = st.load_settings(_write(tmp_path, _settings(devices=_devices("avr", "exfat"))))
    cond = st.effective_conditions(loaded, load_profiles())
    assert cond["sony_bravia_8_ii"] == {"audio_output": "avr", "usb_filesystem": "exfat"}
    assert cond["vivobook_pro_16x"] == {"audio_output": None, "usb_filesystem": None}
    assert st.effective_conditions(loaded, load_profiles(), cli_fs="fat32")["sony_bravia_8_ii"]["usb_filesystem"] == "fat32"
    assert st.effective_conditions(loaded, load_profiles(), cli_fs="fat32")["vivobook_pro_16x"]["usb_filesystem"] == "fat32"


def _notices(report):
    """The inactive entries (B3 fix F5): listed in ``inactive``, never in ``errors``."""
    assert not [e for e in report["errors"] if "measured under other settings" in e]
    return [i["reason"] for i in report["inactive"] if "measured under other settings" in i["reason"]]


def _opus_applied(report):
    return [a for a in report["applied"] if a["rule"] == "audio.opus" and a["player"] == "builtin_usb"]


def test_an_entry_measured_under_other_settings_is_skipped_and_reported(tmp_path):
    base = _player(load_profiles(), "sony_bravia_8_ii")["audio"]["opus"]
    for audio, now in (("avr", "avr"), (None, "unknown")):
        merged, report = _merge(tmp_path, _settings(devices=_devices(audio), rule_overrides=[_kit_entry({"audio_output": "tv_speakers"})]))
        assert _opus_applied(report) == []
        assert _player(merged, "sony_bravia_8_ii")["audio"]["opus"] == base
        assert report["errors"] == []
        assert report["inactive"] == [{"rule": "audio.opus", "device": "sony_bravia_8_ii", "player": "builtin_usb",
                                       "reason": f"settings.json: rule_overrides[0]: audio.opus was measured under other "
                                                 f"settings (audio_output tv_speakers; now audio_output {now}); it is not used"}]
    merged, report = _merge(tmp_path, _settings(devices=_devices("tv_speakers"), rule_overrides=[_kit_entry({"audio_output": "tv_speakers"})]))
    assert report["errors"] == [] and len(_opus_applied(report)) == 1
    assert _player(merged, "sony_bravia_8_ii")["audio"]["opus"]["mode"] == "silent"


def test_a_saved_exfat_entry_is_inactive_when_the_cli_fs_says_fat32(tmp_path):
    entry = _kit_entry({"usb_filesystem": "exfat"})
    loaded = st.load_settings(_write(tmp_path, _settings(devices=_devices(fs="exfat"), rule_overrides=[entry])))
    merged, report = st.apply_settings(load_profiles(), loaded)
    assert _player(merged, "sony_bravia_8_ii")["audio"]["opus"]["mode"] == "silent" and report["errors"] == []
    merged, report = st.apply_settings(load_profiles(), loaded, cli_fs="fat32")
    assert _player(merged, "sony_bravia_8_ii")["audio"]["opus"]["mode"] != "silent" and len(_notices(report)) == 1
    assert report["errors"] == [] and "now usb_filesystem fat32" in report["inactive"][0]["reason"]
    fat = st.load_settings(_write(tmp_path, _settings(devices=_devices(fs="fat32"), rule_overrides=[entry]), "fat.json"))
    merged, _ = st.apply_settings(load_profiles(), fat, cli_fs="exfat")              # --fs wins over the saved file system
    assert _player(merged, "sony_bravia_8_ii")["audio"]["opus"]["mode"] == "silent"


def test_entries_with_different_when_coexist_and_the_matching_later_one_wins(tmp_path):
    tv = _kit_entry({"audio_output": "tv_speakers"}, ["silent", "owner", "tv", "owner_test"])
    avr = _kit_entry({"audio_output": "avr"}, ["decode", "owner", "avr", "owner_test"])
    later_tv = _kit_entry({"audio_output": "tv_speakers"}, ["decode", "owner", "tv later", "owner_test"])
    for audio, mode, note, unused in (("tv_speakers", "decode", "tv later", 1), ("avr", "decode", "avr", 2),
                                      ("soundbar", None, None, 3)):
        merged, report = _merge(tmp_path, _settings(devices=_devices(audio), rule_overrides=[tv, avr, later_tv]))
        rule = _player(merged, "sony_bravia_8_ii")["audio"]["opus"]
        if mode is None:
            assert rule["conf"] != "owner"
        else:
            assert (rule["mode"], rule["note"]) == (mode, note)
        assert len(_notices(report)) == unused and len(report["inactive"]) == unused and report["errors"] == []


def test_an_empty_when_always_applies(tmp_path):
    merged, report = _merge(tmp_path, _settings(rule_overrides=[_kit_entry({})]))
    assert report["errors"] == [] and _player(merged, "sony_bravia_8_ii")["audio"]["opus"]["mode"] == "silent"


def test_the_report_keys_and_inactive_entries_are_not_errors(tmp_path):
    _, report = _merge(tmp_path, _settings(devices=_devices("avr"), rule_overrides=[_kit_entry({"audio_output": "tv_speakers"})]))
    assert set(report) == {"path", "loaded", "errors", "applied", "inactive"}            # B3 fix F5: one additive key
    assert report["errors"] == []
    assert not [a for a in report["applied"] if a["source"] == "rule_overrides"]  # AVR audio-output rules may still apply
    (item,) = report["inactive"]
    assert set(item) == {"rule", "device", "player", "reason"}
    assert (item["rule"], item["device"], item["player"]) == ("audio.opus", "sony_bravia_8_ii", "builtin_usb")
    _, clean = _merge(tmp_path, _settings())
    assert clean["inactive"] == [] and set(clean) == set(report)


def test_entries_invalid_or_refused_for_other_reasons_stay_errors_next_to_an_inactive_one(tmp_path):
    inactive = _kit_entry({"audio_output": "tv_speakers"})
    official = _override("audio.ac3", ["decode", "official", "claimed", "owner_test"])
    bad_when = _kit_entry({"audio_output": "hifi"}, rule="audio.dts")
    no_player = _kit_entry({}, rule="audio.flac", player="nope")
    _, report = _merge(tmp_path, _settings(devices=_devices("avr"), rule_overrides=[inactive, official, bad_when, no_player]))
    assert [i["rule"] for i in report["inactive"]] == ["audio.opus"]
    assert len(report["errors"]) == 3
    assert any("cannot claim official evidence" in e for e in report["errors"])
    assert any("when.audio_output" in e for e in report["errors"])
    assert any("no such player" in e for e in report["errors"])
    assert not any("measured under other settings" in e for e in report["errors"])


_INVALID_OPUS = {
    "official evidence": (dict(value=["silent", "official", "claimed", "owner_test"]), "cannot claim official evidence"),
    "unknown mode": (dict(value=["not-a-valid-mode", "owner", "n", "owner_test"]), "not-a-valid-mode"),
    "owner without statement": (dict(value=["silent", "owner", "n", "owner_test"], owner_statement=False), "owner_statement"),
    "short value": (dict(value=["silent", "owner"]), "rule_overrides[0]"),
}


@pytest.mark.parametrize("case", sorted(_INVALID_OPUS))
def test_an_invalid_entry_is_an_error_even_when_its_conditions_do_not_match(tmp_path, case):
    """B3 fix round 3: validation comes first; only a VALID entry that is merely out of condition is inactive."""
    extra, text = _INVALID_OPUS[case]
    entry = dict(_kit_entry({"audio_output": "tv_speakers"}), **extra)
    _, matching = _merge(tmp_path, _settings(devices=_devices("tv_speakers"), rule_overrides=[entry]))
    assert matching["inactive"] == [] and matching["errors"] and any(text in e for e in matching["errors"]), matching
    _, other = _merge(tmp_path, _settings(devices=_devices("avr"), rule_overrides=[entry]))
    assert other["inactive"] == []                                      # never hidden behind "inactive"
    assert other["errors"] == matching["errors"]                       # exactly as with matching conditions
    assert not [a for a in other["applied"] if a["source"] == "rule_overrides"]


def test_a_valid_out_of_condition_entry_is_inactive_and_does_not_change_the_profiles(tmp_path):
    base = _player(load_profiles(), "sony_bravia_8_ii")["audio"]["opus"]
    merged, report = _merge(tmp_path, _settings(devices=_devices("avr"), rule_overrides=[_kit_entry({"audio_output": "tv_speakers"})]))
    assert report["errors"] == [] and len(report["inactive"]) == 1
    assert _player(merged, "sony_bravia_8_ii")["audio"]["opus"] == base
    assert "owner_settings" not in _player(merged, "sony_bravia_8_ii")["sources"]
