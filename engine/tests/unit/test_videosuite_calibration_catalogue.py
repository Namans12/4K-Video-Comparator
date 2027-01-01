import copy
import json

import pytest

from videosuite import device_profile as dp
from videosuite.calibration.adapter import QOE_ALLOWLIST, outcome_to_rule
from videosuite.calibration.catalogue import (
    CATALOGUE_SCHEMA, CatalogueError, effective_rule, load_catalogue, predict,
    validate_catalogue,
)


@pytest.fixture
def profiles():
    return dp.load_profiles()


def catalogue(rule="audio.eac3"):
    return {"schema": CATALOGUE_SCHEMA, "version": 1, "device": "sony_bravia_8_ii",
            "tests": [{"id": "T01", "title": "Sound", "class": "decisive",
                       "players": ["builtin_usb"], "rule": rule,
                       "source": {"kind": "excerpt", "selector": "eac3_atmos"},
                       "instruction": "Play the file.", "question": "Do you hear sound?",
                       "outcomes": [{"id": "bed_only", "text": "Sound", "value": "decode"},
                                    {"id": "error", "text": "Error", "value": None}],
                       "conditions": ["audio_output"]}]}


def test_load_and_validate_round_trip(tmp_path, profiles):
    path = tmp_path / "catalogue.json"
    path.write_text(json.dumps(catalogue()), encoding="utf-8")
    loaded = load_catalogue(path)
    assert validate_catalogue(loaded, profiles) == []
    assert loaded["tests"][0]["outcomes"][-2:] == [
        {"id": "unsure", "text": "Not sure", "value": None},
        {"id": "skipped", "text": "Skip", "value": None}]


@pytest.mark.parametrize("change,match", [
    (lambda c: c["tests"].append(copy.deepcopy(c["tests"][0])), "duplicate"),
    (lambda c: c["tests"][0].update(players=["typo"]), "player"),
    (lambda c: c["tests"][0].update(rule="audio.eac33"), "key"),
    (lambda c: c["tests"][0].pop("rule"), "rule"),
    (lambda c: c["tests"][0]["outcomes"][0].update(id="unsure"), "reserved"),
    (lambda c: c["tests"][0]["outcomes"][0].update(id="skipped"), "reserved"),
    (lambda c: c["tests"][0]["outcomes"].append(
        {"id": "same", "text": "Same", "value": "decode"}), "observable"),
    (lambda c: c.update(version=True), "version"),
    (lambda c: c["tests"][0].update(conditions=["typo"]), "conditions"),
    (lambda c: c["tests"][0].update(source={"kind": "invented"}), "recipe"),
])
def test_invalid_catalogues(change, match, profiles):
    cat = catalogue()
    change(cat)
    assert any(match in error for error in validate_catalogue(cat, profiles))


def test_load_errors_are_catalogue_errors(tmp_path):
    path = tmp_path / "bad.json"
    for content in ("{", "[]", json.dumps({"schema": "bad"})):
        path.write_text(content, encoding="utf-8")
        with pytest.raises(CatalogueError):
            load_catalogue(path)
    with pytest.raises(CatalogueError):
        load_catalogue(tmp_path / "missing.json")


def hdr_value(qoe="KEEP", out="dolby_vision"):
    return {"out": out, "risk": "none", "qoe": qoe}


def test_rule_key_tables_and_container_fallback(profiles):
    cat = catalogue("hdr_map.dv_p8_1@mp4")
    cat["tests"][0]["outcomes"] = [{"id": "dv", "text": "Dolby Vision", "value": hdr_value()}]
    assert validate_catalogue(cat, profiles) == []
    profile = profiles["sony_bravia_8_ii"]
    player = dp.get_player(profile, "builtin_usb")
    assert "dv_p8_1@mp4" not in player["hdr_map"]
    assert effective_rule(profile, "builtin_usb", "hdr_map.dv_p8_1@mp4") == player["hdr_map"]["dv_p8_1"]
    player["hdr_map"]["dv_p8_1@mp4"] = dict(player["hdr_map"]["dv_p8_1"], qoe=60)
    assert effective_rule(profile, "builtin_usb", "hdr_map.dv_p8_1@mp4")["qoe"] == 60


@pytest.mark.parametrize("rule", ["audio.eac3@typo", "subtitles.subrip@mp4", "limits.typo"])
def test_invalid_rule_keys(rule, profiles):
    assert validate_catalogue(catalogue(rule), profiles)


def test_hdr_duplicates_match_out_only_and_qoe_allowlist(profiles):
    cat = catalogue("hdr_map.dv_p8_1")
    outcomes = [{"id": "dv", "text": "DV", "value": hdr_value()},
                {"id": "other", "text": "Other", "value": hdr_value("QOE_GOOD")}]
    cat["tests"][0]["outcomes"] = outcomes
    assert any("observable" in e for e in validate_catalogue(cat, profiles))
    outcomes.pop()
    outcomes[0]["value"]["qoe"] = "QOE_TYPO"
    assert any("qoe" in e for e in validate_catalogue(cat, profiles))


def test_t06_placeholder_is_only_for_profile_seven(profiles):
    cat = catalogue("hdr_map.dv_p7_{el}")
    test = cat["tests"][0]
    test.update(id="T06", outcomes=[{"id": "dv", "text": "DV", "value": hdr_value()}])
    assert validate_catalogue(cat, profiles) == []
    test["id"] = "T01"
    assert validate_catalogue(cat, profiles)


@pytest.mark.parametrize("qoe,expected", [("KEEP", dp.QOE_EXCELLENT), ("QOE_GOOD", dp.QOE_GOOD)])
def test_hdr_adapter_preserves_or_resolves_qoe(qoe, expected):
    current = {"qoe": 75}
    result = outcome_to_rule("hdr_map", "dv_p8_1@mp4", current, hdr_value(qoe),
                             conf="owner", note="Observed", src="owner_test")
    expanded, errors = dp.expand_rule("test", "hdr_map", "dv_p8_1@mp4", result, {})
    assert errors == []
    assert expanded["qoe"] == expected
    assert current == {"qoe": 75}


@pytest.mark.parametrize("value,current", [(hdr_value("QOE_TYPO"), {"qoe": 75}),
                                          (hdr_value(), None), (None, {"qoe": 75})])
def test_adapter_rejects_unusable_values(value, current):
    with pytest.raises(ValueError):
        outcome_to_rule("hdr_map", "dv_p8_1", current, value,
                        conf="owner", note="Observed", src="owner_test")


@pytest.mark.parametrize("section,key,value", [("audio", "eac3", "decode_objects"),
    ("behaviour", "audio_track_selection", "default"), ("video_codecs", "av1", "ok"),
    ("containers", "mp4", "ok"), ("subtitles", "subrip", "supported"),
    ("limits", "max_subtitle_tracks", 38)])
def test_scalar_adapter_rules_expand(section, key, value):
    compact = outcome_to_rule(section, key, None, value, conf="owner", note="Test", src="owner_test")
    assert dp.expand_rule("test", section, key, compact, {})[1] == []


def test_qoe_allowlist_contains_only_named_quality_constants():
    assert isinstance(QOE_ALLOWLIST, tuple)
    assert "QOE_VALUES" not in QOE_ALLOWLIST
    assert set(QOE_ALLOWLIST) == {name for name in vars(dp) if name.startswith("QOE_")
                                 and isinstance(getattr(dp, name), (int, float))}


def test_predictions_use_effective_values_and_evidence(profiles):
    test = catalogue()["tests"][0]
    player = dp.get_player(profiles["sony_bravia_8_ii"], "builtin_usb")
    player["audio"]["eac3"] = {"mode": "decode", "conf": "owner"}
    assert predict(test, profiles, "builtin_usb") == {
        "outcome": "bed_only", "text": "Sound", "evidence": "owner"}
    test.update(rule="hdr_map.dv_p8_1@mp4", outcomes=[{"id": "dv", "text": "DV", "value": hdr_value()}])
    player["hdr_map"]["dv_p8_1"] = {"out": "dolby_vision", "qoe": 75, "conf": "forum"}
    assert predict(test, profiles, "builtin_usb") == {"outcome": "dv", "text": "DV", "evidence": "forum"}


@pytest.mark.parametrize("value", ["unexpected", None, {}, [], 42])
def test_unknown_values_do_not_raise(value, profiles):
    test = catalogue()["tests"][0]
    player = dp.get_player(profiles["sony_bravia_8_ii"], "builtin_usb")
    player["audio"]["eac3"] = {"mode": value, "conf": "inferred"}
    result = predict(test, profiles, "builtin_usb")
    assert result == {"outcome": None, "text": "unknown", "evidence": "inferred"}


def test_absent_rules_and_unknown_players_predict_unknown(profiles):
    test = catalogue("behaviour.audio_track_selection")["tests"][0]
    dp.get_player(profiles["sony_bravia_8_ii"], "builtin_usb")["behaviour"].clear()
    assert predict(test, profiles, "builtin_usb") == {"outcome": None, "text": "unknown", "evidence": "unknown"}
    assert predict(test, profiles, "missing")["outcome"] is None
    assert effective_rule(profiles["sony_bravia_8_ii"], "missing", "audio.eac3") is None


def test_catalogue_file_cannot_supply_fixed_outcomes(tmp_path):
    cat = catalogue()
    cat["tests"][0]["outcomes"].append({"id": "unsure", "text": "Not sure", "value": None})
    path = tmp_path / "catalogue.json"
    path.write_text(json.dumps(cat), encoding="utf-8")
    with pytest.raises(CatalogueError, match="reserved"):
        load_catalogue(path)


def test_informational_manual_test_can_have_no_rule_and_multiple_nulls(profiles):
    cat = catalogue()
    test = cat["tests"][0]
    test.update({"class": "informational", "source": {"kind": "manual"}, "conditions": []})
    test.pop("rule")
    test["outcomes"] = [{"id": "ok", "text": "Started", "value": None},
                        {"id": "error", "text": "Error", "value": None}]
    before = copy.deepcopy(cat)
    assert validate_catalogue(cat, profiles) == []
    assert predict(test, profiles, "builtin_usb")["outcome"] is None
    assert cat == before


@pytest.mark.parametrize("field,value", [("id", []), ("players", [{}]),
    ("conditions", [[]]), ("source", {"kind": []}), ("outcomes", [None]),
    ("outcomes", [{"id": [], "text": "Bad", "value": {}}])])
def test_malformed_catalogue_values_return_errors(field, value, profiles):
    cat = catalogue()
    cat["tests"][0][field] = value
    assert validate_catalogue(cat, profiles)


def test_prediction_is_unknown_for_ambiguous_or_unresolved_outcomes(profiles):
    test = catalogue()["tests"][0]
    player = dp.get_player(profiles["sony_bravia_8_ii"], "builtin_usb")
    player["audio"]["eac3"] = {"mode": "decode", "conf": "owner"}
    test["outcomes"].append({"id": "ambiguous", "text": "Other", "value": "decode"})
    assert predict(test, profiles, "builtin_usb")["outcome"] is None
    test["rule"] = "hdr_map.dv_p7_{el}"
    assert predict(test, profiles, "builtin_usb")["outcome"] is None


def test_prediction_respects_explicit_device_and_scalar_value_fields(profiles):
    test = catalogue("limits.max_subtitle_tracks")["tests"][0]
    test.update(device="galaxy_tab_s9_ultra", players=["test_player"],
                outcomes=[{"id": "limit", "text": "38", "value": 38}])
    profile = profiles[test["device"]]
    profile["players"].append({"id": "test_player", "limits": {
        "max_subtitle_tracks": {"value": 38, "conf": "owner"}}})
    assert predict(test, profiles, "test_player") == {"outcome": "limit", "text": "38", "evidence": "owner"}


def test_bundled_catalogue_is_complete_and_valid(profiles):
    cat = load_catalogue()
    assert validate_catalogue(cat, profiles) == []
    assert cat["version"] == 1 and cat["device"] == "sony_bravia_8_ii"
    assert [t["id"] for t in cat["tests"]] == [f"T{i:02}" for i in range(1, 17)]
    expected_rules = ["audio.eac3", "behaviour.audio_track_selection", "audio.truehd",
        "hdr_map.dv_p8_1@matroska", "hdr_map.dv_p8_1@mp4", "hdr_map.dv_p7_{el}",
        "video_codecs.av1", "audio.opus", "audio.pcm", "audio.dts_hd",
        "subtitles.hdmv_pgs_subtitle", "subtitles.subrip", "subtitles.mov_text",
        "limits.max_subtitle_tracks", "hdr_map.hdr10plus", None]
    for test, rule in zip(cat["tests"], expected_rules):
        assert test.get("rule") == rule
        assert test["players"] == ["builtin_usb", "kodi", "just_player"]
        assert test["class"] == ("informational" if test["id"] in ("T14", "T15", "T16") else "decisive")
        assert "prediction" not in test
        for field in ("instruction", "question"):
            assert 0 < len(test[field].strip()) <= 240
        assert [o["id"] for o in test["outcomes"]][-2:] == ["unsure", "skipped"]
        if test["class"] == "decisive":
            targets = ("hdr_map.dv_p7_mel", "hdr_map.dv_p7_fel") if test["id"] == "T06" else (rule,)
            for player in test["players"]:
                for target in targets:
                    current = effective_rule(profiles[cat["device"]], player, target)
                    assert current is not None
                    section, key = target.split(".")
                    for outcome in test["outcomes"]:
                        if outcome["value"] is not None:
                            outcome_to_rule(section, key, current, outcome["value"],
                                            conf="owner", note="Observed", src="owner_test")


def test_bundled_catalogue_sources_and_conditions():
    tests = {t["id"]: t for t in load_catalogue()["tests"]}
    excerpts = {"T01", "T02", "T06", "T10", "T11", "T15"}
    for tid, test in tests.items():
        assert test["source"]["kind"] == ("excerpt" if tid in excerpts else "manual" if tid == "T16" else "invented")
        assert test["conditions"] == (["audio_output"] if tid in ("T01", "T02", "T03", "T08", "T09", "T10") else ["usb_filesystem"] if tid == "T16" else [])
    assert tests["T01"]["source"]["selector"] == {"audio_codec": "eac3", "atmos": True, "default": True}
    assert tests["T02"]["source"]["selector"] == {"default_audio_codec": "truehd", "compatibility_audio": True}
    assert tests["T06"]["source"]["selector"] == {"dv_profile": 7, "verify_el": True}
    assert tests["T15"]["source"]["selector"] == {"hdr10plus": True, "verified": True}
    assert tests["T16"]["manual"] is True
    assert all(o["value"] is None for tid in ("T15", "T16") for o in tests[tid]["outcomes"])


def test_bundled_atmos_and_default_track_outcomes():
    tests = load_catalogue()["tests"]
    assert {o["id"]: o["value"] for o in tests[0]["outcomes"]} == {
        "objects_rendered": "decode_objects", "bed_only": "decode", "silent": "silent",
        "error": None, "unsure": None, "skipped": None}
    assert {o["id"]: o["value"] for o in tests[1]["outcomes"]} == {
        "silent_then_switch_works": "default", "silent_and_switch_fails": None,
        "sound_default_ok": None, "error": None, "unsure": None, "skipped": None}
    assert "note" in tests[1]["instruction"].lower() and "track" in tests[1]["instruction"].lower()
    for test in tests[3:6]:
        values = {o["id"]: o["value"] for o in test["outcomes"]}
        assert values["dv_active"] == hdr_value()
        assert values["hdr10_only"] == hdr_value("QOE_FALLBACK", "hdr10")
        assert values["wrong_colours"] == hdr_value("QOE_BROKEN", "wrong_colours")


def test_bundled_predictions_follow_effective_values_and_evidence(profiles):
    tests = {t["id"]: t for t in load_catalogue()["tests"]}
    expected = {"T01": ("bed_only", "official"), "T02": (None, "inferred"),
                "T03": ("silent", "official"), "T04": ("dv_active", "inferred"),
                "T05": ("dv_active", "forum"), "T06": (None, "unknown"),
                "T07": ("risky", "reviewed"), "T13": ("external_only", "official")}
    for tid, (outcome, evidence) in expected.items():
        result = predict(tests[tid], profiles, "builtin_usb")
        assert (result["outcome"], result["evidence"]) == (outcome, evidence)
    player = dp.get_player(profiles["sony_bravia_8_ii"], "builtin_usb")
    player["audio"]["eac3"].update(mode="decode_objects", conf="owner")
    assert predict(tests["T01"], profiles, "builtin_usb")["outcome"] == "objects_rendered"
    assert predict(tests["T01"], profiles, "builtin_usb")["evidence"] == "owner"


@pytest.mark.parametrize("level,key", [("envelope", "extra"), ("test", "extra"),
                                      ("test", "device"), ("outcome", "extra")])
def test_unknown_catalogue_keys_are_rejected(level, key, profiles):
    cat = catalogue()
    target = {"envelope": cat, "test": cat["tests"][0],
              "outcome": cat["tests"][0]["outcomes"][0]}[level]
    target[key] = "sony_bravia_8_ii"
    errors = validate_catalogue(cat, profiles)
    assert any(f"unknown {level} keys" in error and key in error and "allowed:" in error
               for error in errors)


def test_decisive_manual_source_is_rejected(profiles):
    cat = catalogue()
    cat["tests"][0]["source"] = {"kind": "manual"}
    assert any("decisive test cannot use a manual source" in error
               for error in validate_catalogue(cat, profiles))


def test_decisive_test_requires_non_null_outcome(profiles):
    cat = catalogue()
    for outcome in cat["tests"][0]["outcomes"]:
        outcome["value"] = None
    assert any("decisive test requires a non-null outcome value" in error
               for error in validate_catalogue(cat, profiles))


@pytest.mark.parametrize("qoe", QOE_ALLOWLIST)
def test_dolby_vision_banner_cannot_set_named_quality(qoe, profiles):
    cat = catalogue("hdr_map.dv_p8_1")
    cat["tests"][0]["outcomes"] = [
        {"id": "dv", "text": "Dolby Vision", "value": hdr_value(qoe)}]
    assert any("dolby_vision outcome must use qoe KEEP" in error
               for error in validate_catalogue(cat, profiles))


@pytest.mark.parametrize("malformation", ["no_text", "no_id", "non_dict_outcome",
    "outcomes_int", "outcomes_dict", "outcomes_string", "outcomes_none", "non_dict_test"])
def test_malformed_prediction_returns_unknown(malformation, profiles):
    test = catalogue()["tests"][0]
    if malformation == "no_text":
        test["outcomes"][0].pop("text")
    elif malformation == "no_id":
        test["outcomes"][0].pop("id")
    elif malformation == "non_dict_outcome":
        test["outcomes"].append(None)
    elif malformation == "non_dict_test":
        test = None
    else:
        test["outcomes"] = {"outcomes_int": 42, "outcomes_dict": {},
                            "outcomes_string": "bad", "outcomes_none": None}[malformation]
    result = predict(test, profiles, "builtin_usb")
    assert result["outcome"] is None
    assert result["evidence"] == "unknown"
    assert isinstance(result["text"], str) and 0 < len(result["text"]) <= 80


def test_deep_json_load_error_names_file(tmp_path):
    path = tmp_path / "deep.json"
    path.write_text("[" * 10000 + "0" + "]" * 10000, encoding="utf-8")
    with pytest.raises(CatalogueError, match="deep.json"):
        load_catalogue(path)


def test_missing_catalogue_error_names_file(tmp_path):
    with pytest.raises(CatalogueError, match="missing.json"):
        load_catalogue(tmp_path / "missing.json")


@pytest.mark.parametrize("error_type", [dp.ProfileError, RecursionError, OSError, ValueError])
def test_profile_loading_errors_are_catalogue_errors(tmp_path, monkeypatch, error_type):
    path = tmp_path / "profiles-bad.json"
    path.write_text(json.dumps(catalogue()), encoding="utf-8")

    def fail():
        raise error_type("bad profiles")

    monkeypatch.setattr(dp, "load_profiles", fail)
    with pytest.raises(CatalogueError, match="profiles-bad.json"):
        load_catalogue(path)


def test_all_bundled_dolby_vision_banner_outcomes_keep_quality():
    tests = {test["id"]: test for test in load_catalogue()["tests"]}
    for tid in ("T04", "T05", "T06"):
        confirming = [outcome["value"] for outcome in tests[tid]["outcomes"]
                      if isinstance(outcome["value"], dict)
                      and outcome["value"].get("out") == "dolby_vision"]
        assert confirming, tid
        assert all(value["qoe"] == "KEEP" for value in confirming), tid


# ---------------------------------------------------------------- B2 ruling: a confirmed hdr_map out keeps qoe AND risk

def _hdr10_only():
    return next(o["value"] for o in {t["id"]: t for t in load_catalogue()["tests"]}["T06"]["outcomes"] if o["id"] == "hdr10_only")


def test_t06_seen_playing_on_builtin_replaces_does_not_open(profiles):
    current = effective_rule(profiles["sony_bravia_8_ii"], "builtin_usb", "hdr_map.dv_p7_fel")
    assert (current["out"], current["risk"], current["qoe"]) == ("hdr10", "wont_open", 10)
    compact = outcome_to_rule("hdr_map", "dv_p7_fel", current, _hdr10_only(), conf="owner", note="Observed", src="owner_test")
    assert compact[:3] == ["hdr10", "none", 75]
    dv = outcome_to_rule("hdr_map", "dv_p7_fel", current, {"out": "dolby_vision", "risk": "none", "qoe": "KEEP"}, conf="owner", note="Observed", src="owner_test")
    assert dv[:3] == ["dolby_vision", "none", 100]


def test_just_player_fel_confirm_keeps_its_hang_risk(profiles):
    current = effective_rule(profiles["sony_bravia_8_ii"], "just_player", "hdr_map.dv_p7_fel")
    assert (current["out"], current["risk"], current["qoe"]) == ("hdr10", "hang", 60)
    compact = outcome_to_rule("hdr_map", "dv_p7_fel", current, _hdr10_only(), conf="owner", note="Observed", src="owner_test")
    assert compact[:3] == ["hdr10", "hang", 60]


def test_a_changed_hdr_out_uses_the_named_qoe_and_the_outcome_risk():
    current = {"out": "dolby_vision", "risk": "hang", "qoe": 100}
    compact = outcome_to_rule("hdr_map", "dv_p8_1", current, {"out": "wrong_colours", "risk": "none", "qoe": "QOE_BROKEN"},
                              conf="owner", note="Observed", src="owner_test")
    assert compact[:3] == ["wrong_colours", "none", dp.QOE_BROKEN]


def test_dolby_vision_seen_on_the_tv_gets_full_marks_in_any_container():
    """Owner decision 2026-12-23: 75 was a doubt about MKV, not a worse picture; the owner's TV settled it."""
    def confirmed(key, current):
        return outcome_to_rule("hdr_map", key, current, hdr_value(), conf="owner", note="n", src="owner_test")[:3]
    marked_down = {"out": "dolby_vision", "risk": "none", "qoe": 75}
    for key in ("dv_p8_1", "dv_p8_1@mp4", "dv_p8_1@matroska"):
        assert confirmed(key, marked_down) == ["dolby_vision", "none", 100]
    # an earlier answer "HDR only" that is corrected later must not leave its lower number behind
    assert confirmed("dv_p8_1", {"out": "hdr10", "risk": "hang", "qoe": 60}) == ["dolby_vision", "none", 100]
    # a risk stays, and so do the numbers of every other profile
    assert confirmed("dv_p8_1", {"out": "dolby_vision", "risk": "hang", "qoe": 75}) == ["dolby_vision", "hang", 75]
    assert confirmed("dv_p7_mel", {"out": "dolby_vision", "risk": "none", "qoe": 90}) == ["dolby_vision", "none", 90]
    with pytest.raises(ValueError):
        outcome_to_rule("hdr_map", "dv_p8_1", None, hdr_value(), conf="owner", note="n", src="owner_test")
