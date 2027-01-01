import json
from pathlib import Path

import pytest

from videosuite import device_profile as dp
from videosuite.device_profile import HDR_KEYS, ProfileError, get_player, load_profile, load_profiles, lookup_rule

DEVICES = Path(__file__).resolve().parents[2] / "videosuite" / "devices"
_SECTIONS = ("video_codecs", "containers", "hdr_map", "audio", "subtitles")


def _all_rules():
    """Every raw rule of every bundled profile: (file, player, section, key, rule list, sources)."""
    for f in sorted(DEVICES.glob("*.json")):
        raw = json.loads(f.read_text(encoding="utf-8"))
        for pl in raw["players"]:
            for section in _SECTIONS:
                for key, rule in pl[section].items():
                    yield f.name, pl["id"], section, key, rule, pl["sources"]


def test_profile_accepts_decode_objects(tmp_path):
    path = _write(tmp_path, lambda raw: raw["players"][0]["audio"].__setitem__(
        "eac3", ["decode_objects", "owner", "tested", "owner_test"]))
    profile = load_profile(path)
    assert get_player(profile)["audio"]["eac3"]["mode"] == "decode_objects"


def test_profile_rejects_decode_object_typo(tmp_path):
    _broken(tmp_path, lambda raw: raw["players"][0]["audio"].__setitem__(
        "eac3", ["decode_object", "owner", "tested", "owner_test"]), r"audio\.eac3.*decode_object")


def test_the_three_bundled_profiles_load_and_each_has_one_default_player():
    profiles = load_profiles()
    assert set(profiles) == {"sony_bravia_8_ii", "galaxy_tab_s9_ultra", "vivobook_pro_16x"}
    for p in profiles.values():
        assert sum(1 for pl in p["players"] if pl["default"]) == 1
        for pl in p["players"]:
            assert set(HDR_KEYS) <= set(pl["hdr_map"])
            assert pl["video_codecs"]["hevc"]["status"] in ("ok", "risky", "unsupported")
            for codec in ("vc1", "mpeg2video", "prores"):                       # explicit, so the message is intentional
                assert pl["video_codecs"][codec]["status"] == "risky"
    assert get_player(profiles["sony_bravia_8_ii"])["id"] == "builtin_usb"
    assert get_player(profiles["sony_bravia_8_ii"], "kodi")["id"] == "kodi"
    with pytest.raises(ProfileError, match="no player"):
        get_player(profiles["sony_bravia_8_ii"], "nope")


def test_the_sony_has_three_players_with_the_built_in_one_as_default():
    tv = load_profiles()["sony_bravia_8_ii"]
    assert [p["id"] for p in tv["players"]] == ["builtin_usb", "kodi", "just_player"]
    assert [p["id"] for p in tv["players"] if p["default"]] == ["builtin_usb"]
    jp = get_player(tv, "just_player")
    assert jp["label"] == "Just Player on the TV (ExoPlayer based)"
    assert jp["hdr_map"]["dv_p7_fel"]["risk"] == "hang" and jp["hdr_map"]["dv_p5"]["out"] == "dolby_vision"


def test_sony_builtin_rules_match_the_research():
    pl = get_player(load_profiles()["sony_bravia_8_ii"])
    assert (pl["video_codecs"]["av1"]["status"], pl["video_codecs"]["av1"]["conf"]) == ("risky", "reviewed")
    assert (pl["audio"]["truehd"]["mode"], pl["audio"]["truehd"]["conf"], pl["audio"]["truehd"]["src"]) == ("silent", "official", "sony_help_video")
    assert "00206008" in pl["audio"]["truehd"]["note"]
    assert (pl["audio"]["dts_hd"]["mode"], pl["audio"]["dts_hd"]["conf"]) == ("core_only", "forum")
    assert pl["audio"]["dts"]["mode"] == "decode"
    assert (pl["audio"]["mp3"]["mode"], pl["audio"]["mp3"]["conf"]) == ("unknown", "unknown")
    for key in ("dts@mp4", "dts_hd@mp4", "vorbis@mp4"):
        assert (pl["audio"][key]["mode"], pl["audio"][key]["conf"]) == ("silent", "official")
    mkv = pl["hdr_map"]["dv_p8_1@matroska"]
    assert (mkv["out"], mkv["qoe"], mkv["conf"]) == ("dolby_vision", 75, "inferred") and "MP4 is more reliable" in mkv["note"]
    assert pl["hdr_map"]["dv_p8_1"]["conf"] == "forum"
    assert pl["hdr_map"]["hdr10plus"]["out"] == "hdr10" and pl["hdr_map"]["dv_p7_fel"]["out"] == "hdr10"
    assert pl["subtitles"]["subrip"]["conf"] == "reviewed" and pl["subtitles"]["ass"]["conf"] == "reviewed"
    assert "FAT32" in pl["filesystem"]["note"] and pl["filesystem"]["fat32_max_bytes"] == 4294967295


def test_confidence_tags_follow_the_review_for_the_tablet_and_the_laptop():
    profiles = load_profiles()
    tab = get_player(profiles["galaxy_tab_s9_ultra"])
    for key in ("av1",):
        assert tab["video_codecs"][key]["conf"] == "inferred"
    for key in ("ac3", "eac3", "dts"):
        assert tab["audio"][key]["conf"] == "inferred"
    for key in ("dts_hd", "truehd"):
        assert (tab["audio"][key]["mode"], tab["audio"][key]["conf"]) == ("unknown", "unknown")
    assert tab["hdr_map"]["hdr10"]["conf"] == "forum" and tab["hdr_map"]["dv_p5"]["conf"] == "forum"
    for key in ("dv_p7_mel", "dv_p7_fel", "dv_p8_1"):
        assert tab["hdr_map"][key]["conf"] == "inferred"
    assert tab["subtitles"]["subrip"]["conf"] == "inferred" and tab["subtitles"]["ass"]["conf"] == "inferred"
    lap = get_player(profiles["vivobook_pro_16x"])
    assert all(r["conf"] == "inferred" for r in lap["audio"].values()) and all(r["conf"] == "inferred" for r in lap["containers"].values())
    assert lap["video_codecs"]["av1"]["conf"] == "inferred"
    for key in ("hdr10", "hdr10plus", "hlg", "dv_p7_mel", "dv_p7_fel", "dv_p8_1", "dv_p8_4", "dv_other"):
        assert (lap["hdr_map"][key]["out"], lap["hdr_map"][key]["conf"]) == ("tonemapped_sdr", "inferred")
    assert {lap["hdr_map"][k]["qoe"] for k in ("hdr10", "hdr10plus", "hlg")} == {dp.QOE_TONEMAPPED_HDR}
    assert {lap["hdr_map"][k]["qoe"] for k in ("dv_p7_mel", "dv_p7_fel", "dv_p8_4", "dv_other")} == {dp.QOE_TONEMAPPED_DV}
    assert lap["hdr_map"]["dv_p8_1"]["qoe"] == dp.QOE_TONEMAPPED_HDR        # R5: DV 8.1 on a non-DV display is priced as its HDR10 base layer
    assert lap["hdr_map"]["dv_p5"]["out"] == "wrong_colours"


def test_every_rule_with_real_evidence_names_a_source_that_exists():
    n = 0
    for fname, pid, section, key, rule, sources in _all_rules():
        conf, src = rule[-3], rule[-1]                 # every layout ends [..., confidence, note, src]
        if conf not in ("unknown", "inferred"):
            n += 1
            assert src in sources or (conf, src) == ("owner", "owner_test"), f"{fname} [{pid}] {section}.{key}: src {src!r} is not one of {sorted(sources)}"
        else:
            assert src in ("", "inference") or src in sources, f"{fname} [{pid}] {section}.{key}: bad src {src!r}"
    assert n > 50                                                 # a guard that the loop really looked at the rules
    for f in sorted(DEVICES.glob("*.json")):
        for pl in json.loads(f.read_text(encoding="utf-8"))["players"]:
            assert pl["sources"] and all(v.startswith("http") for v in pl["sources"].values())


def test_unknown_confidence_never_carries_a_definite_value_and_hdr_rules_are_never_unknown():
    for pl in (p for prof in load_profiles().values() for p in prof["players"]):
        for key, r in pl["hdr_map"].items():
            assert r["conf"] != "unknown", key
        for section in ("video_codecs", "containers"):
            assert all(r["status"] == "risky" for r in pl[section].values() if r["conf"] == "unknown")
        for section in ("audio", "subtitles"):
            assert all(r["mode"] == "unknown" for r in pl[section].values() if r["conf"] == "unknown")


def test_every_qoe_in_the_profiles_is_a_named_policy_constant():
    allowed = {dp.QOE_EXCELLENT, dp.QOE_VERY_GOOD, dp.QOE_GOOD, dp.QOE_DECENT, dp.QOE_FALLBACK, dp.QOE_PLAIN, dp.QOE_LIMITED,
               dp.QOE_TONEMAPPED_HDR, dp.QOE_TONEMAPPED_DV, dp.QOE_BROKEN}
    assert set(dp.QOE_VALUES) == allowed and len(allowed) == 10
    used = {rule[2] for _, _, section, _, rule, _ in _all_rules() if section == "hdr_map"}
    assert used <= allowed, sorted(used - allowed)
    assert dp.QOE_EXCELLENT > dp.QOE_VERY_GOOD > dp.QOE_GOOD > dp.QOE_DECENT > dp.QOE_FALLBACK > dp.QOE_PLAIN > dp.QOE_LIMITED
    assert dp.QOE_LIMITED > dp.QOE_TONEMAPPED_HDR > dp.QOE_TONEMAPPED_DV > dp.QOE_BROKEN


def test_container_conditional_lookup():
    pl = get_player(load_profiles()["sony_bravia_8_ii"])
    assert lookup_rule(pl["hdr_map"], "dv_p8_1", "matroska")[0] == "dv_p8_1@matroska"
    assert lookup_rule(pl["hdr_map"], "dv_p8_1", "mp4")[0] == "dv_p8_1"
    assert lookup_rule(pl["audio"], "dts", "mp4")[1]["mode"] == "silent" and lookup_rule(pl["audio"], "dts", "matroska")[1]["mode"] == "decode"
    assert lookup_rule(pl["audio"], "dts", None)[1]["mode"] == "decode" and lookup_rule(pl["audio"], "nope", "mp4") == ("nope", None)


# ---- the loader rejects malformed profiles, naming the file and the rule path ----

def _write(tmp_path, mutate, name="broken.json"):
    src = json.loads((DEVICES / "sony_bravia_8_ii.json").read_text(encoding="utf-8"))
    mutate(src)
    f = tmp_path / name
    f.write_text(json.dumps(src), encoding="utf-8")
    return f


def _broken(tmp_path, mutate, match):
    with pytest.raises(ProfileError, match=match) as e:
        load_profile(_write(tmp_path, mutate))
    assert "broken.json" in str(e.value)
    return str(e.value)


def test_bad_enum_names_the_file_and_the_rule(tmp_path):
    msg = _broken(tmp_path, lambda d: d["players"][0]["video_codecs"].__setitem__("hevc", ["fine", "official", "", "sony_help_video"]), "video_codecs.hevc")
    assert "builtin_usb" in msg and "status" in msg


def test_wrong_tuple_length_missing_hdr_key_and_two_defaults(tmp_path):
    _broken(tmp_path, lambda d: d["players"][0]["audio"].__setitem__("ac3", ["decode"]), "audio.ac3")
    _broken(tmp_path, lambda d: d["players"][0]["audio"].__setitem__("ac3", ["decode", "official", ""]), "audio.ac3")      # the old 3-item format
    _broken(tmp_path, lambda d: d["players"][0]["hdr_map"].pop("dv_p5"), "dv_p5")
    _broken(tmp_path, lambda d: d["players"][1].__setitem__("default", True), "exactly one default")
    _broken(tmp_path, lambda d: d["players"][0].__setitem__("default", False), "exactly one default")


def test_source_ids_are_mandatory_for_evidence_and_must_exist(tmp_path):
    _broken(tmp_path, lambda d: d["players"][0]["audio"].__setitem__("ac3", ["decode", "official", "", ""]), "audio.ac3.*needs a src")
    _broken(tmp_path, lambda d: d["players"][0]["audio"].__setitem__("ac3", ["decode", "reviewed", "", "no_such_source"]), "no_such_source")
    _broken(tmp_path, lambda d: d["players"][0]["audio"].__setitem__("ac3", ["decode", "forum", "", "inference"]), "needs a src")
    _broken(tmp_path, lambda d: d["players"][0]["audio"].__setitem__("ac3", ["decode", "official", "", "owner_test"]), "needs a src")
    _broken(tmp_path, lambda d: d["players"][0]["audio"].__setitem__("ac3", ["decode", "inferred", "", "no_such_source"]), "not a key of this player's sources")
    _broken(tmp_path, lambda d: d["players"][0].pop("sources"), "sources must be an object")
    _broken(tmp_path, lambda d: d["players"][0]["sources"].__setitem__("x", ""), "sources must be an object")
    for ok_src in ("", "inference", "owner_test"):                                 # inferred rules may carry these
        load_profile(_write(tmp_path, lambda d, s=ok_src: d["players"][0]["audio"].__setitem__("ac3", ["decode", "inferred", "", s]), "ok.json"))
    load_profile(_write(tmp_path, lambda d: d["players"][0]["audio"].__setitem__("ac3", ["decode", "owner", "tested", "owner_test"]), "owner.json"))


def test_unknown_confidence_cannot_carry_a_definite_value(tmp_path):
    _broken(tmp_path, lambda d: d["players"][0]["audio"].__setitem__("ac3", ["decode", "unknown", "", ""]), "unknown.*only carry")
    _broken(tmp_path, lambda d: d["players"][0]["video_codecs"].__setitem__("hevc", ["ok", "unknown", "", ""]), "unknown.*only carry")
    _broken(tmp_path, lambda d: d["players"][0]["subtitles"].__setitem__("subrip", ["supported", "unknown", "", ""]), "unknown.*only carry")
    _broken(tmp_path, lambda d: d["players"][0]["hdr_map"].__setitem__("hdr10", ["hdr10", "none", 85, "unknown", "", ""]), "HDR rule cannot have confidence 'unknown'")
    load_profile(_write(tmp_path, lambda d: d["players"][0]["video_codecs"].__setitem__("hevc", ["risky", "unknown", "", ""]), "risky.json"))
    load_profile(_write(tmp_path, lambda d: d["players"][0]["audio"].__setitem__("ac3", ["unknown", "unknown", "", ""]), "unk.json"))


def test_rule_keys_are_whitelisted_per_section(tmp_path):
    rule = ["decode", "inferred", "", "inference"]
    _broken(tmp_path, lambda d: d["players"][0]["audio"].__setitem__("dtss", rule), r"audio\.dtss.*unknown key")
    _broken(tmp_path, lambda d: d["players"][0]["containers"].__setitem__("matroska ", ["ok", "inferred", "", ""]), "containers.matroska ")
    _broken(tmp_path, lambda d: d["players"][0]["subtitles"].__setitem__("hdmv_pgs", ["unknown", "unknown", "", ""]), "subtitles.hdmv_pgs")
    _broken(tmp_path, lambda d: d["players"][0]["video_codecs"].__setitem__("h265", ["ok", "inferred", "", ""]), "video_codecs.h265")
    _broken(tmp_path, lambda d: d["players"][0]["hdr_map"].__setitem__("dv_p7_fell", ["hdr10", "none", 60, "inferred", "", ""]), "dv_p7_fell")
    _broken(tmp_path, lambda d: d["players"][0]["audio"].__setitem__("dts@mkv", rule), "unknown container")
    _broken(tmp_path, lambda d: d["players"][0]["subtitles"].__setitem__("subrip@mp4", ["supported", "inferred", "", ""]), "container suffix")
    _broken(tmp_path, lambda d: d["players"][0]["video_codecs"].__setitem__("hevc@mp4", ["ok", "inferred", "", ""]), "container suffix")
    _broken(tmp_path, lambda d: d["players"][0].__setitem__("audi0", {}), "audi0")
    load_profile(_write(tmp_path, lambda d: d["players"][0]["audio"].__setitem__("alac", rule), "alac.json"))


def test_structure_errors_are_profile_errors_not_tracebacks(tmp_path):
    _broken(tmp_path, lambda d: d["players"][1].__setitem__("id", "builtin_usb"), "duplicate player id")
    _broken(tmp_path, lambda d: d["players"][0].pop("id"), "no id")
    _broken(tmp_path, lambda d: d["players"][0].__setitem__("id", 7), "no id")
    _broken(tmp_path, lambda d: d["display"].__setitem__("peak_nits", [1400]), "peak_nits")
    _broken(tmp_path, lambda d: d["display"].__setitem__("peak_nits", [1800, 1400]), "ascending")
    _broken(tmp_path, lambda d: d["display"].__setitem__("peak_nits", ["a", "b"]), "peak_nits")
    _broken(tmp_path, lambda d: d.__setitem__("display", [1]), "display must be an object")
    _broken(tmp_path, lambda d: d.__setitem__("players", []), "non-empty")
    _broken(tmp_path, lambda d: d.__setitem__("players", "x"), "non-empty")
    _broken(tmp_path, lambda d: d["players"].append("oops"), "must be an object")
    _broken(tmp_path, lambda d: d["players"][0]["video_codecs"].__setitem__("hevc", [["x"], "official", "", "sony_help_video"]), "video_codecs.hevc")
    _broken(tmp_path, lambda d: d["players"][0]["video_codecs"].__setitem__("hevc", "ok"), "video_codecs.hevc")
    _broken(tmp_path, lambda d: d["players"][0]["audio"].__setitem__("ac3", ["decode", "official", 5, "sony_help_video"]), "note must be a string")
    _broken(tmp_path, lambda d: d["players"][0]["hdr_map"].__setitem__("hdr10", ["hdr10", "none", True, "official", "", "sony_help_video"]), "qoe")
    _broken(tmp_path, lambda d: d["players"][0]["hdr_map"].__setitem__("hdr10", ["hdr10", "none", 150, "official", "", "sony_help_video"]), "qoe")
    _broken(tmp_path, lambda d: d["players"][0]["hdr_map"].__setitem__("hdr10", ["hdr10", "bad", 85, "official", "", "sony_help_video"]), "risk")
    _broken(tmp_path, lambda d: d["players"][0].__setitem__("filesystem", {"fat32_max_bytes": "4 GB"}), "fat32_max_bytes")
    _broken(tmp_path, lambda d: d["players"][0].__setitem__("weights", {"video": 1}), "weights")
    _broken(tmp_path, lambda d: d.pop("label"), "missing key label")
    _broken(tmp_path, lambda d: d.__setitem__("id", ""), "id must be")
    (tmp_path / "list.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ProfileError, match="list.json.*JSON object"):
        load_profile(tmp_path / "list.json")
    (tmp_path / "bytes.json").write_bytes(b"\xff\xfe\x00")
    with pytest.raises(ProfileError, match="bytes.json"):
        load_profile(tmp_path / "bytes.json")


def test_two_files_with_the_same_profile_id_are_an_error(tmp_path):
    src = (DEVICES / "sony_bravia_8_ii.json").read_text(encoding="utf-8")
    (tmp_path / "a.json").write_text(src, encoding="utf-8")
    (tmp_path / "b.json").write_text(src, encoding="utf-8")
    with pytest.raises(ProfileError, match="already defined"):
        load_profiles(tmp_path)


def test_invalid_json_and_bad_confidence(tmp_path):
    f = tmp_path / "x.json"
    f.write_text("{not json", encoding="utf-8")
    with pytest.raises(ProfileError, match="x.json"):
        load_profile(f)
    _broken(tmp_path, lambda d: d["players"][0]["audio"].__setitem__("ac3", ["decode", "sure", "", ""]), "confidence")
    _broken(tmp_path, lambda d: d["players"][0]["audio"].__setitem__("ac3", ["decode", ["x"], "", ""]), "confidence")


def test_a_broken_profile_in_the_folder_is_an_error_not_skipped(tmp_path):
    (tmp_path / "broken.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ProfileError):
        load_profiles(tmp_path)


def test_every_official_rule_says_why_it_is_official():
    for fname, pid, section, key, rule, sources in _all_rules():
        if rule[-3] == "official":
            assert rule[-2].strip(), f"{fname} [{pid}] {section}.{key}: an official rule needs a note"


def test_players_load_in_a_stable_order_and_carry_their_sources():
    profiles = load_profiles()
    assert list(profiles) == sorted(profiles)
    for p in profiles.values():
        for pl in p["players"]:
            assert pl["sources"] and set(pl["sources"]) >= {r["src"] for sec in _SECTIONS for r in pl[sec].values() if r["conf"] not in ("unknown", "inferred", "owner")}


def test_dv81_on_a_display_without_dolby_vision_is_priced_as_hdr10_and_rules_version_is_3():
    for p in load_profiles().values():
        assert p["rules_version"] == 3
        if "dolby_vision" in p["display"]["hdr"]:
            continue
        for pl in p["players"]:
            a, b = pl["hdr_map"]["dv_p8_1"], pl["hdr_map"]["hdr10"]
            assert (a["out"], a["qoe"]) == (b["out"], b["qoe"]), (p["id"], pl["id"])


# ---- limits (C4) ----

_SONY_LIMITS = {
    "max_width": [3840, "official", "Sony lists video up to 3840x2160 (help guide)", "sony_help_video"],
    "max_height": [2160, "official", "Sony lists video up to 3840x2160 (help guide)", "sony_help_video"],
    "max_fps": [60, "official", "Sony lists HEVC, H.264 and VP9 up to 4K@60 (help guide)", "sony_help_video"],
    "max_hevc_level": [153, "inferred", "Sony's format table is reported to list HEVC up to Level 5.1 (product-fit review, not re-checked)", "inference"],
    "max_subtitle_tracks": [38, "owner", "a file with 38 subtitle tracks opened at once and listed them all (owner test 2026-12-26)", "owner_test"]}


def test_limits_are_optional_and_the_sony_default_player_declares_them():
    profiles = load_profiles()
    assert dp.LIMIT_KEYS == ("max_width", "max_height", "max_fps", "max_hevc_level", "max_subtitle_tracks")
    assert "limits" not in dp._FIELDS                                           # optional: never mandatory for a player
    for prof in profiles.values():
        for pl in prof["players"]:
            assert isinstance(pl["limits"], dict)
    tv = get_player(profiles["sony_bravia_8_ii"])
    assert {k: [r["value"], r["conf"], r["note"], r["src"]] for k, r in tv["limits"].items()} == _SONY_LIMITS
    assert get_player(profiles["sony_bravia_8_ii"], "kodi")["limits"] == {}
    assert get_player(profiles["galaxy_tab_s9_ultra"])["limits"] == {}


def test_a_profile_without_limits_loads_with_an_empty_dict(tmp_path):
    p = load_profile(_write(tmp_path, lambda d: [pl.pop("limits", None) for pl in d["players"]]))
    assert all(pl["limits"] == {} for pl in p["players"])


def test_limit_loader_errors_name_the_rule_path(tmp_path):
    def setl(key, rule):
        return lambda d: d["players"][0]["limits"].__setitem__(key, rule)
    _broken(tmp_path, setl("max_wdth", [1, "inferred", "", "inference"]), r"limits\.max_wdth.*unknown key")
    _broken(tmp_path, setl("max_fps", [0, "inferred", "", "inference"]), r"limits\.max_fps.*value must be a number above 0")
    _broken(tmp_path, setl("max_fps", [True, "inferred", "", "inference"]), r"limits\.max_fps.*value must be a number above 0")
    _broken(tmp_path, setl("max_width", [3840.5, "inferred", "", "inference"]), r"limits\.max_width.*whole number")
    _broken(tmp_path, setl("max_fps", [60, "unknown", "", ""]), r"limits\.max_fps.*cannot have confidence 'unknown'")
    _broken(tmp_path, setl("max_fps", [60, "official", "", "inference"]), r"limits\.max_fps.*needs a src")
    _broken(tmp_path, setl("max_fps", [60, "official", "x"]), r"limits\.max_fps.*list of 4 items")
    _broken(tmp_path, lambda d: d["players"][0].__setitem__("limits", [1]), "limits")
    load_profile(_write(tmp_path, setl("max_fps", [59.94, "inferred", "", "inference"]), "ok.json"))
    load_profile(_write(tmp_path, setl("max_fps", [60, "owner", "tested", "owner_test"]), "owner.json"))


def test_expand_limit_returns_none_and_the_exact_error_texts():
    w = "sony_bravia_8_ii.json: limits.max_fps"
    srcs = {"sony_help_video": "http://x"}

    def run(key, rule):
        errors = []
        return dp._expand_limit(f"sony_bravia_8_ii.json: limits.{key}", key, rule, srcs, errors), errors
    assert run("max_fps", [60, "official", "n", "sony_help_video"]) == ({"value": 60, "conf": "official", "note": "n", "src": "sony_help_video"}, [])
    assert run("max_fps", [59.94, "inferred", "n", "inference"])[0]["value"] == 59.94
    assert run("max_fps", [60, "official", "n"]) == (None, [f"{w} must be a list of 4 items [value, conf, note, src]"])
    assert run("max_fps", "x")[1] == [f"{w} must be a list of 4 items [value, conf, note, src]"]
    v, e = run("max_bogus", [1, "inferred", "", "inference"])
    assert v is None and e == [f"sony_bravia_8_ii.json: limits.max_bogus: unknown key 'max_bogus' in limits (typo? known: {list(dp.LIMIT_KEYS)})"]
    for key, bad in (("max_fps", 0), ("max_fps", -1), ("max_fps", True), ("max_fps", "60"), ("max_width", 3840.5), ("max_width", False)):
        v, e = run(key, [bad, "inferred", "", "inference"])
        assert v is None and e == [f"sony_bravia_8_ii.json: limits.{key}: value must be a number above 0 (a whole number for {key})"], (key, bad)
    assert run("max_fps", [60, "unknown", "", ""]) == (None, [f"{w}: a limit cannot have confidence 'unknown'"])
    v, e = run("max_fps", [60, "sure", "", ""])
    assert v is None and e == [f"{w}: confidence 'sure' is not one of {list(dp.CONFIDENCE)}"]
    v, e = run("max_fps", [60, "official", "", "inference"])
    assert v is None and e == [f"{w}: confidence 'official' needs a src that is a key of this player's sources {sorted(srcs)}"]
    assert run("max_fps", [60, "owner", "", "owner_test"])[0] is not None
    assert run("max_fps", [60, "inferred", "", "inference"])[0] is not None


def test_expand_limit_rejects_non_finite_numbers_with_the_same_error_style():
    for key in ("max_fps", "max_width", "max_height", "max_hevc_level", "max_subtitle_tracks"):
        for bad in (float("inf"), float("-inf"), float("nan")):
            errors = []
            v = dp._expand_limit(f"x.json: limits.{key}", key, [bad, "inferred", "", "inference"], {}, errors)
            assert v is None and errors == [f"x.json: limits.{key}: value must be a number above 0 (a whole number for {key})"], (key, bad)
    loaded = json.loads('[Infinity, "inferred", "", "inference"]')                      # what a hand-edited JSON file can hold
    errors = []
    assert dp._expand_limit("x.json: limits.max_fps", "max_fps", loaded, {}, errors) is None and len(errors) == 1


# ---- behaviour (Plan 4A C2) ----

def test_behaviour_section_tables():
    assert dp._FIELDS["behaviour"] == ("value", "conf", "note", "src")
    assert dp._BASE_KEYS["behaviour"] == ("audio_track_selection",)
    assert dp._VALUE_FIELD["behaviour"] == "value"
    assert dp._ENUMS[("behaviour", "value")] == {"best", "default"}
    assert dp._UNKNOWN_CONF_VALUES["behaviour"] == ()


def test_bravia_players_explicitly_assume_best_audio_until_tested():
    tv = load_profiles()["sony_bravia_8_ii"]
    for player in tv["players"]:
        assert player["behaviour"] == {"audio_track_selection": {
            "value": "best", "conf": "inferred",
            "note": "assumed: the player plays the best decodable track (untested)",
            "src": "inference"}}


def test_behaviour_is_optional_and_absent_means_an_empty_section(tmp_path):
    for prof in load_profiles().values():
        for pl in prof["players"]:
            assert isinstance(pl["behaviour"], dict)
    p = load_profile(_write(tmp_path, lambda d: [pl.pop("behaviour", None) for pl in d["players"]]))
    assert all(pl["behaviour"] == {} for pl in p["players"])


def test_a_behaviour_rule_loads(tmp_path):
    p = load_profile(_write(tmp_path, lambda d: d["players"][0].__setitem__(
        "behaviour", {"audio_track_selection": ["default", "owner", "tested", "owner_test"]})))
    assert get_player(p)["behaviour"] == {"audio_track_selection": {"value": "default", "conf": "owner", "note": "tested", "src": "owner_test"}}
    p = load_profile(_write(tmp_path, lambda d: d["players"][1].__setitem__(
        "behaviour", {"audio_track_selection": ["best", "inferred", "assumed", "inference"]}), "ok.json"))
    assert get_player(p, "kodi")["behaviour"]["audio_track_selection"]["value"] == "best"


def test_malformed_behaviour_is_rejected_with_the_rule_path(tmp_path):
    def setb(value):
        return lambda d: d["players"][0].__setitem__("behaviour", value)
    _broken(tmp_path, setb({"audio_track_choice": ["best", "inferred", "", "inference"]}), r"behaviour\.audio_track_choice.*unknown key")
    _broken(tmp_path, setb({"audio_track_selection": ["first", "inferred", "", "inference"]}), r"behaviour\.audio_track_selection.*value 'first'")
    _broken(tmp_path, setb({"audio_track_selection": ["best", "unknown", "", ""]}), r"behaviour\.audio_track_selection.*confidence 'unknown'")
    _broken(tmp_path, setb({"audio_track_selection": "best"}), r"behaviour\.audio_track_selection must be a list of 4 items")
    _broken(tmp_path, setb({"audio_track_selection": ["best", "official", "", "inference"]}), r"behaviour\.audio_track_selection.*needs a src")
    _broken(tmp_path, setb({"audio_track_selection@mp4": ["best", "inferred", "", "inference"]}), r"behaviour.*container suffix")
    _broken(tmp_path, setb(["best"]), r"builtin_usb.*behaviour must be an object")
