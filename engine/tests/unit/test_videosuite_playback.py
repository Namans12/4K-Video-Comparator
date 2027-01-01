from copy import deepcopy

import pytest

from videosuite import playback
from videosuite.device_profile import get_player, load_profiles
from videosuite.playback import audio_key, evaluate, hdr_key, normalise_language
from vs_helpers import make_record

P = load_profiles()
TV, TAB, LAP = P["sony_bravia_8_ii"], P["galaxy_tab_s9_ultra"], P["vivobook_pro_16x"]
KODI, SAMSUNG_VIDEO, WIN = get_player(TV, "kodi"), get_player(TAB, "samsung_video"), get_player(LAP, "windows_player")
FEL = dict(profile=7, sub_profile="7 FEL", el_type="FEL", base_layer="hdr10", el_present=True)
P84 = dict(profile=8, sub_profile="8.4", el_type="none", base_layer="hlg", el_present=False)
P81 = dict(profile=8, sub_profile="8.1", el_type="none", base_layer="hdr10", el_present=False)
P5 = dict(profile=5, sub_profile="5", el_type="none", base_layer=None, el_present=False)
TRUEHD = ("truehd", 8, "Dolby TrueHD + Dolby Atmos", True, "atmos")
DDP = ("eac3", 6, "Dolby Digital Plus + Dolby Atmos", False, "atmos")
DTS_HD_MA = ("dts", 8, "DTS-HD MA", True, "none")
DTS_CORE = ("dts", 6, "DTS", False, "none")


def _object_audio_profile(mode, key="eac3"):
    profile = deepcopy(TV)
    player = get_player(profile)
    player["weights"] = {"video": 0, "audio": 1, "subtitles": 0, "container": 0}
    player["audio"][key] = {"mode": mode, "conf": "owner", "note": "tested", "src": "owner_test"}
    return profile


def test_decode_objects_adds_exactly_the_bonus():
    record = make_record(audio=[DDP])
    bed = evaluate(record, _object_audio_profile("decode"))
    objects = evaluate(record, _object_audio_profile("decode_objects"))
    assert objects["score"] == bed["score"] + 10.0
    assert playback.ATMOS_OBJECTS_BONUS == 10.0
    assert isinstance(playback.ATMOS_OBJECTS_BONUS, float)
    assert bed["score"] == 80.0


def test_decode_objects_labels_objects_and_decode_labels_the_bed():
    record = make_record(audio=[DDP])
    assert evaluate(record, _object_audio_profile("decode_objects"))["effective_audio"] == "EAC3 6ch (Atmos objects)"
    assert evaluate(record, _object_audio_profile("decode"))["effective_audio"] == "EAC3 6ch (Atmos bed only)"


@pytest.mark.parametrize("object_audio", ["none", "unknown", "dts:x"])
def test_decode_objects_non_atmos_is_identical_to_decode(object_audio):
    record = make_record(audio=[("eac3", 6, "", False, object_audio)])
    assert evaluate(record, _object_audio_profile("decode_objects")) == evaluate(record, _object_audio_profile("decode"))


def test_decode_objects_caps_the_audio_part_at_100():
    record = make_record(audio=[TRUEHD])
    bed = evaluate(record, _object_audio_profile("decode", "truehd"))
    objects = evaluate(record, _object_audio_profile("decode_objects", "truehd"))
    assert bed["score"] == objects["score"] == 100.0
    assert objects["effective_audio"] == "TRUEHD 8ch (Atmos objects)"
    assert objects["score_range"][1] <= 100.0


def test_decode_objects_keeps_the_lossless_bonus_below_the_cap():
    record = make_record(audio=[("truehd", 2, "Dolby TrueHD + Dolby Atmos", True, "atmos")])
    bed = evaluate(record, _object_audio_profile("decode", "truehd"))
    objects = evaluate(record, _object_audio_profile("decode_objects", "truehd"))
    assert bed["score"] == 80.0 and objects["score"] == 90.0
    assert "lossless_not_used" not in codes(objects)


def test_decode_objects_ranks_as_full_decode_and_prefers_lossless():
    # Lossless is preferred before channel count, even when it is the later track.
    record = make_record(audio=[DDP, ("truehd", 2, "Dolby TrueHD + Dolby Atmos", True, "atmos")])
    objects = evaluate(record, _object_audio_profile("decode_objects", "truehd"))
    assert objects["effective_audio"] == "TRUEHD 2ch (Atmos objects)"
    assert objects["score"] == 90.0
    assert "lossless_not_used" not in codes(objects)


@pytest.mark.parametrize("other_mode, warns", [("decode", False), ("decode_objects", False), ("silent", True)])
def test_decode_objects_other_lossless_track_preserves_the_existing_warning(other_mode, warns):
    record = make_record(audio=[DDP, (*TRUEHD, "fre")])
    profile = _object_audio_profile("decode_objects")
    get_player(profile)["audio"]["truehd"] = {"mode": other_mode, "conf": "owner", "note": "tested", "src": "owner_test"}
    result = evaluate(record, profile)
    assert result["effective_audio"] == "EAC3 6ch (Atmos objects)"
    assert ("lossless_not_used" in codes(result)) is warns


def codes(res):
    return {i["code"] for i in res["issues"]}


def issue(res, code):
    return next(i for i in res["issues"] if i["code"] == code)


def test_hdr_key_mapping():
    assert hdr_key(make_record(dv=P81)) == "dv_p8_1"
    assert hdr_key(make_record(dv=P5)) == "dv_p5"
    assert hdr_key(make_record(dv=FEL)) == "dv_p7_fel"
    assert hdr_key(make_record(dv=dict(FEL, sub_profile="7 MEL", el_type="MEL"))) == "dv_p7_mel"
    assert hdr_key(make_record(dv=dict(FEL, el_type="unknown"))) == "dv_p7_fel"          # unknown layer: assume the worse
    assert hdr_key(make_record(dv=dict(profile=8, sub_profile="8.4", base_layer="hlg", el_type="none"))) == "dv_p8_4"
    assert hdr_key(make_record(dv=dict(profile=8, sub_profile="8.2", base_layer="sdr", el_type="none"))) == "dv_other"
    assert hdr_key(make_record(formats=["hdr10", "hdr10plus"])) == "hdr10plus"
    assert hdr_key(make_record(formats=["hlg"])) == "hlg"
    assert hdr_key(make_record(formats=[])) == "sdr"


def test_audio_key():
    assert audio_key({"codec": "dts", "profile": "DTS-HD MA"}) == "dts_hd"
    assert audio_key({"codec": "dts", "profile": "DTS"}) == "dts"
    assert audio_key({"codec": "pcm_s24le", "profile": ""}) == "pcm"
    assert audio_key({"codec": "eac3", "profile": ""}) == "eac3"


def test_language_names_and_codes_are_normalised():
    assert {normalise_language(x) for x in ("en", "eng", "English", "EN-us", "en_GB")} == {"eng"}
    assert {normalise_language(x) for x in ("fr", "fre", "fra", "French")} == {"fre"}
    assert normalise_language("de") == normalise_language("ger") == normalise_language("deu") == "ger"
    assert normalise_language("zh") == normalise_language("chi") == normalise_language("zho") == "chi"
    assert [normalise_language(x) for x in ("", None, "und", "mul")] == ["", "", "", ""]
    assert normalise_language("xx") == "xx"


# ---- the six worked examples of the spec ----

@pytest.mark.parametrize("layer", ["FEL", "MEL"])
def test_example1_dv_p7_does_not_open_on_the_tv(layer):
    r = evaluate(make_record(dv=dict(FEL, el_type=layer, sub_profile="7 " + layer), audio=[TRUEHD, DDP]), TV)          # owner test, 2026-12-27
    assert r["verdict"] == "WONT_PLAY" and issue(r, "hdr_wont_open")["severity"] == "veto" and issue(r, "hdr_wont_open")["confidence"] == "owner"
    assert r["effective_hdr"] == "nothing: the file does not open" and "hdr_downgrade" not in codes(r)
    assert evaluate(make_record(dv=FEL, audio=[TRUEHD, DDP]), TV, KODI)["verdict"] == "PLAYS_WELL"
    assert any("dovi_tool" in h for h in r["hints"])


def test_example2_truehd_only_is_wont_play_on_the_builtin_player_but_only_risky_in_kodi():
    rec = make_record(dv=P81, audio=[TRUEHD])
    tv = evaluate(rec, TV)
    assert tv["verdict"] == "WONT_PLAY" and "no_decodable_audio" in codes(tv)
    assert issue(tv, "no_decodable_audio")["severity"] == "veto" and issue(tv, "no_decodable_audio")["confidence"] == "official"
    assert evaluate(rec, TV, KODI)["verdict"] == "RISKY"
    assert "audio_unverified" in codes(evaluate(rec, TV, KODI))


def test_example3_dts_hd_ma_alone_plays_on_the_tv_as_its_core_only_in_mkv_but_not_in_mp4():
    r = evaluate(make_record(audio=[DTS_HD_MA]), TV)
    assert r["verdict"] == "PLAYS_DEGRADED" and r["effective_audio"] == "DTS 6ch (core only)"
    assert r["verdict"] != "WONT_PLAY"
    both = evaluate(make_record(audio=[DTS_HD_MA, DTS_CORE]), TV)
    assert both["effective_audio"] == "DTS 6ch" and both["verdict"] == "PLAYS_WELL"        # the plain core track decodes fully
    mp4 = evaluate(make_record(container="mp4", audio=[DTS_HD_MA]), TV)
    assert mp4["verdict"] == "WONT_PLAY"                                                    # Sony's MP4 audio list has no DTS at all


def test_example4_av1():
    rec = make_record(codec="av1", dv=None, formats=["hdr10"])
    assert evaluate(rec, TV)["verdict"] == "RISKY"
    assert evaluate(rec, TAB)["verdict"] in ("PLAYS_WELL", "PLAYS_DEGRADED") and evaluate(rec, TAB)["verdict"] != "RISKY"
    lap = evaluate(rec, LAP)
    assert "video_codec_note" in codes(lap) and lap["verdict"] != "RISKY"


def test_example5_dv_p5_on_the_tablet_is_degraded_with_a_hint():
    r = evaluate(make_record(dv=P5, formats=[]), TAB)
    assert r["verdict"] == "PLAYS_DEGRADED" and r["effective_hdr"] == "wrong colours"
    assert any("no lossless conversion" in h for h in r["hints"])
    p7 = evaluate(make_record(dv=FEL), TAB)
    assert any("dovi_tool" in h for h in p7["hints"])


def test_example6_big_file_and_fat32():
    rec = make_record(dv=P81, size_bytes=70_000_000_000)
    assert evaluate(rec, TV, usb_filesystem="fat32")["verdict"] == "WONT_PLAY"
    unknown_fs = evaluate(rec, TV)
    assert unknown_fs["verdict"] != "WONT_PLAY" and issue(unknown_fs, "fat32_limit")["severity"] == "info"
    assert "fat32_limit" not in codes(evaluate(rec, TV, usb_filesystem="exfat"))
    assert evaluate(rec, TV, usb_filesystem="exfat")["verdict"] != "WONT_PLAY"
    assert "fat32_limit" not in codes(evaluate(rec, TAB))                          # tablet plays from local storage
    small = evaluate(make_record(dv=P81, size_bytes=3_000_000_000), TV, usb_filesystem="fat32")
    assert small["verdict"] != "WONT_PLAY"


def test_unknown_usb_drive_message_names_the_real_control_not_a_command_switch():
    # QA round 3, N11: the Dashboard shows this message verbatim; the owner has a USB file system choice, not a command line.
    msg = issue(evaluate(make_record(dv=P81, size_bytes=70_000_000_000), TV), "fat32_limit")["message"]
    assert "--" not in msg and "pass " not in msg
    assert "USB file system" in msg and "Playback conditions" in msg and "exFAT or NTFS" in msg


def test_example7_hdr10plus_is_neither_bonus_nor_penalty_on_the_tv():
    a = evaluate(make_record(formats=["hdr10"]), TV)
    b = evaluate(make_record(formats=["hdr10", "hdr10plus"]), TV)
    assert a["score"] == b["score"]


def test_example8_no_audio_track_and_the_dv_p81_mkv_evidence():
    r = evaluate(make_record(audio=[]), TV)
    assert r["verdict"] == "PLAYS_DEGRADED" and "no_audio_tracks" in codes(r) and r["effective_audio"] is None
    assert r["score"] < evaluate(make_record(), TV)["score"]                                 # a silent film scores lower
    mkv = evaluate(make_record(dv=P81), TV)
    assert mkv["evidence"] == "inferred" and mkv["score_range"][1] - mkv["score_range"][0] > 0
    mp4 = evaluate(make_record(dv=P81, container="mp4", subtitles=["subrip"]), TV)
    assert mp4["evidence"] == "forum" and mp4["effective_hdr"] == "Dolby Vision"


# ---- evidence and uncertainty ----

def test_evidence_is_the_weakest_rule_used_and_a_certain_path_has_a_point_range():
    certain = evaluate(make_record(formats=["hdr10"], subtitles=["subrip"]), TV)
    assert certain["evidence"] == "reviewed"                                                  # the embedded SRT rule is reviewed
    assert certain["score_range"] == [certain["score"], certain["score"]] and "unverified_path" not in codes(certain)
    plain = evaluate(make_record(formats=["hdr10"]), TV)
    assert plain["evidence"] == "official" and plain["score_range"] == [plain["score"], plain["score"]]


def test_forum_and_inferred_paths_widen_the_range_and_name_the_weakest_rule_but_do_not_change_the_verdict():
    r = evaluate(make_record(dv=P5, formats=[]), TV)                      # TV: p5 plays as DV (forum)
    assert r["verdict"] == "PLAYS_WELL" and r["evidence"] == "forum"
    lo, hi = r["score_range"]
    assert lo == r["score"] - 15 and hi == min(100.0, r["score"] + 15)
    note = issue(r, "unverified_path")
    assert note["severity"] == "info" and "hdr_map.dv_p5" in note["message"] and "forum" in note["message"]
    mkv = evaluate(make_record(dv=P81), TV)
    assert mkv["verdict"] == "PLAYS_WELL" and mkv["score_range"] == [mkv["score"] - 15, min(100.0, mkv["score"] + 15)]      # inferred MKV rule: still no RISKY


def test_unknown_dolby_vision_state_on_hevc_is_a_risk_not_a_silent_hdr10():
    rec = make_record(formats=["hdr10"])
    rec["hdr"]["dolby_vision"]["status"] = "unknown"
    r = evaluate(rec, TV)
    assert r["verdict"] == "RISKY" and issue(r, "dv_unverified")["severity"] == "risk"
    h264 = make_record(codec="h264", formats=["hdr10"])
    h264["hdr"]["dolby_vision"]["status"] = "unknown"
    assert "dv_unverified" not in codes(evaluate(h264, TV))                                   # only HEVC can carry Dolby Vision here


def test_failed_probe_record_is_risky_not_an_exception():
    rec = make_record(codec=None, container=None, audio=[])
    rec["source"]["probe_coverage"] = "failed"
    r = evaluate(rec, TV)
    assert r["verdict"] == "RISKY" and "no_probe" in codes(r) and r["evidence"] == "unknown"


def test_unknown_and_unlisted_codecs_are_risky_on_purpose():
    assert evaluate(make_record(codec="prores"), TV)["verdict"] == "RISKY"
    msg = issue(evaluate(make_record(codec="vc1"), TV), "video_codecs_risky")["message"]
    assert "vc1" in msg and "not covered" in msg                                              # an explicit rule, not "unlisted"
    odd = evaluate(make_record(codec="wmv3"), TV)
    assert odd["verdict"] == "RISKY" and "video_codecs_unlisted" in codes(odd)
    assert evaluate(make_record(audio=[("wma", 2, "", False, "none")]), TAB)["verdict"] == "RISKY"


def test_scores_stay_in_range_for_every_device_and_player():
    for prof in P.values():
        for pl in prof["players"]:
            for rec in (make_record(), make_record(dv=FEL, audio=[TRUEHD]), make_record(codec="av1", audio=[]),
                        make_record(dv=P5, audio=[DTS_HD_MA, DTS_CORE], subtitles=["hdmv_pgs_subtitle"])):
                r = evaluate(rec, prof, pl)
                assert 0 <= r["score"] <= 100 and r["score_range"][0] <= r["score"] <= r["score_range"][1]
                assert r["evidence"] in ("official", "owner", "reviewed", "forum", "inferred", "unknown")


# ---- container-conditional rules ----

def test_container_conditional_rules_are_looked_up_before_the_plain_key():
    mkv = evaluate(make_record(dv=P81), TV)
    mp4 = evaluate(make_record(dv=P81, container="mp4"), TV)
    assert issue(mkv, "unverified_path")["rule"] == "hdr_map.dv_p8_1@matroska"
    assert mp4["score"] > mkv["score"] and mp4["evidence"] == "forum"
    assert evaluate(make_record(container="mp4", audio=[("vorbis", 2, "", False, "none")]), TV)["verdict"] == "WONT_PLAY"
    assert evaluate(make_record(audio=[("vorbis", 2, "", False, "none")]), TV)["verdict"] == "PLAYS_WELL"


# ---- audio language ----

MULTI = [("eac3", 8, "", False, "none", "fre"), ("aac", 2, "", False, "none", "fre"), ("eac3", 6, "", False, "none", "fre"),
         ("eac3", 6, "Dolby Digital Plus + Dolby Atmos", False, "atmos", "eng")]


def test_the_preferred_language_beats_a_bigger_french_track():
    rec = make_record(audio=MULTI)
    en = evaluate(rec, TV)
    assert en["effective_audio"] == "EAC3 6ch (Atmos bed only)" and en["audio_language"] == "eng"
    assert "audio_language_mismatch" not in codes(en)
    fr = evaluate(rec, TV, lang="fr")
    assert fr["effective_audio"] == "EAC3 8ch" and fr["audio_language"] == "fre"
    assert evaluate(rec, TV, lang="English")["audio_language"] == "eng"


def test_no_track_in_the_language_is_a_warning_and_all_tracks_are_used():
    rec = make_record(audio=[("eac3", 6, "", False, "none", "spa"), ("ac3", 2, "", False, "none", "fre")])
    r = evaluate(rec, TV)
    assert issue(r, "audio_language_mismatch")["severity"] == "warn" and r["verdict"] == "PLAYS_DEGRADED"
    assert r["effective_audio"] == "EAC3 6ch"
    untagged = evaluate(make_record(audio=[("eac3", 6, "", False, "none", "")]), TV)
    assert "audio_language_mismatch" not in codes(untagged) and untagged["verdict"] == "PLAYS_WELL"       # unlabelled: cannot tell


def test_an_english_track_the_player_cannot_decode_falls_back_to_a_decodable_track_with_a_warning():
    rec = make_record(audio=[("truehd", 8, "Dolby TrueHD", True, "none", "eng"), ("ac3", 6, "", False, "none", "fre")])
    r = evaluate(rec, TV)
    assert r["verdict"] == "PLAYS_DEGRADED" and r["effective_audio"] == "AC3 6ch" and r["audio_language"] == "fre"
    assert "undecodable" not in r["effective_audio"] and "cannot decode the eng audio" in issue(r, "audio_language_mismatch")["message"]
    only = evaluate(make_record(audio=[("truehd", 8, "Dolby TrueHD", True, "none", "eng")]), TV)
    assert only["verdict"] == "WONT_PLAY"


# ---- subtitles ----

def test_unusable_subtitles_never_lower_the_score_or_the_verdict():
    none = evaluate(make_record(dv=P81), TV)
    pgs = evaluate(make_record(dv=P81, subtitles=["hdmv_pgs_subtitle"]), TV)
    assert pgs["verdict"] == none["verdict"] == "PLAYS_WELL" and pgs["score"] == none["score"]
    assert pgs["subtitle_choice"] is None and issue(pgs, "no_usable_subtitles")["severity"] == "warn"    # R18: the English PGS track is in the preferred language
    mp4 = evaluate(make_record(container="mp4", subtitles=["mov_text"]), TV)                     # MP4: external subtitles only
    assert "no_usable_subtitles" in codes(mp4) and mp4["subtitle_choice"] is None
    assert mp4["score"] == evaluate(make_record(container="mp4"), TV)["score"]


def test_a_usable_subtitle_is_chosen_over_an_unusable_one():
    r = evaluate(make_record(dv=P81, subtitles=["hdmv_pgs_subtitle", "subrip"]), TV)
    assert r["subtitle_choice"] == "subrip" and r["verdict"] == "PLAYS_WELL" and "no_usable_subtitles" not in codes(r)


def test_subtitles_are_judged_in_the_preferred_language():
    rec = make_record(subtitles=[("subrip", "chi"), ("hdmv_pgs_subtitle", "eng")])
    en = evaluate(rec, TV)
    assert en["subtitle_choice"] is None and "no_usable_subtitles" in codes(en)               # only the English PGS counts
    assert evaluate(rec, TV, lang="zh")["subtitle_choice"] == "subrip"
    only_other = evaluate(make_record(subtitles=[("subrip", "chi")]), TV)
    assert only_other["subtitle_choice"] == "subrip"                                           # no English track: judge them all


# ---- the other devices ----

def test_laptop_tone_maps_hdr_and_still_tells_files_apart():
    hdr10 = evaluate(make_record(), LAP)
    assert hdr10["effective_hdr"] == "SDR (tone-mapped)" and hdr10["verdict"] == "PLAYS_WELL" and hdr10["evidence"] == "inferred"
    assert "hdr_tonemapped" in codes(hdr10)
    dv = evaluate(make_record(dv=P81), LAP)
    assert dv["verdict"] == "PLAYS_WELL" and dv["effective_hdr"] == "SDR (tone-mapped)" and "hdr_display_limit" in codes(dv)
    sdr = evaluate(make_record(formats=[]), LAP)
    assert sdr["effective_hdr"] == "SDR" and sdr["score"] > hdr10["score"] == dv["score"]
    assert evaluate(make_record(dv=P5, formats=[]), LAP)["effective_hdr"] == "wrong colours"


def test_tablet_unverified_audio_is_risky_but_a_decodable_second_track_saves_it():
    assert evaluate(make_record(audio=[TRUEHD]), TAB)["verdict"] == "RISKY"
    assert evaluate(make_record(audio=[DTS_HD_MA]), TAB)["verdict"] == "RISKY"
    ok = evaluate(make_record(audio=[TRUEHD, DDP]), TAB)
    assert ok["verdict"] == "PLAYS_WELL" and ok["effective_audio"].startswith("EAC3 6ch")
    assert evaluate(make_record(), TAB, SAMSUNG_VIDEO)["verdict"] == "RISKY"                       # E-AC-3 in Samsung Video is unverified
    assert evaluate(make_record(audio=[("aac", 2, "", False, "none")]), LAP, WIN)["verdict"] == "RISKY"      # HEVC needs the Store extension


def test_a_wrong_colours_file_is_flagged_on_every_player_that_has_no_dolby_vision():
    for prof, player in ((TAB, None), (LAP, None), (TAB, SAMSUNG_VIDEO), (LAP, WIN)):
        r = evaluate(make_record(dv=P5, formats=[]), prof, player)
        assert r["effective_hdr"] == "wrong colours" and r["verdict"] in ("PLAYS_DEGRADED", "RISKY")


def test_a_hand_edited_light_level_never_crashes_the_evaluator():
    rec = make_record()
    rec["hdr"]["max_cll"] = "1000"
    assert evaluate(rec, TV)["verdict"] == "PLAYS_WELL"
    rec["hdr"]["max_cll"] = 4000.0
    assert "tone_mapping" in codes(evaluate(rec, TV))                                       # 4000 nits on a ~1800 nit panel
    sdr_laptop = make_record(max_cll=4000.0)
    assert "tone_mapping" not in codes(evaluate(sdr_laptop, LAP))                           # already tone-mapped to SDR: nothing more to say
    blank = make_record()
    blank["audio"] = [{}]                                                                    # a track with no codec at all
    assert evaluate(blank, TV)["effective_audio"] == "AUDIO ?ch (unverified)"


def test_effective_hdr_class_is_what_the_player_shows():
    assert evaluate(make_record(dv=P81), TAB)["effective_hdr_class"] == "hdr10"                 # Dolby Vision layer ignored
    assert evaluate(make_record(formats=["hdr10"]), LAP)["effective_hdr_class"] == "sdr"        # tone-mapped to SDR
    assert evaluate(make_record(dv=P5), TAB)["effective_hdr_class"] == "broken"                 # wrong colours
    assert evaluate(make_record(dv=P81, container="mp4"), TV)["effective_hdr_class"] == "dolby_vision"
    assert evaluate(make_record(formats=["hdr10", "hdr10plus"]), TAB, SAMSUNG_VIDEO)["effective_hdr_class"] == "hdr10plus"


# ---- Plan 2.5 C3: the best a display can show is not "degraded"; DV 8.1 parity; hybrids; honest uncertainty ----

def test_dv81_on_a_display_without_dolby_vision_is_the_best_it_can_show():
    r = evaluate(make_record(dv=P81, audio=[DDP]), TAB)
    assert r["verdict"] == "PLAYS_WELL" and r["effective_hdr"] == "HDR10 (no Dolby Vision on this display)"
    assert "hdr_display_limit" in codes(r) and "hdr_downgrade" not in codes(r)
    assert r["score"] == evaluate(make_record(audio=[DDP]), TAB)["score"] == 88.0


def test_an_sdr_file_does_not_outrank_a_dv81_file_on_the_tablet():
    dv = evaluate(make_record(dv=P81, audio=[DDP]), TAB)
    sdr = evaluate(make_record(formats=[], audio=[DDP]), TAB)
    assert dv["verdict"] == sdr["verdict"] == "PLAYS_WELL" and dv["score"] > sdr["score"]


def test_hybrid_dv81_with_hdr10plus_uses_the_hdr10plus_layer():
    h = make_record(dv=P81, formats=["hdr10", "hdr10plus"], audio=[DDP])
    r = evaluate(h, TAB, SAMSUNG_VIDEO)
    assert r["effective_hdr"] == "HDR10+ (Dolby Vision layer not used)" and r["effective_hdr_class"] == "hdr10plus"
    plain = evaluate(make_record(formats=["hdr10", "hdr10plus"], audio=[DDP]), TAB, SAMSUNG_VIDEO)
    assert r["score"] == plain["score"] == 78.0
    assert evaluate(make_record(dv=P81, formats=["hdr10", "hdr10plus"], audio=[DDP], container="mp4"), TV)["effective_hdr"] == "Dolby Vision"
    assert evaluate(make_record(dv=P5, formats=["hdr10plus"], audio=[DDP]), TAB)["effective_hdr"] == "wrong colours"


def test_dv_fallback_on_the_dv_capable_tv_still_degrades():
    r = evaluate(make_record(dv=P84), TV)
    assert r["verdict"] == "PLAYS_DEGRADED" and "hdr_downgrade" in codes(r)


def test_the_uncertain_dv_path_on_the_tv_is_explained():
    r = evaluate(make_record(dv=P81, audio=[DDP]), TV)
    i = issue(r, "hdr_uncertain")
    assert i["severity"] == "info" and i["confidence"] == "inferred" and "if it is not engaged you get HDR10" in i["message"]
    mp4 = evaluate(make_record(dv=P81, audio=[DDP], container="mp4"), TV)
    assert "forum evidence only" in issue(mp4, "hdr_uncertain")["message"]


# ---- guard rules (C4): resolution, frame rate, HEVC level, subtitle tracks; risk/warn only, never a veto ----

TAB_VLC = get_player(TAB, "vlc")


def _all_players():
    return [(prof, pl) for prof in P.values() for pl in prof["players"]]


def test_an_8k_file_is_risky_on_the_tablet_with_the_default_limit_and_on_the_tv_with_the_official_limit():
    rec = make_record(width=7680, height=4320)
    tab = evaluate(rec, TAB, TAB_VLC)
    i = issue(tab, "limit_resolution")
    assert tab["verdict"] == "RISKY" and i["severity"] == "risk" and i["confidence"] == "inferred" and i["rule"] == "limits.max_width"
    assert "7680x4320 is above this player's limit (4096x2304)" in i["message"] and "outside what the profiles were checked for" in i["message"]
    tv = evaluate(rec, TV)
    j = issue(tv, "limit_resolution")
    assert tv["verdict"] == "RISKY" and j["confidence"] == "official" and "limit (3840x2160)" in j["message"]


def test_only_the_height_over_the_limit_names_the_height_rule():
    r = evaluate(make_record(width=3840, height=2400), TV)
    assert issue(r, "limit_resolution")["rule"] == "limits.max_height"


def test_120_fps_is_risky_on_every_player_of_every_device():
    for prof, pl in _all_players():
        rec = make_record()
        rec["video"]["fps"] = 120.0
        r = evaluate(rec, prof, pl)
        i = issue(r, "limit_fps")
        assert i["severity"] == "risk" and r["verdict"] == "RISKY", (prof["id"], pl["id"])
        assert "120 fps is above this player's limit of 60 fps" in i["message"]
    rec = make_record()
    rec["video"]["fps"] = 60.4
    assert "limit_fps" not in codes(evaluate(rec, TV))                                   # within the +0.5 tolerance


def test_hevc_level_limits():
    rec = make_record()
    rec["video"]["level"] = 183
    r = evaluate(rec, TAB, TAB_VLC)
    assert issue(r, "limit_hevc_level")["severity"] == "risk" and "HEVC level 6.1 is above this player's limit of level 5.2" in issue(r, "limit_hevc_level")["message"]
    rec["video"]["level"] = 156
    assert "limit_hevc_level" in codes(evaluate(rec, TV)) and "limit_hevc_level" not in codes(evaluate(rec, TAB, TAB_VLC))
    assert issue(evaluate(rec, TV), "limit_hevc_level")["confidence"] == "inferred"
    rec["video"]["level"] = 153
    assert "limit_hevc_level" not in codes(evaluate(rec, TV))
    h264 = make_record(codec="h264")
    h264["video"]["level"] = 183
    assert "limit_hevc_level" not in codes(evaluate(h264, TAB, TAB_VLC))                 # HEVC only


def test_a_normal_file_has_no_limit_issue_and_keeps_its_official_evidence():
    for prof, pl in _all_players():
        r = evaluate(make_record(), prof, pl)
        assert not [c for c in codes(r) if c.startswith("limit_") or c == "many_subtitle_tracks"], (prof["id"], pl["id"])
    assert evaluate(make_record(), TV)["evidence"] == "official"


def test_ultrawide_and_dci_4k_sizes():
    for w, h in ((3840, 1600), (4096, 2160)):
        assert "limit_resolution" not in codes(evaluate(make_record(width=w, height=h), TAB, TAB_VLC))
    r = evaluate(make_record(width=4096, height=2160), TV)
    assert issue(r, "limit_resolution")["confidence"] == "official" and issue(r, "limit_resolution")["rule"] == "limits.max_width"


def test_unusable_in_language_pgs_is_a_warning_with_a_conversion_hint_and_changes_nothing_else():
    base = evaluate(make_record(), TV)
    r = evaluate(make_record(subtitles=["hdmv_pgs_subtitle"]), TV)
    assert issue(r, "no_usable_subtitles")["severity"] == "warn"
    assert any("PGS (picture) subtitles: convert them to SRT" in h for h in r["hints"])
    assert (r["verdict"], r["score"]) == (base["verdict"], base["score"])
    other = evaluate(make_record(subtitles=[("hdmv_pgs_subtitle", "fre")]), TV)           # not the preferred language: info
    assert issue(other, "no_usable_subtitles")["severity"] == "info"
    assert not any("PGS" in h for h in evaluate(make_record(subtitles=[("mov_text", "eng")], container="mp4"), TV)["hints"])


def test_many_subtitle_tracks_are_only_mentioned_and_change_nothing():
    rec = make_record(subtitles=["subrip"] * 39)
    r, one = evaluate(rec, TV), evaluate(make_record(subtitles=["subrip"]), TV)
    i = issue(r, "many_subtitle_tracks")
    assert i["severity"] == "info" and i["confidence"] == "owner" and i["rule"] == "limits.max_subtitle_tracks"
    assert "the file has 39 subtitle tracks; more than 38 may make this player slow" in i["message"]
    assert all(r[k] == one[k] for k in ("verdict", "score", "score_range", "evidence"))
    assert "many_subtitle_tracks" not in codes(evaluate(rec, TV, KODI))
    assert "many_subtitle_tracks" not in codes(evaluate(make_record(subtitles=["subrip"] * 38), TV))


def test_untested_subtitles_are_said_but_cost_nothing():
    laptop = load_profiles()["vivobook_pro_16x"]
    some = evaluate(make_record(subtitles=["hdmv_pgs_subtitle"]), laptop, get_player(laptop, "windows_player"))
    none = evaluate(make_record(), laptop, get_player(laptop, "windows_player"))
    assert issue(some, "subtitles_unverified")["severity"] == "info"
    assert all(none[k] == some[k] for k in ("verdict", "score", "score_range", "evidence"))


# ---- behaviour.audio_track_selection (Plan 4A C2, ruling R2) ----

AC3 = ("ac3", 6, "", False, "none")
FLAC = ("flac", 6, "", True, "none")


def _selection(value, conf="owner", src="owner_test", audio_only=True, base=TV, pid=None):
    """A copy of ``base`` whose player carries ``behaviour.audio_track_selection``; ``value=None`` leaves the section out."""
    profile = deepcopy(base)
    player = get_player(profile, pid)
    if audio_only:
        player["weights"] = {"video": 0, "audio": 1, "subtitles": 0, "container": 0}
    if value is not None:
        player["behaviour"] = {"audio_track_selection": {"value": value, "conf": conf, "note": "tested", "src": src}}
    return profile


def _flags(rec, *flags, indexes=None):
    """Set the default flag (and optionally the stream index) of every audio track of ``rec``."""
    for i, track in enumerate(rec["audio"]):
        track["default"] = flags[i]
        if indexes is not None:
            track["index"] = indexes[i]
    return rec


def test_default_silent_audio_score_constant():
    assert playback.DEFAULT_SILENT_AUDIO_SCORE == 30.0 and isinstance(playback.DEFAULT_SILENT_AUDIO_SCORE, float)


_SELECTION_RECORDS = [
    lambda: make_record(audio=[TRUEHD, AC3]),
    lambda: make_record(audio=[AC3]),
    lambda: make_record(audio=[TRUEHD]),
    lambda: make_record(audio=[TRUEHD, FLAC]),
    lambda: _flags(make_record(audio=[(*AC3, "fre"), TRUEHD, AC3]), True, False, False),
    lambda: make_record(audio=[DTS_HD_MA, DDP, (*TRUEHD, "fre")], subtitles=["subrip"]),
    lambda: make_record(audio=[]),
]


@pytest.mark.parametrize("make", _SELECTION_RECORDS)
def test_explicit_best_equals_an_absent_behaviour_section_on_every_player(make):
    for prof in P.values():
        for pl in prof["players"]:
            for conf, src in (("inferred", "inference"), ("owner", "owner_test")):
                rec = make()
                with_best = _selection("best", conf, src, audio_only=False, base=prof, pid=pl["id"])
                assert evaluate(rec, with_best, get_player(with_best, pl["id"])) == evaluate(rec, prof, pl), (prof["id"], pl["id"], conf)


def test_pick_audio_adds_default_choice_only_for_the_default_selection():
    rules = get_player(TV)["audio"]
    tracks = make_record(audio=[TRUEHD, AC3])["audio"]
    best = playback._pick_audio(tracks, rules, "matroska", "eng")
    assert set(best) == {"track", "rule", "rule_id", "state", "language", "all"}
    assert playback._pick_audio(tracks, rules, "matroska", "eng", selection="best") == best
    dflt = playback._pick_audio(tracks, rules, "matroska", "eng", selection="default")
    assert set(dflt) == {"track", "rule", "rule_id", "state", "language", "all", "default_choice"}
    choice = dflt["default_choice"]
    assert set(choice) == {"default_track", "alternative"}
    assert choice["default_track"]["track"]["codec"] == "truehd" and choice["alternative"]["track"]["codec"] == "ac3"


def test_a_silent_truehd_default_with_an_ac3_track_is_degraded_not_wont_play():
    rec = make_record(audio=[TRUEHD, AC3])
    best = evaluate(rec, _selection(None))
    assert best["verdict"] == "PLAYS_WELL" and best["effective_audio"] == "AC3 6ch"
    r = evaluate(rec, _selection("default"))
    assert r["verdict"] == "PLAYS_DEGRADED"
    i = issue(r, "default_audio_silent")
    assert i["severity"] == "warn" and i["rule"] == "behaviour.audio_track_selection" and i["confidence"] == "owner"
    assert "no_decodable_audio" not in codes(r)
    assert r["score"] == 30.0                                       # the audio part alone (weights trick)
    assert any(h.startswith("switch the audio track to AC3 6ch") for h in r["hints"])
    assert "AC3 6ch" in r["effective_audio"]


_CONF_SRC = [("owner", "owner_test"), ("inferred", "inference")]


@pytest.mark.parametrize("conf,src", _CONF_SRC)
def test_truehd_only_stays_wont_play_under_the_default_selection(conf, src):
    rec = make_record(audio=[TRUEHD])
    r = evaluate(rec, _selection("default", conf, src))
    assert r["verdict"] == "WONT_PLAY" and "no_decodable_audio" in codes(r) and "default_audio_silent" not in codes(r)
    assert r == evaluate(rec, _selection(None))                     # a rule that decides nothing adds no evidence and no range


def test_an_ac3_track_flagged_default_plays_without_an_issue():
    rec = _flags(make_record(audio=[TRUEHD, AC3]), False, True)
    r = evaluate(rec, _selection("default"))
    assert "default_audio_silent" not in codes(r) and r["verdict"] == "PLAYS_WELL" and r["effective_audio"] == "AC3 6ch"


def test_two_flagged_tracks_use_the_lowest_stream_index():
    rec = _flags(make_record(audio=[DDP, AC3]), True, True, indexes=[5, 3])
    assert evaluate(rec, _selection(None))["effective_audio"] == "EAC3 6ch (Atmos bed only)"       # best: the first equal track
    assert evaluate(rec, _selection("default"))["effective_audio"] == "AC3 6ch"


def test_no_flagged_track_uses_the_first_track_of_the_language_by_stream_index():
    rec = _flags(make_record(audio=[DDP, AC3]), False, False, indexes=[4, 2])
    assert evaluate(rec, _selection(None))["effective_audio"] == "EAC3 6ch (Atmos bed only)"
    assert evaluate(rec, _selection("default"))["effective_audio"] == "AC3 6ch"


def test_a_default_flag_in_another_language_is_not_the_default_for_the_wanted_language():
    rec = _flags(make_record(audio=[(*AC3, "fre"), TRUEHD, AC3]), True, False, False)
    r = evaluate(rec, _selection("default"))
    assert "default_audio_silent" in codes(r) and r["verdict"] == "PLAYS_DEGRADED"
    pick = playback._pick_audio(rec["audio"], get_player(TV)["audio"], "matroska", "eng", selection="default")
    assert pick["default_choice"]["default_track"]["track"]["index"] == 2
    assert pick["default_choice"]["alternative"]["track"]["index"] == 3                 # the wanted language first
    fre = evaluate(rec, _selection("default"), lang="fre")
    assert "default_audio_silent" not in codes(fre) and fre["audio_language"] == "fre"


def test_an_alternative_in_another_language_also_reports_the_language_mismatch():
    rec = make_record(audio=[TRUEHD, (*AC3, "fre")])
    r = evaluate(rec, _selection("default"))
    assert {"default_audio_silent", "audio_language_mismatch"} <= codes(r) and r["audio_language"] == "fre"
    assert r["verdict"] == "PLAYS_DEGRADED" and r["score"] == 30.0


@pytest.mark.parametrize("conf,src", _CONF_SRC)
def test_an_unknown_alternative_is_not_decodable_and_keeps_todays_issues(conf, src):
    rec = make_record(audio=[TRUEHD, FLAC])
    r = evaluate(rec, _selection("default", conf, src))
    assert "default_audio_silent" not in codes(r)
    assert r == evaluate(rec, _selection(None))
    assert r["verdict"] == "RISKY" and "audio_unverified" in codes(r)


@pytest.mark.parametrize("conf,src", _CONF_SRC)
def test_a_wanted_language_without_tracks_and_a_silent_only_file_decides_nothing(conf, src):
    for rec in (make_record(audio=[(*TRUEHD, "fre")]), make_record(audio=[(*TRUEHD, "und")])):
        assert evaluate(rec, _selection("default", conf, src)) == evaluate(rec, _selection(None))


# Ruling R2 amendment: with no track in the wanted language the default rule chooses over ALL tracks of the file

@pytest.mark.parametrize("tag", ["und", "", "fre"])
def test_a_silent_default_among_tracks_without_the_wanted_language_is_degraded(tag):
    rec = make_record(audio=[(*TRUEHD, tag), (*AC3, tag)])
    r = evaluate(rec, _selection("default"))
    assert r["verdict"] == "PLAYS_DEGRADED" and "default_audio_silent" in codes(r)
    assert "no_decodable_audio" not in codes(r) and r["score"] == 30.0
    assert any(h.startswith("switch the audio track to AC3 6ch") for h in r["hints"])
    assert ("audio_language_mismatch" in codes(r)) is (tag == "fre")      # untagged files have no language problem
    best = evaluate(rec, _selection("best"))
    assert best["effective_audio"] == "AC3 6ch" and "default_audio_silent" not in codes(best)


def test_the_language_problem_stays_absent_when_the_default_rule_chooses_over_all_tracks():
    tracks = make_record(audio=[(*TRUEHD, "fre"), (*AC3, "fre")])["audio"]
    rules = get_player(TV)["audio"]
    dflt = playback._pick_audio(tracks, rules, "matroska", "eng", selection="default")
    assert dflt["language"] == "absent" and dflt["default_choice"]["alternative"]["track"]["codec"] == "ac3"
    assert dflt["default_choice"]["default_track"]["track"]["codec"] == "truehd"
    ok = playback._pick_audio(make_record(audio=[(*AC3, "fre")])["audio"], rules, "matroska", "eng", selection="default")
    assert ok["language"] == "absent" and ok["default_choice"]["alternative"] is None
    assert playback._pick_audio(make_record(audio=[(*TRUEHD, "und"), (*AC3, "und")])["audio"], rules, "matroska", "eng",
                                selection="default")["language"] is None


def test_without_a_wanted_language_the_flagged_default_track_of_the_file_is_chosen():
    rec = _flags(make_record(audio=[(*AC3, "und"), (*TRUEHD, "und")]), False, True)
    r = evaluate(rec, _selection("default"))
    assert "default_audio_silent" in codes(r) and r["verdict"] == "PLAYS_DEGRADED"
    rec = _flags(make_record(audio=[(*TRUEHD, "und"), (*AC3, "und")]), False, True)
    r = evaluate(rec, _selection("default"))
    assert "default_audio_silent" not in codes(r) and r["effective_audio"] == "AC3 6ch" and r["verdict"] == "PLAYS_WELL"


def test_no_tracks_at_all_are_unchanged_by_the_default_selection():
    rec = make_record(audio=[])
    assert evaluate(rec, _selection("default")) == evaluate(rec, _selection(None))
    assert "no_audio_tracks" in codes(evaluate(rec, _selection("default")))


def test_wanted_language_tracks_behave_as_before_the_amendment():
    rec = make_record(audio=[TRUEHD, AC3, (*AC3, "fre")])
    r = evaluate(rec, _selection("default"))
    assert "default_audio_silent" in codes(r) and "audio_language_mismatch" not in codes(r)
    assert r["audio_language"] == "eng"


def test_default_audio_silent_carries_the_weaker_of_the_selection_and_the_track_rule_confidence():
    rec = make_record(audio=[TRUEHD, AC3])
    assert issue(evaluate(rec, _selection("default", "owner", "owner_test")), "default_audio_silent")["confidence"] == "owner"
    weak = _selection("default", "owner", "owner_test")                  # the silent track's own rule is the weaker one
    get_player(weak)["audio"]["truehd"] = {"mode": "silent", "conf": "reviewed", "note": "t", "src": "owner_test"}
    assert issue(evaluate(rec, weak), "default_audio_silent")["confidence"] == "reviewed"
    weak_sel = _selection("default", "inferred", "inference")            # the selection rule is the weaker one
    assert issue(evaluate(rec, weak_sel), "default_audio_silent")["confidence"] == "inferred"
    official = _selection("default", "owner", "owner_test")
    assert get_player(official)["audio"]["truehd"]["conf"] == "official"
    assert issue(evaluate(rec, official), "default_audio_silent")["confidence"] == "owner"


def test_the_language_issue_text_does_not_overstate_when_the_wanted_audio_is_only_unverified():
    rec = make_record(audio=[(*TRUEHD, "eng"), (*FLAC, "eng"), (*AC3, "fre")])
    r = evaluate(rec, _selection("default"))
    i = issue(r, "audio_language_mismatch")
    assert i["severity"] == "warn" and r["verdict"] == "PLAYS_DEGRADED" and "default_audio_silent" in codes(r)
    assert "cannot decode" not in i["message"]
    assert i["message"] == ("the audio in the wanted language (eng) is not confirmed to play; "
                            "a track in another language (fre) is used")
    plain = evaluate(make_record(audio=[(*TRUEHD, "eng"), (*AC3, "fre")]), _selection(None))      # the best path keeps its text
    assert "cannot decode the eng audio" in issue(plain, "audio_language_mismatch")["message"]


def test_fat32_over_4_gib_still_vetoes_next_to_a_silent_default():
    rec = make_record(audio=[TRUEHD, AC3], size_bytes=5 * 2**30)
    r = evaluate(rec, _selection("default"), usb_filesystem="fat32")
    assert r["verdict"] == "WONT_PLAY" and {"fat32_limit", "default_audio_silent"} <= codes(r)
    assert issue(r, "fat32_limit")["severity"] == "veto"


def test_other_issues_keep_their_severity_next_to_a_silent_default():
    rec = make_record(codec="av1", audio=[TRUEHD, AC3])
    r = evaluate(rec, _selection("default", audio_only=False))
    assert issue(r, "video_codecs_risky")["severity"] == "risk" and r["verdict"] == "RISKY"
    assert "default_audio_silent" in codes(r)


def test_a_will_not_play_result_carries_the_blocking_rules_own_confidence():
    rec = make_record(size_bytes=5_000_000_000)
    res = evaluate(rec, TV, usb_filesystem="fat32")
    assert res["verdict"] == "WONT_PLAY"
    veto = [i for i in res["issues"] if i["severity"] == "veto"]
    assert res["evidence"] in ("official", "owner")
    assert res["evidence"] == min((i["confidence"] for i in veto), key=playback.CONFIDENCE.index)


def test_a_will_not_play_result_has_no_padded_range_and_no_unverified_issue():
    """Dolby Vision 8.1 in MKV on the Sony is only inferred, but FAT32 blocks the file by an official rule."""
    rec = make_record(size_bytes=5_000_000_000, dv=dict(profile=8, sub_profile="8.1", el_type="none", base_layer="hdr10"))
    res = evaluate(rec, TV, usb_filesystem="fat32")
    assert res["verdict"] == "WONT_PLAY"
    assert issue(res, "fat32_limit")["confidence"] == "official"
    assert res["evidence"] == "official"
    assert res["score_range"] == [res["score"], res["score"]]
    assert "unverified_path" not in codes(res)
    ok = evaluate(rec, TV)                       # without the block the same file is still an uncertain (inferred) result
    assert ok["verdict"] != "WONT_PLAY" and ok["evidence"] != "official"
