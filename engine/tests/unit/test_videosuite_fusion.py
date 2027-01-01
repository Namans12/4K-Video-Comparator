import itertools

from videosuite.fusion import fuse
from videosuite.ranking import pair_from_report, rank_quality


def Q(*rows):
    """Quality rows in rank order: (id, quality_score or None)."""
    return [{"id": i, "quality_score": q, "rank": n, "games": 1, "margin": 0.0} for n, (i, q) in enumerate(rows, 1)]


def issue(msg, severity="warn", code="x"):
    return {"code": code, "severity": severity, "message": msg, "confidence": "forum", "rule": ""}


def pb(score, verdict="PLAYS_WELL", msg="", hdr="HDR10", rng=None, issues=None):
    items = list(issues or [])
    if msg:
        items.append(issue(msg))
    return {"score": score, "verdict": verdict, "score_range": rng or [score, score], "effective_hdr": hdr, "effective_audio": "EAC3 6ch",
            "evidence": "forum", "issues": items, "hints": []}


def ids(rows):
    return [r["id"] for r in rows]


def test_worked_example_quality_leader_wins_when_the_picture_gap_is_big():
    out = fuse(Q(("A", 80.0), ("B", 20.0)), {"A": pb(45, "PLAYS_DEGRADED", "Dolby Vision is not used"), "B": pb(90)})
    rows = out["ranking"]
    assert ids(rows) == ["A", "B"]
    assert (rows[0]["device_score"], rows[1]["device_score"]) == (62.5, 55.0)
    assert (rows[0]["device_rank"], rows[1]["device_rank"]) == (1, 2) and rows[0]["why"] is None and rows[1]["why"] is None
    assert out["crossing"] == 60.0
    assert "A leads in the comparisons (ranking share 80 vs 20)" in out["crossing_note"] and "60 points higher" in out["crossing_note"] and "+45" in out["crossing_note"]


def test_playback_leader_wins_when_the_picture_gap_is_small_and_it_is_explained():
    out = fuse(Q(("A", 65.0), ("B", 35.0)), {"A": pb(45, "PLAYS_DEGRADED", "Dolby Vision is not used"), "B": pb(90)},
               labels={"A": "File A", "B": "File B"})
    rows = out["ranking"]
    assert ids(rows) == ["B", "A"]
    assert (rows[0]["device_score"], rows[1]["device_score"]) == (62.5, 55.0)
    expected = "File A leads in the comparisons (ranking share 65 vs 35), but File B ranks higher on this device: playback 90 vs 45 (Dolby Vision is not used)"
    assert rows[0]["why"] == expected and rows[1]["why"] == expected                  # both rows of a swapped pair carry the explanation
    assert out["crossing"] == -30.0 and "File B stays ahead only while its playback score is more than 30 points higher" in out["crossing_note"]


def test_why_covers_every_row_whose_device_rank_differs_from_its_quality_order():
    out = fuse(Q(("A", 90.0), ("B", 60.0), ("C", 30.0)), {"A": pb(10, "PLAYS_DEGRADED", "audio is silent"), "B": pb(60), "C": pb(100)})
    assert ids(out["ranking"]) == ["C", "B", "A"]                         # 65, 60 and 50 points
    by = {r["id"]: r for r in out["ranking"]}
    for r in out["ranking"]:
        quality_position = ["A", "B", "C"].index(r["id"]) + 1
        assert (r["why"] is None) == (r["device_rank"] == quality_position), (r["id"], r["device_rank"], r["why"])
    assert any("audio is silent" in (r["why"] or "") for r in by.values())


def test_the_why_names_the_same_picture_when_qualities_are_equal():
    out = fuse(Q(("A", 50.0), ("B", 50.0)), {"A": pb(40, msg="HDR10 only"), "B": pb(90)})
    why = out["ranking"][0]["why"]
    assert out["ranking"][0]["id"] == "B" and "A and B have the same ranking share (50)" in why and "B ranks higher on this device: playback 90 vs 40 (HDR10 only)" in why


def test_a_wrong_colours_file_never_ranks_above_a_healthy_file():
    broken = pb(100, "PLAYS_DEGRADED", "wrong colours are expected", hdr="wrong colours")
    out = fuse(Q(("P5", 100.0), ("HDR10", 0.0)), {"P5": broken, "HDR10": pb(40)})
    assert ids(out["ranking"]) == ["HDR10", "P5"] and out["ranking"][1]["tier"] == 1
    tie = fuse(Q(("P5", 65.0), ("HDR10", 35.0)), {"P5": pb(58, "PLAYS_DEGRADED", "wrong colours", hdr="wrong colours"), "HDR10": pb(88)})
    assert [r["device_score"] for r in tie["ranking"]] == [61.5, 61.5] and ids(tie["ranking"]) == ["HDR10", "P5"]
    hang = pb(100, issues=[issue("playback may hang", "risk", "hang_risk")])
    assert ids(fuse(Q(("H", 100.0), ("OK", 0.0)), {"H": hang, "OK": pb(30)})["ranking"]) == ["OK", "H"]
    assert out["crossing"] is None and out["crossing_note"] is None                  # different tiers: no meaningful crossing point


def test_a_risky_result_with_a_wide_range_never_beats_a_certain_one_at_equal_quality():
    risky = pb(85, "RISKY", "audio is unverified", rng=[70.0, 100.0])
    well = pb(80, "PLAYS_WELL")
    out = fuse(Q(("R", 50.0), ("W", 50.0)), {"R": risky, "W": well})
    assert ids(out["ranking"]) == ["W", "R"]
    assert out["ranking"][1]["device_score"] == 67.5 and out["ranking"][1]["ranking_score"] == 63.75      # plain vs pessimistic
    assert out["ranking"][0]["device_score"] == 65.0
    equal = fuse(Q(("R", 50.0), ("W", 50.0)), {"R": pb(80, "RISKY", "x"), "W": pb(80, "PLAYS_WELL")})
    assert ids(equal["ranking"]) == ["W", "R"]                                          # equal scores: the verdict decides


def test_equal_scores_are_ordered_by_label_not_by_id():
    tie = {("zz1", "aa2"): pair_from_report({"comparison": {"winner": "tie", "classification": "equivalence", "video1_score": 60, "video2_score": 60}})}
    results = {"zz1": pb(70), "aa2": pb(70)}
    for labels in ({"zz1": "A.mkv", "aa2": "B.mkv"}, {"zz1": "B.mkv", "aa2": "A.mkv"}):
        quality = rank_quality(["zz1", "aa2"], tie, {"zz1": 5, "aa2": 5}, labels=labels)
        out = fuse(quality, results, labels=labels)
        assert [r["label"] for r in out["ranking"]] == ["A.mkv", "B.mkv"]
    same_rank = [{"id": "zz1", "quality_score": 50.0, "rank": 1}, {"id": "aa2", "quality_score": 50.0, "rank": 1}]      # hand-made equal ranks
    assert [r["label"] for r in fuse(same_rank, results, labels={"zz1": "B.mkv", "aa2": "A.mkv"})["ranking"]] == ["A.mkv", "B.mkv"]


def test_the_result_does_not_depend_on_the_order_of_the_input_rows():
    quality = Q(("A", 70.0), ("B", 55.0), ("C", 40.0), ("D", None), ("E", 20.0))
    results = {"A": pb(40, "PLAYS_DEGRADED", "x"), "B": pb(80), "C": pb(80), "D": pb(90), "E": pb(10, "WONT_PLAY", "no audio")}
    labels = {k: f"file-{k}" for k in results}
    base = fuse(quality, results, labels=labels)
    for perm in itertools.permutations(quality):
        assert fuse(list(perm), results, labels=labels) == base


def test_blocked_rows_are_listed_apart_with_the_first_reason():
    issues = [issue("risky thing", "risk"), issue("info only", "info"), issue("this player cannot decode any audio track (truehd)", "veto"), issue("a warning", "warn")]
    out = fuse(Q(("A", 100.0), ("B", 0.0)), {"A": pb(10, "WONT_PLAY", issues=issues), "B": pb(60)}, labels={"A": "A.mkv", "B": "B.mkv"})
    assert ids(out["ranking"]) == ["B"] and ids(out["will_not_play"]) == ["A"]
    assert out["will_not_play"][0]["why"] == "A.mkv will not play: this player cannot decode any audio track (truehd)"
    assert out["will_not_play"][0]["reasons"] == ["this player cannot decode any audio track (truehd)", "a warning", "risky thing"]
    assert out["ranking"][0]["why"] is None                                  # only one playable file: nothing to explain
    bare = fuse(Q(("A", 1.0)), {"A": pb(10, "WONT_PLAY")})
    assert bare["will_not_play"][0]["why"] == "A will not play: see the issues list"


def test_reasons_are_the_top_three_by_severity_without_info_or_duplicates():
    issues = [issue("r1", "risk"), issue("w1", "warn"), issue("w1.", "warn"), issue("i1", "info"), issue("v1", "veto"), issue("w2", "warn"), issue("w3", "warn")]
    assert fuse(Q(("A", 1.0)), {"A": pb(50, issues=issues)})["ranking"][0]["reasons"] == ["v1", "w1", "w2"]


def test_files_that_were_never_compared_are_listed_apart_ordered_by_playback_then_label():
    out = fuse(Q(("A", 50.0), ("B", 40.0), ("N1", None), ("N2", None), ("N3", None), ("X", None)),
               {"A": pb(60), "B": pb(60), "N1": pb(70), "N2": pb(90), "N3": pb(70), "X": pb(20, "WONT_PLAY", "no audio")},
               labels={"N1": "b.mkv", "N2": "z.mkv", "N3": "a.mkv"})
    assert ids(out["ranking"]) == ["A", "B"] and [r["label"] for r in out["not_compared"]] == ["z.mkv", "a.mkv", "b.mkv"]
    assert ids(out["will_not_play"]) == ["X"]                                # a blocked file is blocked whether or not it was compared
    assert out["not_compared"][0]["quality_note"] == "no comparison data" and out["not_compared"][0]["device_score"] is None
    assert "device_rank" not in out["not_compared"][0]


def test_a_measured_loser_is_never_below_an_unmeasured_file_in_the_ranking():
    out = fuse(Q(("W", 40.0), ("N", None)), {"W": pb(10), "N": pb(100)})
    assert ids(out["ranking"]) == ["W"] and ids(out["not_compared"]) == ["N"]


def test_weights_and_the_crossing_point():
    playback_only = fuse(Q(("A", 100.0), ("B", 0.0)), {"A": pb(10), "B": pb(90)}, wq=0.0, wp=1.0)
    assert playback_only["ranking"][0]["id"] == "B" and playback_only["crossing"] == 0.0
    quality_only = fuse(Q(("A", 100.0), ("B", 0.0)), {"A": pb(10), "B": pb(90)}, wq=1.0, wp=0.0)
    assert quality_only["ranking"][0]["id"] == "A" and quality_only["crossing"] is None and quality_only["crossing_note"] is None
    forty_sixty = fuse(Q(("A", 70.0), ("B", 50.0)), {"A": pb(50), "B": pb(60)}, wq=0.4, wp=0.6)
    assert round(forty_sixty["crossing"], 1) == round(0.4 / 0.6 * 20, 1)
    assert fuse(Q(("A", 70.0)), {"A": pb(50)})["crossing"] is None            # one file: nothing to cross


def test_empty_input():
    assert fuse([], {}) == {"ranking": [], "will_not_play": [], "not_compared": [], "crossing": None, "crossing_note": None}


# ---- best player per device (Plan 2.5 C5) ----

from videosuite import fusion as _fusion                                    # noqa: E402
from videosuite.device_profile import get_player, load_profiles            # noqa: E402
from videosuite.fusion import BEST_PLAYER_MARGIN, _reasons, best_player    # noqa: E402
from videosuite.playback import evaluate                                    # noqa: E402
from vs_helpers import make_record                                          # noqa: E402

_TV = load_profiles()["sony_bravia_8_ii"]
_P81 = dict(profile=8, sub_profile="8.1", el_type="none", base_layer="hdr10", el_present=False)
_FEL = dict(profile=7, sub_profile="7 FEL", el_type="FEL", base_layer="hdr10", el_present=True)
_TRUEHD = ("truehd", 8, "Dolby TrueHD + Dolby Atmos", True, "atmos")
_DDP = ("eac3", 6, "Dolby Digital Plus + Dolby Atmos", False, "atmos")
_LABELS = {p["id"]: p["label"] for p in _TV["players"]}


def _tv_results(rec):
    return {p["id"]: evaluate(rec, _TV, p) for p in _TV["players"]}


def test_the_sony_has_three_players_and_the_margin_is_five():
    assert [p["id"] for p in _TV["players"]] == ["builtin_usb", "kodi", "just_player"]
    assert BEST_PLAYER_MARGIN == 5.0
    assert get_player(_TV, "just_player")["label"] == "Just Player on the TV (ExoPlayer based)"


def test_a_truehd_only_p81_file_is_recommended_on_just_player_because_the_default_will_not_play_it():
    res = _tv_results(make_record(name="F.mkv", dv=_P81, audio=[_TRUEHD]))
    assert (res["builtin_usb"]["verdict"], res["kodi"]["verdict"], res["just_player"]["verdict"]) == ("WONT_PLAY", "RISKY", "PLAYS_WELL")
    assert res["just_player"]["score"] == 90.0
    out = best_player(res, "builtin_usb", _LABELS)
    assert out["player"] == "just_player" and out["switch"] is True and out["default_player"] == "builtin_usb"
    assert out["label"] == "Just Player on the TV (ExoPlayer based)" and out["verdict"] == "PLAYS_WELL" and out["score"] == 90.0
    assert out["reason"].startswith("use Just Player on the TV (ExoPlayer based): the Sony USB media player (built-in) will not play it (")


def test_the_default_is_kept_when_no_other_player_is_clearly_better():
    res = _tv_results(make_record(name="F.mkv", audio=[_DDP]))                   # HDR10: built-in 88 with no range, the others 88 with a range
    assert res["builtin_usb"]["score"] == 88.0
    out = best_player(res, "builtin_usb", _LABELS)
    assert out["player"] == "builtin_usb" and out["switch"] is False
    assert out["reason"].endswith("no other player is clearly better for this file")
    assert out["reason"].startswith("Sony USB media player (built-in) (the default player): ")


def test_a_better_playback_score_in_the_same_class_switches_the_player():
    res = _tv_results(make_record(name="F.mkv", dv=_P81, audio=[_DDP]))
    assert (res["builtin_usb"]["score"], res["kodi"]["score"]) == (84.0, 94.0)
    out = best_player(res, "builtin_usb", _LABELS)
    assert out["player"] == "kodi" and out["switch"] is True
    assert out["reason"].startswith("use Kodi on the TV (Dolby Vision compatibility mode on): better playback score "
                                    "(94 vs 84 on the Sony USB media player (built-in);")


def test_a_p7_fel_file_prefers_kodi_with_a_verdict_reason():
    res = _tv_results(make_record(name="F.mkv", dv=_FEL, audio=[_TRUEHD, _DDP]))
    assert res["builtin_usb"]["verdict"] == "WONT_PLAY" and res["kodi"]["verdict"] == "PLAYS_WELL"
    assert res["just_player"]["verdict"] == "RISKY" and any(i["code"] == "hang_risk" for i in res["just_player"]["issues"])
    out = best_player(res, "builtin_usb", _LABELS)
    assert out["player"] == "kodi" and out["switch"] is True
    assert "the Sony USB media player (built-in) will not play it" in out["reason"] and "does not open Dolby Vision profile 7" in out["reason"]


def test_a_broken_picture_default_is_replaced_with_the_broken_picture_text():
    res = {"a": pb(90, hdr="HDR10", issues=[issue("playback may hang", "risk", "hang_risk")]), "b": pb(60)}
    out = best_player(res, "a", {"a": "Alpha", "b": "Beta"})
    assert out["player"] == "b" and out["reason"] == "use Beta: the Alpha shows a broken picture (playback may hang)"


def test_the_margin_keeps_the_default_below_five_points_and_switches_at_five():
    labels = {"d": "Def", "o": "Other"}
    kept = best_player({"d": pb(80), "o": pb(84)}, "d", labels)
    assert kept["player"] == "d" and kept["switch"] is False
    moved = best_player({"d": pb(80), "o": pb(85)}, "d", labels)
    assert moved["player"] == "o" and moved["switch"] is True and moved["reason"].startswith("use Other: better playback score (85 vs 80 on the Def;")


def test_a_better_class_beats_the_margin():
    out = best_player({"d": pb(88, "PLAYS_DEGRADED"), "o": pb(86)}, "d", {"d": "Def", "o": "Other"})
    assert out["player"] == "o" and out["reason"].startswith("use Other: it plays well while the Def plays with a loss (")


def test_subtitle_warnings_are_never_the_reason():
    pgs = _tv_results(make_record(name="F.mkv", dv=dict(_P81, sub_profile="8.4", base_layer="hlg"), audio=[_DDP], subtitles=["hdmv_pgs_subtitle"]))["builtin_usb"]
    codes = {i["code"] for i in pgs["issues"]}
    assert {"hdr_downgrade", "no_usable_subtitles"} <= codes
    assert _reasons(pgs)[0].startswith("Dolby Vision is not used on this player")
    assert not any("ubtitle" in r for r in _reasons(pgs))
    by_hand = {"issues": [issue("no usable subtitles", "warn", "no_usable_subtitles"), issue("Dolby Vision is not used on this player: x", "warn", "hdr_downgrade")]}
    assert _reasons(by_hand) == ["Dolby Vision is not used on this player: x"]
    only_sub = pb(80, issues=[issue("no usable subtitles", "warn", "no_usable_subtitles")])
    assert _reasons(only_sub) == []
    many = _tv_results(make_record(name="F.mkv", subtitles=["subrip"] * 39))["builtin_usb"]
    assert any(i["code"] == "many_subtitle_tracks" and i["severity"] == "info" for i in many["issues"])
    assert _reasons(many) == []
    assert _fusion._SUBTITLE_CODES == ("no_usable_subtitles", "many_subtitle_tracks")
    res = {"d": pb(0, "WONT_PLAY", issues=[issue("no usable subtitles", "warn", "no_usable_subtitles")]), "o": pb(80)}
    assert best_player(res, "d", {"d": "Def", "o": "Other"})["reason"] == "use Other: the Def will not play it (see the issues list)"


def test_the_weak_point_falls_back_to_an_uncertain_path_message():
    d = pb(80, issues=[issue("the picture path rests on inferred evidence only: x", "info", "hdr_uncertain")])
    out = best_player({"d": d, "o": pb(90)}, "d", {"d": "Def", "o": "Other"})
    assert out["reason"] == "use Other: better playback score (90 vs 80 on the Def; the picture path rests on inferred evidence only: x)"


# ---- best player: fix round 1 ----

def test_when_no_player_plays_the_file_the_default_is_kept_and_nothing_says_use_another():
    labels = {"d": "Def", "o": "Other"}
    for d_score, o_score in ((0, 20), (0, 0)):
        res = {"d": pb(d_score, "WONT_PLAY", issues=[issue("the TV cannot play this", "veto", "x")]),
               "o": pb(o_score, "WONT_PLAY", issues=[issue("the other cannot play this either", "veto", "x")])}
        out = best_player(res, "d", labels)
        assert out["player"] == "d" and out["switch"] is False and out["label"] == "Def" and out["verdict"] == "WONT_PLAY"
        assert out["reason"] == "no player on this device will play it (the TV cannot play this)"
        assert "use " not in out["reason"] and "default player" not in out["reason"]
    bare = {"d": pb(0, "WONT_PLAY"), "o": pb(0, "WONT_PLAY")}
    assert best_player(bare, "d", labels)["reason"] == "no player on this device will play it (see the issues list)"


def test_a_wont_play_default_still_switches_to_a_player_that_plays():
    res = {"d": pb(0, "WONT_PLAY", issues=[issue("no", "veto", "x")]), "o": pb(50, "RISKY")}
    out = best_player(res, "d", {"d": "Def", "o": "Other"})
    assert out["player"] == "o" and out["switch"] is True and out["reason"].startswith("use Other: the Def will not play it (")


def test_a_missing_default_never_says_the_best_is_the_default_player():
    out = best_player({"o": pb(80), "p": pb(70)}, "gone", {"o": "Other", "p": "P"})
    assert out["player"] == "o" and out["switch"] is True
    assert "default player" not in out["reason"] and out["reason"].startswith("use Other")


def test_rank_rows_carry_player_issues_for_the_answer_card():
    sub = issue("the embedded subtitles will not show", "info", "no_usable_subtitles")
    out = fuse(Q(("A", 80.0), ("B", 70.0)), {"A": pb(90, issues=[sub]), "B": pb(80)})
    row = next(r for r in out["ranking"] if r["id"] == "A")
    assert row["issues"] == [sub] and row["issues"] is not sub
    assert row["reasons"] == []                      # subtitle codes are still never a "why"
    assert next(r for r in out["ranking"] if r["id"] == "B")["issues"] == []
    blocked = fuse(Q(("A", 80.0)), {"A": pb(10, "WONT_PLAY", issues=[issue("fat32", "veto", "fat32_limit")])})
    assert blocked["will_not_play"][0]["issues"][0]["code"] == "fat32_limit"
