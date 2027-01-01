import math

import pytest

from videosuite.ranking import (demote_format_wins, equivalence_classes, head_to_head_conflicts, merge_pairs, pair_from_report,
                                pair_outcome, rank_quality)


def rep(winner, cls, s1, s2, stage=""):
    return {"comparison": {"winner": winner, "classification": cls, "video1_score": s1, "video2_score": s2, "decision_stage": stage}}


def P(winner, cls, s1, s2, stage="", mode=None):
    return pair_from_report(rep(winner, cls, s1, s2, stage), mode)


def test_pair_outcomes():
    assert pair_outcome(P("tie", "equivalence", 60.9, 60.9)) == 0.5
    assert math.isclose(pair_outcome(P("video2", "soft_preference", 60.9, 60.9)), 0.45)        # soft, no gap: 0.05
    assert math.isclose(pair_outcome(P("video1", "hard_win", 61.5, 55.5)), 0.8)                # 6 points of 10
    assert pair_outcome(P("video2", "hard_win", 46.7, 59.1)) == 0.0                            # 12.4 points: capped
    assert math.isclose(pair_outcome(P("video1", "hard_win", 50.0, 49.9)), 0.65)               # a hard win is never invisible


def test_a_hard_win_against_the_measurement_only_gets_the_floor():
    p = P("video1", "hard_win", 60.0, 70.0, stage="hard_rules")       # the rule winner measured 10 points LOWER
    assert pair_outcome(p) == 0.65                                    # today 1.0: the gap against the winner amplified the win
    assert pair_outcome(P("video2", "hard_win", 46.7, 59.1)) == 0.0   # gap in the winner's favour: unchanged
    assert math.isclose(pair_outcome(P("video1", "soft_preference", 50.0, 60.0)), 0.55)   # today 0.595
    rows = rank_quality(["A", "B"], {("A", "B"): p})
    assert [(r["id"], r["quality_score"], r["margin"]) for r in rows] == [("A", 65.0, 0.0), ("B", 35.0, 0.0)]


def test_the_rule_family_and_the_measured_scores_travel_with_the_pair():
    c = {"winner": "video1", "classification": "hard_win", "video1_score": 60.0, "video2_score": 70.0,
         "decision_stage": "hard_rules", "hard_rule_applied": "DYNAMIC_RANGE: DOLBY_VISION > HDR10"}
    p = pair_from_report({"comparison": c})
    assert p["rule"] == "DYNAMIC_RANGE" and (p["measured1"], p["measured2"]) == (60.0, 70.0)
    dvq = dict(c, hard_rule_applied="DV_QUALITY: 80/100 vs 40/100 (better)", video1_score=80.0, video2_score=40.0,
               axis_avg_score_v1=55.5, axis_avg_score_v2=61.0)
    q = pair_from_report({"comparison": dvq})
    assert q["rule"] == "DV_QUALITY" and (q["measured1"], q["measured2"]) == (55.5, 61.0)
    assert pair_from_report({"comparison": dict(dvq, axis_avg_score_v1=None)})["measured1"] is None
    old = {k: v for k, v in c.items() if k != "hard_rule_applied"}
    assert pair_from_report({"comparison": dict(old, decision_reasons=["DYNAMIC_RANGE"])})["rule"] == "DYNAMIC_RANGE"
    assert pair_from_report({"comparison": old})["rule"] is None                                      # an older report: unknown
    assert pair_from_report({"comparison": dict(c, hard_rule_applied="SOURCE_CLASS: REMUX > WEB_DL")})["rule"] == "SOURCE_CLASS"
    assert pair_from_report({"comparison": dict(c, hard_rule_applied="CODEC: x264 > x265@900kbps (min 1300)")})["rule"] == "CODEC"
    assert pair_from_report({"comparison": dict(c, decision_stage="weighted_scoring")})["rule"] is None
    assert pair_from_report({"comparison": dict(c, decision_stage="audio_tie_break")})["rule"] is None


def test_soft_preference_grows_with_the_gap_but_stays_below_the_hard_win_floor():
    outcomes = [pair_outcome(P("video1", "soft_preference", 50.0 + g, 50.0)) for g in (0, 5, 10, 19.9, 20, 40)]
    assert outcomes == sorted(outcomes)                                         # monotonic in the gap
    assert math.isclose(outcomes[0], 0.55) and math.isclose(outcomes[-1], 0.64)  # 0.05 .. 0.14 away from 0.5
    assert pair_outcome(P("video1", "soft_preference", 69.9, 50.0)) < 0.65       # below a hard win of gap 0.1
    assert math.isclose(pair_outcome(P("video1", "hard_win", 50.1, 50.0)), 0.65)
    assert pair_outcome(P("video1", "soft_preference", 69.9, 50.0)) < pair_outcome(P("video1", "hard_win", 50.1, 50.0))


def test_real_row_rush_hard_rules_with_class_tie_is_a_hard_win_for_video1():
    # e_drive_v3/Rush/HDT_REMUX_vs_ENCODE.json: winner video1 by a hard rule (DYNAMIC_RANGE), class "tie", the LOWER score
    p = P("video1", "tie", 52.28, 53.49, stage="hard_rules")
    assert p["classification"] == "hard_win" and p["decision_stage"] == "hard_rules"
    assert pair_outcome(p) >= 0.65
    assert equivalence_classes(["A", "B"], {("A", "B"): p}) == [["A"], ["B"]]


def test_real_row_troy_upscaled_dv_vs_open_matte_normalises_to_a_hard_win():
    # e_drive_troy/Troy/UPSCALED_DV_vs_OPEN_MATTE.json: winner video1, class soft_preference, decision_stage hard_rules, 62.66 vs 42.82
    p = P("video1", "soft_preference", 62.66, 42.82, stage="hard_rules")
    assert p["classification"] == "hard_win"                                   # the GUI's normaliser lets the stage decide
    assert pair_outcome(p) == 1.0                                              # 19.8 points: capped
    q = P("video1", "soft_preference", 62.66, 42.82, stage="weighted_scoring")
    assert q["classification"] == "soft_preference" and math.isclose(pair_outcome(q), 0.5 + 0.05 + 0.09 * 19.84 / 20)


def test_real_row_troy_open_matte_vs_av1_class_tie_with_a_winner_is_a_soft_preference():
    # e_drive_troy/Troy/OPEN_MATTE_vs_AV1_1080.json: winner video2, class "tie", weighted_scoring, 50.02 vs 61.37
    p = P("video2", "tie", 50.02, 61.37, stage="weighted_scoring")
    assert p["classification"] == "soft_preference"
    assert pair_outcome(p) < 0.5


def test_normalisation_rules_match_the_gui():
    assert P("tie", "equivalence", 60, 60)["classification"] == "equivalence"
    assert P("tie", "hard_win", 60, 60)["classification"] == "tie"              # a tie winner is a tie whatever the class says
    assert P("video1", "equivalence", 61, 60)["classification"] == "soft_preference"
    assert P("video1", "hard_win", 61, 60, stage="tie_break")["classification"] == "soft_preference"
    assert P("video1", "", 61, 60)["classification"] == "soft_preference"
    assert P("video1", "hard_win", 61, 60)["classification"] == "hard_win"
    assert P("video1", "x", 0, 100, stage="hard_rules")["classification"] == "soft_preference"   # never trust an unknown class
    assert P("video1", "x", 0, 100)["classification"] == "soft_preference"
    assert P("video1", "hard_win", 61, 60, mode="accurate")["mode"] == "accurate"
    assert P("video1", "hard_win", 61, 60, mode="warp")["mode"] is None


def test_report_with_missing_scores_is_a_tie_with_a_warning():
    p = pair_from_report({"comparison": {"winner": "video1", "classification": "hard_win", "video1_score": None, "video2_score": "n/a"}})
    assert p["winner"] == "tie" and p["warning"] and p["classification"] == "tie"
    assert pair_outcome(p) == 0.5
    nan = pair_from_report(rep("video1", "hard_win", float("nan"), 50.0))
    assert nan["winner"] == "tie" and nan["warning"]
    assert pair_from_report({})["winner"] == "tie" and pair_from_report({"comparison": None})["winner"] == "tie"


def test_rank_quality_orders_by_average_outcome():
    pairs = {("A", "B"): P("video1", "hard_win", 61, 51), ("A", "C"): P("video1", "hard_win", 61, 51), ("B", "C"): P("video1", "hard_win", 56, 52)}
    rows = rank_quality(["C", "B", "A"], pairs)
    assert [r["id"] for r in rows] == ["A", "B", "C"]
    assert rows[0]["quality_score"] == 100.0 and rows[2]["quality_score"] == 15.0
    assert [r["rank"] for r in rows] == [1, 2, 3]


def test_input_order_does_not_change_the_result():
    pairs = {("A", "B"): P("tie", "equivalence", 60, 60), ("A", "C"): P("tie", "equivalence", 60, 60), ("B", "C"): P("tie", "equivalence", 60, 60)}
    sizes = {"A": 30, "B": 20, "C": 20}
    a = rank_quality(["A", "B", "C"], pairs, sizes)
    b = rank_quality(["C", "A", "B"], pairs, sizes)
    assert [r["id"] for r in a] == [r["id"] for r in b] == ["B", "C", "A"]     # all tied: smaller file first, then id


def test_final_tie_break_is_the_label_not_the_id_hash():
    sizes = {"h1": 5, "h2": 5}
    rows = rank_quality(["h1", "h2"], {}, sizes, labels={"h1": "B.mkv", "h2": "A.mkv"})
    assert [r["id"] for r in rows] == ["h2", "h1"]
    assert [r["id"] for r in rank_quality(["h2", "h1"], {}, sizes, labels={"h1": "B.mkv", "h2": "A.mkv"})] == ["h2", "h1"]


def test_margin_breaks_equal_scores_before_size():
    pairs = {("A", "C"): P("video1", "hard_win", 62, 50), ("B", "D"): P("video1", "hard_win", 80, 50)}   # both winners score 100
    rows = rank_quality(["A", "B", "C", "D"], pairs, {"A": 1, "B": 100, "C": 1, "D": 100})
    assert [r["id"] for r in rows] == ["B", "A", "C", "D"]                     # bigger margin first, although B is the bigger file


def test_single_file_two_identical_files_and_missing_pairs():
    assert rank_quality(["X"], {})[0]["quality_score"] is None and rank_quality(["X"], {})[0]["rank"] == 1
    two = rank_quality(["A", "B"], {("A", "B"): P("tie", "equivalence", 60, 60)})
    assert [r["quality_score"] for r in two] == [50.0, 50.0]
    partial = rank_quality(["A", "B", "C"], {("A", "B"): P("video1", "hard_win", 61, 51)})
    by = {r["id"]: r for r in partial}
    assert by["C"]["games"] == 0 and by["C"]["quality_score"] is None and by["C"]["rank"] == 3      # no data ranks last


def test_pair_given_in_either_order_is_the_same_for_the_second_file():
    pairs = {("B", "A"): P("video2", "hard_win", 51, 61)}                      # A is the second file and wins
    rows = rank_quality(["A", "B"], pairs)
    assert rows[0]["id"] == "A" and rows[0]["quality_score"] == 100.0


def test_both_orders_of_one_pair_count_once_and_the_accurate_report_wins():
    fast = P("video1", "hard_win", 61, 51, mode="fast")                        # A beats B in the fast run
    accurate = P("video2", "hard_win", 51, 61, mode="accurate")                # (B, A) accurate run: A (second file) wins too
    both = {("A", "B"): fast, ("B", "A"): accurate}
    assert len(merge_pairs(both)) == 1
    rows = rank_quality(["A", "B"], both)
    assert next(r for r in rows if r["id"] == "A")["games"] == 1
    flipped = {("A", "B"): P("video2", "hard_win", 51, 61, mode="fast"), ("B", "A"): P("video2", "hard_win", 51, 61, mode="accurate")}
    top = rank_quality(["A", "B"], flipped)[0]
    assert top["id"] == "A"                                                    # accurate says A (second file of (B, A)) wins
    assert list(merge_pairs(flipped)) == [("B", "A")]


def test_same_mode_pairs_prefer_the_newest_and_the_result_ignores_input_order():
    old = dict(P("video1", "hard_win", 60, 50, mode="fast"), mtime=100.0)
    new = dict(P("video2", "hard_win", 50, 60, mode="fast"), mtime=200.0)
    one = merge_pairs([("A", "B", old), ("A", "B", new)])
    two = merge_pairs([("A", "B", new), ("A", "B", old)])
    assert one == two and one[("A", "B")] is new
    unknown = merge_pairs([("A", "B", P("video1", "hard_win", 60, 50)), ("B", "A", P("video1", "hard_win", 60, 50, mode="fast"))])
    assert list(unknown) == [("B", "A")]                                       # a known mode beats an unknown one
    assert merge_pairs([("A", "A", old)]) == {}                                # a file is never paired with itself


def test_equivalence_classes_need_every_member_tied():
    pairs = {("A", "B"): P("tie", "equivalence", 60, 60), ("B", "C"): P("tie", "tie", 60, 60), ("A", "C"): P("video1", "hard_win", 60, 50)}
    assert equivalence_classes(["A", "B", "C"], pairs) == [["A", "B"], ["C"]]       # never [A, B, C]
    assert equivalence_classes(["C", "B", "A"], pairs) == [["A", "B"], ["C"]]
    # QA round 3 (EF): a plain tie is the same picture only with stored zero-win counts (every compared axis tied);
    # a report that does not say how the axes came out is even, never "the same picture".
    def same(cls):
        r = rep("tie", cls, 60, 60)
        r["comparison"].update(video1_wins=0, video2_wins=0, ties=8)
        return pair_from_report(r)
    all_tied = {("A", "B"): same("tie"), ("B", "C"): same("tie"), ("A", "C"): P("tie", "equivalence", 60, 60)}
    assert equivalence_classes(["A", "B", "C"], all_tied) == [["A", "B", "C"]]
    assert equivalence_classes(["A", "B", "C", "D"], {**all_tied, ("C", "D"): P("video1", "hard_win", 60, 50)}) == [["A", "B", "C"], ["D"]]
    assert equivalence_classes([], {}) == []


def hard(rule, winner, m1, m2, s1=None, s2=None):
    """A hard-rule pair of the given rule family; ``s1``/``s2`` are the report scores (default: the measured values)."""
    return dict(P(winner, "hard_win", m1 if s1 is None else s1, m2 if s2 is None else s2, stage="hard_rules"),
                rule=rule, measured1=m1, measured2=m2)


def test_a_format_win_between_files_that_look_the_same_becomes_a_soft_preference_for_the_better_measurement():
    pairs = {("A", "B"): hard("DYNAMIC_RANGE", "video1", 60.0, 70.0)}
    out, demoted = demote_format_wins(pairs, {"A": "hdr10", "B": "hdr10"})
    p = out[("A", "B")]
    assert p["winner"] == "video2" and p["classification"] == "soft_preference"
    assert p["score1"] == 60.0 and p["score2"] == 70.0 and p["demoted_from"] == "DYNAMIC_RANGE"
    assert demoted == [{"a": "A", "b": "B", "rule": "DYNAMIC_RANGE", "shown_as": "hdr10", "measured": [60.0, 70.0], "winner": "B"}]
    assert [(r["id"], r["quality_score"]) for r in rank_quality(["A", "B"], out)] == [("B", 59.5), ("A", 40.5)]
    assert pairs[("A", "B")]["classification"] == "hard_win"                      # the input is not modified


@pytest.mark.parametrize("effective, pair", [
    ({"A": "dolby_vision", "B": "hdr10"}, hard("DYNAMIC_RANGE", "video1", 60.0, 70.0)),        # the player shows the difference
    ({"A": "broken", "B": "broken"}, hard("DYNAMIC_RANGE", "video1", 60.0, 70.0)),
    ({"A": None, "B": None}, hard("DYNAMIC_RANGE", "video1", 60.0, 70.0)),
    ({}, hard("DYNAMIC_RANGE", "video1", 60.0, 70.0)),
    ({"A": "hdr10", "B": "hdr10"}, hard("SOURCE_CLASS", "video1", 60.0, 70.0)),               # not a format rule
    ({"A": "hdr10", "B": "hdr10"}, hard(None, "video1", 60.0, 70.0)),                         # an older report: rule unknown
    ({"A": "dolby_vision", "B": "dolby_vision"}, hard("DV_QUALITY", "video1", 55.5, 61.0)),   # both shown as Dolby Vision
    ({"A": "hdr10", "B": "hdr10"}, P("video1", "soft_preference", 60.0, 70.0)),
    ({"A": "hdr10", "B": "hdr10"}, P("tie", "tie", 60.0, 60.0)),
])
def test_format_wins_that_the_player_can_show_or_cannot_judge_are_not_demoted(effective, pair):
    pairs = {("A", "B"): pair}
    out, demoted = demote_format_wins(pairs, effective)
    assert out[("A", "B")] is pair and demoted == []


def test_dv_quality_between_files_shown_the_same_uses_the_axis_scores_and_ties_inside_the_gap():
    eff = {"A": "hdr10", "B": "hdr10"}
    out, demoted = demote_format_wins({("A", "B"): hard("DV_QUALITY", "video1", 55.5, 61.0, s1=80.0, s2=40.0)}, eff)
    assert out[("A", "B")]["winner"] == "video2" and out[("A", "B")]["classification"] == "soft_preference"
    assert demoted[0]["measured"] == [55.5, 61.0] and demoted[0]["winner"] == "B" and demoted[0]["rule"] == "DV_QUALITY"
    out, demoted = demote_format_wins({("A", "B"): hard("DV_QUALITY", "video1", 60.0, 60.6)}, eff)
    assert out[("A", "B")]["winner"] == "tie" and out[("A", "B")]["classification"] == "tie" and demoted[0]["winner"] is None
    out, demoted = demote_format_wins({("A", "B"): hard("DV_QUALITY", "video1", None, 61.0, s1=80.0, s2=40.0)}, eff)
    assert out[("A", "B")]["winner"] == "tie" and demoted[0]["measured"] == [None, 61.0] and demoted[0]["winner"] is None


def test_demotion_does_not_depend_on_the_order_of_the_pair():
    eff = {"A": "hdr10", "B": "hdr10"}
    ab, _ = demote_format_wins({("A", "B"): hard("DYNAMIC_RANGE", "video1", 60.0, 70.0)}, eff)
    ba, _ = demote_format_wins({("B", "A"): hard("DYNAMIC_RANGE", "video2", 70.0, 60.0)}, eff)
    scores = lambda pairs: sorted((r["id"], r["quality_score"]) for r in rank_quality(["A", "B"], pairs))
    assert scores(ab) == scores(ba) == [("A", 40.5), ("B", 59.5)]


def test_quality_scores_are_relative_to_the_compared_set_and_conflicts_are_reported():
    ab = P("video1", "hard_win", 60.5, 60.0, stage="hard_rules")                 # A beats B: 0.65
    assert [(r["id"], r["quality_score"]) for r in rank_quality(["A", "B"], {("A", "B"): ab})] == [("A", 65.0), ("B", 35.0)]
    pairs = {("A", "B"): ab, ("A", "C"): P("video1", "soft_preference", 60.0, 60.0),
             ("B", "C"): P("video1", "hard_win", 70.0, 55.0, stage="hard_rules")}
    three = rank_quality(["A", "B", "C"], pairs)
    assert [(r["id"], r["quality_score"]) for r in three] == [("B", 67.5), ("A", 60.0), ("C", 22.5)]
    assert head_to_head_conflicts(three, pairs) == [{"winner": "A", "ranked_above": "B"}]


def test_no_conflict_when_the_order_agrees_with_every_decided_pair_and_ties_are_ignored():
    pairs = {("A", "B"): P("video1", "hard_win", 60.5, 60.0, stage="hard_rules"), ("A", "C"): P("tie", "tie", 60.0, 60.0)}
    assert head_to_head_conflicts(rank_quality(["A", "B", "C"], pairs), pairs) == []
    assert head_to_head_conflicts(rank_quality(["A", "B", "Z"], pairs), pairs) == []          # an unranked/unknown id is skipped
    assert head_to_head_conflicts([], pairs) == []


@pytest.mark.parametrize("winner_class, loser_class, demoted", [
    ("hdr10", "hdr10plus", True),            # the player shows the rule winner BELOW the loser
    ("sdr", "hlg", True),
    ("hdr10", "hdr10", True),                # equal: unchanged behaviour
    ("dolby_vision", "hdr10plus", False),    # the winner is shown above the loser: the format advantage is real here
    ("dolby_vision", "hdr10", False),
    ("hdr10plus", "hdr10", False),
    ("hdr10", "sdr", False),
    ("hdr10", "broken", False),              # broken and unknown classes are never demoted
    ("broken", "hdr10", False),
    ("hdr10", "weird", False),
    ("hdr10", None, False),
])
def test_a_format_win_is_demoted_when_the_player_does_not_show_the_winners_advantage(winner_class, loser_class, demoted):
    pair = hard("DYNAMIC_RANGE", "video1", 60.0, 70.0)                                    # A is the rule winner, measured lower
    out, got = demote_format_wins({("A", "B"): pair}, {"A": winner_class, "B": loser_class})
    assert bool(got) is demoted
    assert (out[("A", "B")]["classification"] == "soft_preference") is demoted
    if demoted:
        assert got[0]["winner"] == "B" and got[0]["shown_as"] == winner_class


def test_the_demotion_of_a_win_shown_lower_does_not_depend_on_the_pair_order_or_the_input_order():
    eff = {"A": "hdr10", "B": "hdr10plus", "C": "hdr10plus"}
    ab = hard("DYNAMIC_RANGE", "video1", 60.0, 70.0)
    ba = hard("DYNAMIC_RANGE", "video2", 70.0, 60.0)
    scores = lambda pairs: sorted((r["id"], r["quality_score"]) for r in rank_quality(["A", "B"], pairs))
    assert scores(demote_format_wins({("A", "B"): ab}, eff)[0]) == scores(demote_format_wins({("B", "A"): ba}, eff)[0])         == [("A", 40.5), ("B", 59.5)]
    items = [("A", "B", ab), ("B", "A", ba)]                                              # the same pair twice, either order
    for order in (items, items[::-1]):
        out, got = demote_format_wins(order, eff)
        assert len(out) == 1 and len(got) == 1 and got[0]["winner"] == "B"
