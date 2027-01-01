"""QA round 3, A01: a tie-break never manufactures a measured picture difference in the ranking.

Inputs are the archived Full reports (tests/unit/fixtures/qa3_full_pairs.json, filenames replaced). Expected numbers are
worked out here from the ranking's published scale (a hard win moves at least 0.15 from 0.5), never read back from it.
"""

import copy
import itertools
import json
from pathlib import Path

import pytest

from videosuite import cli
from videosuite.fusion import fuse
from videosuite.ranking import equivalence_classes, head_to_head_conflicts, merge_pairs, pair_from_report, pair_outcome, rank_quality
from vs_helpers import make_record

FIXTURE = Path(__file__).parent / "fixtures" / "qa3_full_pairs.json"
ARCHIVED = json.loads(FIXTURE.read_text(encoding="utf-8"))
NAMES = {"BYNDR-vs-BTM": ("BYNDR", "BTM"), "BYNDR-vs-ETHEL": ("BYNDR", "ETHEL"), "BTM-vs-ETHEL": ("BTM", "ETHEL")}
IDS = ["BYNDR", "BTM", "ETHEL"]


def archived_items():
    return [(a, b, pair_from_report(ARCHIVED[key])) for key, (a, b) in NAMES.items()]


def reversed_report(report):
    """The same comparison with the two files swapped (what the engine writes for B-vs-A)."""
    r = copy.deepcopy(report)
    r["video1"], r["video2"] = r["video2"], r["video1"]
    c = r["comparison"]
    swap = {"video1": "video2", "video2": "video1"}
    c["winner"] = swap.get(c["winner"], c["winner"])
    for k1, k2 in (("video1_score", "video2_score"), ("axis_avg_score_v1", "axis_avg_score_v2"), ("video1_wins", "video2_wins")):
        c[k1], c[k2] = c.get(k2), c.get(k1)
    return r


def rows_by_id(rows):
    return {r["id"]: r for r in rows}


def comparison(winner, stage, s1, s2, rule="", cls="soft_preference", **extra):
    c = {"winner": winner, "classification": cls, "decision_stage": stage, "video1_score": s1, "video2_score": s2,
         "hard_rule_applied": rule}
    c.update(extra)
    return {"comparison": c}


# EF: "the same picture" needs the result to say every compared axis tied (picture_same, or stored zero-win counts).
ZERO = {"video1_wins": 0, "video2_wins": 0, "ties": 9}


# ---- the archived set ----

def test_tie_break_pair_is_a_picture_tie_with_a_separate_preference():
    p = pair_from_report(ARCHIVED["BYNDR-vs-BTM"])
    assert p["picture_tie"] is True
    assert p["preference"] == "video1" and p["preference_rule"] == "CONTAINER: MKV > MP4"
    assert pair_outcome(p) == 0.5                                     # HEAD: 0.55, a 5 point "picture" gap from the container
    rule_pair = pair_from_report(ARCHIVED["BYNDR-vs-ETHEL"])         # a format hard rule is not a tie-break
    assert rule_pair["picture_tie"] is False and rule_pair["preference"] is None and pair_outcome(rule_pair) == 0.65


def test_archived_set_ranks_same_picture_together_and_keeps_mkv_first_by_preference():
    rows = rank_quality(IDS, {(a, b): p for a, b, p in archived_items()})
    by = rows_by_id(rows)
    # independent: tie 0.5; DV over SDR hard win with a gap under 1 point gets the 0.15 floor = 0.65 (0.35 for the loser)
    assert by["BYNDR"]["quality_score"] == pytest.approx(100 * (0.5 + 0.65) / 2)      # 57.5 (HEAD 60.0)
    assert by["BTM"]["quality_score"] == pytest.approx(100 * (0.5 + 0.65) / 2)        # 57.5 (HEAD 55.0)
    assert by["ETHEL"]["quality_score"] == pytest.approx(100 * (0.35 + 0.35) / 2)     # 35.0
    assert [r["id"] for r in rows] == ["BYNDR", "BTM", "ETHEL"]
    # the MP4 has the larger measured margin against ETHEL (a different run): it must not outrank the preference
    assert by["BTM"]["margin"] > by["BYNDR"]["margin"]
    assert (by["BYNDR"]["preference_wins"], by["BYNDR"]["preference_losses"]) == (1, 0)
    assert (by["BTM"]["preference_wins"], by["BTM"]["preference_losses"]) == (0, 1)
    assert by["BYNDR"]["same_picture_as"] == ["BTM"] and by["BTM"]["same_picture_as"] == ["BYNDR"] and by["ETHEL"]["same_picture_as"] == []
    assert (by["BYNDR"]["picture_ties"], by["BTM"]["picture_ties"], by["ETHEL"]["picture_ties"]) == (1, 1, 0)
    assert by["BYNDR"]["preference_share"] == 100.0 and by["BTM"]["preference_share"] == 0.0 and by["ETHEL"]["preference_share"] is None
    assert by["BYNDR"]["preferences"] == [{"other": "BTM", "preferred": True, "rule": "CONTAINER: MKV > MP4", "stage": "tie_break",
                                           "picture": "same"}]
    assert by["BTM"]["preferences"] == [{"other": "BYNDR", "preferred": False, "rule": "CONTAINER: MKV > MP4", "stage": "tie_break",
                                         "picture": "same"}]
    assert equivalence_classes(IDS, {(a, b): p for a, b, p in archived_items()}) == [["BTM", "BYNDR"], ["ETHEL"]]
    assert head_to_head_conflicts(rows, {(a, b): p for a, b, p in archived_items()}) == []


def test_reversed_inputs_and_every_order_give_the_same_ranking():
    base = rank_quality(IDS, {(a, b): p for a, b, p in archived_items()})
    flipped = [(b, a, pair_from_report(reversed_report(ARCHIVED[key]))) for key, (a, b) in NAMES.items()]
    assert flipped[0][2]["picture_tie"] and flipped[0][2]["preference"] == "video2"
    for items in (archived_items(), flipped):
        for order in itertools.permutations(items):
            for ids in itertools.permutations(IDS):
                assert rank_quality(list(ids), merge_pairs(list(order))) == base


def test_confidence_number_never_changes_the_ranking():
    """The ranking reads the decision fields, not the confidence (E1 exports 0 for a picture tie, older reports 50 or 55).

    EF: the basis values are the ones the engine writes for this 0-0 tie-break pair (picture_same) or none (older
    reports); a 'measured_picture' basis on a tie-break stage is a combination the engine never writes.
    """
    base = rank_quality(IDS, {(a, b): p for a, b, p in archived_items()})
    for conf, basis in ((0.0, "picture_same"), (50.0, None), (55.0, None), (99.0, "picture_same")):
        items = []
        for key, (a, b) in NAMES.items():
            rep = copy.deepcopy(ARCHIVED[key])
            rep["comparison"]["confidence_score"] = conf
            if basis and key == "BYNDR-vs-BTM":
                rep["comparison"]["confidence_basis"] = basis
            items.append((a, b, pair_from_report(rep)))
        assert rank_quality(IDS, merge_pairs(items)) == base


# ---- shapes ----

def test_identical_items_are_the_same_picture_with_no_preference():
    for rep in (comparison("tie", "tie_break", 60.0, 60.0, cls="tie", **ZERO), comparison("tie", "equivalence_override", 60.0, 60.0, cls="equivalence"),
                comparison("tie", "axis_scoring", 60.0, 60.0, cls="tie", confidence_basis="picture_same", **ZERO)):
        p = pair_from_report(rep)
        assert p["picture_tie"] is True and p["preference"] is None and pair_outcome(p) == 0.5
        by = rows_by_id(rank_quality(["A", "B"], {("A", "B"): p}))
        assert by["A"]["quality_score"] == by["B"]["quality_score"] == 50.0
        assert by["A"]["preference_share"] == by["B"]["preference_share"] == 50.0
        assert (by["A"]["preference_wins"], by["A"]["preference_losses"], by["A"]["preferences"]) == (0, 0, [])
        assert equivalence_classes(["A", "B"], {("A", "B"): p}) == [["A", "B"]]


def test_audio_tie_break_is_a_picture_tie_with_an_audio_preference():
    p = pair_from_report(comparison("video2", "audio_tie_break", 58.0, 58.0, decision_reasons=["AUDIO_QUALITY"], **ZERO))
    assert p["picture_tie"] and p["preference"] == "video2" and p["preference_rule"] == "AUDIO_QUALITY" and pair_outcome(p) == 0.5
    rows = rank_quality(["A", "B"], {("A", "B"): p})
    assert [r["id"] for r in rows] == ["B", "A"] and rows[0]["quality_score"] == rows[1]["quality_score"] == 50.0


def test_multi_way_picture_tie_orders_by_preference_then_size_then_label():
    pairs = {("A", "B"): pair_from_report(comparison("tie", "tie_break", 60.0, 60.0, cls="tie", **ZERO)),
             ("A", "C"): pair_from_report(comparison("video1", "tie_break", 60.0, 60.0, "CONTAINER: MKV > MP4", **ZERO)),
             ("C", "B"): pair_from_report(comparison("video2", "tie_break", 60.0, 60.0, "CONTAINER: MKV > MP4", **ZERO))}
    sizes = {"A": 9, "B": 5, "C": 1}
    for ids in itertools.permutations(["A", "B", "C"]):
        rows = rank_quality(list(ids), pairs, sizes)
        assert [r["id"] for r in rows] == ["B", "A", "C"]                 # A and B preferred once each: smaller file first
        assert all(r["quality_score"] == 50.0 for r in rows)
    by = rows_by_id(rows)
    assert by["C"]["preference_share"] == 0.0 and by["A"]["preference_share"] == by["B"]["preference_share"] == 75.0
    assert equivalence_classes(["A", "B", "C"], pairs) == [["A", "B", "C"]]


def test_missing_measurements_still_count_even_but_are_never_called_the_same_picture():
    no_scores = pair_from_report(comparison("video1", "tie_break", None, None, "CONTAINER: MKV > MP4"))
    assert no_scores["winner"] == "tie" and no_scores["warning"] and pair_outcome(no_scores) == 0.5
    assert no_scores["picture_tie"] is False and no_scores["preference"] is None
    tie_no_scores = pair_from_report(comparison("tie", "tie_break", None, 60.0, cls="tie"))
    assert tie_no_scores["picture_tie"] is False and pair_outcome(tie_no_scores) == 0.5
    for p in (no_scores, tie_no_scores):
        by = rows_by_id(rank_quality(["A", "B"], {("A", "B"): p}))
        assert by["A"]["quality_score"] == 50.0 and by["A"]["same_picture_as"] == [] and by["A"]["picture_ties"] == 0
        assert by["A"]["preference_share"] is None
        assert equivalence_classes(["A", "B"], {("A", "B"): p}) == [["A"], ["B"]]


def test_older_reports_keep_their_behaviour():
    old_soft = pair_from_report(comparison("video1", "", 60.9, 60.9))       # no stage: nothing says the pictures tied
    assert old_soft["picture_tie"] is False and pair_outcome(old_soft) == pytest.approx(0.55)
    weighted = pair_from_report(comparison("video1", "weighted_scoring", 70.0, 60.0))
    assert weighted["picture_tie"] is False and weighted["preference"] is None


# ---- fusion: same picture wording and the Sony MP4 ----

def _pb(score, verdict="PLAYS_WELL"):
    return {"score": score, "verdict": verdict, "score_range": [score, score], "effective_hdr": "Dolby Vision", "effective_audio": "EAC3 6ch",
            "evidence": "forum", "issues": [], "hints": []}


def test_same_picture_crossing_note_and_why_say_playback_decides():
    rows = rank_quality(IDS, {(a, b): p for a, b, p in archived_items()})
    out = fuse(rows, {"BYNDR": _pb(70), "BTM": _pb(90), "ETHEL": _pb(80)}, labels={i: f"{i}.file" for i in IDS})
    ranking = out["ranking"]
    assert [r["id"] for r in ranking][:2] == ["BTM", "BYNDR"]          # the Sony MP4 can still come first when playback favours it
    assert ranking[0]["same_picture_as"] == ["BYNDR"] and ranking[0]["preference_share"] == 0.0
    why = ranking[0]["why"]
    assert "measure the same picture" in why and "leads on picture" not in why and "quality" not in why
    note = out["crossing_note"]
    assert "same picture" in note and "leads on picture" not in note and out["crossing"] == 0.0
    mkv_first = fuse(rows, {"BYNDR": _pb(90), "BTM": _pb(90), "ETHEL": _pb(80)})
    assert [r["id"] for r in mkv_first["ranking"]][:2] == ["BYNDR", "BTM"]   # equal playback: the MKV preference keeps it first
    assert "same picture" in mkv_first["crossing_note"]


def test_ranking_shares_are_not_called_picture_quality_in_fusion_text():
    rows = rank_quality(IDS, {(a, b): p for a, b, p in archived_items()})
    out = fuse(rows, {"BYNDR": _pb(90), "BTM": _pb(60), "ETHEL": _pb(100)}, labels={i: f"{i}.file" for i in IDS})
    assert [r["id"] for r in out["ranking"]] == ["BYNDR", "ETHEL", "BTM"]
    texts = [r["why"] for r in out["ranking"] if r["why"]] + [out["crossing_note"]]
    assert texts and all("leads on picture" not in t and "picture quality" not in t for t in texts)
    assert any("ranking share" in t for t in texts)


# ---- the rank command ----

def _write(folder, name, report, n1, n2):
    rep = copy.deepcopy(report)
    rep["video1"]["filename"], rep["video2"]["filename"] = n1, n2
    folder.mkdir(exist_ok=True)
    (folder / name).write_text(json.dumps(rep), encoding="utf-8")


def test_rank_json_carries_picture_tie_preference_fields_and_the_scale(tmp_path, capsys):
    names = {"BYNDR": "BYNDR.mkv", "BTM": "BTM.mp4", "ETHEL": "ETHEL.mkv"}
    paths = {}
    for i, n in names.items():
        d = tmp_path / i
        d.mkdir()
        (d / n).write_bytes(b"x")
        paths[i] = str(d / n)
    reports = tmp_path / "reports"
    for key, (a, b) in NAMES.items():
        _write(reports, f"{key}.json", ARCHIVED[key], names[a], names[b])
    table = {paths[i]: make_record(name=paths[i], size_bytes=n) for n, i in enumerate(IDS, 1)}
    argv = ["rank", *paths.values(), "--reports", str(reports), "--device", "sony_bravia_8_ii", "--player", "builtin_usb"]
    assert cli.main(argv + ["--json"], build_fn=lambda p: table[p]) == 0
    doc = json.loads(capsys.readouterr().out)
    q = {r["label"]: r for r in doc["quality"]}
    assert [r["label"] for r in doc["quality"]] == ["BYNDR.mkv", "BTM.mp4", "ETHEL.mkv"]
    assert q["BYNDR.mkv"]["quality_score"] == q["BTM.mp4"]["quality_score"] == 57.5
    assert q["BYNDR.mkv"]["same_picture_as"] == ["BTM.mp4"] and q["BTM.mp4"]["same_picture_as"] == ["BYNDR.mkv"]
    assert q["BYNDR.mkv"]["preferences"] == [{"other": "BTM.mp4", "preferred": True, "rule": "CONTAINER: MKV > MP4", "stage": "tie_break",
                                              "picture": "same"}]
    assert sorted(sorted(g) for g in doc["same_picture_groups"]) == [["BTM.mp4", "BYNDR.mkv"], ["ETHEL.mkv"]]
    scale = doc["share_scale"]
    assert scale["even"] == 50.0 and scale["picture_tie_points"] == 0.0 and scale["relative_to_this_set"] is True
    assert scale["soft_preference_points"] == [5.0, 14.0] and scale["hard_win_points"] == [15.0, 50.0]
    dev = doc["devices"]["sony_bravia_8_ii/builtin_usb"]
    row = {r["label"]: r for r in dev["ranking"]}
    assert row["BTM.mp4"]["same_picture_as"] == ["BYNDR.mkv"] and row["BTM.mp4"]["preference_share"] == 0.0
    assert row["BYNDR.mkv"]["preferences"][0]["other"] == "BTM.mp4"
    assert cli.main(argv, build_fn=lambda p: table[p]) == 0
    text = capsys.readouterr().out
    assert "Quality (device-neutral)" not in text and "leads on picture" not in text
    assert "Ranking share (device-neutral" in text
    assert "same picture: BTM.mp4 = BYNDR.mkv" in text or "same picture: BYNDR.mkv = BTM.mp4" in text
    assert "preference (pictures measure the same): BYNDR.mkv over BTM.mp4 (CONTAINER: MKV > MP4)" in text


def test_a_format_win_demoted_to_even_on_a_player_is_never_called_the_same_picture():
    from videosuite.ranking import demote_format_wins
    pair = pair_from_report(ARCHIVED["BYNDR-vs-ETHEL"])                 # DV over SDR, measured axis averages 0.03 apart
    out, demoted = demote_format_wins({("BYNDR", "ETHEL"): pair}, {"BYNDR": "hdr10", "ETHEL": "hdr10"})
    p = out[("BYNDR", "ETHEL")]
    assert demoted and p["winner"] == "tie" and pair_outcome(p) == 0.5 and p["picture_tie"] is False
    by = rows_by_id(rank_quality(["BYNDR", "ETHEL"], out))
    assert by["BYNDR"]["same_picture_as"] == [] and equivalence_classes(["BYNDR", "ETHEL"], out) == [["BYNDR"], ["ETHEL"]]


# ---- E4: a format rule is explained apart from measured wins ----

def _rule_expected_archived():
    # EF, independent: both archived pairs stored 0 axis wins for the DV file and 2 for ETHEL, so the measured pictures
    # favoured ETHEL (the same lean the pair's own report states). The weighted scores (BYNDR 56.3508 vs 55.9393, BTM
    # 56.3882 vs 55.7756) are a separate fact: score_gap.
    rule = "DYNAMIC_RANGE: DOLBY_VISION > SDR"

    # FIX2 (NEW-1): each entry also carries the lean's basis (picture checks won by the rule's winner and loser, and
    # even) and the two measured picture scores, so every sentence can say both.
    def entry(key, other):
        c = ARCHIVED[key]["comparison"]
        return {"other": other, "rule": rule, "picture_lean": "ETHEL",
                "score_gap": round(abs(c["video1_score"] - c["video2_score"]), 4),
                "picture_checks": {"winner": 0, "loser": 2, "even": 6},
                "picture_scores": {"winner": round(c["video1_score"], 4), "loser": round(c["video2_score"], 4)}}
    return {"BYNDR": ([entry("BYNDR-vs-ETHEL", "ETHEL")], []),
            "BTM": ([entry("BTM-vs-ETHEL", "ETHEL")], []),
            "ETHEL": ([], [entry("BTM-vs-ETHEL", "BTM"), entry("BYNDR-vs-ETHEL", "BYNDR")])}


def _norm(rows):
    return {i: (r["rule_wins"], sorted(r["rule_losses"], key=lambda x: x["other"])) for i, r in rows_by_id(rows).items()}


def test_rule_wins_and_losses_on_the_archived_set():
    rows = rank_quality(IDS, {(a, b): p for a, b, p in archived_items()})
    assert _norm(rows) == _rule_expected_archived()
    # the container tie-break pair is a preference, never a rule win
    by = rows_by_id(rows)
    assert all(w["other"] != "BTM" for w in by["BYNDR"]["rule_wins"])


def test_rule_wins_survive_reversed_inputs_and_every_order():
    flipped = [(b, a, pair_from_report(reversed_report(ARCHIVED[key]))) for key, (a, b) in NAMES.items()]
    for items in (archived_items(), flipped):
        for order in itertools.permutations(items):
            assert _norm(rank_quality(IDS, merge_pairs(list(order)))) == _rule_expected_archived()


def test_picture_lean_names_the_file_the_pictures_favoured():
    """EF: the lean is the result's own picture leader (its axis counts for a rule pick), never the weighted-score gap."""
    rule = "DYNAMIC_RANGE: DOLBY_VISION > SDR"
    for wins, s1, s2, lean in (((2, 0), 60.0, 55.0, "A"), ((0, 2), 60.0, 55.0, "B"), ((0, 0), 60.0, 59.5, "same"),
                               ((1, 1), 60.0, 61.5, "even"), ((0, 1), 60.0, 59.9, "B")):
        p = pair_from_report(comparison("video1", "hard_rules", s1, s2, rule, cls="hard_win",
                                        video1_wins=wins[0], video2_wins=wins[1], ties=8 - sum(wins)))
        row = rows_by_id(rank_quality(["A", "B"], {("A", "B"): p}))
        entry = {"rule": rule, "picture_lean": lean, "score_gap": round(abs(s1 - s2), 4),     # FIX2: basis and scores
                 "picture_checks": {"winner": wins[0], "loser": wins[1], "even": 8 - sum(wins)},
                 "picture_scores": {"winner": s1, "loser": s2}}
        assert row["A"]["rule_wins"] == [dict(entry, other="B")]
        assert row["B"]["rule_losses"] == [dict(entry, other="A")] and row["B"]["rule_wins"] == []


def test_picture_lean_is_null_when_the_scores_are_missing():
    rule = "DV_QUALITY: A > B"
    p = pair_from_report(comparison("video1", "hard_rules", 60.0, 55.0, rule, cls="hard_win"))   # DV_QUALITY reads the axis averages: none
    assert p["measured1"] is None
    row = rows_by_id(rank_quality(["A", "B"], {("A", "B"): p}))
    assert row["A"]["rule_wins"] == [{"other": "B", "rule": rule, "picture_lean": None, "score_gap": None,
                                      "picture_checks": None, "picture_scores": None}]
    hand = {"classification": "hard_win", "winner": "video1", "score1": None, "score2": None, "decision_stage": "hard_rules",
            "rule": "DYNAMIC_RANGE", "measured1": None, "measured2": None}
    assert rows_by_id(rank_quality(["A", "B"], {("A", "B"): hand}))["A"]["rule_wins"][0]["picture_lean"] is None


def test_tie_breaks_and_plain_wins_are_not_rule_wins():
    for rep in (comparison("video1", "tie_break", 60.0, 60.0, "CONTAINER: MKV > MP4"),
                comparison("video1", "audio_tie_break", 60.0, 60.0, decision_reasons=["AUDIO_QUALITY"]),
                comparison("video1", "axis_scoring", 70.0, 60.0)):
        rows = rank_quality(["A", "B"], {("A", "B"): pair_from_report(rep)})
        assert all(r["rule_wins"] == [] and r["rule_losses"] == [] for r in rows)


def test_device_rows_carry_rule_wins_and_the_why_names_the_rule(monkeypatch=None):
    rows = rank_quality(IDS, {(a, b): p for a, b, p in archived_items()}, labels={i: i + ".mkv" for i in IDS})
    pb = {i: {"score": 80.0, "score_range": [80.0, 80.0], "verdict": "PLAYS_WELL", "issues": [], "effective_hdr": "sdr",
              "effective_audio": None, "evidence": None} for i in IDS}
    pb["ETHEL"]["score"] = pb["ETHEL"]["score_range"][0] = pb["ETHEL"]["score_range"][1] = 100.0     # playback lifts ETHEL above both
    fused = fuse(rows, pb, 0.5, 0.5, {i: i + ".mkv" for i in IDS})
    by = {r["id"]: r for r in fused["ranking"]}
    assert by["BYNDR"]["rule_wins"] == _rule_expected_archived()["BYNDR"][0]
    assert by["ETHEL"]["rule_losses"][0]["picture_lean"] == "ETHEL"
    why = by["BYNDR"]["why"]
    assert why and "Dolby Vision over SDR rule" in why and "\u2014" not in why and "\u2013" not in why
    # FIX2 (NEW-1): the lean names its basis and the closer scores say which file they favour.
    assert "although the measured pictures leaned to ETHEL.mkv by picture checks won" in why and "almost the same" not in why
    notes = " ".join(by["BYNDR"]["rule_notes"])
    assert ("BYNDR.mkv ranks above ETHEL.mkv by the Dolby Vision over SDR rule, although the measured pictures leaned to "
            "ETHEL.mkv by picture checks won: ETHEL.mkv won 2 picture checks, BYNDR.mkv won none, 6 were even; the overall "
            "picture scores are within 1 point of each other and slightly favour BYNDR.mkv") in notes


def test_cli_labels_rule_wins(tmp_path):
    ids = ["a", "b"]
    row = {"id": "a", "rule_wins": [{"other": "b", "rule": "DYNAMIC_RANGE: DOLBY_VISION > SDR", "picture_lean": "b"}],
           "rule_losses": [{"other": "b", "rule": "X: 1 > 2", "picture_lean": "a"}]}
    out = cli._named_share_fields(row, {"a": "A.mkv", "b": "B.mkv"})
    assert out["rule_wins"][0] == {"other": "B.mkv", "rule": "DYNAMIC_RANGE: DOLBY_VISION > SDR", "picture_lean": "B.mkv"}
    assert out["rule_losses"][0]["picture_lean"] == "A.mkv" and out["rule_losses"][0]["other"] == "B.mkv"
