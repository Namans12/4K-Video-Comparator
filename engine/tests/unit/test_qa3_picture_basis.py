"""QA round 3 (2026-12-16), engine review fixes EF: one picture result, worded the same everywhere.

I1: "the pictures measure the same" only when every compared axis tied (or the files are equivalent). Equal non-zero
    wins are "each file measured better on N axes; no overall picture lead"; a low-alignment forced tie is "the frames
    could not be matched well enough to call a difference". The ranking groups same pictures only.
I2: which file the measured pictures favoured has one definition, the result's own ``picture_leader`` (older reports:
    the same rule applied to their stored counts and decision stage). The ranking, the reports and the CLI repeat it;
    the closeness of the weighted scores is a separate clause.
M1 to M5: the profile 5 cap on the lean, None scores in legacy readers, report provenance, the 9 versus 8 text, the
    legacy radar's invented HDR value.

Inputs: the archived Full reports (``fixtures/qa3_full_pairs.json``) and the archived Suite-Fast reports, complete JSON
with filenames replaced (``fixtures/qa3_suite_fast_pairs.json``). Engine cases run the real ``compare()`` tail and the
real export (``qa3_pipeline_harness``) with the real decision engine unless a test says otherwise.
"""
import copy
import json
import logging
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

import enhanced_comparator as ec
import qa3_pipeline_harness as h
from axis_scoring import AxisWinner
from html_report_generator import HTMLReportGenerator, text_verdict_lines, verdict_view
from test_qa3_html_report_truth import new_shape, section, visible
from videosuite import cli
from videosuite.fusion import fuse
from videosuite.ranking import equivalence_classes, merge_pairs, pair_from_report, pair_outcome, rank_quality
from vs_helpers import make_record

RAW = 68.78
FAST = json.loads((Path(__file__).parent / "fixtures" / "qa3_suite_fast_pairs.json").read_text(encoding="utf-8"))
FULL = h.load_pairs()
NAMES = {"BYNDR-vs-BTM": ("BYNDR", "BTM"), "BYNDR-vs-ETHEL": ("BYNDR", "ETHEL"), "BTM-vs-ETHEL": ("BTM", "ETHEL")}
IDS = ["BYNDR", "BTM", "ETHEL"]
SAME_WORDS = ("measure the same", "no measured picture difference", "pictures are equal", "pictures are tied",
              "no picture difference", "almost the same")


def _no_same_words(*texts):
    for t in texts:
        low = t.lower()
        for w in SAME_WORDS:
            assert w not in low, (w, t)


def _run(axes, monkeypatch, alignment=0.95, engine=True, names=("a.mkv", "b.mkv"), hdr=("SDR", "SDR"),
         assessment=None, conf=None, p5=False):
    monkeypatch.setattr(ec, "DECISION_ENGINE_AVAILABLE", engine)
    if conf is None:
        conf, notes = h.calibrated(RAW, axes, alignment=alignment)
    else:
        notes = []
    comp = h.comparator(h.meta(names[0], hdr=hdr[0]), h.meta(names[1], hdr=hdr[1]),
                        h.axis_result(axes, conf, notes), alignment=alignment, hdr_assessment=assessment)
    if p5:
        real = comp._setup_common_domain

        def _p5(m1, m2, dv):
            real(m1, m2, dv)
            comp._p5_vs_sdr = True
        comp._setup_common_domain = _p5
    return h.export_through_video_comparator(monkeypatch, comp, None)


def _axes(spec):
    """``spec``: {axis: (v1, v2, winner)}; every other axis ties at 50/50."""
    out = []
    for name in h.AXES:
        s1, s2, w = spec.get(name, (50.0, 50.0, AxisWinner.TIE))
        out.append(h.axis_entry(name, s1, s2, w, margin=abs(s1 - s2)))
    return out


def _texts(c):
    return c["confidence_meaning"], c["summary"], c["detailed_explanation"]


# ================================================================ I1: the engine's basis

@pytest.mark.parametrize("n,engine", [(1, False), (3, False), (3, True)], ids=["1-1-axis_path", "3-3-axis_path", "3-3-engine"])
def test_equal_nonzero_wins_are_balanced_not_the_same_picture(n, engine, monkeypatch):
    c = _run(h.counted_axes(n, n), monkeypatch, engine=engine)["comparison"]
    assert (c["video1_wins"], c["video2_wins"]) == (n, n)
    assert c["confidence_basis"] == "picture_balanced"
    assert c["picture_leader"] == "tie" and c["picture_leader_confidence"] is None
    assert c["confidence_score"] <= 50.0
    axes = "axis" if n == 1 else "axes"
    assert f"each file measured better on {n} {axes}; no overall picture lead" in c["confidence_meaning"]
    _no_same_words(*_texts(c))
    html = visible(section(HTMLReportGenerator()._create_html_template(
        {"video1": {"filename": "a.mkv"}, "video2": {"filename": "b.mkv"}, "comparison": c}), "summary"))
    assert f"each file measured better on {n} {axes}" in html
    _no_same_words(html)


def test_equal_wins_decided_by_the_weighted_scores_name_that_file_as_the_leader(monkeypatch):
    """1 to 1 with the real decision engine: the weighted scores decide, so the measured leader is that file."""
    c = _run(h.counted_axes(1, 1), monkeypatch)["comparison"]
    assert c["decision_stage"] == "weighted_scoring" and c["winner"] in ("video1", "video2")
    assert c["confidence_basis"] == "measured_picture" and c["confidence_score"] <= 50.0
    assert c["picture_leader"] == c["winner"]
    assert c["picture_leader_confidence"] == pytest.approx(c["confidence_score"])


@pytest.mark.parametrize("engine", [True, False], ids=["engine", "axis_path"])
def test_every_axis_tied_is_the_same_picture(engine, monkeypatch):
    c = _run(h.counted_axes(0, 0), monkeypatch, engine=engine)["comparison"]
    assert c["confidence_basis"] == "picture_same" and c["picture_leader"] == "tie"
    assert c["confidence_score"] == 0.0 and "not a 50/50" in c["confidence_meaning"]
    assert "the measurements found no picture difference" in c["confidence_meaning"]


def test_low_alignment_forced_tie_is_uncertain_not_the_same_picture(monkeypatch):
    c = _run(h.counted_axes(2, 1), monkeypatch, alignment=0.70)["comparison"]
    assert c["winner"] == "tie"
    assert c["confidence_basis"] == "picture_uncertain"
    assert c["picture_leader"] == "tie" and c["picture_leader_confidence"] is None
    assert "the frames could not be matched well enough to call a difference" in c["confidence_meaning"]
    assert "could not be matched well enough" in c["summary"]
    _no_same_words(*_texts(c))
    view = verdict_view({"video1": {"filename": "a.mkv"}, "video2": {"filename": "b.mkv"}, "comparison": c})
    assert "could not be matched well enough" in " ".join(view["lines"])
    _no_same_words(" ".join(view["lines"]))


def test_thin_evidence_tie_break_is_not_the_same_picture(monkeypatch):
    """One axis for video 1 against a small weighted lead for video 2: the engine calls it too thin (tie-break stage)."""
    axes = _axes({"detail_preservation": (62.0, 50.0, AxisWinner.VIDEO1),
                  "noise_handling": (50.0, 53.0, AxisWinner.TIE)})
    results = _run(axes, monkeypatch, names=("Movie.WEB-DL-AAA.mkv", "Movie.WEB-DL-AAA.mp4"))
    c = results["comparison"]
    assert c["decision_stage"] == "tie_break" and (c["video1_wins"], c["video2_wins"]) == (1, 0)
    assert c["confidence_basis"] == "picture_balanced"
    assert c["picture_leader"] == "tie" and c["confidence_score"] == 0.0
    assert "no overall picture lead" in c["confidence_meaning"]
    _no_same_words(c["confidence_meaning"], c["summary"])
    p = pair_from_report(results)
    assert p["picture_tie"] is False and pair_outcome(p) == 0.5
    rows = {r["id"]: r for r in rank_quality(["A", "B"], {("A", "B"): p})}
    assert rows["A"]["same_picture_as"] == [] and rows["A"]["even_with"] == ["B"]
    assert equivalence_classes(["A", "B"], {("A", "B"): p}) == [["A"], ["B"]]


def test_weighted_winner_is_the_picture_leader(monkeypatch):
    """The weighted scores decide against the axis count (2 to 1): the leader is the file the measurements picked."""
    axes = _axes({"detail_preservation": (62.0, 50.0, AxisWinner.VIDEO1),
                  "color_stability": (62.0, 50.0, AxisWinner.VIDEO1),
                  "information_preservation": (50.0, 80.0, AxisWinner.VIDEO2)})
    c = _run(axes, monkeypatch)["comparison"]
    assert c["decision_stage"] == "weighted_scoring" and c["winner"] == "video2"
    assert (c["video1_wins"], c["video2_wins"]) == (2, 1)
    assert c["confidence_basis"] == "measured_picture"
    assert c["picture_leader"] == "video2"
    assert c["picture_leader_confidence"] == pytest.approx(c["confidence_score"])


def test_rule_pick_on_a_balanced_split_never_says_no_difference(monkeypatch):
    """The archived Suite-Fast mixed pair through the new engine: DV over SDR on a 1 to 1 split."""
    pair = FAST["BTM-vs-ETHEL"]
    axes = h.axes_from_fixture(pair["comparison"]["axis_results"], hdr_inactive=True)
    c = _run(axes, monkeypatch, names=("V1.mp4", "V2.mkv"), hdr=("Dolby Vision", "SDR"),
             assessment=h.genuine_hdr_assessment(1), conf=pair["comparison"]["confidence_score"])["comparison"]
    assert c["winner"] == "video1" and c["decision_stage"] == "hard_rules"
    assert (c["video1_wins"], c["video2_wins"], c["ties"]) == (1, 1, 6)
    assert c["confidence_basis"] == "picture_balanced" and c["picture_leader"] == "tie"
    assert "each file measured better on 1 axis" in c["summary"]
    _no_same_words(*_texts(c))


# ================================================================ M1 and M6.2: caps

def test_profile5_cap_applies_to_the_measured_lean(monkeypatch):
    pair = FULL["BTM-vs-ETHEL"]
    axes = h.axes_from_fixture(pair["comparison"]["axis_results"], hdr_inactive=True)
    c = _run(axes, monkeypatch, names=("V1.mp4", "V2.mkv"), hdr=("Dolby Vision", "SDR"),
             assessment=h.genuine_hdr_assessment(1), conf=RAW, p5=True)["comparison"]
    assert any("profile 5" in n for n in c["confidence_notes"])
    assert c["confidence_score"] <= 40.0
    assert c["picture_leader_confidence"] is None or c["picture_leader_confidence"] <= 40.0


@pytest.mark.parametrize("counts,cap", [((1, 0), 55.0), ((0, 1), 55.0), ((4, 3), 55.0), ((0, 0), 50.0),
                                        ((3, 3), 50.0), ((6, 3), RAW)], ids=lambda x: str(x))
def test_caps_hold_with_the_real_decision_engine(counts, cap, monkeypatch):
    c = _run(h.counted_axes(*counts), monkeypatch)["comparison"]
    assert c["confidence_score"] <= cap + 1e-9
    if counts == (6, 3):
        assert c["confidence_score"] == pytest.approx(RAW)
    lead = c["picture_leader_confidence"]
    assert lead is None or lead <= cap + 1e-9


# ================================================================ I1: older reports (archived Suite-Fast shape)

def _fast(pair):
    return copy.deepcopy(FAST[pair])


@pytest.mark.parametrize("pair", ["BTM-vs-ETHEL", "BYNDR-vs-ETHEL"])
def test_archived_suite_fast_mixed_pair_is_not_called_the_same_picture(pair, tmp_path):
    data = _fast(pair)
    assert "confidence_basis" not in data["comparison"]
    html = HTMLReportGenerator()._create_html_template(copy.deepcopy(data))
    summary = visible(section(html, "summary"))
    assert "each file measured better on 1 axis; no overall picture lead" in summary
    assert "picked by the rule DYNAMIC_RANGE: DOLBY_VISION > SDR" in summary
    assert "1 won, 1 lost, 6 even" in summary
    _no_same_words(summary, visible(section(html, "decision-explanation-section")))
    text = "\n".join(text_verdict_lines(data))
    assert "each file measured better on 1 axis; no overall picture lead" in text
    _no_same_words(text)


def test_archived_suite_fast_identical_pair_still_measures_the_same():
    summary = visible(section(HTMLReportGenerator()._create_html_template(_fast("BYNDR-vs-BTM")), "summary"))
    assert "RESULT: TIE. The pictures measure the same." in summary and "CONTAINER: MKV > MP4" in summary


def test_old_low_alignment_tie_is_reported_as_uncertain():
    data = _fast("BYNDR-vs-ETHEL")
    c = data["comparison"]
    c.update(winner="tie", classification="tie", decision_stage="weighted_scoring", hard_rule_applied="",
             decision_reasons=[], video1_wins=2, video2_wins=1, ties=5)
    c["confidence_notes"] = list(c.get("confidence_notes") or []) + [
        "Low alignment confidence + near-tie axis result treated as tie"]
    lines = " ".join(verdict_view(data)["lines"])
    assert "the frames could not be matched well enough to call a difference" in lines
    _no_same_words(lines)


@pytest.mark.parametrize("pair", ["BYNDR-vs-BTM", "BYNDR-vs-ETHEL", "BTM-vs-ETHEL"])
def test_complete_archived_json_renders_clean(pair):
    """M6.1: the complete archived JSON (category scores, HDR assessment, Dolby Vision report) as an old-shape input."""
    data = _fast(pair)
    assert all(k in data["comparison"] for k in ("category_scores", "hdr_assessment", "dv_report", "metric_details"))
    html = HTMLReportGenerator()._create_html_template(copy.deepcopy(data))
    headings = [visible(x) for x in re.findall(r"(?is)<h2[^>]*>(.*?)</h2>", html)]
    assert len(headings) == len(set(headings))
    text = visible(html)
    for bad in ("NaN", "undefined", "None%", "N/A N/A", "v2.0"):
        assert bad not in text, bad
    assert not re.search(r"(?<![\d.])(0\.0|50\.0)/100", text)      # template defaults (a real "100.0/100" is fine)
    axes = visible(section(html, "axis-breakdown"))
    c = data["comparison"]
    assert f"Ties {c['ties']}" in axes and f"V1 Wins {c['video1_wins']}" in axes and f"V2 Wins {c['video2_wins']}" in axes


# ================================================================ M6.3: new shape through the real _aggregate_metrics

def test_new_shape_metric_rows_come_from_the_real_aggregation(monkeypatch):
    pair = FULL["BTM-vs-ETHEL"]
    cats = pair["comparison"]["category_winners"]
    names = ("hdr_implementation", "hdr_shadow_score", "hdr_midtone_score", "hdr_highlight_score", "piqe", "brisque")
    values = {n: (cats[n]["video1_value"], cats[n]["video2_value"]) for n in names}
    axes = h.axes_from_fixture(pair["comparison"]["axis_results"], hdr_inactive=True)
    monkeypatch.setattr(ec, "DECISION_ENGINE_AVAILABLE", True)
    comp = h.comparator(h.meta("V1.mp4", hdr="Dolby Vision"), h.meta("V2.mkv"), h.axis_result(axes, 27.0),
                        hdr_assessment=h.genuine_hdr_assessment(1))
    frames = [ec.FramePairAnalysis(i, i, float(i), "midtone", dict(values, mean_luma=(100.0, 100.0))) for i in range(3)]
    comp._analyze_frame_pairs = lambda pairs, m1, m2: (frames, {}, {})
    del comp._aggregate_metrics                        # the real aggregation, not the harness stub
    results = h.export_through_video_comparator(monkeypatch, comp, None)
    exported = results["comparison"]["category_winners"]
    assert exported["hdr_implementation"]["winner"] == "not_applicable"
    assert exported["hdr_implementation"]["counted_in_score"] is False
    metrics = section(HTMLReportGenerator()._create_html_template(results), "category-breakdown")
    row = next(visible(r) for r in re.findall(r"(?is)<tr\b[^>]*>(.*?)</tr>", metrics)
               if visible(r).startswith("HDR Implementation"))
    assert "not applicable" in row.lower() and "75.94" in row and "50.00" not in row


# ================================================================ I1 and I2: the ranking

def _items(doc):
    return [(a, b, pair_from_report(doc[key])) for key, (a, b) in NAMES.items()]


def test_full_set_rule_lean_is_the_reports_lean_with_a_separate_closeness_clause():
    rows = {r["id"]: r for r in rank_quality(IDS, merge_pairs(_items(FULL)))}
    for loser_of in ("BYNDR", "BTM"):
        key = f"{loser_of}-vs-ETHEL"
        entry = rows[loser_of]["rule_wins"][0]
        assert entry["other"] == "ETHEL" and entry["picture_lean"] == "ETHEL"
        assert entry["score_gap"] < 1.0
        view = verdict_view(FULL[key])                 # the report on the same pair: the pictures leaned to video 2
        assert view["basis"] == "rule_against_picture" and FULL[key]["video2"]["filename"] in ("V2.mkv",)
        assert "leaned to the other file" in " ".join(view["lines"])
    labels = {i: f"{i}.mkv" for i in IDS}
    pb = {i: {"score": 80.0, "score_range": [80.0, 80.0], "verdict": "PLAYS_WELL", "issues": [], "effective_hdr": "sdr",
              "effective_audio": None, "evidence": None} for i in IDS}
    fused = fuse(list(rank_quality(IDS, merge_pairs(_items(FULL)), labels=labels)), pb, 0.5, 0.5, labels)
    notes = " ".join({r["id"]: r for r in fused["ranking"]}["BYNDR"]["rule_notes"])
    # FIX2 (NEW-1): the lean names its basis (picture checks won) and the closer scores say which file they favour.
    c = FULL["BYNDR-vs-ETHEL"]["comparison"]
    assert ("BYNDR.mkv ranks above ETHEL.mkv by the Dolby Vision over SDR rule, although the measured pictures leaned to "
            "ETHEL.mkv by picture checks won: ETHEL.mkv won 2 picture checks, BYNDR.mkv won none, 6 were even; the "
            "overall picture scores are within 1 point of each other and slightly favour BYNDR.mkv "
            f"({c['video1_score']:.2f} for BYNDR.mkv, {c['video2_score']:.2f} for ETHEL.mkv)") in notes
    assert "almost the same" not in notes


def test_suite_fast_set_groups_only_the_identical_pair():
    items = _items(FAST)
    assert [p["picture_tie"] for _, _, p in items] == [True, False, False]
    rows = {r["id"]: r for r in rank_quality(IDS, merge_pairs(items))}
    assert rows["BYNDR"]["same_picture_as"] == ["BTM"] and rows["ETHEL"]["same_picture_as"] == []
    assert rows["BYNDR"]["rule_wins"][0]["picture_lean"] == "even"
    assert equivalence_classes(IDS, merge_pairs(items)) == [["BTM", "BYNDR"], ["ETHEL"]]
    labels = {i: f"{i}.mkv" for i in IDS}
    pb = {i: {"score": 80.0, "score_range": [80.0, 80.0], "verdict": "PLAYS_WELL", "issues": [], "effective_hdr": "sdr",
              "effective_audio": None, "evidence": None} for i in IDS}
    fused = fuse(rank_quality(IDS, merge_pairs(items), labels=labels), pb, 0.5, 0.5, labels)
    notes = " ".join({r["id"]: r for r in fused["ranking"]}["BTM"]["rule_notes"])
    assert "the measured pictures showed no overall lead" in notes
    _no_same_words(notes)


def _comparison(winner, stage, v1, v2, ties, rule="", cls="tie", **extra):
    c = {"winner": winner, "classification": cls, "decision_stage": stage, "video1_score": 60.0, "video2_score": 60.0,
         "hard_rule_applied": rule, "video1_wins": v1, "video2_wins": v2, "ties": ties}
    c.update(extra)
    return {"comparison": c}


@pytest.mark.parametrize("report", [
    _comparison("tie", "tie_break", 1, 1, 6),
    _comparison("tie", "tie_break", 3, 3, 2),
    _comparison("video1", "tie_break", 2, 2, 4, "CONTAINER: MKV > MP4", "soft_preference"),
    _comparison("tie", "tie_break", 1, 0, 7),                                   # thin evidence, older report
    _comparison("tie", "weighted_scoring", 2, 1, 5, confidence_notes=[
        "Low alignment confidence + near-tie axis result treated as tie"]),
    _comparison("tie", "tie_break", 0, 0, 8, confidence_basis="picture_uncertain", picture_leader="tie"),
    _comparison("tie", "tie_break", 1, 1, 6, confidence_basis="picture_tie"),   # the unshipped interim basis
], ids=["1-1", "3-3", "2-2-pick", "thin", "low-align-old", "uncertain-new", "interim-basis"])
def test_even_pairs_that_are_not_the_same_picture(report):
    p = pair_from_report(report)
    assert pair_outcome(p) == 0.5 and p["picture_tie"] is False
    rows = {r["id"]: r for r in rank_quality(["A", "B"], {("A", "B"): p})}
    assert rows["A"]["same_picture_as"] == [] and rows["A"]["picture_ties"] == 0 and rows["A"]["even_with"] == ["B"]
    assert equivalence_classes(["A", "B"], {("A", "B"): p}) == [["A"], ["B"]]


def test_a_report_without_counts_is_even_but_never_the_same_picture():
    p = pair_from_report({"comparison": {"winner": "tie", "classification": "tie", "decision_stage": "tie_break",
                                         "video1_score": 60.0, "video2_score": 60.0}})
    assert pair_outcome(p) == 0.5 and p["picture_tie"] is False


def test_zero_win_counts_and_picture_same_are_the_same_picture():
    for rep in (_comparison("tie", "tie_break", 0, 0, 9),
                _comparison("video1", "tie_break", 0, 0, 9, "CONTAINER: MKV > MP4", "soft_preference"),
                _comparison("tie", "axis_scoring", 0, 0, 9, confidence_basis="picture_same", picture_leader="tie")):
        p = pair_from_report(rep)
        assert p["picture_tie"] is True and pair_outcome(p) == 0.5


def test_cli_format_rule_line_repeats_the_rank_sentence(tmp_path, capsys):
    names = {"BYNDR": "BYNDR.mkv", "BTM": "BTM.mp4", "ETHEL": "ETHEL.mkv"}
    paths = {}
    for i, n in names.items():
        d = tmp_path / i
        d.mkdir()
        (d / n).write_bytes(b"x")
        paths[i] = str(d / n)
    reports = tmp_path / "reports"
    reports.mkdir()
    for key, (a, b) in NAMES.items():
        rep = copy.deepcopy(FULL[key])
        rep["video1"]["filename"], rep["video2"]["filename"] = names[a], names[b]
        (reports / f"{key}.json").write_text(json.dumps(rep), encoding="utf-8")
    table = {paths[i]: make_record(name=paths[i], size_bytes=n) for n, i in enumerate(IDS, 1)}
    argv = ["rank", *paths.values(), "--reports", str(reports), "--device", "sony_bravia_8_ii", "--player", "builtin_usb"]
    assert cli.main(argv, build_fn=lambda p: table[p]) == 0
    text = capsys.readouterr().out
    # FIX2 (NEW-1): the same sentence as the rank rows, with the lean's basis and the closer scores.
    assert ("format rule: BYNDR.mkv ranks above ETHEL.mkv by the Dolby Vision over SDR rule, although the measured "
            "pictures leaned to ETHEL.mkv by picture checks won: ETHEL.mkv won 2 picture checks, BYNDR.mkv won none, "
            "6 were even; the overall picture scores are within 1 point of each other and slightly favour BYNDR.mkv") in text
    assert "almost the same" not in text
    assert cli.main(argv + ["--json"], build_fn=lambda p: table[p]) == 0
    doc = json.loads(capsys.readouterr().out)
    q = {r["label"]: r for r in doc["quality"]}
    assert q["BYNDR.mkv"]["rule_wins"][0]["picture_lean"] == "ETHEL.mkv"
    assert q["BYNDR.mkv"]["even_with"] == []
    assert q["BYNDR.mkv"]["preferences"][0]["picture"] == "same"


# ================================================================ M2: None scores in legacy readers

def test_gui_round_robin_row_with_no_score_does_not_crash():
    import video_comparator_gui as gui
    d = gui.RoundRobinComparisonDialog.__new__(gui.RoundRobinComparisonDialog)
    d.video_stats = {k: {"scores": [], "wins": 0, "losses": 0, "ties": 0, "points": 0.0, "equivalences": 0,
                         "total_confidence": 0.0, "decisive_wins": 0} for k in ("a", "b")}
    d._apply_result_to_stats({"video1_id": "a", "video2_id": "b", "winner": "tie", "classification": "tie",
                              "confidence": 0.0, "v1_score": None, "v2_score": None})
    assert d.video_stats["a"]["scores"] == []
    assert gui._score_value(None) is None and gui._score_value(float("nan")) is None and gui._score_value(61.5) == 61.5
    assert gui._score_text(None) == "not measured" and gui._score_text(61.53) == "61.5"


def test_gui_enhanced_scores_show_not_measured_for_a_none_score():
    import video_comparator_gui as gui
    g = gui.VideoComparatorGUI.__new__(gui.VideoComparatorGUI)
    out = []
    g.append_text = lambda text, *tags: out.append(text)
    g._display_enhanced_scores({"video1": {}, "video2": {}, "comparison": {
        "video1_score": None, "video2_score": None, "confidence_score": None}}, 1.0)
    assert "not measured" in "".join(out)


def test_batch_compare_verdict_with_no_score():
    import importlib.util
    spec = importlib.util.spec_from_file_location("batch_compare", Path(h.__file__).parents[2] / "tools" / "batch_compare.py")
    bc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bc)
    text = bc._verdict({"winner": "tie", "video1_score": None, "video2_score": 58.12, "classification": "tie"})
    assert text == "winner=tie not measured/58.1 tie"


# ================================================================ M3: provenance

def test_report_footer_names_the_engine_that_measured_it():
    data = copy.deepcopy(FULL["BTM-vs-ETHEL"])
    data["provenance"] = {"engine_tag": "abcd1234", "engine_version": "0.7.0", "measured_at": "2026-12-14T10:00:00"}
    html = HTMLReportGenerator()._create_html_template(data)
    footer = visible(re.search(r"(?is)<footer>(.*?)</footer>", html).group(1))
    assert "Measured by: Comparison engine (VideoSuite) 0.7.0, engine tag abcd1234" in footer
    assert "2026-12-14" in visible(re.search(r"(?is)<header>(.*?)</header>", html).group(1))


def test_old_report_footer_does_not_pass_the_renderer_off_as_the_producer():
    from videosuite.pixel import ENGINE_TAG
    html = HTMLReportGenerator()._create_html_template(copy.deepcopy(FULL["BTM-vs-ETHEL"]))
    footer = visible(re.search(r"(?is)<footer>(.*?)</footer>", html).group(1))
    header = visible(re.search(r"(?is)<header>(.*?)</header>", html).group(1))
    assert "Measured by: not recorded (an older result)" in footer
    assert f"engine tag {ENGINE_TAG}" in footer and "Page made by" in footer and "not re-run" in footer
    assert "Generated:" not in header and "Measured: not recorded" in header


def test_saved_json_records_its_provenance(tmp_path):
    import video_comparator as vc
    from videosuite import __version__
    from videosuite.pixel import ENGINE_TAG
    comp = vc.MovieVideoComparator.__new__(vc.MovieVideoComparator)
    comp.results = {"video1": {"filename": "a.mkv"}, "video2": {"filename": "b.mkv"}, "comparison": {"winner": "tie"}}
    comp.config = SimpleNamespace(output_json=str(tmp_path / "r.json"), generate_html_report=False)
    comp.logger = logging.getLogger("qa3.ef")
    comp.save_report()
    prov = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))["provenance"]
    assert prov["engine_tag"] == ENGINE_TAG and prov["engine_version"] == __version__ and prov["measured_at"]


# ================================================================ M4, M5

def test_old_text_report_explains_the_nine_axis_average(tmp_path):
    from test_qa3_text_report import write_text
    text = write_text(copy.deepcopy(FULL["BTM-vs-ETHEL"]), tmp_path)
    line = next(l for l in text.splitlines() if l.startswith("Picture average for this pair"))
    assert "9 axis scores in this report, including HDR/Tonemap Fidelity, which was not compared" in line


def test_legacy_radar_has_no_invented_hdr_value():
    legacy = {"video1": {"filename": "a.mkv", "total_score": 71.0, "video_quality_score": 71.0,
                         "metadata": {"video": {"hdr_format_commercial": "HDR10"}}},
              "video2": {"filename": "b.mkv", "total_score": 60.0, "video_quality_score": 60.0,
                         "metadata": {"video": {"hdr_format_commercial": "SDR"}}},
              "comparison": {"winner": "video1"}}
    # FIX2 (NEW-2): the chart is drawn in the page (no chart library); the same four measured values per file.
    page = HTMLReportGenerator()._create_html_template(legacy)
    chart = section(page, "chart-section metric-breakdown")
    figures = [visible(f) for f in re.findall(r"(?is)<figure\b[^>]*>(.*?)</figure>", chart)]
    assert len(figures) == 4 and not any("HDR" in f for f in figures)
    sharp = next(f for f in figures if f.startswith("Sharpness"))
    assert "Video 1 not measured" in sharp and "Video 2 not measured" in sharp     # no sharpness measured: no bar, never a 0
