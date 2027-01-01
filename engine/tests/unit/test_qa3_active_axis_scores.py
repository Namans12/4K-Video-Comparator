"""QA round 3 (2026-12-16), N03: an inactive axis (HDR fidelity when HDR meets SDR) counts nowhere.

Inputs are the archived Full reports (``fixtures/qa3_full_pairs.json``). Every expected number is
recomputed HERE from the raw archived axis scores with the owner's published weights, without calling
any production scoring function, and checked against the owner's task file values (tolerance 1e-3).
"""
import json
import logging
import math

import pytest

import enhanced_comparator as ec
import qa3_pipeline_harness as h
from axis_scoring import AxisScoringEngine, AxisWinner

# Owner's task file, section 3: baseline normalized weights; detail, color and perceptual weigh 0.
WEIGHTS = {"information_preservation": 0.30, "noise_handling": 0.25, "motion_integrity": 0.20,
           "texture_preservation": 0.18, "hdr_fidelity": 0.15, "compression_damage": 0.10,
           "detail_preservation": 0.0, "color_stability": 0.0, "perceptual_quality": 0.0}

# Owner's task file, section 3 (confirmed from the data in RC-A section 0).
OWNER = {
    "BYNDR-vs-ETHEL": {"mean": (41.6311, 41.5952), "weighted": (56.8132, 56.3718)},
    "BTM-vs-ETHEL": {"mean": (41.6479, 41.5102), "weighted": (56.8533, 56.1961)},
}
MIXED = sorted(OWNER)
TOL = 1e-3


def independent(rows, inactive=("hdr_fidelity",), both_hdr=False):
    """Active-only means and the weighted score, from raw scores, with no production code."""
    active = [r for r in rows if r["name"] not in inactive]
    mean1 = math.fsum(r["score_v1"] for r in active) / len(active)
    mean2 = math.fsum(r["score_v2"] for r in active) / len(active)
    num1 = num2 = den = 0.0
    for r in active:
        w = WEIGHTS[r["name"]]
        if r["name"] == "hdr_fidelity" and not both_hdr:
            w *= 0.5
        if w == 0.0:
            continue
        num1 += r["score_v1"] * w
        num2 += r["score_v2"] * w
        den += w
    wins1 = sum(1 for r in active if r["winner"] == "video1")
    wins2 = sum(1 for r in active if r["winner"] == "video2")
    ties = sum(1 for r in active if r["winner"] == "tie")
    return {"mean": (mean1, mean2), "weighted": (num1 / den, num2 / den), "den": den,
            "counts": (wins1, wins2, ties), "active": len(active)}


@pytest.fixture(scope="module")
def pairs():
    return h.load_pairs()


@pytest.mark.parametrize("pair", MIXED)
def test_independent_recompute_matches_the_owner_numbers(pairs, pair):
    calc = independent(pairs[pair]["comparison"]["axis_results"])
    assert calc["mean"] == pytest.approx(OWNER[pair]["mean"], abs=TOL)
    assert calc["weighted"] == pytest.approx(OWNER[pair]["weighted"], abs=TOL)
    assert calc["den"] == pytest.approx(1.03, abs=1e-12)
    assert calc["counts"] == (0, 2, 6) and sum(calc["counts"]) == calc["active"] == 8


def _mixed_pair(pairs, pair, axis_confidence=None):
    rows = pairs[pair]["comparison"]["axis_results"]
    axes = h.axes_from_fixture(rows, hdr_inactive=True)
    conf = pairs[pair]["comparison"]["confidence_score"] if axis_confidence is None else axis_confidence
    axis = h.axis_result(axes, conf, ["HDR axis not compared: one file is SDR (HDR delivery assessed separately)"])
    m1 = h.meta(pairs[pair]["video1"]["filename"], hdr="Dolby Vision")
    m2 = h.meta(pairs[pair]["video2"]["filename"], hdr="SDR")
    return rows, axis, m1, m2


@pytest.mark.parametrize("pair", MIXED)
def test_weighted_score_excludes_inactive_hdr(pairs, pair):
    """The real decision engine receives only the active axes: numerator and denominator drop HDR."""
    assert ec.DECISION_ENGINE_AVAILABLE
    rows, axis, m1, m2 = _mixed_pair(pairs, pair)
    comp = h.comparator(m1, m2, axis)
    comp._hdr_assessment = h.genuine_hdr_assessment(1)
    winner, _conf, decision = comp._apply_decision_engine(axis, m1, m2, None, 0.95, "sdr_vs_hdr")
    calc = independent(rows)
    assert decision is not None and winner == "video1"
    assert (decision.weighted_score_v1, decision.weighted_score_v2) == pytest.approx(calc["weighted"], abs=TOL)
    assert (decision.weighted_score_v1, decision.weighted_score_v2) == pytest.approx(
        OWNER[pair]["weighted"], abs=TOL)
    assert "hdr_fidelity" not in decision.axis_contributions


@pytest.mark.parametrize("pair", MIXED)
def test_export_is_active_only_and_flags_the_inactive_axis(pairs, pair, monkeypatch, tmp_path):
    """compare() and the JSON export: active-only averages, active flag and reason, one calculation block."""
    rows, axis, m1, m2 = _mixed_pair(pairs, pair)
    comp = h.comparator(m1, m2, axis, hdr_assessment=h.genuine_hdr_assessment(1))
    results = h.export_through_video_comparator(monkeypatch, comp, tmp_path)
    c = results["comparison"]
    calc = independent(rows)

    assert c["winner"] == "video1" and c["hard_rule_applied"].startswith("DYNAMIC_RANGE")
    assert (c["axis_avg_score_v1"], c["axis_avg_score_v2"]) == pytest.approx(calc["mean"], abs=TOL)
    assert (c["axis_avg_score_v1"], c["axis_avg_score_v2"]) == pytest.approx(OWNER[pair]["mean"], abs=TOL)
    assert results["video1"]["total_score"] == pytest.approx(OWNER[pair]["mean"][0], abs=TOL)
    assert results["video2"]["video_quality_score"] == pytest.approx(OWNER[pair]["mean"][1], abs=TOL)
    assert (c["video1_score"], c["video2_score"]) == pytest.approx(OWNER[pair]["weighted"], abs=TOL)

    by_name = {a["name"]: a for a in c["axis_results"]}
    assert by_name["hdr_fidelity"]["active"] is False and "SDR" in by_name["hdr_fidelity"]["inactive_reason"]
    assert all(a["active"] is True for n, a in by_name.items() if n != "hdr_fidelity")
    active_rows = [a for a in c["axis_results"] if a["active"]]
    assert (c["video1_wins"], c["video2_wins"], c["ties"]) == (0, 2, 6)
    assert c["video1_wins"] + c["video2_wins"] + c["ties"] == len(active_rows) == 8

    sc = c["score_calculation"]
    assert sc["score_basis"] == "weighted_axes"
    assert sc["active_count"] == 8 and [a["name"] for a in sc["inactive_axes"]] == ["hdr_fidelity"]
    assert (sc["active_mean_v1"], sc["active_mean_v2"]) == pytest.approx(calc["mean"], abs=1e-9)
    assert sc["weighted"]["total_weight"] == pytest.approx(calc["den"], abs=1e-9)
    assert "hdr_fidelity" not in sc["weighted"]["contributions"]
    assert (sc["weighted"]["score_v1"], sc["weighted"]["score_v2"]) == pytest.approx(calc["weighted"], abs=1e-9)
    json.dumps(c["score_calculation"], allow_nan=False)

    # The text summary's average is the same active-only number.
    assert f"V1={calc['mean'][0]:.1f}, V2={calc['mean'][1]:.1f}" in c["detailed_explanation"]


def _scene_frames():
    """Per-frame metrics where the HDR evidence strongly favours video 1 in every brightness band."""
    frames, brightness = [], []
    for luma in (10.0, 12.0, 60.0, 62.0, 120.0, 125.0):
        frames.append({"hdr_highlight_score": (80.0, 40.0), "hdr_shadow_score": (80.0, 40.0),
                       "hdr_midtone_score": (80.0, 40.0), "noise_level": (5.0, 5.0),
                       "sharpness": (100.0, 100.0)})
        brightness.append(luma)
    return frames, brightness


def test_scene_analysis_omits_inactive_axis():
    frames, brightness = _scene_frames()
    m1 = {k: v[0] for k, v in frames[0].items()}
    m2 = {k: v[1] for k, v in frames[0].items()}
    eng = AxisScoringEngine(confidence_calibration=True)
    eng.set_hdr_analysis_mode("sdr_vs_hdr")
    result = eng.score(m1, m2, frame_metrics=frames, frame_brightnesses=brightness)
    hdr = next(r for r in result.axis_results if r.axis_name == "hdr_fidelity")
    assert hdr.active is False
    assert result.scene_analysis, "the frames must produce scene groups"
    for scene in result.scene_analysis:
        assert "hdr_fidelity" not in scene.axis_winners


def test_scene_analysis_keeps_an_active_hdr_axis():
    frames, brightness = _scene_frames()
    m1 = {k: v[0] for k, v in frames[0].items()}
    m2 = {k: v[1] for k, v in frames[0].items()}
    eng = AxisScoringEngine(confidence_calibration=True)
    eng.set_hdr_analysis_mode("standard")
    result = eng.score(m1, m2, frame_metrics=frames, frame_brightnesses=brightness)
    assert all("hdr_fidelity" in s.axis_winners for s in result.scene_analysis)


def test_no_active_axis_gives_none_not_50(monkeypatch, tmp_path):
    axes = [h.axis_entry(n, 50.0, 50.0, AxisWinner.TIE, active=False, inactive_reason="not measured")
            for n in h.AXES]
    axis = h.axis_result(axes, 0.0)
    comp = h.comparator(h.meta("a.mkv"), h.meta("b.mkv"), axis)
    results = h.export_through_video_comparator(monkeypatch, comp, tmp_path)
    c = results["comparison"]
    assert c["axis_avg_score_v1"] is None and c["axis_avg_score_v2"] is None
    assert c["video1_score"] is None and c["video2_score"] is None
    assert results["video1"]["total_score"] is None
    assert c["score_calculation"]["active_count"] == 0
    assert c["score_calculation"]["active_mean_v1"] is None
    assert c["video1_wins"] + c["video2_wins"] + c["ties"] == 0
    json.dumps(c["score_calculation"], allow_nan=False)
    json.dumps([c["axis_avg_score_v1"], c["video1_score"], results["video1"]["total_score"]], allow_nan=False)
    avg_line = next(line for line in c["detailed_explanation"].splitlines() if "Avg Score" in line)
    assert "50.0" not in avg_line and "not measured" in avg_line


def _agg_comp(sdr_vs_hdr):
    comp = ec.EnhancedVideoComparator.__new__(ec.EnhancedVideoComparator)
    comp.logger = logging.getLogger("qa3.agg")
    comp._sdr_vs_hdr = sdr_vs_hdr
    return comp


def _agg_frames(with_hdr_impl=True):
    metrics = {"dynamic_range": (180.0, 150.0)}
    if with_hdr_impl:
        metrics.update({"hdr_implementation": (75.9, 50.0), "hdr_shadow_score": (70.0, 50.0),
                        "hdr_midtone_score": (72.0, 50.0), "hdr_highlight_score": (68.0, 50.0)})
    return [ec.FramePairAnalysis(i, i, float(i), "midtone", dict(metrics)) for i in range(3)]


def test_aggregate_marks_sdr_hdr_metrics_not_applicable_and_keeps_them_out_of_category_totals():
    metrics, cats = _agg_comp(True)._aggregate_metrics(_agg_frames())
    by_name = {m.name: m for m in metrics}
    for name in ("hdr_implementation", "hdr_shadow_score", "hdr_midtone_score", "hdr_highlight_score"):
        m = by_name[name]
        assert m.winner == "not_applicable" and m.counted_in_score is False
        assert "SDR" in m.exclusion_reason
        assert m.video1_value == pytest.approx({"hdr_implementation": 75.9, "hdr_shadow_score": 70.0,
                                                "hdr_midtone_score": 72.0, "hdr_highlight_score": 68.0}[name])
    assert by_name["dynamic_range"].counted_in_score is True
    _, only_measured = _agg_comp(True)._aggregate_metrics(_agg_frames(with_hdr_impl=False))
    assert cats["hdr"] == only_measured["hdr"]


def test_aggregate_counts_hdr_metrics_when_both_files_are_hdr():
    metrics, cats = _agg_comp(False)._aggregate_metrics(_agg_frames())
    by_name = {m.name: m for m in metrics}
    assert by_name["hdr_implementation"].counted_in_score is True
    assert by_name["hdr_implementation"].winner == "video1"
    _, only_measured = _agg_comp(False)._aggregate_metrics(_agg_frames(with_hdr_impl=False))
    assert cats["hdr"] != only_measured["hdr"]
