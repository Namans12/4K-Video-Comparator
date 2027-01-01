import numpy as np

from axis_scoring import AxisScorer, AxisScoringEngine, AxisWinner, AxisResult


def _mk_axis_result(
    name: str,
    winner: AxisWinner,
    margin: float = 0.0,
    significance: float = 0.5,
) -> AxisResult:
    return AxisResult(
        axis_name=name,
        display_name=name,
        description="",
        evidence_v1=50.0,
        evidence_v2=50.0,
        penalty_v1=0.0,
        penalty_v2=0.0,
        score_v1=50.0,
        score_v2=50.0,
        winner=winner,
        margin=margin,
        confidence=0.5,
        evidence_metrics=[],
        penalty_metrics=[],
        delta=0.0,
        significance=significance,
    )


def test_relative_margin_prevents_false_tie_on_low_scores():
    scorer = AxisScorer()
    winner, _margin, confidence, _delta, _significance = scorer._determine_axis_winner_soft(4.0, 3.0)
    assert winner == AxisWinner.VIDEO1
    assert confidence > 0.0


def test_alignment_calibration_is_not_overly_harsh():
    engine = AxisScoringEngine(min_alignment_confidence=0.75, confidence_calibration=True)
    engine.set_alignment_confidence(0.30)
    engine.set_sample_adequacy(1.0)
    calibrated, _notes = engine._calibrate_confidence(70.0, [])
    assert calibrated >= 45.0


def test_bootstrap_significance_detects_uncertain_axis_signal():
    engine = AxisScoringEngine()
    noisy_deltas = np.array(([2.0, -2.0] * 15), dtype=float)
    stat_sig, ci_excludes_zero, sign_agreement = engine._bootstrap_axis_significance(noisy_deltas)
    assert not ci_excludes_zero
    assert stat_sig <= 0.2
    assert 0.45 <= sign_agreement <= 0.55


def test_hdr_fallback_mode_dampens_confidence_and_can_tie_hdr_axis():
    engine = AxisScoringEngine(confidence_calibration=True)
    engine.set_hdr_analysis_mode("fallback_partial")
    calibrated, notes = engine._calibrate_confidence(80.0, [])
    assert calibrated < 80.0
    assert any("fallback layer" in n.lower() for n in notes)

    hdr_axis = AxisResult(
        axis_name="hdr_fidelity",
        display_name="HDR/Tonemap Fidelity",
        description="",
        evidence_v1=60.0,
        evidence_v2=56.0,
        penalty_v1=0.0,
        penalty_v2=0.0,
        score_v1=60.0,
        score_v2=56.0,
        winner=AxisWinner.VIDEO1,
        margin=4.0,
        confidence=0.7,
        evidence_metrics=[],
        penalty_metrics=[],
        delta=4.0,
        significance=0.8,
    )
    engine._apply_hdr_mode_to_axes([hdr_axis])
    assert hdr_axis.winner == AxisWinner.TIE
    assert hdr_axis.confidence == 0.0


def test_true_tie_confidence_cap_applies():
    engine = AxisScoringEngine(confidence_calibration=True)
    axis_results = [
        _mk_axis_result("detail_preservation", AxisWinner.TIE, margin=0.5),
        _mk_axis_result("noise_handling", AxisWinner.TIE, margin=0.5),
    ]
    calibrated, notes = engine._calibrate_confidence(76.0, axis_results)
    assert calibrated <= 50.0
    assert any("Near-tie outcome confidence cap" in n for n in notes)


def test_near_tie_confidence_cap_applies():
    engine = AxisScoringEngine(confidence_calibration=True)
    axis_results = [
        _mk_axis_result("detail_preservation", AxisWinner.VIDEO1, margin=6.0),
        _mk_axis_result("noise_handling", AxisWinner.TIE, margin=1.0),
        _mk_axis_result("compression_damage", AxisWinner.TIE, margin=1.0),
    ]
    calibrated, notes = engine._calibrate_confidence(79.0, axis_results)
    assert calibrated <= 55.0
    assert any("Near-tie outcome confidence cap" in n for n in notes)


def test_decisive_visual_support_floor_applies_for_strong_alignment():
    engine = AxisScoringEngine(confidence_calibration=True)
    engine.set_alignment_confidence(0.95)
    engine.set_sample_adequacy(1.0)
    engine.set_hdr_analysis_mode("dv_aware")
    axis_results = [
        _mk_axis_result("detail_preservation", AxisWinner.VIDEO1, margin=18.0, significance=0.75),
        _mk_axis_result("noise_handling", AxisWinner.VIDEO1, margin=14.0, significance=0.70),
        _mk_axis_result("compression_damage", AxisWinner.TIE, margin=2.0),
    ]

    calibrated, notes = engine._calibrate_confidence(46.0, axis_results)
    assert calibrated >= 52.0
    assert any("Decisive visual support floor" in n for n in notes)


def test_decisive_visual_support_floor_not_applied_for_mixed_formats():
    engine = AxisScoringEngine(confidence_calibration=True)
    engine.set_alignment_confidence(0.95)
    engine.set_sample_adequacy(1.0)
    engine.set_hdr_analysis_mode("mixed_formats")
    axis_results = [
        _mk_axis_result("detail_preservation", AxisWinner.VIDEO1, margin=18.0, significance=0.75),
        _mk_axis_result("noise_handling", AxisWinner.VIDEO1, margin=14.0, significance=0.70),
        _mk_axis_result("compression_damage", AxisWinner.TIE, margin=2.0),
    ]

    calibrated, notes = engine._calibrate_confidence(46.0, axis_results)
    assert calibrated < 50.0
    assert not any("Decisive visual support floor" in n for n in notes)
