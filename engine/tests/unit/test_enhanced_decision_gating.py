import logging
from types import SimpleNamespace

import enhanced_comparator as ec
from axis_scoring import AxisWinner


def _make_comparator_stub():
    comp = ec.EnhancedVideoComparator.__new__(ec.EnhancedVideoComparator)
    comp.logger = logging.getLogger("test_enhanced_decision_gating")
    comp.require_alignment_for_hard_rules = True
    comp.min_alignment_confidence = 0.75
    comp.confidence_calibration = True
    comp.enable_audio_tiebreaker = True
    comp.audio_tiebreak_min_gap = 12.0
    return comp


def _make_axis_result(v1_wins, v2_wins, axes, winner=AxisWinner.TIE, confidence=42.0):
    return SimpleNamespace(
        axis_results=axes,
        axis_wins_v1=v1_wins,
        axis_wins_v2=v2_wins,
        winner=winner,
        confidence=confidence,
        confidence_notes=[],
    )


def _axis_entry(
    axis_name: str,
    winner: AxisWinner,
    margin: float,
    significance: float,
    score_v1: float = 50.0,
    score_v2: float = 50.0
):
    return SimpleNamespace(
        axis_name=axis_name,
        active=True,
        winner=winner,
        margin=margin,
        significance=significance,
        score_v1=score_v1,
        score_v2=score_v2,
    )


def _meta(audio_codec: str, channels: int, bitrate_kbps: int):
    return SimpleNamespace(
        audio_codec=audio_codec,
        audio_channels=channels,
        audio_bitrate_kbps=bitrate_kbps,
    )


def test_should_demote_dynamic_range_rule_in_fallback_partial():
    comp = _make_comparator_stub()
    axis_result = _make_axis_result(
        3, 0,
        [
            _axis_entry("motion_integrity", AxisWinner.VIDEO1, margin=12.0, significance=0.9, score_v1=70.0, score_v2=55.0),
            _axis_entry("noise_handling", AxisWinner.VIDEO1, margin=9.0, significance=0.8, score_v1=65.0, score_v2=54.0),
        ],
        winner=AxisWinner.VIDEO1,
    )
    decision_result = SimpleNamespace(
        hard_rule_triggered="DYNAMIC_RANGE: DOLBY_VISION > SDR",
        decision_stage="hard_rule",
    )
    demote, reason = comp._should_demote_metadata_rule(
        decision_result, axis_result, "fallback_partial", alignment_confidence=1.0
    )
    assert demote is True
    assert "fallback-only" in reason


def test_apply_decision_engine_demotes_container_tiebreak_when_evidence_is_weak(monkeypatch):
    comp = _make_comparator_stub()
    axis_result = _make_axis_result(
        0, 0,
        [_axis_entry("detail_preservation", AxisWinner.TIE, margin=0.2, significance=0.1)],
        winner=AxisWinner.TIE,
        confidence=38.0,
    )
    decision_result = SimpleNamespace(
        hard_rule_triggered="CONTAINER: MKV > MP4",
        decision_stage="tie_break",
        confidence=0.0,
        analytical_confidence=0.0,
        confidence_reason="",
        reasons=[],
        winner="video2",
        weighted_score_v1=50.0,
        weighted_score_v2=50.0,
    )

    monkeypatch.setattr(ec, "DECISION_ENGINE_AVAILABLE", True)
    monkeypatch.setattr(ec, "make_decision", lambda *args, **kwargs: decision_result)

    winner, confidence, applied = comp._apply_decision_engine(
        axis_result=axis_result,
        metadata1=SimpleNamespace(),
        metadata2=SimpleNamespace(),
        dv_comparison=None,
        alignment_confidence=0.85,
        hdr_analysis_mode="standard",
    )

    assert winner == AxisWinner.TIE.value
    assert confidence == 38.0
    assert applied is None
    assert any("Metadata rule 'CONTAINER: MKV > MP4' demoted" in n for n in axis_result.confidence_notes)


def test_low_alignment_safeguards_cap_and_demote_classification():
    comp = _make_comparator_stub()
    winner, confidence, classification, notes = comp._apply_low_alignment_safeguards(
        winner="video1",
        confidence=82.0,
        classification="hard_win",
        v1_wins=1,
        v2_wins=0,
        alignment_confidence=0.60,
    )
    assert winner == "tie"
    assert classification == "tie"
    assert confidence <= 50.0
    assert any("demoted hard win" in n.lower() for n in notes)


def test_apply_decision_engine_retries_after_demoted_dynamic_range_rule(monkeypatch):
    comp = _make_comparator_stub()
    axis_result = _make_axis_result(
        0, 0,
        [
            _axis_entry("noise_handling", AxisWinner.TIE, margin=0.2, significance=0.2, score_v1=50.0, score_v2=50.0),
            _axis_entry("motion_integrity", AxisWinner.TIE, margin=0.3, significance=0.2, score_v1=50.0, score_v2=50.0),
        ],
        winner=AxisWinner.TIE,
        confidence=40.0,
    )
    first = SimpleNamespace(
        hard_rule_triggered="DYNAMIC_RANGE: DOLBY_VISION > SDR",
        decision_stage="hard_rules",
        confidence=90.0,
        analytical_confidence=90.0,
        confidence_reason="",
        reasons=[],
        winner="video1",
        weighted_score_v1=60.0,
        weighted_score_v2=40.0,
    )
    second = SimpleNamespace(
        hard_rule_triggered="CONTAINER: MKV > MP4",
        decision_stage="tie_break",
        confidence=0.0,
        analytical_confidence=0.0,
        confidence_reason="No quality difference detected - container preference applied",
        reasons=[],
        winner="video2",
        weighted_score_v1=50.0,
        weighted_score_v2=50.0,
    )

    def _mock_make_decision(*args, **kwargs):
        skipped = {str(v).upper() for v in kwargs.get("skip_hard_rule_families", [])}
        return second if "DYNAMIC_RANGE" in skipped else first

    monkeypatch.setattr(ec, "DECISION_ENGINE_AVAILABLE", True)
    monkeypatch.setattr(ec, "make_decision", _mock_make_decision)

    winner, confidence, applied = comp._apply_decision_engine(
        axis_result=axis_result,
        metadata1=SimpleNamespace(),
        metadata2=SimpleNamespace(),
        dv_comparison=None,
        alignment_confidence=1.0,
        hdr_analysis_mode="fallback_partial",
    )

    assert winner == "video2"
    assert confidence == 0.0
    assert applied is not None
    assert applied.decision_stage == "tie_break"
    assert any("demoted" in n.lower() for n in axis_result.confidence_notes)


def test_audio_tiebreak_prefers_better_audio_on_unresolved_tie():
    comp = _make_comparator_stub()
    winner, confidence, classification, applied, reason = comp._apply_audio_tiebreak(
        winner="tie",
        confidence=47.0,
        classification="tie",
        metadata1=_meta("E-AC-3", 6, 768),
        metadata2=_meta("TrueHD Atmos", 8, 3200),
        alignment_confidence=0.95,
        is_equivalent=False,
        decision_result=None,
    )

    assert applied is True
    assert winner == "video2"
    assert classification == "soft_preference"
    # QA round 3 (N13): the audio pick is a preference and never lifts the picture confidence
    # (this used to assert a lift to >= 50, which overran the 50% tie cap up to 55%).
    assert confidence == 47.0
    assert "Audio tie-break preference" in reason


def test_audio_tiebreak_skips_when_alignment_is_low():
    comp = _make_comparator_stub()
    winner, confidence, classification, applied, reason = comp._apply_audio_tiebreak(
        winner="tie",
        confidence=47.0,
        classification="tie",
        metadata1=_meta("E-AC-3", 6, 768),
        metadata2=_meta("TrueHD Atmos", 8, 3200),
        alignment_confidence=0.60,
        is_equivalent=False,
        decision_result=None,
    )

    assert applied is False
    assert winner == "tie"
    assert classification == "tie"
    assert confidence == 47.0
    assert reason == ""


def test_resolve_axis_winner_honors_final_tie_override():
    comp = _make_comparator_stub()
    axis_result = _make_axis_result(
        1, 0,
        [_axis_entry("motion_integrity", AxisWinner.VIDEO1, margin=9.0, significance=0.8, score_v1=60.0, score_v2=48.0)],
        winner=AxisWinner.VIDEO1,
        confidence=52.0,
    )
    decision_result = SimpleNamespace(
        winner="video1",
        confidence=52.0,
        analytical_confidence=52.0,
        policy_preference="video1",
        policy_reason="policy",
    )

    winner, confidence, analytical_conf, policy_pref, policy_reason = comp._resolve_axis_winner(
        axis_result,
        decision_result,
        final_winner="tie",
        final_confidence=47.0,
    )

    assert winner == "tie"
    assert confidence == 47.0
    assert analytical_conf == 47.0
    assert policy_pref is None
    assert policy_reason == ""


# ---- QA round 2026-12-14: A03, X3, A04 -------------------------------------------------

def _summary_inputs(wins_v1, wins_v2, ties, rule=None, winner="video1", confidence=62.0):
    axes = [
        SimpleNamespace(
            axis_name="detail_preservation", display_name="Detail", description="d", active=True,
            winner=AxisWinner.TIE, margin=0.0, significance=0.0, score_v1=50.0, score_v2=50.0,
            evidence_v1=50.0, evidence_v2=50.0, penalty_v1=0.0, penalty_v2=0.0,
            stability=1.0, stability_std=0.0, inactive_reason="",
        )
    ]
    axis_result = SimpleNamespace(
        axis_results=axes, axis_wins_v1=wins_v1, axis_wins_v2=wins_v2, axis_ties=ties,
        winner=AxisWinner.VIDEO2 if wins_v2 > wins_v1 else AxisWinner.VIDEO1,
        confidence=confidence, confidence_notes=[], scene_analysis=None, strengths_v1=[], strengths_v2=[],
    )
    decision = SimpleNamespace(
        winner=winner, confidence=confidence, analytical_confidence=confidence,
        policy_preference=None, policy_reason="", hard_rule_triggered=rule,
        decision_stage="hard_rules" if rule else "weighted_scoring", confidence_reason="",
    )
    meta = lambda n: SimpleNamespace(  # noqa: E731
        filename=n, width=3840, height=2160, resolution_label="4K", codec="hevc", bit_depth=10,
        hdr_format="HDR10", audio_codec="eac3", audio_channels=6, audio_language="", audio_bitrate_kbps=0,
    )
    return axis_result, meta("one.mp4"), meta("two.mkv"), decision


def _summary(wins_v1, wins_v2, ties, rule, winner, conf=62.0):
    comp = _make_comparator_stub()
    comp._hdr_analysis_mode_note = ""
    comp._format_bitrate = lambda m: ""
    comp._render_scene_analysis = lambda *a, **k: None
    comp._render_strengths = lambda *a, **k: None
    comp._render_denoise_finding = lambda *a, **k: None
    comp._render_verdict_section = lambda *a, **k: None
    ar, m1, m2, dr = _summary_inputs(wins_v1, wins_v2, ties, rule, winner, conf)
    return comp._generate_axis_summary(
        ar, [], m1, m2, decision_result=dr, classification="soft_preference",
        final_winner=winner, final_confidence=conf,
    )


def test_summary_counts_the_winners_own_axis_wins_and_names_the_rule():
    summary, detail = _summary(0, 3, 5, "Dolby Vision over SDR", "video1")
    assert "3/" not in summary and "/7" not in summary
    assert "Dolby Vision over SDR" in summary
    assert "0 won, 3 lost, 5 even" in summary
    assert "one.mp4" in summary
    assert "7 independent" not in detail and "/7" not in detail


def test_summary_uses_the_real_active_axis_count_without_a_rule():
    summary, _ = _summary(2, 4, 2, None, "video2", conf=60.0)
    assert "wins 4/8 axes" in summary
    assert "/7" not in summary


def _report_lines(wins_v1, wins_v2, ties, winner, classification, rule="Container preference: MKV over MP4",
                  conf=0.0):
    """Run the real verdict and interpretation renderers and return (verdict_lines, interp_lines)."""
    axis_result = SimpleNamespace(axis_wins_v1=wins_v1, axis_wins_v2=wins_v2, axis_ties=ties)
    verdict, interp = [], []
    ec.EnhancedVideoComparator._render_verdict_section(
        classification, conf, winner, rule, rule, axis_result, verdict)
    ec.EnhancedVideoComparator._render_interpretation(
        conf, classification, rule, axis_result, interp, winner=winner)
    return "\n".join(verdict), "\n".join(interp)


def test_every_axis_tied_and_a_rule_picks_the_winner_says_the_same_thing_everywhere():
    rule = "Container preference: MKV over MP4"
    comp = _make_comparator_stub()
    comp._hdr_analysis_mode_note = ""
    comp._format_bitrate = lambda m: ""
    comp._render_scene_analysis = lambda *a, **k: None
    comp._render_strengths = lambda *a, **k: None
    comp._render_denoise_finding = lambda *a, **k: None
    ar, m1, m2, dr = _summary_inputs(0, 0, 9, None, "video1", 0.0)
    dr.policy_preference = "video1"
    dr.policy_reason = rule
    dr.decision_stage = "tie_break"
    summary, detail = comp._generate_axis_summary(
        ar, [], m1, m2, decision_result=dr, classification="soft_preference",
        final_winner="video1", final_confidence=0.0,
    )
    assert "TIE" in summary and "no quality difference detected" in summary and rule in summary
    assert "quality difference detected" not in detail.replace("no quality difference detected", "")
    assert "consistent advantages" not in detail
    assert "win margin" not in detail
    assert "pictures are equal" in detail and "picked by rule" in detail
    assert "pictures are tied" in detail


def test_rule_winner_that_lost_the_axes_is_described_as_a_rule_pick():
    verdict, interp = _report_lines(0, 3, 5, "video1", "soft_preference")
    text = verdict + interp
    assert "consistent advantages" not in text
    assert "quality difference detected" not in text.replace("no quality difference detected", "")
    # FIX2 (NEW-1): the lean names its basis, picture checks (axes) won.
    assert "picked by rule" in verdict and "3 more picture checks" in verdict
    assert "Video 2" not in interp and "3 more picture checks" in interp


def test_a_real_axis_leader_still_gets_the_consistent_advantages_sentence():
    verdict, interp = _report_lines(3, 1, 5, "video1", "soft_preference", rule=None)
    assert "consistent advantages (win margin: 2)" in interp and "Video 1" in interp
    assert "WINNER: VIDEO1" in verdict


def test_summary_for_a_rule_winner_with_lost_axes_is_not_called_a_tie():
    summary, _ = _summary(0, 3, 5, "Dolby Vision over SDR", "video1", conf=0.0)
    assert "TIE" not in summary and "picked by rule" in summary


def test_weighted_scoring_confidence_respects_the_near_tie_cap(monkeypatch):
    comp = _make_comparator_stub()
    note = "Near-tie outcome confidence cap applied (55%)"
    axis_result = _make_axis_result(
        1, 0, [_axis_entry("detail_preservation", AxisWinner.VIDEO1, 1.0, 1.0, 60.0, 59.0)],
        winner=AxisWinner.VIDEO1, confidence=55.0,
    )
    axis_result.confidence_notes.append(note)
    decision_result = SimpleNamespace(
        hard_rule_triggered=None, decision_stage="weighted_scoring", confidence=68.78,
        analytical_confidence=68.78, confidence_reason="", reasons=[], winner="video1",
        weighted_score_v1=60.79, weighted_score_v2=58.90,
    )
    monkeypatch.setattr(ec, "DECISION_ENGINE_AVAILABLE", True)
    monkeypatch.setattr(ec, "make_decision", lambda *a, **k: decision_result)
    winner, confidence, applied = comp._apply_decision_engine(
        axis_result=axis_result, metadata1=SimpleNamespace(), metadata2=SimpleNamespace(),
        dv_comparison=None, alignment_confidence=0.9, hdr_analysis_mode="standard",
    )
    assert winner == "video1" and confidence == 55.0
    assert applied.analytical_confidence == 55.0
    assert note in applied.confidence_reason
