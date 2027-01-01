"""The scoring changes the owner approved after QA round 5: brightness of HDR against SDR, motion and noise of a smaller
picture, a failed picture check, file order, film length, sound language and nearly equal picture sizes."""
import math
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import enhanced_comparator as ec
from axis_scoring import NOT_MEASURED, AxisScorer, AxisScoringEngine, AxisWinner
from color_analysis import ColorAnalyzer
from decision_engine import HierarchicalDecisionEngine
from test_qa4_measuring import engine, fine_texture
from videosuite.quick import _compare
from videosuite.ranking import LONGER_RULE, pair_from_report, shorter_side


# ---- 17: HDR against SDR ----

def _hdr_look(gray):
    """The same picture as an HDR file shows it on an SDR scale: darker and flatter."""
    return np.clip(gray.astype(np.float32) * 0.6 + 4, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("side", [1, 2])
def test_an_hdr_picture_is_measured_at_the_brightness_of_the_sdr_one(side):
    comp, sdr = engine(), cv2.cvtColor(fine_texture(640, 360), cv2.COLOR_BGR2GRAY)
    comp._sdr_vs_hdr, comp._domain_map = True, {side: "pq"}
    pair = (_hdr_look(sdr), sdr) if side == 1 else (sdr, _hdr_look(sdr))
    before = [float(g.var()) for g in pair]
    after = [float(g.var()) for g in comp._match_brightness(*pair)]
    assert max(before) > 2 * min(before)                                # the old, unfair gap
    assert after[0] == pytest.approx(after[1], rel=0.05)


@pytest.mark.parametrize("sdr_vs_hdr,domains", [(False, {}), (False, {1: "pq", 2: "pq"}), (True, {})])
def test_two_files_of_one_kind_are_never_touched(sdr_vs_hdr, domains):
    comp = engine()
    comp._sdr_vs_hdr, comp._domain_map = sdr_vs_hdr, domains
    a, b = np.full((8, 8), 40, np.uint8), np.full((8, 8), 90, np.uint8)
    x, y = comp._match_brightness(a, b)
    assert x is a and y is b


# ---- 18, 26: a smaller picture can win motion and noise ----

def _noise_winner(texture_small, texture_big):
    s = AxisScorer()
    s.set_resolution_info((1280, 720), (1920, 1080))
    s._texture_evidence_v1, s._texture_evidence_v2 = texture_small, texture_big
    return s._apply_blur_clean_detection("noise_handling", AxisWinner.VIDEO1, 0.8)


def test_a_smaller_picture_wins_noise_only_with_as_much_detail():
    assert _noise_winner(60, 62) == (AxisWinner.VIDEO1, 0.8)
    winner, trust = _noise_winner(40, 80)
    assert winner is AxisWinner.TIE and trust < 0.2


def test_the_motion_score_is_what_was_measured_whatever_the_size():
    s = AxisScorer()
    s.set_resolution_info((1280, 720), (1920, 1080))
    s._texture_evidence_v1, s._texture_evidence_v2 = 20, 90
    assert s._apply_score_modifiers("motion_integrity", 87.0, 79.0) == (87.0, 79.0)


# ---- 23: a failed picture check ----

def test_a_failed_check_is_left_out_for_both_files():
    comp = engine()
    row = lambda v: SimpleNamespace(metrics={"neural_iqa": v})                                        # noqa: E731
    metrics, _ = comp._aggregate_metrics([row((6.0, float("nan"))), row((7.0, 5.0)), row((float("nan"), 9.0))])
    m = next(m for m in metrics if m.name == "neural_iqa")
    assert (m.video1_value, m.video2_value) == (7.0, 5.0)
    metrics, _ = comp._aggregate_metrics([row((6.0, float("nan")))])
    m = next(m for m in metrics if m.name == "neural_iqa")
    assert m.winner == "unavailable" and not m.counted_in_score and math.isnan(m.video1_value)


def test_an_area_without_a_measurement_is_not_a_perfect_score():
    from axis_scoring import DegradationAxes
    axis = DegradationAxes.PERCEPTUAL_QUALITY
    out = AxisScorer()._score_single_axis(axis, {"piqe": 30.0, "brisque": 30.0}, {"piqe": 40.0, "brisque": 40.0})
    assert out.active is False and out.winner is AxisWinner.TIE and out.inactive_reason == NOT_MEASURED


# ---- 25: the order of the files never matters ----

def test_swapping_the_files_never_changes_the_colour_difference():
    big, small = fine_texture(640, 360), cv2.resize(fine_texture(640, 360, seed=9), (320, 180), interpolation=cv2.INTER_AREA)
    c = ColorAnalyzer()
    np.random.seed(1); one = c.calculate_delta_e(big, small)                                          # noqa: E702
    np.random.seed(1); two = c.calculate_delta_e(small, big)                                          # noqa: E702
    assert one == pytest.approx(two, rel=1e-3)


def test_the_720p_codec_rule_needs_two_720p_files_in_either_order():
    e = HierarchicalDecisionEngine()
    file = lambda codec, height, kbps: SimpleNamespace(codec=codec, height=height, resolution=f"{height}p", bitrate_kbps=kbps)   # noqa: E731
    low, high = file("x265", 720, 300), file("x264", 1080, 5000)
    assert e._apply_codec_rules(low, high, [], []) is None and e._apply_codec_rules(high, low, [], []) is None
    peer = file("x264", 720, 3000)
    winners = [e._apply_codec_rules(*p, [], [], 50.0, 50.0, {}).winner for p in ((low, peer), (peer, low))]
    assert winners[0] != winners[1]                                      # the same file both times


# ---- 24: the length of the film ----

def _facts(seconds, frames=(None, None)):
    return {"picture_facts": {"seconds": list(seconds), "frames": list(frames)}}


@pytest.mark.parametrize("seconds,frames,expected", [
    ((11763.0, 9763.8), (282030, 234096), ("video2", 1999.2)),         # Director's Cut against the cinema version
    ((9762.0, 11763.0), (None, None), ("video1", 2001.0)),
    ((7200.0, 6912.0), (172800, 172800), None),                        # 24 against 25 frames a second: the same film
    ((7200.0, 7170.0), (172800, 172080), None),                        # half a minute of credits
    ((60.0, 50.0), (1440, 1200), ("video2", 10.0)),                    # a short clip
    ((None, 7200.0), (None, None), None)])
def test_a_clearly_shorter_film_is_found(seconds, frames, expected):
    assert shorter_side(_facts(seconds, frames)) == expected


def _tie(**extra):
    return {"video1": {"filename": "A.mkv"}, "video2": {"filename": "B.mkv"},
            "comparison": {"winner": "tie", "classification": "equivalence", "confidence_basis": "picture_same",
                           "video1_score": 60, "video2_score": 60, **extra}}


def test_of_two_equal_pictures_the_complete_film_is_preferred():
    pair = pair_from_report(_tie(**_facts((7200.0, 6000.0))))
    assert (pair["preference"], pair["preference_rule"]) == ("video1", LONGER_RULE)
    assert pair_from_report(_tie(**_facts((7200.0, 7199.0))))["preference"] is None


# ---- 1: the sound language ----

def test_a_stored_sound_choice_of_another_language_is_not_used():
    report = _tie(winner="video1", classification="soft_preference", decision_stage="audio_tie_break")
    for n in (1, 2):
        report[f"video{n}"]["enhanced"] = {"audio_language": "en"}
    assert pair_from_report(report, lang="eng")["preference"] == "video1"
    assert pair_from_report(report, lang="hin")["preference"] is None


@pytest.mark.parametrize("languages,used", [(("en", "en"), True), (("en", "hi"), False), (("en", ""), True)])
def test_sounds_in_two_languages_never_decide_a_pair(languages, used):
    comp = engine()
    comp.enable_audio_tiebreaker, comp.min_alignment_confidence, comp.audio_tiebreak_min_gap = True, 0.75, 5.0
    comp._audio_quality_score = lambda m: m.quality
    comp._audio_words = lambda m, **k: "sound"
    a, b = (SimpleNamespace(audio_language=lang, quality=q) for lang, q in zip(languages, (90.0, 50.0)))
    assert comp._apply_audio_tiebreak("tie", 40.0, "tie", a, b, 0.95, False, None)[3] is used


# ---- 27: nearly equal sizes ----

def test_a_few_pixels_of_width_decide_nothing_in_quick():
    row = lambda width, rate: {"metadata": (width, 0, rate, 0), "known": dict.fromkeys(("width", "hdr", "bitrate", "lossless_audio"), True)}                 # noqa: E731
    assert _compare(row(3840, 9000), row(3838, 20000)) == _compare(row(3840, 9000), row(3840, 20000)) != 0
    assert _compare(row(3840, 9000), row(1920, 20000)) == -_compare(row(3840, 9000), row(3840, 20000))
