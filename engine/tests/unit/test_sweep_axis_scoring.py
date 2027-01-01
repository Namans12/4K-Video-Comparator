import math

import pytest

from axis_scoring import (
    AxisResult, AxisScorer, AxisWinner, ConfidenceCalculator, SceneAxisWins,
)


def _axis(results, name):
    return next(r for r in results if r.axis_name == name)


# --------------------------------------------------------------------------- NaN handling

def test_nan_evidence_metric_is_not_scored_as_perfect():
    scorer = AxisScorer()
    v1 = {"sharpness": float("nan"), "edge_preservation": 20.0}
    v2 = {"sharpness": 200.0, "edge_preservation": 20.0}
    r = _axis(scorer.score_axes(v1, v2), "detail_preservation")
    # NaN used to clip to 100 ("perfect") for video 1 only, handing it the axis.
    assert math.isfinite(r.score_v1) and math.isfinite(r.score_v2)
    assert r.evidence_v1 == pytest.approx(r.evidence_v2)
    assert r.winner == AxisWinner.TIE


def test_nan_penalty_metric_is_not_scored_as_worst():
    scorer = AxisScorer()
    v1 = {"sharpness": 400.0, "halo_score": float("nan")}
    v2 = {"sharpness": 400.0, "halo_score": 10.0}
    r = _axis(scorer.score_axes(v1, v2), "detail_preservation")
    # A NaN penalty used to become the maximum penalty (100) for video 1 only.
    assert r.penalty_v1 == pytest.approx(r.penalty_v2)
    assert r.winner == AxisWinner.TIE


def test_finite_metrics_still_scored_normally():
    scorer = AxisScorer()
    r = _axis(scorer.score_axes({"sharpness": 800.0}, {"sharpness": 100.0}), "detail_preservation")
    assert r.winner == AxisWinner.VIDEO1


# --------------------------------------------------------------------------- source detection

@pytest.mark.parametrize("name", [
    "American.Sniper.2014.2160p.UHD.mp4",
    "Camp.Rock.2008.2160p.mp4",
    "Scam.1992.2160p.mp4",
    "Cameron.Crowe.Documentary.2160p.mp4",
])
def test_titles_containing_cam_are_not_cam_rips(name):
    assert AxisScorer()._detect_source_type(name) != "cam"


@pytest.mark.parametrize("name", [
    "Movie.2020.CAM.mp4",
    "Movie.2020.HDCAM.x.mp4",
    "Movie.2020.TELESYNC.mp4",
])
def test_real_cam_tags_are_still_detected(name):
    assert AxisScorer()._detect_source_type(name) == "cam"


# --------------------------------------------------------------------------- confidence caps

def _result(name, winner, margin):
    return AxisResult(
        axis_name=name, display_name=name, description="", evidence_v1=0, evidence_v2=0,
        penalty_v1=0, penalty_v2=0, score_v1=0, score_v2=0, winner=winner, margin=margin,
        confidence=1.0, evidence_metrics=[], penalty_metrics=[], significance=1.0, stability=1.0,
    )


def _scenes(results):
    # Scene-level winners all agree -> scene consistency 1.0 (the +10% bonus is maximal).
    winners = {r.axis_name: AxisWinner.VIDEO1 for r in results}
    return [SceneAxisWins("dark", winners, 5), SceneAxisWins("midtone", dict(winners), 5)]


@pytest.mark.parametrize("v1_wins,cap", [(2, 60.0), (3, 65.0), (4, 70.0)])
def test_tier_caps_hold_after_scene_consistency_bonus(v1_wins, cap):
    names = ["motion_integrity", "noise_handling", "compression_damage", "hdr_fidelity",
             "information_preservation", "detail_preservation"]
    results = [_result(n, AxisWinner.VIDEO1 if i < v1_wins else AxisWinner.TIE,
                       25.0 if i < v1_wins else 0.0)
               for i, n in enumerate(names)]
    conf, _ = ConfidenceCalculator().calculate(results, _scenes(results), resolution_mismatch=False)
    # Perfectly consistent scenes used to multiply the capped value by 1.1 (60 -> 66, 70 -> 77).
    assert conf <= cap + 1e-9
    assert conf > cap - 1.0  # and the cap is still reachable
