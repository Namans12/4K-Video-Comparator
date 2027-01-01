"""When the axis-win count and the weighted score disagree, the verdict must not be a
confident named win (found by the end-to-end accuracy suite: a 2 s clip's CRF40 copy
"won" by one axis while its weighted score was lower)."""

import logging

from decision_engine import (
    DynamicRange, HierarchicalDecisionEngine, ReleaseType, SourceClass, VideoAttributes,
)


def _attrs(name, bitrate=20000, bit_depth=10):
    return VideoAttributes(
        filename=name, resolution="2160p", width=3840, height=2160, codec="x265",
        codec_family="H.265/HEVC", bitrate_kbps=bitrate, bit_depth=bit_depth,
        dynamic_range=DynamicRange.SDR, source_class=SourceClass.UNKNOWN,
        release_type=ReleaseType.SINGLE_SOURCE, container="mkv", is_hybrid=False,
    )


def _decide(axes, v1=None, v2=None):
    engine = HierarchicalDecisionEngine(logger=logging.getLogger("conflict"))
    return engine.decide(v1 or _attrs("a.mkv"), v2 or _attrs("b.mkv"), axes)


# one low-weight axis won by v1 (>3), v2 slightly ahead (<=3, so no axis win) on the heavy axes
THIN_CONFLICT = {
    "information_preservation": (50.0, 52.9),
    "noise_handling": (50.0, 52.9),
    "motion_integrity": (50.0, 52.9),
    "compression_damage": (60.0, 50.0),
}


def test_thin_conflict_falls_to_tie_break_not_an_analytical_win():
    res = _decide(THIN_CONFLICT, v1=_attrs("a.mkv", bitrate=9000), v2=_attrs("b.mkv", bitrate=30000))
    assert res.weighted_score_v2 > res.weighted_score_v1           # weighted points at v2
    assert res.decision_stage == "tie_break"                       # not 'weighted_scoring'
    assert res.analytical_confidence == 0.0                        # a policy preference, not a measured win
    assert res.winner == "video2"                                  # decided by the objective bitrate rule
    assert any("evidence too thin" in w for w in res.warnings)


def test_thin_conflict_is_order_independent():
    a, b = _attrs("a.mkv", bitrate=9000), _attrs("b.mkv", bitrate=30000)
    swapped = {k: (v2, v1) for k, (v1, v2) in THIN_CONFLICT.items()}
    assert _decide(THIN_CONFLICT, a, b).winner == "video2"
    assert _decide(swapped, b, a).winner == "video1"


def test_clear_weighted_gap_outweighs_a_thin_axis_count():
    axes = {
        "compression_damage": (60.0, 50.0),       # v1 wins (+10)
        "texture_preservation": (60.0, 50.0),     # v1 wins (+10)
        "information_preservation": (30.0, 90.0), # v2 wins big, heaviest weight
    }
    res = _decide(axes)
    assert res.decision_stage == "weighted_scoring"
    assert res.winner == "video2"
    assert res.analytical_confidence <= 60.0
    assert any("clear gap" in w for w in res.warnings)


def test_two_axis_majority_kept_but_confidence_capped_when_weighted_disagrees():
    axes = {
        "compression_damage": (53.5, 50.0),        # v1 wins
        "hdr_fidelity": (53.5, 50.0),      # (ignored for SDR weighting is fine either way)
        "texture_preservation": (53.5, 50.0),      # v1 wins
        "information_preservation": (50.0, 52.9),  # v2 ahead, no axis win
        "noise_handling": (50.0, 52.9),
        "motion_integrity": (50.0, 52.9),
    }
    res = _decide(axes)
    assert res.weighted_score_v2 > res.weighted_score_v1   # precondition: the evidence really conflicts
    assert res.winner == "video1"
    assert res.analytical_confidence <= 55.0
    assert any("axis majority" in w for w in res.warnings)


def test_agreeing_evidence_is_unchanged():
    axes = {"information_preservation": (80.0, 50.0), "noise_handling": (80.0, 50.0),
            "motion_integrity": (70.0, 50.0)}
    res = _decide(axes)
    assert res.winner == "video1" and res.decision_stage == "weighted_scoring"
    assert res.analytical_confidence >= 70.0
    assert not res.warnings
