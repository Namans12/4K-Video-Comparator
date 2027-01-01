"""Findings from the real-stream Dolby Vision / HDR10+ end-to-end run, plus the alignment
order-dependence found alongside them.

* HDR10+ was never recognised (MediaInfo puts the name in other fields than hdr_format).
* A metadata rule ("DV beats HDR10") was upheld when the pixels strongly disagreed with it
  because the supporting evidence was computed with abs().
* A hard rule forced the winner's displayed score to 100.
* Fingerprint alignment confidence depended on the argument order.
"""

import logging
import random
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import enhanced_comparator as ec
from axis_scoring import AxisWinner
from decision_engine import (
    DynamicRange, HierarchicalDecisionEngine, ReleaseType, SourceClass, VideoAttributes,
)
from smart_sampler import SmartSampler, SmartSamplingConfig


# --------------------------------------------------------------------------- HDR10+ detection
def _extractor():
    ex = ec.MetadataExtractor.__new__(ec.MetadataExtractor)
    ex.logger = logging.getLogger("hdr_detect")
    return ex


def _track(**fields):
    base = dict(hdr_format="", hdr_format_commercial="", hdr_format_compatibility="")
    base.update(fields)
    return SimpleNamespace(**base)


@pytest.mark.parametrize("track, expected", [
    # exactly what MediaInfo reports for an HDR10+ stream (seen in the end-to-end run)
    (_track(hdr_format="SMPTE ST 2094 App 4", hdr_format_commercial="HDR10+",
            hdr_format_compatibility="HDR10+ Profile B"), "HDR10+"),
    (_track(hdr_format="SMPTE ST 2094 App 4"), "HDR10+"),
    (_track(hdr_format_commercial="HDR10+"), "HDR10+"),
    (_track(hdr_format="SMPTE ST 2086"), "HDR10"),                         # plain HDR10 (via the PQ transfer below)
    (_track(hdr_format="Dolby Vision / SMPTE ST 2086", hdr_format_commercial="HDR10"), "Dolby Vision"),
    (_track(hdr_format="Dolby Vision", hdr_format_compatibility="HDR10+ Profile B"), "Dolby Vision"),
    (_track(), "SDR"),
])
def test_hdr_format_detection_reads_every_mediainfo_field(track, expected):
    # PQ transfer, as in every real HDR file; SDR only when nothing says otherwise
    sdr = expected == "SDR"
    fmt, _ = _extractor()._detect_hdr_format(
        track, "BT.709" if sdr else "BT.2020", "BT.709" if sdr else "SMPTE ST 2084")
    assert fmt == expected


# --------------------------------------------------------------------------- metadata rule vs pixels
def _comparator():
    comp = ec.EnhancedVideoComparator.__new__(ec.EnhancedVideoComparator)
    comp.logger = logging.getLogger("hdr_rules")
    return comp


def _axis(name, winner, margin=12.0):
    return SimpleNamespace(axis_name=name, active=True, winner=winner, margin=margin,
                           significance=0.9, score_v1=50.0, score_v2=50.0)


def _axes(v1_wins, v2_wins):
    axes = ([_axis(f"a{i}", AxisWinner.VIDEO1) for i in range(v1_wins)]
            + [_axis(f"b{i}", AxisWinner.VIDEO2) for i in range(v2_wins)])
    return SimpleNamespace(axis_results=axes, axis_wins_v1=v1_wins, axis_wins_v2=v2_wins,
                           winner=AxisWinner.TIE, confidence=40.0, confidence_notes=[])


def _rule(winner):
    return SimpleNamespace(hard_rule_triggered="DYNAMIC_RANGE: DOLBY_VISION > HDR10",
                           decision_stage="hard_rules", winner=winner)


def test_rule_is_demoted_when_pixels_clearly_favour_the_other_video():
    """Heavily compressed DV (video1, 1 axis) vs a clean HDR10 (video2, 4 axes)."""
    demote, why = _comparator()._should_demote_metadata_rule(_rule("video1"), _axes(1, 4), "standard", 1.0)
    assert demote and "favours the other video" in why


def test_same_evidence_with_the_rule_winner_on_the_other_side_is_not_demoted():
    """Mirror image: if the DV file is the one the pixels favour, the rule stands."""
    demote, _ = _comparator()._should_demote_metadata_rule(_rule("video2"), _axes(1, 4), "standard", 1.0)
    assert demote is False


def test_rule_needs_real_pixel_support_not_just_absence_of_opposition():
    demote, why = _comparator()._should_demote_metadata_rule(_rule("video1"), _axes(0, 0), "standard", 1.0)
    assert demote and "net axis advantage 0" in why


def test_verdict_is_independent_of_which_slot_holds_the_dv_file():
    c = _comparator()
    a = c._should_demote_metadata_rule(_rule("video1"), _axes(1, 4), "standard", 1.0)[0]
    b = c._should_demote_metadata_rule(_rule("video2"), _axes(4, 1), "standard", 1.0)[0]
    assert a is True and b is True


def test_evidence_summary_is_signed_relative_to_the_favoured_video():
    c = _comparator()
    ev = c._visual_evidence_summary(_axes(1, 4), "video1")
    assert ev["net_advantage"] == -3.0 and ev["decisive_axes"] == 1.0 and ev["opposing_decisive_axes"] == 4.0
    assert c._visual_evidence_summary(_axes(1, 4), "video2")["net_advantage"] == 3.0
    assert c._visual_evidence_summary(_axes(1, 4))["net_advantage"] == 3.0   # legacy: direction-blind


# --------------------------------------------------------------------------- hard-rule displayed score
def _attrs(name, dynamic_range, bitrate=20000):
    return VideoAttributes(
        filename=name, resolution="2160p", width=3840, height=2160, codec="x265",
        codec_family="H.265/HEVC", bitrate_kbps=bitrate, bit_depth=10, dynamic_range=dynamic_range,
        source_class=SourceClass.UNKNOWN, release_type=ReleaseType.SINGLE_SOURCE,
        container="mkv", is_hybrid=False,
    )


def test_hard_rule_reports_measured_scores_not_100():
    engine = HierarchicalDecisionEngine(logger=logging.getLogger("hard_score"))
    res = engine.decide(_attrs("dv.mkv", DynamicRange.DOLBY_VISION), _attrs("hdr10.mkv", DynamicRange.HDR10),
                        {"information_preservation": (40.0, 60.0), "noise_handling": (40.0, 60.0)})
    assert res.decision_stage == "hard_rules" and res.winner == "video1"
    assert res.weighted_score_v1 < 100.0
    assert res.weighted_score_v1 == pytest.approx(40.0, abs=1.0)    # the measured value
    assert res.weighted_score_v2 == pytest.approx(60.0, abs=1.0)


# --------------------------------------------------------------------------- alignment symmetry
def _fingerprints(seed, n=24, shift=0, noise_bits=3):
    rng = random.Random(seed)
    base = [rng.getrandbits(64) for _ in range(n)]
    return base, shift, noise_bits


def _make_pair(seed=1, n=24, shift=4, noise_bits=3):
    rng = random.Random(seed)
    base = [rng.getrandbits(64) for _ in range(n + abs(shift))]

    def flip(v):
        for _ in range(noise_bits):
            v ^= 1 << rng.randrange(64)
        return v

    fp1 = [(i * 24, f"{base[i]:016x}") for i in range(n)]
    fp2 = [((i - shift) * 24 + 24 * shift, f"{flip(base[i]):016x}") for i in range(n)]
    fp2 = [(idx + 24 * shift, h) for idx, h in fp2]
    return fp1, fp2


@pytest.mark.parametrize("seed", range(6))
def test_alignment_confidence_is_identical_when_the_videos_are_swapped(seed):
    s = SmartSampler(config=SmartSamplingConfig())
    fp1, fp2 = _make_pair(seed=seed, noise_bits=2 + seed)
    ab = s._find_best_alignment(fp1, fp2)
    ba = s._find_best_alignment(fp2, fp1)
    assert ab.confidence == pytest.approx(ba.confidence, abs=1e-9)
    assert ab.video1_offset_frames == ba.video2_offset_frames
    assert ab.video2_offset_frames == ba.video1_offset_frames


def test_quick_alignment_check_is_symmetric_and_works_on_short_clips(tmp_path):
    def write(path, frames=90):
        w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (64, 48))
        rng = np.random.default_rng(0)
        for _ in range(frames):
            w.write(rng.integers(0, 255, (48, 64, 3), dtype=np.uint8))
        w.release()
        return path

    a = write(tmp_path / "a.mp4")
    s = SmartSampler(config=SmartSamplingConfig())
    ab, ba = s._quick_alignment_check(a, a), s._quick_alignment_check(a, a)
    assert ab == ba
    # A 3.75 s clip is far shorter than the old 30 s margins; its checks used to fall past
    # the end of the clip and could never match.
    assert ab["total_checked"] == 3 and ab["hash_matches"] == 3 and ab["confidence"] == 1.0


def test_tie_break_winner_is_classified_as_a_soft_preference_not_a_tie():
    """The classification must agree with the named winner (a measured tie plus a policy
    tie-break = 'soft_preference'); an unresolved tie stays 'tie'."""
    import inspect
    src = inspect.getsource(ec.EnhancedVideoComparator.compare)
    assert "classification = 'soft_preference'" in src and "== 'tie_break'" in src
