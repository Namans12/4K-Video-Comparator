"""Tie-break order: stream properties before packaging preferences."""

import logging

from decision_engine import DecisionReason, HierarchicalDecisionEngine, VideoAttributes


def _attrs(name, bit_depth=8, bitrate=20000):
    return VideoAttributes.from_metadata(
        {"filename": name, "codec_family": "hevc", "bit_depth": bit_depth,
         "bitrate_kbps": bitrate, "hdr_format": "SDR",
         "width": 3840, "height": 2160, "resolution_label": "2160p"},
    )


def _tiebreak(v1, v2):
    engine = HierarchicalDecisionEngine(logger=logging.getLogger("tiebreak_order"))
    return engine._apply_tie_breaks(v1, v2, 70.0, 70.0, {}, [])


def test_bit_depth_beats_container_preference():
    # Measured tie: an 8-bit MKV must not beat a 10-bit MP4 on container alone.
    res = _tiebreak(_attrs("Movie.2160p.mkv", bit_depth=8), _attrs("Movie.2160p.mp4", bit_depth=10))
    assert res.winner == "video2"
    assert DecisionReason.BIT_DEPTH in res.reasons
    assert DecisionReason.CONTAINER not in res.reasons


def test_bitrate_beats_container_preference():
    res = _tiebreak(_attrs("Movie.2160p.mkv", bitrate=10000), _attrs("Movie.2160p.mp4", bitrate=30000))
    assert res.winner == "video2"
    assert DecisionReason.CONTAINER not in res.reasons


def test_container_only_breaks_otherwise_identical_and_is_policy_only():
    res = _tiebreak(_attrs("Movie.2160p.mp4"), _attrs("Movie.2160p.mkv"))
    assert res.winner == "video2"
    assert DecisionReason.CONTAINER in res.reasons
    assert res.analytical_confidence == 0.0
    assert res.policy_preference == "video2"


def test_tiebreak_is_order_independent():
    a, b = _attrs("A.2160p.mkv", bit_depth=8), _attrs("B.2160p.mp4", bit_depth=10)
    assert _tiebreak(a, b).winner == "video2"
    assert _tiebreak(b, a).winner == "video1"
