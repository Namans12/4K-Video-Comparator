import logging

from decision_engine import (
    DynamicRange, HierarchicalDecisionEngine, ReleaseType, SourceClass, VideoAttributes,
)


def _dv_attrs(name):
    return VideoAttributes(
        filename=name, resolution="2160p", width=3840, height=2160, codec="x265",
        codec_family="H.265/HEVC", bitrate_kbps=20000, bit_depth=10,
        dynamic_range=DynamicRange.DOLBY_VISION, source_class=SourceClass.UNKNOWN,
        release_type=ReleaseType.SINGLE_SOURCE, container="mkv", is_hybrid=False,
    )


def test_dv_quality_hard_rule_reports_analytical_confidence():
    engine = HierarchicalDecisionEngine(logger=logging.getLogger("sweep_dv"))
    engine.dv_comparison = {
        "winner": "video2", "confidence": 90, "v1_quality": 40.0, "v2_quality": 80.0,
        "verdict": "Video 2 has superior DV implementation",
    }
    result = engine.decide(_dv_attrs("a.mkv"), _dv_attrs("b.mkv"), {"noise_handling": (50.0, 50.0)})
    assert result.decision_stage == "hard_rules"
    assert result.winner == "video2"
    # Every other hard rule sets analytical_confidence == confidence; this one left 0.0.
    assert result.analytical_confidence == result.confidence > 0
