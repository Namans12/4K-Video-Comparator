import logging

from decision_engine import (
    DynamicRange,
    HierarchicalDecisionEngine,
    ReleaseType,
    SourceClass,
    VideoAttributes,
)


def _attrs(source_class: SourceClass) -> VideoAttributes:
    return VideoAttributes(
        filename="sample.mkv",
        resolution="2160p",
        width=3840,
        height=2160,
        codec="x265",
        codec_family="H.265/HEVC",
        bitrate_kbps=20000,
        bit_depth=10,
        dynamic_range=DynamicRange.HDR10,
        source_class=source_class,
        release_type=ReleaseType.SINGLE_SOURCE,
        container="mkv",
        is_hybrid=False,
    )


def test_source_class_rule_skips_unknown_source():
    engine = HierarchicalDecisionEngine(logger=logging.getLogger("test_source_unknown_skip"))
    v1 = _attrs(SourceClass.REMUX)
    v2 = _attrs(SourceClass.UNKNOWN)

    result = engine._check_source_class_rule(v1, v2, lambda *args, **kwargs: "hard-rule")
    assert result is None


def test_source_class_rule_applies_for_known_gap():
    engine = HierarchicalDecisionEngine(logger=logging.getLogger("test_source_known_gap"))
    v1 = _attrs(SourceClass.REMUX)
    v2 = _attrs(SourceClass.ENCODE)

    result = engine._check_source_class_rule(v1, v2, lambda *args, **kwargs: "hard-rule")
    assert result == "hard-rule"
