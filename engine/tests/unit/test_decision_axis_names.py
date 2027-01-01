"""The decision step must use the axis names the scorer really produces (defect H2:
it looked for 'hdr_tonemap_fidelity' while the scorer calls the axis 'hdr_fidelity')."""

import logging

import decision_engine as de
from axis_scoring import DegradationAxes
from decision_engine import (
    DynamicRange, HierarchicalDecisionEngine, ReleaseType, SourceClass, VideoAttributes,
)


def _attrs(name, dr):
    return VideoAttributes(
        filename=name, resolution="2160p", width=3840, height=2160, codec="x265",
        codec_family="H.265/HEVC", bitrate_kbps=20000, bit_depth=10,
        dynamic_range=dr, source_class=SourceClass.UNKNOWN,
        release_type=ReleaseType.SINGLE_SOURCE, container="mkv", is_hybrid=False,
    )


def _contribs(axes, dr1, dr2):
    engine = HierarchicalDecisionEngine(logger=logging.getLogger("axisnames"))
    return engine._calculate_weighted_scores(axes, _attrs("a.mkv", dr1), _attrs("b.mkv", dr2))[2]


AXES = {"hdr_fidelity": (70.0, 60.0), "noise_handling": (50.0, 50.0)}


def test_every_weight_table_key_is_a_produced_axis_name():
    produced = {a["name"] for a in DegradationAxes.get_all_axes()}
    assert set(de.AXIS_WEIGHTS) <= produced
    assert set(de.IGNORED_AXES) <= produced
    assert set(HierarchicalDecisionEngine._AXIS_REASON_MAP) <= produced


def test_hdr_vs_hdr_axis_carries_full_weight():
    c = _contribs(AXES, DynamicRange.HDR10, DynamicRange.DOLBY_VISION)
    assert c["hdr_fidelity"]["weight"] == 0.15


def test_hdr_vs_sdr_axis_is_reduced():
    c = _contribs(AXES, DynamicRange.HDR10, DynamicRange.SDR)
    assert c["hdr_fidelity"]["weight"] == 0.15 * 0.5


def test_old_axis_name_is_still_accepted_as_alias():
    res = HierarchicalDecisionEngine(logger=logging.getLogger("alias")).decide(
        _attrs("a.mkv", DynamicRange.SDR), _attrs("b.mkv", DynamicRange.SDR),
        {"hdr_tonemap_fidelity": (70.0, 60.0), "noise_handling": (50.0, 50.0)})
    assert "hdr_fidelity" in res.axis_contributions
    assert "hdr_tonemap_fidelity" not in res.axis_contributions
