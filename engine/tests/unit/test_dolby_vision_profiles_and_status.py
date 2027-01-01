"""Dolby Vision profile labels (8.1 vs 8.4 ...), 'claims DV but has no RPU', the DV
tie-break and the DV section of the reports."""

import io
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import dolby_vision_analyzer as dva
import enhanced_comparator as ec
from decision_engine import (
    DynamicRange, HierarchicalDecisionEngine, ReleaseType, SourceClass, VideoAttributes,
)
from dolby_vision_analyzer import (
    DV_STATUS_NO_DV, DV_STATUS_OK, DV_STATUS_RPU_MISSING, DV_STATUS_UNKNOWN,
    DolbyVisionAnalyzer, DolbyVisionInspection, DolbyVisionMetadata,
    describe_inspection, dv_report_lines,
)

SUMMARY = """Parsing RPU file...

Summary:
  Frames: 144
  Profile: {profile}
  DM version: 1 (CM v2.9)
  Scene/shot count: 4
  RPU mastering display: 0.0001/1000 nits
  RPU content light level (L1): MaxCLL: 1641.02 nits, MaxFALL: 16.76 nits
  L5 offsets: top=0, bottom=0, left=0, right=0
  L2 trims: 100 nits
"""


def _md(profile, compat, variant="", el=False, level=3):
    return DolbyVisionMetadata(
        profile=profile, level=level, bl_compatible_id=compat, min_pq=0.0001, max_pq=1000.0, avg_pq=500.0,
        total_frames=144, rpu_count=144, has_dynamic_metadata=True, l5_metadata_present=False,
        cross_component=False, scene_count=4, el_present=el, profile_variant=variant)


# ------------------------------------------------------------------ profile labels
@pytest.mark.parametrize("profile, compat, variant, label, base", [
    (8, 1, "", "8.1", "HDR10"),
    (8, 4, "", "8.4", "HLG"),
    (8, 2, "", "8.2", "SDR"),
    (8, 0, "", "8", "none"),          # unknown sub-profile
    (5, 0, "", "5", "none"),
    (7, 6, "FEL", "7 FEL", "HDR10"),
    (7, 6, "MEL", "7 MEL", "HDR10"),
    (7, 6, "", "7", "HDR10"),
])
def test_profile_label_and_base_layer(profile, compat, variant, label, base):
    m = _md(profile, compat, variant)
    assert (m.profile_label, m.base_layer) == (label, base)


def test_summary_parser_takes_level_and_compat_id_from_the_probe_not_hardcoded_zero():
    a = DolbyVisionAnalyzer.__new__(DolbyVisionAnalyzer)
    a.logger = logging.getLogger("dv")
    md81 = a._parse_dovi_summary(SUMMARY.format(profile="8"), {"level": 6, "bl_compatible_id": 1, "el_present": False})
    md84 = a._parse_dovi_summary(SUMMARY.format(profile="8"), {"level": 6, "bl_compatible_id": 4, "el_present": False})
    assert (md81.profile_label, md81.level, md81.base_layer) == ("8.1", 6, "HDR10")
    assert (md84.profile_label, md84.level, md84.base_layer) == ("8.4", 6, "HLG")   # was identical before
    p7 = a._parse_dovi_summary(SUMMARY.format(profile="7 (FEL)"), {"level": 6, "bl_compatible_id": 6, "el_present": True})
    assert (p7.profile, p7.profile_label, p7.el_present) == (7, "7 FEL", True)


def test_81_and_84_are_distinguished_by_the_comparison():
    a = DolbyVisionAnalyzer.__new__(DolbyVisionAnalyzer)
    a.logger = logging.getLogger("dv")
    cmp_ = a.compare(_md(8, 1), _md(8, 4))
    assert (cmp_["v1_profile_label"], cmp_["v2_profile_label"]) == ("8.1", "8.4")
    assert cmp_["base_layer_mismatch"] is True
    assert any("8.1" in r and "8.4" in r for r in cmp_["reasons"])
    assert any("Different base layers" in w for w in cmp_["warnings"])
    same = a.compare(_md(8, 1), _md(8, 1))
    assert same["base_layer_mismatch"] is False and not any("Different base" in w for w in same["warnings"])


def test_dv_equivalence_requires_the_same_full_profile():
    comp = ec.EnhancedVideoComparator.__new__(ec.EnhancedVideoComparator)
    comp.logger = logging.getLogger("t")
    analyzer = DolbyVisionAnalyzer.__new__(DolbyVisionAnalyzer)
    analyzer.logger = logging.getLogger("t")
    _, equiv_same = comp._evaluate_dv_comparison(analyzer, _md(8, 1), _md(8, 1))
    _, equiv_mixed = comp._evaluate_dv_comparison(analyzer, _md(8, 1), _md(8, 4))
    assert equiv_same is True
    assert equiv_mixed is False           # 8.1 and 8.4 are not "the same profile"


# ------------------------------------------------------------------ inspect(): statuses
def _analyzer(monkeypatch, probe, extract=None, info_stdout=None, rpu_bytes=None):
    a = DolbyVisionAnalyzer.__new__(DolbyVisionAnalyzer)
    a.logger = logging.getLogger("dv-inspect")
    a.dovi_tool_path = "dovi_tool"
    a.ffprobe_path = "ffprobe"
    monkeypatch.setattr(a, "is_available", lambda: True)
    monkeypatch.setattr(a, "_probe_dv_signaling", lambda p: dict(probe))

    def fake_extract(video_path, rpu_path, cancel_event):
        if rpu_bytes is not None:
            Path(rpu_path).write_bytes(rpu_bytes)
        return extract

    monkeypatch.setattr(a, "_extract_rpu_with_fallbacks", fake_extract)
    monkeypatch.setattr(dva, "run_bounded", lambda *a_, **k: SimpleNamespace(
        returncode=0 if info_stdout is not None else 1, stdout=info_stdout or "", stderr="boom"))
    return a


SIG81 = {"has_dv": True, "rpu_present": True, "profile": 8, "level": 3, "bl_compatible_id": 1, "el_present": False}


def test_genuine_dv_is_ok_and_labelled(monkeypatch):
    a = _analyzer(monkeypatch, SIG81, extract=(True, "direct", ""), info_stdout=SUMMARY.format(profile="8"), rpu_bytes=b"x" * 10)
    r = a.inspect(Path("a.mkv"))
    assert r.status == DV_STATUS_OK and r.metadata.profile_label == "8.1"


def test_no_dv_signalling_is_no_dv(monkeypatch):
    a = _analyzer(monkeypatch, {"has_dv": False, "rpu_present": False, "profile": 0, "level": 0,
                                "bl_compatible_id": 0, "el_present": False})
    assert a.inspect(Path("a.mkv")).status == DV_STATUS_NO_DV


def test_claims_dv_but_rpu_file_is_empty_is_rpu_missing(monkeypatch):
    """Exactly what dovi_tool does on a file whose RPUs were stripped (0-byte rpu.bin)."""
    a = _analyzer(monkeypatch, SIG81, extract=(False, "none", "no RPU"), rpu_bytes=b"")
    r = a.inspect(Path("stripped.mkv"))
    assert r.status == DV_STATUS_RPU_MISSING and r.base_layer == "HDR10"


@pytest.mark.parametrize("message", [
    "Error: No RPU was found in input file",                      # dovi_tool >= 2.3.4: errors, writes no file
    "dovi_tool: no RPU found",
])
def test_dovi_tool_reporting_no_rpu_without_a_file_is_rpu_missing(monkeypatch, message):
    """dovi_tool 2.3.1 wrote a 0-byte rpu.bin for a stripped file; 2.3.4 fails with a message instead.
    Both mean 'DV is claimed but there is no RPU'; treating the second as 'unknown' would give a
    stripped file full Dolby Vision credit."""
    a = _analyzer(monkeypatch, SIG81, extract=(False, "none", message))     # no rpu file written
    r = a.inspect(Path("stripped.mkv"))
    assert r.status == DV_STATUS_RPU_MISSING and r.base_layer == "HDR10"


def test_container_declaring_no_rpu_is_rpu_missing(monkeypatch):
    a = _analyzer(monkeypatch, dict(SIG81, rpu_present=False))
    assert a.inspect(Path("a.mkv")).status == DV_STATUS_RPU_MISSING


@pytest.mark.parametrize("message", ["cancelled", "timed out after 600s"])
def test_cancel_and_timeout_are_unknown_never_a_penalty(monkeypatch, message):
    a = _analyzer(monkeypatch, SIG81, extract=(False, "none", message), rpu_bytes=b"")
    assert a.inspect(Path("a.mkv")).status == DV_STATUS_UNKNOWN


def test_tool_failure_without_a_file_is_unknown_not_rpu_missing(monkeypatch):
    a = _analyzer(monkeypatch, SIG81, extract=(False, "none", "dovi_tool crashed"))   # no rpu file written
    assert a.inspect(Path("a.mkv")).status == DV_STATUS_UNKNOWN


def test_hlg_base_layer_is_reported_for_a_stripped_84_file(monkeypatch):
    a = _analyzer(monkeypatch, dict(SIG81, bl_compatible_id=4), extract=(False, "none", ""), rpu_bytes=b"")
    r = a.inspect(Path("a.mkv"))
    assert r.status == DV_STATUS_RPU_MISSING and r.base_layer == "HLG"


# ------------------------------------------------------------------ comparator: effective format
def _comparator_with_report(report):
    comp = ec.EnhancedVideoComparator.__new__(ec.EnhancedVideoComparator)
    comp.logger = logging.getLogger("t")
    comp._dv_report = report
    return comp


def test_a_dv_label_without_rpu_is_judged_as_its_base_layer():
    comp = _comparator_with_report({
        "video1": {"status": "ok", "effective_hdr_format": "Dolby Vision"},
        "video2": {"status": "rpu_missing", "effective_hdr_format": "HDR10"}})
    m1 = SimpleNamespace(hdr_format="Dolby Vision", filename="a")
    m2 = SimpleNamespace(hdr_format="Dolby Vision", filename="b")
    d1, d2 = comp._decision_metadata(m1, m2)
    assert (d1.hdr_format, d2.hdr_format) == ("Dolby Vision", "HDR10")
    assert m2.hdr_format == "Dolby Vision"        # the original (shown in the report) is untouched


def test_unknown_status_is_not_reclassified():
    comp = _comparator_with_report({"video1": {"status": "unknown"}, "video2": {"status": "no_dv"}})
    m1 = SimpleNamespace(hdr_format="Dolby Vision")
    m2 = SimpleNamespace(hdr_format="HDR10")
    d1, d2 = comp._decision_metadata(m1, m2)
    assert d1 is m1 and d2 is m2


def test_build_dv_report_flags_the_stripped_file():
    comp = _comparator_with_report(None)
    comp._dv_metadata = {1: SimpleNamespace(hdr_format="Dolby Vision"), 2: SimpleNamespace(hdr_format="Dolby Vision")}
    ok = DolbyVisionInspection(DV_STATUS_OK, metadata=_md(8, 1), signaling=SIG81)
    stripped = DolbyVisionInspection(DV_STATUS_RPU_MISSING, signaling=SIG81, message="no RPU")
    rep = comp._build_dv_report({1: ok, 2: stripped}, None)
    assert rep["video1"]["profile_label"] == "8.1" and rep["video1"]["effective_hdr_format"] == "Dolby Vision"
    assert rep["video2"]["status"] == "rpu_missing" and rep["video2"]["effective_hdr_format"] == "HDR10"
    assert any("NOT Dolby Vision" in w for w in rep["warnings"])


# ------------------------------------------------------------------ decision engine: DV tie-break
def _attrs(name, dr, bit_depth=10, bitrate=20000):
    return VideoAttributes(
        filename=name, resolution="2160p", width=3840, height=2160, codec="x265", codec_family="H.265/HEVC",
        bitrate_kbps=bitrate, bit_depth=bit_depth, dynamic_range=dr, source_class=SourceClass.UNKNOWN,
        release_type=ReleaseType.SINGLE_SOURCE, container="mkv", is_hybrid=False)


def _tiebreak(v1, v2):
    eng = HierarchicalDecisionEngine(logger=logging.getLogger("dr"))
    return eng._apply_tie_breaks(v1, v2, 50.0, 50.0, {}, [])


@pytest.mark.parametrize("hi, lo", [
    (DynamicRange.DOLBY_VISION, DynamicRange.HDR10),
    (DynamicRange.DOLBY_VISION, DynamicRange.HDR10_PLUS),
    (DynamicRange.HDR10_PLUS, DynamicRange.HDR10),
    (DynamicRange.HDR10, DynamicRange.SDR),
])
def test_dynamic_range_hierarchy_breaks_a_pixel_tie_in_either_slot(hi, lo):
    a = _tiebreak(_attrs("a", hi), _attrs("b", lo))
    b = _tiebreak(_attrs("a", lo), _attrs("b", hi))
    assert (a.winner, b.winner) == ("video1", "video2")
    assert a.decision_stage == "tie_break" and a.analytical_confidence == 0.0     # a labelled policy preference
    assert a.hard_rule_triggered.startswith("DYNAMIC_RANGE:")


def test_dynamic_range_tiebreak_never_beats_a_measured_difference():
    eng = HierarchicalDecisionEngine(logger=logging.getLogger("dr"))
    res = eng.decide(_attrs("dv", DynamicRange.HDR10), _attrs("sdr", DynamicRange.HDR10),
                     {"information_preservation": (40.0, 80.0), "noise_handling": (40.0, 80.0)})
    assert res.winner == "video2" and res.decision_stage == "weighted_scoring"


def test_equal_or_unknown_dynamic_range_has_no_preference():
    same = _tiebreak(_attrs("a", DynamicRange.HDR10), _attrs("b", DynamicRange.HDR10))
    unk = _tiebreak(_attrs("a", DynamicRange.UNKNOWN), _attrs("b", DynamicRange.HDR10))
    assert same.winner == "tie" and unk.winner == "tie"


def test_dynamic_range_outranks_bit_depth_in_the_tie_break_order():
    r = _tiebreak(_attrs("a", DynamicRange.HDR10, bit_depth=8), _attrs("b", DynamicRange.DOLBY_VISION, bit_depth=10))
    assert r.winner == "video2" and "DYNAMIC_RANGE" in r.hard_rule_triggered


# ------------------------------------------------------------------ reports
REPORT = {
    "video1": {"status": "ok", "profile_label": "8.4", "base_layer": "HLG", "level": 3, "rpu_frames": 144,
               "total_frames": 144, "scene_count": 4, "dynamic_metadata": True, "quality_score": 62.5,
               "mastering_display_nits": [0.005, 1000.0], "declared_hdr_format": "Dolby Vision",
               "effective_hdr_format": "Dolby Vision"},
    "video2": {"status": "rpu_missing", "signaled_profile": 8, "declared_hdr_format": "Dolby Vision",
               "effective_hdr_format": "HDR10"},
    "comparison": None,
    "warnings": ["Video 2 claims Dolby Vision (profile 8) but contains no RPU, so it is NOT Dolby Vision"],
}


def test_report_lines_state_profile_base_layer_and_missing_rpu():
    text = "\n".join(dv_report_lines(REPORT))
    assert "profile 8.4 (HLG base layer)" in text and "level 3" in text and "62.5/100" in text
    assert "contains NO RPU" in text and "Judged as HDR10" in text
    assert dv_report_lines(None) == [] and dv_report_lines({}) == []


def test_text_report_section(tmp_path):
    from video_comparator import MovieVideoComparator as M
    buf = io.StringIO()
    M._write_dv_section(buf, REPORT)
    out = buf.getvalue()
    assert out.startswith("DOLBY VISION:") and "profile 8.4" in out and "NO RPU" in out
    empty = io.StringIO()
    M._write_dv_section(empty, None)
    assert empty.getvalue() == ""


def test_html_section_escapes_and_renders():
    from html_report_generator import HTMLReportGenerator
    gen = HTMLReportGenerator.__new__(HTMLReportGenerator)
    rep = dict(REPORT, warnings=["<script>alert(1)</script> bad"])
    html = gen._create_dv_section({"dv_report": rep})
    assert "profile 8.4" in html and "<script>" not in html and "&lt;script&gt;" in html
    assert gen._create_dv_section({"dv_report": None}) == ""


def test_report_flags_container_versus_bitstream_profile_mismatch():
    rep = {"video1": {"status": "ok", "profile": 8, "profile_label": "8", "base_layer": "HDR10", "level": 3,
                      "signaled_profile": 7, "rpu_frames": 10, "total_frames": 10, "scene_count": 1,
                      "dynamic_metadata": True, "quality_score": 50.0, "mastering_display_nits": None},
           "video2": {"status": "no_dv", "declared_hdr_format": "HDR10"}}
    text = "\n".join(dv_report_lines(rep))
    assert "container signals Dolby Vision profile 7" in text and "RPU in the video stream is profile 8" in text
    same = dict(rep, video1=dict(rep["video1"], signaled_profile=8))
    assert "container signals" not in "\n".join(dv_report_lines(same))


REAL_234_SUMMARY = """Parsing RPU file...

Summary:
  Frames: 208606
  Profile: 8
  DM version: 2 (CM v4.0)
  Scene/shot count: 2300
  RPU mastering display: 0.0001/1000 nits
  RPU content light level (L1): MaxCLL: 487.02 nits, MaxFALL: 49.49 nits
  L6 metadata: Mastering display: 0.0001/1000 nits. MaxCLL: 0 nits, MaxFALL: 0 nits
  L5 offsets: top=N/A, bottom=N/A, left=N/A, right=N/A
  L2 trims: 100 nits, 600 nits, 1000 nits
  L8 trims: 100 nits
  L9 MDP: BT.2020
"""


def test_rpu_content_peak_is_read_from_the_l1_line_not_the_empty_l6_line():
    """The mastering display is only a ceiling; the RPU's MaxCLL is the grade's real peak (dovi_tool 2.3.4 output)."""
    a = DolbyVisionAnalyzer.__new__(DolbyVisionAnalyzer)
    a.logger = logging.getLogger("dv-parse")
    md = a._parse_dovi_summary(REAL_234_SUMMARY, dict(SIG81))
    assert md.max_cll_nits == pytest.approx(487.02) and md.max_fall_nits == pytest.approx(49.49)
    assert md.max_pq == 1000.0 and md.scene_count == 2300
    from dolby_vision_analyzer import describe_inspection, dv_report_lines, DolbyVisionInspection
    entry = describe_inspection(DolbyVisionInspection(DV_STATUS_OK, metadata=md, signaling=dict(SIG81)))
    assert entry["max_cll_nits"] == pytest.approx(487.02)
    assert any("MaxCLL" in line and "487" in line for line in dv_report_lines({"video1": entry}))
