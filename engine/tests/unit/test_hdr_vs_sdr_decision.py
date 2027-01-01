"""HDR / Dolby Vision versus SDR is decided on measurements (real HDR delivery + pictures in one display
domain), not on labels or on the filename's source class alone."""

import logging
from types import SimpleNamespace

import numpy as np
import pytest

import enhanced_comparator as ec
import hdr_tonemap as ht
from axis_scoring import AxisWinner
from hdr_implementation import pq_nits_to_signal


def _comp():
    comp = ec.EnhancedVideoComparator.__new__(ec.EnhancedVideoComparator)
    comp.logger = logging.getLogger("test_hdr_vs_sdr")
    comp.require_alignment_for_hard_rules = True
    comp.min_alignment_confidence = 0.75
    comp.confidence_calibration = True
    comp.enable_audio_tiebreaker = True
    comp.audio_tiebreak_min_gap = 12.0
    return comp


def _meta(name, hdr, tc="", bitrate=8000):
    return SimpleNamespace(
        filename=name, resolution_label="4K UHD", width=3840, height=2160, codec_family="H.265/HEVC",
        bitrate_kbps=bitrate, bit_depth=10, hdr_format=hdr, transfer_characteristics=tc)


DV_WEBRIP = _meta("Movie.2026.2160p.WEBRip.DV.HDR.x265-GRP.mkv", "Dolby Vision")
SDR_WEBDL = _meta("Movie.2026.2160p.WEB.h265-OTHER.mkv", "SDR", bitrate=12000)
DV_REPORT = {"video1": {"status": "ok", "base_layer": "HDR10", "profile_label": "8.1", "quality_score": 100.0},
             "video2": {"status": "not_dv"}}


def _axis(name, winner, margin=0.0, sig=0.0, s1=50.0, s2=50.0):
    return SimpleNamespace(axis_name=name, active=True, winner=winner, margin=margin, significance=sig,
                           score_v1=s1, score_v2=s2)


def _axis_result(wins1, wins2, axes, confidence=70.0):
    return SimpleNamespace(axis_results=axes, axis_wins_v1=wins1, axis_wins_v2=wins2,
                           winner=AxisWinner.TIE, confidence=confidence, confidence_notes=[])


def _setup(comp, m1, m2, v1_verdict="genuine", dv_report=DV_REPORT):
    comp._setup_common_domain(m1, m2, dv_report)
    comp._hdr_assessment = {
        "sdr_vs_hdr": comp._sdr_vs_hdr, "common_domain": bool(comp._domain_map), "hdr_side": 1, "decision": "",
        "video1": {"verdict": v1_verdict, "reason": "test"}, "video2": {"verdict": "sdr", "reason": ""}}
    return comp


# ---------------------------------------------------------------- which pairs need a common domain
def test_dv_versus_sdr_maps_only_the_hdr_side_with_the_rpu_base_layer_curve():
    comp = _comp()
    comp._setup_common_domain(DV_WEBRIP, SDR_WEBDL, DV_REPORT)
    assert comp._sdr_vs_hdr is True and comp._domain_map == {1: "pq"}


def test_hlg_base_layer_dolby_vision_uses_the_hlg_curve():
    comp = _comp()
    comp._setup_common_domain(DV_WEBRIP, SDR_WEBDL, {"video1": {"base_layer": "HLG"}})
    assert comp._domain_map == {1: "hlg"}


def test_same_curve_pairs_are_left_alone():
    comp = _comp()
    comp._setup_common_domain(_meta("a.mkv", "HDR10"), _meta("b.mkv", "HDR10+"), None)
    assert comp._domain_map == {} and comp._sdr_vs_hdr is False
    comp._setup_common_domain(_meta("a.mkv", "SDR"), _meta("b.mkv", "SDR"), None)
    assert comp._domain_map == {} and comp._sdr_vs_hdr is False


def test_dolby_vision_profile_5_cannot_be_interpreted_so_no_judgement_is_made():
    comp = _comp()
    comp._setup_common_domain(DV_WEBRIP, SDR_WEBDL, {"video1": {"base_layer": None}})
    assert comp._domain_map == {} and comp._sdr_vs_hdr is False


def test_mode_key_and_note_for_sdr_versus_hdr():
    comp = _comp()
    comp._setup_common_domain(_meta("a.mkv", "HDR10"), SDR_WEBDL, None)
    assert comp._get_hdr_analysis_mode_key(_meta("a.mkv", "HDR10"), SDR_WEBDL, None) == "sdr_vs_hdr"
    assert "HDR versus SDR" in comp._get_hdr_analysis_mode_note(_meta("a.mkv", "HDR10"), SDR_WEBDL, None)


def test_frames_are_mapped_only_on_the_side_that_needs_it():
    comp = _setup(_comp(), DV_WEBRIP, SDR_WEBDL)
    frame = np.full((8, 8, 3), int(round(pq_nits_to_signal(100.0) * 255)), np.uint8)
    assert not np.array_equal(comp._to_common_domain(frame, 1), frame)
    assert comp._to_common_domain(frame, 2) is frame


def test_peak_luminance_is_measured_on_the_raw_frames():
    comp = _setup(_comp(), DV_WEBRIP, SDR_WEBDL)
    bright = np.full((90, 160, 3), int(round(pq_nits_to_signal(1000.0) * 255)), np.uint8)
    dark = np.full((90, 160, 3), int(round(pq_nits_to_signal(20.0) * 255)), np.uint8)
    comp._record_hdr_stats(bright, dark)
    assert len(comp._hdr_stats[1]) == 1 and comp._hdr_stats[2] == []       # SDR side has no HDR statistics
    assert comp._hdr_stats[1][0]["headroom"] > 800


def test_assessment_is_built_from_the_measured_frames():
    comp = _setup(_comp(), DV_WEBRIP, SDR_WEBDL)
    for nits in (1000.0, 300.0, 50.0):
        f = np.full((90, 160, 3), int(round(pq_nits_to_signal(nits) * 255)), np.uint8)
        comp._record_hdr_stats(f, f)
    a = comp._build_hdr_assessment(DV_REPORT)
    assert a["sdr_vs_hdr"] and a["hdr_side"] == 1
    assert a["video1"]["verdict"] == "genuine" and "profile 8.1" in a["video1"]["dolby_vision"]
    assert a["video2"]["verdict"] == "sdr"


# ---------------------------------------------------------------- which label rules may decide
def test_genuine_hdr_sets_aside_the_filename_source_class_fake_hdr_sets_aside_the_hdr_label():
    comp = _setup(_comp(), DV_WEBRIP, SDR_WEBDL, "genuine")
    assert comp._hdr_rule_skips() == ["SOURCE_CLASS"]
    comp = _setup(_comp(), DV_WEBRIP, SDR_WEBDL, "fake")
    assert comp._hdr_rule_skips() == ["DYNAMIC_RANGE"]
    comp = _setup(_comp(), DV_WEBRIP, SDR_WEBDL, "unknown")
    assert comp._hdr_rule_skips() == []
    comp = _comp()
    comp._setup_common_domain(_meta("a.mkv", "HDR10"), _meta("b.mkv", "HDR10+"), None)
    comp._hdr_assessment = {"sdr_vs_hdr": False, "hdr_side": 1, "video1": {"verdict": "genuine"}}
    assert comp._hdr_rule_skips() == []


# ---------------------------------------------------------------- the verdict
def _decide(comp, axis_result):
    return comp._apply_decision_engine(
        axis_result, DV_WEBRIP, SDR_WEBDL, None, alignment_confidence=0.95, hdr_analysis_mode="sdr_vs_hdr")


def test_verified_hdr_beats_an_sdr_file_with_a_better_filename_class_when_pictures_are_comparable():
    comp = _setup(_comp(), DV_WEBRIP, SDR_WEBDL, "genuine")
    ar = _axis_result(0, 0, [_axis("information_preservation", AxisWinner.TIE),
                             _axis("noise_handling", AxisWinner.TIE)])
    winner, _conf, result = _decide(comp, ar)
    assert winner == "video1" and result is not None
    assert result.hard_rule_triggered.startswith("DYNAMIC_RANGE")      # not SOURCE_CLASS: WEB-DL > WEBRip was set aside


def test_a_small_pixel_lead_for_the_sdr_file_does_not_overturn_verified_hdr():
    comp = _setup(_comp(), DV_WEBRIP, SDR_WEBDL, "genuine")
    ar = _axis_result(0, 1, [_axis("detail", AxisWinner.VIDEO2, margin=6.0, sig=0.8, s1=48.0, s2=54.0),
                             _axis("noise_handling", AxisWinner.TIE)])
    winner, _c, _r = _decide(comp, ar)
    assert winner == "video1"


def test_clearly_better_sdr_pictures_win_over_the_hdr_label():
    comp = _setup(_comp(), DV_WEBRIP, SDR_WEBDL, "genuine")
    axes = [_axis("information_preservation", AxisWinner.VIDEO2, margin=14.0, sig=0.9, s1=40.0, s2=62.0),
            _axis("texture_preservation", AxisWinner.VIDEO2, margin=12.0, sig=0.9, s1=38.0, s2=60.0),
            _axis("noise_handling", AxisWinner.VIDEO2, margin=11.0, sig=0.9, s1=44.0, s2=58.0)]
    winner, _c, _r = _decide(comp, _axis_result(0, 3, axes))
    assert winner == "video2"


def test_fake_hdr_gets_no_credit_for_its_label_and_the_source_class_decides():
    comp = _setup(_comp(), DV_WEBRIP, SDR_WEBDL, "fake")
    ar = _axis_result(0, 0, [_axis("noise_handling", AxisWinner.TIE)])
    winner, _c, result = _decide(comp, ar)
    # the HDR label is worthless: it decides nothing, not even as a tie-break (here the next
    # objective tie-break, the higher bitrate of the SDR file, settles the tied pictures)
    assert winner == "video2" and "DYNAMIC_RANGE" not in (result.hard_rule_triggered or "")


def test_limited_headroom_hdr_is_still_hdr_for_the_rule_gating():
    comp = _setup(_comp(), DV_WEBRIP, SDR_WEBDL, "limited")
    assert comp._hdr_rule_skips() == ["SOURCE_CLASS"]


# ---------------------------------------------------------------- static HDR10 MaxCLL as the declared peak
class _Track:
    """MediaInfo track stand-in: unknown fields read as None, like pymediainfo."""
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def __getattr__(self, name):
        return None


def test_mediainfo_max_content_light_level_is_parsed():
    ex = ec.MetadataExtractor.__new__(ec.MetadataExtractor)
    t = _Track(bit_depth="10", codec_id="V_MPEGH/ISO/HEVC", color_primaries="BT.2020",
               transfer_characteristics="PQ", hdr_format="SMPTE ST 2086", maximum_content_light_level="705 cd/m2",
               width="3840", height="2160", frame_rate="23.976", duration="1000", bit_rate="20000000")
    assert ex._parse_mediainfo_video_track(t)["max_cll_nits"] == 705.0
    assert ex._parse_mediainfo_video_track(_Track(bit_depth="8"))["max_cll_nits"] == 0.0


def test_static_hdr10_peak_is_used_as_the_declared_peak_when_frames_corroborate_it():
    comp = _comp()
    m1 = _meta("a.mkv", "HDR10"); m1.max_cll_nits = 700.0
    m2 = _meta("b.mkv", "SDR")
    comp._setup_common_domain(m1, m2, None)
    comp._dv_metadata = {1: m1, 2: m2}
    for _ in range(10):                       # restrained grade: frames peak at ~330 nits, metadata says 700
        f = np.full((90, 160, 3), int(round(pq_nits_to_signal(20.0) * 255)), np.uint8)
        f[:10, :10] = int(round(pq_nits_to_signal(330.0) * 255))
        comp._record_hdr_stats(f, f)
    a = comp._build_hdr_assessment(None)
    assert a["video1"]["declared_peak_nits"] == 700.0 and a["video1"]["verdict"] == "genuine"


# ---------------------------------------------------------------- Dolby Vision profile 5 against SDR
def test_profile_5_against_sdr_is_flagged_as_unjudgeable_by_pixels():
    comp = _comp()
    comp._setup_common_domain(DV_WEBRIP, SDR_WEBDL, {"video1": {"base_layer": None}})
    assert comp._p5_vs_sdr is True and comp._domain_map == {} and comp._sdr_vs_hdr is False
    comp._dv_metadata = {1: DV_WEBRIP, 2: SDR_WEBDL}
    a = comp._build_hdr_assessment({"video1": {"base_layer": None}})
    assert a["p5_vs_sdr"] and a["video1"]["verdict"] == "unjudgeable" and a["video2"]["verdict"] == "sdr"
    text = " ".join(ht.hdr_assessment_lines(a))
    assert "profile 5" in text and "confidence is capped" in text


def test_profile_5_flag_is_not_raised_for_ordinary_pairs():
    comp = _comp()
    comp._setup_common_domain(DV_WEBRIP, SDR_WEBDL, DV_REPORT)            # profile 8.1: a real base layer
    assert comp._p5_vs_sdr is False
    comp._setup_common_domain(_meta("a.mkv", "SDR"), _meta("b.mkv", "SDR"), None)
    assert comp._p5_vs_sdr is False
