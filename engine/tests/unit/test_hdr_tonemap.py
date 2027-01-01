"""Common-domain tone mapping and the HDR-delivery measurement."""

import numpy as np
import pytest

import hdr_tonemap as ht
from hdr_implementation import pq_nits_to_signal


def _pq_code(nits):
    return float(np.round(pq_nits_to_signal(nits) * 255.0))


# ---------------------------------------------------------------- transfer detection
@pytest.mark.parametrize("fmt,tc,base,expected", [
    ("SDR", "", None, None),
    ("HDR10", "", None, "pq"),
    ("HDR10+", "", None, "pq"),
    ("HLG", "", None, "hlg"),
    ("HDR10", "ARIB STD-B67", None, "hlg"),
    ("Dolby Vision", "", "HDR10", "pq"),
    ("Dolby Vision", "", "HLG", "hlg"),
    ("Dolby Vision", "SMPTE ST 2084", None, "pq"),
    ("Dolby Vision", "", None, None),          # profile 5: no standard base layer, pixels uninterpretable
    ("Dolby Vision", "SMPTE ST 2084", "HLG", "pq"),   # the stream's own tag wins over the RPU base-layer label
    ("Dolby Vision", "ARIB STD-B67", "HDR10", "hlg"),
])
def test_transfer_of(fmt, tc, base, expected):
    assert ht.transfer_of(fmt, tc, base) == expected


def test_common_domain_only_when_the_curves_differ():
    assert ht.common_domain_transfers(None, None) == {}
    assert ht.common_domain_transfers("pq", "pq") == {}
    assert ht.common_domain_transfers("pq", None) == {1: "pq"}
    assert ht.common_domain_transfers(None, "hlg") == {2: "hlg"}
    assert ht.common_domain_transfers("pq", "hlg") == {1: "pq", 2: "hlg"}


# ---------------------------------------------------------------- the LUT
@pytest.mark.parametrize("tf", ["pq", "hlg"])
def test_lut_is_monotonic_and_pins_black(tf):
    lut = ht.tonemap_lut(tf).astype(int)
    assert lut[0] == 0
    assert np.all(np.diff(lut) >= 0)
    assert lut[255] == 255


def test_pq_reference_white_maps_to_near_sdr_white_and_peak_to_white():
    lut = ht.tonemap_lut("pq")
    assert lut[int(_pq_code(203))] >= 235          # diffuse white stays bright
    assert lut[int(_pq_code(1000))] >= 252         # peak highlights roll off into the last codes, not clip early
    assert lut[int(_pq_code(10))] < lut[int(_pq_code(100))] < lut[int(_pq_code(203))]


def test_sdr_content_carried_in_pq_round_trips_to_itself():
    """An SDR picture placed in a PQ container (white = 203 nits) must come back as the same picture."""
    sdr_code = np.arange(40, 190, dtype=np.float64)                 # below the shoulder knee
    linear = (sdr_code / 255.0) ** 2.4
    pq_codes = np.array([_pq_code(v * ht.REFERENCE_WHITE_NITS) for v in linear])
    back = ht.tonemap_lut("pq")[pq_codes.astype(int)].astype(float)
    assert np.max(np.abs(back - sdr_code)) <= 6.0                   # 8-bit PQ quantisation is the only error


def test_tonemap_preserves_shape_and_dtype_and_ignores_sdr():
    bgr = np.random.default_rng(0).integers(0, 256, (12, 20, 3), dtype=np.uint8)
    out = ht.tonemap_to_sdr(bgr, "pq")
    assert out.shape == bgr.shape and out.dtype == np.uint8
    gray = bgr[:, :, 0]
    assert ht.tonemap_to_sdr(gray, "hlg").shape == gray.shape
    assert ht.tonemap_to_sdr(bgr, None) is bgr


# ---------------------------------------------------------------- HDR delivery measurement
def _frame(peak_nits, base_nits=20.0, size=(90, 160)):
    f = np.full((*size, 3), _pq_code(base_nits), np.uint8)
    f[:10, :10] = _pq_code(peak_nits)
    return f


def test_genuine_hdr_has_highlights_far_beyond_sdr_white():
    a = ht.assess_hdr_frames([_frame(1000.0)] * 5, "pq")
    assert a["verdict"] == "genuine"
    assert a["headroom_nits"] > 800 and a["highlight_share_pct"] > 0


def test_sdr_grade_in_a_pq_wrapper_is_fake():
    a = ht.assess_hdr_frames([_frame(100.0)] * 5, "pq")
    assert a["verdict"] == "fake" and "SDR" in a["reason"]


def test_one_bright_frame_among_dark_ones_is_still_genuine():
    frames = [_frame(80.0)] * 9 + [_frame(1200.0)]
    assert ht.assess_hdr_frames(frames, "pq")["verdict"] == "genuine"


def test_no_frames_is_unknown():
    assert ht.assess_hdr_frames([], "pq")["verdict"] == "unknown"


# ---------------------------------------------------------------- the "limited headroom" tier and declared peaks
def _stats(peak, headroom, share):
    return {"peak": peak, "headroom": headroom, "highlight_share": share, "black_share": 1.0, "wide_gamut": 2.0}


def test_restrained_grade_with_some_highlights_above_sdr_white_is_real_hdr_with_modest_headroom():
    a = ht.summarize_stats([_stats(215.0, 330.0, 0.25)] * 20, "pq")
    assert a["verdict"] == "limited" and "modest headroom" in a["reason"]


def test_a_dark_film_whose_own_metadata_claims_a_higher_peak_is_genuine_when_the_frames_corroborate_it():
    stats = [_stats(212.0, 327.0, 0.25)] * 20
    assert ht.summarize_stats(stats, "pq")["verdict"] == "limited"
    a = ht.summarize_stats(stats, "pq", declared_peak_nits=487.0)          # Dolby Vision RPU MaxCLL
    assert a["verdict"] == "genuine" and "487" in a["reason"] and a["declared_peak_nits"] == 487.0


def test_metadata_claiming_a_high_peak_that_the_frames_never_show_is_not_believed():
    a = ht.summarize_stats([_stats(95.0, 120.0, 0.0)] * 20, "pq", declared_peak_nits=1000.0)
    assert a["verdict"] == "fake"


def test_report_lines_name_all_three_verdicts():
    for verdict, word in (("genuine", "GENUINE HDR"), ("limited", "MODEST HEADROOM"), ("fake", "FAKE HDR")):
        lines = ht.hdr_assessment_lines({"video1": {"verdict": verdict, "reason": "r"}, "video2": {"verdict": "sdr"}})
        assert any(word in l for l in lines)
