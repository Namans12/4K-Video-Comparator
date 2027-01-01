"""detect_fake_hdr must judge absolute luminance (nits), not an 8-bit code threshold."""
import numpy as np
import pytest

from hdr_implementation import (
    HDRImplementationAnalyzer,
    code_to_signal,
    hlg_signal_to_nits,
    pq_nits_to_signal,
    pq_signal_to_nits,
)


# --------------------------------------------------------------------------- PQ reference values

@pytest.mark.parametrize("nits,signal", [
    (100.0, 0.5081),     # SDR reference white
    (203.0, 0.5807),     # HDR reference white
    (1000.0, 0.7518),
    (4000.0, 0.9026),
    (10000.0, 1.0),
    (0.0, 0.0),
])
def test_pq_inverse_eotf_reference_values(nits, signal):
    assert float(pq_nits_to_signal(nits)) == pytest.approx(signal, abs=0.002)


@pytest.mark.parametrize("nits", [0.0001, 0.005, 0.1, 1.0, 100.0, 203.0, 1000.0, 4000.0])
def test_pq_roundtrip(nits):
    assert float(pq_signal_to_nits(pq_nits_to_signal(nits))) == pytest.approx(nits, rel=1e-6)


def test_8bit_code_values_for_1000_nits():
    sig = float(pq_nits_to_signal(1000.0))
    assert round(sig * 255) == 192                                  # full range
    limited = round(16 + sig * 219)
    assert limited == 181                                           # limited range
    assert float(pq_signal_to_nits(code_to_signal(limited, 8, True))) == pytest.approx(1000, rel=0.03)
    assert float(pq_signal_to_nits(code_to_signal(192, 8, False))) == pytest.approx(1000, rel=0.05)


def test_limited_range_scales_with_bit_depth():
    assert float(code_to_signal(64, 10, True)) == 0.0
    assert float(code_to_signal(940, 10, True)) == pytest.approx(1.0)
    assert float(code_to_signal(235, 8, True)) == pytest.approx(1.0)


def test_hlg_sdr_white_is_about_203_nits():
    assert float(hlg_signal_to_nits(0.75)) == pytest.approx(203, rel=0.02)


# --------------------------------------------------------------------------- synthetic frames

H, W = 180, 320


def _gray_code(nits):
    return float(pq_nits_to_signal(nits)) * 255.0


def _frame(bg_nits, hi_nits=None, hi_frac=0.01, seed=0):
    """Gray PQ background with a saturated patch (<= bg level) and an optional highlight."""
    rng = np.random.default_rng(seed)
    base = np.full((H, W), _gray_code(bg_nits)) + rng.normal(0, 3, (H, W))
    f = np.stack([base, base, base], axis=-1)
    f[:40, :60] = [0.2 * _gray_code(bg_nits), 0.2 * _gray_code(bg_nits), _gray_code(bg_nits)]
    if hi_nits is not None:
        n = int(H * W * hi_frac)
        f.reshape(-1, 3)[-n:] = _gray_code(hi_nits)
    return np.clip(np.round(f), 0, 255).astype(np.uint8)


def _fake(frames, **kw):
    return HDRImplementationAnalyzer().detect_fake_hdr(frames, "HDR10", **kw)


def test_genuine_1000_nit_hdr10_is_not_fake():
    # Previously flagged: 1000 nits is only ~192/255, below the old "< 210" cut-off.
    r = _fake([_frame(30, 1000, seed=i) for i in range(10)])
    assert not r["is_fake"]
    assert r["indicators"]["peak_nits"] == pytest.approx(1000, rel=0.1)


def test_genuine_4000_nit_hdr_is_not_fake():
    r = _fake([_frame(80, 4000, seed=i) for i in range(10)])
    assert not r["is_fake"]
    assert r["indicators"]["peak_nits"] == pytest.approx(4000, rel=0.1)


@pytest.mark.parametrize("peak_nits", [100, 150, 200])
def test_sdr_in_pq_container_is_fake(peak_nits):
    r = _fake([_frame(20, peak_nits, seed=i) for i in range(10)])
    assert r["is_fake"]
    assert r["confidence"] >= 0.6
    assert "Fake HDR detected" in r["reason"]


def test_mostly_dark_genuine_hdr_with_a_few_1000_nit_highlights_is_not_fake():
    frames = [_frame(1.5, 1000 if i < 3 else None, hi_frac=0.005, seed=i) for i in range(12)]
    assert not _fake(frames)["is_fake"]


def test_single_bright_frame_among_dark_ones_is_not_fake():
    frames = [_frame(1.5, 1000 if i == 0 else None, hi_frac=0.005, seed=i) for i in range(12)]
    assert not _fake(frames)["is_fake"]


def test_dark_scenes_alone_are_not_penalised_per_frame():
    # One dim frame inside a genuine set must not matter (decided over the frame set).
    frames = [_frame(30, 1000, seed=i) for i in range(9)] + [_frame(5, 30, seed=99)]
    assert not _fake(frames)["is_fake"]


def test_midtone_and_low_saturation_alone_cannot_flag_genuine_hdr():
    gray = [np.full((H, W, 3), int(_gray_code(300)), np.uint8) for _ in range(5)]
    for g in gray:
        g[:20, :20] = int(_gray_code(1000))
        g[:20, :20] = int(_gray_code(1000))
    assert not _fake(gray)["is_fake"]


def test_limited_range_flag_changes_the_nits_scale():
    code = int(round(16 + float(pq_nits_to_signal(1000.0)) * 219))        # 181
    frames = [np.full((H, W, 3), code, np.uint8) for _ in range(4)]
    assert _fake(frames, limited_range=True)["indicators"]["peak_nits"] == pytest.approx(1000, rel=0.05)
    assert _fake(frames, limited_range=False)["indicators"]["peak_nits"] < 700


def test_uint16_native_10bit_frames_use_bit_depth():
    sig = float(pq_nits_to_signal(1000.0))
    f16 = np.full((H, W, 3), int(round(sig * 1023)), np.uint16)
    r = HDRImplementationAnalyzer().detect_fake_hdr([f16] * 4, "HDR10", bit_depth=10)
    assert not r["is_fake"]
    assert r["indicators"]["peak_nits"] == pytest.approx(1000, rel=0.05)
    # and with no bit_depth hint the 10-bit range is inferred
    r2 = HDRImplementationAnalyzer().detect_fake_hdr([f16] * 4, "HDR10")
    assert r2["indicators"]["peak_nits"] == pytest.approx(1000, rel=0.05)


def test_hlg_sdr_in_container_is_fake_and_real_hlg_is_not():
    a = HDRImplementationAnalyzer()
    sdr = [np.full((H, W, 3), int(0.75 * 255 * 0.6), np.uint8) for _ in range(5)]   # ~ <100 nits
    real = [np.full((H, W, 3), int(0.95 * 255), np.uint8) for _ in range(5)]        # ~ 700 nits
    assert a.detect_fake_hdr(sdr, "HLG")["is_fake"]
    assert not a.detect_fake_hdr(real, "HLG")["is_fake"]


def test_empty_frames_unchanged():
    assert _fake([])["is_fake"] is False
