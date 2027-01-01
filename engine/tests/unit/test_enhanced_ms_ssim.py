"""MS-SSIM path of EnhancedVideoComparator (pytorch_msssim)."""
try:  # torch first on Windows (DLL load order)
    import torch  # noqa: F401
except Exception:  # pragma: no cover
    pass

import math

import cv2
import numpy as np
import pytest

import enhanced_comparator as ec

calc = ec.EnhancedVideoComparator._calc_ms_ssim


def _img(seed=0, size=(240, 320)):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 256, size, dtype=np.uint8)
    return cv2.GaussianBlur(base, (0, 0), 1.0)


def test_unavailable_returns_nan(monkeypatch):
    monkeypatch.setattr(ec, "MSSSIM_AVAILABLE", False)
    a, b = calc(_img(), _img())
    assert math.isnan(a) and math.isnan(b)


needs_msssim = pytest.mark.skipif(not ec.MSSSIM_AVAILABLE, reason="pytorch_msssim not installed")


@needs_msssim
def test_identical_is_100_and_distorted_is_lower():
    g = _img()
    same, _ = calc(g, g.copy())
    assert same == pytest.approx(100.0, abs=0.05)
    blurred = cv2.GaussianBlur(g, (0, 0), 3.0)
    worse, _ = calc(g, blurred)
    assert 0.0 < worse < same


@needs_msssim
def test_small_frames_skip_gracefully():
    a, b = calc(_img(size=(120, 160)), _img(size=(120, 160)))
    assert math.isnan(a) and math.isnan(b)
    edge, _ = calc(_img(size=(161, 161)), _img(size=(161, 161)))
    assert edge == pytest.approx(100.0, abs=0.05)


@needs_msssim
def test_uint16_uses_correct_data_range():
    g8 = _img()
    g16 = g8.astype(np.uint16) * 257
    d8, _ = calc(g8, cv2.GaussianBlur(g8, (0, 0), 2.0))
    d16, _ = calc(g16, cv2.GaussianBlur(g16, (0, 0), 2.0))
    assert d16 == pytest.approx(d8, abs=0.5)


@needs_msssim
def test_shape_mismatch_returns_nan():
    a, _ = calc(_img(size=(200, 200)), _img(size=(210, 200)))
    assert math.isnan(a)
