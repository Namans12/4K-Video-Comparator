import cv2
import numpy as np
import pytest

from grain_analyzer import GrainAnalyzer


def _frames(n=4, size=(720, 1280)):
    rng = np.random.default_rng(3)
    h, w = size
    base = np.zeros((h, w, 3), np.uint8) + 100
    base = cv2.GaussianBlur(base, (0, 0), 1)
    return [np.clip(base + rng.normal(0, 6, base.shape), 0, 255).astype(np.uint8) for _ in range(n)]


def test_native_uint16_frames_are_converted_with_correct_scale():
    g = GrainAnalyzer()
    f8 = _frames()
    f16 = [np.round(f.astype(np.float64) * (1023.0 / 255.0)).astype(np.uint16) for f in f8]
    a = g._analyze_luma_chroma_noise(f8, 8)
    b = g._analyze_luma_chroma_noise(f16, 10)
    # The old "/ 257" conversion crushed 10-bit data to 0..4, collapsing the noise estimates.
    assert b["luma_noise"] == pytest.approx(a["luma_noise"], rel=0.15)
    assert b["luma_noise"] > 1.0


def test_label_does_not_change_noise_estimates_for_8bit_pixels():
    g = GrainAnalyzer()
    f = _frames(size=(1080, 1920))
    r8 = g.analyze_grain_vs_noise(f, bit_depth=8)
    r10 = g.analyze_grain_vs_noise(f, bit_depth=10)
    assert r10["luma_noise"] == pytest.approx(r8["luma_noise"], rel=0.35)
    assert r10["luma_noise"] > 1.5
