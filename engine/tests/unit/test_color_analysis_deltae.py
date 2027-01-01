"""CIEDE2000 colour-difference tests (scikit-image backend, no colormath)."""
try:  # torch must be imported before numpy/cv2 on Windows to avoid DLL clashes
    import torch  # noqa: F401
except Exception:  # pragma: no cover
    pass

import numpy as np
import pytest
from skimage.color import deltaE_ciede2000

import color_analysis
from color_analysis import ColorAnalyzer, ciede2000_bgr


# (L1, a1, b1), (L2, a2, b2), expected dE00 -- Sharma, Wu & Dalal (2005) test data.
SHARMA_PAIRS = [
    ((50.0, 2.6772, -79.7751), (50.0, 0.0, -82.7485), 2.0425),
    ((50.0, 3.1571, -77.2803), (50.0, 0.0, -82.7485), 2.8615),
    ((50.0, 2.8361, -74.0200), (50.0, 0.0, -82.7485), 3.4412),
    ((50.0, -1.3802, -84.2814), (50.0, 0.0, -82.7485), 1.0000),
    ((50.0, 2.5, 0.0), (50.0, 0.0, -2.5), 4.3065),
    ((50.0, 2.5, 0.0), (73.0, 25.0, -18.0), 27.1492),
    ((50.0, 2.5, 0.0), (61.0, -5.0, 29.0), 22.8977),
    ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644),
    ((2.0776, 0.0795, -1.1350), (0.9033, -0.0636, -0.5514), 0.9082),
]


@pytest.mark.parametrize("lab1,lab2,expected", SHARMA_PAIRS)
def test_ciede2000_matches_sharma_reference(lab1, lab2, expected):
    got = float(deltaE_ciede2000(np.array(lab1), np.array(lab2)))
    assert got == pytest.approx(expected, abs=1e-4)


def test_colormath_gate_kept_true_and_no_legacy_hacks():
    assert color_analysis.COLORMATH_AVAILABLE is True
    src = open(color_analysis.__file__, encoding="utf-8").read()
    assert "asscalar" not in src
    assert "from colormath" not in src and "import colormath" not in src


def _frame(bgr, size=(48, 64)):
    f = np.empty((*size, 3), np.uint8)
    f[:] = bgr
    return f


def test_identical_frames_give_zero():
    rng = np.random.default_rng(1)
    f = rng.integers(0, 256, (60, 80, 3), dtype=np.uint8)
    res = ColorAnalyzer().calculate_delta_e(f, f.copy(), sample_points=200)
    assert set(res) >= {"mean", "max", "std", "min"}
    assert res["mean"] == pytest.approx(0.0, abs=1e-9)
    assert res["max"] == pytest.approx(0.0, abs=1e-9)
    assert "error" not in res


def test_different_frames_give_larger_delta_e():
    ana = ColorAnalyzer()
    base = _frame((120, 120, 120))
    slight = _frame((122, 120, 120))
    big = _frame((40, 40, 200))  # strong red in BGR
    d_slight = ana.calculate_delta_e(base, slight)["mean"]
    d_big = ana.calculate_delta_e(base, big)["mean"]
    assert 0.0 < d_slight < 3.0
    assert d_big > 20.0
    assert d_big > d_slight


def test_bgr_order_is_respected():
    # Pure BGR blue (255,0,0) is sRGB blue: Lab ~ (32.3, 79.2, -107.9).
    from skimage.color import rgb2lab
    from color_analysis import _bgr_to_rgb_float
    lab = rgb2lab(_bgr_to_rgb_float(np.array([[[255, 0, 0]]], np.uint8)))[0, 0]
    assert lab == pytest.approx([32.30, 79.19, -107.86], abs=0.1)
    # Pure BGR red (0,0,255) is sRGB red: Lab ~ (53.24, 80.09, 67.20).
    lab = rgb2lab(_bgr_to_rgb_float(np.array([[[0, 0, 255]]], np.uint8)))[0, 0]
    assert lab == pytest.approx([53.24, 80.09, 67.20], abs=0.1)


def test_uint16_and_uint8_agree():
    rng = np.random.default_rng(2)
    a8 = rng.integers(0, 256, (20, 20, 3), dtype=np.uint8)
    b8 = rng.integers(0, 256, (20, 20, 3), dtype=np.uint8)
    d8 = ciede2000_bgr(a8, b8)
    d16 = ciede2000_bgr(a8.astype(np.uint16) * 257, b8.astype(np.uint16) * 257)
    np.testing.assert_allclose(d8, d16, atol=1e-6)


def test_size_mismatch_and_dense_variant():
    ana = ColorAnalyzer()
    a = _frame((10, 20, 30), (40, 40))
    b = _frame((10, 20, 30), (80, 80))
    assert ana.calculate_delta_e(a, b)["mean"] == pytest.approx(0.0, abs=1e-9)
    dense = ana.calculate_delta_e_full(a, _frame((50, 60, 70), (40, 40)))
    assert dense["mean"] > 5 and dense["p95"] >= dense["mean"] - 1e-9


def test_average_delta_e_aggregates():
    ana = ColorAnalyzer()
    f1 = [_frame((100, 100, 100))] * 3
    f2 = [_frame((100, 100, 100)), _frame((100, 100, 140)), _frame((100, 100, 100))]
    res = ana.calculate_average_delta_e(f1, f2)
    assert res["max"] > 0 and res["min"] == pytest.approx(0.0, abs=1e-9)
