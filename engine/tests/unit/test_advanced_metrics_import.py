"""advanced_metrics must import cleanly and its public API must work on synthetic frames."""
try:  # torch first on Windows (DLL load order)
    import torch  # noqa: F401
except Exception:  # pragma: no cover
    pass

import math

import cv2
import numpy as np
import pytest

import advanced_metrics
from advanced_metrics import AdvancedMetrics


def _textured(seed=0, size=(144, 192)):
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, (*size, 3), dtype=np.uint8)
    return img


def test_module_imports_and_annotations_resolve():
    import typing
    hints = typing.get_type_hints(AdvancedMetrics.check_temporal_consistency)
    assert "return" in hints


def test_sharp_beats_blurred():
    am = AdvancedMetrics()
    sharp = _textured()
    blurred = cv2.GaussianBlur(sharp, (0, 0), 3)
    s = am.calculate_multi_sharpness(sharp)
    b = am.calculate_multi_sharpness(blurred)
    assert s["combined"] > b["combined"]
    assert {"tenengrad", "brenner", "variance_of_laplacian"} <= set(s)


def test_temporal_consistency_returns_expected_keys():
    am = AdvancedMetrics()
    frames = [_textured(i) for i in range(5)]
    res = am.check_temporal_consistency(frames)
    assert {"frame_drops", "judder_score", "flicker_score", "temporal_stability"} <= set(res)
    short = am.check_temporal_consistency(frames[:2])
    assert short["temporal_stability"] == 100.0


def test_pairwise_metrics_and_artifacts():
    am = AdvancedMetrics()
    a = _textured(1)
    b = cv2.GaussianBlur(a, (0, 0), 2)
    assert am.calculate_ssim(a, a) == pytest.approx(1.0, abs=1e-6)
    assert am.calculate_ssim(a, b) < 1.0
    assert am.calculate_psnr(a, b) > 0
    assert math.isfinite(am.calculate_spatial_information(a))
    assert math.isfinite(am.calculate_temporal_information(a, b))
    assert math.isfinite(am.estimate_noise_level(a))
    assert math.isfinite(float(am.detect_mosquito_noise(a)))
    assert math.isfinite(float(am.detect_ringing(a)))
    banding = am.detect_color_banding_enhanced(a)
    assert isinstance(banding, dict)
