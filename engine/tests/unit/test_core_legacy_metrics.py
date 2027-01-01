"""Legacy per-video metrics in video_comparator.py: common analysis resolution and
bit-depth-independent banding.

(These methods are reached through MovieVideoComparator.analyze_video; the production
CLI/GUI path uses EnhancedVideoComparator, whose equivalents are covered elsewhere.)
"""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import video_comparator as vc
from utils import downscale_for_analysis

MVC = vc.MovieVideoComparator


def _texture(h, w, seed=11):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (h // 6, w // 6, 3), dtype=np.uint8)
    img = cv2.resize(base, (w, h), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(img, (0, 0), 1.2)


# ----------------------------------------------------------------- sharpness

def test_same_content_at_1440p_and_1080p_gets_close_sharpness_at_common_size():
    f1440 = _texture(1440, 2560)
    f1080 = cv2.resize(f1440, (1920, 1080), interpolation=cv2.INTER_AREA)
    common = (1920, 1080)
    s1440 = MVC._calc_cpu_sharpness_scores([f1440], common)[0]
    s1080 = MVC._calc_cpu_sharpness_scores([f1080], common)[0]
    assert abs(s1440 - s1080) / max(s1440, s1080) < 0.10, (s1440, s1080)


def test_native_resolution_comparison_was_biased_against_the_higher_resolution_file():
    """Documents the original defect: without a common size, 1440p (not above the 1440
    trigger) is measured natively while 1080p is too - different pixel grids."""
    f1440 = _texture(1440, 2560)
    f1080 = cv2.resize(f1440, (1920, 1080), interpolation=cv2.INTER_AREA)
    s1440 = MVC._calc_cpu_sharpness_scores([f1440])[0]      # no target: legacy behaviour
    s1080 = MVC._calc_cpu_sharpness_scores([f1080])[0]
    assert abs(s1440 - s1080) / max(s1440, s1080) > 0.25, (s1440, s1080)


def test_blurred_version_still_loses_at_common_resolution():
    f1440 = _texture(1440, 2560)
    blurred = cv2.GaussianBlur(f1440, (0, 0), 2.5)
    f1080 = cv2.resize(f1440, (1920, 1080), interpolation=cv2.INTER_AREA)
    common = (1920, 1080)
    sharp = MVC._calc_cpu_sharpness_scores([f1080], common)[0]
    soft = MVC._calc_cpu_sharpness_scores([blurred], common)[0]
    assert soft < 0.6 * sharp, (soft, sharp)


def test_4k_behaviour_is_unchanged_without_target():
    f4k = _texture(2160, 3840)
    a = MVC._calc_cpu_sharpness_scores([f4k])[0]
    b = MVC._calc_cpu_sharpness_scores([f4k], (1920, 1080))[0]
    assert a == pytest.approx(b, rel=0.02)


@pytest.mark.parametrize("sizes,expected", [
    ([(2560, 1440), (1920, 1080)], (1920, 1080)),
    ([(3840, 2160), (1920, 1080)], (1920, 1080)),
    ([(3840, 2160), (2560, 1440)], (1920, 1080)),   # 4K already analysed at 1080p
    ([(2560, 1440), (2560, 1440)], (2560, 1440)),    # equal 1440p stays native
    ([(1920, 1080), (1280, 720)], (1280, 720)),
])
def test_common_analysis_size_is_the_smaller_effective_size(monkeypatch, sizes, expected):
    queue = list(sizes)

    class Cap:
        def __init__(self, *_):
            self.w, self.h = queue.pop(0)

        def get(self, prop):
            return {cv2.CAP_PROP_FRAME_WIDTH: self.w, cv2.CAP_PROP_FRAME_HEIGHT: self.h}.get(prop, 0)

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", Cap)
    comp = MVC.__new__(MVC)
    comp.video1_path, comp.video2_path = "a.mkv", "b.mkv"
    assert comp._common_analysis_size() == expected


def test_resize_to_common_never_upscales_and_keeps_aspect():
    small = np.zeros((720, 1280, 3), np.uint8)
    assert MVC._resize_to_common(small, (1920, 1080)) is small
    big = np.zeros((1440, 2560, 3), np.uint8)
    assert MVC._resize_to_common(big, (1920, 1080)).shape[:2] == (1080, 1920)
    assert MVC._resize_to_common(big, None) is big


# ------------------------------------------------------------------- banding

def _banding_comp():
    comp = MVC.__new__(MVC)
    comp.gpu_accelerator = None
    return comp


def _ramp(h=720, w=1280):
    return np.tile(np.linspace(0, 255, w).astype(np.uint8), (h, 1))


def _posterized(levels=16):
    ramp = _ramp().astype(np.float32)
    step = 256.0 / levels
    return (np.floor(ramp / step) * step).astype(np.uint8)


def test_banding_same_content_scores_the_same_at_8bit_and_10bit_label():
    """A 10-bit source decoded by OpenCV is an 8-bit array. The old threshold
    (200 * 2**(bit_depth-8) = 800 unique values) is unreachable for it, so every 10-bit
    file scored ~0.27 (x0.4) / 0.68 on the unique-value term even when perfectly smooth."""
    comp = _banding_comp()
    smooth8 = _ramp()
    score8 = comp._detect_banding(smooth8, bit_depth=8)
    score10 = comp._detect_banding(downscale_for_analysis(smooth8, bit_depth=10), bit_depth=10)
    score10_raw8 = comp._detect_banding(smooth8, bit_depth=10)   # uint8 array, 10-bit label
    assert score8 == pytest.approx(score10, abs=0.02)
    assert score8 == pytest.approx(score10_raw8, abs=0.02)
    assert score8 < 0.05


def test_genuinely_banded_content_still_scores_worse_at_every_bit_depth():
    comp = _banding_comp()
    smooth, banded = _ramp(), _posterized(16)
    for depth in (8, 10, 12):
        s = comp._detect_banding(downscale_for_analysis(smooth, bit_depth=depth), bit_depth=depth)
        b = comp._detect_banding(downscale_for_analysis(banded, bit_depth=depth), bit_depth=depth)
        assert b > s + 0.2, (depth, s, b)
    # and the banded verdict is comparable across depths
    b8 = comp._detect_banding(banded, bit_depth=8)
    b10 = comp._detect_banding(downscale_for_analysis(banded, bit_depth=10), bit_depth=10)
    assert b8 == pytest.approx(b10, abs=0.02)


def test_legacy_helpers_are_importable_names():
    # downscale_for_analysis / is_valid_frame / eight_bit_scale were used but never
    # imported in video_comparator.py: every legacy metric raised NameError.
    for name in ("downscale_for_analysis", "is_valid_frame", "eight_bit_scale"):
        assert hasattr(vc, name)
