"""Regression tests for utils.downscale_for_analysis / eight_bit_scale (bit-depth contract)."""

import numpy as np

from utils import downscale_for_analysis, eight_bit_scale


def _ramp(h, w):
    row = np.linspace(0, 255, w).astype(np.uint8)
    img = np.tile(row, (h, 1))
    return np.stack([img, img, img], axis=2)


def test_uint8_frame_from_10bit_source_lands_in_native_range_when_resized():
    out = downscale_for_analysis(_ramp(1080, 1920), 720, 1280, bit_depth=10)
    assert out.dtype == np.uint16
    # 255 (8-bit full scale) must map to 1023 (10-bit full scale), not to 255*257.
    assert 1015 <= int(out.max()) <= 1023


def test_uint8_frame_from_10bit_source_scale_does_not_depend_on_frame_size():
    big = downscale_for_analysis(_ramp(1080, 1920), 720, 1280, bit_depth=10)
    small = downscale_for_analysis(_ramp(360, 640), 720, 1280, bit_depth=10)  # no resize
    assert small.dtype == big.dtype == np.uint16
    # Same content -> same scale. (The old code left the small frame as uint8 0..255.)
    assert abs(int(big.max()) - int(small.max())) <= 8


def test_eight_bit_scale_round_trips_to_original_values():
    frame = _ramp(360, 640)
    native = downscale_for_analysis(frame, 720, 1280, bit_depth=10)
    back = native.astype(np.float64) * eight_bit_scale(native, 10)
    assert np.abs(back - frame.astype(np.float64)).max() <= 0.5


def test_eight_bit_scale_depends_on_dtype_not_on_label():
    f8 = np.zeros((4, 4, 3), np.uint8)
    f16 = np.zeros((4, 4, 3), np.uint16)
    assert eight_bit_scale(f8, 10) == 1.0       # 8-bit array from a 10-bit source
    assert eight_bit_scale(f16, 8) == 1.0
    assert abs(eight_bit_scale(f16, 10) - 255.0 / 1023.0) < 1e-12
    assert abs(eight_bit_scale(f16, 12) - 255.0 / 4095.0) < 1e-12


def test_8bit_path_unchanged():
    frame = _ramp(1080, 1920)
    out = downscale_for_analysis(frame, 720, 1280, bit_depth=8)
    assert out.dtype == np.uint8 and out.shape[0] == 720
