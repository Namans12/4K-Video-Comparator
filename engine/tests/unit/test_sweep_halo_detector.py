import cv2
import numpy as np
import pytest

from halo_detector import HaloDetector


def _edge_frame():
    img = np.zeros((300, 400), np.uint8)
    img[:, 200:] = 200
    img[:, 190:200] = 30
    img[:, 200:210] = 255
    return img


def test_gray_uint8_frame_ignores_bit_depth_label():
    det = HaloDetector()
    f = _edge_frame()
    a = det.analyze_single_frame(f, bit_depth=8)
    b = det.analyze_single_frame(f, bit_depth=10)
    # 2-D branch used to scale an 8-bit frame by 255/1023 -> edges vanished, score 0.
    assert a["strong_edge_count"] > 100
    assert b["strong_edge_count"] == a["strong_edge_count"]


def test_sequence_same_for_8bit_pixels_labelled_10bit():
    rng = np.random.default_rng(0)
    base = np.zeros((1080, 1920, 3), np.uint8)
    for x in range(0, 1920, 64):
        base[:, x:x + 32] = 60 + (x // 64) % 5 * 30
    base = cv2.GaussianBlur(base, (0, 0), 1.5)
    frames = [np.clip(base + rng.normal(0, 4, base.shape), 0, 255).astype(np.uint8) for _ in range(3)]
    r8 = HaloDetector().analyze_video_sequence(frames, bit_depth=8)
    r10 = HaloDetector().analyze_video_sequence(frames, bit_depth=10)
    # Previously: 10-bit label made every gradient an "edge" (64x scale error after resize).
    assert abs(r8["halo_score"] - r10["halo_score"]) < 8.0


def test_native_uint16_frame_is_normalised():
    det = HaloDetector()
    f8 = _edge_frame()
    f16 = np.round(f8.astype(np.float64) * (1023.0 / 255.0)).astype(np.uint16)
    a = det.analyze_single_frame(f8, bit_depth=8)
    b = det.analyze_single_frame(f16, bit_depth=10)
    assert b["strong_edge_count"] == pytest.approx(a["strong_edge_count"], rel=0.1)
