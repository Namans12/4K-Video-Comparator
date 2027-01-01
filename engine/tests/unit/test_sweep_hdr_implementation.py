import cv2
import numpy as np
import pytest

from hdr_implementation import HDRImplementationAnalyzer


def test_fully_clipped_8bit_frame_reports_clipping():
    a = HDRImplementationAnalyzer()
    r = a.analyze_frame(np.full((200, 200, 3), 255, np.uint8), "pq", 10)
    # 255*4/1023 = 0.997 < HIGHLIGHT_MAX (0.999): clipping was never detected.
    assert r["highlight_clipping_ratio"] == pytest.approx(1.0)
    assert r["clipping_penalty"] > 0


def test_8bit_sdr_frame_is_not_scaled_4x():
    a = HDRImplementationAnalyzer()
    f = np.full((200, 200, 3), 100, np.uint8)
    f[:100] = 30
    r = a.analyze_frame(f, "sdr", 8)
    assert r["luminance_mean"] == pytest.approx(65.0 / 255.0, abs=0.01)


def test_label_does_not_change_normalisation_of_8bit_frames():
    a = HDRImplementationAnalyzer()
    f = np.full((200, 200, 3), 128, np.uint8)
    m10 = a.analyze_frame(f, "pq", 10)["luminance_mean"]
    m8 = a.analyze_frame(f, "pq", 8)["luminance_mean"]
    assert m8 == pytest.approx(m10, abs=1e-6)


def test_native_uint16_frame_uses_bit_depth():
    a = HDRImplementationAnalyzer()
    f = np.full((200, 200, 3), 512, np.uint16)
    assert a.analyze_frame(f, "pq", 10)["luminance_mean"] == pytest.approx(512 / 1023, abs=0.01)


def test_4k_and_1080p_versions_of_same_content_score_alike():
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:2160, 0:3840]
    base = (128 + 60 * np.sin(xx / 300.0) * np.cos(yy / 200.0)).astype(np.float32)
    tex = cv2.GaussianBlur(rng.normal(0, 25, (2160, 3840)).astype(np.float32), (0, 0), 2.0)
    img = np.clip(base + tex, 0, 255).astype(np.uint8)
    f4k = cv2.merge([img, img, img])
    f1080 = cv2.resize(f4k, (1920, 1080), interpolation=cv2.INTER_AREA)
    a = HDRImplementationAnalyzer()
    r4 = a.analyze_frame(f4k, "pq", 10)
    r1 = a.analyze_frame(f1080, "pq", 10)
    # Per-pixel gradient metrics used to differ by ~50% between the two resolutions.
    assert r4["midtone_detail"] == pytest.approx(r1["midtone_detail"], rel=0.12)
    assert abs(r4["midtone_score"] - r1["midtone_score"]) < 1.5
