"""NR-IQA metrics must not depend on the bit_depth *label* for 8-bit pixel data."""

import logging

import cv2
import numpy as np
import pytest

import nriqa_metrics
from nriqa_metrics import NRIQAMetrics


@pytest.fixture()
def nriqa(tmp_path, monkeypatch):
    monkeypatch.setattr(NRIQAMetrics, "_download_file", lambda self, url, dest: False)
    return NRIQAMetrics(model_dir=tmp_path)


def _textured_frame(seed=0, size=(1080, 1920)):
    rng = np.random.default_rng(seed)
    h, w = size
    base = np.zeros((h, w, 3), np.uint8)
    for x in range(0, w, 64):
        base[:, x:x + 32] = 60 + (x // 64) % 5 * 30
    base = cv2.GaussianBlur(base, (0, 0), 1.5)
    noise = rng.normal(0, 5, base.shape)
    return np.clip(base + noise, 0, 255).astype(np.uint8)


def test_module_imports_urllib_for_model_download():
    # _download_file used urllib.request/error without importing them -> NameError, so the
    # BRISQUE model could never be fetched on a fresh install.
    assert hasattr(nriqa_metrics, "urllib")
    assert hasattr(nriqa_metrics.urllib, "request") and hasattr(nriqa_metrics.urllib, "error")


def test_download_failure_is_reported_not_raised(tmp_path, monkeypatch):
    m = NRIQAMetrics.__new__(NRIQAMetrics)
    m.logger = logging.getLogger("t")

    def boom(*a, **k):
        raise nriqa_metrics.urllib.error.URLError("offline")

    monkeypatch.setattr(nriqa_metrics.urllib.request, "urlopen", boom)
    assert m._download_file("http://invalid.example/x", tmp_path / "x.yml") is False


def test_piqe_same_for_8bit_pixels_labelled_10bit(nriqa):
    frames = [_textured_frame(s) for s in range(3)]
    r8 = nriqa.analyze_video_quality(frames, bit_depth=8)
    r10 = nriqa.analyze_video_quality(frames, bit_depth=10)
    # Previously PIQE jumped from ~37 to its ceiling of 100 for the 10-bit label.
    assert abs(r8["piqe_mean"] - r10["piqe_mean"]) < 3.0
    assert r10["piqe_mean"] < 90.0


def test_piqe_direct_call_with_uint8_frame_ignores_label(nriqa):
    f = _textured_frame(1, (720, 1280))
    assert nriqa.calculate_piqe(f, 8) == pytest.approx(nriqa.calculate_piqe(f, 10), abs=1e-9)


def test_piqe_gray_uint8_frame_ignores_label(nriqa):
    g = cv2.cvtColor(_textured_frame(2, (720, 1280)), cv2.COLOR_BGR2GRAY)
    assert nriqa.calculate_piqe(g, 8) == pytest.approx(nriqa.calculate_piqe(g, 10), abs=1e-9)


def test_niqe_uint8_frame_ignores_label(nriqa):
    f = _textured_frame(3, (720, 1280))
    assert nriqa.calculate_niqe(f, 8) == pytest.approx(nriqa.calculate_niqe(f, 10), abs=1e-9)


def test_brisque_fallback_uint8_frame_ignores_label(nriqa):
    f = _textured_frame(4, (720, 1280))
    assert nriqa._calculate_brisque_fallback(f, 8) == pytest.approx(
        nriqa._calculate_brisque_fallback(f, 10), abs=1e-9)


def test_brisque_native_uint16_is_scaled_to_8bit(nriqa, monkeypatch):
    seen = {}

    class FakeQuality:
        @staticmethod
        def QualityBRISQUE_compute(img, model, rng):
            seen["max"] = int(img.max())
            seen["dtype"] = img.dtype
            return (10.0,)

    monkeypatch.setattr(nriqa_metrics.cv2, "quality", FakeQuality, raising=False)
    nriqa.brisque_model_path.write_text("x")
    nriqa.brisque_range_path.write_text("x")
    native = np.full((64, 64, 3), 1023, np.uint16)  # 10-bit white
    nriqa.calculate_brisque(native, 10)
    # Used to be divided by 257 -> 3.
    assert seen["dtype"] == np.uint8 and seen["max"] == 255
