"""Regression tests for core-sweep fixes in video_comparator.py (CLI/report) and
fast_comparator.py (resolution matching / NaN)."""
import argparse
import json
import logging
import threading
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import video_comparator as vc
from config import DEFAULT_CONFIG
from fast_comparator import FastVideoComparator


# ------------------------------------------------------------------ CLI config

def _args(**overrides):
    ns = dict(
        fast=False, accurate=False, no_cache=False, quiet=False, no_smart_sampling=False,
        no_alignment=False, skip_intro=120.0, skip_credits=120.0,
        output_json="comparison_report.json", output_text="comparison_report.txt",
    )
    ns.update(overrides)
    return argparse.Namespace(**ns)


def test_fast_flag_reduces_sampling_and_is_not_undone_by_auto_adjust():
    """--fast used to change nothing for the enhanced comparator (sample_count stayed 30,
    and precision-mode auto-adjust would have raised it again)."""
    cfg = vc.build_config_from_args(_args(fast=True))
    assert cfg.sample_count == vc.FAST_SAMPLE_COUNT < DEFAULT_CONFIG.sample_count
    assert cfg.auto_adjust_samples is False


def test_accurate_flag_increases_sampling():
    cfg = vc.build_config_from_args(_args(accurate=True))
    assert cfg.sample_count == vc.ACCURATE_SAMPLE_COUNT > DEFAULT_CONFIG.sample_count


def test_cli_does_not_mutate_shared_default_config():
    before = (DEFAULT_CONFIG.skip_intro_seconds, DEFAULT_CONFIG.output_json,
              DEFAULT_CONFIG.sample_count, DEFAULT_CONFIG.cache_enabled)
    cfg = vc.build_config_from_args(_args(skip_intro=0.0, output_json="x.json", no_cache=True))
    assert cfg is not DEFAULT_CONFIG
    assert cfg.skip_intro_seconds == 0.0 and cfg.output_json == "x.json" and cfg.cache_enabled is False
    after = (DEFAULT_CONFIG.skip_intro_seconds, DEFAULT_CONFIG.output_json,
             DEFAULT_CONFIG.sample_count, DEFAULT_CONFIG.cache_enabled)
    assert before == after


def test_skip_flags_reach_the_enhanced_comparator(monkeypatch, tmp_path):
    """--skip-intro/--skip-credits were only applied to the legacy sampler; the enhanced
    comparator (the one that actually picks frames) never received them."""
    captured = {}

    class FakeEnhanced:
        def __init__(self, *a, **kw):
            captured.update(kw)

        def compare(self):
            raise RuntimeError("stop here")

    monkeypatch.setattr(vc, "EnhancedVideoComparator", FakeEnhanced)
    comp = vc.MovieVideoComparator.__new__(vc.MovieVideoComparator)
    comp.video1_path = tmp_path / "a.mkv"
    comp.video2_path = tmp_path / "b.mkv"
    comp.logger = logging.getLogger("t")
    comp.progress_callback = None
    ev = threading.Event()
    comp.cancel_event = ev
    comp.config = vc.build_config_from_args(_args(skip_intro=7.0, skip_credits=3.0))
    with pytest.raises(RuntimeError, match="stop here"):
        comp._compare_with_enhanced()
    assert captured["skip_start_seconds"] == 7.0
    assert captured["skip_end_seconds"] == 3.0
    assert captured["cancel_event"] is ev


def test_movie_comparator_progress_checkpoint_raises_when_cancelled():
    comp = vc.MovieVideoComparator.__new__(vc.MovieVideoComparator)
    calls = []
    comp.progress_callback = lambda p, m: calls.append((p, m))
    ev = threading.Event()
    comp.cancel_event = ev
    comp._update_progress(10, "ok")
    assert calls == [(10, "ok")]
    ev.set()
    with pytest.raises(vc.ComparisonCancelled):
        comp._update_progress(20, "stop")
    assert calls == [(10, "ok")]  # callback not invoked after cancel


# ----------------------------------------------------------------- report writing

def test_json_safe_replaces_nan_and_inf():
    out = vc._json_safe({"a": float("nan"), "b": [1.0, float("inf")], "c": np.float32("nan"),
                         "d": (2.5, {"e": float("-inf")})})
    assert out == {"a": None, "b": [1.0, None], "c": None, "d": [2.5, {"e": None}]}


def _reject_constant(name):
    raise ValueError(f"invalid JSON constant {name}")


def test_save_report_writes_strict_json_when_a_metric_is_nan(tmp_path):
    """An unavailable metric is NaN in memory; json.dump wrote the bare token NaN, which
    is not valid JSON (browsers and strict parsers reject the report)."""
    comp = vc.MovieVideoComparator.__new__(vc.MovieVideoComparator)
    comp.logger = logging.getLogger("t")
    comp.config = SimpleNamespace(output_json=str(tmp_path / "r.json"), generate_html_report=False)
    comp.results = {"comparison": {"metric_details": [{"name": "ssim", "video1": float("nan")}]}}
    comp.save_report()
    data = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"),
                      parse_constant=_reject_constant)
    assert data["comparison"]["metric_details"][0]["video1"] is None


def test_write_video_summary_tolerates_missing_bitrate_and_metadata(tmp_path):
    """Fast/legacy path: MKV without per-stream BPS gives bitrate None, which crashed the
    text report with TypeError (None / 1_000_000) after a full successful analysis."""
    p = tmp_path / "t.txt"
    with open(p, "w", encoding="utf-8") as f:
        vc.MovieVideoComparator._write_video_summary(
            f, {"filename": "x.mkv", "total_score": 50.0,
                "metadata": {"video": {"width": 1920, "height": 1080, "codec": "AVC",
                                       "bitrate": None, "hdr_format_commercial": None,
                                       "bit_depth": None, "color_primaries": None}}},
            "VIDEO 1")
        vc.MovieVideoComparator._write_video_summary(
            f, {"filename": "audio.mka", "total_score": 0.0, "metadata": {"video": {}}}, "VIDEO 2")
    text = p.read_text(encoding="utf-8")
    assert "Bitrate: not recorded in the file" in text and "HDR Format: SDR" in text


# ------------------------------------------------------------------ fast comparator

def _textured_bgr(h=1080, w=1920, seed=3):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (h // 4, w // 4, 3), dtype=np.uint8)
    img = cv2.resize(base, (w, h), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(img, (0, 0), 1.0)


def test_fast_detail_metrics_compare_at_common_resolution():
    """Identical picture, 1080p vs its own 720p downscale. Laplacian variance / Sobel
    density are resolution dependent, so without matching the 720p file 'won' sharpness
    by a large margin purely for being smaller."""
    f1080 = _textured_bgr()
    f720 = cv2.resize(f1080, (1280, 720), interpolation=cv2.INTER_AREA)
    fc = FastVideoComparator("a", "b")
    res = fc._compare_frame_pair(f1080, f720)
    for name in ("sharpness", "edge_preservation"):
        r = res[name]
        assert r.margin_percent < 5.0, (name, r.video1_value, r.video2_value)
    # Swapped input -> same magnitude, mirrored values
    res_sw = fc._compare_frame_pair(f720, f1080)
    assert res_sw["sharpness"].video1_value == pytest.approx(res["sharpness"].video2_value, rel=1e-6)
    assert res_sw["sharpness"].video2_value == pytest.approx(res["sharpness"].video1_value, rel=1e-6)


def test_match_resolution_preserves_order_and_shape():
    big = np.zeros((1080, 1920), np.uint8)
    small = np.zeros((720, 1280), np.uint8)
    a, b = FastVideoComparator._match_resolution(big, small)
    assert a.shape == b.shape == (1080, 1920)                      # QA round 4: the smaller picture is enlarged
    a, b = FastVideoComparator._match_resolution(small, big)
    assert a.shape == b.shape == (1080, 1920)                      # QA round 4: the smaller picture is enlarged
    a, b = FastVideoComparator._match_resolution(small, small)
    assert a is small and b is small


def test_fast_make_result_nan_is_unavailable_not_a_win():
    fc = FastVideoComparator("a", "b")
    for hb in (True, False):
        r = fc._make_result("sharpness", float("nan"), 5.0, higher_better=hb)
        assert r.winner == "unavailable"
        r = fc._make_result("sharpness", 5.0, float("nan"), higher_better=hb)
        assert r.winner == "unavailable"


def test_fast_compare_excludes_nan_metric_from_the_vote(monkeypatch):
    fc = FastVideoComparator("a", "b", num_pairs=3)
    monkeypatch.setattr(fc, "_align_videos", lambda: {})
    frame = np.zeros((8, 8, 3), np.uint8)
    monkeypatch.setattr(fc, "_extract_frame_pairs", lambda al: [(frame, frame)] * 3)

    def fake_pair(f1, f2):
        return {
            "sharpness": fc._make_result("sharpness", 10.0, 5.0, True),          # v1 wins
            "noise": fc._make_result("noise", float("nan"), 1.0, False),         # unavailable
        }

    monkeypatch.setattr(fc, "_compare_frame_pair", fake_pair)
    res = fc.compare()
    assert {m.name for m in res.metrics} == {"sharpness"}
    assert (res.video1_wins, res.video2_wins, res.ties) == (1, 0, 0)
    assert res.winner == "video1"


def test_fast_skip_seconds_is_configurable(tmp_path, monkeypatch):
    fc = FastVideoComparator("a", "b", skip_seconds=0.0)

    class Cap:
        def __init__(self, *_):
            pass

        def get(self, prop):
            return {cv2.CAP_PROP_FRAME_COUNT: 240, cv2.CAP_PROP_FPS: 24.0}.get(prop, 0)

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", Cap)
    al = fc._align_videos()
    assert al["video1_start"] == 0 and al["video1_end"] == 240


def test_cli_main_reports_degraded_runtime_once_before_working(monkeypatch):
    import sys
    calls = []
    monkeypatch.setattr(vc.runtime_bootstrap, "warn_if_degraded",
                        lambda logger=None, report=None: calls.append(logger) or [])

    class Stop(Exception):
        pass

    def fake_comparator(*a, **k):
        raise Stop("no real work in this test")

    monkeypatch.setattr(vc, "MovieVideoComparator", fake_comparator)
    monkeypatch.setattr(sys, "argv", ["video_comparator.py", "a.mkv", "b.mkv"])
    with pytest.raises(SystemExit) as exc:
        vc.main()
    assert exc.value.code == 1          # failure still exits non-zero
    assert len(calls) == 1 and calls[0] is not None
