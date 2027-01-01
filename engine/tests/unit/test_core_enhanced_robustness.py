"""Regression tests for core-sweep fixes in enhanced_comparator.py.

Each test names the failure scenario it pins down.
"""
import logging
import threading
from types import SimpleNamespace

import numpy as np
import pytest

import enhanced_comparator as ec


def _stub():
    comp = ec.EnhancedVideoComparator.__new__(ec.EnhancedVideoComparator)
    comp.logger = logging.getLogger("test_core_enhanced_robustness")
    comp.cancel_event = None
    comp.progress_callback = None
    return comp


# --------------------------------------------------------------------------- pairs

def test_dedupe_frame_pairs_collapses_clamped_tail():
    # A 2 s clip: the sampler clamps out-of-range indices to the last frame, giving
    # (47, 47) fifteen times. Each frame may only be analysed once.
    pairs = [(1, 1), (5, 5), (47, 47), (47, 47), (47, 47), (47, 47)]
    assert ec.EnhancedVideoComparator._dedupe_frame_pairs(pairs) == [(1, 1), (5, 5), (47, 47)]


def test_dedupe_frame_pairs_drops_same_frame_paired_with_different_partner():
    # Short clip vs long clip: frame 47 of video 1 was paired with 48, 51, 55 ...
    # of video 2 - unrelated content, so only the first (real) match is kept.
    pairs = [(45, 45), (47, 48), (47, 51), (47, 55)]
    assert ec.EnhancedVideoComparator._dedupe_frame_pairs(pairs) == [(45, 45), (47, 48)]


def test_dedupe_frame_pairs_keeps_order_and_unique_pairs():
    pairs = [(3, 4), (10, 11), (20, 22)]
    assert ec.EnhancedVideoComparator._dedupe_frame_pairs(pairs) == pairs


# ------------------------------------------------------------------------ cancel

def test_update_progress_raises_when_cancelled():
    comp = _stub()
    ev = threading.Event()
    comp.cancel_event = ev
    comp._update_progress(10, "fine")  # not cancelled -> no raise
    ev.set()
    with pytest.raises(ec.ComparisonCancelled):
        comp._update_progress(20, "should abort")


def test_update_progress_without_cancel_event_attribute_is_safe():
    # Stubs created with __new__ (tests, torrent server) have no cancel_event at all.
    comp = ec.EnhancedVideoComparator.__new__(ec.EnhancedVideoComparator)
    comp.logger = logging.getLogger("x")
    comp.progress_callback = None
    comp._update_progress(5, "ok")


def test_extract_single_frame_skips_ffmpeg_when_cancelled(monkeypatch):
    comp = _stub()
    ev = threading.Event()
    ev.set()
    comp.cancel_event = ev

    def boom(*a, **k):  # must never be reached
        raise AssertionError("ffmpeg must not be spawned after cancel")

    monkeypatch.setattr(ec.EnhancedVideoComparator, "_run_ffmpeg_cmd", staticmethod(boom))
    idx, frame = comp._extract_single_frame(5, 24.0, ".", "x.mkv", "ffmpeg", "hevc", False, False)
    assert idx == 5 and frame is None


# --------------------------------------------------------- streaming neural scores

class _FakeInfo:
    def __init__(self, index, frame):
        self.index = index
        self.frame = frame
        self.timestamp = float(index)


class _FakeGen:
    """Stands in for VideoFrameGenerator: None frame == undecodable pair."""
    instances = []

    def __init__(self, path, indices):
        self.path = path
        self.indices = list(indices)
        self.closed = False
        _FakeGen.instances.append(self)
        self._it = iter(self.indices)

    def __iter__(self):
        return self

    def __next__(self):
        idx = next(self._it)
        if idx in self.bad:
            return _FakeInfo(idx, None)
        return _FakeInfo(idx, np.full((8, 8, 3), idx, dtype=np.uint8))

    def close(self):
        self.closed = True

    bad = set()


def test_streaming_neural_scores_follow_pair_index_after_undecodable_pair(monkeypatch):
    """Pair #1 fails to decode. Pairs #2/#3 must receive THEIR OWN precomputed NIMA
    scores, not the previous pair's (counter used to lag by one after a skipped pair)."""
    _FakeGen.instances.clear()
    _FakeGen.bad = {101}  # second pair of video 1 is undecodable
    monkeypatch.setattr(ec, "VideoFrameGenerator", _FakeGen)
    monkeypatch.setattr(ec, "STREAMING_AVAILABLE", True)

    comp = _stub()
    comp.use_full_resolution = True
    seen = []

    def fake_batch(gen1, gen2, total):
        # per PAIR position -> distinctive score, position 1 missing (undecodable)
        return {0: (1.0, 1.5), 2: (3.0, 3.5), 3: (4.0, 4.5)}

    def fake_single(f1, f2, m1, m2, precomputed_neural=None):
        seen.append((int(f1[0, 0, 0]), precomputed_neural))
        return {"sharpness": (1.0, 1.0)}

    comp._batch_neural_iqa_streaming = fake_batch
    comp._analyze_single_pair = fake_single
    comp._add_temporal_metrics = lambda *a, **k: ({}, {})
    comp.video1_path = "a.mkv"
    comp.video2_path = "b.mkv"

    pairs = [(100, 200), (101, 201), (102, 202), (103, 203)]
    results, _, _ = comp._analyze_frame_pairs_streaming(pairs, None, None)

    assert [r.frame_index_v1 for r in results] == [100, 102, 103]
    assert seen == [(100, (1.0, 1.5)), (102, (3.0, 3.5)), (103, (4.0, 4.5))]


def test_streaming_missing_neural_score_is_nan_not_fifty(monkeypatch):
    _FakeGen.instances.clear()
    _FakeGen.bad = set()
    monkeypatch.setattr(ec, "VideoFrameGenerator", _FakeGen)
    comp = _stub()
    comp.use_full_resolution = True
    got = []
    comp._batch_neural_iqa_streaming = lambda *a, **k: {}  # NIMA failed entirely
    comp._analyze_single_pair = lambda f1, f2, m1, m2, precomputed_neural=None: (
        got.append(precomputed_neural) or {"sharpness": (1.0, 1.0)})
    comp._add_temporal_metrics = lambda *a, **k: ({}, {})
    comp.video1_path = "a.mkv"
    comp.video2_path = "b.mkv"
    comp._analyze_frame_pairs_streaming([(1, 1)], None, None)
    assert len(got) == 1
    assert all(np.isnan(v) for v in got[0]), got  # was (50.0, 50.0) -> x10 = 500 each


def test_streaming_generators_are_closed_even_when_cancelled(monkeypatch):
    _FakeGen.instances.clear()
    _FakeGen.bad = set()
    monkeypatch.setattr(ec, "VideoFrameGenerator", _FakeGen)
    comp = _stub()
    comp.use_full_resolution = True
    ev = threading.Event()
    comp.cancel_event = ev
    comp._batch_neural_iqa_streaming = lambda *a, **k: {0: (5.0, 5.0), 1: (5.0, 5.0)}

    def single(f1, f2, m1, m2, precomputed_neural=None):
        ev.set()  # user presses Stop during the first pair
        return {"sharpness": (1.0, 1.0)}

    comp._analyze_single_pair = single
    comp._add_temporal_metrics = lambda *a, **k: ({}, {})
    comp.video1_path = "a.mkv"
    comp.video2_path = "b.mkv"
    with pytest.raises(ec.ComparisonCancelled):
        comp._analyze_frame_pairs_streaming([(1, 1), (2, 2)], None, None)
    assert _FakeGen.instances and all(g.closed for g in _FakeGen.instances)


# ------------------------------------------------------------------- metadata parse

def _fake_track(**kw):
    base = dict(bit_depth=10, codec_id="V_MPEGH/ISO/HEVC", format="HEVC", format_profile="Main 10",
                bit_rate=None, nominal_bit_rate=None, stream_size=None, color_primaries="BT.2020",
                transfer_characteristics="PQ", width=3840, height=2160, frame_rate="23.976",
                frame_count="100", duration="4170.0", hdr_format="SMPTE ST 2086, HDR10 compatible")
    base.update(kw)
    return SimpleNamespace(**base)


def test_parse_video_track_survives_multivalue_bitrate_and_depth():
    """MediaInfo reports multi-layer streams (e.g. DV BL+EL) as '50000000 / 20000000'.
    int() on that raised ValueError, which aborted the whole MediaInfo block and left a
    10-bit HDR file described as 8-bit SDR."""
    me = ec.MetadataExtractor(logging.getLogger("t"))
    info = me._parse_mediainfo_video_track(
        _fake_track(bit_rate="50000000 / 20000000", bit_depth="10 / 10"))
    assert info["bitrate_kbps"] == 50000
    assert info["bit_depth"] == 10
    assert info["hdr_format"] == "HDR10"


def test_parse_video_track_plain_values_unchanged():
    me = ec.MetadataExtractor(logging.getLogger("t"))
    info = me._parse_mediainfo_video_track(_fake_track(bit_rate=24_000_000, bit_depth=10))
    assert info["bitrate_kbps"] == 24000 and info["bit_depth"] == 10
    assert info["bitrate_source"] == "mediainfo_track"


def test_leading_number_helper():
    assert ec._leading_number("5000 / 4000", 0) == 5000
    assert ec._leading_number(None, 7) == 7
    assert ec._leading_number("abc", 3) == 3
    assert ec._leading_number("23.976", 0.0, as_float=True) == pytest.approx(23.976)


# ------------------------------------------------------------ compare() accounting

def _meta(name, codec="hevc", bitrate=8000):
    return ec.VideoMetadata(
        path=name, filename=name, file_size_bytes=1, duration_seconds=3600.0, frame_count=86400,
        fps=24.0, width=3840, height=2160, resolution_label="4K UHD", bit_depth=10,
        hdr_format="HDR10", color_space="BT.2020", color_primaries="BT.2020",
        transfer_characteristics="PQ", codec=codec, codec_profile="", codec_family="H.265/HEVC",
        bitrate_kbps=bitrate, audio_codec="", audio_channels=0)


def _compare_stub(analyzed, requested=30, cancel_event=None):
    comp = _stub()
    comp.cancel_event = cancel_event
    comp.video1_path = ec.Path("a.mkv")
    comp.video2_path = ec.Path("b.mkv")
    comp.num_samples = requested
    comp.samples_per_hour = 25
    comp.auto_adjust_samples = False
    comp.precision_mode = False
    comp.min_samples, comp.max_samples, comp.min_sample_adequacy = 15, 100, 0.8
    comp.disable_dv_analysis = True
    comp.enable_audio_tiebreaker = False
    comp.audio_tiebreak_min_gap = 12.0
    comp.min_alignment_confidence = 0.75
    comp.use_full_resolution = True
    comp._hdr_analysis_mode_note = ""
    comp.metadata_extractor = SimpleNamespace(
        extract=lambda p, preferred_audio_languages=None: _meta(
            str(p), codec="hevc" if "a" in str(p) else "avc", bitrate=8000 if "a" in str(p) else 30000))
    comp.smart_sampler = SimpleNamespace(
        align_videos=lambda a, b: SimpleNamespace(confidence=0.95, method="fingerprint_matching"),
        get_matched_frame_pairs=lambda a, b, num_pairs, alignment: [(i * 10, i * 10) for i in range(requested)],
    )
    frames = [ec.FramePairAnalysis(i * 10, i * 10, float(i), "midtone", {"mean_luma": (100.0, 100.0)})
              for i in range(analyzed)]
    comp._analyze_frame_pairs = lambda pairs, m1, m2: (frames, {}, {})
    comp._aggregate_metrics = lambda results: ([], {})
    axis = SimpleNamespace(axis_results=[], axis_wins_v1=0, axis_wins_v2=0, axis_ties=9,
                           winner=ec.AxisWinner.TIE, confidence=0.0, confidence_notes=[],
                           scene_analysis=[], strengths_v1=[], strengths_v2=[], trade_offs=[])
    seen = {}

    def setup(metrics, per_frame, m1, m2, alignment, g1, g2, adequacy, mode="standard"):
        seen["adequacy"] = adequacy
        return axis, {}, {}

    comp._setup_axis_engine = setup
    comp._apply_decision_engine = lambda *a, **k: ("tie", 0.0, None)
    comp._generate_axis_summary = lambda *a, **k: ("summary", "detail")
    comp._get_hdr_warnings = lambda *a, **k: []
    return comp, axis, seen


def test_compare_reports_frames_actually_analysed_and_flags_shortfall():
    """Truncated file: 7 of 30 pairs decoded, yet the result claimed frames_compared=30 and
    full sampling adequacy. It must report 7, cap adequacy and say why."""
    comp, axis, seen = _compare_stub(analyzed=7, requested=30)
    result = comp.compare()
    assert result.frames_compared == 7
    assert result.sample_adequacy["frames_compared"] == 7
    assert seen["adequacy"] <= 0.6
    assert any("7 of 30" in n for n in result.confidence_notes)


def test_compare_full_decode_is_unchanged():
    comp, axis, seen = _compare_stub(analyzed=30, requested=30)
    result = comp.compare()
    assert result.frames_compared == 30
    assert not any("could be decoded" in n for n in result.confidence_notes)


def test_compare_raises_when_no_pair_could_be_analysed():
    comp, _, _ = _compare_stub(analyzed=0, requested=30)
    with pytest.raises(ValueError, match="No frame pairs could be decoded"):
        comp.compare()


def test_compare_aborts_at_first_checkpoint_when_cancelled():
    ev = threading.Event()
    ev.set()
    comp, _, _ = _compare_stub(analyzed=30, requested=30, cancel_event=ev)
    with pytest.raises(ec.ComparisonCancelled):
        comp.compare()


# ------------------------------------------------------------------ decode hints

def test_decode_hints_use_metadata_not_path_text():
    """A folder named 'DVD rips' / 'Advanced' made every file 'Dolby Vision' and an H.264
    file without 'AVC' in its path was sent to hevc_cuvid."""
    f = ec.EnhancedVideoComparator._decode_hints
    assert f("C:/DVD rips/Advanced/movie.mkv", "H.265/HEVC", "SDR") == ("hevc", False)
    assert f("movie.mkv", "H.264/AVC", "HDR10") == ("h264", False)
    assert f("movie.mkv", "H.265/HEVC", "Dolby Vision") == ("hevc", True)
    assert f("movie.mkv", "AV1", "SDR") == (None, False)   # no cuvid codec selected


def test_decode_hints_legacy_path_guess_still_available_without_metadata():
    assert ec.EnhancedVideoComparator._decode_hints("x.DV.mkv") == ("hevc", True)
    assert ec.EnhancedVideoComparator._decode_hints("x.H.264.mkv") == ("h264", False)


def test_ffmpeg_cmd_only_selects_cuvid_for_supported_codecs():
    build = ec.EnhancedVideoComparator._build_ffmpeg_cmd
    cmd = build("ffmpeg", 1.0, "in.mkv", "out.png", None, True, False, "0:v:0")
    assert "-hwaccel" not in cmd and "_cuvid" not in " ".join(cmd)
    cmd = build("ffmpeg", 1.0, "in.mkv", "out.png", "h264", True, False, "0:v:0")
    assert "h264_cuvid" in cmd


def test_single_frame_falls_back_to_cpu_decode_for_non_dv_files(monkeypatch):
    comp = _stub()
    attempts = []

    def fake_run(cmd, timeout_s):
        attempts.append("cuvid" if any("cuvid" in c for c in cmd) else "cpu")
        return None if attempts[-1] == "cuvid" else np.zeros((4, 4, 3), np.uint8)

    monkeypatch.setattr(ec.EnhancedVideoComparator, "_run_ffmpeg_cmd", staticmethod(fake_run))
    idx, frame = comp._extract_single_frame(3, 24.0, ".", "x.mkv", "ffmpeg", "hevc", True, False)
    assert attempts == ["cuvid", "cpu"] and frame is not None
