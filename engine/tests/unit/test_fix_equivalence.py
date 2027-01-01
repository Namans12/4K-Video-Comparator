"""Regression tests: metadata and perceptual hashes must never declare equivalence.

Only a bit-identical video stream (equal file size AND identical video-packet hash) may
short-circuit the measured comparison.  Everything else is decided from decoded pixels.
"""
import logging
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

import enhanced_comparator as ec
from ffmpeg_locator import find_ffmpeg

FFMPEG = find_ffmpeg(prefer_cuda=False)
needs_ffmpeg = pytest.mark.skipif(not FFMPEG, reason="ffmpeg not available")
needs_imagehash = pytest.mark.skipif(not ec.IMAGEHASH_AVAILABLE, reason="imagehash not installed")


def _comp():
    comp = ec.EnhancedVideoComparator.__new__(ec.EnhancedVideoComparator)
    comp.logger = logging.getLogger("test_fix_equivalence")
    comp.cancel_event = None
    comp.progress_callback = None
    comp.ffmpeg_input1 = None
    comp.ffmpeg_input2 = None
    return comp


def _meta(path, size=None, codec="hevc", bitrate=8000, phash="", hdr="HDR10"):
    path = Path(path)
    return ec.VideoMetadata(
        path=path, filename=path.name,
        file_size_bytes=size if size is not None else (path.stat().st_size if path.exists() else 1),
        duration_seconds=3600.0, frame_count=86400, fps=24.0, width=3840, height=2160,
        resolution_label="4K UHD", bit_depth=10, hdr_format=hdr, color_space="BT.2020",
        color_primaries="BT.2020", transfer_characteristics="PQ", codec=codec, codec_profile="",
        codec_family="H.265/HEVC", bitrate_kbps=bitrate, audio_codec="", audio_channels=0,
        perceptual_hash=phash)


def _make_clip(path: Path, seconds=2, size="160x90", rate=24, extra=()):
    subprocess.run(
        [FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i",
         f"testsrc2=size={size}:rate={rate}:duration={seconds}", "-c:v", "libx264", "-crf", "28",
         "-pix_fmt", "yuv420p", *extra, str(path)],
        check=True, stdin=subprocess.DEVNULL)
    return path


# ------------------------------------------------------------- metadata is not proof

def test_matching_metadata_alone_is_not_equivalence(tmp_path):
    """Same codec, resolution, HDR format and bitrate within 100 kbps used to return
    (True, 'identical_encoding_parameters') and tie two encodes that can differ greatly in
    quality (different encoders / settings at one bitrate)."""
    a = tmp_path / "a.mkv"
    b = tmp_path / "b.mkv"
    a.write_bytes(b"x" * 1000)
    b.write_bytes(b"y" * 2000)  # different size -> cannot be the same stream
    m1 = _meta(a, bitrate=8000)
    m2 = _meta(b, bitrate=8050)
    assert _comp()._check_initial_equivalence(m1, m2) == (False, None)


def test_equal_size_different_content_is_not_equivalence(tmp_path, monkeypatch):
    """Equal size is necessary, not sufficient: the packet hash must also match."""
    a = tmp_path / "a.mkv"
    b = tmp_path / "b.mkv"
    a.write_bytes(b"x" * 4096)
    b.write_bytes(b"y" * 4096)
    comp = _comp()
    # Make ffmpeg "succeed" with different digests, as two real different streams would.
    digests = {str(a): "aaaa", str(b): "bbbb"}
    comp._find_ffmpeg = lambda: "ffmpeg"
    monkeypatch.setattr(ec.EnhancedVideoComparator, "_video_stream_hash",
                        staticmethod(lambda ff, p, t: digests[str(p)]))
    assert comp._check_initial_equivalence(_meta(a), _meta(b)) == (False, None)
    digests[str(b)] = "aaaa"  # identical packet hash + equal size => provably the same stream
    assert comp._check_initial_equivalence(_meta(a), _meta(b)) == (True, "bit_identical_frames")


def test_identical_perceptual_hash_never_declares_equivalence(tmp_path):
    """Two different encodes of one film hash alike. Declaring them 'bit_identical_frames'
    (as the old equal-hash check would, once the hash worked) hides every quality gap."""
    a = tmp_path / "a.mkv"
    b = tmp_path / "b.mkv"
    a.write_bytes(b"x" * 1000)
    b.write_bytes(b"y" * 3000)
    h = "8f3c2a1b9d4e7f60|1a2b3c4d5e6f7081|0123456789abcdef"
    result = _comp()._check_initial_equivalence(_meta(a, phash=h), _meta(b, phash=h))
    assert result == (False, None)


def test_hash_not_attempted_when_sizes_differ(tmp_path, monkeypatch):
    a = tmp_path / "a.mkv"
    b = tmp_path / "b.mkv"
    a.write_bytes(b"x" * 1000)
    b.write_bytes(b"x" * 1001)
    comp = _comp()
    comp._find_ffmpeg = lambda: pytest.fail("ffmpeg must not even be located when sizes differ")
    monkeypatch.setattr(ec.EnhancedVideoComparator, "_video_stream_hash",
                        staticmethod(lambda *a, **k: pytest.fail("hash must not run")))
    assert comp._check_initial_equivalence(_meta(a), _meta(b)) == (False, None)


def test_missing_files_or_ffmpeg_fail_closed(tmp_path):
    comp = _comp()
    assert comp._check_initial_equivalence(_meta(tmp_path / "no1.mkv"), _meta(tmp_path / "no2.mkv")) == (False, None)
    a = tmp_path / "a.mkv"
    b = tmp_path / "b.mkv"
    a.write_bytes(b"z" * 10)
    b.write_bytes(b"z" * 10)
    comp._find_ffmpeg = lambda: None  # no ffmpeg -> cannot prove identity -> not equivalent
    assert comp._check_initial_equivalence(_meta(a), _meta(b)) == (False, None)


@needs_ffmpeg
def test_bit_identical_video_stream_is_equivalent(tmp_path):
    a = _make_clip(tmp_path / "a.mkv")
    b = tmp_path / "copy.mkv"
    shutil.copyfile(a, b)
    comp = _comp()
    assert comp._check_initial_equivalence(_meta(a), _meta(b)) == (True, "bit_identical_frames")


@needs_ffmpeg
def test_same_size_but_different_video_stream_is_not_equivalent(tmp_path):
    a = _make_clip(tmp_path / "a.mkv")
    data = bytearray(a.read_bytes())
    mid = len(data) // 2
    data[mid] ^= 0xFF  # flip one byte inside the coded video data: same size, different stream
    b = tmp_path / "flipped.mkv"
    b.write_bytes(bytes(data))
    assert a.stat().st_size == b.stat().st_size
    assert _comp()._check_initial_equivalence(_meta(a), _meta(b)) == (False, None)


def test_literally_same_file_is_equivalent(tmp_path):
    a = tmp_path / "a.mkv"
    a.write_bytes(b"x" * 100)
    assert _comp()._check_initial_equivalence(_meta(a), _meta(a)) == (True, "bit_identical_frames")


# ----------------------------------------------------- DV metadata is information only

def _compare_stub(decision_winner, decision_conf, dv_equiv):
    comp = _comp()
    comp.video1_path = Path("a.mkv")
    comp.video2_path = Path("b.mkv")
    comp.num_samples = 30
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
            str(p), codec="hevc" if "a" in str(p) else "avc", bitrate=8000 if "a" in str(p) else 30000,
            hdr="Dolby Vision"))
    comp.smart_sampler = SimpleNamespace(
        align_videos=lambda a, b: SimpleNamespace(confidence=0.95, method="fingerprint_matching"),
        get_matched_frame_pairs=lambda a, b, num_pairs, alignment: [(i * 10, i * 10) for i in range(30)],
    )
    frames = [ec.FramePairAnalysis(i * 10, i * 10, float(i), "midtone", {"mean_luma": (100.0, 100.0)})
              for i in range(30)]
    comp._analyze_frame_pairs = lambda pairs, m1, m2: (frames, {}, {})
    comp._aggregate_metrics = lambda results: ([], {})
    axis = SimpleNamespace(axis_results=[], axis_wins_v1=0, axis_wins_v2=0, axis_ties=9,
                           winner=ec.AxisWinner.TIE, confidence=0.0, confidence_notes=[],
                           scene_analysis=[], strengths_v1=[], strengths_v2=[], trade_offs=[])
    comp._setup_axis_engine = lambda *a, **k: (axis, {}, {})
    comp._apply_decision_engine = lambda *a, **k: (decision_winner, decision_conf, None)
    comp._analyze_dolby_vision = lambda m1, m2: ({"verdict": "tie"}, dv_equiv)
    comp._generate_axis_summary = lambda *a, **k: ("summary", "detail")
    comp._get_hdr_warnings = lambda *a, **k: []
    return comp, axis


def test_equivalent_dv_metadata_does_not_override_a_measured_preference():
    comp, axis = _compare_stub("video1", 62.0, dv_equiv=True)
    result = comp.compare()
    assert result.is_equivalent is False
    assert result.winner == "video1"          # was forced to 'tie' by the DV-metadata rule
    assert any("informational only" in n for n in result.confidence_notes)


def test_equivalent_dv_metadata_still_labels_a_measured_tie():
    comp, axis = _compare_stub("tie", 0.0, dv_equiv=True)
    result = comp.compare()
    assert result.is_equivalent is True
    assert result.equivalence_reason == "equivalent_dv_implementation"
    assert result.classification == "equivalence"
    assert result.winner == "tie"


# ------------------------------------------------- perceptual hash: repaired, advisory

@needs_ffmpeg
@needs_imagehash
def test_hash_frame_extraction_actually_works(tmp_path):
    """capture_output=True combined with stderr= raised ValueError on every call, so the
    hash was always empty. The extraction must return a real 64-bit pHash."""
    clip = _make_clip(tmp_path / "c.mkv")
    out = str(tmp_path / "f.jpg")
    h = ec.MetadataExtractor._extract_single_hash_frame(
        FFMPEG, clip, 1.0, out, logging.getLogger("t"))
    assert h is not None and len(h) == 16
    int(h, 16)  # valid hex


@needs_ffmpeg
@needs_imagehash
def test_calculate_perceptual_hash_returns_per_frame_hashes(tmp_path):
    clip = _make_clip(tmp_path / "c.mkv", seconds=3)
    me = ec.MetadataExtractor(logging.getLogger("t"))
    ph = me._calculate_perceptual_hash(clip, 72)
    parts = ph.split("|")
    assert len(parts) == 3 and all(len(p) == 16 for p in parts)


@needs_ffmpeg
@needs_imagehash
def test_two_encodes_of_same_picture_hash_close_but_a_different_picture_does_not(tmp_path):
    same_a = _make_clip(tmp_path / "a.mkv", seconds=3)
    same_b = _make_clip(tmp_path / "b.mkv", seconds=3, extra=("-b:v", "60k"))
    other = tmp_path / "o.mkv"
    subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i",
                    "mandelbrot=size=160x90:rate=24", "-t", "3", "-c:v", "libx264", "-pix_fmt",
                    "yuv420p", str(other)], check=True, stdin=subprocess.DEVNULL)
    me = ec.MetadataExtractor(logging.getLogger("t"))
    ha, hb, ho = (me._calculate_perceptual_hash(p, 72) for p in (same_a, same_b, other))
    d_same = ec.MetadataExtractor.perceptual_hash_distance(ha, hb)
    d_diff = ec.MetadataExtractor.perceptual_hash_distance(ha, ho)
    assert d_same is not None and d_diff is not None
    assert d_same < d_diff
    comp = _comp()
    ok, _, note = comp._verify_same_content(_meta(same_a, phash=ha), _meta(same_b, phash=hb))
    assert ok is True and note == ""
    # ... and a content mismatch only ever warns; it never changes equivalence.
    bad, dist, note = comp._verify_same_content(_meta(same_a, phash=ha), _meta(other, phash=ho))
    assert comp._check_initial_equivalence(_meta(same_a, phash=ha), _meta(other, phash=ho)) == (False, None)


def test_perceptual_hash_distance_and_content_warning():
    d = ec.MetadataExtractor.perceptual_hash_distance
    assert d("0000000000000000|ffffffffffffffff", "0000000000000000|ffffffffffffffff") == 0.0
    assert d("0000000000000000", "ffffffffffffffff") == 64.0
    assert d("0000000000000000|-", "000000000000000f|ffffffffffffffff") == 4.0  # '-' positions skipped
    assert d("", "abc") is None and d("-", "-") is None

    comp = _comp()
    same, dist, note = comp._verify_same_content(
        _meta("a.mkv", phash="0000000000000000|0000000000000000"),
        _meta("b.mkv", phash="00000000000000ff|0000000000000000"))
    assert same is True and note == "" and dist == 4.0
    diff, dist, note = comp._verify_same_content(
        _meta("a.mkv", phash="0000000000000000|0000000000000000"),
        _meta("b.mkv", phash="ffffffff00000000|ffffffff00000000"))
    assert diff is False and "DIFFERENT content" in note
    none, dist, note = comp._verify_same_content(_meta("a.mkv", phash=""), _meta("b.mkv", phash="ab"))
    assert none is None and note == ""


def test_content_mismatch_is_reported_in_the_result_but_never_changes_the_verdict():
    comp, axis = _compare_stub("video2", 70.0, dv_equiv=False)
    base_extract = comp.metadata_extractor.extract
    comp.metadata_extractor = SimpleNamespace(extract=lambda p, preferred_audio_languages=None: _with_hash(
        base_extract(p), "0000000000000000" if "a" in str(p) else "ffffffff00000000"))
    result = comp.compare()
    assert any("DIFFERENT content" in n for n in result.confidence_notes)
    assert result.winner == "video2" and result.is_equivalent is False


def _with_hash(meta, h):
    meta.perceptual_hash = h
    return meta
