"""Regression tests: temporal metrics are measured on consecutive frames only.

Motion integrity, judder, frame blending and grain temporal consistency compare frame N
with frame N+1.  They used to be fed the *sampled* frames, which sit minutes apart (and in
streaming mode were only the last 10), so they measured scene changes.  They now run
inside short bursts of genuinely consecutive frames read from both videos at aligned
positions, or are excluded from the verdict with a note.
"""
import logging
import subprocess
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import enhanced_comparator as ec
from ffmpeg_locator import find_ffmpeg
from grain_analyzer import GrainAnalyzer
from motion_integrity import MotionIntegrityAnalyzer

FFMPEG = find_ffmpeg(prefer_cuda=False)
needs_ffmpeg = pytest.mark.skipif(not FFMPEG, reason="ffmpeg not available")


# ------------------------------------------------------------------ synthetic bursts

def _texture(h=90, w=160, seed=0):
    rng = np.random.default_rng(seed)
    base = cv2.GaussianBlur(rng.integers(0, 255, (h, w * 2), dtype=np.uint8), (0, 0), 3)
    return np.ascontiguousarray(cv2.normalize(base, None, 20, 235, cv2.NORM_MINMAX))


def _pan(texture, step, w=160):
    """Frame showing `texture` panned by `step` pixels."""
    return cv2.cvtColor(np.roll(texture, -int(step), axis=1)[:, :w], cv2.COLOR_GRAY2BGR)


def _burst(seed, advance_pattern, n=6):
    """n consecutive frames of a pan; advance_pattern[i] says how many 'source frames' the
    picture moves at output frame i (1 = smooth, 0 = repeated frame)."""
    tex = _texture(seed=seed)
    pos, frames = 0, []
    for i in range(n):
        pos += 3 * advance_pattern[i % len(advance_pattern)]
        frames.append(_pan(tex, pos))
    return frames


def test_bursts_detect_duplicated_frames_that_smooth_motion_does_not_have():
    ma = MotionIntegrityAnalyzer()
    smooth = ma.analyze_bursts([_burst(s, [1]) for s in range(5)])
    # 24 -> 30 fps by repeating every 4th frame (1,1,1,0): a repeat in ~every burst
    dups = ma.analyze_bursts([_burst(s, [1, 1, 1, 0]) for s in range(5)])
    assert smooth["available"] and dups["available"]
    assert smooth["duplicate_ratio"] == 0.0
    assert dups["duplicate_ratio"] >= 0.15
    assert dups["has_duplicate_frames"] and not smooth["has_duplicate_frames"]
    assert dups["motion_integrity_score"] < smooth["motion_integrity_score"] - 10
    assert dups["judder_score"] > smooth["judder_score"]


def test_bursts_detect_half_rate_motion():
    ma = MotionIntegrityAnalyzer()
    on_twos = ma.analyze_bursts([_burst(s, [1, 0]) for s in range(4)])   # every 2nd frame repeated
    smooth = ma.analyze_bursts([_burst(s, [1]) for s in range(4)])
    assert on_twos["duplicate_ratio"] >= 0.4
    assert on_twos["motion_integrity_score"] < smooth["motion_integrity_score"]


def test_pooling_never_compares_frames_across_bursts():
    """Two smooth bursts from unrelated scenes: a sequence made by concatenating them has a
    scene cut in the middle (which analyze_frame_sequence would read as a motion spike);
    analyzed as separate bursts there is no such artefact."""
    ma = MotionIntegrityAnalyzer()
    b1, b2 = _burst(1, [1]), _burst(7, [1])
    pooled = ma.analyze_bursts([b1, b2])
    glued = ma.analyze_frame_sequence(b1 + b2)
    separate_judder = np.mean([ma.analyze_frame_sequence(b)["judder_score"] for b in (b1, b2)])
    assert pooled["judder_score"] == pytest.approx(separate_judder)
    assert glued["judder_score"] != pytest.approx(pooled["judder_score"])
    assert pooled["frames_analyzed"] == 12


def test_static_bursts_carry_no_cadence_information_and_are_left_out():
    ma = MotionIntegrityAnalyzer()
    still = [np.full((90, 160, 3), 128, np.uint8)] * 6
    res = ma.analyze_bursts([still, still, still])
    assert res["available"] is False and res["bursts_used"] == 0 and res["bursts_total"] == 3
    mixed = ma.analyze_bursts([still, _burst(1, [1]), _burst(2, [1])])
    assert mixed["available"] and mixed["bursts_used"] == 2 and mixed["bursts_total"] == 3
    assert mixed["duplicate_ratio"] == 0.0     # the static burst did not count as 100% duplicates


def test_bursts_that_are_too_short_are_ignored():
    ma = MotionIntegrityAnalyzer()
    res = ma.analyze_bursts([_burst(1, [1], n=4), _burst(2, [1], n=3)])
    assert res["available"] is False


# --------------------------------------------------------------- grain temporal part

def _grain_frames(n, seed, identical_noise=False, size=(180, 320)):
    rng = np.random.default_rng(seed)
    base = cv2.GaussianBlur(rng.integers(60, 200, size, dtype=np.uint8), (0, 0), 6)
    fixed = rng.normal(0, 6, size)
    out = []
    for _ in range(n):
        noise = fixed if identical_noise else rng.normal(0, 6, size)
        g = np.clip(base.astype(np.float64) + noise, 0, 255).astype(np.uint8)
        out.append(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))
    return out


def test_grain_temporal_consistency_is_measured_inside_bursts_only():
    sampled = [_grain_frames(1, seed=s)[0] for s in range(6)]            # unrelated scenes
    bursts = [_grain_frames(6, seed=100 + s, identical_noise=True) for s in range(3)]
    g = GrainAnalyzer()
    legacy = g.analyze_grain_vs_noise(sampled)                           # assumes consecutive
    burst = g.analyze_grain_vs_noise(sampled, temporal_bursts=bursts)
    assert abs(legacy["temporal_consistency"]) < 0.2        # correlating unrelated scenes: ~0 noise
    assert burst["temporal_consistency"] > 0.8               # real N -> N+1 correlation
    assert burst["temporal_available"] is True


def test_grain_without_bursts_drops_the_temporal_component_instead_of_guessing():
    sampled = [_grain_frames(1, seed=s)[0] for s in range(6)]
    g = GrainAnalyzer()
    none = g.analyze_grain_vs_noise(sampled, temporal_bursts=[])
    assert none["temporal_available"] is False
    assert none["temporal_consistency"] is None
    assert none["is_temporally_stable"] is False
    assert 0.0 <= none["grain_score"] <= 100.0 and 0.0 <= none["noise_penalty"] <= 1.0
    # Renormalised, so it is not the legacy score computed from cross-scene correlations
    legacy = g.analyze_grain_vs_noise(sampled)
    assert none["grain_score"] != pytest.approx(legacy["grain_score"])


def test_grain_legacy_call_is_unchanged_for_consecutive_input():
    frames = _grain_frames(5, seed=3, identical_noise=True)
    g = GrainAnalyzer()
    r = g.analyze_grain_vs_noise(frames)
    assert r["temporal_available"] is True and r["temporal_consistency"] > 0.8


# -------------------------------------------- comparator wiring (stubbed bursts)

def _comparator():
    comp = ec.EnhancedVideoComparator.__new__(ec.EnhancedVideoComparator)
    comp.logger = logging.getLogger("test_fix_temporal")
    comp.cancel_event = None
    comp.progress_callback = None
    comp.ffmpeg_input1 = comp.ffmpeg_input2 = None
    comp.video1_path = Path("a.mkv")
    comp.video2_path = Path("b.mkv")
    comp.motion_analyzer = MotionIntegrityAnalyzer()
    comp.grain_analyzer = GrainAnalyzer()
    comp.texture_analyzer = None
    comp._temporal_note = ""
    return comp


def _results(n=10):
    return [ec.FramePairAnalysis(i * 100, i * 100, float(i), "midtone", {}) for i in range(n)]


def _sampled(n=10, seed=0):
    return [_grain_frames(1, seed=seed + i)[0] for i in range(n)]


def test_sampled_frames_are_never_fed_to_the_consecutive_frame_metrics():
    comp = _comparator()
    sampled1, sampled2 = _sampled(seed=0), _sampled(seed=50)
    comp._collect_temporal_bursts = lambda results, m1, m2: ([], [], "FFmpeg not found")
    comp.motion_analyzer.analyze_frame_sequence = lambda frames: pytest.fail(
        "analyze_frame_sequence must not receive the sampled frames")
    results = _results()
    g1, g2 = comp._add_temporal_metrics(results, sampled1, sampled2, None, None)
    for r in results:
        for name in ("motion_integrity", "temporal_consistency", "frame_blending"):
            assert name not in r.metrics          # excluded from the verdict, not faked
        assert "grain_quality" in r.metrics       # per-frame grain statistics still scored
    assert g1["temporal_available"] is False and g2["temporal_available"] is False
    assert "excluded from the verdict" in comp._temporal_note
    assert "FFmpeg not found" in comp._temporal_note


def test_motion_metrics_come_from_the_bursts_and_follow_the_right_video():
    comp = _comparator()
    smooth = [_burst(s, [1]) for s in range(4)]
    dup = [_burst(s, [1, 1, 1, 0]) for s in range(4)]
    comp._collect_temporal_bursts = lambda results, m1, m2: (smooth, dup, "")
    seen = {}
    real = comp.motion_analyzer.analyze_bursts
    comp.motion_analyzer.analyze_bursts = lambda b: seen.setdefault("n", []).append(len(b)) or real(b)
    results = _results()
    comp._add_temporal_metrics(results, _sampled(), _sampled(seed=9), None, None)
    assert seen["n"] == [4, 4]
    m = results[0].metrics
    assert m["motion_integrity"][0] > m["motion_integrity"][1] + 10      # smooth video 1 wins
    assert m["temporal_consistency"][0] > m["temporal_consistency"][1]   # less judder for video 1
    assert comp._temporal_note == ""
    assert all(r.metrics["motion_integrity"] == m["motion_integrity"] for r in results)


def test_swapping_the_videos_mirrors_the_temporal_metrics():
    comp = _comparator()
    smooth = [_burst(s, [1]) for s in range(4)]
    dup = [_burst(s, [1, 1, 1, 0]) for s in range(4)]
    out = []
    for b1, b2 in ((smooth, dup), (dup, smooth)):
        comp._collect_temporal_bursts = lambda results, m1, m2, b1=b1, b2=b2: (b1, b2, "")
        res = _results(3)
        comp._add_temporal_metrics(res, _sampled(), _sampled(seed=9), None, None)
        out.append(res[0].metrics)
    for name in ("motion_integrity", "temporal_consistency", "frame_blending"):
        assert out[0][name] == (out[1][name][1], out[1][name][0])


def test_static_content_excludes_motion_metrics_with_a_note():
    comp = _comparator()
    still = [[np.full((90, 160, 3), 100, np.uint8)] * 6 for _ in range(4)]
    comp._collect_temporal_bursts = lambda results, m1, m2: (still, still, "")
    results = _results()
    comp._add_temporal_metrics(results, _sampled(), _sampled(seed=9), None, None)
    assert "motion_integrity" not in results[0].metrics
    assert "enough motion" in comp._temporal_note
    assert "grain temporal consistency" not in comp._temporal_note   # grain still had bursts


def test_streaming_mode_keeps_frames_spread_over_the_whole_run_not_the_last_ten(monkeypatch):
    class Info:
        def __init__(self, index, frame):
            self.index, self.frame, self.timestamp = index, frame, float(index)

    class Gen:
        def __init__(self, path, indices):
            self.indices = list(indices)
            self._it = iter(self.indices)

        def __iter__(self):
            return self

        def __next__(self):
            i = next(self._it)
            return Info(i, np.full((8, 8, 3), min(i, 255), dtype=np.uint8))

        def close(self):
            pass

    monkeypatch.setattr(ec, "VideoFrameGenerator", Gen)
    comp = _comparator()
    comp.use_full_resolution = True
    comp._batch_neural_iqa_streaming = lambda *a, **k: {}
    comp._analyze_single_pair = lambda f1, f2, m1, m2, precomputed_neural=None: {"sharpness": (1.0, 1.0)}
    kept = {}

    def capture(results, f1, f2, m1=None, m2=None):
        kept["values"] = [int(f[0, 0, 0]) for f in f1]
        return {}, {}

    comp._add_temporal_metrics = capture
    pairs = [(i, i) for i in range(40)]
    comp._analyze_frame_pairs_streaming(pairs, None, None)
    assert len(kept["values"]) == 10
    assert kept["values"][0] <= 5 and kept["values"][-1] >= 35            # spans the run
    assert kept["values"] != list(range(30, 40))                          # not "the last 10"


# --------------------------------------------- real consecutive frames from real clips

def _clip(path, rate_in, rate_out=None, seconds=6):
    vf = ["-vf", f"fps={rate_out}"] if rate_out else []
    subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i",
                    f"testsrc2=size=320x180:rate={rate_in}:duration={seconds}", *vf,
                    "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", str(path)],
                   check=True, stdin=subprocess.DEVNULL)
    return path


@pytest.fixture(scope="module")
def fps_clips(tmp_path_factory):
    d = tmp_path_factory.mktemp("fps_clips")
    return _clip(d / "native30.mkv", 30), _clip(d / "converted30.mkv", 24, 30)  # 24->30: dup every 5th


@needs_ffmpeg
def test_read_frame_burst_returns_consecutive_frames(fps_clips):
    native, _ = fps_clips
    comp = _comparator()
    frames = comp._read_frame_burst(FFMPEG, native, 60, 30.0, 6, 320, 180)
    assert len(frames) == 6 and all(f.shape == (180, 320, 3) for f in frames)
    # consecutive frames of a moving test pattern differ, but only a little
    diffs = [float(np.mean(cv2.absdiff(frames[i], frames[i + 1]))) for i in range(5)]
    assert all(0.0 < d < 40 for d in diffs)
    assert comp._read_frame_burst(FFMPEG, native, 10_000, 30.0, 6, 320, 180) == []   # past the end


@needs_ffmpeg
def test_fps_conversion_duplicates_are_detected_end_to_end(fps_clips):
    """A 24->30 fps conversion repeats every 5th frame; the native 30 fps encode does not.
    Measured the old way (frames spread over the clip) the two are indistinguishable or
    inverted; measured on bursts the converted file is clearly worse."""
    native, converted = fps_clips
    comp = _comparator()
    comp.video1_path, comp.video2_path = native, converted
    md = SimpleNamespace(fps=30.0, frame_count=180, width=320, height=180)
    results = [ec.FramePairAnalysis(i, i, i / 30.0, "midtone", {}) for i in range(10, 150, 12)]
    sampled1 = _sampled(len(results), 0)
    sampled2 = _sampled(len(results), 70)

    captured = {}
    real = comp.motion_analyzer.analyze_bursts
    comp.motion_analyzer.analyze_bursts = lambda b: captured.setdefault("r", []).append(real(b)) or captured["r"][-1]

    comp._add_temporal_metrics(results, sampled1, sampled2, md, md)
    native_m, converted_m = captured["r"]
    assert native_m["available"] and converted_m["available"]
    assert native_m["duplicate_ratio"] == 0.0
    assert converted_m["duplicate_ratio"] >= 0.12            # ~1 repeat in 5 steps
    assert converted_m["has_duplicate_frames"]
    m = results[0].metrics
    assert m["motion_integrity"][0] > m["motion_integrity"][1] + 10
    assert m["temporal_consistency"][0] > m["temporal_consistency"][1]
    assert comp._temporal_note == ""


@needs_ffmpeg
def test_collect_bursts_pairs_positions_and_bounds_the_cost(fps_clips):
    native, converted = fps_clips
    comp = _comparator()
    comp.video1_path, comp.video2_path = native, converted
    md = SimpleNamespace(fps=30.0, frame_count=180, width=320, height=180)
    results = [ec.FramePairAnalysis(i, i, i / 30.0, "midtone", {}) for i in range(0, 180, 6)]  # 30 pairs
    b1, b2, problem = comp._collect_temporal_bursts(results, md, md)
    assert problem == ""
    assert len(b1) == len(b2) <= ec.EnhancedVideoComparator.TEMPORAL_BURST_POINTS
    assert len(b1) >= ec.EnhancedVideoComparator.TEMPORAL_MIN_BURSTS
    assert all(len(b) == ec.EnhancedVideoComparator.TEMPORAL_BURST_FRAMES for b in b1 + b2)


@needs_ffmpeg
def test_unreadable_video_excludes_temporal_metrics_with_a_note(tmp_path):
    comp = _comparator()
    comp.video1_path = tmp_path / "missing1.mkv"
    comp.video2_path = tmp_path / "missing2.mkv"
    md = SimpleNamespace(fps=30.0, frame_count=180, width=320, height=180)
    results = [ec.FramePairAnalysis(i, i, i / 30.0, "midtone", {}) for i in range(0, 150, 10)]
    comp._add_temporal_metrics(results, _sampled(), _sampled(seed=9), md, md)
    assert all("motion_integrity" not in r.metrics for r in results)
    assert "excluded from the verdict" in comp._temporal_note and "consecutive" in comp._temporal_note


def test_evenly_spaced_positions_are_deterministic_and_bounded():
    f = ec.EnhancedVideoComparator._evenly_spaced_positions
    assert f(40, 10) == f(40, 10)
    assert len(f(40, 10)) == 10 and f(40, 10)[0] == 0 and f(40, 10)[-1] == 39
    assert f(3, 10) == [0, 1, 2] and f(0, 5) == [] and f(5, 0) == []


def test_burst_reader_without_timestamps_falls_back_to_the_positional_rule(monkeypatch):
    """No pts_time in ffmpeg's output: the burst starts ``margin`` frames early, so the margin and the one
    seek-artefact candidate are skipped (frame i is filled with the value i)."""
    seen = {}

    def fake_run(cmd, **kw):
        n = int(cmd[cmd.index("-frames:v") + 1])
        seen["requested"] = n
        data = b"".join(bytes([i]) * (4 * 2 * 3) for i in range(n))
        return SimpleNamespace(stdout=data, stderr=b"", returncode=0)

    monkeypatch.setattr(ec, "run_bounded", fake_run)
    monkeypatch.setattr(ec.EnhancedVideoComparator, "_stream_start_time", lambda self, p: 0.0)
    comp = _comparator()
    margin = comp.BURST_SEEK_MARGIN
    frames = comp._read_frame_burst("ffmpeg", "x.mp4", 100, 24.0, 6, 4, 2)
    assert seen["requested"] == 6 + 2 * margin + 2
    assert [int(f[0, 0, 0]) for f in frames] == list(range(margin + 1, margin + 7))
    # a file that ends inside the burst returns nothing usable (the caller drops incomplete bursts anyway)
    monkeypatch.setattr(ec, "run_bounded", lambda cmd, **kw: SimpleNamespace(
        stdout=b"".join(bytes([i]) * 24 for i in range(3)), stderr=b"", returncode=0))
    assert len(comp._read_frame_burst("ffmpeg", "x.mp4", 100, 24.0, 6, 4, 2)) == 0


@needs_ffmpeg
def test_a_frame_with_a_doubled_duration_is_not_repeated_in_the_burst(tmp_path):
    rate = 24000 / 1001
    a, b = tmp_path / "a.mkv", tmp_path / "b.mkv"
    subprocess.run([FFMPEG, "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=24000/1001:duration=6",
                    "-c:v", "libx264", "-g", "24", "-bf", "3", "-crf", "20", "-pix_fmt", "yuv420p", str(a)], check=True)
    subprocess.run([FFMPEG, "-v", "error", "-i", str(a), "-c", "copy", "-bsf:v",
                    "setts=duration=if(between(PTS*TB*24000/1001\\,59.5\\,60.5)\\,2*DURATION\\,DURATION)", str(b)],
                   check=True)
    comp = ec.EnhancedVideoComparator.__new__(ec.EnhancedVideoComparator)
    comp.logger = logging.getLogger("t")
    comp.FFMPEG_VIDEO_STREAM = "0:v:0"
    comp._ffmpeg_input_for = lambda p: p
    comp._burst_start_times = {}
    comp._stream_start_time = lambda p: 0.0
    good = comp._read_frame_burst(FFMPEG, a, 58, rate, 6, 320, 180)
    odd = comp._read_frame_burst(FFMPEG, b, 58, rate, 6, 320, 180)
    assert len(good) == len(odd) == 6
    for g, o in zip(good, odd):
        assert np.array_equal(g, o)
    assert all(not np.array_equal(odd[i], odd[i + 1]) for i in range(5))
