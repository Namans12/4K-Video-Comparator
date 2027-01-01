"""Sampled pictures are paired by presentation time, not by frame index x average frame rate (QA 2026-12-14, X1).

Real case: an .mp4 whose container duration is 8 ms short states an average rate of 23.97591 fps; the .mkv of the
same stream states 24000/1001. Both hold the same pictures at the same times, but OpenCV turns an index into a
picture with each file's own average rate (counting from the keyframe its seek lands on), so 2 of 97 Full pairs
compared neighbouring pictures and detail, sharpness and texture differed for identical files.
"""
import logging
import subprocess
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import enhanced_comparator as ec
from ffmpeg_locator import find_ffmpeg
from smart_sampler import SmartSampler, VideoAlignment
from streaming_processor import VideoFrameGenerator, frames_to_target

FFMPEG = find_ffmpeg(prefer_cuda=False)
needs_ffmpeg = pytest.mark.skipif(not FFMPEG, reason="ffmpeg not available")


# ---------------------------------------------------------------- time conversion

@pytest.mark.parametrize("pts,target,fps,steps", [
    (100.0, 100.0, 24000 / 1001, 0),
    (100.0, 100.0 + 1001 / 24000, 24000 / 1001, 1),          # next picture
    (100.0, 100.0 - 3 * 1001 / 24000, 24000 / 1001, -3),     # three pictures back
    (100.0, 100.015, 24000 / 1001, 0),                       # under half a picture: this picture is the nearest
    (100.0, 100.025, 24000 / 1001, 1),                       # over half a picture: the next one is nearer
    (4350.304, 4350.262, 23.975909845816116, -1),            # the real .mp4 with the short duration
    (10.0, 12.0, 0.0, 48),                                   # unknown rate: 24 fps assumed
])
def test_frames_to_target_counts_whole_pictures(pts, target, fps, steps):
    assert frames_to_target(pts, target, fps) == steps


def _avi(path, n, fps):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (32, 18))
    for i in range(n):
        w.write(np.full((18, 32, 3), i % 250, np.uint8))
    w.release()
    return path


def test_sampler_records_each_pairs_time_offset_in_seconds(tmp_path):
    a = _avi(tmp_path / "a.avi", 1440, 24.0)
    b = _avi(tmp_path / "b.avi", 1440, 24.0)
    s = SmartSampler()
    al = VideoAlignment(video1_offset_frames=0, video2_offset_frames=48, confidence=0.9)   # video 2 runs 2 s later
    pairs = s.get_matched_frame_pairs(a, b, num_pairs=10, alignment=al)
    assert pairs and set(s.last_pair_time_offsets) == set(pairs)
    for p in pairs:
        if p[1] < 1439:
            assert s.last_pair_time_offsets[p] == pytest.approx(2.0)
            assert p[1] - p[0] == 48


def test_frame_number_pairs_and_clamped_pairs_carry_no_time_offset(tmp_path):
    a = _avi(tmp_path / "a.avi", 960, 24.0)
    b = _avi(tmp_path / "b.avi", 960, 25.0)                  # same frames, 4 % faster: paired by frame number
    s = SmartSampler()
    pairs = s.get_matched_frame_pairs(a, b, num_pairs=8, alignment=VideoAlignment(confidence=0.9))
    assert pairs and all(s.last_pair_time_offsets[p] is None for p in pairs)


# ------------------------------------------------------------------- the reader

class _Cap:
    """Stands in for cv2.VideoCapture over pictures shown every 1/24 s whose seek lands ``late`` pictures late."""

    def __init__(self, late=0):
        self.late, self.pos, self.seeks = late, -1, []

    def set(self, prop, value):
        if prop == cv2.CAP_PROP_POS_FRAMES:
            self.seeks.append(int(value))
            self.pos = int(value) + self.late - 1

    def read(self):
        self.pos += 1
        return True, np.full((2, 2, 3), self.pos % 250, np.uint8)

    def get(self, prop):
        return self.pos * 1000.0 / 24.0 if prop == cv2.CAP_PROP_POS_MSEC else 0.0

    def release(self):
        pass


def _gen(cap):
    g = VideoFrameGenerator.__new__(VideoFrameGenerator)
    g.video_path, g.frame_indices, g._cap, g._fps = "x.mp4", [], cap, 24.0
    g._read_retries, g._read_retry_delay_s, g._current_index, g._total_frames = 0, 0.0, 0, 1000
    return g


def test_reader_without_a_target_reads_the_index_as_before():
    info = _gen(_Cap(late=1)).read_nearest(100)
    assert info.index == 100 and int(info.frame[0, 0, 0]) == 101 and info.pts == pytest.approx(101 / 24.0)


def test_reader_goes_back_when_the_seek_landed_a_picture_late():
    cap = _Cap(late=1)
    info = _gen(cap).read_nearest(100, target_s=100 / 24.0)
    assert int(info.frame[0, 0, 0]) == 100 and info.pts == pytest.approx(100 / 24.0)
    assert cap.seeks == [100, 99] and info.index == 99


def test_reader_reads_forward_when_the_seek_landed_short():
    cap = _Cap(late=-2)
    info = _gen(cap).read_nearest(100, target_s=100 / 24.0)
    assert int(info.frame[0, 0, 0]) == 100 and cap.seeks == [100]      # two frames read on, no second seek
    assert info.index == 102


# --------------------------------------------------------------- the bursts

def test_burst_counts_from_the_sampled_pictures_own_time(monkeypatch):
    """The stated rate is 0.4 % off: index x rate would start the burst a picture early at this point."""
    true_fps, stated_fps = 24.0, 24.1
    shown = list(range(196, 212))                               # pictures ffmpeg decodes after the seek
    data = b"".join(bytes([i]) * (4 * 2 * 3) for i in shown)
    log = "\n".join(f"[Parsed_showinfo_0 @ 0x1] n:{k} pts:{i} pts_time:{i / true_fps:.6f}" for k, i in enumerate(shown))
    monkeypatch.setattr(ec, "run_bounded", lambda cmd, **kw: SimpleNamespace(stdout=data, stderr=log.encode(),
                                                                            returncode=0))
    comp = ec.EnhancedVideoComparator.__new__(ec.EnhancedVideoComparator)
    comp.logger = SimpleNamespace(debug=lambda *a, **k: None)
    comp.FFMPEG_VIDEO_STREAM = "0:v:0"
    comp._ffmpeg_input_for = lambda p: p
    comp._burst_start_times = {"x.mp4": 0.0}
    frames = comp._read_frame_burst("ffmpeg", "x.mp4", 200, stated_fps, 6, 4, 2, anchor_s=200 / true_fps)
    assert [int(f[0, 0, 0]) for f in frames] == [201, 202, 203, 204, 205, 206]


# ------------------------------------------------- same pictures, slightly wrong stated rate (end to end)

@pytest.fixture(scope="module")
def short_duration_pair(tmp_path_factory):
    """One stream twice: .mkv (exact 24000/1001) and .mp4 whose last picture lasts 1 tick, so its container
    duration is ~41 ms short and its average rate 0.008 % high, like the real release (below the 0.01 % that
    would mean a speed change)."""
    d = tmp_path_factory.mktemp("short_duration")
    mkv, mp4 = d / "a.mkv", d / "b.mp4"
    subprocess.run([FFMPEG, "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=128x72:rate=24000/1001:duration=500",
                    "-c:v", "libx264", "-preset", "ultrafast", "-crf", "32", "-g", "48", "-bf", "0",
                    "-pix_fmt", "yuv420p", str(mkv)], check=True, stdin=subprocess.DEVNULL)
    subprocess.run([FFMPEG, "-v", "error", "-i", str(mkv), "-c", "copy", "-bsf:v",
                    "setts=duration=if(gte(PTS*TB\\,499.9)\\,1\\,DURATION)", str(mp4)],
                   check=True, stdin=subprocess.DEVNULL)
    return mkv, mp4


def _stream_comparator(sampler, v1, v2):
    comp = ec.EnhancedVideoComparator.__new__(ec.EnhancedVideoComparator)
    comp.logger = logging.getLogger("test_sampling_by_presentation_time")
    comp.cancel_event = None
    comp.progress_callback = None
    comp.smart_sampler = sampler
    comp.use_full_resolution = True
    comp.video1_path, comp.video2_path = v1, v2
    comp._batch_neural_iqa_streaming = lambda *a, **k: {}
    comp._to_common_domain = lambda frame, side: frame
    comp._find_ffmpeg = lambda: FFMPEG
    comp.FFMPEG_VIDEO_STREAM = "0:v:0"
    comp._ffmpeg_input_for = lambda p: p
    return comp


def _metadata(path):
    cap = cv2.VideoCapture(str(path))
    try:
        return SimpleNamespace(fps=cap.get(cv2.CAP_PROP_FPS), frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                               width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                               height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    finally:
        cap.release()


@needs_ffmpeg
@pytest.mark.parametrize("order", ["mkv_first", "mp4_first"])
def test_same_pictures_with_a_slightly_wrong_stated_rate_are_compared_picture_for_picture(short_duration_pair, order):
    mkv, mp4 = short_duration_pair
    v1, v2 = (mkv, mp4) if order == "mkv_first" else (mp4, mkv)
    md1, md2 = _metadata(v1), _metadata(v2)
    # the setup the defect needs: different stated rates, but not a speed change (pairs are matched by time)
    assert md1.fps != md2.fps
    assert not SmartSampler.frames_correspond_by_index(md1.frame_count, md2.frame_count, md1.fps, md2.fps)

    sampler = SmartSampler()
    pairs = sampler.get_matched_frame_pairs(v1, v2, num_pairs=160, alignment=VideoAlignment(confidence=0.9))
    comp = _stream_comparator(sampler, v1, v2)
    compared = []
    comp._analyze_single_pair = lambda f1, f2, m1, m2, precomputed_neural=None: (
        compared.append(np.array_equal(f1, f2)) or {"sharpness": (1.0, 1.0)})
    comp._add_temporal_metrics = lambda *a, **k: ({}, {})
    results, _, _ = comp._analyze_frame_pairs_streaming(pairs, md1, md2)

    assert len(compared) == len(pairs) == len(results) > 100
    assert all(compared), [(r.frame_index_v1, r.frame_index_v2) for r, same in zip(results, compared) if not same]
    assert all(r.pts_v1 is not None and r.pts_v1 == pytest.approx(r.pts_v2, abs=0.002) for r in results)

    # the motion / grain bursts start right after the compared pictures, in both files
    comp.TEMPORAL_BURST_POINTS = 24
    b1, b2, problem = comp._collect_temporal_bursts(results, md1, md2)
    assert problem == "" and len(b1) == len(b2) == 24
    for x, y in zip(b1, b2):
        assert all(np.array_equal(p, q) for p, q in zip(x, y))
