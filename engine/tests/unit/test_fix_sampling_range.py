"""Regression tests for smart_sampler._get_sampling_range / get_matched_frame_pairs.

* the range must never extend past the clip (root cause of the duplicate (47, 47) pairs);
* configured --skip-intro / --skip-credits margins apply to every clip length;
* an explicit 0 means 0;
* margins that would eat the whole clip fall back to the central window.
"""
import logging
import subprocess

import pytest

from ffmpeg_locator import find_ffmpeg
from smart_sampler import SmartSampler, SmartSamplingConfig, VideoAlignment

FFMPEG = find_ffmpeg(prefer_cuda=False)


def _sampler(**cfg):
    return SmartSampler(config=SmartSamplingConfig(**cfg), logger=logging.getLogger("test_fix_sampling"))


def _range(sampler, seconds, fps=24.0):
    total = int(round(seconds * fps))
    return sampler._get_sampling_range(total, fps, total / fps), total


# ------------------------------------------------------------------ end is clamped

@pytest.mark.parametrize("frames", [1, 2, 10, 48, 99, 100, 101, 150, 240])
def test_range_never_extends_past_the_last_frame(frames):
    """A 2 s clip (48 frames) used to get end_frame == 100 (start + 100), 52 frames beyond
    the clip, so every pair past frame 47 was clamped onto frame 47."""
    s = _sampler()
    start, end = s._get_sampling_range(frames, 24.0, frames / 24.0)
    assert 0 <= start < end <= frames
    assert end - 1 <= frames - 1


def test_default_margins_on_a_two_second_clip_use_the_central_window():
    s = _sampler()
    start, end = s._get_sampling_range(48, 24.0, 2.0)
    assert (start, end) == (5, 43)  # 10% each side


def test_degenerate_inputs_do_not_raise():
    s = _sampler()
    assert s._get_sampling_range(0, 24.0, 0.0) == (0, 0)
    start, end = s._get_sampling_range(100, 0.0, 0.0)  # unknown fps -> assumed 24
    assert 0 <= start < end <= 100


# ------------------------------------------------- configured skips are honoured

@pytest.mark.parametrize("seconds", [300, 900, 1500, 2400, 7200])  # <10 min, 10-30 min, >30 min
def test_configured_skip_is_honoured_for_every_duration(seconds):
    """Under 10 min the code used only the *minimum* margins (30 s), between 10 and 30 min a
    hard-coded 60 s cap, so --skip-intro 90 / --skip-credits 45 were ignored for most clips."""
    s = _sampler(skip_start_seconds=90.0, skip_end_seconds=45.0)
    (start, end), total = _range(s, seconds)
    assert start == round(90.0 * 24)
    assert end == total - round(45.0 * 24)


@pytest.mark.parametrize("seconds", [300, 900, 1500, 2400, 7200])
def test_explicit_zero_means_zero(seconds):
    s = _sampler(skip_start_seconds=0.0, skip_end_seconds=0.0)
    (start, end), total = _range(s, seconds)
    assert (start, end) == (0, total)


def test_zero_start_with_nonzero_end_are_independent():
    s = _sampler(skip_start_seconds=0.0, skip_end_seconds=60.0)
    (start, end), total = _range(s, 900)
    assert start == 0 and end == total - 60 * 24


def test_none_and_negative_margins_are_sane():
    assert SmartSampler._configured_skip(None, 120.0) == 120.0
    assert SmartSampler._configured_skip(0, 120.0) == 0.0
    assert SmartSampler._configured_skip(-5, 120.0) == 0.0
    assert SmartSampler._configured_skip(float("nan"), 120.0) == 120.0
    assert SmartSampler._configured_skip("bad", 120.0) == 120.0


def test_margins_consuming_the_clip_fall_back_to_central_window_and_log(caplog):
    s = _sampler(skip_start_seconds=120.0, skip_end_seconds=120.0)
    with caplog.at_level(logging.INFO, logger="test_fix_sampling"):
        (start, end), total = _range(s, 200)   # 120 + 120 >= 200
    assert (start, end) == (round(20 * 24), total - round(20 * 24))
    assert any("central" in r.getMessage() for r in caplog.records)


def test_sum_exactly_equal_to_duration_falls_back():
    s = _sampler(skip_start_seconds=60.0, skip_end_seconds=60.0)
    (start, end), total = _range(s, 120)
    assert (start, end) == (round(12 * 24), total - round(12 * 24))


def test_large_but_valid_margins_are_kept():
    s = _sampler(skip_start_seconds=120.0, skip_end_seconds=120.0)
    (start, end), total = _range(s, 600)   # 360 s of 600 s remain: honoured
    assert start == 120 * 24 and end == total - 120 * 24


# ------------------------------------------------------------ end-to-end on a real clip

@pytest.mark.skipif(not FFMPEG, reason="ffmpeg not available")
def test_matched_pairs_on_short_clip_are_unique_and_inside_the_clip(tmp_path):
    clip = tmp_path / "short.mkv"
    subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc2=size=160x90:rate=24:duration=2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    str(clip)], check=True, stdin=subprocess.DEVNULL)
    s = _sampler()
    pairs = s.get_matched_frame_pairs(clip, clip, num_pairs=30, alignment=VideoAlignment())
    assert len(pairs) == 30
    assert len(set(pairs)) == len(pairs), f"duplicate pairs: {pairs}"       # was 15 x (47, 47)
    assert all(0 <= a <= 47 and 0 <= b <= 47 for a, b in pairs)
    assert [p[0] for p in pairs] == sorted(p[0] for p in pairs)


@pytest.mark.skipif(not FFMPEG, reason="ffmpeg not available")
def test_requesting_more_pairs_than_frames_is_reduced_not_duplicated(tmp_path):
    clip = tmp_path / "tiny.mkv"
    subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc2=size=160x90:rate=24:duration=0.5", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    str(clip)], check=True, stdin=subprocess.DEVNULL)   # 12 frames
    s = _sampler(skip_start_seconds=0.0, skip_end_seconds=0.0)
    pairs = s.get_matched_frame_pairs(clip, clip, num_pairs=30, alignment=VideoAlignment())
    assert len(pairs) <= 12
    assert len(set(pairs)) == len(pairs)


@pytest.mark.skipif(not FFMPEG, reason="ffmpeg not available")
def test_cli_style_skip_zero_reaches_the_first_frame(tmp_path):
    """--skip-intro 0 on a 10 s clip: sampling starts at the very first frame."""
    clip = tmp_path / "ten.mkv"
    subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc2=size=160x90:rate=24:duration=10", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    str(clip)], check=True, stdin=subprocess.DEVNULL)
    s = _sampler(skip_start_seconds=0.0, skip_end_seconds=0.0)
    pairs = s.get_matched_frame_pairs(clip, clip, num_pairs=40, alignment=VideoAlignment())
    assert pairs[0][0] < 6                    # (0.5/40) of 240 frames
    assert pairs[-1][0] > 234                 # last sample sits in the final frames
    assert pairs[-1][0] <= 239
