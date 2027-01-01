"""With the alignment search disabled (fast / GUI presets), matching timelines must not be
reported as 'unknown' (0.5): that fell under the 0.75 trust bar and turned N-way 3-2 axis
wins into ties (found by the end-to-end suite)."""

import cv2
import numpy as np
import pytest

from smart_sampler import SmartSampler, SmartSamplingConfig


def _write_clip(path, frames, fps, size=(64, 48)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert writer.isOpened()
    rng = np.random.default_rng(0)
    for _ in range(frames):
        writer.write(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))
    writer.release()
    return path


def _sampler(enable_alignment):
    cfg = SmartSamplingConfig()
    cfg.enable_alignment = enable_alignment
    return SmartSampler(config=cfg)


@pytest.fixture
def clips(tmp_path):
    a = _write_clip(tmp_path / "a.mp4", frames=120, fps=24.0)
    b = _write_clip(tmp_path / "b.mp4", frames=120, fps=24.0)
    short = _write_clip(tmp_path / "short.mp4", frames=60, fps=24.0)
    other_fps = _write_clip(tmp_path / "fps25.mp4", frames=120, fps=25.0)
    return a, b, short, other_fps


def test_matching_timelines_are_trusted_when_search_disabled(clips):
    a, b, _, _ = clips
    al = _sampler(False).align_videos(a, b)
    assert al.method == "alignment_disabled_matching_timelines"
    assert al.confidence >= 0.75  # above the comparators' trust bar (min_alignment_confidence)


def test_different_frame_counts_stay_unverified(clips):
    a, _, short, _ = clips
    al = _sampler(False).align_videos(a, short)
    assert (al.method, al.confidence) == ("alignment_disabled", 0.5)


def test_different_frame_rates_stay_unverified(clips):
    a, _, _, fps25 = clips
    al = _sampler(False).align_videos(a, fps25)
    assert (al.method, al.confidence) == ("alignment_disabled", 0.5)


def test_unreadable_file_stays_unverified(clips, tmp_path):
    a, _, _, _ = clips
    missing = tmp_path / "nope.mp4"
    al = _sampler(False).align_videos(a, missing)
    assert al.confidence <= 0.5


def test_timeline_check_reports_why(clips):
    a, _, short, _ = clips
    s = _sampler(False)
    ok, why = s._timelines_consistent(a, a)
    assert ok and "120" in why
    ok, why = s._timelines_consistent(a, short)
    assert not ok and "frame counts differ" in why
