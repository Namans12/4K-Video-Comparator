"""Two copies of one film at slightly different speeds hold the same frames: pair frame N with frame N, not by time."""

import cv2
import numpy as np
import pytest

from smart_sampler import SmartSampler, VideoAlignment

W, H = 96, 54


def _frames(n, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for shot in range(n // 24 + 1):
        base = cv2.resize(rng.integers(20, 235, (9, 16, 3), dtype=np.uint8), (W, H), interpolation=cv2.INTER_CUBIC)
        out += [np.roll(base, i, axis=1) for i in range(24)]
    return out[:n]


def _write(path, frames, fps):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (W, H))
    for f in frames:
        w.write(f)
    w.release()
    return path


# -------------------------------------------------------------------- the rule
@pytest.mark.parametrize("t1,t2,f1,f2,expected", [
    (283893, 283893, 24.0, 24000 / 1001, True),        # WEB-DL 24.000 vs Blu-ray 23.976, same frames
    (100000, 100000, 25.0, 24.0, True),                # PAL speed-up
    (100000, 100000, 24.0, 24.0, False),               # same rate: time and index agree anyway
    (100000, 100200, 24.0, 23.976, True),              # 0.2 % count difference is tolerated
    (100000, 106000, 25.0, 24.0, False),               # 6 % more frames: a different cut, not a speed change
    (100000, 100000, 60.0, 24.0, False),               # frame-rate conversion, not a speed change
    (0, 100, 24.0, 25.0, False),
])
def test_rule(t1, t2, f1, f2, expected):
    assert SmartSampler.frames_correspond_by_index(t1, t2, f1, f2) is expected


# ---------------------------------------------------------------- the pairing
def test_same_frames_at_different_speeds_are_paired_by_index(tmp_path):
    frames = _frames(960)
    a = _write(tmp_path / "a.avi", frames, 24.0)
    b = _write(tmp_path / "b.avi", frames, 25.0)                       # the same 960 frames, played 4 % faster
    pairs = SmartSampler().get_matched_frame_pairs(a, b, num_pairs=10, alignment=VideoAlignment(confidence=0.9))
    assert pairs and all(i1 == i2 for i1, i2 in pairs), pairs


def test_a_found_offset_is_applied_in_frames(tmp_path):
    frames = _frames(960)
    a = _write(tmp_path / "a.avi", frames, 24.0)
    b = _write(tmp_path / "b.avi", frames, 25.0)
    al = VideoAlignment(video1_offset_frames=0, video2_offset_frames=6, confidence=0.9)
    pairs = SmartSampler().get_matched_frame_pairs(a, b, num_pairs=10, alignment=al)
    assert all(i2 - i1 == 6 for i1, i2 in pairs if i2 < 959), pairs


def test_files_with_different_frame_counts_still_pair_by_time(tmp_path):
    a = _write(tmp_path / "a.avi", _frames(960), 24.0)
    b = _write(tmp_path / "b.avi", _frames(960, seed=1)[:600], 25.0)    # much shorter: not the same frames
    pairs = SmartSampler().get_matched_frame_pairs(a, b, num_pairs=6, alignment=VideoAlignment(confidence=0.9))
    assert any(i1 != i2 for i1, i2 in pairs)                            # time mapping (24 vs 25 fps) is still in force


def test_equal_rates_are_unchanged(tmp_path):
    frames = _frames(960)
    a = _write(tmp_path / "a.avi", frames, 24.0)
    b = _write(tmp_path / "b.avi", frames, 24.0)
    pairs = SmartSampler().get_matched_frame_pairs(a, b, num_pairs=8, alignment=VideoAlignment(confidence=0.9))
    assert all(i1 == i2 for i1, i2 in pairs)


# --------------------------------------------------- the verification follows suit
def test_a_wrong_offset_is_corrected_for_files_of_different_speed(tmp_path):
    frames = _frames(960)
    a = _write(tmp_path / "a.avi", frames, 24.0)
    b = _write(tmp_path / "b.avi", frames, 25.0)
    wrong = VideoAlignment(video2_offset_frames=79, confidence=0.75, method="fingerprint_matching")
    fixed = SmartSampler()._verify_against_identity(a, b, wrong)
    assert fixed.method == "identity_verified" and fixed.video2_offset_frames == 0


def test_a_true_offset_is_kept_for_files_of_different_speed(tmp_path):
    frames = _frames(960)
    a = _write(tmp_path / "a.avi", frames, 24.0)
    b = _write(tmp_path / "b.avi", _frames(24, seed=5) + frames[:936], 25.0)      # 24 extra frames at the start of b
    true = VideoAlignment(video2_offset_frames=24, confidence=0.8, method="fingerprint_matching")
    kept = SmartSampler()._verify_against_identity(a, b, true)
    assert kept.method == "fingerprint_matching" and kept.video2_offset_frames == 24


def test_a_wrong_offset_in_time_warp_anchors_is_corrected_for_files_of_different_speed(tmp_path):
    """The pipeline's alignment carries time-warp anchors; they must not shield a wrong offset from verification."""
    frames = _frames(960)
    a = _write(tmp_path / "a.avi", frames, 24.0)
    b = _write(tmp_path / "b.avi", frames, 25.0)
    wrong = VideoAlignment(video2_offset_frames=79, confidence=0.75, method="fingerprint_matching",
                           timewarp_anchors=[(5.0, 5.0 + 79 / 25.0), (20.0, 20.0 + 79 / 25.0), (35.0, 35.0 + 79 / 25.0)])
    fixed = SmartSampler()._verify_against_identity(a, b, wrong)
    assert fixed.method == "identity_verified" and not fixed.timewarp_anchors and fixed.video2_offset_frames == 0


def test_true_time_warp_anchors_are_kept(tmp_path):
    frames = _frames(960)
    a = _write(tmp_path / "a.avi", frames, 24.0)
    b = _write(tmp_path / "b.avi", _frames(24, seed=5) + frames[:936], 25.0)      # genuine 24-frame offset
    # frame f of a is frame f + 24 of b: time t1 -> (t1 * 24 + 24) / 25
    anchors = [(t, (t * 24.0 + 24) / 25.0) for t in (5.0, 20.0, 35.0)]
    true = VideoAlignment(video2_offset_frames=24, confidence=0.8, method="fingerprint_matching", timewarp_anchors=anchors)
    kept = SmartSampler()._verify_against_identity(a, b, true)
    assert kept.method == "fingerprint_matching" and kept.timewarp_anchors
