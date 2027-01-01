"""Motion integrity: repeated frames are real repeats (not slow shots) and nothing is judged across a scene cut."""

import cv2
import numpy as np

from motion_integrity import MotionIntegrityAnalyzer


def _scene(seed, n, shift=1, size=(96, 160), blur=5):
    """n consecutive frames of one shot: a smooth random texture panning ``shift`` px per frame."""
    rng = np.random.default_rng(seed)
    base = cv2.GaussianBlur(rng.integers(0, 256, (size[0], size[1] + 80), dtype=np.uint8), (0, 0), blur)
    base = cv2.normalize(base, None, 20, 235, cv2.NORM_MINMAX)
    return [cv2.cvtColor(base[:, i * shift:i * shift + size[1]].copy(), cv2.COLOR_GRAY2BGR) for i in range(n)]


def test_a_slow_shot_is_not_a_run_of_repeated_frames():
    """Frames that are 99.9 % correlated (every slow shot) used to count as duplicates."""
    frames = _scene(1, 9, shift=0)                              # base frame ...
    frames = [np.clip(f.astype(np.int16) + (i % 2), 0, 255).astype(np.uint8) for i, f in enumerate(frames)]  # ... + 1 level flicker
    ma = MotionIntegrityAnalyzer()
    assert ma._detect_duplicate_frames([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames])["duplicate_count"] == 0


def test_a_repeated_frame_in_a_moving_shot_is_counted():
    frames = _scene(2, 9, shift=2)
    frames.insert(5, frames[4].copy())                          # frame 4 shown twice
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames]
    r = MotionIntegrityAnalyzer()._detect_duplicate_frames(gray)
    assert r["duplicate_count"] == 1


def test_a_static_shot_is_not_repeats():
    f = _scene(3, 1)[0]
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)] * 8
    assert MotionIntegrityAnalyzer()._detect_duplicate_frames(gray)["duplicate_count"] == 0


def test_bursts_are_split_at_a_hard_cut_and_short_runs_are_dropped():
    ma = MotionIntegrityAnalyzer()
    a, b = _scene(4, 6, shift=2), _scene(5, 6, shift=2)
    runs = ma.split_at_scene_cuts(a + b)
    assert [len(r) for r in runs] == [6, 6]
    assert ma.split_at_scene_cuts(a[:3] + b[:4]) == []          # 3 and 4 frames: neither run is long enough
    assert len(ma.split_at_scene_cuts(a)) == 1                  # no cut: untouched


def test_a_one_frame_hold_before_a_cut_is_invisible_and_not_counted():
    ma = MotionIntegrityAnalyzer()
    a, b = _scene(6, 7, shift=2), _scene(7, 7, shift=2)
    burst = a + [a[-1].copy()] + b                              # last frame of shot A held for one frame, then the cut
    runs = ma.split_at_scene_cuts(burst)
    assert len(runs) == 2 and all(len(r) >= 5 for r in runs)
    pooled = ma.analyze_bursts([burst])
    assert pooled["duplicate_frame_count"] == 0                 # the hold next to the cut is not a repeat


def test_the_cut_itself_is_not_judder_and_both_orders_agree():
    ma = MotionIntegrityAnalyzer()
    a, b = _scene(8, 7, shift=2), _scene(9, 7, shift=2)
    with_cut = ma.analyze_bursts([a + b])
    separate = ma.analyze_bursts([a, b])
    assert with_cut["judder_score"] == separate["judder_score"]
    assert with_cut["bursts_used"] == separate["bursts_used"] == 2


def test_a_repeat_inside_a_shot_is_still_penalised_in_a_burst():
    ma = MotionIntegrityAnalyzer()
    clean = _scene(10, 8, shift=3)
    stutter = clean[:4] + [clean[3].copy()] + clean[4:]
    assert ma.analyze_bursts([stutter])["duplicate_frame_count"] == 1
    assert ma.analyze_bursts([clean])["duplicate_frame_count"] == 0
