"""Regression tests: halo scores are a pure function of the frame.

The detector used a single np.random.default_rng(42) that advanced across calls, so a
frame's score depended on how many frames had been analysed before it (A,B vs B,A gave
halo_score differing by 0.2%) - and the comparator calls it from a thread pool.
"""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest

from halo_detector import HaloDetector


def _busy_frame(seed, h=540, w=960):
    """A frame with far more than 5000 strong-edge pixels (so edge sub-sampling kicks in)
    and varied edge profiles (so *which* edges are sampled changes the score)."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w), 90, np.float32)
    for _ in range(140):
        x0, y0 = int(rng.integers(0, w - 80)), int(rng.integers(0, h - 80))
        x1, y1 = x0 + int(rng.integers(20, 80)), y0 + int(rng.integers(20, 80))
        img[y0:y1, x0:x1] = float(rng.integers(0, 255))
        # a ringing/overshoot band beside some edges, as an over-sharpened encode has
        if rng.random() < 0.5:
            img[y0:y1, max(0, x0 - 3):x0] = float(rng.integers(0, 255))
    img = cv2.GaussianBlur(img, (0, 0), float(rng.uniform(0.4, 1.2)))
    # unsharp masking: real overshoot beside the edges, so the halo score is non-zero and depends on
    # WHICH edges are sampled (a score stuck at 0 would make every determinism test below vacuous)
    img = img + 0.3 * (img - cv2.GaussianBlur(img, (0, 0), 2.5))
    return cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


@pytest.fixture(scope="module")
def frames():
    return {"A": _busy_frame(1), "B": _busy_frame(2)}


def _score(det, frame):
    return det.analyze_single_frame(frame)["halo_score"]


def _legacy_shared_rng_detector():
    """Emulates the old behaviour: one generator shared (and advanced) across calls."""
    det = HaloDetector()
    shared = np.random.default_rng(42)
    det._evenly_spaced_indices = lambda n, k: shared.choice(n, k, replace=False)
    return det


def test_frames_are_busy_enough_for_the_subsampling_to_matter(frames):
    det = HaloDetector()
    for f in frames.values():
        gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
        edges = det._detect_edges(gray)
        assert edges["strong_edge_count"] > 5000


def test_frames_have_a_measurable_halo_score(frames):
    det = HaloDetector()
    assert all(5.0 < _score(det, f) < 95.0 for f in frames.values())


def test_control_the_old_shared_generator_really_was_order_dependent(frames):
    """Guards the guard: with a shared advancing generator these frames DO score
    differently depending on call order, so the tests below can fail."""
    d1 = _legacy_shared_rng_detector()
    a_first = _score(d1, frames["A"])
    _score(d1, frames["B"])
    a_after_b = _score(d1, frames["A"])
    assert a_first != a_after_b


def test_score_does_not_depend_on_call_history(frames):
    det = HaloDetector()
    first = _score(det, frames["A"])
    _score(det, frames["B"])
    _score(det, frames["A"])
    assert _score(det, frames["A"]) == first
    assert _score(HaloDetector(), frames["A"]) == first      # fresh instance agrees


def test_ab_and_ba_give_exactly_mirrored_scores(frames):
    """Comparing (A, B) and (B, A) must give mirrored halo scores - not 0.2% apart."""
    det_ab, det_ba = HaloDetector(), HaloDetector()
    ab = (_score(det_ab, frames["A"]), _score(det_ab, frames["B"]))
    ba = (_score(det_ba, frames["B"]), _score(det_ba, frames["A"]))
    assert ab == (ba[1], ba[0])


def test_parallel_calls_match_sequential(frames):
    """The comparator analyses pairs on a thread pool sharing one detector."""
    det = HaloDetector()
    seq = [_score(det, frames["A"]), _score(det, frames["B"])] * 6
    with ThreadPoolExecutor(max_workers=4) as pool:
        par = list(pool.map(lambda f: _score(det, f), [frames["A"], frames["B"]] * 6))
    assert par == seq


def test_edge_position_subsampling_is_deterministic_and_even():
    idx = HaloDetector._evenly_spaced_indices(100_000, 5000)
    assert len(idx) == 5000 and len(set(idx.tolist())) == 5000
    assert idx.min() == 0 and idx.max() < 100_000
    assert np.array_equal(idx, HaloDetector._evenly_spaced_indices(100_000, 5000))
    assert np.all(np.diff(idx) >= 19)                 # evenly spread, not clustered
    assert np.array_equal(HaloDetector._evenly_spaced_indices(7, 10), np.arange(7))
    assert len(HaloDetector._evenly_spaced_indices(7, 0)) == 0


def test_no_random_generator_state_left_on_the_detector():
    assert not hasattr(HaloDetector(), "_rng")
