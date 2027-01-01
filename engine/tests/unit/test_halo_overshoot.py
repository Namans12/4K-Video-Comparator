"""The halo score measures overshoot beside edges: low for clean/blurred pictures, rising with sharpening.

The earlier score (Laplacian sign changes + edge symmetry) read ~58/100 on every real video and was HIGHER for a
blurred copy than for an over-sharpened one, so the Detail Preservation axis it fed never discriminated.
"""

import cv2
import numpy as np

from halo_detector import HaloDetector


def _natural_frame(seed=0, h=720, w=1280):
    """Soft blobs with a few hard-edged shapes and a little grain: edges of many heights, like a film frame."""
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.integers(0, 256, (h // 8, w // 8), dtype=np.uint8), (0, 0), 1.5)
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    for _ in range(60):
        x0, y0 = int(rng.integers(0, w - 150)), int(rng.integers(0, h - 150))
        img[y0:y0 + int(rng.integers(30, 150)), x0:x0 + int(rng.integers(30, 150))] = float(rng.integers(10, 245))
    img = cv2.GaussianBlur(img, (0, 0), 1.0) + rng.normal(0, 1.5, img.shape).astype(np.float32)
    return np.clip(img, 0, 255)


def _unsharp(img, amount, sigma=1.5):
    return np.clip(img + amount * (img - cv2.GaussianBlur(img, (0, 0), sigma)), 0, 255)


def _score(img):
    return HaloDetector().analyze_single_frame(img.astype(np.uint8))["halo_score"]


def test_score_rises_with_the_amount_of_sharpening():
    base = _natural_frame()
    scores = [_score(_unsharp(base, a)) for a in (0.0, 0.5, 1.0, 2.0)]
    assert scores == sorted(scores) and len(set(scores)) == 4, scores
    assert scores[0] < 25 and scores[-1] > 45, scores           # clean reads low, heavy sharpening reads high


def test_a_blurred_picture_is_not_scored_as_haloed():
    """The old metric scored the blurred copy HIGHER than an over-sharpened one."""
    base = _natural_frame()
    blurred = cv2.GaussianBlur(base, (0, 0), 1.5)
    assert _score(blurred) < _score(base) + 1.0
    assert _score(blurred) < _score(_unsharp(base, 1.0))


def test_the_score_does_not_saturate_on_ordinary_content():
    for seed in range(3):
        s = _score(_natural_frame(seed))
        assert 0.0 <= s < 40.0, s


def test_a_textured_non_step_region_is_not_taken_for_a_halo():
    rng = np.random.default_rng(5)
    noise = np.clip(128 + rng.normal(0, 40, (720, 1280)), 0, 255).astype(np.float32)   # pure texture, no edges
    assert _score(noise) < 25


def test_overshoot_fields_use_the_documented_ranges():
    det = HaloDetector()
    r = det.analyze_single_frame(_unsharp(_natural_frame(), 1.0).astype(np.uint8))
    assert 0.0 <= r["halo_score"] <= 100.0
    assert r["gradient_reversals"] >= 0.0                       # median overshoot (fraction of the edge step)
    assert 0.0 <= r["ring_intensity"] <= 1.0 and 0.0 <= r["edge_symmetry"] <= 1.0
