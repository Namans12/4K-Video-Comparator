"""A wrong fingerprint offset must not beat 'the files are frame-for-frame the same'; a true offset must survive."""

import cv2
import numpy as np
import pytest

from smart_sampler import SmartSampler, VideoAlignment

FPS, W, H = 24.0, 160, 90


def _shot(seed, n):
    rng = np.random.default_rng(seed)
    base = cv2.GaussianBlur(rng.integers(20, 235, (H // 6, W // 6, 3), dtype=np.uint8), (0, 0), 1.0)
    base = cv2.resize(base, (W, H), interpolation=cv2.INTER_CUBIC)
    return [np.roll(base, i, axis=1) for i in range(n)]            # a slow pan


def _film(shots):
    frames = []
    for seed, n in shots:
        frames += _shot(seed, n)
    return frames


def _write(path, frames):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    for f in frames:
        w.write(f)
    w.release()
    return path


SHOTS = [(i, 48) for i in range(1, 21)]                             # 20 shots x 2 s = 40 s


@pytest.fixture
def films(tmp_path):
    base = _film(SHOTS)
    a = _write(tmp_path / "a.avi", base)
    b_same = _write(tmp_path / "b_same.avi", base + _shot(99, 40))                     # same film + a longer tail
    b_shift = _write(tmp_path / "b_shift.avi", _shot(77, 60) + base)                    # 60 extra frames at the START
    return a, b_same, b_shift


def _sampler():
    return SmartSampler()


def test_a_wrong_offset_is_replaced_by_no_offset(films):
    a, b_same, _ = films
    wrong = VideoAlignment(video1_offset_frames=0, video2_offset_frames=261, confidence=0.8, method="fingerprint_matching")
    fixed = _sampler()._verify_against_identity(a, b_same, wrong)
    assert fixed.method == "identity_verified"
    assert fixed.video1_offset_frames == 0 and fixed.video2_offset_frames == 0
    assert fixed.confidence >= 0.9


def test_a_true_offset_is_kept(films):
    a, _, b_shift = films
    true = VideoAlignment(video1_offset_frames=0, video2_offset_frames=60, confidence=0.8, method="fingerprint_matching")
    kept = _sampler()._verify_against_identity(a, b_shift, true)
    assert kept is true or (kept.video2_offset_frames == 60 and kept.method == "fingerprint_matching")


def test_no_offset_stays_no_offset(films):
    a, b_same, _ = films
    zero = VideoAlignment(confidence=0.9, method="frame_hash_match")
    assert _sampler()._verify_against_identity(a, b_same, zero) is zero


def test_unreadable_videos_leave_the_alignment_alone(tmp_path):
    al = VideoAlignment(video2_offset_frames=30, confidence=0.7, method="fingerprint_matching")
    assert _sampler()._verify_against_identity(tmp_path / "nope1.avi", tmp_path / "nope2.avi", al) is al


def test_different_films_do_not_get_forced_to_identity(tmp_path):
    a = _write(tmp_path / "a.avi", _film(SHOTS))
    other = _write(tmp_path / "o.avi", _film([(1000 + i, 48) for i in range(20)]))
    al = VideoAlignment(video2_offset_frames=30, confidence=0.7, method="fingerprint_matching")
    out = _sampler()._verify_against_identity(a, other, al)
    assert out.method == "fingerprint_matching"                       # neither offset matches: leave it to the caller


def test_one_probe_on_a_shot_boundary_does_not_outvote_the_rest(monkeypatch):
    """Real case (AMZN vs remux): no offset matched 1.00 at 7 of 8 probes but -0.28 at one that straddled a cut,
    and the mean (0.82) lost to the search's anchors (0.91)."""
    sm = _sampler()
    seq_found = iter([0.81, 0.75, 0.93, 0.99, 0.91, 1.00, 0.99, 0.91])
    seq_ident = iter([1.00, 1.00, 1.00, 1.00, 0.90, -0.28, 1.00, 0.96])
    calls = {"n": 0}

    def fake_sig(cap, t, fps, total):
        return np.zeros((54, 96), np.float32)

    monkeypatch.setattr(SmartSampler, "_read_signature_at_time", staticmethod(fake_sig))

    def fake_sim(a, b):
        calls["n"] += 1
        return next(seq_found) if calls["n"] % 2 == 1 else next(seq_ident)

    monkeypatch.setattr(SmartSampler, "_signature_similarity", staticmethod(fake_sim))
    import smart_sampler as ss

    class Cap:
        def __init__(self, *a): pass
        def isOpened(self): return True
        def get(self, prop):
            return {ss.cv2.CAP_PROP_FRAME_COUNT: 283893.0, ss.cv2.CAP_PROP_FPS: 24.0}.get(prop, 0.0)
        def release(self): pass

    monkeypatch.setattr(ss.cv2, "VideoCapture", Cap)
    anchored = VideoAlignment(video2_offset_frames=144, confidence=0.85, method="content_timewarp_search",
                              timewarp_anchors=[(0.0, 0.8), (6000.0, 6006.8), (11828.9, 11839.4)])
    out = sm._verify_against_identity("a.mp4", "b.mkv", anchored)
    assert out.method == "identity_verified"
