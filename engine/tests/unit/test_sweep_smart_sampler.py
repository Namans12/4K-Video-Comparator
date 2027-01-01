import cv2
import pytest

import smart_sampler
from smart_sampler import FrameCategory, SampledFrame, SmartSampler, VideoAlignment

FPS = 24000.0 / 1001.0  # 23.976...


class _FakeCap:
    def __init__(self, *a, **k):
        pass

    def isOpened(self):
        return True

    def get(self, prop):
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return 200000
        if prop == cv2.CAP_PROP_FPS:
            return FPS
        return 0.0

    def release(self):
        pass


def _sample(idx):
    return SampledFrame(
        frame_index=idx, timestamp=idx / FPS, category=FrameCategory.MIDTONE,
        brightness=100.0, motion_score=0.0, detail_score=0.0, has_skin_tones=False,
        fingerprint="0" * 16,
    )


def test_matched_pairs_map_identical_timelines_to_identical_frame_indices(monkeypatch):
    monkeypatch.setattr(smart_sampler.cv2, "VideoCapture", _FakeCap)
    sampler = SmartSampler()
    # Frame indices where int((idx / fps) * fps) != idx for 23.976 fps.
    bad = [i for i in range(1000, 20000) if int((i / FPS) * FPS) != i][:40]
    assert bad, "precondition: truncation must misfire for this fps"
    samples = [_sample(i) for i in bad]
    monkeypatch.setattr(sampler, "align_videos", lambda *a, **k: VideoAlignment())
    monkeypatch.setattr(sampler, "get_smart_sample_indices", lambda *a, **k: samples)

    _, pairs = sampler.get_smart_matched_pairs("a.mkv", "b.mkv")

    # Same fps, no offset -> frame i of video 1 must pair with frame i of video 2.
    assert [p[1] for p in pairs] == [p[0] for p in pairs]
