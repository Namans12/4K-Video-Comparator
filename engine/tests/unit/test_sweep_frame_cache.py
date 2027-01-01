import threading
import time

import numpy as np

import frame_cache
from frame_cache import FrameCache


class _RacyCap:
    """Fake cv2.VideoCapture that, like the real one, is stateful: read() returns the
    frame at the *last* set() position, and a slow seek lets other threads interleave."""

    def __init__(self, *a, **k):
        self._pos = 0

    def isOpened(self):
        return True

    def set(self, prop, value):
        self._pos = int(value)
        time.sleep(0.002)
        return True

    def read(self):
        time.sleep(0.002)
        return True, np.full((4, 4, 3), self._pos, np.uint8)

    def release(self):
        pass


def test_concurrent_get_frame_returns_the_requested_frame(monkeypatch):
    monkeypatch.setattr(frame_cache.cv2, "VideoCapture", _RacyCap)
    fc = FrameCache("x.mkv", np.arange(100), lazy=True, memory_limit_mb=0)  # never cached
    wrong = []

    def worker(offset):
        for k in range(15):
            idx = (offset * 13 + k * 7) % 100
            frame = fc.get_frame(idx)
            if frame is None or int(frame[0, 0, 0]) != idx:
                wrong.append((idx, None if frame is None else int(frame[0, 0, 0])))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not wrong, f"frames returned for the wrong index: {wrong[:5]}"


def test_capture_uses_ffmpeg_backend_not_msmf(monkeypatch):
    calls = []

    class Cap(_RacyCap):
        def __init__(self, path, api=None):
            calls.append(api)
            super().__init__()

    monkeypatch.setattr(frame_cache.cv2, "VideoCapture", Cap)
    fc = FrameCache("x.mkv", np.arange(10), lazy=True)
    fc.get_frame(3)
    assert calls and calls[0] == frame_cache.cv2.CAP_FFMPEG
