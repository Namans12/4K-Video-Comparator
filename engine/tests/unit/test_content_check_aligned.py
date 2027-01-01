"""Content check: repeat it on the ALIGNED frame pairs, so files of different length are not called 'different content'."""

import logging
import types

import pytest

import enhanced_comparator as ec
from enhanced_comparator import EnhancedVideoComparator as E, MetadataExtractor


def _cmp():
    c = E.__new__(E)
    c.video1_path, c.video2_path = "a.mkv", "b.mkv"
    c.logger = logging.getLogger("t")
    c._find_ffmpeg = lambda: "ffmpeg"
    return c


META = types.SimpleNamespace(fps=24000 / 1001)
PAIRS = [(i * 1000, i * 1000) for i in range(1, 13)]


@pytest.fixture(autouse=True)
def _imagehash(monkeypatch):
    monkeypatch.setattr(ec, "IMAGEHASH_AVAILABLE", True)


def test_matching_aligned_frames_give_a_small_distance(monkeypatch):
    monkeypatch.setattr(MetadataExtractor, "_extract_single_hash_frame",
                        staticmethod(lambda ffmpeg, path, ts, out, logger: "00ff00ff00ff00ff"))
    assert _cmp()._recheck_content_on_aligned_pairs(PAIRS, META, META) == 0.0


def test_different_content_stays_far_apart(monkeypatch):
    hashes = {"a.mkv": "0000000000000000", "b.mkv": "ffffffffffffffff"}
    monkeypatch.setattr(MetadataExtractor, "_extract_single_hash_frame",
                        staticmethod(lambda ffmpeg, path, ts, out, logger: hashes[str(path)]))
    assert _cmp()._recheck_content_on_aligned_pairs(PAIRS, META, META) == 64.0


def test_three_spread_pairs_are_used(monkeypatch):
    seen = []
    monkeypatch.setattr(MetadataExtractor, "_extract_single_hash_frame",
                        staticmethod(lambda ffmpeg, path, ts, out, logger: seen.append((path, round(ts, 1))) or "00ff00ff00ff00ff"))
    _cmp()._recheck_content_on_aligned_pairs(PAIRS, META, META)
    a_times = [t for p, t in seen if p == "a.mkv"]
    assert len(a_times) == 3 and a_times == sorted(a_times) and a_times[0] < a_times[1] < a_times[2]


def test_too_few_pairs_or_no_ffmpeg_gives_none(monkeypatch):
    monkeypatch.setattr(MetadataExtractor, "_extract_single_hash_frame",
                        staticmethod(lambda *a, **k: "00ff00ff00ff00ff"))
    assert _cmp()._recheck_content_on_aligned_pairs(PAIRS[:2], META, META) is None
    c = _cmp()
    c._find_ffmpeg = lambda: None
    assert c._recheck_content_on_aligned_pairs(PAIRS, META, META) is None


def test_unreadable_frames_give_none(monkeypatch):
    monkeypatch.setattr(MetadataExtractor, "_extract_single_hash_frame", staticmethod(lambda *a, **k: None))
    assert _cmp()._recheck_content_on_aligned_pairs(PAIRS, META, META) is None


def test_the_bars_of_the_whole_film_count_in_the_second_check(monkeypatch, tmp_path):
    """2026-12-31: the dark side of a dark scene was cut off as a bar here, so one film was called DIFFERENT content."""
    import cv2
    import numpy as np
    pytest.importorskip("imagehash")
    rng = np.random.default_rng(5)
    picture = cv2.resize(rng.integers(40, 220, (6, 10, 3), np.uint8), (640, 266), interpolation=cv2.INTER_CUBIC)
    dark = picture.copy()
    dark[:, 400:] = dark[:, 400:] // 24
    barred = cv2.copyMakeBorder(dark, 47, 47, 0, 0, cv2.BORDER_CONSTANT)

    def grab(ffmpeg, path, ts, out, logger):
        cv2.imwrite(str(out), dark if path == "a.mkv" else barred)
        return "0000000000000000" if path == "a.mkv" else "ffffffffffffffff"           # what one frame's own bars gave
    monkeypatch.setattr(MetadataExtractor, "_extract_single_hash_frame", staticmethod(grab))
    c = _cmp()
    c._picture_rect = {1: None, 2: (0.0, 47 / 360, 1.0, 313 / 360)}
    assert c._recheck_content_on_aligned_pairs(PAIRS, META, META) <= 6
