"""The extracted Dolby Vision RPU is cached per file, so a file in several comparisons is read once."""

import os
import time

import pytest

import dolby_vision_analyzer as dv

SUMMARY = "Frames: 10\nProfile: 8 (4)\nDM version: 1\nScene/shot count: 2\n"


@pytest.fixture
def analyzer(tmp_path, monkeypatch):
    monkeypatch.setenv("VC_CACHE_DIR", str(tmp_path / "cache"))
    a = dv.DolbyVisionAnalyzer.__new__(dv.DolbyVisionAnalyzer)
    import logging
    a.logger = logging.getLogger("t")
    a.dovi_tool_path = "dovi_tool"
    return a


def _video(tmp_path, name="a.mkv", size=1000):
    f = tmp_path / name
    f.write_bytes(b"x" * size)
    return f


def test_key_changes_when_the_file_changes(tmp_path):
    f = _video(tmp_path)
    k1 = dv._rpu_cache_key(f)
    assert k1 == dv._rpu_cache_key(f)
    f.write_bytes(b"y" * 2000)                              # replaced: size differs
    assert dv._rpu_cache_key(f) != k1
    g = _video(tmp_path, "b.mkv", 2000)                     # different path, same size
    assert dv._rpu_cache_key(g) != dv._rpu_cache_key(f)
    assert dv._rpu_cache_key(tmp_path / "missing.mkv") is None


def test_store_then_load_round_trip(analyzer, tmp_path):
    f = _video(tmp_path)
    src = tmp_path / "rpu.bin"
    src.write_bytes(b"RPUDATA")
    assert analyzer._rpu_cache_load(f, str(tmp_path / "out.bin")) is False      # miss first
    analyzer._rpu_cache_store(f, str(src))
    out = tmp_path / "out.bin"
    assert analyzer._rpu_cache_load(f, str(out)) is True and out.read_bytes() == b"RPUDATA"
    f.write_bytes(b"z" * 5000)                                                    # file replaced -> stale entry unused
    assert analyzer._rpu_cache_load(f, str(tmp_path / "out2.bin")) is False


def test_empty_rpu_is_never_cached(analyzer, tmp_path):
    f = _video(tmp_path)
    empty = tmp_path / "empty.bin"
    empty.write_bytes(b"")
    analyzer._rpu_cache_store(f, str(empty))
    assert analyzer._rpu_cache_load(f, str(tmp_path / "o.bin")) is False


def test_inspect_extracts_once_and_then_uses_the_cache(analyzer, tmp_path, monkeypatch):
    f = _video(tmp_path)
    calls = {"extract": 0}

    def fake_extract(video_path, rpu_path, cancel_event):
        calls["extract"] += 1
        open(rpu_path, "wb").write(b"RPU" * 100)
        return True, "annexb_pipe", ""

    class R:
        returncode, stdout, stderr = 0, SUMMARY, ""

    monkeypatch.setattr(analyzer, "_probe_dv_signaling",
                        lambda p: {"has_dv": True, "rpu_present": True, "profile": 8, "level": 6, "bl_compatible_id": 1, "el_present": False})
    monkeypatch.setattr(analyzer, "_extract_rpu_with_fallbacks", fake_extract)
    monkeypatch.setattr(dv, "run_bounded", lambda *a, **k: R())
    first = analyzer.inspect(f)
    second = analyzer.inspect(f)
    assert calls["extract"] == 1, "the second inspection must come from the cache"
    assert first.status == second.status == dv.DV_STATUS_OK


def test_cache_is_pruned_to_the_size_cap(analyzer, tmp_path, monkeypatch):
    monkeypatch.setattr(dv, "RPU_CACHE_MAX_BYTES", 250)
    src = tmp_path / "rpu.bin"
    src.write_bytes(b"R" * 100)
    for i in range(5):
        analyzer._rpu_cache_store(_video(tmp_path, f"f{i}.mkv", 100 + i), str(src))
        time.sleep(0.02)
    left = list((tmp_path / "cache" / "dv_rpu").glob("*.bin"))
    assert 1 <= len(left) <= 3 and sum(x.stat().st_size for x in left) <= 300
