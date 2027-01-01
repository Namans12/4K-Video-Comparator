"""Frame counts measured by packet counting are remembered per file, and the limit scales with the file size."""

import json
from types import SimpleNamespace

import pytest

import remux_planner as rp


@pytest.fixture
def media(tmp_path, monkeypatch):
    monkeypatch.setenv("VC_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(rp, "_ffprobe_exe", lambda: "ffprobe")
    f = tmp_path / "film.mkv"
    f.write_bytes(b"x" * 1000)
    return f


def _fake_run(calls, n=283893):
    def run(cmd, **kw):
        calls.append(cmd)
        return SimpleNamespace(returncode=0, stdout=json.dumps({"streams": [{"nb_read_packets": str(n)}]}))
    return run


def test_second_count_of_an_unchanged_file_is_free(media, monkeypatch):
    calls = []
    monkeypatch.setattr(rp, "run_bounded", _fake_run(calls))
    assert rp.count_video_packets(str(media), 0) == 283893
    assert rp.count_video_packets(str(media), 0) == 283893
    assert len(calls) == 1


def test_a_changed_file_is_counted_again(media, monkeypatch):
    calls = []
    monkeypatch.setattr(rp, "run_bounded", _fake_run(calls))
    rp.count_video_packets(str(media), 0)
    media.write_bytes(b"y" * 5000)
    monkeypatch.setattr(rp, "run_bounded", _fake_run(calls, n=100))
    assert rp.count_video_packets(str(media), 0) == 100
    assert len(calls) == 2


def test_each_stream_has_its_own_entry(media, monkeypatch):
    calls = []
    monkeypatch.setattr(rp, "run_bounded", _fake_run(calls))
    rp.count_video_packets(str(media), 0)
    rp.count_video_packets(str(media), 2)
    assert len(calls) == 2


def test_failures_are_never_cached(media, monkeypatch):
    monkeypatch.setattr(rp, "run_bounded", lambda *a, **k: SimpleNamespace(returncode=1, stdout=""))
    assert rp.count_video_packets(str(media), 0) is None
    calls = []
    monkeypatch.setattr(rp, "run_bounded", _fake_run(calls))
    assert rp.count_video_packets(str(media), 0) == 283893 and len(calls) == 1


def test_timeout_grows_with_file_size(tmp_path, monkeypatch):
    f = tmp_path / "x.mkv"
    f.write_bytes(b"x")
    monkeypatch.setattr(rp.os.path, "getsize", lambda p: 44 * 1024 ** 3)
    t = rp._packet_count_timeout(str(f))
    assert t > rp.PACKET_COUNT_TIMEOUT_S and t == pytest.approx(44 * 1024 / 30.0, rel=0.01)       # ~25 min for 44 GB
    monkeypatch.setattr(rp.os.path, "getsize", lambda p: 10 * 1024 ** 2)
    assert rp._packet_count_timeout(str(f)) == rp.PACKET_COUNT_TIMEOUT_S
    monkeypatch.setattr(rp.os.path, "getsize", lambda p: 10 * 1024 ** 4)
    assert rp._packet_count_timeout(str(f)) == rp.PACKET_COUNT_MAX_TIMEOUT_S
