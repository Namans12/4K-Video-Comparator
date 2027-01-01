"""Regression tests for server/app.py (torrent streaming API)."""
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("libtorrent")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from server import app as srv  # noqa: E402


# ------------------------------------------------------------------ range parsing

@pytest.mark.parametrize("header,size,expected", [
    ("bytes=0-99", 1000, (0, 99)),
    ("bytes=500-", 1000, (500, 999)),
    ("bytes=900-5000", 1000, (900, 999)),          # end clamped to file
    ("bytes=-100", 1000, (900, 999)),               # SUFFIX: last 100 bytes
    ("bytes=-5000", 1000, (0, 999)),                # suffix larger than file
    ("bytes=0-0", 1000, (0, 0)),
    ("bytes=0-9, 20-29", 1000, (0, 9)),             # multi-range: first only
    ("BYTES=10-19", 1000, (10, 19)),
])
def test_parse_range_valid(header, size, expected):
    assert srv._parse_range(header, size) == expected


@pytest.mark.parametrize("header,size", [
    ("bytes=2000-3000", 1000),   # start beyond EOF
    ("bytes=50-10", 1000),       # inverted
    ("bytes=-0", 1000),
    ("bytes=abc-def", 1000),
    ("items=0-10", 1000),
    ("bytes=0-10", 0),           # empty file
])
def test_parse_range_invalid(header, size):
    with pytest.raises(ValueError):
        srv._parse_range(header, size)


def test_suffix_range_serves_the_end_of_the_file_not_the_start(tmp_path, monkeypatch):
    video = tmp_path / "v.mkv"
    video.write_bytes(bytes(range(256)) * 4)  # 1024 bytes
    info = SimpleNamespace(main_video_path=video, handle=object())
    monkeypatch.setattr(srv, "wait_for_range", lambda *a, **k: True)
    srv.ACTIVE_JOBS["jobX"] = {"info1": info, "info2": info, "token": "tok"}
    try:
        client = TestClient(srv.app, client=("127.0.0.1", 50000))
        r = client.get("/stream/jobX/t1?token=tok", headers={"Range": "bytes=-16"})
        assert r.status_code == 206
        assert r.headers["content-range"] == "bytes 1008-1023/1024"
        assert r.content == video.read_bytes()[-16:]
    finally:
        srv.ACTIVE_JOBS.pop("jobX", None)


# ------------------------------------------------------------------- job lifecycle

def _fake_info(tmp_path):
    video = tmp_path / "v.mkv"
    video.write_bytes(b"x")
    return SimpleNamespace(main_video_path=video, handle=object())


def test_failed_job_is_unregistered_from_active_jobs(tmp_path, monkeypatch):
    """A failing stream_compare left the job (two libtorrent sessions + a still-valid
    stream token) in ACTIVE_JOBS forever."""
    monkeypatch.setattr(srv, "fetch_metadata", lambda *a, **k: _fake_info(tmp_path))

    def boom(*a, **k):
        raise RuntimeError("decode failed")

    monkeypatch.setattr(srv, "stream_compare", boom)
    req = srv.CompareRequest(magnet1="magnet:?a", magnet2="magnet:?b")
    with pytest.raises(RuntimeError, match="decode failed"):
        srv._run_job(req, tmp_path, "job-fail")
    assert "job-fail" not in srv.ACTIVE_JOBS


def test_successful_job_is_unregistered_and_uses_configured_stream_url(tmp_path, monkeypatch):
    monkeypatch.setattr(srv, "fetch_metadata", lambda *a, **k: _fake_info(tmp_path))
    monkeypatch.setenv("VIDEO_COMPARATOR_STREAM_BASE_URL", "http://127.0.0.1:9123/")
    seen = {}

    def fake_stream_compare(info1, info2, output_dir, progress_callback, ffmpeg_input1, ffmpeg_input2):
        seen["in1"], seen["in2"] = ffmpeg_input1, ffmpeg_input2
        seen["registered"] = "job-ok" in srv.ACTIVE_JOBS
        return {"winner": "video1"}

    monkeypatch.setattr(srv, "stream_compare", fake_stream_compare)
    req = srv.CompareRequest(magnet1="magnet:?a", magnet2="magnet:?b")
    result, elapsed = srv._run_job(req, tmp_path, "job-ok")
    assert result == {"winner": "video1"}
    assert seen["registered"] is True            # registered while ffmpeg needs the stream
    assert seen["in1"].startswith("http://127.0.0.1:9123/stream/job-ok/t1?token=")
    assert seen["in2"].startswith("http://127.0.0.1:9123/stream/job-ok/t2?token=")
    assert "job-ok" not in srv.ACTIVE_JOBS


def test_default_stream_url_is_port_8000(tmp_path, monkeypatch):
    monkeypatch.setattr(srv, "fetch_metadata", lambda *a, **k: _fake_info(tmp_path))
    monkeypatch.delenv("VIDEO_COMPARATOR_STREAM_BASE_URL", raising=False)
    seen = {}
    monkeypatch.setattr(srv, "stream_compare",
                        lambda i1, i2, output_dir, progress_callback, ffmpeg_input1, ffmpeg_input2:
                        seen.update(url=ffmpeg_input1) or {})
    srv._run_job(srv.CompareRequest(magnet1="a", magnet2="b"), tmp_path, "job-d")
    assert seen["url"].startswith("http://127.0.0.1:8000/stream/job-d/t1")


# -------------------------------------------------------------------------- auth

def test_api_key_is_enforced_and_compared_safely(monkeypatch):
    monkeypatch.setattr(srv, "API_KEY", "s3cret")
    client = TestClient(srv.app, client=("127.0.0.1", 50000))
    body = {}  # no magnets: a request that gets past auth is rejected with 400, not 401
    assert client.post("/compare", json=body).status_code == 401
    assert client.post("/compare", json=body, headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.post("/compare", json=body, headers={"X-API-Key": "s3cret"}).status_code == 400


def test_api_key_with_non_ascii_chars_does_not_crash(monkeypatch):
    monkeypatch.setattr(srv, "API_KEY", "s3cret")
    with pytest.raises(srv.HTTPException) as exc:
        srv._require_auth("clé-é")
    assert exc.value.status_code == 401
