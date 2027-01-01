import io

import frame_extractor
from frame_extractor import FrameExtractor


def test_progress_prints_survive_a_cp1252_stdout(monkeypatch, tmp_path):
    # Redirected stdout on Windows is cp1252 unless UTF-8 mode is on; the emoji progress
    # lines raised UnicodeEncodeError out of extract_thumbnails() and aborted the report.
    buf = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict")
    monkeypatch.setattr("sys.stdout", buf)
    fx = FrameExtractor()
    monkeypatch.setattr(fx, "_ffmpeg_path", None)
    monkeypatch.setattr(fx, "_extract_with_opencv_fast", lambda *a, **k: [])
    assert fx.extract_thumbnails(tmp_path / "nonexistent.mkv") == []
    frame_extractor._say("emoji \U0001F5BC ok")
