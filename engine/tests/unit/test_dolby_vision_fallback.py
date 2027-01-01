from pathlib import Path

from dolby_vision_analyzer import DolbyVisionAnalyzer


def test_extract_rpu_uses_annexb_fallback(monkeypatch, tmp_path):
    analyzer = DolbyVisionAnalyzer()
    analyzer.dovi_tool_path = "dovi_tool"

    video_path = tmp_path / "sample.mp4"
    video_path.write_bytes(b"fake")
    out_rpu = tmp_path / "out.rpu"

    def fake_run_cancellable(cmd, _cancel_event, timeout_secs=600, poll_interval=2):
        input_path = cmd[2]
        output_path = cmd[4]
        if input_path.endswith(".mp4"):
            return 1, "Error: Invalid input file type."
        if input_path.endswith(".hevc"):
            Path(output_path).write_bytes(b"rpu")
            return 0, ""
        return 1, "unexpected"

    def fake_demux(_video_path, hevc_path):
        Path(hevc_path).write_bytes(b"hevc")
        return True, ""

    monkeypatch.setattr(analyzer, "_run_cancellable", fake_run_cancellable)
    monkeypatch.setattr(analyzer, "_demux_hevc_annexb", fake_demux)

    ok, method, _message = analyzer._extract_rpu_with_fallbacks(video_path, str(out_rpu), None)
    assert ok is True
    assert method == "demux_hevc_annexb"
    assert out_rpu.exists()


def test_extract_rpu_timeout_still_uses_fallback(monkeypatch, tmp_path):
    analyzer = DolbyVisionAnalyzer()
    analyzer.dovi_tool_path = "dovi_tool"

    video_path = tmp_path / "sample.mp4"
    video_path.write_bytes(b"fake")
    out_rpu = tmp_path / "out.rpu"

    def fake_run_cancellable(cmd, _cancel_event, timeout_secs=600, poll_interval=2):
        input_path = cmd[2]
        output_path = cmd[4]
        if input_path.endswith(".mp4"):
            return -1, "timed out after 600s"
        if input_path.endswith(".hevc"):
            Path(output_path).write_bytes(b"rpu")
            return 0, ""
        return 1, "unexpected"

    def fake_demux(_video_path, hevc_path):
        Path(hevc_path).write_bytes(b"hevc")
        return True, ""

    monkeypatch.setattr(analyzer, "_run_cancellable", fake_run_cancellable)
    monkeypatch.setattr(analyzer, "_extract_rpu_via_annexb_pipe", lambda *_args, **_kwargs: (False, "pipe failed"))
    monkeypatch.setattr(analyzer, "_demux_hevc_annexb", fake_demux)

    ok, method, _message = analyzer._extract_rpu_with_fallbacks(video_path, str(out_rpu), None)
    assert ok is True
    assert method == "demux_hevc_annexb"
    assert out_rpu.exists()
