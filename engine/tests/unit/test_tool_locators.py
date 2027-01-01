"""The single-file installer keeps its private ffmpeg / dovi_tool next to the program; they must be found
even when the program is started without the launcher that puts them on PATH."""

import os

import dolby_vision_analyzer as dva
import ffmpeg_locator as fl


def test_private_ffmpeg_next_to_the_program_is_a_candidate(tmp_path, monkeypatch):
    bindir = tmp_path / "ffmpeg" / "bin"
    bindir.mkdir(parents=True)
    exe = bindir / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    exe.write_bytes(b"x")
    monkeypatch.setattr(fl, "_APP_DIR", str(tmp_path))
    monkeypatch.setattr(fl.shutil, "which", lambda name: None)
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    assert str(exe) in fl._collect_tool_candidates("ffmpeg", [])


def test_private_ffmpeg_gets_the_same_bonus_as_the_standard_folders(tmp_path, monkeypatch):
    monkeypatch.setattr(fl, "_APP_DIR", str(tmp_path))
    private = str(tmp_path / "ffmpeg" / "bin" / "ffmpeg.exe")
    other = str(tmp_path / "somewhere" / "ffmpeg.exe")
    caps = {"libvmaf": True, "cuda": True}
    assert fl._ffmpeg_base_score(private, caps) == fl._ffmpeg_base_score(other, caps) + 2


def test_private_dovi_tool_next_to_the_program_is_found_first(monkeypatch):
    wanted = os.path.join(os.path.dirname(os.path.abspath(dva.__file__)), "tools", "bin",
                          "dovi_tool.exe" if os.name == "nt" else "dovi_tool")
    real_exists = os.path.exists
    monkeypatch.setattr(dva.os.path, "exists", lambda p: True if p == wanted else real_exists(p))
    monkeypatch.setattr(dva.shutil, "which", lambda name: r"C:\somewhere\else\dovi_tool.exe")
    a = dva.DolbyVisionAnalyzer.__new__(dva.DolbyVisionAnalyzer)
    assert a._find_dovi_tool() == wanted
