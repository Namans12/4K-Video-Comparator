import os
import subprocess
import tempfile

import pytest

import vmaf_calculator
from vmaf_calculator import VMAFCalculator, _libvmaf_harmonic_mean, _prepare_log_target


def test_log_target_is_a_bare_file_name_plus_cwd():
    # Built with os.sep so it is a real absolute path on both Windows and POSIX
    # (a literal "C:\..." string is a single file name on Linux).
    arg, cwd = _prepare_log_target(
        os.sep.join(["", "Users", "O'Brien [x],y", "AppData", "Local", "Temp", "tmpab12.json"]))
    assert arg == "tmpab12.json"
    for ch in ":\\/'[],":
        assert ch not in arg
    assert cwd


def test_harmonic_mean_is_finite_for_zero_scores():
    # Old code: len(all) / sum(1/s for s > 0) -> ZeroDivisionError when every score is 0
    # and an inflated value when only some are.
    assert _libvmaf_harmonic_mean([0.0, 0.0]) == pytest.approx(0.0)
    assert _libvmaf_harmonic_mean([100.0, 100.0]) == pytest.approx(100.0)
    assert _libvmaf_harmonic_mean([50.0, 100.0]) < 75.0  # below the arithmetic mean
    assert _libvmaf_harmonic_mean([]) == 0.0


def test_fast_mode_retries_on_cpu_when_cuda_decode_fails(monkeypatch, tmp_path):
    calc = VMAFCalculator()
    monkeypatch.setattr(calc, "check_vmaf_available", lambda: True)
    monkeypatch.setattr(calc, "_check_cuda_available", lambda: True)
    monkeypatch.setattr(calc, "_get_video_duration", lambda p: 1000.0)
    monkeypatch.setattr(calc, "_get_video_resolution", lambda p: (1920, 1080))
    seen = []

    def fake_run(cmd, cwd, timeout):
        gpu = "-hwaccel" in cmd
        seen.append(gpu)
        if gpu:
            return 1, "cuda decode failed"
        # emulate libvmaf writing its log into cwd
        log_arg = next(a for a in cmd if "log_path=" in a).split("log_path='")[1].split("'")[0]
        with open(os.path.join(cwd, log_arg), "w") as f:
            f.write('{"frames": [{"metrics": {"vmaf": 90.0}}, {"metrics": {"vmaf": 80.0}}]}')
        return 0, ""

    monkeypatch.setattr(calc, "_run_ffmpeg", fake_run)
    res = calc.calculate_vmaf_fast(tmp_path / "a.mkv", tmp_path / "b.mkv", num_samples=2)
    assert res is not None and res["mean"] == pytest.approx(85.0)
    # Sample 1: GPU then CPU retry; sample 2 stays on CPU.
    assert seen == [True, False, False]


def _libvmaf_ffmpeg():
    from ffmpeg_locator import find_ffmpeg, probe_ffmpeg_capabilities
    path = find_ffmpeg(prefer_cuda=False, prefer_libvmaf=True)
    if not path or not probe_ffmpeg_capabilities(path).get("libvmaf"):
        return None
    return path


@pytest.mark.skipif(_libvmaf_ffmpeg() is None, reason="ffmpeg with libvmaf not available")
def test_vmaf_works_when_temp_dir_contains_filtergraph_metacharacters(tmp_path, monkeypatch):
    ffmpeg = _libvmaf_ffmpeg()
    clip = tmp_path / "clip.mkv"
    subprocess.run(
        [ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=24",
         "-t", "1", "-pix_fmt", "yuv420p", "-c:v", "mpeg4", str(clip)],
        check=True, timeout=60,
    )
    weird = tmp_path / "o'brien [x],y dir"
    weird.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(weird))
    calc = VMAFCalculator()
    res = calc.calculate_vmaf(clip, clip, subsample=2)
    # An apostrophe in the temp path closed the quoted log_path early -> "No such filter".
    assert res is not None
    assert res["mean"] > 95
