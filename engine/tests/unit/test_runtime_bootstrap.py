"""Tests for runtime_bootstrap (torch-first import ordering + runtime report)."""

import importlib
import logging
import sys

import pytest

import runtime_bootstrap as rb

EXPECTED_KEYS = {
    "python", "bootstrap", "torch", "numpy", "opencv", "cupy",
    "optional_modules", "opencv_dists", "nvidia_gpu",
}
OPTIONAL = {
    "pyiqa", "clip", "open_clip", "pytorch_msssim", "imagehash",
    "pymediainfo", "skimage", "scipy", "PIL",
}


def test_import_is_idempotent():
    handles_before = list(rb._DLL_DIR_HANDLES)
    dirs_before = list(rb._DLL_DIRS_ADDED)
    state_before = dict(rb._STATE)

    again = importlib.import_module("runtime_bootstrap")
    assert again is rb
    rb.bootstrap()
    rb.bootstrap()

    assert rb._DLL_DIR_HANDLES == handles_before
    assert rb._DLL_DIRS_ADDED == dirs_before
    assert rb._STATE["torch_loaded"] == state_before["torch_loaded"]
    assert rb._STATE["torch_error"] == state_before["torch_error"]


def test_torch_state_matches_sys_modules():
    status = rb.torch_preload_status()
    if status["loaded"]:
        assert "torch" in sys.modules
    else:
        # Either not installed or failed; failure must be explained.
        spec_present = rb._find_spec("torch")
        assert (not spec_present) or status["error"]


def test_report_has_expected_keys_and_never_raises():
    report = rb.get_runtime_report(probe_imports=False)
    assert EXPECTED_KEYS <= set(report)
    assert set(report["optional_modules"]) == OPTIONAL
    for key in ("installed", "loaded", "version", "cuda_available", "device_name", "error", "hint"):
        assert key in report["torch"]
    for key in ("available", "version", "file", "has_cuda_module", "cuda_device_count",
                "cudacodec_reader"):
        assert key in report["opencv"]
    assert "version" in report["python"] and "executable" in report["python"]


def test_report_survives_failing_optional_imports(monkeypatch):
    real = rb._import_module

    def flaky(name):
        if name in OPTIONAL | {"cupy", "cv2", "numpy"}:
            raise ImportError(f"simulated failure for {name}")
        return real(name)

    monkeypatch.setattr(rb, "_import_module", flaky)
    report = rb.get_runtime_report(probe_imports=True)
    assert EXPECTED_KEYS <= set(report)
    for name in OPTIONAL:
        assert report["optional_modules"][name]["available"] is False
        assert "simulated failure" in report["optional_modules"][name]["error"]
    assert report["opencv"]["available"] is False
    assert report["numpy"]["available"] is False
    assert report["cupy"]["available"] is False
    # Formatting a heavily degraded report must not raise either.
    assert isinstance(rb.format_runtime_report(report), str)


def test_format_contains_every_section():
    text = rb.format_runtime_report(rb.get_runtime_report(probe_imports=False))
    for section in ("Python", "PyTorch", "NumPy", "OpenCV", "CuPy", "Optional modules", "GPU"):
        assert section in text
    assert any(mark in text for mark in ("\u2705", "\u26a0", "\u274c"))
    for name in OPTIONAL:
        assert name in text


def _fake_report(**over):
    report = {
        "python": {"version": "3.11", "executable": "python", "platform": "win32"},
        "bootstrap": {"loaded": True, "error": None, "late_imports": [], "dll_dirs": []},
        "torch": {"installed": True, "loaded": True, "version": "2.0", "cuda_available": True,
                  "device_name": "RTX", "vram_mb": 4096, "cuda_version": "12.6",
                  "error": None, "hint": None},
        "numpy": {"available": True, "version": "2.0", "error": None},
        "opencv": {"available": True, "version": "4.13", "file": "x/cv2.pyd",
                   "has_cuda_module": True, "cuda_device_count": 1, "cuda_build": True,
                   "cudacodec_reader": True, "opencl": True, "error": None},
        "cupy": {"available": False, "version": None, "device_count": None, "error": None},
        "optional_modules": {},
        "opencv_dists": [],
        "nvidia_gpu": {"detected": True, "via": "torch.cuda", "name": "RTX", "memory_mb": 4096},
    }
    for k, v in over.items():
        report[k] = {**report[k], **v} if isinstance(v, dict) else v
    return report


def test_no_warnings_for_healthy_runtime():
    assert rb.collect_degradation_warnings(_fake_report()) == []


def test_warns_when_torch_installed_but_failed():
    rep = _fake_report(torch={"loaded": False, "error": "OSError: [WinError 127] shm.dll",
                              "hint": rb._TORCH_HINT})
    msgs = rb.collect_degradation_warnings(rep)
    assert len(msgs) == 1
    assert "failed to load" in msgs[0] and "libiomp5md" in msgs[0] and "README" in msgs[0]


def test_warns_when_opencv_cpu_only_with_nvidia_gpu(caplog):
    rep = _fake_report(opencv={"cuda_device_count": 0})
    with caplog.at_level(logging.WARNING, logger="rb-test"):
        msgs = rb.warn_if_degraded(logging.getLogger("rb-test"), report=rep)
    assert len(msgs) == 1
    assert "CPU-only" in msgs[0] and "OpenCV CUDA build" in msgs[0]
    assert any(r.levelno == logging.WARNING and "CPU-only" in r.getMessage() for r in caplog.records)


def test_no_cpu_only_warning_without_nvidia_gpu():
    rep = _fake_report(opencv={"cuda_device_count": 0},
                       nvidia_gpu={"detected": False, "via": None, "name": None})
    assert rb.collect_degradation_warnings(rep) == []


def test_warns_on_conflicting_opencv_dists():
    rep = _fake_report(opencv_dists=[
        {"name": "opencv-python", "version": "4.9", "installer": "pip", "cv2_inside_location": True},
        {"name": "opencv-contrib-python", "version": "4.9", "installer": "pip",
         "cv2_inside_location": True},
    ])
    msgs = rb.collect_degradation_warnings(rep)
    assert len(msgs) == 1 and "Multiple OpenCV" in msgs[0]

    shadowed = _fake_report(opencv_dists=[
        {"name": "opencv-python", "version": "4.9", "installer": "pip", "cv2_inside_location": False},
    ])
    msgs = rb.collect_degradation_warnings(shadowed)
    assert len(msgs) == 1 and "shadowed" in msgs[0]


def test_torch_first_ordering_in_fresh_interpreter():
    """numpy/cv2/scipy imported AFTER runtime_bootstrap must not break `import torch`."""
    import subprocess
    import textwrap
    from pathlib import Path

    if not rb.torch_preload_status()["loaded"]:
        pytest.skip("torch not available in this environment")
    root = Path(rb.__file__).resolve().parent
    code = textwrap.dedent(
        """
        import runtime_bootstrap, numpy
        try:
            import cv2
        except ImportError:
            pass
        import scipy.ndimage
        import torch
        print(torch.__version__)
        """
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(root),
                          capture_output=True, text=True, timeout=180)
    assert proc.returncode == 0, proc.stderr
