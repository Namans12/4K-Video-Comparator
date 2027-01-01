#!/usr/bin/env python3
"""Environment verifier for the 4K Video Comparator.

Run it with the project's interpreter (setup_windows.ps1 does this for you):

    .venv\\Scripts\\python.exe setup\\verify_env.py --gpu --neural --server

It checks the things that actually broke in the past:

* the import-order regression (``import numpy/cv2/scipy`` BEFORE ``import torch``
  used to fail with ``WinError 127 ... torch\\lib\\shm.dll`` because conda-forge
  numpy (MKL) and pip torch both ship ``libiomp5md.dll``).  Both orders are
  tested, each in a fresh subprocess so one cannot mask the other.
* exactly ONE OpenCV distribution is installed, and it has the contrib module
  ``cv2.quality`` (BRISQUE / SSIM).
* the optional stacks requested via flags import correctly.

Exit code 0 = everything requested is OK, 1 = at least one hard failure.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from importlib import metadata

OPENCV_DISTS = (
    "opencv-python",
    "opencv-python-headless",
    "opencv-contrib-python",
    "opencv-contrib-python-headless",
)

FAILURES: list[str] = []
WARNINGS: list[str] = []


def _ok(label: str, detail: str = "") -> None:
    print(f"  [ OK ] {label}{(' - ' + detail) if detail else ''}")


def _fail(label: str, detail: str = "") -> None:
    FAILURES.append(label)
    print(f"  [FAIL] {label}{(' - ' + detail) if detail else ''}")


def _warn(label: str, detail: str = "") -> None:
    WARNINGS.append(label)
    print(f"  [WARN] {label}{(' - ' + detail) if detail else ''}")


def _run(code: str, timeout: int = 300) -> tuple[bool, str]:
    """Run ``code`` in a fresh interpreter; return (ok, last output line)."""
    try:
        p = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
        )
    except subprocess.TimeoutExpired:
        return False, "timeout"
    out = (p.stdout or "").strip().splitlines()
    err = (p.stderr or "").strip().splitlines()
    if p.returncode == 0:
        return True, out[-1] if out else ""
    return False, (err[-1] if err else (out[-1] if out else f"exit {p.returncode}"))


def _installed(names: tuple[str, ...]) -> dict[str, str]:
    found: dict[str, str] = {}
    for dist in metadata.distributions():
        name = (dist.metadata["Name"] or "").lower().replace("_", "-")
        if name in names or name.startswith("opencv"):
            found[name] = dist.version
    return found


def check_python() -> None:
    print("Python")
    v = sys.version_info
    bits = 64 if sys.maxsize > 2**32 else 32
    detail = f"{sys.version.split()[0]} {bits}-bit at {sys.executable}"
    if v[:2] != (3, 11):
        _warn("Python 3.11 expected (verified version)", detail)
    elif bits != 64:
        _fail("64-bit Python required", detail)
    else:
        _ok("Python 3.11 x64", detail)
    if sys.prefix == getattr(sys, "base_prefix", sys.prefix):
        _warn("not inside a virtual environment", sys.prefix)
    import os

    if os.path.isfile(os.path.join(sys.base_prefix, "conda-meta", "history")) or os.path.isdir(
        os.path.join(sys.prefix, "conda-meta")
    ):
        # Pure-python conda base is fine; conda numpy/MKL is not.
        import glob

        for prefix in {sys.prefix, sys.base_prefix}:
            if glob.glob(os.path.join(prefix, "conda-meta", "numpy-*.json")) or os.path.exists(
                os.path.join(prefix, "Library", "bin", "libiomp5md.dll")
            ):
                _fail(
                    "conda-forge numpy / MKL (libiomp5md.dll) present in this interpreter's prefix",
                    f"{prefix} -> this is the torch WinError 127 trap; use the pip-only venv",
                )
    try:
        import tkinter  # noqa: F401

        _ok("tkinter importable (GUI)")
    except Exception as exc:  # pragma: no cover
        _fail("tkinter not importable (GUI will not start)", f"{type(exc).__name__}: {exc}")


def check_opencv() -> None:
    print("OpenCV")
    dists = _installed(OPENCV_DISTS)
    standard = [d for d in dists if d in OPENCV_DISTS]
    custom = [d for d in dists if d not in OPENCV_DISTS]
    print(f"         installed OpenCV distributions: {dists or 'none'}")
    if len(dists) > 1:
        _fail(
            "more than one OpenCV distribution installed (they overwrite each other's cv2/)",
            ", ".join(f"{k}=={v}" for k, v in dists.items()),
        )
    elif not dists:
        _fail("no OpenCV distribution installed")
    else:
        _ok("exactly one OpenCV distribution", ", ".join(f"{k}=={v}" for k, v in dists.items()))
    ok, detail = _run(
        "import cv2;"
        "print(cv2.__version__, 'quality=%s' % hasattr(cv2,'quality'),"
        " 'cuda_devices=%s' % (cv2.cuda.getCudaEnabledDeviceCount() if hasattr(cv2,'cuda') else 'n/a'))"
    )
    if not ok:
        _fail("import cv2", detail)
        return
    _ok("import cv2", detail)
    if "quality=True" not in detail:
        _fail("cv2.quality missing (needs opencv-contrib; BRISQUE/SSIM will not work)", detail)
    else:
        _ok("cv2.quality (opencv_contrib) present")
    if custom:
        print(f"         custom OpenCV build in use: {custom}")
    elif "cuda_devices=n/a" in detail or "cuda_devices=0" in detail:
        print("         (CPU-only OpenCV; install the CUDA wheel for cv2.cuda - optional)")


def check_import_orders(expect_gpu: bool) -> None:
    print("Import order (numpy/cv2/scipy vs torch) - the WinError 127 regression")
    ok, d = _run("import torch; print(torch.__version__)")
    if not ok:
        _fail("import torch", d)
        return
    torch_ver = d
    ok, d = _run(
        "import numpy, cv2, scipy.ndimage; import torch;"
        "print(torch.__version__, 'cuda=%s' % torch.cuda.is_available())"
    )
    (_ok if ok else _fail)("numpy -> cv2 -> scipy -> torch", d)
    ok2, d2 = _run(
        "import torch; import numpy, cv2, scipy.ndimage;"
        "print(torch.__version__, 'cuda=%s' % torch.cuda.is_available())"
    )
    (_ok if ok2 else _fail)("torch -> numpy -> cv2 -> scipy", d2)
    if ok2 and expect_gpu:
        if "cuda=True" not in d2:
            _warn("torch.cuda.is_available() is False (CPU torch build or no NVIDIA driver)", d2)
        elif "+cu" not in torch_ver:
            _warn("torch is not a +cuXXX build", torch_ver)
    ok3, d3 = _run(
        "import torch, torchvision; print(torchvision.__version__)"
    )
    (_ok if ok3 else _fail)("torchvision", d3)


def check_module(mod: str, label: str | None = None, code: str | None = None, hard: bool = True) -> None:
    ok, detail = _run(code or f"import {mod}; print(getattr({mod}, '__version__', 'ok'))")
    name = label or mod
    if ok:
        _ok(name, detail)
    else:
        (_fail if hard else _warn)(name, detail)


def check_gpu_extras() -> None:
    print("GPU extras")
    check_module(
        "cupy",
        "cupy (CUDA array library)",
        "import cupy as cp; a = cp.arange(4); print(cp.__version__, int(a.sum()),"
        " 'devices=%d' % cp.cuda.runtime.getDeviceCount())",
    )


def check_neural_extras() -> None:
    print("Neural extras")
    check_module("pytorch_msssim", "pytorch-msssim")
    check_module("clip", "openai-clip (module `clip`)", "import clip; print(len(clip.available_models()), 'models listed')")
    check_module("ftfy")
    check_module("pyiqa", "pyiqa", "import pyiqa; print(pyiqa.__version__)")


def check_server_extras() -> None:
    print("Server extras")
    for mod in ("fastapi", "uvicorn", "pydantic", "requests", "multipart"):
        check_module(mod)
    check_module("libtorrent", "libtorrent (optional)", hard=False)


def check_core() -> None:
    print("Core packages")
    for mod in ("numpy", "scipy", "skimage", "PIL", "imagehash", "yaml", "pymediainfo", "requests"):
        check_module(mod)
    ok, d = _run(
        "from skimage.color import deltaE_ciede2000, rgb2lab;import numpy as np;"
        "print(float(deltaE_ciede2000(rgb2lab(np.array([[[1.,0.,0.]]])), rgb2lab(np.array([[[0.9,0.1,0.]]])))[0,0]))"
    )
    (_ok if ok else _fail)("scikit-image CIEDE2000", d)
    check_module("pymediainfo", "pymediainfo bundled MediaInfo.dll", "from pymediainfo import MediaInfo; print('MediaInfo.can_parse =', MediaInfo.can_parse())")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", action="store_true", help="check torch/torchvision/cupy")
    ap.add_argument("--neural", action="store_true", help="check pyiqa/pytorch-msssim/clip (implies --gpu)")
    ap.add_argument("--server", action="store_true", help="check fastapi/uvicorn/... ")
    args = ap.parse_args()
    gpu = args.gpu or args.neural

    print("=" * 70)
    print("Video Comparator - environment verification")
    print("=" * 70)
    check_python()
    check_core()
    check_opencv()
    if gpu:
        check_import_orders(expect_gpu=True)
        check_gpu_extras()
    if args.neural:
        check_neural_extras()
    if args.server:
        check_server_extras()

    print("=" * 70)
    if FAILURES:
        print(f"RESULT: {len(FAILURES)} FAILURE(S):")
        for f in FAILURES:
            print(f"  - {f}")
        return 1
    print("RESULT: all requested checks passed" + (f" ({len(WARNINGS)} warning(s))" if WARNINGS else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
