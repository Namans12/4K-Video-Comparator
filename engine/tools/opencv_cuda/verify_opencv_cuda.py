#!/usr/bin/env python3
"""
verify_opencv_cuda.py - standalone check that the cv2 you import really is a working CUDA build.

    python verify_opencv_cuda.py              # install + functional checks
    python verify_opencv_cuda.py --bench      # + CPU-vs-GPU micro-benchmark of what gpu_accelerator.py does
    python verify_opencv_cuda.py --bench --json result.json

Checks, in order
  1. pip distributions: FAILS if opencv-python / -headless / opencv-contrib-python(-headless) is installed
     (they own the same top-level `cv2/` folder and silently overwrite a custom CUDA build - pyiqa pulls
     opencv-python-headless in as a dependency!). Also detects an overwritten opencv-cuda install and a second
     cv2 folder on sys.path.
  2. import cv2: version, file, build-info lines for CUDA / cuDNN / NVCUVID, which DLL folders were used.
  3. CUDA device count > 0, device name / compute capability / is-compatible.
  4. Functional parity on a 3840x2160 frame, GPU vs CPU: upload/download round trip, cvtColor, Gaussian
     blur, Laplacian (ksize 3, float32 - exactly what the app does), absdiff.
  5. cv2.cudacodec.createVideoReader (NVDEC) on short H.264 and HEVC clips generated with ffmpeg testsrc2.
     NVDEC is optional for the app (it falls back to CPU / ffmpeg), so a failure here is a WARNING unless
     --require-nvdec is given.
  6. --bench: timing table + plain-English verdict.

Exit code: 0 = everything required passed, 1 = at least one required check failed, 2 = cv2 could not be imported.
Pure ASCII output; needs only numpy (and ffmpeg on PATH for the NVDEC / decode checks).
"""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata as md
import importlib.util
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

RESULTS = []  # (status, name, detail)
CONFLICTS = []  # conflicting pip opencv-python* distributions found


def rec(status: str, name: str, detail: str = "") -> str:
    RESULTS.append((status, name, detail))
    tag = {"PASS": "[ OK ]", "FAIL": "[FAIL]", "WARN": "[WARN]", "INFO": "[info]", "SKIP": "[skip]"}[status]
    print("%s %s%s" % (tag, name, (" - " + detail) if detail else ""), flush=True)
    return status


def section(title: str) -> None:
    print("\n=== %s %s" % (title, "=" * max(3, 70 - len(title))), flush=True)


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


# ------------------------------------------------------------------------------------------
# 1. distributions
# ------------------------------------------------------------------------------------------
BAD_PIP = re.compile(r"^opencv-(contrib-)?python(-headless)?(-rolling)?$")


def check_distributions() -> None:
    section("1. installed OpenCV pip distributions")
    dists = {}
    for d in md.distributions():
        try:
            n = norm(d.metadata["Name"] or "")
        except Exception:
            continue
        if n.startswith("opencv"):
            dists.setdefault(n, []).append(d)
    if not dists:
        rec("WARN", "no opencv* pip distribution found",
            "cv2 comes from somewhere else (PYTHONPATH / build tree / conda?) - OK for testing, not for deployment")
    for n, ds in sorted(dists.items()):
        for d in ds:
            ver = d.version
            loc = str(d.locate_file(""))
            if BAD_PIP.match(n):
                CONFLICTS.append("%s %s" % (n, ver))
                rec("FAIL", "CONFLICTING pip package installed: %s %s" % (n, ver),
                    "it owns the same cv2/ folder and overwrites/shadows the CUDA build. "
                    "Fix: pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python "
                    "opencv-contrib-python-headless && pip install --force-reinstall --no-deps <opencv_cuda wheel>. "
                    "pyiqa and similar packages re-install opencv-python-headless: install them with --no-deps.")
            elif n == "opencv-cuda":
                rec("PASS", "opencv-cuda %s installed" % ver, loc)
            else:
                rec("WARN", "other opencv distribution: %s %s" % (n, ver), loc)

    # more than one cv2 on sys.path?
    cv2_dirs = []
    for p in sys.path:
        try:
            c = Path(p or ".") / "cv2"
            if (c / "__init__.py").is_file() or any(c.glob("cv2*.pyd")) if c.is_dir() else False:
                cv2_dirs.append(str(c.resolve()))
        except OSError:
            pass
    cv2_dirs = list(dict.fromkeys(cv2_dirs))
    if len(cv2_dirs) > 1:
        rec("WARN", "several cv2 folders on sys.path (first one wins)", "; ".join(cv2_dirs))
    for c in cv2_dirs[:1]:
        info = Path(c) / "_build_info.json"
        if "opencv-cuda" in dists and not info.is_file():
            rec("FAIL", "opencv-cuda is installed but %s is missing" % info,
                "another package overwrote cv2/ (probably opencv-python-headless). Reinstall the wheel after removing it.")


# ------------------------------------------------------------------------------------------
# 2./3. import + device
# ------------------------------------------------------------------------------------------

def import_cv2():
    section("2. import cv2")
    print("python        : %s (%s) %s" % (sys.version.split()[0], platform.architecture()[0], sys.executable))
    t0 = time.perf_counter()
    try:
        import numpy as np  # noqa: F401
        print("numpy         : %s" % np.__version__)
    except Exception as e:  # pragma: no cover
        rec("FAIL", "numpy import failed", str(e))
        return None
    try:
        import warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            import cv2  # noqa
        for w in caught:
            if "opencv-cuda" in str(w.message):
                print("loader warning: %s" % w.message)
    except Exception as e:
        rec("FAIL", "import cv2 failed", "%s: %s" % (type(e).__name__, e))
        traceback.print_exc(limit=3)
        if CONFLICTS:
            print("hint: this import failure is almost certainly CAUSED BY the conflicting pip package(s) %s, which "
                  "overwrote files of the CUDA wheel (mixed, half-broken cv2/ folder). Uninstall them and re-install the "
                  "opencv_cuda wheel with --force-reinstall --no-deps." % ", ".join(CONFLICTS))
        else:
            print("hint: 'DLL load failed' = a CUDA 12 / cuDNN 9 / VC++ runtime folder was not found. "
                  "Set OPENCV_CUDA_DEBUG=1 and re-run to see the folders searched, or set OPENCV_CUDA_DLL_DIRS.")
        return None
    dt = time.perf_counter() - t0
    rec("PASS", "import cv2 (%.2f s)" % dt)
    print("cv2.__version__ : %s" % cv2.__version__)
    print("cv2.__file__    : %s" % cv2.__file__)

    info = {}
    ip = Path(cv2.__file__).parent / "_build_info.json"
    if ip.is_file():
        try:
            info = json.loads(ip.read_text(encoding="utf-8"))
            print("wheel built for : CUDA %s, arch %s, cuDNN %s, opencv %s (packaged %s)" % (
                info.get("cuda_toolkit"), ",".join(info.get("cuda_arch_bin") or []),
                info.get("cudnn_major"), info.get("opencv_version"), info.get("packaged_utc")))
        except Exception:
            pass
    try:
        dd = importlib.import_module("cv2._dll_dirs")
        if dd.LAST.get("dirs"):
            print("DLL folders used:")
            for d in dd.LAST["dirs"]:
                print("   %-26s %s" % (dd.LAST["reasons"].get(d, ""), d))
        if dd.LAST.get("missing"):
            rec("FAIL", "runtime DLLs not found", "; ".join(dd.LAST["missing"]))
    except Exception:
        pass

    bi = cv2.getBuildInformation()
    keep = re.compile(r"^\s*(NVIDIA|CUDA|cuDNN|NVCUVID|NVCUVENC|Video I/O|FFMPEG|DSHOW|MSMF|Parallel framework|"
                      r"OpenCL|Extra modules|Python 3|numpy|Version control|C\+\+ flags \(Release\)|"
                      r"Linker flags \(Release\)|.*cudacodec|To be built)", re.I)
    print("\nbuild information (excerpt):")
    shown = 0
    for line in bi.splitlines():
        if re.search(r"NVIDIA|CUDA|cuDNN|NVCUVID|NVCUVENC|FFMPEG|Parallel framework|Version control|Extra modules", line, re.I):
            print("   " + line.rstrip())
            shown += 1
    if shown == 0:
        print("   (no CUDA lines at all)")
    m = re.search(r"NVIDIA CUDA:\s+(YES|NO)(.*)", bi)
    if m and m.group(1) == "YES":
        rec("PASS", "build info: NVIDIA CUDA = YES", m.group(2).strip())
    else:
        rec("FAIL", "build info: NVIDIA CUDA is not YES",
            "this cv2 is a CPU-only build (probably a pip opencv-python* package overwrote the CUDA one)")
    m = re.search(r"cuDNN:\s+(YES|NO)(.*)", bi)
    if m:
        rec("INFO", "cuDNN: %s %s" % (m.group(1), m.group(2).strip()))
    if info:
        rec("INFO", "NVCUVID (NVDEC reader) compiled in: %s | NVCUVENC (NVENC writer): %s" % (
            info.get("have_nvcuvid"), info.get("have_nvcuvenc")))
    return cv2


def check_device(cv2) -> bool:
    section("3. CUDA device")
    if not hasattr(cv2, "cuda"):
        rec("FAIL", "cv2.cuda module missing")
        return False
    try:
        n = cv2.cuda.getCudaEnabledDeviceCount()
    except Exception as e:
        rec("FAIL", "getCudaEnabledDeviceCount() raised", "%s: %s" % (type(e).__name__, e))
        return False
    if n <= 0:
        rec("FAIL", "getCudaEnabledDeviceCount() = %d" % n,
            "no usable CUDA device: driver too old/missing, or the build has no CUDA support")
        return False
    rec("PASS", "getCudaEnabledDeviceCount() = %d" % n)
    sys.stdout.flush()
    try:
        cv2.cuda.printShortCudaDeviceInfo(0)
        sys.stdout.flush()
    except Exception as e:
        rec("WARN", "printShortCudaDeviceInfo failed", str(e))
    try:
        di = cv2.cuda.DeviceInfo(0)
        cc = "%d.%d" % (di.majorVersion(), di.minorVersion())
        try:
            free_gb = di.freeMemory() / 1024 ** 3
        except Exception:
            free_gb = float("nan")
        print("device 0: compute capability %s | %.1f GB total, %.1f GB free | multiprocessors %d | compatible=%s" % (
            cc, di.totalGlobalMem() / 1024 ** 3, free_gb, di.multiProcessorCount(), di.isCompatible()))
        if not di.isCompatible():
            rec("FAIL", "this OpenCV build contains no code runnable on %s (cc %s)" % (di.name(), cc),
                "rebuild with CUDA_ARCH_BIN/PTX covering this GPU (see build_opencv_cuda.ps1)")
            return False
        archs = None
        try:
            ci = Path(cv2.__file__).parent / "_build_info.json"
            archs = json.loads(ci.read_text()).get("cuda_arch_bin") if ci.is_file() else None
        except Exception:
            pass
        if archs and cc not in archs:
            rec("WARN", "GPU cc %s is not one of the SASS archs %s" % (cc, archs),
                "kernels are JIT-compiled from PTX on first use: expect a one-time delay "
                "(cached in %%APPDATA%%\\NVIDIA\\ComputeCache; cache size is raised to 4 GB automatically)")
    except Exception as e:
        rec("WARN", "DeviceInfo query failed", "%s: %s" % (type(e).__name__, e))
    return True


# ------------------------------------------------------------------------------------------
# 4. functional parity
# ------------------------------------------------------------------------------------------

def make_frame(np, cv2, w, h, seed=1):
    """Gradient + noise + a few hard edges, BGR uint8."""
    rng = np.random.default_rng(seed)
    gx = np.linspace(0, 255, w, dtype=np.float32)[None, :, None]
    gy = np.linspace(0, 255, h, dtype=np.float32)[:, None, None]
    img = 0.5 * gx + 0.5 * gy + np.array([0, 20, 40], np.float32)[None, None, :]
    img = img + rng.normal(0, 6, (h, w, 3)).astype(np.float32)
    img = np.clip(img, 0, 255).astype(np.uint8)
    for i in range(12):
        cx, cy = int(rng.integers(0, w)), int(rng.integers(0, h))
        cv2.circle(img, (cx, cy), int(rng.integers(20, max(21, h // 8))), tuple(int(v) for v in rng.integers(0, 255, 3)), -1)
        cv2.rectangle(img, (cx, cy), (min(w - 1, cx + w // 10), min(h - 1, cy + h // 12)),
                      tuple(int(v) for v in rng.integers(0, 255, 3)), 3)
    return img


def check_functional(cv2) -> None:
    import numpy as np
    section("4. functional parity GPU vs CPU (3840x2160)")
    W, H = 3840, 2160
    frame = make_frame(np, cv2, W, H)
    ok_all = True

    def check(name, fn, tol_desc):
        nonlocal ok_all
        t0 = time.perf_counter()
        try:
            passed, detail = fn()
        except Exception as e:
            passed, detail = False, "%s: %s" % (type(e).__name__, e)
            traceback.print_exc(limit=2)
        ms = (time.perf_counter() - t0) * 1000
        rec("PASS" if passed else "FAIL", "%s [%s]" % (name, tol_desc), "%s (%.0f ms)" % (detail, ms))
        ok_all &= passed

    # First GPU touch (context creation + module load + PTX JIT on newer GPUs)
    t0 = time.perf_counter()
    try:
        g = cv2.cuda_GpuMat()
        g.upload(frame)
        gg = cv2.cuda.cvtColor(g, cv2.COLOR_BGR2GRAY)
        gg.download()
        first = time.perf_counter() - t0
        rec("WARN" if first > 8 else "INFO", "first CUDA call (context + kernel load) took %.2f s" % first,
            "PTX JIT of kernels on a newer GPU - one-time, cached" if first > 8 else "")
    except Exception as e:
        rec("FAIL", "first CUDA call failed", "%s: %s" % (type(e).__name__, e))
        return

    def roundtrip():
        g = cv2.cuda_GpuMat()
        g.upload(frame)
        back = g.download()
        return np.array_equal(back, frame), "shape %s, identical=%s" % (back.shape, np.array_equal(back, frame))

    def cvt():
        g = cv2.cuda_GpuMat()
        g.upload(frame)
        gray = cv2.cuda.cvtColor(g, cv2.COLOR_BGR2GRAY).download()
        ref = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        d = np.abs(gray.astype(np.int16) - ref.astype(np.int16))
        return int(d.max()) <= 1, "max|diff|=%d mean=%.5f" % (d.max(), d.mean())

    gray_cpu = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    def gauss():
        g = cv2.cuda_GpuMat()
        g.upload(gray_cpu)
        out = cv2.cuda.createGaussianFilter(cv2.CV_8UC1, cv2.CV_8UC1, (3, 3), 0).apply(g).download()
        ref = cv2.GaussianBlur(gray_cpu, (3, 3), 0)
        d = np.abs(out.astype(np.int16) - ref.astype(np.int16))
        return int(d.max()) <= 1, "max|diff|=%d mean=%.5f" % (d.max(), d.mean())

    def lap():
        gf = gray_cpu.astype(np.float32)
        g = cv2.cuda_GpuMat()
        g.upload(gf)
        out = cv2.cuda.createLaplacianFilter(cv2.CV_32F, cv2.CV_32F, ksize=3).apply(g).download()
        ref = cv2.Laplacian(gf, cv2.CV_32F, ksize=3)
        d = np.abs(out - ref)
        vr = float(out.var()) / float(ref.var()) if ref.var() else 1.0
        return float(d.max()) <= 0.01 and abs(vr - 1) < 1e-4, "max|diff|=%.5f var ratio=%.7f" % (d.max(), vr)

    def adiff():
        g1, g2 = cv2.cuda_GpuMat(), cv2.cuda_GpuMat()
        g1.upload(gray_cpu)
        blurred = cv2.GaussianBlur(gray_cpu, (3, 3), 0)
        g2.upload(blurred)
        out = cv2.cuda.absdiff(g1, g2).download()
        ref = cv2.absdiff(gray_cpu, blurred)
        return np.array_equal(out, ref), "identical=%s" % np.array_equal(out, ref)

    check("GpuMat upload/download round trip", roundtrip, "exact")
    check("cuda.cvtColor BGR2GRAY", cvt, "max diff <= 1")
    check("cuda Gaussian 3x3", gauss, "max diff <= 1")
    check("cuda Laplacian ksize=3 float32", lap, "max diff <= 0.01, variance ratio within 1e-4")
    check("cuda.absdiff", adiff, "exact")

    # GPU vs CPU "sharpness" scores as the app would produce them
    gf = gray_cpu.astype(np.float32)
    g = cv2.cuda_GpuMat()
    g.upload(gf)
    s_gpu = float(cv2.cuda.createLaplacianFilter(cv2.CV_32F, cv2.CV_32F, ksize=3).apply(g).download().var() * 100)
    s_cpu = float(cv2.Laplacian(gray_cpu, cv2.CV_64F).var() * 100)
    ratio = s_gpu / s_cpu if s_cpu else float("nan")
    rec("INFO", "app sharpness score GPU(ksize=3)=%.1f vs CPU(default ksize=1)=%.1f  ratio=%.2f" % (s_gpu, s_cpu, ratio),
        "NOT interchangeable: gpu_accelerator.py uses ksize=3 on CUDA but cv2.Laplacian's default ksize=1 on CPU/OpenCL")
    if not ok_all:
        print("one or more functional checks failed")


# ------------------------------------------------------------------------------------------
# 5. NVDEC / cudacodec
# ------------------------------------------------------------------------------------------

def gen_clip(ffmpeg, out: Path, codec: str, w: int, h: int, frames: int, fps=30) -> bool:
    enc = {"h264": ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"],
           "hevc": ["-c:v", "libx265", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-x265-params", "log-level=error"]}[codec]
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
           "-i", "testsrc2=size=%dx%d:rate=%d" % (w, h, fps), "-frames:v", str(frames)] + enc + [str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 and codec == "hevc":  # fall back to NVENC if libx265 is not compiled in
        cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
               "-i", "testsrc2=size=%dx%d:rate=%d" % (w, h, fps), "-frames:v", str(frames),
               "-c:v", "hevc_nvenc", "-pix_fmt", "yuv420p", str(out)]
        r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode == 0 and out.is_file() and out.stat().st_size > 0


def nvdec_try(cv2, path: Path, nframes=10):
    """returns (ok, message, frames_decoded)"""
    try:
        rd = cv2.cudacodec.createVideoReader(str(path))
    except Exception as e:
        return False, "createVideoReader: %s" % str(e).strip().splitlines()[0][:200], 0
    got, shape = 0, None
    try:
        for _ in range(nframes):
            ret, gm = rd.nextFrame()
            if not ret:
                break
            got += 1
            if shape is None:
                shape = gm.download().shape
    except Exception as e:
        return False, "nextFrame: %s" % str(e).strip().splitlines()[0][:200], got
    if got == 0:
        return False, "reader opened but returned no frames", 0
    return True, "decoded %d frames, frame shape %s" % (got, shape), got


def check_nvdec(cv2, require: bool, tmp: Path):
    section("5. NVDEC decode via cv2.cudacodec")
    state = {"available": False}
    if not hasattr(cv2, "cudacodec") or not hasattr(cv2.cudacodec, "createVideoReader"):
        rec("FAIL" if require else "WARN", "cv2.cudacodec.createVideoReader not present")
        return state
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        rec("SKIP", "ffmpeg not on PATH - cannot generate test clips")
        return state
    any_ok = False
    for codec in ("h264", "hevc"):
        clip = tmp / ("nvdec_test_%s.mp4" % codec)
        if not gen_clip(ffmpeg, clip, codec, 1280, 720, 30):
            rec("SKIP", "could not generate %s test clip with %s" % (codec, ffmpeg))
            continue
        ok, msg, _ = nvdec_try(cv2, clip)
        any_ok |= ok
        rec("PASS" if ok else ("FAIL" if require else "WARN"), "NVDEC %s 720p" % codec.upper(), msg)
    state["available"] = any_ok
    if not any_ok:
        print("-> NVDEC decode through OpenCV is NOT available in this build. gpu_accelerator.py catches this and "
              "falls back to cv2.VideoCapture / ffmpeg, so the app still works.")
        print("   (cudacodec needs the NVIDIA Video Codec SDK headers at build time - see README_OPENCV_CUDA.md)")
    return state


# ------------------------------------------------------------------------------------------
# 6. benchmark
# ------------------------------------------------------------------------------------------

def timeit(fn, min_time=0.8, min_iter=5, max_iter=300, warmup=2):
    for _ in range(warmup):
        fn()
    ts = []
    t_end = time.perf_counter() + min_time
    while (len(ts) < min_iter or time.perf_counter() < t_end) and len(ts) < max_iter:
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(ts)


def cpu_busy_percent(sample_s=0.7):
    """System-wide CPU busy % over a short window (Windows only); None if unavailable."""
    try:
        import ctypes
        from ctypes import wintypes

        class FT(ctypes.Structure):
            _fields_ = [("lo", wintypes.DWORD), ("hi", wintypes.DWORD)]

        def sample():
            i, k, u = FT(), FT(), FT()
            ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(i), ctypes.byref(k), ctypes.byref(u))
            v = lambda t: (t.hi << 32) | t.lo
            return v(i), v(k), v(u)
        a = sample()
        time.sleep(sample_s)
        b = sample()
        idle = b[0] - a[0]
        total = (b[1] - a[1]) + (b[2] - a[2])  # kernel time includes idle
        return 100.0 * (1 - idle / total) if total else None
    except Exception:
        return None


def raise_priority():
    try:
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00000080)  # HIGH
        return True
    except Exception:
        return False


def run_bench(cv2, nvdec_ok: bool, tmp: Path, results_out: dict):
    import numpy as np
    section("6. benchmark: CPU vs CUDA for the operations gpu_accelerator.py performs")
    busy = cpu_busy_percent()
    if busy is not None:
        print("system CPU busy before benchmark: %.0f %%" % busy)
        if busy > 30:
            rec("WARN", "the machine is busy (%.0f %% CPU) - benchmark numbers are unreliable" % busy,
                "close other heavy programs and re-run --bench; GPU launch latency suffers most under CPU contention")
    raise_priority()
    print("median ms per frame (lower is better); GPU times INCLUDE host->device upload and device->host download.")
    sizes = [("4K", 3840, 2160), ("1440p", 2560, 1440), ("1080p", 1920, 1080), ("720p", 1280, 720)]
    rows = []  # (res, op, cpu_ms, gpu_ms)

    def sharp_cpu(frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var() * 100)

    def sharp_gpu_perframe(frame):  # GPUAccelerator.calculate_sharpness_gpu (CUDA branch)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gf = gray.astype(np.float32)
        g = cv2.cuda_GpuMat()
        g.upload(gf)
        out = cv2.cuda.createLaplacianFilter(cv2.CV_32F, cv2.CV_32F, ksize=3).apply(g).download()
        return float(out.var() * 100)

    def sharp_gpu_batch(frame):  # GPUFrameBatch.upload + process_sharpness_batch
        g = cv2.cuda_GpuMat()
        g.upload(frame)
        gg = cv2.cuda.cvtColor(g, cv2.COLOR_BGR2GRAY)
        gf = gg.download().astype(np.float32)
        g2 = cv2.cuda_GpuMat()
        g2.upload(gf)
        out = cv2.cuda.createLaplacianFilter(cv2.CV_32F, cv2.CV_32F, ksize=3).apply(g2).download()
        return float(out.var() * 100)

    def sharp_gpu_resident(frame):  # what a GPU-resident implementation could do (no big downloads)
        g = cv2.cuda_GpuMat()
        g.upload(frame)
        gg = cv2.cuda.cvtColor(g, cv2.COLOR_BGR2GRAY)
        gf = gg.convertTo(cv2.CV_32F)
        lp = cv2.cuda.createLaplacianFilter(cv2.CV_32F, cv2.CV_32F, ksize=3).apply(gf)
        r = cv2.cuda.meanStdDev(lp)
        r = np.asarray(r.download() if hasattr(r, "download") else r).ravel()
        return float(r[1] ** 2 * 100)

    def noise_cpu(frame):  # CPU/OpenCL branch of the app: median 3x3 + absdiff
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        med = cv2.medianBlur(gray, 3)
        return float(min(100, 1.25 * cv2.mean(cv2.absdiff(gray, med))[0] * 2))

    def noise_gpu(frame):  # CUDA branch: gaussian 3x3 + absdiff
        g = cv2.cuda_GpuMat()
        g.upload(frame)
        gg = cv2.cuda.cvtColor(g, cv2.COLOR_BGR2GRAY)
        bl = cv2.cuda.createGaussianFilter(cv2.CV_8UC1, cv2.CV_8UC1, (3, 3), 0).apply(gg)
        d = cv2.cuda.absdiff(gg, bl).download()
        return float(min(100, 1.25 * np.mean(d) * 2))

    def blur_cpu(frame):
        return cv2.GaussianBlur(frame, (5, 5), 1.5)

    def blur_gpu(frame):  # GPUAccelerator.apply_gaussian_blur CUDA branch (multi-channel -> per call filter)
        g = cv2.cuda_GpuMat()
        g.upload(frame)
        out = cv2.cuda.createGaussianFilter(cv2.CV_8UC3, cv2.CV_8UC3, (5, 5), 1.5).apply(g)
        return out.download()

    def sharp_cpu_tuned(frame):  # what a *tuned* CPU implementation looks like: float32 + meanStdDev, no .var() on 64-bit
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        lp = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
        return float(cv2.meanStdDev(lp)[1][0][0] ** 2 * 100)

    gr_state = {}

    def noise_gpu_resident(frame):  # persistent filter object, reduction on the GPU (no full-frame download)
        st = gr_state.get("filter")
        if st is None:
            st = gr_state["filter"] = cv2.cuda.createGaussianFilter(cv2.CV_8UC1, cv2.CV_8UC1, (3, 3), 0)
        g = cv2.cuda_GpuMat()
        g.upload(frame)
        gray = cv2.cuda.cvtColor(g, cv2.COLOR_BGR2GRAY)
        s = cv2.cuda.sum(cv2.cuda.absdiff(gray, st.apply(gray)))
        return float(min(100, 1.25 * (s[0] / (frame.shape[0] * frame.shape[1])) * 2))

    cpu_fns = {"sharp": sharp_cpu, "sharp_tuned": sharp_cpu_tuned, "noise": noise_cpu, "blur": blur_cpu}
    ops = [  # (label, cpu baseline key, gpu function)
        ("sharpness  app per-frame path", "sharp", sharp_gpu_perframe),
        ("sharpness  app batch path", "sharp", sharp_gpu_batch),
        ("sharpness  GPU-resident vs app CPU", "sharp", sharp_gpu_resident),
        ("sharpness  GPU-resident vs tuned CPU", "sharp_tuned", sharp_gpu_resident),
        ("noise      app path", "noise", noise_gpu),
        ("noise      GPU-resident vs app CPU", "noise", noise_gpu_resident),
        ("gaussian blur 5x5 BGR (app)", "blur", blur_gpu),
    ]
    scores = {}
    for res, w, h in sizes:
        frame = make_frame(np, cv2, w, h, seed=3)
        # pure transfer cost
        g = cv2.cuda_GpuMat()
        up = timeit(lambda: g.upload(frame))
        dn = timeit(lambda: g.download())
        rows.append((res, "(transfer) upload BGR / download BGR", None, None, "up %.2f ms, down %.2f ms" % (up, dn)))
        cpu_ms = {}
        for key, fn in cpu_fns.items():  # each CPU baseline measured once per size so GPU variants share it
            try:
                cpu_ms[key] = timeit(lambda: fn(frame))
            except Exception as e:
                cpu_ms[key] = None
                print("   cpu %s failed: %s" % (key, e))
        for name, cpu_key, gpu_fn in ops:
            try:
                gp = timeit(lambda: gpu_fn(frame))
            except Exception as e:
                gp = None
                print("   gpu %s @%s failed: %s: %s" % (name, res, type(e).__name__, str(e)[:100]))
            rows.append((res, name, cpu_ms[cpu_key], gp, ""))
        if res == "1080p":
            scores["sharp_cpu"], scores["sharp_gpu"] = sharp_cpu(frame), sharp_gpu_perframe(frame)
        del frame

    # ---------------- decode ----------------
    dec_rows = []
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        print("\ngenerating decode test clips (ffmpeg testsrc2, 60 frames each)...", flush=True)
        for codec in ("h264", "hevc"):
            for res, w, h in sizes:
                clip = tmp / ("bench_%s_%s.mp4" % (codec, res))
                if not gen_clip(ffmpeg, clip, codec, w, h, 60):
                    continue
                n = 60

                def cpu_dec(backend):
                    def run():
                        cap = cv2.VideoCapture(str(clip), backend)
                        if not cap.isOpened():
                            raise RuntimeError("open failed")
                        k = 0
                        while True:
                            ok, f = cap.read()
                            if not ok:
                                break
                            k += 1
                        cap.release()
                        return k
                    return run

                def gpu_dec():
                    rd = cv2.cudacodec.createVideoReader(str(clip))
                    k = 0
                    while True:
                        ret, gm = rd.nextFrame()
                        if not ret:
                            break
                        f = gm.download()  # as GPUVideoReader does
                        if f.ndim == 3 and f.shape[2] == 4:
                            f = cv2.cvtColor(f, cv2.COLOR_BGRA2BGR)
                        k += 1
                    return k

                cols = {}
                for nm, fn in (("CPU-MSMF", cpu_dec(cv2.CAP_MSMF)), ("CPU-FFMPEG", cpu_dec(cv2.CAP_FFMPEG)),
                               ("NVDEC", gpu_dec if nvdec_ok else None)):
                    if fn is None:
                        cols[nm] = None
                        continue
                    try:
                        fn()  # warm-up
                        t0 = time.perf_counter()
                        k = fn()
                        dt = time.perf_counter() - t0
                        cols[nm] = (dt * 1000.0 / max(k, 1), k)
                    except Exception:
                        cols[nm] = None
                dec_rows.append((codec.upper(), res, cols))
    else:
        print("\nffmpeg not on PATH: decode benchmark skipped")

    # ---------------- print ----------------
    def f(x):
        return "   n/a" if x is None else "%7.2f" % x

    print("\n%-6s %-38s %9s %9s %9s" % ("res", "operation", "CPU ms", "GPU ms", "GPU x"))
    print("-" * 78)
    for res, name, c, gp, extra in rows:
        if c is None and gp is None:
            print("%-6s %-38s %s" % (res, name, extra))
            continue
        sp = (c / gp) if (c and gp) else None
        print("%-6s %-38s %9s %9s %9s" % (res, name, f(c), f(gp), ("%.2fx" % sp) if sp else "   n/a"))
    if dec_rows:
        print("\nDecode (ms per frame incl. delivery to a host BGR numpy array):")
        print("%-6s %-6s %12s %12s %12s" % ("codec", "res", "CPU-MSMF", "CPU-FFMPEG", "NVDEC"))
        print("-" * 56)
        for codec, res, cols in dec_rows:
            def g_(k):
                return "n/a" if cols.get(k) is None else "%.2f" % cols[k][0]
            print("%-6s %-6s %12s %12s %12s" % (codec, res, g_("CPU-MSMF"), g_("CPU-FFMPEG"), g_("NVDEC")))

    # ---------------- verdict ----------------
    print("\nVERDICT")
    print("-------")
    by = {}
    for res, name, c, gp, _ in rows:
        if c and gp:
            by.setdefault(name, {})[res] = c / gp
    lines = []
    for name, d in by.items():
        lines.append("  %-38s speedup %s" % (name, ", ".join("%s %.2fx" % (r, d[r]) for r in d)))
    print("\n".join(lines))
    app_ops = [n for n in by if "(app)" in n or "app path" in n or "app per-frame" in n or "app batch" in n]
    app_sp = [v for n in app_ops for v in by[n].values()]
    ideal = by.get("sharpness  GPU-resident vs app CPU", {})
    ideal_tuned = by.get("sharpness  GPU-resident vs tuned CPU", {})
    ideal_noise = by.get("noise      GPU-resident vs app CPU", {})
    print()
    if not app_sp:
        print("Could not compute speedups.")
    else:
        best, worst = max(app_sp), min(app_sp)
        if best < 1.15:
            v = ("Plain English: with the code as written, CUDA OpenCV gives NO measurable benefit here - the GPU path is "
                 "%s than the CPU path for every frame size (%.2fx to %.2fx). The per-frame cost is dominated by moving "
                 "frames over PCIe and by NumPy work on the CPU, not by the filters.") % (
                     "slower" if best < 1 else "no faster", worst, best)
        elif worst < 1.0:
            v = ("Plain English: mixed. CUDA helps on some operations/sizes (best %.2fx) and hurts on others (worst %.2fx). "
                 "It is not a clear win for the app as written.") % (best, worst)
        else:
            v = ("Plain English: CUDA OpenCV is faster for the app's operations (%.2fx to %.2fx per frame, transfers included)."
                 % (worst, best))
        print(v)
        if ideal:
            print("A GPU-resident sharpness implementation (upload once, filter, reduce on the GPU, download 2 numbers) "
                  "reaches %s versus the app's CPU code, but only %s versus a tuned float32 CPU implementation."
                  % (", ".join("%.1fx at %s" % (x, r) for r, x in ideal.items()),
                     ", ".join("%.1fx at %s" % (x, r) for r, x in ideal_tuned.items()) or "n/a"))
        if ideal_noise:
            print("GPU-resident noise (persistent buffers, GPU sum): %s versus the app's CPU code." %
                  ", ".join("%.1fx at %s" % (x, r) for r, x in ideal_noise.items()))
        if ideal:
            print("=> any real gain from CUDA requires changing gpu_accelerator.py to keep data on the GPU.")
        if "sharp_cpu" in scores:
            print("Also note: the app's GPU sharpness (ksize=3) and CPU sharpness (ksize=1) give different scores for the same "
                  "frame (%.1f vs %.1f), so mixing backends changes results." % (scores["sharp_gpu"], scores["sharp_cpu"]))
        if dec_rows:
            nv = [c for _, _, c in dec_rows if c.get("NVDEC") and (c.get("CPU-FFMPEG") or c.get("CPU-MSMF"))]
            if nv:
                rr = []
                for c in nv:
                    cpu_best = min(x[0] for x in (c.get("CPU-FFMPEG"), c.get("CPU-MSMF")) if x)
                    rr.append(cpu_best / c["NVDEC"][0])
                print("NVDEC decode vs best CPU decoder: %.2fx to %.2fx." % (min(rr), max(rr)))
            elif not nvdec_ok:
                print("NVDEC through OpenCV is unavailable in this build, so decode stays on CPU/ffmpeg (the app's fallback).")
    results_out["bench_rows"] = [dict(res=r, op=n, cpu_ms=c, gpu_ms=g) for r, n, c, g, _ in rows]
    results_out["decode_rows"] = [dict(codec=c, res=r, **{k: (v[0] if v else None) for k, v in cols.items()}) for c, r, cols in dec_rows]


# ------------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="Verify a CUDA-enabled OpenCV (cv2) install.")
    ap.add_argument("--bench", action="store_true", help="run the CPU-vs-GPU micro-benchmark and print a verdict")
    ap.add_argument("--require-nvdec", action="store_true", help="treat missing NVDEC (cudacodec) as a failure")
    ap.add_argument("--skip-nvdec", action="store_true", help="skip clip generation and NVDEC tests")
    ap.add_argument("--allow-pip-opencv", action="store_true", help="downgrade the conflicting-pip-package check to a warning")
    ap.add_argument("--json", metavar="FILE", help="write results as JSON")
    args = ap.parse_args()

    print("verify_opencv_cuda.py - %s" % time.strftime("%Y-%m-%d %H:%M:%S"))
    check_distributions()
    cv2 = import_cv2()
    if cv2 is None:
        return summary(args, 2)
    dev_ok = check_device(cv2)
    out = {}
    nv_state = {"available": False}
    if dev_ok:
        check_functional(cv2)
        with tempfile.TemporaryDirectory(prefix="ocvcuda_") as td:
            td = Path(td)
            if not args.skip_nvdec:
                nv_state = check_nvdec(cv2, args.require_nvdec, td)
            if args.bench:
                try:
                    run_bench(cv2, nv_state["available"], td, out)
                except Exception:
                    traceback.print_exc()
                    rec("FAIL", "benchmark crashed")
    elif args.bench:
        print("benchmark skipped: no usable CUDA device")
    return summary(args, 1, out)


def summary(args, fail_code: int, extra=None) -> int:
    section("SUMMARY")
    fails = [r for r in RESULTS if r[0] == "FAIL"]
    if args.allow_pip_opencv:
        fails = [r for r in fails if "CONFLICTING" not in r[1]]
    warns = [r for r in RESULTS if r[0] == "WARN"]
    for s, n, d in fails:
        print("[FAIL] %s%s" % (n, (" - " + d) if d else ""))
    for s, n, d in warns:
        print("[WARN] %s%s" % (n, (" - " + d) if d else ""))
    if args.json:
        Path(args.json).write_text(json.dumps({"results": RESULTS, "extra": extra or {}}, indent=2, default=str))
    if fails:
        print("\nRESULT: FAILED (%d failure(s), %d warning(s))" % (len(fails), len(warns)))
        return fail_code
    print("\nRESULT: OK (%d warning(s))" % len(warns))
    return 0


if __name__ == "__main__":
    sys.exit(main())
