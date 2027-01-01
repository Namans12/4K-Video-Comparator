"""Runtime bootstrap: import this module FIRST in every entry point.

Why this exists
---------------
On Windows, ``import numpy; import torch`` (or ``import cv2; import torch``,
``import scipy.ndimage; import torch``) can fail with::

    OSError: [WinError 127] ... torch\\lib\\shm.dll

Both numpy (conda-forge / MKL builds) and torch ship their own
``libiomp5md.dll`` (and cuDNN DLLs). Whichever copy is loaded first wins, and
torch only works when it is the one that loads first. Importing torch BEFORE
numpy/cv2/scipy avoids the clash, so this module does exactly that, once, as a
side effect of being imported.

Guarantees
----------
* Importing this module is cheap (apart from the torch import itself), never
  raises, and is idempotent.
* It never imports numpy, cv2 or scipy itself.
* Everything expensive/diagnostic (``get_runtime_report``) is lazy and only runs
  when called.

Public API
----------
``bootstrap()``                 idempotent; already called at import time
``get_runtime_report()``        dict describing python/torch/cv2/numpy/cupy/optional libs
``format_runtime_report(r)``    human readable table
``collect_degradation_warnings(report)`` list of warning strings
``warn_if_degraded(logger)``    log those warnings
"""

from __future__ import annotations

import os
import shutil
import sys
from typing import Any, Dict, List, Optional

__all__ = [
    "bootstrap",
    "get_runtime_report",
    "format_runtime_report",
    "collect_degradation_warnings",
    "warn_if_degraded",
    "torch_preload_status",
    "DLL_DIRS_ENV_VAR",
]

DLL_DIRS_ENV_VAR = "VIDEO_COMPARATOR_DLL_DIRS"

# Keep os.add_dll_directory handles alive for the life of the process; the
# directory is removed from the search path when the handle is garbage collected.
_DLL_DIR_HANDLES: List[Any] = []
_DLL_DIRS_ADDED: List[str] = []

_STATE: Dict[str, Any] = {
    "done": False,
    "torch_loaded": False,
    "torch_error": None,        # "ExcType: message" when the import raised
    "torch_error_type": None,
    "late": [],                 # numpy/cv2/scipy were already imported before us
}

_TORCH_HINT = (
    "torch failed to load, most likely because of a DLL clash: conda's numpy (MKL) "
    "and torch each ship their own libiomp5md.dll / cuDNN DLLs and the first one "
    "loaded wins. This app imports torch first (runtime_bootstrap) to avoid it; if "
    "it still fails, another module imported numpy/cv2 before runtime_bootstrap, or "
    "the environment mixes conda and pip builds. The robust fix is a pip-only "
    "environment (python -m venv + pip install -r requirements.txt) - see README."
)

_OPENCV_CUDA_README = "README section 'OpenCV CUDA build'"

# module name -> candidate distribution names (for version lookup without importing)
_OPTIONAL_MODULES = [
    ("pyiqa", ("pyiqa",)),
    ("clip", ("clip", "openai-clip")),
    ("open_clip", ("open_clip_torch", "open-clip-torch")),
    ("pytorch_msssim", ("pytorch-msssim", "pytorch_msssim")),
    ("imagehash", ("ImageHash", "imagehash")),
    ("pymediainfo", ("pymediainfo",)),
    ("skimage", ("scikit-image",)),
    ("scipy", ("scipy",)),
    ("PIL", ("Pillow", "pillow")),
]


# ---------------------------------------------------------------------------
# Bootstrap (runs at import)
# ---------------------------------------------------------------------------
def _register_dll_dirs() -> None:
    """Register extra DLL search directories (Windows only)."""
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return

    candidates: List[str] = []

    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        cuda_bin = os.path.join(cuda_path, "bin")
        candidates.append(cuda_bin)
        candidates.append(os.path.join(cuda_bin, "x64"))  # CUDA 13 layout

    try:
        import glob

        pf = os.environ.get("ProgramFiles", r"C:\Program Files")
        for cudnn_bin in sorted(glob.glob(os.path.join(pf, "NVIDIA", "CUDNN", "*", "bin"))):
            candidates.append(cudnn_bin)
            candidates.extend(sorted(glob.glob(os.path.join(cudnn_bin, "12.*"))))
            candidates.extend(sorted(glob.glob(os.path.join(cudnn_bin, "13.*"))))
    except Exception:
        pass

    extra = os.environ.get(DLL_DIRS_ENV_VAR, "")
    for part in extra.split(os.pathsep):
        part = part.strip().strip('"')
        if part:
            candidates.append(part)

    for d in candidates:
        try:
            if not os.path.isdir(d):
                continue
            norm = os.path.normcase(os.path.abspath(d))
            if any(os.path.normcase(x) == norm for x in _DLL_DIRS_ADDED):
                continue
            _DLL_DIR_HANDLES.append(os.add_dll_directory(os.path.abspath(d)))
            _DLL_DIRS_ADDED.append(os.path.abspath(d))
        except Exception:
            continue


def _preload_torch() -> None:
    """Import torch before numpy/cv2/scipy; record the outcome, never raise."""
    for name in ("numpy", "cv2", "scipy"):
        if name in sys.modules:
            _STATE["late"].append(name)

    if "torch" in sys.modules:
        _STATE["torch_loaded"] = True
        return
    try:
        import torch  # noqa: F401

        _STATE["torch_loaded"] = True
        _STATE["torch_error"] = None
        _STATE["torch_error_type"] = None
    except BaseException as exc:  # noqa: BLE001 - must never propagate (incl. SystemExit from C ext)
        if isinstance(exc, KeyboardInterrupt):
            raise
        _STATE["torch_loaded"] = False
        _STATE["torch_error_type"] = type(exc).__name__
        _STATE["torch_error"] = f"{type(exc).__name__}: {exc}"


def bootstrap() -> None:
    """Idempotent: preload torch, then register extra DLL directories."""
    if _STATE["done"]:
        return
    _STATE["done"] = True
    try:
        # Avoid hard abort if two OpenMP runtimes still end up in one process.
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    except Exception:
        pass
    try:
        _preload_torch()
    except Exception as exc:  # pragma: no cover - defensive
        _STATE["torch_error"] = f"{type(exc).__name__}: {exc}"
    try:
        # After torch: pip torch wheels bundle their own CUDA/cuDNN and must win.
        # These dirs are for later loads (cupy, a CUDA-enabled cv2 build).
        _register_dll_dirs()
    except Exception:
        pass


def torch_preload_status() -> Dict[str, Any]:
    """Cheap snapshot of the preload outcome (no heavy probing)."""
    return {
        "loaded": bool(_STATE["torch_loaded"]),
        "error": _STATE["torch_error"],
        "late_imports": list(_STATE["late"]),
        "dll_dirs": list(_DLL_DIRS_ADDED),
    }


bootstrap()


# ---------------------------------------------------------------------------
# Lazy runtime report
# ---------------------------------------------------------------------------
def _import_module(name: str):
    """Import helper used by all probes (monkeypatchable in tests)."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # e.g. clip's pkg_resources deprecation noise
        __import__(name)
    return sys.modules[name]


def _find_spec(name: str) -> bool:
    try:
        import importlib.util

        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def _dist_version(candidates) -> Optional[str]:
    try:
        from importlib import metadata

        for cand in candidates:
            try:
                return metadata.version(cand)
            except Exception:
                continue
    except Exception:
        pass
    return None


def _probe_torch() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "installed": False, "loaded": False, "version": None,
        "cuda_available": False, "cuda_version": None, "device_name": None,
        "vram_mb": None, "error": None, "hint": None,
    }
    try:
        loaded = bool(_STATE["torch_loaded"]) or "torch" in sys.modules
        info["loaded"] = loaded
        info["installed"] = loaded or _find_spec("torch")
        if not loaded:
            info["error"] = _STATE["torch_error"]
            if info["installed"]:
                if not info["error"]:
                    info["error"] = "torch is installed but was not loaded"
                info["hint"] = _TORCH_HINT
            return info
        torch = sys.modules["torch"]
        info["version"] = getattr(torch, "__version__", None)
        try:
            info["cuda_version"] = getattr(getattr(torch, "version", None), "cuda", None)
        except Exception:
            pass
        try:
            info["cuda_available"] = bool(torch.cuda.is_available())
        except Exception as exc:
            info["error"] = f"torch.cuda.is_available() failed: {exc}"
        if info["cuda_available"]:
            try:
                info["device_name"] = torch.cuda.get_device_name(0)
                props = torch.cuda.get_device_properties(0)
                info["vram_mb"] = int(props.total_memory // (1024 * 1024))
            except Exception:
                pass
    except Exception as exc:
        info["error"] = info["error"] or f"{type(exc).__name__}: {exc}"
    return info


def _probe_opencv() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "available": False, "version": None, "file": None,
        "has_cuda_module": False, "cuda_device_count": 0, "cuda_build": None,
        "cudacodec_reader": False, "opencl": None, "error": None,
    }
    try:
        cv2 = _import_module("cv2")
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
        return info
    info["available"] = True
    info["version"] = getattr(cv2, "__version__", None)
    info["file"] = getattr(cv2, "__file__", None)
    try:
        info["has_cuda_module"] = hasattr(cv2, "cuda")
    except Exception:
        pass
    try:
        if info["has_cuda_module"]:
            info["cuda_device_count"] = int(cv2.cuda.getCudaEnabledDeviceCount())
    except Exception:
        info["cuda_device_count"] = 0
    try:
        info["cudacodec_reader"] = bool(
            hasattr(cv2, "cudacodec") and hasattr(cv2.cudacodec, "createVideoReader")
        )
    except Exception:
        pass
    try:
        for line in cv2.getBuildInformation().splitlines():
            if line.strip().startswith("NVIDIA CUDA:"):
                info["cuda_build"] = line.split(":", 1)[1].strip().upper().startswith("YES")
                break
    except Exception:
        pass
    try:
        info["opencl"] = bool(cv2.ocl.haveOpenCL())
    except Exception:
        pass
    return info


def _probe_numpy() -> Dict[str, Any]:
    try:
        np = _import_module("numpy")
        return {"available": True, "version": getattr(np, "__version__", None), "error": None}
    except Exception as exc:
        return {"available": False, "version": None, "error": f"{type(exc).__name__}: {exc}"}


def _probe_cupy(probe_imports: bool) -> Dict[str, Any]:
    info: Dict[str, Any] = {"available": False, "version": None, "device_count": None, "error": None}
    try:
        if not probe_imports:
            info["available"] = _find_spec("cupy")
            info["version"] = _dist_version(
                ("cupy", "cupy-cuda12x", "cupy-cuda11x", "cupy-cuda13x")
            )
            return info
        cupy = _import_module("cupy")
        info["available"] = True
        info["version"] = getattr(cupy, "__version__", None)
        try:
            info["device_count"] = int(cupy.cuda.runtime.getDeviceCount())
        except Exception as exc:
            info["device_count"] = 0
            info["error"] = f"device query failed: {exc}"
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def _probe_optional(probe_imports: bool) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for mod, dists in _OPTIONAL_MODULES:
        entry: Dict[str, Any] = {"available": False, "version": None, "error": None}
        try:
            if probe_imports:
                m = _import_module(mod)
                entry["available"] = True
                entry["version"] = getattr(m, "__version__", None) or _dist_version(dists)
            else:
                entry["available"] = _find_spec(mod)
                if entry["available"]:
                    entry["version"] = _dist_version(dists)
        except Exception as exc:
            entry["available"] = False
            entry["error"] = f"{type(exc).__name__}: {exc}"
        out[mod] = entry
    return out


def _probe_opencv_dists(cv2_file: Optional[str]) -> List[Dict[str, Any]]:
    dists: List[Dict[str, Any]] = []
    try:
        from importlib import metadata
        from pathlib import Path

        seen = set()
        for d in metadata.distributions():
            try:
                name = (d.metadata["Name"] or "").strip()
            except Exception:
                continue
            if not name.lower().startswith("opencv"):
                continue
            key = (name.lower(), d.version)
            if key in seen:
                continue
            seen.add(key)
            try:
                installer = (d.read_text("INSTALLER") or "").strip() or None
            except Exception:
                installer = None
            owns_cv2 = None
            if cv2_file:
                try:
                    Path(cv2_file).resolve().relative_to(Path(str(d.locate_file(""))).resolve())
                    owns_cv2 = True
                except Exception:
                    owns_cv2 = False
            dists.append({"name": name, "version": d.version, "installer": installer,
                          "cv2_inside_location": owns_cv2})
    except Exception:
        pass
    return dists


def _probe_nvidia(torch_info: Dict[str, Any], query: bool) -> Dict[str, Any]:
    info: Dict[str, Any] = {"detected": False, "via": None, "name": None, "memory_mb": None}
    try:
        if torch_info.get("cuda_available"):
            info.update(detected=True, via="torch.cuda", name=torch_info.get("device_name"),
                        memory_mb=torch_info.get("vram_mb"))
            return info
        smi = shutil.which("nvidia-smi")
        if smi:
            info.update(detected=True, via="nvidia-smi")
            if query:
                try:
                    import subprocess

                    proc = subprocess.run(
                        [smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                        capture_output=True, text=True, timeout=5,
                    )
                    line = (proc.stdout or "").strip().splitlines()[0] if proc.returncode == 0 else ""
                    if line:
                        parts = [p.strip() for p in line.split(",")]
                        info["name"] = parts[0]
                        if len(parts) > 1 and parts[1].isdigit():
                            info["memory_mb"] = int(parts[1])
                except Exception:
                    pass
    except Exception:
        pass
    return info


def get_runtime_report(probe_imports: bool = True) -> Dict[str, Any]:
    """Collect a runtime/diagnostic report. Lazy, every probe guarded, never raises.

    ``probe_imports=False`` avoids importing heavy optional packages (pyiqa, clip,
    cupy...) and only checks that they are installed; cv2/numpy/torch state is
    always reported.
    """
    report: Dict[str, Any] = {}
    try:
        report["python"] = {
            "version": sys.version.splitlines()[0],
            "executable": sys.executable,
            "platform": sys.platform,
        }
    except Exception:
        report["python"] = {"version": None, "executable": None, "platform": None}

    report["bootstrap"] = torch_preload_status()
    report["torch"] = _probe_torch()
    report["numpy"] = _probe_numpy()
    report["opencv"] = _probe_opencv()
    report["cupy"] = _probe_cupy(probe_imports)
    report["optional_modules"] = _probe_optional(probe_imports)
    report["opencv_dists"] = _probe_opencv_dists(report["opencv"].get("file"))
    report["nvidia_gpu"] = _probe_nvidia(report["torch"], query=probe_imports)
    return report


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------
OK, WARN, BAD = "\u2705", "\u26a0\ufe0f", "\u274c"


def _row(mark: str, label: str, value: Any, width: int = 24) -> str:
    return f"  {mark}  {label:<{width}} {value}"


def format_runtime_report(report: Dict[str, Any]) -> str:
    """Render ``get_runtime_report()`` output as an aligned text table."""
    lines: List[str] = []
    g = lambda d, k, default=None: (d or {}).get(k, default)  # noqa: E731

    def section(title: str) -> None:
        if lines:
            lines.append("")
        lines.append(title)
        lines.append("-" * len(title))

    py = report.get("python") or {}
    section("Python")
    lines.append(_row(OK, "version", g(py, "version")))
    lines.append(_row(OK, "executable", g(py, "executable")))

    t = report.get("torch") or {}
    section("PyTorch")
    if t.get("loaded"):
        lines.append(_row(OK, "torch", t.get("version")))
        if t.get("cuda_available"):
            lines.append(_row(OK, "CUDA available",
                              f"yes ({t.get('device_name')}, {t.get('vram_mb')} MB, CUDA {t.get('cuda_version')})"))
        else:
            lines.append(_row(WARN, "CUDA available", "no (torch will run on CPU)"))
    elif t.get("installed"):
        lines.append(_row(BAD, "torch", "installed but FAILED to load"))
        lines.append(_row(BAD, "error", t.get("error")))
        if t.get("hint"):
            lines.append(_row(WARN, "hint", t.get("hint")))
    else:
        lines.append(_row(WARN, "torch", "not installed (neural IQA / MS-SSIM disabled)"))

    n = report.get("numpy") or {}
    section("NumPy")
    if n.get("available"):
        lines.append(_row(OK, "numpy", n.get("version")))
    else:
        lines.append(_row(BAD, "numpy", n.get("error") or "missing"))

    c = report.get("opencv") or {}
    section("OpenCV")
    if c.get("available"):
        lines.append(_row(OK, "cv2", c.get("version")))
        lines.append(_row(OK, "cv2 file", c.get("file")))
        has_cuda = c.get("cuda_device_count", 0) > 0
        lines.append(_row(OK if has_cuda else WARN, "CUDA devices (cv2)",
                          f"{c.get('cuda_device_count', 0)}"
                          + ("" if has_cuda else "  (CPU-only OpenCV build)")))
        lines.append(_row(OK if c.get("has_cuda_module") else WARN, "cv2.cuda module",
                          "present" if c.get("has_cuda_module") else "missing"))
        lines.append(_row(OK if c.get("cudacodec_reader") else WARN, "cudacodec reader (NVDEC)",
                          "available" if c.get("cudacodec_reader") else "unavailable"))
        if c.get("opencl") is not None:
            lines.append(_row(OK if c.get("opencl") else WARN, "OpenCL",
                              "available" if c.get("opencl") else "unavailable"))
    else:
        lines.append(_row(BAD, "cv2", c.get("error") or "missing"))
    dists = report.get("opencv_dists") or []
    if dists:
        mark = OK if len(dists) == 1 else WARN
        desc = ", ".join(f"{d['name']} {d['version']} [{d.get('installer') or '?'}]" for d in dists)
        lines.append(_row(mark, "opencv dists", desc))

    cp = report.get("cupy") or {}
    section("CuPy")
    if cp.get("available"):
        dc = cp.get("device_count")
        lines.append(_row(OK if (dc is None or dc > 0) else WARN, "cupy",
                          f"{cp.get('version')}" + ("" if dc is None else f"  ({dc} CUDA device(s))")))
    else:
        lines.append(_row(WARN, "cupy", cp.get("error") or "not installed (optional)"))

    section("Optional modules")
    for name, entry in (report.get("optional_modules") or {}).items():
        if entry.get("available"):
            lines.append(_row(OK, name, entry.get("version") or "installed"))
        else:
            lines.append(_row(WARN, name, entry.get("error") or "not installed"))

    gpu = report.get("nvidia_gpu") or {}
    section("GPU")
    if gpu.get("detected"):
        lines.append(_row(OK, "NVIDIA GPU",
                          f"{gpu.get('name') or 'detected'}"
                          + (f" ({gpu.get('memory_mb')} MB)" if gpu.get("memory_mb") else "")
                          + f" via {gpu.get('via')}"))
    else:
        lines.append(_row(WARN, "NVIDIA GPU", "not detected"))

    warnings = collect_degradation_warnings(report)
    if warnings:
        section("Warnings")
        for w in warnings:
            lines.append(_row(WARN, "", w, width=0))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Degradation warnings
# ---------------------------------------------------------------------------
def collect_degradation_warnings(report: Optional[Dict[str, Any]] = None) -> List[str]:
    """Return human readable warnings for degraded-but-working configurations."""
    msgs: List[str] = []
    try:
        if report is None:
            report = get_runtime_report(probe_imports=False)
        torch_info = report.get("torch") or {}
        cv = report.get("opencv") or {}
        gpu = report.get("nvidia_gpu") or {}

        if torch_info.get("installed") and not torch_info.get("loaded"):
            msgs.append(
                "PyTorch is installed but failed to load ("
                f"{torch_info.get('error')}). Neural IQA (NIMA/CLIP-IQA), MS-SSIM and the "
                "torch GPU path are disabled. " + (torch_info.get("hint") or _TORCH_HINT)
            )

        late = (report.get("bootstrap") or {}).get("late_imports") or []
        if late and not torch_info.get("loaded") and torch_info.get("installed"):
            msgs.append(
                "runtime_bootstrap was imported after " + ", ".join(late)
                + "; import runtime_bootstrap before numpy/cv2/scipy so torch loads first."
            )

        if gpu.get("detected") and cv.get("available") and cv.get("cuda_device_count", 0) == 0:
            msgs.append(
                f"An NVIDIA GPU was detected ({gpu.get('name') or gpu.get('via')}) but OpenCV is "
                f"CPU-only (cv2 {cv.get('version')} from {cv.get('file')}, CUDA device count 0). "
                "GPU frame operations will use the CPU (or OpenCL). "
                f"See {_OPENCV_CUDA_README} to install a CUDA-enabled OpenCV."
            )

        dists = report.get("opencv_dists") or []
        if len(dists) > 1:
            names = ", ".join(f"{d['name']} {d['version']} [{d.get('installer') or '?'}]" for d in dists)
            msgs.append(
                f"Multiple OpenCV distributions are installed ({names}); they share the 'cv2' "
                "package and overwrite each other's files. Keep exactly one."
            )
        elif dists:
            d = dists[0]
            if (d.get("installer") == "pip" and d.get("cv2_inside_location") is False
                    and cv.get("available")):
                msgs.append(
                    f"pip package {d['name']} {d['version']} is installed, but cv2 is loaded from "
                    f"{cv.get('file')} (a non-pip build), so the pip package is shadowed. "
                    "Uninstall the pip opencv package or fix sys.path/PYTHONPATH."
                )
    except Exception as exc:  # pragma: no cover - defensive
        msgs.append(f"Runtime diagnostics failed: {type(exc).__name__}: {exc}")
    return msgs


def warn_if_degraded(logger=None, report: Optional[Dict[str, Any]] = None) -> List[str]:
    """Log a WARNING for each degraded condition; returns the messages."""
    import logging

    log = logger or logging.getLogger(__name__)
    msgs = collect_degradation_warnings(report)
    for m in msgs:
        try:
            log.warning(m)
        except Exception:
            pass
    return msgs
