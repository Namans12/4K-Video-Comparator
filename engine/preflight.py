#!/usr/bin/env python3
"""
Preflight checks for video comparison environment.
"""

from __future__ import annotations

import runtime_bootstrap  # noqa: F401  (MUST be first: loads torch before numpy/cv2/scipy)
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List
import importlib
import os
import subprocess
from bounded_subprocess import run_bounded
from ffmpeg_locator import find_ffmpeg, find_ffprobe, probe_ffmpeg_capabilities


@dataclass
class PreflightReport:
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    infos: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0


def _run(cmd: List[str], timeout: int = 6) -> subprocess.CompletedProcess:
    return run_bounded(cmd, capture_output=True, text=True, timeout=timeout)


def check_runtime_environment(report: PreflightReport, enable_gpu: bool = True) -> None:
    """Add runtime (torch / OpenCV / GPU) findings to ``report``.

    Everything here is a warning or info: a degraded runtime still works (CPU
    fallbacks), so it never adds hard errors. Never raises.
    """
    try:
        rt = runtime_bootstrap.get_runtime_report(probe_imports=False)
    except Exception as exc:  # pragma: no cover - get_runtime_report is guarded already
        report.warnings.append(f"Runtime diagnostics failed: {type(exc).__name__}: {exc}")
        return

    torch_info = rt.get("torch") or {}
    if torch_info.get("loaded"):
        cuda = "CUDA" if torch_info.get("cuda_available") else "CPU only"
        report.infos.append(f"torch {torch_info.get('version')} loaded ({cuda}).")
    elif not torch_info.get("installed"):
        report.infos.append("torch not installed: neural IQA / MS-SSIM disabled (optional).")

    cv_info = rt.get("opencv") or {}
    if cv_info.get("available"):
        report.infos.append(
            f"OpenCV {cv_info.get('version')} ({cv_info.get('cuda_device_count', 0)} CUDA device(s))."
        )

    for msg in runtime_bootstrap.collect_degradation_warnings(rt):
        # The CPU-only OpenCV warning only matters when GPU use was requested.
        if not enable_gpu and "OpenCV is CPU-only" in msg:
            continue
        report.warnings.append(msg)


def run_preflight(config: Any) -> PreflightReport:
    report = PreflightReport()

    enable_gpu = bool(getattr(config, "enable_gpu", True))
    ffmpeg = find_ffmpeg(prefer_cuda=enable_gpu, prefer_libvmaf=False)
    ffprobe = find_ffprobe(ffmpeg)

    if not ffmpeg:
        report.errors.append("ffmpeg not found in PATH.")
    else:
        report.infos.append(f"ffmpeg detected: {ffmpeg}")
        caps = probe_ffmpeg_capabilities(ffmpeg)
        if caps.get("libvmaf", False):
            report.infos.append("libvmaf support detected in ffmpeg.")
        else:
            report.warnings.append("ffmpeg found, but libvmaf filter not detected.")
        if enable_gpu:
            if caps.get("cuda", False):
                report.infos.append("CUDA hwaccel available in ffmpeg.")
            else:
                report.warnings.append("GPU enabled, but CUDA hwaccel not detected. CPU fallback will be used.")

    if not ffprobe:
        report.errors.append("ffprobe not found in PATH.")
    else:
        report.infos.append(f"ffprobe detected: {ffprobe}")

    required_modules = ["cv2", "numpy", "PIL", "enhanced_comparator"]
    for module in required_modules:
        try:
            importlib.import_module(module)
        except Exception as exc:
            report.errors.append(f"Python module check failed for '{module}': {exc}")

    for output_attr in ["output_json", "output_text", "output_html"]:
        output_path = getattr(config, output_attr, "")
        if not output_path:
            continue
        out_dir = Path(output_path).parent
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            if not os.access(str(out_dir), os.W_OK):
                report.errors.append(f"Output directory not writable: {out_dir}")
        except Exception as exc:
            report.errors.append(f"Cannot use output directory '{out_dir}': {exc}")

    check_runtime_environment(report, enable_gpu=enable_gpu)

    return report
