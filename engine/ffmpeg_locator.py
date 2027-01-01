#!/usr/bin/env python3
"""
FFmpeg/ffprobe discovery helpers.

Selects the best available FFmpeg build instead of blindly using PATH order.
This avoids picking stripped Conda builds when full-featured system builds exist.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional
import logging
import os
import re
import shutil
import subprocess
from bounded_subprocess import run_bounded


# Folder of the program itself: the single-file installer puts its private ffmpeg in <app>\ffmpeg\bin, so the
# tool is found even when the program is started without the launcher that adds it to PATH.
_APP_DIR = os.path.dirname(os.path.abspath(__file__))


def _app_local_tool(tool_name: str) -> str:
    ext = ".exe" if os.name == "nt" else ""
    return os.path.join(_APP_DIR, "ffmpeg", "bin", f"{tool_name}{ext}")


# The packaged app sets this to its own tools folder (<release>\\tools). Then only that folder and PATH are searched.
TOOLS_DIR_VARIABLE = "VIDEOSUITE_TOOLS_DIR"
_logged_tools = set()


def packaged_run() -> bool:
    """True inside the packaged app: another ffmpeg that happens to be on this PC must not be picked."""
    return bool(os.environ.get(TOOLS_DIR_VARIABLE)) or os.environ.get("VIDEOSUITE_OFFLINE") == "1"


def _packaged_candidates(tool_name: str) -> List[str]:
    """The packaged app's own copy first, then PATH."""
    file_name = f"{tool_name}.exe" if os.name == "nt" else tool_name
    root = os.environ.get(TOOLS_DIR_VARIABLE)
    places = [os.path.join(root, *sub, file_name) for sub in (("ffmpeg", "bin"), (), ("bin",), (tool_name,))] if root else []
    found = [p for p in places if os.path.isfile(p)]
    in_path = shutil.which(tool_name)
    return found + ([in_path] if in_path else [])


def _log_choice(tool_name: str, path: Optional[str]) -> Optional[str]:
    """Write the chosen tool to the log, once for each tool and place."""
    if path and (tool_name, path) not in _logged_tools:
        _logged_tools.add((tool_name, path))
        logging.getLogger(__name__).info("Using %s from %s", tool_name, path)
    return path


def find_tool(tool_name: str) -> Optional[str]:
    """The path of ffmpeg, ffprobe, dovi_tool or mediainfo for code that runs it by name, or None.

    In the packaged app: its own tools folder, then PATH. Otherwise PATH, as before.
    """
    found = _packaged_candidates(tool_name) if packaged_run() else [shutil.which(tool_name)]
    return _log_choice(tool_name, found[0] if found else None)


PREFERRED_FFMPEG_PATHS = [
    r"C:\ffmpeg-master-latest-win64-gpl-shared\bin\ffmpeg.exe",
    r"C:\ffmpeg\bin\ffmpeg.exe",
    r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
    r"C:\Program Files (x86)\ffmpeg\bin\ffmpeg.exe",
]

PREFERRED_FFPROBE_PATHS = [
    r"C:\ffmpeg-master-latest-win64-gpl-shared\bin\ffprobe.exe",
    r"C:\ffmpeg\bin\ffprobe.exe",
    r"C:\Program Files\ffmpeg\bin\ffprobe.exe",
    r"C:\Program Files (x86)\ffmpeg\bin\ffprobe.exe",
]


def _dedupe_preserve_order(paths: List[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for p in paths:
        if not p:
            continue
        key = str(Path(p)).lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(p)
    return out


def _collect_tool_candidates(tool_name: str, preferred_paths: List[str]) -> List[str]:
    if packaged_run():
        return _dedupe_preserve_order(_packaged_candidates(tool_name))
    candidates: List[str] = []
    for p in preferred_paths:
        if os.path.exists(p):
            candidates.append(p)

    app_local = _app_local_tool(tool_name)
    if os.path.exists(app_local):
        candidates.append(app_local)

    in_path = shutil.which(tool_name)
    if in_path and os.path.exists(in_path):
        candidates.append(in_path)

    # If running inside conda, include env-local tool as a lower-priority fallback.
    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix:
        ext = ".exe" if os.name == "nt" else ""
        env_tool = os.path.join(conda_prefix, "Library", "bin", f"{tool_name}{ext}")
        if os.path.exists(env_tool):
            candidates.append(env_tool)

    return _dedupe_preserve_order(candidates)


@lru_cache(maxsize=32)
def probe_ffmpeg_capabilities(ffmpeg_path: str) -> Dict[str, bool]:
    """Probe FFmpeg capabilities used by this project."""
    caps = {"available": False, "libvmaf": False, "cuda": False}
    if not ffmpeg_path or not os.path.exists(ffmpeg_path):
        return caps

    caps["available"] = True
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        filters = run_bounded(
            [ffmpeg_path, "-hide_banner", "-filters"],
            capture_output=True,
            text=True,
            timeout=6,
            creationflags=creationflags,
        )
        filt_text = (filters.stdout or "").lower()
        caps["libvmaf"] = bool(re.search(r"\blibvmaf\b", filt_text))
    except Exception:
        pass

    try:
        hw = run_bounded(
            [ffmpeg_path, "-hide_banner", "-hwaccels"],
            capture_output=True,
            text=True,
            timeout=6,
            creationflags=creationflags,
        )
        hw_lines = [ln.strip().lower() for ln in (hw.stdout or "").splitlines()]
        caps["cuda"] = "cuda" in hw_lines
    except Exception:
        pass

    return caps


def _ffmpeg_base_score(path: str, caps: Dict[str, bool]) -> int:
    score = 0
    lower_path = path.lower()
    if caps.get("libvmaf"):
        score += 4
    if caps.get("cuda"):
        score += 3
    if (lower_path.startswith(r"c:\ffmpeg") or "ffmpeg-master-latest-win64-gpl-shared" in lower_path
            or lower_path.startswith(os.path.join(_APP_DIR, "ffmpeg").lower())):
        score += 2
    # Prefer non-conda FFmpeg if feature scores tie.
    if "\\envs\\" in lower_path and "\\library\\bin\\ffmpeg" in lower_path:
        score -= 1
    return score


def find_ffmpeg(
    prefer_cuda: bool = False,
    prefer_libvmaf: bool = False
) -> Optional[str]:
    """
    Pick the best available FFmpeg binary for this workload.

    If strict preferences cannot be met, returns best fallback instead of None.
    """
    candidates = _collect_tool_candidates("ffmpeg", PREFERRED_FFMPEG_PATHS)
    if not candidates:
        return None
    if packaged_run():                                 # its own copy, whatever else this PC has
        return _log_choice("ffmpeg", candidates[0])

    best_path = candidates[0]
    best_score = -10**9
    for path in candidates:
        caps = probe_ffmpeg_capabilities(path)
        score = _ffmpeg_base_score(path, caps)
        if prefer_libvmaf and not caps.get("libvmaf", False):
            score -= 100
        if prefer_cuda and not caps.get("cuda", False):
            score -= 100
        if score > best_score:
            best_score = score
            best_path = path

    return _log_choice("ffmpeg", best_path)


def find_ffprobe(ffmpeg_path: Optional[str] = None) -> Optional[str]:
    """Find ffprobe, preferring the ffprobe next to the selected ffmpeg."""
    candidates: List[str] = []
    if ffmpeg_path:
        ffmpeg_dir = Path(ffmpeg_path).parent
        ffprobe_name = "ffprobe.exe" if os.name == "nt" else "ffprobe"
        sibling = str(ffmpeg_dir / ffprobe_name)
        if os.path.exists(sibling):
            candidates.append(sibling)

    candidates.extend(_collect_tool_candidates("ffprobe", PREFERRED_FFPROBE_PATHS))
    candidates = _dedupe_preserve_order(candidates)
    return _log_choice("ffprobe", candidates[0]) if candidates else None
