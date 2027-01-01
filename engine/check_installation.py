#!/usr/bin/env python3
"""Installation checker for 4K Movie Video Comparator.

This is used by the provided install/launcher scripts.
It verifies Python imports, external tools (ffmpeg/mediainfo) and prints the
full runtime report (torch / OpenCV / CuPy / GPU / optional modules).

Usage:
    python check_installation.py          human readable report
    python check_installation.py --json   machine readable report on stdout

Exit code is 0 when the core Python dependencies import, 1 otherwise.
"""

from __future__ import annotations

import runtime_bootstrap  # noqa: F401  (MUST be first: loads torch before numpy/cv2/scipy)
import argparse
import importlib
import json
import shutil
import sys
from ffmpeg_locator import find_ffmpeg, find_ffprobe

# Core python deps for this repo: (module, label)
CORE_DEPS = [
    ("cv2", "OpenCV (opencv-contrib-python)"),
    ("numpy", "NumPy"),
    ("pymediainfo", "pymediainfo"),
    ("skimage", "scikit-image"),
    ("scipy", "SciPy"),
    ("PIL", "Pillow (GUI thumbnails)"),
]


def _check_import(module_name: str) -> tuple[bool, str]:
    try:
        importlib.import_module(module_name)
        return True, "OK"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def _check_command(cmd: str) -> tuple[bool, str]:
    if cmd == "ffmpeg":
        path = find_ffmpeg(prefer_cuda=True, prefer_libvmaf=False)
    elif cmd == "ffprobe":
        path = find_ffprobe(find_ffmpeg(prefer_cuda=True, prefer_libvmaf=False))
    else:
        path = shutil.which(cmd)
    if path:
        return True, path
    return False, "Not found in PATH"


def _make_stdout_safe() -> None:
    """Avoid UnicodeEncodeError for the check/warning marks on legacy Windows consoles."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the Video Comparator installation.")
    parser.add_argument("--json", action="store_true", help="print the runtime report as JSON")
    args = parser.parse_args(argv)
    _make_stdout_safe()

    deps = []
    ok_all = True
    for mod, label in CORE_DEPS:
        ok, detail = _check_import(mod)
        ok_all = ok_all and ok
        deps.append({"module": mod, "label": label, "ok": ok, "detail": detail})

    tools = []
    for cmd in ["ffmpeg", "ffprobe", "mediainfo"]:
        ok, detail = _check_command(cmd)
        tools.append({"tool": cmd, "ok": ok, "detail": detail})

    report = runtime_bootstrap.get_runtime_report(probe_imports=True)
    warnings = runtime_bootstrap.collect_degradation_warnings(report)

    if args.json:
        payload = {
            "core_ok": ok_all,
            "core_dependencies": deps,
            "external_tools": tools,
            "runtime": report,
            "warnings": warnings,
        }
        print(json.dumps(payload, indent=2, default=str))
        return 0 if ok_all else 1

    print("============================================================")
    print("4K Movie Video Comparator - Installation Check")
    print("============================================================")
    print(f"Python: {sys.version.splitlines()[0]}")
    print("")

    print("Python packages:")
    for d in deps:
        status = "OK" if d["ok"] else "MISSING"
        print(f"  - {d['label']}: {status} ({d['detail']})")

    print("")
    print("External tools (optional but recommended):")
    for t in tools:
        status = "OK" if t["ok"] else "MISSING"
        # MediaInfo CLI is optional now, but still helpful
        print(f"  - {t['tool']}: {status} ({t['detail']})")

    print("")
    print("Runtime report (torch / OpenCV / GPU / optional modules)")
    print("============================================================")
    print(runtime_bootstrap.format_runtime_report(report))
    print("")

    if ok_all:
        print("✅ Core Python dependencies look good.")
        return 0

    print("❌ Some required Python packages are missing.")
    print("Run: pip install -r requirements.txt")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
