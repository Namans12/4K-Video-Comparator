import re
from pathlib import Path

import analysis

LONG_DASHES = ("\u2014", "\u2013")


def test_owner_facing_analysis_strings_have_no_long_dashes():
    """UI rule: no em or en dashes on screen. Checks the string literals that reach the owner (comments are not shown)."""
    import ast
    tree = ast.parse(Path(analysis.__file__).read_text(encoding="utf-8"))
    shown = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
             and any(d in n.value for d in LONG_DASHES) and not (n.value.startswith("\n") or "\n    " in n.value)]
    # the remaining ones are log lines and docstrings, never owner-facing; list them so a new one is noticed
    assert all("scan_folder" in s or "MediaInfo deep parse" in s for s in shown), shown


def test_the_usb_and_scan_messages_read_plainly():
    text = Path(analysis.__file__).read_text(encoding="utf-8")
    for phrase in ("Use exFAT for any file larger than 4 GB; FAT32 will refuse it.",
                   "NTFS mounts read-only on this TV; fine for playback.",
                   "dovi_tool skipped; primary video stream is not HEVC.",
                   "MediaInfo unavailable; HDR and audio hints are limited.",
                   "DV RPU scan skipped (fast mode; enable for RPU details)."):
        assert phrase in text
