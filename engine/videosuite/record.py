"""The shared media record (schema ``media-record/1``): plain JSON-friendly dicts."""

from __future__ import annotations

import hashlib
import math
from typing import Any, Callable, Dict, List, Optional

SCHEMA = "media-record/1"
# Bump when the way facts are derived changes (parsing rules, DV tiers, new fields): cached records of an older
# version are rebuilt instead of served.
FACTS_VERSION = 3
_TOP_KEYS = ("schema", "facts_version", "id", "source", "container", "video", "hdr", "audio", "subtitles",
             "claims", "verification", "playback", "pixel_results")


def record_id(path: str, size_bytes: int, mtime_ns: int) -> str:
    """Stable id: changes when the file's path, size or modification time changes."""
    ident = f"{path}|{int(size_bytes or 0)}|{int(mtime_ns or 0)}"
    return hashlib.sha1(ident.encode("utf-8", "replace")).hexdigest()


def new_record(path: str, size_bytes: Optional[int] = None, mtime_ns: Optional[int] = None) -> Dict[str, Any]:
    """An empty, valid record for one file (every unknown fact is ``None`` or ``unknown``)."""
    return {
        "schema": SCHEMA,
        "facts_version": FACTS_VERSION,
        "id": record_id(path, size_bytes or 0, mtime_ns or 0),
        "source": {"path": path, "magnet": None, "probe_coverage": "full", "tools": {}},
        "container": {"format": None, "size_bytes": size_bytes, "duration_s": None, "overall_bitrate_kbps": None},
        "video": {"codec": None, "profile": None, "level": None, "width": None, "height": None,
                  "picture_width": None, "picture_height": None, "fps": None, "bit_depth": None,
                  "bitrate_kbps": None, "bitrate_source": None},
        "hdr": {"formats": [], "mastering": None, "max_cll": None, "max_fall": None,
                "hdr10plus": {"status": "not_scanned", "coverage": 0.0},
                "dolby_vision": {"status": "unknown", "profile": None, "sub_profile": None,
                                 "base_layer": None, "el_present": None, "el_type": "unknown"},
                "realism": {"verdict": "not_measured", "sustained_peak_nits": None}},
        "audio": [],
        "subtitles": [],
        "claims": {"release_name": None, "source_class": "unknown", "source_class_spec": "unknown", "claimed_hdr": [],
                   "claimed_audio": [], "claimed_resolution": None, "claimed_resolution_weak": False},
        "verification": {"trust_score": 100, "flags": [], "vetoes": []},
        "playback": {},
        "pixel_results": [],
    }


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _check_fields(problems: List[str], where: str, obj: Any, spec: Dict[str, Callable[[Any], bool]], what: Dict[str, str]) -> None:
    """Report every field of ``obj`` that is present but has the wrong type (``what`` names the expected type)."""
    if not isinstance(obj, dict):
        problems.append(f"{where} is not an object")
        return
    for key, ok in spec.items():
        if key in obj and not ok(obj[key]):
            problems.append(f"{where}.{key} must be {what[key]}")


def validate_record(rec: Any) -> List[str]:
    """Return a list of problems (empty when the record is well formed). Never raises, whatever the input."""
    if not isinstance(rec, dict):
        return ["record is not an object"]
    problems: List[str] = []
    if rec.get("schema") != SCHEMA:
        problems.append(f"schema is {rec.get('schema')!r}, expected {SCHEMA!r}")
    for key in _TOP_KEYS:
        if key not in rec:
            problems.append(f"missing key: {key}")
    if "facts_version" in rec and not _is_int(rec["facts_version"]):
        problems.append("facts_version must be an integer")
    if "id" in rec and not isinstance(rec["id"], str):
        problems.append("id must be a string")
    for key in ("audio", "subtitles", "pixel_results"):
        if key in rec and not isinstance(rec[key], list):
            problems.append(f"{key} is not a list")
    str_or_none = lambda v: v is None or isinstance(v, str)           # noqa: E731
    int_or_none = lambda v: v is None or _is_int(v)                   # noqa: E731
    num_or_none = lambda v: v is None or _is_num(v)                   # noqa: E731
    if "source" in rec:
        _check_fields(problems, "source", rec["source"], {"path": lambda v: isinstance(v, str), "probe_coverage": lambda v: isinstance(v, str),
                                                          "tools": lambda v: isinstance(v, dict)},
                      {"path": "a string", "probe_coverage": "a string", "tools": "an object"})
    if "container" in rec:
        _check_fields(problems, "container", rec["container"],
                      {"format": str_or_none, "size_bytes": int_or_none, "duration_s": num_or_none, "overall_bitrate_kbps": num_or_none},
                      {"format": "a string or null", "size_bytes": "an integer or null", "duration_s": "a number or null",
                       "overall_bitrate_kbps": "a number or null"})
    if "video" in rec:
        _check_fields(problems, "video", rec["video"],
                      {"codec": str_or_none, "width": int_or_none, "height": int_or_none, "fps": num_or_none,
                       "bit_depth": int_or_none, "bitrate_kbps": num_or_none, "profile": str_or_none},
                      {"codec": "a string or null", "width": "an integer or null", "height": "an integer or null",
                       "fps": "a number or null", "bit_depth": "an integer or null", "bitrate_kbps": "a number or null",
                       "profile": "a string or null"})
    if "hdr" in rec:
        hdr = rec["hdr"]
        _check_fields(problems, "hdr", hdr, {"formats": lambda v: isinstance(v, list) and all(isinstance(x, str) for x in v),
                                             "max_cll": num_or_none, "max_fall": num_or_none, "dolby_vision": lambda v: isinstance(v, dict)},
                      {"formats": "a list of strings", "max_cll": "a number or null", "max_fall": "a number or null",
                       "dolby_vision": "an object"})
        if isinstance(hdr, dict) and isinstance(hdr.get("dolby_vision"), dict):
            _check_fields(problems, "hdr.dolby_vision", hdr["dolby_vision"],
                          {"status": lambda v: isinstance(v, str), "profile": int_or_none, "sub_profile": str_or_none,
                           "el_type": lambda v: isinstance(v, str)},
                          {"status": "a string", "profile": "an integer or null", "sub_profile": "a string or null", "el_type": "a string"})
    for i, track in enumerate(rec.get("audio") if isinstance(rec.get("audio"), list) else []):
        if not isinstance(track, dict) or "codec" not in track:
            problems.append(f"audio[{i}] has no codec")
            continue
        _check_fields(problems, f"audio[{i}]", track, {"codec": str_or_none, "channels": _is_int, "lang": lambda v: isinstance(v, str),
                                                       "lossless": lambda v: isinstance(v, bool), "profile": lambda v: isinstance(v, str)},
                      {"codec": "a string or null", "channels": "an integer", "lang": "a string", "lossless": "a boolean",
                       "profile": "a string"})
    for i, sub in enumerate(rec.get("subtitles") if isinstance(rec.get("subtitles"), list) else []):
        _check_fields(problems, f"subtitles[{i}]", sub, {"format": str_or_none, "lang": lambda v: isinstance(v, str)},
                      {"format": "a string or null", "lang": "a string"})
    if "verification" in rec:
        _check_fields(problems, "verification", rec["verification"],
                      {"trust_score": _is_num, "flags": lambda v: isinstance(v, list), "vetoes": lambda v: isinstance(v, list)},
                      {"trust_score": "a number", "flags": "a list", "vetoes": "a list"})
    for key in ("claims", "playback"):
        if key in rec and not isinstance(rec[key], dict):
            problems.append(f"{key} is not an object")
    return problems
