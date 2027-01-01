"""Trust checks: compare what the release name CLAIMS with what the probe MEASURED. Claims alone never veto; a veto needs measured evidence."""

from __future__ import annotations

from typing import Any, Dict, List

_PENALTY = {"error": 30, "warn": 10, "info": 3}


def _flag(code: str, severity: str, detail: str) -> Dict[str, str]:
    """One verification flag."""
    return {"code": code, "severity": severity, "detail": detail}


def verify(record: Dict[str, Any]) -> Dict[str, Any]:
    """``{trust_score (0-100), flags, vetoes}``: flags cost 30 (error), 10 (warn) or 3 (info) points; the score floors at 0."""
    flags: List[Dict[str, str]] = []
    vetoes: List[str] = []
    claims = record.get("claims") or {}
    hdr = record.get("hdr") or {}
    video = record.get("video") or {}

    if (record.get("source") or {}).get("probe_coverage") == "failed":
        flags.append(_flag("no_probe", "warn", "the file could not be probed; nothing was verified"))
        return {"trust_score": 100 - _PENALTY["warn"], "flags": flags, "vetoes": vetoes}     # nothing was measured, so no claim can be checked

    if "dolby_vision" in (claims.get("claimed_hdr") or []):
        status = (hdr.get("dolby_vision") or {}).get("status")
        if status in ("no_dv", "rpu_missing"):
            flags.append(_flag("fake_dv", "error", "the name claims Dolby Vision but no Dolby Vision metadata was found"))
            vetoes.append("fake_dv")
        elif status != "ok":
            flags.append(_flag("dv_unconfirmed", "warn", "the name claims Dolby Vision; it could not be confirmed"))

    if "atmos" in (claims.get("claimed_audio") or []):
        objects = [t.get("object_audio") for t in record.get("audio") or []]
        if not any(o in ("atmos", "dtsx") for o in objects):
            if any(o == "unknown" for o in objects):
                flags.append(_flag("atmos_unconfirmed", "info", "the name claims Atmos; the probe cannot tell for TrueHD/E-AC-3 without a profile string"))
            else:
                flags.append(_flag("fake_atmos", "error", "the name claims Atmos but no audio track carries object audio"))

    claimed, width = claims.get("claimed_resolution"), video.get("width")
    if claimed == "2160p" and width and width < 3200:
        if claims.get("claimed_resolution_weak"):          # "UHD"/"4K" alone is a marketing word, not a measurement claim
            flags.append(_flag("resolution_mismatch", "warn", f"the name says UHD/4K but the picture is {width} pixels wide"))
        else:
            flags.append(_flag("resolution_mismatch", "error", f"the name claims 2160p but the picture is {width} pixels wide"))
            vetoes.append("resolution_mismatch")
    elif claimed == "1080p" and width and width > 2200:
        flags.append(_flag("resolution_mismatch", "warn", f"the name claims 1080p but the picture is {width} pixels wide"))

    if "hdr10plus" in (claims.get("claimed_hdr") or []) and (hdr.get("hdr10plus") or {}).get("status") == "not_found_in_sample":
        flags.append(_flag("hdr10plus_not_seen", "info", "the name claims HDR10+; none was seen in the first frames sampled (it may start later)"))

    trust = 100 - sum(_PENALTY[f["severity"]] for f in flags)
    return {"trust_score": max(0, trust), "flags": flags, "vetoes": vetoes}


def apply_verification(record: Dict[str, Any]) -> Dict[str, Any]:
    """Write ``verify(record)`` into ``record['verification']`` and return the record."""
    record["verification"] = verify(record)
    return record
