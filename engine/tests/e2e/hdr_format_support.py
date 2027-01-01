"""
Helpers for the Dolby Vision / HDR10+ end-to-end tests (tests/e2e/test_hdr_formats.py).

Clip generation lives in tools/make_hdr_format_clips.py; this module wraps it for pytest
(file-locked, cached, env-configurable) and holds the pair table + result summarising.

Environment knobs (all optional)
--------------------------------
VC_HDRFMT_CLIP_DIR     where the clips / runs / results go (default: scratchpad/hdr_fmt_clips)
VC_HDRFMT_SIZE         WxH of the main clip family, default 1920x1080
VC_HDRFMT_DURATION     seconds, default 6
VC_HDRFMT_QUICK=1      cheap testsrc2 source (development smoke runs only; not representative)
VC_HDRFMT_2160=1       additionally run one 3840x2160 x 4 s DV pair (dv81_ref vs dv81_heavy)
VC_HDRFMT_DV84=1       additionally build an HLG base + Dolby Vision profile 8.4 clip and test it
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = PROJECT_ROOT / "tools"

# what the APP is expected to report (MetadataExtractor.hdr_format) for each clip
EXPECTED_FORMAT = {
    "hdr10_ref": "HDR10", "hdr10_heavy": "HDR10",
    "dv81_ref": "Dolby Vision", "dv81_heavy": "Dolby Vision",
    "hdr10plus_ref": "HDR10+", "hdr10plus_heavy": "HDR10+",
    "dv81_rpu_stripped": "Dolby Vision",      # the container still claims DV
    "hdr10plus_stripped": "HDR10",            # HDR10+ SEI removed again
    "hdr10plus_partial": "HDR10+",            # SEI present on the first third of the frames
    "hlg_ref": "HLG", "dv84_ref": "Dolby Vision",   # only with VC_HDRFMT_DV84=1
}

# (id, a, b, kind, both_orders) ; kind -> which test group handles it.
# For "same_format"/"control" the FIRST name is the better encode (expected winner).
PAIRS: List[Tuple[str, str, str, str, bool]] = [
    ("ctl_hdr10_ref_vs_heavy", "hdr10_ref", "hdr10_heavy", "control", True),
    ("dv81_ref_vs_heavy", "dv81_ref", "dv81_heavy", "same_format", True),
    ("hdr10plus_ref_vs_heavy", "hdr10plus_ref", "hdr10plus_heavy", "same_format", True),
    ("dv81_ref_vs_hdr10_ref", "dv81_ref", "hdr10_ref", "identical_pixels", True),
    ("hdr10plus_ref_vs_hdr10_ref", "hdr10plus_ref", "hdr10_ref", "identical_pixels", True),
    ("dv81_ref_vs_hdr10plus_ref", "dv81_ref", "hdr10plus_ref", "identical_pixels", True),
    ("dv81_heavy_vs_hdr10_ref", "dv81_heavy", "hdr10_ref", "different_quality", True),
    ("hdr10plus_heavy_vs_hdr10_ref", "hdr10plus_heavy", "hdr10_ref", "different_quality", True),
    ("dv81_heavy_vs_hdr10plus_ref", "dv81_heavy", "hdr10plus_ref", "different_quality", True),
    ("dv81_stripped_vs_dv81_ref", "dv81_rpu_stripped", "dv81_ref", "damaged", True),
    ("dv81_stripped_vs_hdr10_ref", "dv81_rpu_stripped", "hdr10_ref", "damaged", False),
    ("hdr10plus_stripped_vs_hdr10plus_ref", "hdr10plus_stripped", "hdr10plus_ref", "damaged", True),
    ("hdr10plus_partial_vs_hdr10plus_ref", "hdr10plus_partial", "hdr10plus_ref", "damaged", False),
]
if os.environ.get("VC_HDRFMT_DV84") == "1":
    PAIRS.append(("dv84_ref_vs_hlg_ref", "dv84_ref", "hlg_ref", "identical_pixels", True))
PAIR_BY_ID = {p[0]: p for p in PAIRS}
PAIR_2160 = ("dv2160_ref_vs_heavy", "dv81_ref", "dv81_heavy", "same_format_2160", True)


def pairs_of(kind: str) -> List[Tuple[str, str, str, str, bool]]:
    return [p for p in PAIRS if p[3] == kind]


# --------------------------------------------------------------------------- #
# generator wrapper
# --------------------------------------------------------------------------- #
_GEN = None


def hgen():
    global _GEN
    if _GEN is None:
        spec = importlib.util.spec_from_file_location("make_hdr_format_clips", TOOLS_DIR / "make_hdr_format_clips.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["make_hdr_format_clips"] = mod
        spec.loader.exec_module(mod)
        _GEN = mod
    return _GEN


def clip_root() -> Path:
    return hgen().clip_dir()


def settings() -> Dict[str, Any]:
    w, h = (int(x) for x in os.environ.get("VC_HDRFMT_SIZE", "1920x1080").lower().split("x"))
    return {"width": w, "height": h, "duration": float(os.environ.get("VC_HDRFMT_DURATION", "6")),
            "quick": os.environ.get("VC_HDRFMT_QUICK") == "1", "with_2160": os.environ.get("VC_HDRFMT_2160") == "1",
            "with_dv84": os.environ.get("VC_HDRFMT_DV84") == "1"}


def skip_reason() -> Optional[str]:
    """None if the DV / HDR10+ toolchain is present, else why the tests cannot run."""
    try:
        miss = hgen().missing_tools()
    except Exception as exc:  # pragma: no cover
        return f"cannot probe tools: {exc}"
    if miss:
        return "missing tools for DV/HDR10+ clip generation: " + ", ".join(miss)
    return None


def ensure_hdr_clips(log=print) -> Dict[str, Any]:
    """Build (once, file-locked) the clip families and the app-metadata probe; return the manifest.

    Result: {"main": manifest, "uhd": manifest|None}, each clip entry additionally has "app_metadata".
    """
    from filelock import FileLock
    g, s = hgen(), settings()
    root = clip_root()
    root.mkdir(parents=True, exist_ok=True)
    tag_main = "quick" if s["quick"] else f"{s['height']}p"
    with FileLock(str(root / "generate.lock"), timeout=6 * 3600):
        main = g.build_clips(root, s["width"], s["height"], s["duration"], None, "fast", s["quick"], False,
                             True, tag_main, log, with_dv84=s["with_dv84"])
        uhd = None
        if s["with_2160"]:
            uhd = g.build_clips(root, 3840, 2160, 4.0, ["dv81_ref", "dv81_heavy"], "fast", False, False,
                                True, "2160p", log)
    return {"main": main, "uhd": uhd}


def runs_dir() -> Path:
    return clip_root() / "runs"


def work_dir_for(a: str, b: str) -> Path:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{Path(a).parent.name}_{Path(a).stem}__vs__{Path(b).stem}")[:100]
    return runs_dir() / slug


# --------------------------------------------------------------------------- #
# summarising CLI runs
# --------------------------------------------------------------------------- #
def summarize(rec: Dict[str, Any], names: Dict[str, str]) -> Dict[str, Any]:
    """Flatten one CLI run record into the fields the results table needs.

    ``names`` maps absolute clip path -> short clip name.
    """
    j = rec.get("json") or {}
    comp = j.get("comparison") or {}

    def nm(p):
        return names.get(os.path.normcase(os.path.abspath(p)), Path(p).stem) if p else "tie"

    notes = " | ".join(str(x) for x in (comp.get("confidence_notes") or []))
    demoted = "demoted to annotation" in notes or "metadata rule demoted" in (rec.get("stdout", "") + rec.get("stderr", ""))
    m = re.search(r"Metadata rule '([^']+)' demoted to annotation: ([^|]*)", notes)
    reason = (comp.get("hard_rule_applied")
              or (f"demoted {m.group(1)}: {m.group(2).strip()}" if m else "")
              or ", ".join(comp.get("decision_reasons") or [])
              or comp.get("decision_confidence_reason") or "")
    video1 = ((j.get("video1") or {}).get("metadata") or {}).get("enhanced") or {}
    video2 = ((j.get("video2") or {}).get("metadata") or {}).get("enhanced") or {}
    return {
        "label": rec["label"], "a": nm(rec["a"]), "b": nm(rec["b"]),
        "rc": rec["rc"], "seconds": round(rec["seconds"], 1),
        "winner": nm(rec["winner_path"]) if rec.get("winner_key") in ("video1", "video2") else "tie",
        "decision_stage": comp.get("decision_stage"), "hard_rule": comp.get("hard_rule_applied") or "",
        "confidence": comp.get("confidence"), "confidence_score": comp.get("confidence_score"),
        "classification": comp.get("classification"),
        "score_a": comp.get("video1_score"), "score_b": comp.get("video2_score"),
        "axis_wins_a": comp.get("video1_wins"), "axis_wins_b": comp.get("video2_wins"),
        "hdr_analysis_mode": comp.get("hdr_analysis_mode"),
        "decision_reasons": comp.get("decision_reasons"),
        "confidence_reason": comp.get("decision_confidence_reason"),
        "reason": reason, "demoted": bool(demoted), "demoted_rule": m.group(1) if m else "", "demoted_why": (m.group(2).strip() if m else ""),
        "fmt_a": video1.get("hdr_format"), "fmt_b": video2.get("hdr_format"),
        "alignment_confidence": comp.get("alignment_confidence"),
        "is_equivalent": comp.get("is_equivalent"),
        "html_report": str(rec.get("html_path")), "work": str(rec.get("work")),
    }


def fmt_num(x, spec="6.1f") -> str:
    return format(x, spec) if isinstance(x, (int, float)) else f"{str(x):>6}"


def table_row(s: Dict[str, Any]) -> str:
    return (f"{s['a'][:19]:<19} {s['b'][:19]:<19} {s['winner'][:19]:<19} {str(s['decision_stage'])[:15]:<15} "
            f"{(s['hard_rule'] or ('~' + s['reason'] if s['reason'] else '-'))[:34]:<34} {str(s['confidence_score']):>5} {str(s['classification'])[:15]:<15} "
            f"{fmt_num(s['score_a'])}/{fmt_num(s['score_b'])} {s['seconds']:>6.0f}s "
            f"{'DEMOTED' if s['demoted'] else ''}")


TABLE_HEADER = (f"{'video1':<19} {'video2':<19} {'winner':<19} {'stage':<15} {'hard rule':<34} {'conf':>5} "
                f"{'class':<15} {'scores v1/v2':>13} {'time':>7}")


def write_results(rows: List[Dict[str, Any]], path: Path) -> None:
    """Write the results table; rows of earlier (partial) pytest invocations are kept unless re-run."""
    path.parent.mkdir(parents=True, exist_ok=True)
    merged: Dict[str, Dict[str, Any]] = {}
    if path.exists():
        try:
            for r in json.loads(path.read_text(encoding="utf-8")):
                merged[r["work"]] = r
        except Exception:
            pass
    for r in rows:
        merged[r["work"]] = r
    rows = list(merged.values())
    path.write_text(json.dumps(rows, indent=2, default=str), encoding="utf-8")
    md = ["| video1 | video2 | winner | decision_stage | hard rule | confidence | classification | scores v1 / v2 | s |",
          "|---|---|---|---|---|---|---|---|---|"]
    for s in rows:
        res = "2160p " if "2160p" in str(s.get("work", "")) else ""
        md.append(f"| {res}{s['a']} | {s['b']} | {s['winner']} | {s['decision_stage'] or '(none)'} | {s['hard_rule'] or '-'}"
                  f"{' (DEMOTED: ' + s['demoted_why'] + ')' if s['demoted'] else ''} | "
                  f"{s['confidence']} ({s['confidence_score']}) | {s['classification']} | "
                  f"{fmt_num(s['score_a']).strip()} / {fmt_num(s['score_b']).strip()} | {s['seconds']:.0f} |")
    path.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
