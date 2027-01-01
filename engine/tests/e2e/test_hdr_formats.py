"""
End-to-end tests for Dolby Vision and HDR10+ with GENUINE streams.

The SDR / plain-HDR10 suite (test_accuracy.py) never exercised the DV / HDR10+ code paths.  Here
the clips come from tools/make_hdr_format_clips.py: ONE content, encoded twice (x265 CRF 16 "ref" and
CRF 40 "heavy"), and the very same elementary streams are re-labelled as HDR10, Dolby Vision 8.1
(dovi_tool RPU + a DV configuration record in the Matroska header) and HDR10+ (hdr10plus_tool SEI).
So clips of different formats have IDENTICAL pixels, which isolates what the metadata rules do.

What the tests check
--------------------
* test_generated_streams_are_genuine   the clips really are DV 8.1 / HDR10+ (MediaInfo CLI, ffprobe DOVI
                                       record, dovi_tool / hdr10plus_tool can read the metadata back)
* test_pixels_identical_across_formats base-layer pixels of DV / HDR10+ / HDR10 clips are bit-identical
* test_app_metadata_recognition        enhanced_comparator.MetadataExtractor.hdr_format is right
* test_app_dv_rpu_extraction           the app's DolbyVisionAnalyzer reads the RPU of the DV clips
* test_report_recognises_formats       the CLI JSON report carries the right format for each file
* test_same_format_quality             DV ref beats DV heavy, HDR10+ ref beats HDR10+ heavy (both orders)
* test_cross_format_identical_pixels   DV/HDR10+ vs HDR10 with the same pixels: no crash, finite, mirrored
                                       verdict, a reason is reported (winner NOT asserted)
* test_cross_format_different_quality  heavy DV / HDR10+ vs clean HDR10: recorded (nothing asserted beyond
                                       no-crash / finite / reason reported) - answers whether the
                                       "DV > HDR10+ > HDR10" metadata rule overrides better pixels
* test_damaged_metadata                RPU stripped but DV still claimed, HDR10+ stripped / partial: no crash

Run (opt-in, same gating as the rest of tests/e2e):

    set VC_RUN_E2E=1
    conda run -n cv --no-capture-output python -m pytest tests/e2e/test_hdr_formats.py -q -rA

Knobs: see tests/e2e/hdr_format_support.py (VC_HDRFMT_*), plus the VC_E2E_JOBS / VC_E2E_CLI_TIMEOUT
knobs of e2e_support.  Results table: <clip dir>/hdrfmt_results.json and .md.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

import pytest

import e2e_support as es
from e2e_support import _skip_reason, submit_cli
from hdr_format_support import (EXPECTED_FORMAT, PAIR_2160, PAIR_BY_ID, PAIRS, TABLE_HEADER, ensure_hdr_clips,
                                hgen, pairs_of, settings, skip_reason, summarize, table_row, work_dir_for,
                                write_results, clip_root)
from test_accuracy import MIRROR_TOL, other_score, ref_score, report_problems  # same tolerance helpers

pytestmark = pytest.mark.e2e

# keep this file's run log / results away from the main suite's e2e_runs.json
if not os.environ.get("VC_E2E_WORK_DIR") and not os.environ.get("VC_E2E_CLIP_DIR"):
    os.environ["VC_E2E_WORK_DIR"] = str(clip_root() / "runs")

ROWS: List[Dict] = []
_NAMES: Dict[str, str] = {}

SAME_FORMAT_IDS = [p[0] for p in pairs_of("same_format") + pairs_of("control")] + \
                  ([PAIR_2160[0]] if settings()["with_2160"] else [])
IDENTICAL_IDS = [p[0] for p in pairs_of("identical_pixels")]
DIFFERENT_IDS = [p[0] for p in pairs_of("different_quality")]
DAMAGED_IDS = [p[0] for p in pairs_of("damaged")]


# --------------------------------------------------------------------------- #
# fixtures / plumbing
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="session")
def hdrfmt() -> dict:
    why = skip_reason()
    if why:
        pytest.skip(why)
    h = ensure_hdr_clips(log=lambda *a, **k: print(*a, **k, file=sys.stderr))
    for man in (h["main"], h["uhd"]):
        for name, c in ((man or {}).get("clips") or {}).items():
            _NAMES[os.path.normcase(os.path.abspath(c["path"]))] = name
    return h


def pair_def(pid):
    return PAIR_BY_ID.get(pid) or PAIR_2160


def clip_path(h: dict, pid: str, name: str) -> str:
    man = h["uhd"] if pid == PAIR_2160[0] else h["main"]
    try:
        return man["clips"][name]["path"]
    except (KeyError, TypeError):
        pytest.skip(f"clip {name} not generated for {pid}")


def orders(pid: str, h: dict) -> List[tuple]:
    _, a_name, b_name, _, both = pair_def(pid)
    a, b = clip_path(h, pid, a_name), clip_path(h, pid, b_name)
    out = [(a, b, f"{a_name} vs {b_name}")]
    if both:
        out.append((b, a, f"{b_name} vs {a_name} [swapped]"))
    return out


def run_pair(a: str, b: str, label: str) -> Dict:
    rec = es.run_cli(a, b, label=label, work=work_dir_for(a, b))
    s = summarize(rec, _NAMES)
    if not any(r["work"] == s["work"] for r in ROWS):
        ROWS.append(s)
    return rec


@pytest.fixture(scope="session", autouse=True)
def _hdr_prefetch(request):
    """Queue every CLI run needed by the SELECTED tests of this module so they execute concurrently."""
    if _skip_reason() or skip_reason():
        yield
        return
    wanted = set()
    for it in request.session.items:
        if getattr(it, "module", None) is not sys.modules[__name__] or not hasattr(it, "callspec"):
            continue
        pid = it.callspec.params.get("pair")
        if pid:
            wanted.add(pid)
    if wanted:
        h = request.getfixturevalue("hdrfmt")
        for pid in sorted(wanted):
            try:
                for a, b, label in orders(pid, h):
                    submit_cli(a, b, label=label, work=work_dir_for(a, b))
            except pytest.skip.Exception:
                pass
    yield
    if ROWS:
        try:
            write_results(ROWS, clip_root() / "hdrfmt_results.json")
        except Exception as exc:  # pragma: no cover
            print(f"[hdrfmt] could not write results: {exc!r}", file=sys.stderr)


def _print_rows(rows: List[Dict]) -> None:
    print("\n" + TABLE_HEADER)
    for s in rows:
        print(table_row(s))


def _fmt_of(rec: Dict, which: int):
    j = rec.get("json") or {}
    return ((j.get(f"video{which}") or {}).get("metadata") or {}).get("enhanced", {}).get("hdr_format")


def _reason_reported(s: Dict) -> bool:
    """A reason must be visible in the report: a hard rule, the reasons list, a tie-break/weighted-score
    explanation, or the note that a metadata rule was demoted.  (A demoted rule followed by an axis tie
    leaves decision_stage == '' in the JSON; the explanation then lives only in confidence_notes.)"""
    return bool(s["reason"])


def _clean_stdio(rec: Dict) -> List[str]:
    probs = []
    blob = rec["stdout"] + "\n" + rec["stderr"]
    for bad in ("Traceback (most recent call last)", "DV analysis error"):
        if bad in blob:
            line = next((l for l in blob.splitlines() if bad in l), bad)
            probs.append(f"'{bad}' in CLI output: {line.strip()[:200]}")
    return probs


# --------------------------------------------------------------------------- #
# 1. the clips are what they claim to be (no CLI involved)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", list(EXPECTED_FORMAT))
def test_generated_streams_are_genuine(name, hdrfmt):
    clip = hdrfmt["main"]["clips"].get(name)
    if clip is None:
        pytest.skip(f"{name} not generated")
    g = hgen()
    path = Path(clip["path"])
    mi = clip["mediainfo_cli"]
    side = clip["ffprobe_stream_side_data"]
    fmt = str(mi.get("HDR_Format", ""))
    probs = []
    if name.startswith("dv"):
        if "Dolby Vision" not in fmt:
            probs.append(f"MediaInfo HDR_Format={fmt!r}, expected Dolby Vision")
        if "DOVI configuration record" not in side:
            probs.append(f"ffprobe reports no DOVI configuration record (side data: {side})")
        rec = (clip.get("ffprobe_dovi_config") or [{}])[0]
        want_compat = 4 if name.startswith("dv84") else 1
        if rec.get("dv_profile") != 8 or rec.get("dv_bl_signal_compatibility_id") != want_compat:
            probs.append(f"DV record is not profile 8.{want_compat}: {rec}")
        with tempfile.TemporaryDirectory() as td:
            raw, rpu = Path(td) / "x.hevc", Path(td) / "rpu.bin"
            _demux_annexb(path, raw)
            # NB: dovi_tool 2.3.1 cannot read the .mkv directly ("Invalid PPS index"); the app copes by
            # falling back to an ffmpeg Annex-B pipe, which is what we mimic here.
            r = subprocess.run([g.find_tool("dovi_tool"), "extract-rpu", str(raw), "-o", str(rpu)],
                               capture_output=True, text=True)
            has_rpu = r.returncode == 0 and rpu.exists() and rpu.stat().st_size > 0
            if name == "dv81_rpu_stripped" and has_rpu:
                probs.append("RPU was supposed to be stripped but dovi_tool still extracts one")
            if name != "dv81_rpu_stripped" and not has_rpu:
                probs.append(f"dovi_tool extract-rpu found no RPU in {name}: {(r.stderr or r.stdout)[-300:]}")
    elif name.startswith("hdr10plus"):
        has_plus = "ST 2094" in fmt
        if name == "hdr10plus_stripped":
            if has_plus:
                probs.append(f"HDR10+ should be gone but MediaInfo says {fmt!r}")
        elif not has_plus:
            probs.append(f"MediaInfo HDR_Format={fmt!r}, expected SMPTE ST 2094 App 4 (HDR10+)")
        with tempfile.TemporaryDirectory() as td:
            raw, js = Path(td) / "x.hevc", Path(td) / "x.json"
            _demux_annexb(path, raw)
            n_sei = sum(1 for nal in g._split_annexb(raw.read_bytes()) if g._is_hdr10plus_sei(nal))
            r = subprocess.run([g.find_tool("hdr10plus_tool"), "extract", str(raw), "-o", str(js)],
                               capture_output=True, text=True)
            extract_ok = r.returncode == 0 and js.exists()
            total = hdrfmt["main"]["frames"].get(clip["base"], 0)
            if name == "hdr10plus_stripped" and (n_sei or extract_ok):
                probs.append(f"{n_sei} HDR10+ SEI NALs remain (hdr10plus_tool extract ok={extract_ok})")
            if name in ("hdr10plus_ref", "hdr10plus_heavy") and (n_sei != total or not extract_ok):
                probs.append(f"{n_sei} HDR10+ SEI NALs for {total} frames (hdr10plus_tool extract ok={extract_ok})")
            if name == "hdr10plus_partial" and not (0 < n_sei < total):
                probs.append(f"partial HDR10+ should cover some but not all of {total} frames, found {n_sei} SEIs")
    elif name == "hlg_ref":
        if "ST 2094" in fmt or "Dolby" in fmt:
            probs.append(f"plain HLG expected, MediaInfo HDR_Format={fmt!r}")
    else:
        if "ST 2086" not in fmt or "ST 2094" in fmt or "Dolby" in fmt:
            probs.append(f"plain HDR10 expected, MediaInfo HDR_Format={fmt!r}")
    assert not probs, f"{name}: " + "; ".join(probs)


def _demux_annexb(src: Path, dst: Path) -> None:
    subprocess.run([hgen().mtc().find_ffmpeg(), "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", str(src),
                    "-map", "0:v:0", "-c", "copy", "-bsf:v", "hevc_mp4toannexb", "-f", "hevc", str(dst)],
                   capture_output=True, check=True)


def _frame_hashes(path: str) -> List[str]:
    r = subprocess.run([hgen().mtc().find_ffmpeg(), "-hide_banner", "-loglevel", "error", "-nostdin", "-i", path,
                        "-map", "0:v:0", "-f", "framemd5", "-"], capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-500:]
    return [l.split(",")[-1].strip() for l in r.stdout.splitlines() if l and not l.startswith("#")]


@pytest.mark.parametrize("group", ["ref", "heavy"] + (["hlg"] if settings()["with_dv84"] else []))
def test_pixels_identical_across_formats(group, hdrfmt):
    names = [n for n in hdrfmt["main"]["identical_pixels"][group] if n in hdrfmt["main"]["clips"]]
    if len(names) < 2:
        pytest.skip("group not generated")
    base = _frame_hashes(hdrfmt["main"]["clips"][names[0]]["path"])
    assert base, "no frames decoded"
    bad = [n for n in names[1:] if _frame_hashes(hdrfmt["main"]["clips"][n]["path"]) != base]
    assert not bad, f"decoded base-layer pixels differ from {names[0]} for: {bad}"


# --------------------------------------------------------------------------- #
# 2. what the app's own metadata extraction says
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", list(EXPECTED_FORMAT))
def test_app_metadata_recognition(name, hdrfmt):
    c = hdrfmt["main"]["clips"].get(name)
    if c is None:
        pytest.skip("not generated")
    # Probe the app NOW. The manifest's cached "app_metadata" was recorded when the clips were
    # first generated, i.e. with whatever version of the code existed then, and goes stale (it
    # kept reporting HDR10 for HDR10+ clips long after the recognition bug was fixed).
    path = str(c["path"])
    app = hgen().probe_app_metadata([Path(path)])[path]
    pm = app.get("pymediainfo") or {}
    print(f"\n[{name}] app hdr_format={app.get('hdr_format')!r} | MediaInfo hdr_format={pm.get('hdr_format')!r} "
          f"commercial={pm.get('hdr_format_commercial')!r} compat={pm.get('hdr_format_compatibility')!r} "
          f"profile={pm.get('hdr_format_profile')!r}")
    assert app.get("hdr_format") == EXPECTED_FORMAT[name], (
        f"{name}: the app's MetadataExtractor says {app.get('hdr_format')!r}, expected "
        f"{EXPECTED_FORMAT[name]!r}.  MediaInfo reports hdr_format={pm.get('hdr_format')!r}, "
        f"hdr_format_commercial={pm.get('hdr_format_commercial')!r}, "
        f"hdr_format_compatibility={pm.get('hdr_format_compatibility')!r} "
        "(enhanced_comparator._detect_hdr_format only inspects track.hdr_format for the 'hdr10+' text)")


@pytest.mark.parametrize("name", ["dv81_ref", "dv81_heavy", "dv81_rpu_stripped", "dv84_ref"])
def test_app_dv_rpu_extraction(name, hdrfmt):
    """The app's DolbyVisionAnalyzer: RPU extracted and parsed (and cleanly refused when stripped)."""
    c = hdrfmt["main"]["clips"].get(name)
    if c is None:
        pytest.skip("not generated")
    sys.path.insert(0, str(es.PROJECT_ROOT))
    from dolby_vision_analyzer import DolbyVisionAnalyzer
    an = DolbyVisionAnalyzer()
    if not an.is_available():
        pytest.skip("dovi_tool not found by the app")
    md = an.extract_metadata(Path(c["path"]))
    if name == "dv81_rpu_stripped":
        print(f"\n[{name}] app DV metadata: {md}")
        assert md is None, "stripped stream must not yield DV metadata"
        return
    assert md is not None, f"app could not extract/parse the RPU of {name}"
    print(f"\n[{name}] app DV metadata: {md}")


# --------------------------------------------------------------------------- #
# 3. CLI runs
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("pair", SAME_FORMAT_IDS)
def test_report_recognises_formats(pair, hdrfmt):
    _, a_name, b_name, _, _ = pair_def(pair)
    (a, b, label), *_ = orders(pair, hdrfmt)
    rec = run_pair(a, b, label)
    assert rec["json"] is not None, f"no JSON report (rc={rec['rc']})"
    got = (_fmt_of(rec, 1), _fmt_of(rec, 2))
    want = (EXPECTED_FORMAT[a_name], EXPECTED_FORMAT[b_name])
    print(f"\n[{pair}] report formats {got}, expected {want}")
    assert got == want, f"report says {got}, expected {want}"


@pytest.mark.parametrize("pair", SAME_FORMAT_IDS)
def test_same_format_quality(pair, hdrfmt):
    """Same format, different quality: the clean encode must win in both orders; DV analysis must run."""
    _, ref_name, bad_name, kind, _ = pair_def(pair)
    ref, bad = clip_path(hdrfmt, pair, ref_name), clip_path(hdrfmt, pair, bad_name)
    runs = [run_pair(a, b, label) for a, b, label in orders(pair, hdrfmt)]
    probs: List[str] = []
    for tag, rec in zip(("fwd", "swapped"), runs):
        probs += [f"[{tag}] {p}" for p in report_problems(rec, expect_winner=ref)]
        probs += [f"[{tag}] {p}" for p in _clean_stdio(rec)]
        mode = ((rec.get("json") or {}).get("comparison") or {}).get("hdr_analysis_mode")
        if ref_name.startswith("dv") and mode != "dv_aware":
            probs.append(f"[{tag}] hdr_analysis_mode={mode!r}, expected 'dv_aware' (RPU extracted and compared)")
        if not ref_name.startswith("dv") and mode not in (None, "standard"):
            probs.append(f"[{tag}] unexpected hdr_analysis_mode {mode!r}")
    if len(runs) == 2 and all(r["json"] for r in runs) and not probs:
        d = abs(ref_score(runs[0], ref) - ref_score(runs[1], ref))
        if d > MIRROR_TOL:
            probs.append(f"input-order bias: {ref_name} scored {ref_score(runs[0], ref):.1f} as video1 but "
                         f"{ref_score(runs[1], ref):.1f} as video2 (|diff|={d:.1f} > {MIRROR_TOL})")
    _print_rows([summarize(r, _NAMES) for r in runs])
    assert not probs, "\n".join(probs)


def _mirror_problems(runs: List[Dict]) -> List[str]:
    """Swapping the arguments must give the same verdict (same file wins, or tie both times)."""
    if len(runs) < 2 or not all(r["json"] for r in runs):
        return []
    probs = []
    w = [os.path.normcase(os.path.abspath(r["winner_path"])) if r["winner_path"] else "tie" for r in runs]
    if w[0] != w[1]:
        s = [summarize(r, _NAMES) for r in runs]
        probs.append(f"verdict depends on argument order: {s[0]['winner']} (stage {s[0]['decision_stage']}) "
                     f"vs {s[1]['winner']} (stage {s[1]['decision_stage']})")
    a = runs[0]["a"]
    d = abs(ref_score(runs[0], a) - ref_score(runs[1], a))
    if d > MIRROR_TOL:
        probs.append(f"scores not mirrored: {_NAMES.get(os.path.normcase(os.path.abspath(a)), a)} scored "
                     f"{ref_score(runs[0], a):.1f} first, {ref_score(runs[1], a):.1f} second (|diff|={d:.1f})")
    return probs


@pytest.mark.parametrize("pair", IDENTICAL_IDS)
def test_cross_format_identical_pixels(pair, hdrfmt):
    """DV / HDR10+ vs HDR10 with bit-identical pixels.  The winner is NOT asserted - only that the app
    does not crash, scores are finite, the verdict mirrors when the arguments are swapped and a reason
    (decision stage + rule/reasons) is reported."""
    runs = [run_pair(a, b, label) for a, b, label in orders(pair, hdrfmt)]
    rows = [summarize(r, _NAMES) for r in runs]
    probs: List[str] = []
    for tag, rec, s in zip(("fwd", "swapped"), runs, rows):
        probs += [f"[{tag}] {p}" for p in report_problems(rec)]
        probs += [f"[{tag}] {p}" for p in _clean_stdio(rec)]
        if rec["json"] and not _reason_reported(s):
            probs.append(f"[{tag}] no decision reason reported (stage={s['decision_stage']!r}, "
                         f"hard_rule={s['hard_rule']!r}, reasons={s['decision_reasons']!r}, "
                         f"demoted={s['demoted']})")
    probs += _mirror_problems(runs)
    _print_rows(rows)
    assert not probs, "\n".join(probs)


@pytest.mark.parametrize("pair", DIFFERENT_IDS)
def test_cross_format_different_quality(pair, hdrfmt):
    """Heavily compressed DV / HDR10+ vs a clean HDR10.  Records the verdict, the rule that fired and
    whether _should_demote_metadata_rule demoted it; asserts only no-crash / finite / reason reported."""
    runs = [run_pair(a, b, label) for a, b, label in orders(pair, hdrfmt)]
    rows = [summarize(r, _NAMES) for r in runs]
    _, good_name, bad_name, _, _ = pair_def(pair)
    probs: List[str] = []
    for tag, rec, s in zip(("fwd", "swapped"), runs, rows):
        probs += [f"[{tag}] {p}" for p in report_problems(rec)]
        probs += [f"[{tag}] {p}" for p in _clean_stdio(rec)]
        if rec["json"] and not _reason_reported(s):
            probs.append(f"[{tag}] no decision reason reported")
    _print_rows(rows)
    for s in rows:
        print(f"  {s['label']}: winner={s['winner']} stage={s['decision_stage']} rule={s['hard_rule'] or '-'} "
              f"demoted={s['demoted']}{(' (' + s['demoted_why'] + ')') if s['demoted'] else ''} "
              f"axis wins {s['axis_wins_a']}-{s['axis_wins_b']} mode={s['hdr_analysis_mode']} "
              f"fmt={s['fmt_a']}/{s['fmt_b']}")
    mirror = _mirror_problems(runs)
    if mirror:
        print("  (not asserted) " + "; ".join(mirror))
    assert not probs, "\n".join(probs)


@pytest.mark.parametrize("pair", DAMAGED_IDS)
def test_damaged_metadata(pair, hdrfmt):
    """RPU stripped but DV still claimed / HDR10+ removed or partial: the app must not crash or emit NaN."""
    runs = [run_pair(a, b, label) for a, b, label in orders(pair, hdrfmt)]
    rows = [summarize(r, _NAMES) for r in runs]
    probs: List[str] = []
    for tag, rec in zip(("fwd", "swapped"), runs):
        probs += [f"[{tag}] {p}" for p in report_problems(rec)]
        probs += [f"[{tag}] {p}" for p in _clean_stdio(rec)]
    _print_rows(rows)
    for r, s in zip(runs, rows):
        dv_lines = [l.strip() for l in (r["stdout"] + "\n" + r["stderr"]).splitlines()
                    if any(k in l for k in ("DV ", "Dolby", "RPU", "HDR analysis mode"))][:8]
        print(f"  {s['label']}: fmt={s['fmt_a']}/{s['fmt_b']} mode={s['hdr_analysis_mode']} "
              f"stage={s['decision_stage']} rule={s['hard_rule'] or '-'} demoted={s['demoted']}")
        for l in dv_lines:
            print(f"      | {l[:160]}")
    assert not probs, "\n".join(probs)
