"""
End-to-end accuracy tests for the real CLI (video_comparator.py).

Synthetic clips come from tools/make_test_clips.py (same content, known quality
ordering).  Every test drives the real CLI with the flags
``--fast --skip-intro 0 --skip-credits 0 --no-remux-plan`` (unless stated), so
this checks the whole pipeline: decode -> align -> metrics -> axis scoring ->
decision engine -> JSON / text / HTML report writing.

Run:   set VC_RUN_E2E=1
       conda run -n cv --no-capture-output python -m pytest tests/e2e -q -rA
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pytest

from e2e_support import (PROJECT_ROOT, assert_cli_ok, clip, e2e_resolutions, gen, needs_swap, non_finite_paths, plan,
                      run_cli, same_path, submit_cli, submit_job, tail, variants_for, work_root)

pytestmark = pytest.mark.e2e

MIRROR_TOL = 5.0      # max |score(ref, order A) - score(ref, order B)| allowed (0-100 scale)


# --------------------------------------------------------------------------- #
# shared checks
# --------------------------------------------------------------------------- #
def report_problems(rec: Dict, expect_winner: str = None, expect_ref_is: str = None) -> List[str]:
    """Return a list of human-readable problems with one CLI run (empty == all good)."""
    probs: List[str] = []
    if rec["timed_out"]:
        return [f"timed out after {rec['seconds']:.0f}s"]
    if rec["rc"] != 0:
        probs.append(f"exit code {rec['rc']}\n--- stdout tail ---\n{tail(rec['stdout'], 25)}"
                     f"\n--- stderr tail ---\n{tail(rec['stderr'], 25)}")
    if rec["json"] is None:
        probs.append(f"JSON report missing/unparseable ({rec['json_error']}) at {rec['json_path']}")
        return probs
    bad = non_finite_paths(rec["json"])
    if bad:
        probs.append(f"{len(bad)} NaN/inf values in JSON, e.g. {bad[:6]}")
    comp = rec["json"].get("comparison") or {}
    for k in ("video1_score", "video2_score"):
        v = comp.get(k)
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
            probs.append(f"comparison.{k} not finite: {v!r}")
    if comp.get("winner") not in ("video1", "video2", "tie"):
        probs.append(f"unexpected winner value {comp.get('winner')!r}")
    # the verdict must not contradict the scores printed next to it
    s1, s2, w = comp.get("video1_score"), comp.get("video2_score"), comp.get("winner")
    # An explicit tie-break / hard rule is a labelled policy decision (confidence 0 or a
    # metadata rule), not a claim that the winner has the higher measured score.
    analytical = comp.get("decision_stage") not in ("tie_break", "hard_rules", "audio_tie_break",
                                                    "equivalence_override")
    if analytical and isinstance(s1, (int, float)) and isinstance(s2, (int, float)):
        if (w == "video1" and s1 < s2) or (w == "video2" and s2 < s1):
            probs.append(f"winner {w} contradicts displayed scores ({s1:.1f} vs {s2:.1f}); "
                         f"axis wins {comp.get('video1_wins')}-{comp.get('video2_wins')}, "
                         f"class={comp.get('classification')}, stage={comp.get('decision_stage')}")
    # reports
    t = rec["text_path"]
    if not t.exists() or t.stat().st_size < 200:
        probs.append(f"text report missing/empty: {t}")
    h = rec["html_path"]
    if not h.exists() or h.stat().st_size < 500 or b"<html" not in h.read_bytes()[:4096].lower():
        probs.append(f"HTML report missing/not html: {h}")
    if expect_winner is not None and not same_path(rec["winner_path"], expect_winner):
        probs.append(f"winner is {comp.get('winner')} ({Path(rec['winner_path'] or 'tie').name}), "
                     f"expected {Path(expect_winner).name}; scores {rec['score1']} / {rec['score2']}, "
                     f"conf={rec['confidence']} class={rec['classification']} stage={rec['decision_stage']}")
    return probs


def ref_score(rec: Dict, ref_path: str) -> float:
    return rec["score1"] if same_path(rec["a"], ref_path) else rec["score2"]


def other_score(rec: Dict, ref_path: str) -> float:
    return rec["score2"] if same_path(rec["a"], ref_path) else rec["score1"]


# --------------------------------------------------------------------------- #
# 1. reference must beat every known-worse variant, in both argument orders
# --------------------------------------------------------------------------- #
def _plan_case(params, m):
    res, variant = params["case"]
    ref, bad = clip(m, res, "ref"), clip(m, res, variant)
    lab = f"{res}p ref vs {variant}"
    out = [(ref, bad, dict(label=lab))]
    if needs_swap(variant):
        out.append((bad, ref, dict(label=f"{res}p {variant} vs ref [swapped]")))
    return out


@plan(_plan_case)
def test_reference_beats_variant_both_orders(case, manifest):
    """ref > variant, regardless of argument order; scores finite; reports written; scores mirror."""
    res, variant = case
    ref, bad = clip(manifest, res, "ref"), clip(manifest, res, variant)
    fwd = run_cli(ref, bad, label=f"{res}p ref vs {variant}")
    swp = (run_cli(bad, ref, label=f"{res}p {variant} vs ref [swapped]") if needs_swap(variant) else None)

    probs = [f"[fwd] {p}" for p in report_problems(fwd, expect_winner=ref)]
    if swp is not None:
        probs += [f"[swapped] {p}" for p in report_problems(swp, expect_winner=ref)]
    if swp is not None and fwd["json"] and swp["json"] and not probs:
        d = abs(ref_score(fwd, ref) - ref_score(swp, ref))
        if d > MIRROR_TOL:
            probs.append(f"input-order bias: ref scored {ref_score(fwd, ref):.1f} as video1 but "
                         f"{ref_score(swp, ref):.1f} as video2 (|diff|={d:.1f} > {MIRROR_TOL})")
    try:
        msg = (f"\n[{res}p {variant}] fwd {fwd['seconds']:.0f}s | ref={ref_score(fwd, ref):.1f} "
               f"{variant}={other_score(fwd, ref):.1f} margin={ref_score(fwd, ref) - other_score(fwd, ref):+.1f}")
        if swp is not None:
            msg += (f" | swapped {swp['seconds']:.0f}s margin="
                    f"{ref_score(swp, ref) - other_score(swp, ref):+.1f}")
        print(msg)
    except TypeError:
        pass
    assert not probs, "\n".join(probs)


# --------------------------------------------------------------------------- #
# 2. mixed resolution: highest-res reference vs. native lower-res version
# --------------------------------------------------------------------------- #
def _mixed_res(e2e_res: List[int]) -> int:
    for r in (2160, 1440, 1080, 720):
        if r in e2e_res:
            return r
    return e2e_res[0]


def _plan_mixed(params, m):
    r = _mixed_res(e2e_resolutions())
    ref, low = clip(m, r, "ref"), clip(m, r, "lowres")
    return [(ref, low, dict(label=f"{r}p ref vs lowres")), (low, ref, dict(label=f"{r}p lowres vs ref [swapped]"))]


@plan(_plan_mixed)
def test_mixed_resolution_native_beats_downscaled(manifest):
    """e.g. 2160p reference vs the native 1080p version of the same source: higher res wins both orders."""
    r = _mixed_res(e2e_resolutions())
    ref, low = clip(manifest, r, "ref"), clip(manifest, r, "lowres")
    fwd = run_cli(ref, low, label=f"{r}p ref vs lowres")
    swp = run_cli(low, ref, label=f"{r}p lowres vs ref [swapped]")
    probs = [f"[fwd] {p}" for p in report_problems(fwd, expect_winner=ref)]
    probs += [f"[swapped] {p}" for p in report_problems(swp, expect_winner=ref)]
    if fwd["json"]:
        v1 = fwd["json"]["video1"]["metadata"]["video"]
        v2 = fwd["json"]["video2"]["metadata"]["video"]
        if (v1["width"], v1["height"]) == (v2["width"], v2["height"]):
            probs.append(f"report shows identical resolution for both files: {v1['width']}x{v1['height']}")
    assert not probs, "\n".join(probs)


# --------------------------------------------------------------------------- #
# 3. HDR10 10-bit
# --------------------------------------------------------------------------- #
def _hdr_cases() -> List[Tuple[int, str]]:
    cases = []
    for r in e2e_resolutions():
        if r in (1080, 2160):
            cases.append((r, "heavy_hdr"))
            if r == 1080 or os.environ.get("VC_E2E_FULL") == "1":
                cases.append((r, "soft_hdr"))
    return cases


def pytest_generate_tests(metafunc):  # noqa: F811  (module-level hook adds the HDR parametrisation)
    if "hdr_case" in metafunc.fixturenames:
        cases = _hdr_cases()
        metafunc.parametrize("hdr_case", cases, ids=[f"{r}p-{v}" for r, v in cases])


def _plan_hdr(params, m):
    res, variant = params["hdr_case"]
    return [(clip(m, res, "ref_hdr"), clip(m, res, variant), dict(label=f"{res}p ref_hdr vs {variant}"))]


@plan(_plan_hdr)
def test_hdr10_reference_beats_worse_hdr10(hdr_case, manifest):
    res, variant = hdr_case
    ref, bad = clip(manifest, res, "ref_hdr"), clip(manifest, res, variant)
    rec = run_cli(ref, bad, label=f"{res}p ref_hdr vs {variant}")
    probs = report_problems(rec, expect_winner=ref)
    if rec["json"]:
        for k in ("video1", "video2"):
            v = rec["json"][k]["metadata"]["video"]
            if int(v.get("bit_depth") or 0) != 10:
                probs.append(f"{k}: bit depth reported as {v.get('bit_depth')}, expected 10")
            fmt = str(v.get("hdr_format_commercial") or "")
            if "hdr" not in fmt.lower() and "pq" not in fmt.lower():
                probs.append(f"{k}: HDR10 clip detected as {fmt!r}")
    assert not probs, "\n".join(probs)


# --------------------------------------------------------------------------- #
# 4. N-way (round-robin) ranking, using the GUI's real round-robin code path
# --------------------------------------------------------------------------- #
NWAY_ORDER = ["ref", "mild", "heavy"]          # unambiguous total order
NWAY_EXTRA = ["soft"]                          # only constrained to be below ref


def _nway_res() -> int:
    for r in (720, 1080):
        if r in e2e_resolutions():
            return r
    return e2e_resolutions()[0]


def _nway_job(manifest):
    r = _nway_res()
    names = NWAY_ORDER + NWAY_EXTRA
    vids = [clip(manifest, r, n) for n in names]
    out = work_root() / f"nway_{r}p" / "nway.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    import time
    t0 = time.time()
    proc = subprocess.run([sys.executable, str(PROJECT_ROOT / "tests" / "e2e" / "nway_driver.py"), str(out)] + vids,
                          cwd=str(PROJECT_ROOT), capture_output=True, timeout=int(os.environ.get("VC_E2E_CLI_TIMEOUT", "1800")) * 4)
    return {"rc": proc.returncode, "seconds": time.time() - t0, "out": out, "names": names, "vids": vids,
            "stdout": proc.stdout.decode("utf-8", "replace"), "stderr": proc.stderr.decode("utf-8", "replace")}


def _plan_nway(params, m):
    submit_job("nway", lambda: _nway_job(m))
    return []


@plan(_plan_nway)
def test_nway_roundrobin_ranking(manifest):
    """4-way round robin (6 pairs): ref ranks first, ref > mild > heavy, soft below ref, no failed pairs."""
    job = submit_job("nway", lambda: _nway_job(manifest)).result()
    assert job["rc"] == 0, f"nway driver rc={job['rc']}\n{tail(job['stdout'], 30)}\n{tail(job['stderr'], 30)}"
    data = json.loads(job["out"].read_text(encoding="utf-8"))
    assert data["failed_pairs"] == 0, f"failed pairs: {[r for r in data['rows'] if 'error' in r]}"
    stem = {Path(v).name: n for v, n in zip(job["vids"], job["names"])}
    ranking = [(stem[r["name"]], r["points"], r["avg_score"]) for r in data["ranking"]]
    print(f"\n[nway {_nway_res()}p] {job['seconds']:.0f}s ranking: " +
          ", ".join(f"{n}={p:.1f}pts/{a:.1f}" for n, p, a in ranking))
    order = [n for n, _, _ in ranking]
    probs = []
    if order[0] != "ref":
        probs.append(f"reference not ranked first: {order}")
    pos = {n: i for i, n in enumerate(order)}
    for hi, lo in zip(NWAY_ORDER, NWAY_ORDER[1:]):
        if pos[hi] > pos[lo]:
            probs.append(f"{hi} must rank above {lo}: {order}")
    for ex in NWAY_EXTRA:
        if pos["ref"] > pos[ex]:
            probs.append(f"ref must rank above {ex}: {order}")
    for r in data["rows"]:
        for k in ("v1_score", "v2_score", "confidence"):
            if not math.isfinite(float(r.get(k, 0.0))):
                probs.append(f"non-finite {k} in pair {r['video1']} vs {r['video2']}")
    assert not probs, "\n".join(probs) + f"\nranking={ranking}"


# --------------------------------------------------------------------------- #
# 5. clips shorter than the default --skip-intro/--skip-credits (120 s + 120 s)
# --------------------------------------------------------------------------- #
NO_SKIP_FLAGS = ["--fast", "--no-remux-plan"]          # defaults: skip 120 s intro + 120 s credits


def _short_pair(m):
    c = m["short"]["clips"]
    return c["ref"]["path"], c["heavy"]["path"]


def _plan_short(params, m):
    a, b = _short_pair(m)
    return [(a, b, dict(flags=NO_SKIP_FLAGS, label="2s clip ref vs heavy (default skips)"))]


@plan(_plan_short)
def test_short_clip_with_default_skips_does_not_crash(manifest):
    """A 2 s clip is far shorter than skip-intro + skip-credits (240 s): must not crash."""
    a, b = _short_pair(manifest)
    rec = run_cli(a, b, flags=NO_SKIP_FLAGS, label="2s clip ref vs heavy (default skips)")
    probs = report_problems(rec, expect_winner=a)
    assert not probs, "\n".join(probs)


def _plan_noskip(params, m):
    r = _nway_res()
    return [(clip(m, r, "ref"), clip(m, r, "heavy"), dict(flags=NO_SKIP_FLAGS, label=f"{r}p 12s ref vs heavy (default skips)"))]


@plan(_plan_noskip)
def test_clip_shorter_than_default_skips_still_picks_reference(manifest):
    """A 12 s clip run WITHOUT --skip-* flags (defaults 120/120) must still analyse and pick the reference."""
    r = _nway_res()
    a, b = clip(manifest, r, "ref"), clip(manifest, r, "heavy")
    rec = run_cli(a, b, flags=NO_SKIP_FLAGS, label=f"{r}p 12s ref vs heavy (default skips)")
    probs = report_problems(rec, expect_winner=a)
    assert not probs, "\n".join(probs)


# --------------------------------------------------------------------------- #
# 6. unicode + spaces in input and output paths
# --------------------------------------------------------------------------- #
def _unicode_dir() -> Path:
    return work_root() / "e2e clips ✓"


def _unicode_pair(m):
    r = _nway_res()
    d = _unicode_dir()
    d.mkdir(parents=True, exist_ok=True)
    a, b = d / "vidéo 1.mkv", d / "vidéo 2 (heavy).mkv"
    for src, dst in ((clip(m, r, "ref"), a), (clip(m, r, "heavy"), b)):
        if not dst.exists():
            shutil.copy2(src, dst)
    return str(a), str(b)


def _plan_unicode(params, m):
    a, b = _unicode_pair(m)
    return [(a, b, dict(label="unicode/space path ref vs heavy", work=_unicode_dir() / "out é dir"))]


@plan(_plan_unicode)
def test_unicode_and_space_paths(manifest):
    a, b = _unicode_pair(manifest)
    rec = run_cli(a, b, label="unicode/space path ref vs heavy", work=_unicode_dir() / "out é dir")
    probs = report_problems(rec, expect_winner=a)
    assert not probs, "\n".join(probs)
