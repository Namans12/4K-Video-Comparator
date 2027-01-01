"""
End-to-end accuracy tests: shared fixtures and helpers.

These tests are SLOW (they encode synthetic clips with ffmpeg and run the real
CLI on them).  They only run when ``VC_RUN_E2E=1`` and ffmpeg has libx265:

    set VC_RUN_E2E=1
    conda run -n cv --no-capture-output python -m pytest tests/e2e -q -rA

Environment knobs
-----------------
VC_RUN_E2E=1               enable the suite
VC_E2E_CLIP_DIR            where generated clips are cached (see tools/make_test_clips.py)
VC_E2E_RESOLUTIONS         comma list, default "720,1080,1440,2160"
VC_E2E_DURATION            clip seconds, default 12
VC_E2E_DURATION_2160       override for 2160p only (default: same as VC_E2E_DURATION)
VC_E2E_VARIANTS            restrict per-resolution variants, e.g. "heavy,soft"
VC_E2E_FULL=1              run every variant at every resolution (default: reduced matrix for 1440p/2160p)
VC_E2E_CLI_TIMEOUT         per-CLI-run timeout in seconds, default 1800
VC_E2E_JOBS                CLI runs executed concurrently (prefetched), default 3
VC_E2E_WORK_DIR            where per-run reports go (default <clip dir>/runs)
VC_E2E_REUSE=1             reuse completed CLI runs found in the work dir (needs meta.json) instead of re-running
"""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = PROJECT_ROOT / "tools"
RESULTS_LOG: List[Dict[str, Any]] = []        # every CLI run, for the terminal summary
_RUN_CACHE: Dict[Tuple, "cf.Future"] = {}     # (a, b, flags) -> future of run record
_LOCK = threading.Lock()
_POOL: Optional[cf.ThreadPoolExecutor] = None
STD_FLAGS = ["--fast", "--skip-intro", "0", "--skip-credits", "0", "--no-remux-plan"]


# --------------------------------------------------------------------------- #
# pytest plumbing
# --------------------------------------------------------------------------- #
def pytest_configure(config):
    config.addinivalue_line(
        "markers", "e2e: slow end-to-end accuracy test (needs VC_RUN_E2E=1 and ffmpeg+libx265)")


def _load_generator():
    spec = importlib.util.spec_from_file_location("make_test_clips", TOOLS_DIR / "make_test_clips.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["make_test_clips"] = mod
    spec.loader.exec_module(mod)
    return mod


_GEN = None


def gen():
    global _GEN
    if _GEN is None:
        _GEN = _load_generator()
    return _GEN


def _skip_reason() -> Optional[str]:
    if os.environ.get("VC_RUN_E2E") != "1":
        return "set VC_RUN_E2E=1 to run the end-to-end accuracy tests"
    try:
        if not gen().have_encoder("libx265"):
            return "no ffmpeg with libx265 available"
    except Exception as exc:  # pragma: no cover
        return f"cannot probe ffmpeg: {exc}"
    return None


def pytest_collection_modifyitems(config, items):
    reason = None
    checked = False
    for item in items:
        if "e2e" not in item.keywords:
            continue
        if not checked:
            reason = _skip_reason()
            checked = True
        if reason:
            item.add_marker(pytest.mark.skip(reason=reason))


def e2e_resolutions() -> List[int]:
    raw = os.environ.get("VC_E2E_RESOLUTIONS", "720,1080,1440,2160")
    return [int(x.strip().rstrip("p")) for x in raw.split(",") if x.strip()]


ALL_VARIANTS = ["mild", "heavy", "soft", "banded", "fpsdrop", "lowres"]
# 1440p / 2160p runs are expensive (~10-20 min each): by default only the most
# discriminating variants are run there.  VC_E2E_FULL=1 runs everything everywhere.
REDUCED_VARIANTS = {1080: ["heavy", "soft", "banded", "fpsdrop", "lowres"],
                    1440: ["heavy", "lowres"], 2160: ["heavy", "soft", "lowres"]}
# the swapped-argument (input-order bias) run is only done for these variants unless VC_E2E_FULL=1
SWAP_VARIANTS = ["heavy"]


def needs_swap(variant: str) -> bool:
    return os.environ.get("VC_E2E_FULL") == "1" or variant in SWAP_VARIANTS


def variants_for(res: int) -> List[str]:
    raw = os.environ.get("VC_E2E_VARIANTS")
    if raw:
        return [x.strip() for x in raw.split(",") if x.strip()]
    if os.environ.get("VC_E2E_FULL") == "1":
        return list(ALL_VARIANTS)
    return list(REDUCED_VARIANTS.get(res, ALL_VARIANTS))


def pytest_generate_tests(metafunc):
    """Parametrise ``case`` = (res, variant) from env knobs."""
    if "case" in metafunc.fixturenames:
        cases = [(r, v) for r in e2e_resolutions() for v in variants_for(r)]
        metafunc.parametrize("case", cases, ids=[f"{r}p-{v}" for r, v in cases])
    if "res" in metafunc.fixturenames and "case" not in metafunc.fixturenames:
        metafunc.parametrize("res", e2e_resolutions(), ids=lambda r: f"{r}p")


# --------------------------------------------------------------------------- #
# clips
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="session")
def manifest() -> dict:
    g = gen()
    dur = float(os.environ.get("VC_E2E_DURATION", "12"))
    dmap = {}
    if os.environ.get("VC_E2E_DURATION_2160"):
        dmap[2160] = float(os.environ["VC_E2E_DURATION_2160"])
    from filelock import FileLock
    out_dir = g.clip_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(str(out_dir / "generate.lock"), timeout=6 * 3600):
        return g.ensure_clips(resolutions=tuple(e2e_resolutions()), duration=dur, duration_map=dmap,
                              log=lambda *a, **k: print(*a, **k, file=sys.stderr))


def clip(manifest: dict, res: int, name: str) -> str:
    try:
        return manifest["resolutions"][str(res)]["clips"][name]["path"]
    except KeyError:
        pytest.skip(f"clip {res}p/{name} not generated")


# --------------------------------------------------------------------------- #
# running the CLI (thread pool + prefetch)
# --------------------------------------------------------------------------- #
def cli_timeout() -> int:
    return int(os.environ.get("VC_E2E_CLI_TIMEOUT", "1800"))


def work_root() -> Path:
    env = os.environ.get("VC_E2E_WORK_DIR")
    return Path(env) if env else Path(os.environ.get("VC_E2E_CLIP_DIR") or gen().DEFAULT_CLIP_DIR) / "runs"


def _pool() -> cf.ThreadPoolExecutor:
    global _POOL
    if _POOL is None:
        _POOL = cf.ThreadPoolExecutor(max_workers=max(1, int(os.environ.get("VC_E2E_JOBS", "3"))))
    return _POOL


_START_LOCK = threading.Lock()   # `conda run` races on its temp files if launched simultaneously
_LAST_START = [0.0]


def _reuse_enabled() -> bool:
    return os.environ.get("VC_E2E_REUSE") == "1"


def _execute(a: str, b: str, work: Path, flags: List[str], label: str,
             env_extra: Optional[Dict[str, str]]) -> Dict[str, Any]:
    work.mkdir(parents=True, exist_ok=True)
    out_json = work / "report.json"
    out_txt = work / "report.txt"
    reports_dir = work / "reports"             # where the HTML report goes (see bug notes)
    reports_dir.mkdir(exist_ok=True)
    cmd = [sys.executable, str(PROJECT_ROOT / "video_comparator.py"), a, b,
           "--output-json", str(out_json), "--output-text", str(out_txt)] + flags
    env = dict(os.environ)
    env["VIDEO_COMPARATOR_REPORTS_DIR"] = str(reports_dir)
    if env_extra:
        env.update(env_extra)
    meta_path = work / "meta.json"
    if _reuse_enabled() and meta_path.exists() and out_json.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        rc, secs, timed_out = meta["rc"], meta["seconds"], meta["timed_out"]
        so = (work / "stdout.log").read_bytes() if (work / "stdout.log").exists() else b""
        se = (work / "stderr.log").read_bytes() if (work / "stderr.log").exists() else b""
    else:
        t0 = time.time()
        try:
            proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, env=env,
                                  timeout=cli_timeout())
            rc, so, se = proc.returncode, proc.stdout, proc.stderr
            timed_out = False
        except subprocess.TimeoutExpired as exc:
            rc, so, se = -999, exc.stdout or b"", exc.stderr or b""
            timed_out = True
        secs = time.time() - t0
        meta_path.write_text(json.dumps({"rc": rc, "seconds": secs, "timed_out": timed_out}), encoding="utf-8")

    def dec(x) -> str:
        return x.decode("utf-8", errors="replace") if isinstance(x, (bytes, bytearray)) else str(x or "")

    rec: Dict[str, Any] = {
        "label": label or f"{Path(a).name} vs {Path(b).name}",
        "a": a, "b": b, "cmd": cmd, "rc": rc, "seconds": secs, "timed_out": timed_out,
        "stdout": dec(so), "stderr": dec(se), "work": work,
        "json_path": out_json, "text_path": out_txt,
        "html_path": reports_dir / "comparison_report.html",
        "json": None, "json_error": None,
    }
    # HTML report location differs between app versions: next to --output-json (current CLI,
    # <json stem>.html) or <VIDEO_COMPARATOR_REPORTS_DIR>/comparison_report.html (older CLI).
    for cand in (out_json.with_suffix(".html"), reports_dir / "comparison_report.html"):
        if cand.exists():
            rec["html_path"] = cand
            break
    if out_json.exists():
        try:
            rec["json"] = json.loads(out_json.read_text(encoding="utf-8"))
        except Exception as exc:
            rec["json_error"] = repr(exc)
    comp = (rec["json"] or {}).get("comparison") or {}
    rec["winner_key"] = comp.get("winner")
    rec["score1"] = comp.get("video1_score")
    rec["score2"] = comp.get("video2_score")
    rec["confidence"] = comp.get("confidence")
    rec["classification"] = comp.get("classification")
    rec["decision_stage"] = comp.get("decision_stage")
    rec["winner_path"] = (a if rec["winner_key"] == "video1" else
                          b if rec["winner_key"] == "video2" else None)
    with _LOCK:
        RESULTS_LOG.append({k: rec[k] for k in ("label", "rc", "seconds", "winner_key", "score1", "score2",
                                                 "confidence", "classification", "decision_stage")})
    # persist full stdout/stderr next to the reports for post-mortems
    try:
        (work / "stdout.log").write_text(rec["stdout"], encoding="utf-8")
        (work / "stderr.log").write_text(rec["stderr"], encoding="utf-8")
    except Exception:
        pass
    return rec


def submit_cli(a: str, b: str, *, flags: Optional[List[str]] = None, label: str = "",
               work: Optional[Path] = None, env_extra: Optional[Dict[str, str]] = None) -> "cf.Future":
    """Queue (idempotently) ``video_comparator.py a b`` on the worker pool; returns a Future."""
    flags = list(STD_FLAGS if flags is None else flags)
    key = (os.path.normcase(a), os.path.normcase(b), tuple(flags))
    with _LOCK:
        fut = _RUN_CACHE.get(key)
        if fut is not None:
            return fut
        if work is None:
            tag = hashlib.sha1(repr(key).encode()).hexdigest()[:8]
            slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{Path(a).stem}__vs__{Path(b).stem}")[:80]
            work = work_root() / f"{slug}_{tag}"
        if work.exists() and not _reuse_enabled():
            shutil.rmtree(work, ignore_errors=True)

        def job():
            # stagger process starts by >= 6 s (conda run temp-file race)
            with _START_LOCK:
                wait = 6.0 - (time.time() - _LAST_START[0])
                if wait > 0:
                    time.sleep(wait)
                _LAST_START[0] = time.time()
            return _execute(a, b, work, flags, label, env_extra)

        fut = _pool().submit(job)
        _RUN_CACHE[key] = fut
        return fut


def run_cli(a: str, b: str, **kw) -> Dict[str, Any]:
    return submit_cli(a, b, **kw).result()


def plan(fn):
    """Decorator: ``fn(params, manifest) -> [(a, b, kwargs_for_submit_cli), ...]`` for prefetching."""
    def deco(test_fn):
        test_fn._e2e_plan = fn
        return test_fn
    return deco


@pytest.fixture(scope="session", autouse=True)
def _prefetch(request):
    """Queue every CLI run needed by the SELECTED tests up-front so they execute concurrently."""
    if _skip_reason():
        return
    needed = [it for it in request.session.items if "e2e" in it.keywords
              and getattr(getattr(it, "function", None), "_e2e_plan", None)]
    if not needed:
        return
    m = request.getfixturevalue("manifest")
    for it in needed:
        params = dict(getattr(getattr(it, "callspec", None), "params", {}) or {})
        try:
            for a, b, kw in it.function._e2e_plan(params, m):
                submit_cli(a, b, **kw)
        except pytest.skip.Exception:
            pass
        except Exception as exc:  # planning must never break the run
            print(f"[prefetch] plan failed for {it.nodeid}: {exc!r}", file=sys.stderr)


# --------------------------------------------------------------------------- #
# assertion helpers
# --------------------------------------------------------------------------- #
def tail(text: str, n: int = 40) -> str:
    return "\n".join(text.splitlines()[-n:])


def assert_cli_ok(rec: Dict[str, Any]) -> None:
    assert not rec["timed_out"], f"CLI timed out after {cli_timeout()}s: {rec['label']}"
    assert rec["rc"] == 0, (f"CLI exit code {rec['rc']} for {rec['label']}\n"
                            f"--- stdout tail ---\n{tail(rec['stdout'])}\n"
                            f"--- stderr tail ---\n{tail(rec['stderr'])}")
    assert rec["json"] is not None, f"JSON report missing/unparseable: {rec['json_error']}"


def non_finite_paths(obj: Any, prefix: str = "") -> List[str]:
    """Return JSON-paths of NaN/inf floats anywhere in ``obj``."""
    bad: List[str] = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append(prefix or "<root>")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad += non_finite_paths(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            bad += non_finite_paths(v, f"{prefix}[{i}]")
    return bad


def same_path(p: Optional[str], q: Optional[str]) -> bool:
    return p is not None and q is not None and os.path.normcase(os.path.abspath(p)) == os.path.normcase(os.path.abspath(q))


# --------------------------------------------------------------------------- #
# terminal summary: per-case timing + score margins
# --------------------------------------------------------------------------- #
def pytest_terminal_summary(terminalreporter, exitstatus, config):
    if not RESULTS_LOG:
        return
    tr = terminalreporter
    tr.section("e2e CLI runs (runtime / verdict / score margin)")
    tr.write_line(f"{'run':<58} {'rc':>3} {'sec':>7} {'winner':>7} {'s1':>7} {'s2':>7} {'margin':>7}  conf/class/stage")
    nan = float("nan")
    for r in RESULTS_LOG:
        s1, s2 = r["score1"], r["score2"]
        margin = (s1 - s2) if isinstance(s1, (int, float)) and isinstance(s2, (int, float)) else nan
        tr.write_line(
            f"{r['label'][:58]:<58} {r['rc']:>3} {r['seconds']:>7.1f} {str(r['winner_key']):>7} "
            f"{(s1 if s1 is not None else nan):>7.1f} {(s2 if s2 is not None else nan):>7.1f} "
            f"{margin:>7.1f}  {r['confidence']}/{r['classification']}/{r['decision_stage']}")
    try:
        out = work_root().parent / "e2e_runs.json"
        out.write_text(json.dumps(RESULTS_LOG, indent=2, default=str), encoding="utf-8")
        tr.write_line(f"(run log written to {out})")
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# generic background jobs (used for the N-way driver)
# --------------------------------------------------------------------------- #
_JOBS: Dict[str, "cf.Future"] = {}


def submit_job(name: str, fn) -> "cf.Future":
    with _LOCK:
        fut = _JOBS.get(name)
        if fut is None:
            fut = _JOBS[name] = _pool().submit(fn)
        return fut
