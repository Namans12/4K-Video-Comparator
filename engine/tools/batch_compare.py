#!/usr/bin/env python3
"""Run many pairwise comparisons one after another, unattended and resumable.

    python tools/batch_compare.py jobs.json --out D:\\reports\\batch [--accurate] [--no-remux-plan]

jobs.json is a list of groups; every pair inside a group is compared (round robin):

    [{"group": "Dune", "files": {"BEN": "E:\\\\a.mp4", "FRAME": "E:\\\\b.mkv"}},
     {"group": "Avatar", "files": {"BYNDR": "...", "SUPPLY": "...", "REMUX": "..."}}]

A pair whose JSON report already exists is skipped, so the run can be stopped and started again.
Progress goes to <out>\\progress.log; every pair gets <group>\\<A>_vs_<B>.json/.txt/.html/.log.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _verdict(c: dict) -> str:
    """One progress-log line for a finished pair; a score that was not measured says so (never a crash)."""
    def score(v):
        try:
            f = float(v)
        except (TypeError, ValueError):
            return "not measured"
        return f"{f:.1f}" if f == f else "not measured"
    return f"winner={c['winner']} {score(c.get('video1_score'))}/{score(c.get('video2_score'))} {c.get('classification', '')}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jobs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--accurate", action="store_true")
    ap.add_argument("--no-remux-plan", action="store_true")
    ap.add_argument("--only", help="run only this group")
    args = ap.parse_args()

    groups = json.load(open(args.jobs, encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    progress = out / "progress.log"
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")

    def note(msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(progress, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    pairs = []
    for g in groups:
        if args.only and g["group"] != args.only:
            continue
        names = list(g["files"])
        for a, b in itertools.combinations(names, 2):
            pairs.append((g["group"], a, b, g["files"][a], g["files"][b]))
    note(f"{len(pairs)} pair(s) queued")
    failed = 0
    for i, (group, a, b, fa, fb) in enumerate(pairs, 1):
        d = out / group
        d.mkdir(parents=True, exist_ok=True)
        base = d / f"{a}_vs_{b}"
        if base.with_suffix(".json").exists():
            note(f"[{i}/{len(pairs)}] {group}: {a} vs {b} - already done, skipped")
            continue
        missing = [p for p in (fa, fb) if not os.path.exists(p)]
        if missing:
            note(f"[{i}/{len(pairs)}] {group}: {a} vs {b} - MISSING FILE {missing}")
            failed += 1
            continue
        cmd = [sys.executable, str(ROOT / "video_comparator.py"), fa, fb,
               "--output-json", str(base.with_suffix(".json")), "--output-text", str(base.with_suffix(".txt")),
               "--output-html", str(base.with_suffix(".html"))]
        if args.accurate:
            cmd.append("--accurate")
        if args.no_remux_plan:
            cmd.append("--no-remux-plan")
        t0 = time.time()
        note(f"[{i}/{len(pairs)}] {group}: {a} vs {b} - started")
        with open(base.with_suffix(".log"), "w", encoding="utf-8") as lg:
            rc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=lg, stderr=subprocess.STDOUT).returncode
        ok = base.with_suffix(".json").exists()
        verdict = ""
        if ok:
            try:
                c = json.load(open(base.with_suffix(".json"), encoding="utf-8"))["comparison"]
                verdict = _verdict(c)
            except Exception:
                verdict = "(report unreadable)"
        if not ok:
            failed += 1
        note(f"[{i}/{len(pairs)}] {group}: {a} vs {b} - {'done' if ok else 'FAILED'} exit {rc} in {(time.time() - t0) / 60:.1f} min {verdict}")
    note(f"finished, {failed} failure(s)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
