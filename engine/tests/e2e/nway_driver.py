#!/usr/bin/env python
"""
Headless driver for the app's N-way (round-robin) mode.

The GUI's round-robin dialog (video_comparator_gui.RoundRobinComparisonDialog) is
tkinter-bound, so this script builds a tiny shim object, copies the dialog's REAL
methods onto it (``_run_roundrobin_comparisons``, ``_apply_result_to_stats``,
``_generate_roundrobin_summary`` ...), stubs only the widget plumbing and runs the
exact same pair loop / scoring / ranking code the GUI runs.

    python tests/e2e/nway_driver.py OUT.json video_a.mkv video_b.mkv video_c.mkv ...

Writes OUT.json:
    {"ranking": [{"name","points","wins","losses","ties","avg_score"} ...],   # GUI order
     "rows": [...pair rows...], "failed_pairs": N, "elapsed": s}
"""
import json
import os
import sys
import threading
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import runtime_bootstrap  # noqa: E402,F401  (torch before numpy/cv2)


class _Stub:
    def config(self, *a, **k):
        pass

    def __getattr__(self, name):
        return lambda *a, **k: None


def main() -> int:
    out_path = Path(sys.argv[1])
    videos = [str(Path(v)) for v in sys.argv[2:]]
    assert len(videos) >= 3, "need at least 3 videos for an N-way run"

    from config import get_fast_config
    import video_comparator_gui as g
    from nway_runtime import (canonical_video_id, config_fingerprint, run_seed_from_inputs,
                              get_pair_cache, get_session_manager)

    cls = g.RoundRobinComparisonDialog

    class Shim:
        CACHE_SCHEMA_VERSION = cls.CACHE_SCHEMA_VERSION

        # widget plumbing -> no-ops / prints
        def after(self, ms, fn=None, *a):
            if fn:
                fn()

        def _update_ui(self, status, progress=None, detail=None):
            print(f"[ui] {status}", flush=True)

        def _append_result(self, text):
            print(text, flush=True)

    for name, fn in vars(cls).items():
        if name.startswith("__") or name in ("_update_ui", "_append_result"):
            continue
        if callable(fn) or isinstance(fn, (staticmethod, classmethod)):
            setattr(Shim, name, fn)

    cfg = get_fast_config()
    s = Shim()
    s.theme = {}
    s.config = cfg
    s.num_samples = getattr(cfg, "sample_count", 30)
    s.videos = videos
    s.results = []
    s.video_stats = {}
    s.is_running = True
    s.stop_event = threading.Event()
    s.pair_cache = get_pair_cache()
    s.session_manager = get_session_manager()
    s.cache_hits = 0
    s.failed_pairs = 0
    s.start_ts = time.time()
    s._pair_lookup = {}
    s._video_ids = []
    s._video_names = {}
    s.start_btn = _Stub()
    s.stop_btn = _Stub()
    s.results_text = _Stub()
    s.status_label = _Stub()
    s.detail_label = _Stub()
    s.progress_var = _Stub()

    s._prepare_video_identity()
    fp = config_fingerprint(cfg)
    total = len(s._video_ids) * (len(s._video_ids) - 1) // 2
    s.current_session_key = s.session_manager.make_session_key(s._video_ids, fp)
    s.run_seed = run_seed_from_inputs(s._video_ids, fp)
    s.session_manager.start(session_key=s.current_session_key, videos=s._video_ids,
                            total_pairs=total, cfg_fingerprint=fp, deterministic_seed=s.run_seed)
    s._rebuild_from_results()

    s._run_roundrobin_comparisons(0)

    ranked = sorted(s.video_stats.items(),
                    key=lambda x: (x[1]["points"], x[1]["wins"], x[1]["avg_score"]), reverse=True)
    out = {
        "ranking": [{"name": st["name"], "points": st["points"], "wins": st["wins"],
                     "losses": st["losses"], "ties": st["ties"],
                     "avg_score": st["avg_score"], "decisive_wins": st["decisive_wins"]}
                    for _, st in ranked],
        "rows": s.results,
        "failed_pairs": s.failed_pairs,
        "elapsed": time.time() - s.start_ts,
    }
    out_path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
