"""Regression tests for GUI threading / cancellation fixes in video_comparator_gui.py.

No Tk root is created: the GUI classes are driven through ``__new__`` stubs and
MagicMock ``self`` objects, exactly as test_nway_roundrobin_behavior.py does.
"""
import sys
import threading
import types
from types import SimpleNamespace
from unittest import mock

import pytest

gui = pytest.importorskip("video_comparator_gui")
import enhanced_comparator as ec
import nway_runtime


class _Recorder:
    """Stands in for a Tk widget: records every after() callback instead of running Tk."""

    def __init__(self):
        self.scheduled = []

    def after(self, ms, fn):
        self.scheduled.append(fn)

    def run_all(self):
        for fn in list(self.scheduled):
            fn()
        self.scheduled.clear()


# ------------------------------------------------------------------ _safe_after

def test_safe_after_swallows_destroyed_widget_errors():
    class Dead:
        def after(self, ms, fn):
            raise gui.tk.TclError("application has been destroyed")

    class NoLoop:
        def after(self, ms, fn):
            raise RuntimeError("main thread is not in main loop")

    gui._safe_after(Dead(), 0, lambda: None)
    gui._safe_after(NoLoop(), 0, lambda: None)


def test_safe_after_still_schedules_normally():
    rec = _Recorder()
    gui._safe_after(rec, 0, lambda: None)
    assert len(rec.scheduled) == 1


def test_safe_after_does_not_hide_programming_errors():
    class Broken:
        def after(self, ms, fn):
            raise ValueError("bug")

    with pytest.raises(ValueError):
        gui._safe_after(Broken(), 0, lambda: None)


# --------------------------------------------- main window: snapshots + cancellation

def _gui_stub():
    g = gui.VideoComparatorGUI.__new__(gui.VideoComparatorGUI)
    g.root = _Recorder()
    g.stop_event = threading.Event()
    g._running_lock = threading.Lock()
    g.finished = []
    g.finish_comparison = lambda **kw: g.finished.append(kw)
    g.display_error = lambda msg: g.finished.append({"error": msg})
    g.display_results = lambda *a, **k: g.finished.append({"results": True})
    # If the worker touched these Tk variables it would crash: they are None here.
    g.video1_path = None
    g.video2_path = None
    g.get_config = lambda: (_ for _ in ()).throw(AssertionError("worker read Tk state via get_config()"))
    return g


def test_run_comparison_uses_main_thread_snapshots_and_passes_cancel_event(monkeypatch):
    g = _gui_stub()
    made = {}

    class FakeComparator:
        def __init__(self, **kw):
            made.update(kw)

        def compare_videos(self):
            raise gui.ComparisonCancelled("stop")

    monkeypatch.setattr(gui, "MovieVideoComparator", FakeComparator)
    cfg = object()
    g.run_comparison(cfg, "C:/a b/one.mkv", "C:/c/two.mkv")
    g.root.run_all()

    assert made["video1_path"] == "C:/a b/one.mkv"
    assert made["video2_path"] == "C:/c/two.mkv"
    assert made["config"] is cfg
    assert made["cancel_event"] is g.stop_event
    # A user cancel is "stopped", not an error dialog
    assert g.finished == [{"stopped": True}]


def test_run_comparison_error_path_still_reports_error(monkeypatch):
    g = _gui_stub()

    class Boom:
        def __init__(self, **kw):
            pass

        def compare_videos(self):
            raise RuntimeError("decoder exploded")

    monkeypatch.setattr(gui, "MovieVideoComparator", Boom)
    g.run_comparison(object(), "a", "b")
    g.root.run_all()
    assert len(g.finished) == 1 and "decoder exploded" in g.finished[0]["error"]


def test_run_comparison_stop_after_compare_skips_remux_and_report(monkeypatch):
    g = _gui_stub()
    calls = []

    class FakeComparator:
        def __init__(self, **kw):
            pass

        def compare_videos(self):
            g.stop_event.set()  # user pressed Stop right as the analysis ended
            return {"comparison": {}}

        def generate_remux_plan(self, **kw):
            calls.append("remux")

        def save_report(self):
            calls.append("save")

        def generate_text_report(self):
            calls.append("text")

    monkeypatch.setattr(gui, "MovieVideoComparator", FakeComparator)
    g.run_comparison(object(), "a", "b")
    g.root.run_all()
    assert calls == []
    assert g.finished == [{"stopped": True}]


def test_start_comparison_snapshots_tk_state_before_starting_worker(monkeypatch):
    g = mock.MagicMock()
    g._running_lock = threading.Lock()
    g.is_running = False
    g.stop_event = threading.Event()
    g.validate_inputs.return_value = True
    sentinel_cfg = object()
    g.get_config.return_value = sentinel_cfg
    g.video1_path.get.return_value = "v1.mkv"
    g.video2_path.get.return_value = "v2.mkv"
    g.mode_var.get.return_value = "default"
    started = {}

    class FakeThread:
        def __init__(self, target=None, args=(), daemon=None, **kw):
            started["target"] = target
            started["args"] = args

        def start(self):
            started["started"] = True

    monkeypatch.setattr(gui.threading, "Thread", FakeThread)
    gui.VideoComparatorGUI.start_comparison(g)
    assert started["args"] == (sentinel_cfg, "v1.mkv", "v2.mkv")
    assert started["target"] == g.run_comparison
    assert started["started"] is True


def test_stop_comparison_closes_live_magnet_response():
    g = mock.MagicMock()
    g.is_running = True
    g.stop_event = threading.Event()
    resp = mock.MagicMock()
    g._active_response = resp
    gui.VideoComparatorGUI.stop_comparison(g)
    assert g.stop_event.is_set()
    resp.close.assert_called_once()


def _fake_requests(lines):
    class Resp:
        status_code = 200
        text = ""

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def iter_lines(self, decode_unicode=True):
            return iter(lines)

        def close(self):
            pass

    mod = types.ModuleType("requests")
    mod.post = lambda *a, **k: Resp()
    return mod


def test_magnet_stream_closed_without_result_is_reported_as_error(monkeypatch):
    """Server dropped the SSE stream with no result/error event: the GUI used to return
    silently and stay in the 'running' state forever."""
    g = _gui_stub()
    g.api_url_var = g.api_key_var = g.magnet1_var = g.magnet2_var = None  # must not be read
    monkeypatch.setitem(sys.modules, "requests", _fake_requests(['data: {"type": "progress", "percent": 5, "message": "x"}']))
    g.progress_bar = mock.MagicMock()
    g.run_magnet_comparison("http://localhost:8000", "", "magnet:?a", "magnet:?b")
    g.root.run_all()
    assert len(g.finished) == 1 and "closed the connection" in g.finished[0]["error"]


def test_magnet_stop_ends_in_stopped_state_not_error(monkeypatch):
    g = _gui_stub()
    g.stop_event.set()
    monkeypatch.setitem(sys.modules, "requests", _fake_requests(['data: {"type": "progress", "percent": 5, "message": "x"}']))
    g.progress_bar = mock.MagicMock()
    g.run_magnet_comparison("http://localhost:8000", "", "m1", "m2")
    g.root.run_all()
    assert g.finished == [{"stopped": True}]


# ------------------------------------------------------------- round-robin dialog

def _rr_stub(tmp_path, n=2):
    d = gui.RoundRobinComparisonDialog.__new__(gui.RoundRobinComparisonDialog)
    paths = []
    for i in range(n):
        p = tmp_path / f"v{i}.mkv"
        if not p.exists():  # re-created stubs must see the SAME files (same size+mtime)
            p.write_bytes(b"x" * (10 + i))
        paths.append(str(p))
    d.videos = paths
    d.config = SimpleNamespace(enable_streaming=True, cache_enabled=True)
    d.num_samples = 5
    d.stop_event = threading.Event()
    d.pair_cache = nway_runtime.PairResultCache()
    d.session_manager = nway_runtime.NWaySessionManager()
    d.results = []
    d.video_stats = {}
    d.cache_hits = 0
    d.failed_pairs = 0
    d.start_ts = 0.0
    d.run_seed = 1
    d._pair_lookup = {}
    d._prepare_video_identity()
    d._init_video_stats()
    d.current_session_key = "k"
    d.session_manager.start("k", d._video_ids, total_pairs=n * (n - 1) // 2,
                            cfg_fingerprint="f", deterministic_seed=1)
    d.start_btn = mock.MagicMock()
    d.stop_btn = mock.MagicMock()
    d._rec = _Recorder()
    d.after = d._rec.after
    d.ui_log = []
    d._update_ui = lambda status, progress=None, detail=None: d.ui_log.append(status)
    d._append_result = lambda text: d.ui_log.append(text)
    d._generate_roundrobin_summary = lambda: d.ui_log.append("SUMMARY")
    return d


def _fake_result(winner="video1"):
    meta = SimpleNamespace(audio_codec="AC3", audio_channels=6, audio_bitrate_kbps=640)
    return SimpleNamespace(
        winner=winner, classification="soft_preference", decision_stage="weighted_scoring",
        confidence=61.0, video1_score=60.0, video2_score=40.0, hard_rule_applied="",
        decision_confidence_reason="", alignment_confidence=0.9, hdr_analysis_mode="standard",
        video1_metadata=meta, video2_metadata=meta)


def test_roundrobin_stop_aborts_pair_without_retry_or_failure(monkeypatch, tmp_path):
    d = _rr_stub(tmp_path)
    ctor = []

    class Cancelling:
        use_gpu = False

        def __init__(self, *a, **kw):
            ctor.append(kw)

        def compare(self):
            raise ec.ComparisonCancelled("stop")

    monkeypatch.setattr(ec, "EnhancedVideoComparator", Cancelling)
    d._run_roundrobin_comparisons()
    assert len(ctor) == 1, "a cancelled pair must not be retried"
    assert ctor[0]["cancel_event"] is d.stop_event
    assert d.failed_pairs == 0
    assert d.results == []
    assert "SUMMARY" in d.ui_log
    assert not any("Error" in str(m) for m in d.ui_log)


def test_roundrobin_cache_is_invalidated_when_a_file_is_replaced(monkeypatch, tmp_path):
    """Re-encoding a file in place (same path) used to be answered from the cached verdict."""
    runs = []

    class Ok:
        use_gpu = False

        def __init__(self, *a, **kw):
            runs.append(1)

        def compare(self):
            return _fake_result()

    monkeypatch.setattr(ec, "EnhancedVideoComparator", Ok)

    d = _rr_stub(tmp_path)
    d._run_roundrobin_comparisons()
    assert len(runs) == 1 and d.cache_hits == 0

    # Same files, same config -> cache hit
    d2 = _rr_stub(tmp_path)
    d2.pair_cache = d.pair_cache
    d2._run_roundrobin_comparisons()
    assert len(runs) == 1 and d2.cache_hits == 1

    # Replace one file in place -> must recompute
    changed = tmp_path / "v1.mkv"
    changed.write_bytes(b"y" * 5000)
    d3 = _rr_stub(tmp_path)
    d3.pair_cache = d.pair_cache
    d3._run_roundrobin_comparisons()
    assert len(runs) == 2 and d3.cache_hits == 0


def test_roundrobin_resume_retries_failed_pairs(monkeypatch, tmp_path):
    d = _rr_stub(tmp_path, n=3)
    v0, v1, v2 = d._video_ids
    ok_row = {"pair_key": nway_runtime.canonical_pair_key(v0, v1), "video1_id": v0, "video2_id": v1,
              "winner": "video1", "classification": "soft_preference", "confidence": 60.0,
              "v1_score": 60.0, "v2_score": 40.0}
    bad_row = {"pair_key": nway_runtime.canonical_pair_key(v0, v2), "video1_id": v0, "video2_id": v2,
               "winner": "tie", "classification": "error", "error": "boom"}
    existing = d.session_manager.get("k")
    existing.pair_results = [ok_row, bad_row]
    d.session_manager.get("k").completed = False

    fp = d._run_fingerprint()
    skey = d.session_manager.make_session_key(d._video_ids, fp)
    d.session_manager._sessions = {skey: existing}

    g = mock.MagicMock()
    g.videos = d.videos
    g.config = d.config
    g.session_manager = d.session_manager
    g.stop_event = threading.Event()
    g._run_preflight.return_value = True
    g._video_ids = d._video_ids
    g._run_fingerprint.return_value = fp
    g.results = []
    monkeypatch.setattr(gui.messagebox, "askyesnocancel", lambda *a, **k: True)
    started = {}

    class FakeThread:
        def __init__(self, target=None, args=(), **kw):
            started["args"] = args

        def start(self):
            pass

    monkeypatch.setattr(gui.threading, "Thread", FakeThread)
    gui.RoundRobinComparisonDialog._start_roundrobin(g)
    assert [r["pair_key"] for r in g.results] == [ok_row["pair_key"]], "failed pair must be retried"
    assert started["args"] == (1,)


def test_roundrobin_close_stops_worker():
    d = gui.RoundRobinComparisonDialog.__new__(gui.RoundRobinComparisonDialog)
    d.stop_event = threading.Event()
    destroyed = []
    d.destroy = lambda: destroyed.append(1)
    d._on_close()
    assert d.stop_event.is_set() and destroyed == [1]


def test_vmaf_close_stops_worker():
    d = gui.VMAFComparisonDialog.__new__(gui.VMAFComparisonDialog)
    d.stop_event = threading.Event()
    destroyed = []
    d.destroy = lambda: destroyed.append(1)
    d._on_close()
    assert d.stop_event.is_set() and destroyed == [1]


# ------------------------------------------------------- runtime degradation warnings

def test_gui_surfaces_runtime_warnings_through_the_thread_safe_queue(monkeypatch):
    import queue
    g = gui.VideoComparatorGUI.__new__(gui.VideoComparatorGUI)
    g.message_queue = queue.Queue()
    g.status_label = mock.MagicMock()
    g.theme = SimpleNamespace(get=lambda k: "#fff")
    calls = []
    monkeypatch.setattr(
        gui.runtime_bootstrap, "warn_if_degraded",
        lambda logger=None, report=None: calls.append(logger) or ["OpenCV is CPU-only", "torch failed to load"])
    g._report_runtime_warnings()
    assert len(calls) == 1
    queued = [g.message_queue.get_nowait() for _ in range(2)]
    assert queued == ["⚠ OpenCV is CPU-only", "⚠ torch failed to load"]
    g.status_label.config.assert_called_once()


def test_gui_runtime_warning_failure_never_breaks_startup(monkeypatch):
    import queue
    g = gui.VideoComparatorGUI.__new__(gui.VideoComparatorGUI)
    g.message_queue = queue.Queue()

    def boom(*a, **k):
        raise RuntimeError("probe failed")

    monkeypatch.setattr(gui.runtime_bootstrap, "warn_if_degraded", boom)
    g._report_runtime_warnings()  # must not raise
    assert g.message_queue.empty()
