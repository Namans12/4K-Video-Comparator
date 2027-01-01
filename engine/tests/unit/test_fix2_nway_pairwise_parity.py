"""Round-robin must judge a pair exactly like a single pairwise run with the same settings."""
import logging
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

gui = pytest.importorskip("video_comparator_gui")
import enhanced_comparator as ec
import nway_runtime
import video_comparator as vc
from config import VideoAnalysisConfig

# Run plumbing that legitimately differs between modes; everything else must match.
PLUMBING = {"progress_callback", "cancel_event", "logger"}


class _Recorder:
    def after(self, ms, fn):
        pass


class _Stop(Exception):
    pass


def _cfg(**kw):
    base = dict(
        sample_count=22, require_alignment_for_hard_rules=True, min_alignment_confidence=0.6,
        random_seed=7, skip_intro_seconds=33.0, skip_credits_seconds=44.0, precision_mode=True,
        enable_streaming=True, cache_enabled=True, enable_gpu=False, samples_per_hour=11,
        min_samples=9, max_samples=70, auto_adjust_samples=False, enable_video_alignment=True,
        confidence_calibration=False, precision_bias_strength=0.3, enable_audio_tiebreaker=False,
        audio_tiebreak_min_gap=5.0, min_sample_adequacy=0.7,
    )
    base.update(kw)
    cfg = VideoAnalysisConfig()
    for k, v in base.items():
        setattr(cfg, k, v)
    return cfg


def _pairwise_kwargs(monkeypatch, cfg, tmp_path):
    captured = {}

    class Rec:
        def __init__(self, *a, **kw):
            captured["args"], captured["kw"] = a, kw

        def compare(self):
            raise _Stop()

    monkeypatch.setattr(vc, "EnhancedVideoComparator", Rec)
    comp = vc.MovieVideoComparator.__new__(vc.MovieVideoComparator)
    comp.video1_path = tmp_path / "v0.mkv"
    comp.video2_path = tmp_path / "v1.mkv"
    comp.logger = logging.getLogger("t")
    comp.progress_callback = None
    comp.cancel_event = threading.Event()
    comp.config = cfg
    with pytest.raises(_Stop):
        comp._compare_with_enhanced()
    return captured


def _roundrobin_kwargs(monkeypatch, cfg, tmp_path):
    captured = {}

    class Rec:
        use_gpu = False

        def __init__(self, *a, **kw):
            captured["args"], captured["kw"] = a, kw

        def compare(self):
            raise ec.ComparisonCancelled("stop")

    monkeypatch.setattr(ec, "EnhancedVideoComparator", Rec)
    d = gui.RoundRobinComparisonDialog.__new__(gui.RoundRobinComparisonDialog)
    paths = []
    for i in range(2):
        p = tmp_path / f"v{i}.mkv"
        p.write_bytes(b"x" * (10 + i))
        paths.append(str(p))
    d.videos = paths
    d.config = cfg
    d.num_samples = getattr(cfg, "sample_count", 5)   # dialog is opened with the slider value
    d.stop_event = threading.Event()
    d.pair_cache = nway_runtime.PairResultCache()
    d.session_manager = nway_runtime.NWaySessionManager()
    d.results, d.video_stats = [], {}
    d.cache_hits = d.failed_pairs = 0
    d.start_ts = 0.0
    d.run_seed = 1
    d._pair_lookup = {}
    d._prepare_video_identity()
    d._init_video_stats()
    d.current_session_key = "k"
    d.session_manager.start("k", d._video_ids, total_pairs=1, cfg_fingerprint="f",
                            deterministic_seed=1)
    d.start_btn, d.stop_btn = mock.MagicMock(), mock.MagicMock()
    d.after = _Recorder().after
    d._update_ui = lambda *a, **k: None
    d._append_result = lambda *a, **k: None
    d._generate_roundrobin_summary = lambda: None
    d._run_roundrobin_comparisons()
    return captured


def _verdict_kwargs(captured):
    return {k: v for k, v in captured["kw"].items() if k not in PLUMBING}


def test_roundrobin_passes_the_same_parameters_as_pairwise(monkeypatch, tmp_path):
    cfg = _cfg()
    pw = _verdict_kwargs(_pairwise_kwargs(monkeypatch, cfg, tmp_path))
    rr = _verdict_kwargs(_roundrobin_kwargs(monkeypatch, cfg, tmp_path))
    assert rr == pw
    # and spot-check the ones that used to differ
    assert rr["require_alignment_for_hard_rules"] is True
    assert rr["random_seed"] == 7
    assert rr["skip_start_seconds"] == 33.0 and rr["skip_end_seconds"] == 44.0
    assert rr["precision_mode"] is True and rr["num_samples"] == 22


@pytest.mark.parametrize("flag", [True, False])
def test_roundrobin_follows_the_configured_hard_rule_alignment_gate(monkeypatch, tmp_path, flag):
    """Was hard-coded False in round-robin, so a low-alignment pair could receive a
    metadata hard-rule verdict there but not in a pairwise run."""
    cfg = _cfg(require_alignment_for_hard_rules=flag)
    rr = _roundrobin_kwargs(monkeypatch, cfg, tmp_path)["kw"]
    pw = _pairwise_kwargs(monkeypatch, cfg, tmp_path)["kw"]
    assert rr["require_alignment_for_hard_rules"] is flag
    assert pw["require_alignment_for_hard_rules"] is flag


def test_roundrobin_precision_mode_follows_config(monkeypatch, tmp_path):
    cfg = _cfg(precision_mode=False)
    assert _roundrobin_kwargs(monkeypatch, cfg, tmp_path)["kw"]["precision_mode"] is False


def test_roundrobin_works_with_a_minimal_config_object(monkeypatch, tmp_path):
    """Existing stubs only define enable_streaming/cache_enabled; defaults must fill in."""
    cfg = SimpleNamespace(enable_streaming=True, cache_enabled=True)
    rr = _verdict_kwargs(_roundrobin_kwargs(monkeypatch, cfg, tmp_path))
    pw = _verdict_kwargs(_pairwise_kwargs(monkeypatch, cfg, tmp_path))
    assert rr.pop("num_samples") == 5 and pw.pop("num_samples") == 30   # slider vs config default
    assert rr == pw


def test_pair_cache_fingerprint_tracks_the_newly_shared_settings():
    a = nway_runtime.config_fingerprint(_cfg(random_seed=1))
    assert a != nway_runtime.config_fingerprint(_cfg(random_seed=2))
    assert a != nway_runtime.config_fingerprint(_cfg(random_seed=1, skip_intro_seconds=1.0))
