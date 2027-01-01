#!/usr/bin/env python3
"""
In-memory runtime helpers for N-way (round-robin) comparisons.
"""

from __future__ import annotations

import runtime_bootstrap  # noqa: F401  (MUST be first: loads torch before numpy/cv2/scipy)
from dataclasses import dataclass, field
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import hashlib
import time


def canonical_video_id(path: str) -> str:
    """Return a stable canonical video id for comparisons."""
    return str(Path(path).resolve()).lower()


def canonical_pair_key(video1: str, video2: str) -> str:
    """Order-independent key for a pair of videos."""
    a, b = sorted([canonical_video_id(video1), canonical_video_id(video2)])
    return f"{a}||{b}"


def file_signature(path: str) -> str:
    """Cheap identity of a file's CONTENT version: size + mtime (ns)."""
    try:
        st = Path(path).stat()
        return f"{st.st_size}:{st.st_mtime_ns}"
    except OSError:
        return "missing"


def files_signature(paths: List[str]) -> str:
    """Order-independent short digest of the (path, size, mtime) of every input file."""
    parts = sorted(f"{canonical_video_id(p)}={file_signature(p)}" for p in paths)
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:12]


def pair_cache_key(schema: str, video1: str, video2: str, cfg_fingerprint: str) -> str:
    """
    Cache key for one pair result.

    Includes each file's size+mtime: the old key was just the two paths + config, so
    re-encoding a file in place (same name) within the cache TTL silently served the
    previous encode's verdict as a "cache hit".
    """
    (id_a, sig_a), (id_b, sig_b) = sorted(
        (canonical_video_id(p), file_signature(p)) for p in (video1, video2)
    )
    return f"{schema}|{id_a}={sig_a}||{id_b}={sig_b}|{cfg_fingerprint}"


def config_fingerprint(config: Any) -> str:
    """Build a stable fingerprint from config fields that impact N-way results."""
    fields = {
        "sample_count": getattr(config, "sample_count", 30),
        "enable_streaming": getattr(config, "enable_streaming", True),
        "cache_enabled": getattr(config, "cache_enabled", True),
        "precision_mode": getattr(config, "precision_mode", True),
        "min_alignment_confidence": getattr(config, "min_alignment_confidence", 0.75),
        "require_alignment_for_hard_rules": getattr(config, "require_alignment_for_hard_rules", True),
        "confidence_calibration": getattr(config, "confidence_calibration", True),
        "precision_bias_strength": getattr(config, "precision_bias_strength", 0.6),
        "enable_audio_tiebreaker": getattr(config, "enable_audio_tiebreaker", True),
        "audio_tiebreak_min_gap": getattr(config, "audio_tiebreak_min_gap", 12.0),
        "samples_per_hour": getattr(config, "samples_per_hour", 25),
        "enable_video_alignment": getattr(config, "enable_video_alignment", True),
        "auto_adjust_samples": getattr(config, "auto_adjust_samples", True),
        "min_sample_adequacy": getattr(config, "min_sample_adequacy", 0.8),
        "min_samples": getattr(config, "min_samples", 15),
        "max_samples": getattr(config, "max_samples", 100),
        "enable_gpu": getattr(config, "enable_gpu", True),
        # Pairs now use the same sampling/seed settings as a pairwise run, so these
        # change a pair's result and must change its cache key.
        "random_seed": getattr(config, "random_seed", None),
        "skip_intro_seconds": getattr(config, "skip_intro_seconds", None),
        "skip_credits_seconds": getattr(config, "skip_credits_seconds", None),
    }
    payload = "|".join(f"{k}={fields[k]}" for k in sorted(fields))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def run_seed_from_inputs(video_ids: List[str], cfg_fingerprint: str) -> int:
    """Deterministic base seed for one N-way run configuration."""
    payload = "||".join(sorted(video_ids)) + f"||{cfg_fingerprint}"
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8], 16)


def pair_seed(run_seed: int, pair_key: str) -> int:
    """Derive deterministic seed per pair."""
    payload = f"{run_seed}|{pair_key}"
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8], 16)


@dataclass
class CacheEntry:
    result: Dict[str, Any]
    created_at: float = field(default_factory=time.time)
    last_access: float = field(default_factory=time.time)


class PairResultCache:
    """Small in-memory LRU cache for pair comparison results."""

    def __init__(self, max_entries: int = 256, ttl_seconds: int = 3600):
        self.max_entries = max(1, int(max_entries))
        self.ttl_seconds = max(1, int(ttl_seconds))
        self._store: "OrderedDict[str, CacheEntry]" = OrderedDict()

    def _is_expired(self, entry: CacheEntry) -> bool:
        return (time.time() - entry.created_at) > self.ttl_seconds

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        entry = self._store.get(key)
        if entry is None:
            return None
        if self._is_expired(entry):
            self._store.pop(key, None)
            return None
        entry.last_access = time.time()
        self._store.move_to_end(key)
        return dict(entry.result)

    def set(self, key: str, result: Dict[str, Any]) -> None:
        self._store[key] = CacheEntry(result=dict(result))
        self._store.move_to_end(key)
        while len(self._store) > self.max_entries:
            self._store.popitem(last=False)

    def clear(self) -> None:
        self._store.clear()


@dataclass
class NWaySessionState:
    run_id: str
    session_key: str
    videos: List[str]
    total_pairs: int
    config_fingerprint: str
    deterministic_seed: int
    started_at: float = field(default_factory=time.time)
    last_updated: float = field(default_factory=time.time)
    completed: bool = False
    pair_results: List[Dict[str, Any]] = field(default_factory=list)


class NWaySessionManager:
    """Tracks in-memory unfinished and completed N-way sessions."""

    def __init__(self):
        self._sessions: Dict[str, NWaySessionState] = {}

    @staticmethod
    def make_session_key(video_ids: List[str], cfg_fingerprint: str) -> str:
        return f"{'||'.join(sorted(video_ids))}|{cfg_fingerprint}"

    def get(self, session_key: str) -> Optional[NWaySessionState]:
        return self._sessions.get(session_key)

    def start(self, session_key: str, videos: List[str], total_pairs: int,
              cfg_fingerprint: str, deterministic_seed: int) -> NWaySessionState:
        run_id_payload = f"{session_key}|{time.time()}"
        run_id = hashlib.sha1(run_id_payload.encode("utf-8")).hexdigest()[:12]
        state = NWaySessionState(
            run_id=run_id,
            session_key=session_key,
            videos=list(videos),
            total_pairs=total_pairs,
            config_fingerprint=cfg_fingerprint,
            deterministic_seed=deterministic_seed,
        )
        self._sessions[session_key] = state
        return state

    def clear(self, session_key: str) -> None:
        self._sessions.pop(session_key, None)

    def append_result(self, session_key: str, result_row: Dict[str, Any]) -> None:
        state = self._sessions.get(session_key)
        if state is None:
            return
        state.pair_results.append(dict(result_row))
        state.last_updated = time.time()
        state.completed = len(state.pair_results) >= state.total_pairs

    def mark_completed(self, session_key: str) -> None:
        state = self._sessions.get(session_key)
        if state is None:
            return
        state.completed = True
        state.last_updated = time.time()


_GLOBAL_PAIR_CACHE = PairResultCache(max_entries=256, ttl_seconds=2 * 3600)
_GLOBAL_SESSION_MANAGER = NWaySessionManager()


def get_pair_cache() -> PairResultCache:
    return _GLOBAL_PAIR_CACHE


def get_session_manager() -> NWaySessionManager:
    return _GLOBAL_SESSION_MANAGER
