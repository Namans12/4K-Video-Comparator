from types import SimpleNamespace
import time

from nway_runtime import (
    PairResultCache,
    NWaySessionManager,
    canonical_pair_key,
    config_fingerprint,
    run_seed_from_inputs,
    pair_seed,
)


def test_canonical_pair_key_is_order_independent():
    a = r"C:\Videos\a.mkv"
    b = r"C:\Videos\b.mkv"
    assert canonical_pair_key(a, b) == canonical_pair_key(b, a)


def test_config_fingerprint_changes_when_config_changes():
    cfg1 = SimpleNamespace(sample_count=30, enable_gpu=True, precision_mode=True)
    cfg2 = SimpleNamespace(sample_count=31, enable_gpu=True, precision_mode=True)
    assert config_fingerprint(cfg1) != config_fingerprint(cfg2)


def test_run_seed_and_pair_seed_are_deterministic():
    vids = [r"c:\v1.mkv", r"c:\v2.mkv", r"c:\v3.mkv"]
    fp = "abcd1234"
    seed1 = run_seed_from_inputs(vids, fp)
    seed2 = run_seed_from_inputs(list(reversed(vids)), fp)
    assert seed1 == seed2

    pkey = canonical_pair_key(vids[0], vids[1])
    assert pair_seed(seed1, pkey) == pair_seed(seed1, pkey)


def test_pair_result_cache_get_set_and_expiry():
    cache = PairResultCache(max_entries=16, ttl_seconds=1)
    cache.set("k1", {"winner": "video1"})
    assert cache.get("k1") == {"winner": "video1"}
    time.sleep(1.1)
    assert cache.get("k1") is None


def test_pair_result_cache_lru_eviction():
    cache = PairResultCache(max_entries=2, ttl_seconds=60)
    cache.set("k1", {"v": 1})
    cache.set("k2", {"v": 2})
    _ = cache.get("k1")  # make k1 most-recent
    cache.set("k3", {"v": 3})  # should evict k2
    assert cache.get("k1") == {"v": 1}
    assert cache.get("k2") is None
    assert cache.get("k3") == {"v": 3}


def test_session_manager_lifecycle():
    sm = NWaySessionManager()
    vids = ["a", "b", "c"]
    skey = sm.make_session_key(vids, "fp1")
    state = sm.start(skey, vids, total_pairs=3, cfg_fingerprint="fp1", deterministic_seed=42)
    assert state.total_pairs == 3
    assert not state.completed

    sm.append_result(skey, {"pair_key": "a||b"})
    state = sm.get(skey)
    assert state is not None
    assert len(state.pair_results) == 1
    assert not state.completed

    sm.mark_completed(skey)
    assert sm.get(skey).completed

    sm.clear(skey)
    assert sm.get(skey) is None

