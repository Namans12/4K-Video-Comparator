"""Regression tests for nway_runtime.py cache identity."""
import os

from nway_runtime import (
    canonical_pair_key,
    file_signature,
    files_signature,
    pair_cache_key,
)


def _mk(tmp_path, name, data):
    p = tmp_path / name
    p.write_bytes(data)
    return str(p)


def test_pair_cache_key_is_order_independent(tmp_path):
    a = _mk(tmp_path, "a.mkv", b"aaaa")
    b = _mk(tmp_path, "b.mkv", b"bbbbbb")
    assert pair_cache_key("s", a, b, "cfg") == pair_cache_key("s", b, a, "cfg")


def test_pair_cache_key_changes_when_a_file_is_replaced_in_place(tmp_path):
    """Same path, new content (re-encode overwritten) must not hit the old cached verdict."""
    a = _mk(tmp_path, "a.mkv", b"aaaa")
    b = _mk(tmp_path, "b.mkv", b"bbbbbb")
    before = pair_cache_key("s", a, b, "cfg")
    with open(b, "wb") as f:
        f.write(b"completely different re-encode")
    assert pair_cache_key("s", a, b, "cfg") != before


def test_pair_cache_key_changes_on_mtime_only_change(tmp_path):
    a = _mk(tmp_path, "a.mkv", b"aaaa")
    b = _mk(tmp_path, "b.mkv", b"bbbb")
    before = pair_cache_key("s", a, b, "cfg")
    st = os.stat(b)
    os.utime(b, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    assert pair_cache_key("s", a, b, "cfg") != before


def test_pair_cache_key_depends_on_config_and_schema(tmp_path):
    a = _mk(tmp_path, "a.mkv", b"a")
    b = _mk(tmp_path, "b.mkv", b"b")
    assert pair_cache_key("s1", a, b, "c") != pair_cache_key("s2", a, b, "c")
    assert pair_cache_key("s", a, b, "c1") != pair_cache_key("s", a, b, "c2")


def test_file_signature_of_missing_file_is_stable_marker(tmp_path):
    assert file_signature(str(tmp_path / "nope.mkv")) == "missing"
    # missing files must not crash key building
    pair_cache_key("s", str(tmp_path / "x.mkv"), str(tmp_path / "y.mkv"), "c")


def test_files_signature_is_order_independent_and_content_sensitive(tmp_path):
    a = _mk(tmp_path, "a.mkv", b"aaaa")
    b = _mk(tmp_path, "b.mkv", b"bbbb")
    assert files_signature([a, b]) == files_signature([b, a])
    before = files_signature([a, b])
    with open(a, "ab") as f:
        f.write(b"more")
    assert files_signature([a, b]) != before


def test_canonical_pair_key_unchanged_by_signature_helpers(tmp_path):
    a = _mk(tmp_path, "a.mkv", b"a")
    b = _mk(tmp_path, "b.mkv", b"b")
    # pair_key (session/pair identity) must stay path-only so results map back to videos
    assert canonical_pair_key(a, b) == canonical_pair_key(b, a)
