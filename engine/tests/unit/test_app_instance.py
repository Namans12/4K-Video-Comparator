"""Single-instance identity tests never use the production mutex or app data."""
import importlib.util
import json
import os
import sys
import threading
import uuid
from pathlib import Path

import pytest

SETUP = Path(__file__).resolve().parents[2] / "setup"
sys.path.insert(0, str(SETUP))
import app_instance as instance


def record(**changes):
    result = dict(install_id="install-A", build_id="build-A", session_id="a" * 32,
                  pid=123, process_created="133000000000000001",
                  origin="http://127.0.0.1:49152", pipe_name=r"\\.\pipe\VideoSuite-test",
                  control_secret="b" * 64)
    result.update(changes)
    return result


def test_dead_pid_reuse_does_not_validate_stale_record():
    pid_only_match = instance.validate_process(record(), lambda pid: "133000000000000002")
    assert pid_only_match is False
    assert instance.validate_process(record(), lambda pid: None) is False
    assert instance.validate_process(record(), lambda pid: "133000000000000001") is True


@pytest.mark.parametrize("damage", ["root_reused", "parent_newer", "parent_exited_before_child", "edges_changed", "cycle"])
def test_verified_tree_rejects_creation_reuse_and_changed_parent_chain(monkeypatch, damage):
    from types import SimpleNamespace
    root = SimpleNamespace(pid=1, created="100", times=lambda: ("100", 0), poll=lambda: None)
    tree = instance.ProcessTree.__new__(instance.ProcessTree)
    tree.root, tree.members = root, {1: root}
    parents = {3: 2, 2: 1}
    if damage == "cycle": parents[2] = 3
    calls = []
    def snapshot():
        calls.append(1)
        return {3: 1, 2: 1} if damage == "edges_changed" and len(calls) > 1 else parents
    monkeypatch.setattr(instance, "process_parents", snapshot)
    if damage == "root_reused": root.times = lambda: ("101", 0)
    def retained(pid, created=None, **kwargs):
        when = "300" if pid == 3 else "200"
        if damage == "parent_newer" and pid == 2: when = "400"
        exited = 250 if damage == "parent_exited_before_child" and pid == 2 else 0
        return SimpleNamespace(pid=pid, created=when, times=lambda: (when, exited),
                               poll=lambda: None, close=lambda: None)
    monkeypatch.setattr(instance, "RetainedProcess", retained)
    with pytest.raises(ValueError): tree.verify(3, "300")
    assert tree.members == {1: root}


@pytest.mark.parametrize("change", [dict(origin="http://localhost:49152"),
    dict(origin="http://127.0.0.1:49152/?token=secret"), dict(origin="http://127.0.0.1:0"),
    dict(origin="http://127.0.0.1:49152/"), dict(pid=True), dict(process_created="1.2"),
    dict(control_secret="short"), dict(pipe_name=r"\\foreign\pipe\name")])
def test_record_rejects_unsafe_fields(change):
    with pytest.raises(ValueError):
        instance.parse_record(record(**change))


def test_authentication_binds_every_identity_and_fresh_challenge():
    item = record()
    request = instance.activation_request(item)
    reply = instance.activation_reply(item, request)
    assert instance.verify_activation(item, request, reply) == item["origin"]
    for key, value in (("install_id", "other"), ("build_id", "other"),
                       ("session_id", "c" * 32), ("pid", 124),
                       ("process_created", "2"), ("origin", "http://127.0.0.1:49153")):
        changed = dict(reply, record=dict(item, **{key: value}))
        with pytest.raises(ValueError):
            instance.verify_activation(item, request, changed)
    with pytest.raises(ValueError):
        instance.verify_activation(item, instance.activation_request(item), reply)
    with pytest.raises(ValueError):
        instance.verify_activation(item, request, dict(reply, install_root="C:/different-install"))


@pytest.mark.skipif(os.name != "nt", reason="Windows IPC")
def test_native_user_acl_mutex_pipe_roundtrip_in_uuid_namespace(tmp_path, monkeypatch):
    monkeypatch.setenv("VIDEOLYZER_DATA_ROOT", str(tmp_path / "app"))
    namespace = "VideoSuite-test-" + uuid.uuid4().hex
    sid = instance.current_user_sid()
    # Independent mutex acquisition must occur in another thread (mutexes are recursive).
    primary = instance.InstanceLease(sid, "install-A", namespace=namespace)
    opened = []
    try:
        assert primary.primary
        item = record(pid=os.getpid(), process_created=instance.process_created(os.getpid()),
                      pipe_name=primary.pipe_name)
        primary.on_activate = opened.append
        primary.publish(item)
        result = []
        def second():
            lease = instance.InstanceLease(sid, "install-B", namespace=namespace)
            try:
                assert not lease.primary
                result.append(lease.activate())
            finally:
                lease.close()
        thread = threading.Thread(target=second)
        thread.start()
        thread.join(10)
        assert not thread.is_alive()
        assert result == [item["origin"]]
        assert opened == result
        assert instance.user_only_acl(primary.record_path, sid)
    finally:
        primary.close()
    assert not primary.record_path.exists()


def test_locked_stale_record_fails_closed(tmp_path, monkeypatch):
    lease = object.__new__(instance.InstanceLease)
    lease.record_path = tmp_path / "instance.json"
    lease.record_path.write_text(json.dumps(record()))
    lease.user_sid = "S-1-5-21-test"
    lease.timeout = 0.01
    monkeypatch.setattr(instance, "user_only_acl", lambda *args: True)
    monkeypatch.setattr(instance, "process_created", lambda pid: None)
    with pytest.raises(RuntimeError, match="verified|ready"):
        lease.activate()


@pytest.mark.skipif(os.name != "nt", reason="Windows IPC")
def test_second_launch_waits_through_startup_but_stops_when_the_starting_app_exits(tmp_path, monkeypatch):
    """A second launch during the first one's preflight waits for the startup
    budget (not 30 s), yet returns promptly once the starting app has exited."""
    import time
    monkeypatch.setenv("VIDEOLYZER_DATA_ROOT", str(tmp_path / "app"))
    namespace = "VideoSuite-test-" + uuid.uuid4().hex
    sid = instance.current_user_sid()
    started, stop = threading.Event(), threading.Event()
    def starting_primary():  # never publishes: still "preflighting" until it exits
        lease = instance.InstanceLease(sid, "install-A", namespace=namespace)
        try:
            started.set()
            stop.wait(20)
        finally:
            lease.close()
    thread = threading.Thread(target=starting_primary)
    thread.start()
    try:
        assert started.wait(5)
        second = instance.InstanceLease(sid, "install-B", namespace=namespace)
        try:
            assert not second.primary
            assert second.timeout == instance.STARTUP_WAIT_S >= 1500
            timer = threading.Timer(1.0, stop.set)
            timer.start()
            began = time.monotonic()
            with pytest.raises(RuntimeError, match="exited"):
                second.activate()
            assert time.monotonic() - began < 15
        finally:
            second.close()
    finally:
        stop.set()
        thread.join(10)
    # The mutex was handed back: a fresh launch becomes the primary again.
    fresh = instance.InstanceLease(sid, "install-C", namespace=namespace)
    try:
        assert fresh.primary
    finally:
        fresh.close()


@pytest.mark.parametrize("live", [False, True])
def test_stale_record_recovery_never_duplicates_live_orphan(tmp_path, monkeypatch, live):
    monkeypatch.setenv("VIDEOLYZER_DATA_ROOT", str(tmp_path / "app"))
    sid = instance.current_user_sid()
    namespace = "VideoSuite-test-" + uuid.uuid4().hex
    first = instance.InstanceLease(sid, "install-A", namespace=namespace)
    path = first.record_path
    item = record(pid=os.getpid() if live else 0xFFFFFFFE,
        process_created=instance.process_created(os.getpid()) if live else "1", pipe_name=first.pipe_name)
    path.write_bytes(instance.encode_record(item))
    first.close()  # An un-published record models a supervisor crash's leftover evidence.
    if live:
        with pytest.raises(RuntimeError, match="live backend"):
            instance.InstanceLease(sid, "install-B", namespace=namespace)
        assert json.loads(path.read_text()) == item
    else:
        second = instance.InstanceLease(sid, "install-B", namespace=namespace)
        assert second.primary
        second.close()
