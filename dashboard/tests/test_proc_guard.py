import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

import proc_guard


def test_null_job_and_singleton():
    assert proc_guard.NULL_JOB.assign(object()) is False
    with ThreadPoolExecutor(max_workers=8) as pool:
        jobs = list(pool.map(lambda _: proc_guard.default_job(), range(32)))
    assert all(job is jobs[0] for job in jobs)


def test_process_creation_identity_is_not_pid_only():
    assert proc_guard.process_created(os.getpid()).isdigit()
    assert proc_guard.process_created(0) is None


def test_supervised_job_assignment_failure_is_explicit(monkeypatch, caplog):
    job = proc_guard.KillOnCloseJob()
    try:
        assert job.assign(object()) is False
    finally:
        job.close()
    assert "crash cleanup is best effort" in caplog.text


def test_creation_failure_cached_and_logged_once(monkeypatch, caplog):
    calls = []
    def fail():
        calls.append(True)
        raise OSError("job unavailable")
    monkeypatch.setattr(proc_guard, "_job", None)
    monkeypatch.setattr(proc_guard, "KillOnCloseJob", fail)
    monkeypatch.setattr(proc_guard.atexit, "register", lambda fn: None)
    assert proc_guard.default_job() is proc_guard.NULL_JOB
    assert proc_guard.default_job() is proc_guard.NULL_JOB
    assert calls == [True]
    assert caplog.text.count("VideoSuite Job Object unavailable") == 1


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Object")
def test_missing_handle_is_not_assigned():
    job = proc_guard.KillOnCloseJob()
    try:
        assert job.assign(object()) is False
    finally:
        job.close()
        job.close()


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Object")
def test_close_kills_child_and_grandchild(tmp_path):
    pidfile = tmp_path / "grandchild.pid"
    # Handshake ensures assignment precedes the grandchild spawn.
    ready = tmp_path / "assigned"
    code = ("import pathlib,subprocess,sys,time;"
            f"ready=pathlib.Path({str(ready)!r});"
            "exec('while not ready.exists(): time.sleep(0.01)');"
            "g=subprocess.Popen([sys.executable,'-c','import time; time.sleep(120)']);"
            f"pathlib.Path({str(pidfile)!r}).write_text(str(g.pid));time.sleep(120)")
    job = proc_guard.KillOnCloseJob()
    child = subprocess.Popen([sys.executable, "-c", code],
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    def alive(pid):
        result = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                                capture_output=True, text=True, timeout=5, check=True)
        return any(str(pid) in line.split() for line in result.stdout.splitlines())
    try:
        assert job.assign(child) is True
        ready.touch()
        deadline = time.monotonic() + 5
        while (not pidfile.exists() or not pidfile.read_text().strip()) and time.monotonic() < deadline:
            time.sleep(0.01)
        grandchild = int(pidfile.read_text())
        assert alive(child.pid) and alive(grandchild)
        job.close()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if not alive(child.pid) and not alive(grandchild):
                break
            time.sleep(0.05)
        assert not alive(child.pid) and not alive(grandchild)
    finally:
        job.close()
        if child.poll() is None:
            child.kill()
        child.wait(5)


def test_media_tool_is_hidden_and_owned_even_when_job_assignment_fails(monkeypatch, caplog):
    import io
    seen = []
    class Proc:
        pid = 42424
        _handle = 123
        returncode = None
        stdout, stderr = io.StringIO(), io.StringIO()
        def poll(self): return self.returncode
        def communicate(self, timeout):
            assert any(entry[3] == "analysis-job" for entry in proc_guard.workers.snapshot().values())
            self.returncode = 0
            return "facts", ""
        def wait(self, timeout): return self.returncode
    class FailedJob:
        def assign(self, proc):
            proc_guard.logger.warning("Job Object assignment failed; crash cleanup is best effort")
            return False
        def close(self): pass
    monkeypatch.setattr(proc_guard, "KillOnCloseJob", FailedJob)
    monkeypatch.setattr(proc_guard.subprocess, "Popen", lambda argv, **kw: seen.append((argv, kw)) or Proc())
    with proc_guard.owner("analysis-job"):
        assert proc_guard.run_tool(["ffprobe", "synthetic.mkv"], timeout=1).stdout == "facts"
    assert seen[0][1]["creationflags"] == subprocess.CREATE_NO_WINDOW
    assert seen[0][1]["shell"] is False
    assert proc_guard.workers.ids() == []
    assert "crash cleanup is best effort" in caplog.text


def test_real_owned_process_waits_for_entire_job_tree(tmp_path):
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"],
                             creationflags=subprocess.CREATE_NO_WINDOW)
    owned = proc_guard.OwnedProcess(child)
    try:
        assert owned.job is not None
        assert owned.job.active_count() == 1
        owned.force()
        assert owned.wait(5)
        assert child.poll() is not None
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(5)
        if owned.job:
            owned.job.close()


def test_stop_keeps_unregistered_synthetic_process_alive():
    from app_lifecycle import AppLifecycle
    from jobs import JobStore
    own = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"],
                           creationflags=subprocess.CREATE_NO_WINDOW)
    foreign = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"],
                               creationflags=subprocess.CREATE_NO_WINDOW)
    owned = proc_guard.OwnedProcess(own)
    workers = proc_guard.WorkerRegistry()
    life = AppLifecycle(JobStore(), workers, grace_s=.2, force_s=1)
    workers.register("owned", owned.cancel, owned.wait, force=owned.force)
    try:
        life.request_quit("stop")
        assert life.drain()
        assert own.poll() is not None
        assert foreign.poll() is None
    finally:
        for proc in (own, foreign):
            if proc.poll() is None:
                proc.kill()
            proc.wait(5)
        if owned.job:
            owned.job.close()


_REAL_JOB = proc_guard.KillOnCloseJob


def _fake_job(kernel_result, error=5):
    class Kernel:
        def __init__(self): self.calls = 0
        def AssignProcessToJobObject(self, job, handle):
            self.calls += 1
            return kernel_result
        def IsProcessInJob(self, *a): raise OSError("not available in the fake")
        def CloseHandle(self, handle): return 1
    job = object.__new__(_REAL_JOB)
    job._kernel32 = Kernel()
    job._lock = proc_guard.threading.Lock()
    job._handle = 77
    return job


def test_n15_refused_assignment_warns_once_and_names_the_cause(monkeypatch, caplog):
    import ctypes
    import logging
    monkeypatch.setattr(proc_guard, "_assign_warned", False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 5)
    class Running:
        _handle = 9
        def poll(self): return None
    job = _fake_job(0)
    with caplog.at_level(logging.DEBUG, logger="proc_guard"):
        results = [job.assign(Running()) for _ in range(5)]
    assert results == [False] * 5
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    text = warnings[0].getMessage()
    assert "(error 5" in text and "crash cleanup is best effort" in text
    assert "only a crash of the app itself" in text
    # QA round 4, N15: no guessed cause (the old "another Windows job ... environment limit" was wrong)
    assert "another Windows job" not in text and "environment limit" not in text and "Probable cause" not in text
    assert "\u2014" not in text and "\u2013" not in text


def test_n15_a_tool_that_already_finished_is_not_a_warning(monkeypatch, caplog):
    import ctypes
    import logging
    monkeypatch.setattr(proc_guard, "_assign_warned", False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 5)
    class Done:
        _handle = 9
        def poll(self): return 0
    with caplog.at_level(logging.DEBUG, logger="proc_guard"):
        assert _fake_job(0).assign(Done()) is False
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_n15_children_are_still_waited_and_cleaned_up_when_every_assignment_fails(monkeypatch, caplog):
    import io
    import logging
    monkeypatch.setattr(proc_guard, "_assign_warned", False)
    class Proc:
        pid = 1
        _handle = 5
        returncode = None
        stdout, stderr = io.StringIO(), io.StringIO()
        def poll(self): return self.returncode
        def communicate(self, timeout):
            self.returncode = 0
            return "ok", ""
        def wait(self, timeout): return self.returncode
    monkeypatch.setattr(proc_guard, "KillOnCloseJob", lambda: _fake_job(0))
    monkeypatch.setattr(proc_guard.subprocess, "Popen", lambda argv, **kw: Proc())
    with caplog.at_level(logging.WARNING, logger="proc_guard"):
        with proc_guard.owner("n15"):
            for _ in range(5):
                assert proc_guard.run_tool(["ffprobe", "x.mkv"], timeout=1).stdout == "ok"
    assert proc_guard.workers.ids() == []
    assert len([r for r in caplog.records if "Job Object assignment failed" in r.getMessage()]) == 1


@pytest.mark.parametrize("code,denied", [(5, True), (87, False)])
def test_df_m3_only_error_5_is_called_access_denied(monkeypatch, caplog, code, denied):
    import ctypes
    import logging
    monkeypatch.setattr(proc_guard, "_assign_warned", False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: code)
    class Running:
        _handle = 9
        def poll(self): return None
    with caplog.at_level(logging.WARNING, logger="proc_guard"):
        assert _fake_job(0).assign(Running()) is False
    text = [r for r in caplog.records if r.levelno == logging.WARNING][0].getMessage()
    assert f"(error {code}" in text and "crash cleanup is best effort" in text
    assert ("access denied" in text) is denied
    assert "nested jobs" not in text and "cause is not known" not in text


# ── QA round 4, DFIX4-A, N15: each engine process joins exactly one app job; a killed backend leaves no tool behind ──

@pytest.mark.skipif(os.name != "nt", reason="Windows Job Object")
def test_engine_process_joins_exactly_one_app_job_and_logs_no_assignment_failure(monkeypatch, caplog):
    import logging
    from suite_client import SuiteClient
    monkeypatch.setattr(proc_guard, "_assign_warned", False)
    shared = proc_guard.KillOnCloseJob()               # the app's shared job (proc_guard.default_job in real use)
    client = SuiteClient(argv_prefix=[sys.executable], job=shared)
    try:
        with caplog.at_level(logging.WARNING, logger="proc_guard"):
            for _ in range(3):                         # the version check plus a run already give two
                outcome = client._run("probe", ["-c", "import time; time.sleep(0.3)"], timeout=30)
                assert outcome.returncode == 0
    finally:
        shared.close()
    assert "Job Object assignment failed" not in caplog.text


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Object")
def test_engine_process_uses_the_shared_job_when_its_own_job_cannot_be_made(monkeypatch):
    from suite_client import SuiteClient
    assigned = []

    class Shared:
        def assign(self, proc):
            assigned.append(proc.pid)
            return True
    monkeypatch.setattr(proc_guard, "KillOnCloseJob", lambda: (_ for _ in ()).throw(OSError("no job")))
    client = SuiteClient(argv_prefix=[sys.executable], job=Shared())
    assert client._run("probe", ["-c", "pass"], timeout=30).returncode == 0
    assert len(assigned) == 1


@pytest.mark.parametrize("shared_takes_it", [True, False])
def test_the_crash_warning_is_only_for_a_tool_no_job_took(monkeypatch, caplog, shared_takes_it):
    """Review m11: the own job refuses the process; when the shared job then takes it, a crash cannot leave it running."""
    import ctypes
    import logging
    monkeypatch.setattr(proc_guard, "_assign_warned", False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 5)
    monkeypatch.setattr(proc_guard, "KillOnCloseJob", lambda: _fake_job(0))

    class Running:
        _handle = 9
        def poll(self): return None

    class Shared:
        def assign(self, proc): return shared_takes_it
    with caplog.at_level(logging.WARNING, logger="proc_guard"):
        owned = proc_guard.OwnedProcess(Running(), fallback=Shared())
    assert owned.job is None
    assert ("only a crash of the app itself" in caplog.text) is not shared_takes_it


BACKEND = r"""
import pathlib, sys, threading, time
sys.path.insert(0, sys.argv[1])
import proc_guard
from suite_client import SuiteClient
tool = ("import os, pathlib, subprocess, sys, time\n"
        "g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
        "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()) + ' ' + str(g.pid))\n"
        "time.sleep(120)\n")
client = SuiteClient(argv_prefix=[sys.executable], job=proc_guard.default_job())
threading.Thread(target=lambda: client._run("probe", ["-c", tool, sys.argv[2]], timeout=300), daemon=True).start()
time.sleep(300)
"""


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Object")
def test_backend_crash_kills_tools_and_grandchildren(tmp_path):
    """The backend is killed outright (no cleanup code runs): the engine process it started and that process's own child
    must die with it, through the kill-on-close job whose last handle closes with the backend."""
    from pathlib import Path
    pids = tmp_path / "pids.txt"
    root = str(Path(proc_guard.__file__).resolve().parent)
    backend = subprocess.Popen([sys.executable, "-c", BACKEND, root, str(pids)], cwd=root,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    started: list[int] = []

    def alive(pid):
        return proc_guard.process_created(pid) is not None
    try:
        deadline = time.monotonic() + 30
        while (not pids.exists() or len(pids.read_text().split()) < 2) and time.monotonic() < deadline:
            time.sleep(0.05)
        started = [int(p) for p in pids.read_text().split()]
        assert len(started) == 2 and all(alive(p) for p in started)
        backend.kill()                                     # TerminateProcess: a crash, no cleanup code runs
        backend.wait(10)
        deadline = time.monotonic() + 3
        while any(alive(p) for p in started) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not any(alive(p) for p in started)
    finally:
        if backend.poll() is None:
            backend.kill()
            backend.wait(10)
        for pid in started:                                # only the processes this test started
            if alive(pid):
                subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True, timeout=10)
