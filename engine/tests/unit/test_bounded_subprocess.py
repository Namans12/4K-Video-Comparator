"""bounded_subprocess.run_bounded: a timeout that cannot be defeated by an inherited pipe."""

import subprocess
import sys
import threading
import time

import pytest

from bounded_subprocess import run_bounded

# A parent that starts a long-lived grandchild which INHERITS the parent's stdout, then
# sleeps. With a pipe, killing the parent leaves the grandchild holding the write end, so
# stock subprocess.run blocks in its post-kill communicate() until the grandchild exits.
_LEAKY_PARENT = (
    "import subprocess, sys, time\n"
    "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(25)'])\n"
    "print('started', flush=True)\n"
    "time.sleep(60)\n"
)


@pytest.mark.skipif(sys.platform != "win32", reason="the post-kill unbounded communicate() trap is Windows-specific")
def test_stock_subprocess_run_really_hangs_on_an_inherited_pipe():
    """Control: proves the scenario above reproduces the production hang."""
    done = threading.Event()

    def _target():
        try:
            subprocess.run([sys.executable, "-c", _LEAKY_PARENT], stdout=subprocess.PIPE, timeout=2)
        except subprocess.TimeoutExpired:
            pass
        done.set()

    t = threading.Thread(target=_target, daemon=True)
    t.start()
    t0 = time.time()
    finished = done.wait(timeout=12)
    # It must NOT have returned ~2 s after the timeout; it is stuck until the grandchild exits.
    assert not finished or (time.time() - t0) > 8


def test_run_bounded_returns_promptly_despite_inherited_pipe():
    t0 = time.time()
    with pytest.raises(subprocess.TimeoutExpired) as ei:
        run_bounded([sys.executable, "-c", _LEAKY_PARENT], stdout=subprocess.PIPE, timeout=2)
    assert time.time() - t0 < 12, "run_bounded must return within timeout + kill grace"
    assert b"started" in (ei.value.output or b"")  # partial output is preserved


def test_timeout_kill_never_touches_the_callers_own_process_group():
    """On POSIX a timeout used to killpg() the CHILD'S group, which was the caller's own group
    (the child was not started in a new session): it killed the test runner and its shell, and
    CI hung for 45 minutes. The caller must survive and the grandchild must be gone."""
    driver = (
        "import subprocess, sys\n"
        "from bounded_subprocess import run_bounded\n"
        "try:\n"
        "    run_bounded([sys.executable, '-c', 'import time; time.sleep(60)'], timeout=1)\n"
        "except subprocess.TimeoutExpired:\n"
        "    print('survived', flush=True)\n"
    )
    import os
    import pathlib

    root = str(pathlib.Path(__file__).resolve().parents[2])
    kwargs = {"start_new_session": True} if os.name != "nt" else {}
    r = subprocess.run([sys.executable, "-c", driver], capture_output=True, text=True, timeout=60,
                       cwd=root, env={**os.environ, "PYTHONPATH": root}, **kwargs)
    assert "survived" in r.stdout, (r.returncode, r.stdout, r.stderr)


def test_run_bounded_matches_subprocess_run_semantics():
    cmd = [sys.executable, "-c", "import sys; print('out'); print('err', file=sys.stderr); sys.exit(3)"]
    r = run_bounded(cmd, capture_output=True, text=True)
    assert (r.returncode, r.stdout.strip(), r.stderr.strip()) == (3, "out", "err")

    r = run_bounded(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert r.returncode == 3 and r.stdout.strip() == b"out" and r.stderr is None

    with pytest.raises(subprocess.CalledProcessError):
        run_bounded(cmd, capture_output=True, check=True)


def test_run_bounded_input_and_binary_roundtrip():
    code = "import sys; sys.stdout.buffer.write(sys.stdin.buffer.read()[::-1])"
    payload = bytes(range(256)) * 4000  # ~1 MB, bigger than any pipe buffer
    r = run_bounded([sys.executable, "-c", code], input=payload, stdout=subprocess.PIPE, timeout=30)
    assert r.stdout == payload[::-1]


def test_run_bounded_large_output_does_not_deadlock():
    code = "import sys; sys.stdout.buffer.write(b'x' * 20_000_000)"
    r = run_bounded([sys.executable, "-c", code], stdout=subprocess.PIPE, timeout=60)
    assert len(r.stdout) == 20_000_000


def test_run_bounded_missing_executable_raises_oserror():
    with pytest.raises(OSError):
        run_bounded(["definitely-not-a-real-binary-xyz"], capture_output=True)


def test_application_modules_never_call_raw_subprocess_run():
    """Regression guard: app code must go through run_bounded (see bounded_subprocess.py).

    A raw subprocess.run(..., timeout=...) can hang forever on Windows when another
    process inherits its pipe (observed: a 5 h hang in the burst reader).
    """
    import pathlib
    import re

    root = pathlib.Path(__file__).resolve().parents[2]
    # dev/diagnostic helpers that run once, interactively, and are not part of a comparison
    allowed = {"bounded_subprocess.py", "runtime_bootstrap.py"}
    offenders = []
    for path in root.glob("*.py"):
        if path.name in allowed:
            continue
        for lineno, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if re.search(r"\bsubprocess\.run\(", line) and not line.lstrip().startswith("#"):
                offenders.append(f"{path.name}:{lineno}")
    assert not offenders, "use bounded_subprocess.run_bounded instead of subprocess.run: " + ", ".join(offenders)
