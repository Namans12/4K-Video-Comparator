"""One OS-managed exclusive lock per settings folder (R7).

The lock is held on a byte of an open file handle (``msvcrt.locking`` on Windows, ``fcntl.flock`` elsewhere), so the
operating system releases it when the handle closes or the process dies. There is deliberately no age-based stealing
and no stale-lock logic: the lock file itself is never deleted and its content is meaningless.

The lock is not re-entrant: a second ``locked()`` in the same process waits for the first and times out.
"""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import time
from typing import Iterator

LOCK_NAME = "calibration.lock"
DEFAULT_TIMEOUT_S = 30.0
_POLL_S = 0.05


class LockTimeout(TimeoutError):
    """Another process holds the calibration lock for longer than the caller was willing to wait."""


def lock_path(settings_path: Path) -> Path:
    return Path(settings_path).parent / LOCK_NAME


def _try_lock(handle) -> bool:
    handle.seek(0)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _unlock(handle) -> None:
    try:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass  # closing the handle releases the lock anyway


@contextmanager
def locked(settings_path: Path, *, timeout_s: float = DEFAULT_TIMEOUT_S) -> Iterator[None]:
    """Hold the exclusive calibration lock of ``settings_path``'s folder for the whole read-modify-write."""
    path = lock_path(settings_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        handle.seek(0, 2)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        while not _try_lock(handle):
            if time.monotonic() >= deadline:
                raise LockTimeout(
                    f"another VideoSuite calibration command is using {path}; waited {timeout_s:g} s. "
                    "Close the other command or try again shortly")
            time.sleep(_POLL_S)
        try:
            yield
        finally:
            _unlock(handle)
