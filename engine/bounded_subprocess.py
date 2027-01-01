#!/usr/bin/env python3
"""A ``subprocess.run`` replacement whose timeout can never be defeated.

Why this exists
---------------
On Windows ``subprocess.run(..., stdout=PIPE, timeout=T)`` has a trap: when the timeout
fires it kills the child and then calls ``communicate()`` a second time *with no timeout*,
which blocks until the pipe reaches EOF. EOF only arrives when **every** process holding
the pipe's write end has exited. If another process on the machine briefly inherited that
handle (a documented Windows race when several processes are spawned at once), the pipe
never closes and the comparison hangs forever with nothing left to kill. We observed this
in a multi-hour end-to-end run: ``py-spy`` showed the main thread parked in
``_read_frame_burst -> subprocess.run -> communicate``, with no ffmpeg process alive.

``run_bounded`` avoids pipes entirely: stdout/stderr go to temporary files, which have no
EOF dependency, and the whole process tree is killed on timeout. It accepts the common
``subprocess.run`` arguments, so it is a drop-in replacement, and it is guaranteed to
return (or raise ``TimeoutExpired``) within about ``timeout`` + ~15 seconds.

Only the standard library is imported, so any module can use it without import cycles.
"""

from __future__ import annotations

import locale
import os
import subprocess
import tempfile
from typing import Any, Optional, Sequence, Union

__all__ = ["run_bounded", "kill_process_tree"]

_KILL_GRACE_S = 10.0


def kill_process_tree(proc: "subprocess.Popen[Any]") -> None:
    """Kill ``proc`` and everything it started. Never raises."""
    try:
        if os.name == "nt":
            # /T = also children (ffmpeg helpers, shells), /F = force.
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                timeout=_KILL_GRACE_S, creationflags=subprocess.CREATE_NO_WINDOW,
            )
        else:  # POSIX
            import signal
            try:
                pgid = os.getpgid(proc.pid)
                # Only signal the child's own group. If it shares OUR group (it was not started
                # in a new session) killpg would kill this process and its parent shell too.
                if pgid != os.getpgrp():
                    os.killpg(pgid, signal.SIGKILL)
            except Exception:
                pass
    except Exception:
        pass
    try:
        proc.kill()
    except Exception:
        pass
    try:
        proc.wait(timeout=_KILL_GRACE_S)
    except Exception:
        pass


def _read_all(handle) -> bytes:
    try:
        handle.flush()
        handle.seek(0)
        return handle.read()
    except Exception:
        return b""


def _decode(data: bytes, encoding: Optional[str], errors: Optional[str]) -> str:
    text = data.decode(encoding or locale.getpreferredencoding(False), errors or "strict")
    # subprocess's text mode applies universal-newline translation
    return text.replace("\r\n", "\n").replace("\r", "\n")


def run_bounded(
    cmd: Union[str, Sequence[Any]],
    *,
    input: Union[bytes, str, None] = None,
    capture_output: bool = False,
    stdout: Any = None,
    stderr: Any = None,
    stdin: Any = None,
    text: Optional[bool] = None,
    universal_newlines: Optional[bool] = None,
    encoding: Optional[str] = None,
    errors: Optional[str] = None,
    timeout: Optional[float] = None,
    check: bool = False,
    cwd: Any = None,
    env: Any = None,
    creationflags: int = 0,
    shell: bool = False,
    startupinfo: Any = None,
) -> "subprocess.CompletedProcess[Any]":
    """Drop-in for ``subprocess.run`` that cannot hang past its timeout (see module doc)."""
    if capture_output:
        if stdout is not None or stderr is not None:
            raise ValueError("stdout and stderr arguments may not be used with capture_output.")
        stdout = stderr = subprocess.PIPE
    as_text = bool(text or universal_newlines or encoding or errors)

    opened = []  # temp files we own, closed in `finally`

    def _sink(spec):
        if spec == subprocess.PIPE:
            fh = tempfile.TemporaryFile(mode="w+b")
            opened.append(fh)
            return fh
        return spec  # None, DEVNULL, STDOUT, an open file ...

    out_fh = err_fh = None
    try:
        out_spec = _sink(stdout)
        if stdout == subprocess.PIPE:
            out_fh = out_spec
        err_spec = _sink(stderr)
        if stderr == subprocess.PIPE:
            err_fh = err_spec

        in_spec = stdin
        if input is not None:
            if stdin is not None:
                raise ValueError("stdin and input arguments may not both be used.")
            payload = input.encode(encoding or locale.getpreferredencoding(False), errors or "strict") \
                if isinstance(input, str) else bytes(input)
            in_fh = tempfile.TemporaryFile(mode="w+b")
            opened.append(in_fh)
            in_fh.write(payload)
            in_fh.flush()
            in_fh.seek(0)
            in_spec = in_fh

        popen_kwargs = dict(stdin=in_spec, stdout=out_spec, stderr=err_spec, cwd=cwd, env=env, shell=shell)
        if creationflags:
            popen_kwargs["creationflags"] = creationflags
        if startupinfo is not None:
            popen_kwargs["startupinfo"] = startupinfo
        if os.name != "nt":
            # Own process group, so a timeout can kill the whole tree without touching ours.
            popen_kwargs["start_new_session"] = True
        proc =subprocess.Popen(cmd, **popen_kwargs)

        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            kill_process_tree(proc)
            raise subprocess.TimeoutExpired(
                cmd, timeout,
                output=_read_all(out_fh) if out_fh else None,
                stderr=_read_all(err_fh) if err_fh else None,
            ) from None
        except BaseException:  # KeyboardInterrupt etc.: never leave the child behind
            kill_process_tree(proc)
            raise

        out = _read_all(out_fh) if out_fh else None
        err = _read_all(err_fh) if err_fh else None
        if as_text:
            out = _decode(out, encoding, errors) if out is not None else None
            err = _decode(err, encoding, errors) if err is not None else None
        result = subprocess.CompletedProcess(cmd, proc.returncode, out, err)
        if check and proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, cmd, output=out, stderr=err)
        return result
    finally:
        for fh in opened:
            try:
                fh.close()
            except Exception:
                pass
