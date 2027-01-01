"""Per-user Windows ownership and bounded authenticated JSON IPC (stdlib only).

The mutex stays owned by the first launcher's main thread until backend exit.
The protected record is discovery data, never proof that an arbitrary TCP
listener is ours. Activation also authenticates a fresh pipe exchange and the
backend's PID creation identity. Same-user native code is not a trust boundary.
"""
from __future__ import annotations

import ctypes
import hashlib
import hmac
import json
import os
import re
import secrets
import threading
import time
from ctypes import wintypes as W
from pathlib import Path
from urllib.parse import urlsplit

FIELDS = frozenset(("install_id", "build_id", "session_id", "pid", "process_created",
                    "origin", "pipe_name", "control_secret"))
MAX_MESSAGE = 32768
# Seconds a second launch waits for the first one to publish its ready backend.
# The first launch may still be in its native preflight, so this covers the
# launcher's readiness wait (app_launcher.READINESS_TIMEOUT_S = 1800 s) plus
# publication; it ends early when the starting app exits. Each pipe exchange
# keeps its own short 2 s / 3 s deadline.
STARTUP_WAIT_S = 1860.0


def parse_record(value):
    if not isinstance(value, dict) or set(value) != FIELDS:
        raise ValueError("invalid instance record fields")
    for key in ("install_id", "build_id"):
        if not isinstance(value[key], str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", value[key]):
            raise ValueError("invalid instance identity")
    for key, length in (("session_id", 32), ("control_secret", 64)):
        if not isinstance(value[key], str) or not re.fullmatch(r"[a-f0-9]{%d}" % length, value[key]):
            raise ValueError("invalid instance credential")
    if type(value["pid"]) is not int or not 0 < value["pid"] <= 0xFFFFFFFF:
        raise ValueError("invalid instance PID")
    if (not isinstance(value["process_created"], str)
            or not re.fullmatch(r"[0-9]{1,20}", value["process_created"])
            or int(value["process_created"]) <= 0):
        raise ValueError("invalid process creation identity")
    origin = value["origin"]
    if not isinstance(origin, str):
        raise ValueError("invalid instance origin")
    try:
        parsed = urlsplit(origin)
        port = parsed.port
        valid = parsed.scheme == "http" and parsed.hostname == "127.0.0.1" and 0 < port < 65536
    except (TypeError, ValueError):
        valid = False
    if not valid or origin != f"http://127.0.0.1:{port}":
        raise ValueError("invalid instance origin")
    if not isinstance(value["pipe_name"], str) or not re.fullmatch(
            r"\\\\\.\\pipe\\VideoSuite-[A-Za-z0-9_.-]{1,180}", value["pipe_name"]):
        raise ValueError("invalid instance pipe")
    return dict(value)


def make_record(**fields):
    return parse_record(fields)


def encode_record(record):
    return json.dumps(parse_record(record), sort_keys=True, separators=(",", ":")).encode("utf-8")


def validate_process(record, lookup=None):
    try:
        record = parse_record(record)
        return (lookup or process_created)(record["pid"]) == record["process_created"]
    except (OSError, ValueError):
        return False


def activation_request(record):
    return dict(action="activate", challenge=secrets.token_hex(32), record=parse_record(record))


def _proof(record, challenge, install_root):
    data = challenge.encode("ascii") + b"\n" + encode_record(record) + b"\n" + install_root.encode("utf-8")
    return hmac.new(record["control_secret"].encode("ascii"), data, hashlib.sha256).hexdigest()


def activation_reply(record, request, install_root=""):
    record = parse_record(record)
    if (not isinstance(request, dict) or set(request) != {"action", "challenge", "record"}
            or request["action"] != "activate" or not isinstance(request["challenge"], str)
            or not re.fullmatch(r"[a-f0-9]{64}", request["challenge"])
            or not hmac.compare_digest(encode_record(record), encode_record(request["record"]))):
        raise ValueError("instance activation authentication failed")
    return dict(record=record, install_root=install_root, proof=_proof(record, request["challenge"], install_root))


def verify_activation(record, request, reply):
    if (not isinstance(reply, dict) or set(reply) != {"record", "proof", "install_root"}
            or not hmac.compare_digest(encode_record(record), encode_record(reply["record"]))
            or not isinstance(reply["install_root"], str) or len(reply["install_root"]) > 32767
            or not isinstance(reply["proof"], str)
            or not hmac.compare_digest(reply["proof"], _proof(record, request["challenge"], reply["install_root"]))):
        raise ValueError("instance activation reply authentication failed")
    return record["origin"]


class SECURITY_ATTRIBUTES(ctypes.Structure):
    _fields_ = [("nLength", W.DWORD), ("lpSecurityDescriptor", W.LPVOID), ("bInheritHandle", W.BOOL)]


class Windows:
    """Explicit pointer-width signatures, including all handles on x64."""
    def __init__(self):
        if os.name != "nt":
            raise OSError("Windows launcher required")
        self.k = ctypes.WinDLL("kernel32", use_last_error=True)
        self.a = ctypes.WinDLL("advapi32", use_last_error=True)
        signatures = {
            "CloseHandle": (W.BOOL, [W.HANDLE]),
            "LocalFree": (W.HANDLE, [W.HANDLE]),
            "GetCurrentProcess": (W.HANDLE, []),
            "OpenProcess": (W.HANDLE, [W.DWORD, W.BOOL, W.DWORD]),
            "GetProcessTimes": (W.BOOL, [W.HANDLE, W.LPVOID, W.LPVOID, W.LPVOID, W.LPVOID]),
            "GetExitCodeProcess": (W.BOOL, [W.HANDLE, ctypes.POINTER(W.DWORD)]),
            "CreateMutexW": (W.HANDLE, [ctypes.POINTER(SECURITY_ATTRIBUTES), W.BOOL, W.LPCWSTR]),
            "WaitForSingleObject": (W.DWORD, [W.HANDLE, W.DWORD]),
            "ReleaseMutex": (W.BOOL, [W.HANDLE]),
            "CreateNamedPipeW": (W.HANDLE, [W.LPCWSTR, W.DWORD, W.DWORD, W.DWORD, W.DWORD,
                                           W.DWORD, W.DWORD, ctypes.POINTER(SECURITY_ATTRIBUTES)]),
            "ConnectNamedPipe": (W.BOOL, [W.HANDLE, W.LPVOID]),
            "DisconnectNamedPipe": (W.BOOL, [W.HANDLE]),
            "GetNamedPipeClientProcessId": (W.BOOL, [W.HANDLE, ctypes.POINTER(W.ULONG)]),
            "GetNamedPipeServerProcessId": (W.BOOL, [W.HANDLE, ctypes.POINTER(W.ULONG)]),
            "CreateFileW": (W.HANDLE, [W.LPCWSTR, W.DWORD, W.DWORD, W.LPVOID, W.DWORD, W.DWORD, W.HANDLE]),
            "SetNamedPipeHandleState": (W.BOOL, [W.HANDLE, ctypes.POINTER(W.DWORD), W.LPVOID, W.LPVOID]),
            "ReadFile": (W.BOOL, [W.HANDLE, W.LPVOID, W.DWORD, ctypes.POINTER(W.DWORD), W.LPVOID]),
            "WriteFile": (W.BOOL, [W.HANDLE, W.LPCVOID, W.DWORD, ctypes.POINTER(W.DWORD), W.LPVOID]),
            "CreateDirectoryW": (W.BOOL, [W.LPCWSTR, ctypes.POINTER(SECURITY_ATTRIBUTES)]),
        }
        for name, (result, args) in signatures.items():
            fn = getattr(self.k, name)
            fn.restype, fn.argtypes = result, args
        signatures = {
            "OpenProcessToken": (W.BOOL, [W.HANDLE, W.DWORD, ctypes.POINTER(W.HANDLE)]),
            "GetTokenInformation": (W.BOOL, [W.HANDLE, ctypes.c_int, W.LPVOID, W.DWORD, ctypes.POINTER(W.DWORD)]),
            "ConvertSidToStringSidW": (W.BOOL, [W.LPVOID, ctypes.POINTER(W.LPWSTR)]),
            "ConvertStringSecurityDescriptorToSecurityDescriptorW": (W.BOOL,
                [W.LPCWSTR, W.DWORD, ctypes.POINTER(W.LPVOID), W.LPVOID]),
            "GetFileSecurityW": (W.BOOL, [W.LPCWSTR, W.DWORD, W.LPVOID, W.DWORD, ctypes.POINTER(W.DWORD)]),
            "ConvertSecurityDescriptorToStringSecurityDescriptorW": (W.BOOL,
                [W.LPVOID, W.DWORD, W.DWORD, ctypes.POINTER(W.LPWSTR), W.LPVOID]),
        }
        for name, (result, args) in signatures.items():
            fn = getattr(self.a, name)
            fn.restype, fn.argtypes = result, args

    def check(self, result):
        if not result:
            raise ctypes.WinError(ctypes.get_last_error())
        return result

    def sid(self, pid):
        process = self.check(self.k.OpenProcess(0x1000, False, pid))
        token, string = W.HANDLE(), W.LPWSTR()
        try:
            self.check(self.a.OpenProcessToken(process, 8, ctypes.byref(token)))
            size = W.DWORD()
            self.a.GetTokenInformation(token, 1, None, 0, ctypes.byref(size))
            buffer = ctypes.create_string_buffer(size.value)
            self.check(self.a.GetTokenInformation(token, 1, buffer, size, ctypes.byref(size)))
            sid = ctypes.cast(buffer, ctypes.POINTER(W.LPVOID))[0]
            self.check(self.a.ConvertSidToStringSidW(sid, ctypes.byref(string)))
            return string.value
        finally:
            if string: self.k.LocalFree(string)
            if token: self.k.CloseHandle(token)
            self.k.CloseHandle(process)

    def security(self, sid, *, directory=False):
        if not re.fullmatch(r"S-1-[0-9-]+", sid):
            raise ValueError("invalid Windows SID")
        descriptor = W.LPVOID()
        flags = "OICI" if directory else ""
        self.check(self.a.ConvertStringSecurityDescriptorToSecurityDescriptorW(
            f"D:P(A;{flags};GA;;;{sid})", 1, ctypes.byref(descriptor), None))
        return SECURITY_ATTRIBUTES(ctypes.sizeof(SECURITY_ATTRIBUTES), descriptor, False)

    def exchange_read(self, handle, deadline):
        buffer, count = ctypes.create_string_buffer(MAX_MESSAGE), W.DWORD()
        while time.monotonic() < deadline:
            if self.k.ReadFile(handle, buffer, MAX_MESSAGE, ctypes.byref(count), None):
                if count.value:
                    return json.loads(buffer.raw[:count.value].decode("utf-8"))
            elif ctypes.get_last_error() not in (232, 536):
                raise OSError("private pipe read failed")
            time.sleep(0.01)
        raise TimeoutError("private pipe timed out")

    def exchange_write(self, handle, message):
        data = json.dumps(message, separators=(",", ":")).encode("utf-8")
        if len(data) > MAX_MESSAGE:
            raise ValueError("private pipe message too large")
        count = W.DWORD()
        self.check(self.k.WriteFile(handle, data, len(data), ctypes.byref(count), None))
        if count.value != len(data):
            raise OSError("incomplete private pipe write")


def current_user_sid():
    return Windows().sid(os.getpid())


def process_created(pid):
    win = Windows()
    handle = win.k.OpenProcess(0x1000, False, pid)
    if not handle:
        return None
    try:
        created, exited, kernel, user = (ctypes.c_ulonglong() for _ in range(4))
        code = W.DWORD()
        if (not win.k.GetProcessTimes(handle, ctypes.byref(created), ctypes.byref(exited),
                                     ctypes.byref(kernel), ctypes.byref(user))
                or not win.k.GetExitCodeProcess(handle, ctypes.byref(code)) or code.value != 259):
            return None
        return str(created.value)
    finally:
        win.k.CloseHandle(handle)


def process_parents():
    """Read actual Windows parent IDs; never infer ancestry from image names."""
    class Entry(ctypes.Structure):
        _fields_ = [("size", W.DWORD), ("usage", W.DWORD), ("pid", W.DWORD),
                    ("heap", ctypes.c_size_t), ("module", W.DWORD), ("threads", W.DWORD),
                    ("parent", W.DWORD), ("priority", W.LONG), ("flags", W.DWORD),
                    ("exe", W.WCHAR * 260)]
    win = Windows()
    k = win.k
    k.CreateToolhelp32Snapshot.argtypes, k.CreateToolhelp32Snapshot.restype = [W.DWORD, W.DWORD], W.HANDLE
    for name in ("Process32FirstW", "Process32NextW"):
        fn = getattr(k, name)
        fn.argtypes, fn.restype = [W.HANDLE, ctypes.POINTER(Entry)], W.BOOL
    snapshot = k.CreateToolhelp32Snapshot(2, 0)
    if snapshot == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        item = Entry()
        item.size = ctypes.sizeof(item)
        result = {}
        more = k.Process32FirstW(snapshot, ctypes.byref(item))
        while more:
            result[item.pid] = item.parent
            more = k.Process32NextW(snapshot, ctypes.byref(item))
        if ctypes.get_last_error() != 18:  # ERROR_NO_MORE_FILES
            raise ctypes.WinError(ctypes.get_last_error())
        return result
    finally:
        k.CloseHandle(snapshot)


class RetainedProcess:
    """An owned native handle pins PID identity through validation and cleanup."""
    def __init__(self, pid, created=None, *, allow_exited=False):
        self.win, self.pid, self._handle = Windows(), pid, None
        self._handle = self.win.check(self.win.k.OpenProcess(0x100000 | 0x1000 | 1, False, pid))
        try:
            self.created, _ = self.times()
            if (not allow_exited and self.poll() is not None) or (created is not None and self.created != created):
                raise ValueError("process creation identity mismatch")
        except Exception:
            self.close()
            raise

    def times(self):
        times = [ctypes.c_ulonglong() for _ in range(4)]
        self.win.check(self.win.k.GetProcessTimes(self._handle, *(ctypes.byref(t) for t in times)))
        return str(times[0].value), times[1].value

    def poll(self):
        state = self.win.k.WaitForSingleObject(self._handle, 0)
        if state == 0x102:
            return None
        if state != 0:
            raise OSError("cannot query owned process")
        code = W.DWORD()
        self.win.check(self.win.k.GetExitCodeProcess(self._handle, ctypes.byref(code)))
        return code.value

    def wait(self):
        self.win.check(self.win.k.WaitForSingleObject(self._handle, 0xFFFFFFFF) == 0)
        return self.poll()

    def kill(self):
        if self.poll() is not None:
            return
        self.win.k.TerminateProcess.argtypes = [W.HANDLE, W.UINT]
        if self.win.k.TerminateProcess(self._handle, 1):
            return
        error = ctypes.get_last_error()
        # A process that is already exiting (a venv redirector whose real
        # interpreter just stopped) refuses TerminateProcess with
        # ERROR_ACCESS_DENIED until its handle is signalled: wait briefly.
        if self.win.k.WaitForSingleObject(self._handle, 2000) == 0:
            return
        raise ctypes.WinError(error)

    def close(self):
        if self._handle:
            self.win.k.CloseHandle(self._handle)
            self._handle = None


class ProcessTree:
    """Retain only creation-verified descendants of our retained Popen root."""
    def __init__(self, process):
        root = RetainedProcess(process.pid, allow_exited=True)
        self.root = root
        self.members = {root.pid: root}

    def verify(self, pid, created):
        parents = process_parents()
        pending = []
        current, seen = pid, set()
        try:
            while current not in seen:
                seen.add(current)
                known = self.members.get(current)
                process = known or RetainedProcess(current, created if current == pid else None,
                                                   allow_exited=current != pid)
                pending.append(process)
                actual_created, exited = process.times()
                if actual_created != process.created or (current == pid and actual_created != created):
                    raise ValueError("process creation identity changed")
                if len(pending) > 1:
                    child_created = int(pending[-2].created)
                    if int(actual_created) > child_created or (exited and child_created > exited):
                        raise ValueError("parent PID reused or child created after parent exit")
                if known:
                    break
                current = parents.get(current, 0)
                if not current:
                    raise ValueError("readiness PID is outside launched process tree")
            else:
                raise ValueError("cyclic process ancestry")
            # Recheck the parent edges after opening handles, which pin all PIDs.
            again = process_parents()
            if any(again.get(child.pid) != parent.pid for child, parent in zip(pending, pending[1:])):
                raise ValueError("process ancestry changed during validation")
            if pending[0].poll() is not None:
                raise ValueError("readiness process exited during ancestry validation")
            for process in pending:
                if process.pid not in self.members:
                    self.members[process.pid] = process
            return self.members[pid]
        finally:
            for process in pending:
                if self.members.get(process.pid) is not process:
                    process.close()

    def discover(self):
        parents = process_parents()
        candidates = set(self.members)
        while True:
            children = {pid for pid, parent in parents.items() if parent in candidates}
            if children <= candidates:
                break
            candidates |= children
        for pid in candidates - self.members.keys():
            try:
                created = process_created(pid)
                if created:
                    self.verify(pid, created)
            except (OSError, ValueError):
                pass  # Exited/reused/unprovable processes are never killed by PID.

    def close(self):
        """Stop every retained identity, newest first; return PIDs still alive.

        Best effort by design: cleanup runs on failure paths and after Quit, so
        one refusal must neither skip the remaining members nor mask the
        original error. The supervisor Job Object remains the crash backstop.
        """
        alive = []
        try:
            try:
                self.discover()
            except OSError:
                pass  # Still stop every already-retained identity if census fails.
            for process in sorted(self.members.values(), key=lambda p: int(p.created), reverse=True):
                try:
                    process.kill()
                except OSError:
                    pass  # Reported below if it is still running.
            for process in self.members.values():
                process.win.k.WaitForSingleObject(process._handle, 5000)
                try:
                    if process.poll() is None:
                        alive.append(process.pid)
                except OSError:
                    alive.append(process.pid)
        finally:
            for process in self.members.values():
                process.close()
        return alive


def data_root():
    override = os.environ.get("VIDEOLYZER_DATA_ROOT")
    if override:
        root = Path(override)
        if not root.is_absolute():
            raise ValueError("app data root must be absolute")
        return root
    return Path(os.environ["LOCALAPPDATA"]) / "VideoComparator/app"


def refuse_reparse(path):
    for part in (path, *path.parents):
        if part.exists() and (part.is_symlink() or getattr(part.lstat(), "st_file_attributes", 0) & 0x400):
            raise ValueError("reparse path refused")


def user_only_acl(path, sid):
    win = Windows()
    size, text = W.DWORD(), W.LPWSTR()
    try:
        refuse_reparse(Path(path))
        win.a.GetFileSecurityW(str(path), 4, None, 0, ctypes.byref(size))
        buffer = ctypes.create_string_buffer(size.value)
        win.check(win.a.GetFileSecurityW(str(path), 4, buffer, size, ctypes.byref(size)))
        win.check(win.a.ConvertSecurityDescriptorToStringSecurityDescriptorW(
            buffer, 1, 4, ctypes.byref(text), None))
        aces = re.findall(r"\(([^)]+)\)", text.value)
        return len(aces) == 1 and aces[0].split(";")[0] == "A" and aces[0].split(";")[-1] == sid
    except OSError:
        return False
    finally:
        if text: win.k.LocalFree(text)


class InstanceLease:
    def __init__(self, user_sid, install_id, *, namespace="VideoSuite-app-v1", timeout=STARTUP_WAIT_S):
        self.user_sid, self.install_id, self.timeout = user_sid, install_id, timeout
        self.win = Windows()
        self.primary, self.record, self._mutex, self._pipe = False, None, None, None
        self.install_root, self.active_install = "", ""
        self._stop = threading.Event()
        self._thread = None
        self.on_activate = lambda origin: None
        key = hashlib.sha256((namespace + "\0" + user_sid).encode()).hexdigest()
        self.pipe_name = "\\\\.\\pipe\\VideoSuite-" + key
        folder = data_root() / "instance"
        self.record_path = folder / (key + ".json")
        refuse_reparse(folder)
        attributes = self.win.security(user_sid)
        try:
            self._mutex = self.win.check(self.win.k.CreateMutexW(
                ctypes.byref(attributes), False, "Global\\VideoSuite-" + key))
        finally:
            self.win.k.LocalFree(attributes.lpSecurityDescriptor)
        state = self.win.k.WaitForSingleObject(self._mutex, 0)
        if state not in (0, 0x80, 0x102):
            self.close()
            raise OSError("cannot acquire instance mutex")
        self.primary = state in (0, 0x80)
        if self.primary:
            try:
                folder.parent.mkdir(parents=True, exist_ok=True)
                attributes = self.win.security(user_sid, directory=True)
                try:
                    if not self.win.k.CreateDirectoryW(str(folder), ctypes.byref(attributes)):
                        if ctypes.get_last_error() != 183:
                            raise ctypes.WinError(ctypes.get_last_error())
                finally:
                    self.win.k.LocalFree(attributes.lpSecurityDescriptor)
                if not user_only_acl(folder, user_sid):
                    raise ValueError("instance directory is not user-only")
                if self.record_path.exists():
                    if not user_only_acl(self.record_path, user_sid):
                        raise ValueError("existing instance record is not user-only")
                    if self.record_path.stat().st_size > MAX_MESSAGE:
                        raise ValueError("existing instance record is malformed")
                    previous = parse_record(json.loads(self.record_path.read_text(encoding="utf-8")))
                    if validate_process(previous):
                        raise RuntimeError("live backend remains without its supervisor; refusing a duplicate")
                attributes = self.win.security(user_sid)
                try:
                    self._pipe = self.win.k.CreateNamedPipeW(self.pipe_name, 3 | 0x80000,
                        4 | 2 | 1 | 8, 1, MAX_MESSAGE, MAX_MESSAGE, 100, ctypes.byref(attributes))
                    if self._pipe == ctypes.c_void_p(-1).value:
                        self._pipe = None
                        raise OSError("cannot create private instance pipe")
                finally:
                    self.win.k.LocalFree(attributes.lpSecurityDescriptor)
                self._thread = threading.Thread(target=self._listen, name="app-activation", daemon=True)
                self._thread.start()
            except Exception:
                self.close()
                raise

    def publish(self, record):
        if not self.primary:
            raise RuntimeError("only the supervisor may publish")
        record = parse_record(record)
        if (record["install_id"] != self.install_id or record["pipe_name"] != self.pipe_name
                or not validate_process(record)):
            raise ValueError("cannot publish unverified identity")
        refuse_reparse(self.record_path)
        temporary = self.record_path.with_suffix("." + secrets.token_hex(8) + ".tmp")
        try:
            with temporary.open("xb") as stream:
                stream.write(encode_record(record))
                stream.flush()
                os.fsync(stream.fileno())
            if not user_only_acl(temporary, self.user_sid):
                raise ValueError("instance record is not user-only")
            os.replace(temporary, self.record_path)
            self.record = record
        finally:
            temporary.unlink(missing_ok=True)

    def _listen(self):
        while not self._stop.is_set():
            connected = self.win.k.ConnectNamedPipe(self._pipe, None)
            error = ctypes.get_last_error()
            if not connected and error not in (535,):
                if error == 232:
                    self.win.k.DisconnectNamedPipe(self._pipe)
                self._stop.wait(0.01)
                continue
            try:
                peer = W.ULONG()
                self.win.check(self.win.k.GetNamedPipeClientProcessId(self._pipe, ctypes.byref(peer)))
                if self.win.sid(peer.value) != self.user_sid:
                    raise ValueError("foreign pipe user")
                request = self.win.exchange_read(self._pipe, time.monotonic() + 2)
                if self.record is None or not validate_process(self.record):
                    raise ValueError("backend is not ready")
                response = activation_reply(self.record, request, self.install_root)
                self.on_activate(self.record["origin"])
                self.win.exchange_write(self._pipe, response)
                # Message pipes discard unread data at DisconnectNamedPipe.
                # Wait for a bounded client acknowledgement before disconnecting.
                self.win.exchange_read(self._pipe, time.monotonic() + 2)
            except (OSError, ValueError, TypeError, KeyError):
                pass  # Never include messages/credentials in diagnostics.
            finally:
                self.win.k.DisconnectNamedPipe(self._pipe)

    def _starting_app_exited(self):
        """True when the first launch released (or abandoned) the mutex without a
        published backend: waiting longer could only time out."""
        mutex = getattr(self, "_mutex", None)
        if not mutex or getattr(self, "primary", False):
            return False
        if self.win.k.WaitForSingleObject(mutex, 0) not in (0, 0x80):
            return False
        self.win.k.ReleaseMutex(mutex)  # Never keep ownership taken only to look.
        return True

    def activate(self):
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            if self._starting_app_exited():
                raise RuntimeError("the starting app exited before it was ready; open it again")
            try:
                refuse_reparse(self.record_path)
                if not user_only_acl(self.record_path, self.user_sid):
                    raise ValueError("record ACL")
                if self.record_path.stat().st_size > MAX_MESSAGE:
                    raise ValueError("record size")
                record = parse_record(json.loads(self.record_path.read_text(encoding="utf-8")))
                if not validate_process(record):
                    raise ValueError("stale backend")
                handle = self.win.k.CreateFileW(record["pipe_name"], 0xC0000000, 0, None, 3,
                                               0x100000 | 0x10000, None)
                if handle == ctypes.c_void_p(-1).value:
                    raise OSError("instance pipe unavailable")
                try:
                    mode, peer = W.DWORD(2 | 1), W.ULONG()
                    self.win.check(self.win.k.SetNamedPipeHandleState(handle, ctypes.byref(mode), None, None))
                    self.win.check(self.win.k.GetNamedPipeServerProcessId(handle, ctypes.byref(peer)))
                    if self.win.sid(peer.value) != self.user_sid:
                        raise ValueError("foreign pipe user")
                    request = activation_request(record)
                    self.win.exchange_write(handle, request)
                    reply = self.win.exchange_read(handle, min(deadline, time.monotonic() + 3))
                    origin = verify_activation(record, request, reply)
                    if not validate_process(record):
                        raise ValueError("backend exited during activation")
                    self.win.exchange_write(handle, {"received": True})
                    self.record = record
                    self.active_install = reply["install_root"]
                    return origin
                finally:
                    self.win.k.CloseHandle(handle)
            except (OSError, ValueError, KeyError, TypeError):
                time.sleep(0.02)
        raise RuntimeError("existing instance is not ready or cannot be verified; no listener was adopted")

    def close(self):
        self._stop.set()
        if self._thread:
            self._thread.join(5)
            if self._thread.is_alive():
                raise RuntimeError("activation pipe did not close")
            self._thread = None
        if self._pipe:
            self.win.k.CloseHandle(self._pipe)
            self._pipe = None
        if self.primary and self.record:
            # Do not remove evidence that another writer replaced unexpectedly.
            if self.record_path.exists() and self.record_path.read_bytes() == encode_record(self.record):
                self.record_path.unlink()
        if self._mutex:
            if self.primary: self.win.k.ReleaseMutex(self._mutex)
            self.win.k.CloseHandle(self._mutex)
            self._mutex = None


def acquire_instance(user_sid: str, install_id: str) -> InstanceLease:
    return InstanceLease(user_sid, install_id)


def private_duplex(user_sid):
    """Overlapped inherited readiness channel with an explicit user-only ACL."""
    import _winapi
    from multiprocessing.connection import PipeConnection
    win = Windows()
    attributes = win.security(user_sid)
    server, client = None, None
    try:
        address = "\\\\.\\pipe\\VideoSuite-ready-" + secrets.token_hex(32)
        server = win.k.CreateNamedPipeW(address, 3 | 0x40000000 | 0x80000, 4 | 2 | 8,
                                       1, 65536, 65536, 0, ctypes.byref(attributes))
        if server == ctypes.c_void_p(-1).value:
            server = None
            raise OSError("private readiness pipe unavailable")
        client = win.k.CreateFileW(address, 0xC0000000, 0, None, 3, 0x40000000, None)
        if client == ctypes.c_void_p(-1).value:
            client = None
            raise OSError("private readiness endpoint unavailable")
        mode = W.DWORD(2)
        win.check(win.k.SetNamedPipeHandleState(client, ctypes.byref(mode), None, None))
        overlapped = _winapi.ConnectNamedPipe(server, overlapped=True)
        _, error = overlapped.GetOverlappedResult(True)
        if error:
            raise OSError("private readiness connection failed")
        endpoints = PipeConnection(server), PipeConnection(client)
        server, client = None, None  # Ownership transfers to the connection objects.
        return endpoints
    finally:
        win.k.LocalFree(attributes.lpSecurityDescriptor)
        if server: win.k.CloseHandle(server)
        if client: win.k.CloseHandle(client)


class SupervisorJob:
    """Backend blocks on inherited bootstrap until assignment has been attempted."""
    def __init__(self):
        self.win = Windows()
        class Basic(ctypes.Structure):
            _fields_ = [("times", ctypes.c_longlong * 2), ("flags", W.DWORD),
                        ("sizes", ctypes.c_size_t * 2), ("count", W.DWORD),
                        ("affinity", ctypes.c_size_t), ("priority", W.DWORD), ("scheduling", W.DWORD)]
        class Extended(ctypes.Structure):
            _fields_ = [("basic", Basic), ("io", ctypes.c_ulonglong * 6), ("memory", ctypes.c_size_t * 4)]
        k = self.win.k
        k.CreateJobObjectW.argtypes, k.CreateJobObjectW.restype = [W.LPVOID, W.LPCWSTR], W.HANDLE
        k.SetInformationJobObject.argtypes = [W.HANDLE, ctypes.c_int, W.LPVOID, W.DWORD]
        k.AssignProcessToJobObject.argtypes = [W.HANDLE, W.HANDLE]
        k.IsProcessInJob.argtypes, k.IsProcessInJob.restype = [W.HANDLE, W.HANDLE, ctypes.POINTER(W.BOOL)], W.BOOL
        self.handle = self.win.check(k.CreateJobObjectW(None, None))
        info = Extended()
        info.basic.flags = 0x2000
        if not k.SetInformationJobObject(self.handle, 9, ctypes.byref(info), ctypes.sizeof(info)):
            self.close()
            raise OSError("supervisor Job Object unavailable")

    def assign(self, process):
        already = W.BOOL()
        if self.win.k.IsProcessInJob(int(process._handle), self.handle, ctypes.byref(already)) and already.value:
            return True
        return bool(self.win.k.AssignProcessToJobObject(self.handle, int(process._handle)))

    def close(self):
        if self.handle:
            self.win.k.CloseHandle(self.handle)
            self.handle = None
