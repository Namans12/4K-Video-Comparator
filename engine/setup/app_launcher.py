"""Hidden stable Pythonw supervisor for a verified, immutable release."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import subprocess
import time
from pathlib import Path, PurePosixPath
from typing import Callable

from app_instance import (ProcessTree, SupervisorJob, acquire_instance, current_user_sid, data_root,
                          parse_record, private_duplex, process_created, refuse_reparse)

# Seconds the supervisor waits for the backend's readiness message. Before it is
# ready the host runs the Dashboard's native preflight (app_preflight: nine
# sequential children bounded in total by PREFLIGHT_TOTAL_BUDGET_S = 1200 s,
# cold CUDA/model probe included), then the suite handshake (30 s) and server
# start. This wait must cover all of that; it matches the installer's own
# preflight budget (tools/verify_app_release.py BUDGETS['preflight']).
READINESS_TIMEOUT_S = 1800


def install_from_launcher(filename: Path) -> Path:
    return Path(filename).absolute().parent.parent


def _json(path, maximum=20 * 1024 * 1024):
    if path.stat().st_size > maximum:
        raise ValueError("release metadata too large")
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate release metadata key")
            result[key] = value
        return result
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=pairs)


def _relative(root, text):
    if (not isinstance(text, str) or not text or "\\" in text or ":" in text
            or any(ord(c) < 32 for c in text) or text.startswith("/")
            or any(part in ("", ".", "..") for part in text.split("/"))):
        raise ValueError("unsafe release path")
    candidate = root.joinpath(*PurePosixPath(text).parts)
    refuse_reparse(candidate)
    if not candidate.resolve().is_relative_to(root.resolve()):
        raise ValueError("release path escaped install")
    return candidate


def _identifier(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", value) and value not in (".", "..")


def _hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_release(install_root: Path):
    root = Path(install_root).absolute()
    refuse_reparse(root)
    pointer_path = _relative(root, "app/current.json")
    pointer = _json(pointer_path, 65536)
    if (not isinstance(pointer, dict) or pointer.get("schema") != "videosuite-app-pointer/1"
            or not _identifier(pointer.get("install_id")) or not _identifier(pointer.get("build_id"))
            or not isinstance(pointer.get("manifest_sha256"), str)
            or not re.fullmatch(r"[a-fA-F0-9]{64}", pointer["manifest_sha256"])):
        raise ValueError("invalid current release pointer")
    if pointer.get("release") != "app/releases/" + pointer["build_id"]:
        raise ValueError("invalid selected release path")
    release_root = _relative(root, pointer["release"])
    manifest_path = _relative(release_root, "release.json")
    if not hmac.compare_digest(_hash(manifest_path), pointer["manifest_sha256"].lower()):
        raise ValueError("release manifest hash mismatch")
    manifest = _json(manifest_path)
    required = {"schema", "build_id", "install_profile", "sources", "suite", "frontend", "backend",
                "locks", "files", "tools", "models", "runtimes", "required_free_bytes"}
    if (not isinstance(manifest, dict) or not required <= set(manifest)
            or manifest["schema"] != "videosuite-app-release/1"
            or manifest["build_id"] != pointer["build_id"]
            or manifest["install_profile"] != "rtx3050ti-cu126-py311"):
        raise ValueError("malformed release manifest")
    for component, entry in (("frontend", "dist/index.html"), ("backend", "app_host.py")):
        value = manifest[component]
        if (not isinstance(value, dict) or value.get("build_id") != manifest["build_id"]
                or value.get("entry") != entry):
            raise ValueError("release component build identity mismatch")
    suite = manifest["suite"]
    if (not isinstance(suite, dict) or suite.get("facts_version") != 3 or suite.get("engine_tag") != "6661bb8f"
            or not isinstance(suite.get("capabilities"), list) or "offline_payload" not in suite["capabilities"]
            or not isinstance(suite.get("version"), str) or not isinstance(suite.get("schemas"), dict)
            or not isinstance(suite.get("rules_versions"), dict)):
        raise ValueError("invalid suite release identity")
    for source in ("comparizer", "dashboard"):
        value = manifest["sources"].get(source) if isinstance(manifest["sources"], dict) else None
        if (not isinstance(value, dict) or not re.fullmatch(r"[a-f0-9]{40}", str(value.get("revision")))
                or not re.fullmatch(r"[a-f0-9]{64}", str(value.get("tree_hash")))):
            raise ValueError("invalid release source identity")
    if (not isinstance(manifest["locks"], dict) or any(not re.fullmatch(r"[a-fA-F0-9]{64}",
            str(manifest["locks"].get(key))) for key in ("suite_sha256", "dashboard_sha256", "npm_sha256"))):
        raise ValueError("invalid release locks")
    names = set()
    for section in ("files", "models", "tools"):
        if not isinstance(manifest[section], list):
            raise ValueError("invalid release file inventory")
        section_names = set()
        for row in manifest[section]:
            if (not isinstance(row, dict) or not isinstance(row.get("path"), str)
                    or row["path"].casefold() in section_names
                    or not re.fullmatch(r"[a-fA-F0-9]{64}", str(row.get("sha256")))):
                raise ValueError("invalid release file hash inventory")
            section_names.add(row["path"].casefold())
            path = _relative(release_root, row["path"])
            if "size" in row and (type(row["size"]) is not int or row["size"] < 0
                                   or path.stat().st_size != row["size"]):
                raise ValueError("release file size mismatch")
            if section == "files" and "size" not in row:
                raise ValueError("release file size missing")
            if not hmac.compare_digest(_hash(path), row["sha256"].lower()):
                raise ValueError("release file hash mismatch")
        if section == "files": names = section_names
    if not {"dashboard/app_host.py", "dashboard/dist/index.html", "suite/videosuite/__init__.py"} <= names:
        raise ValueError("release entry inventory is incomplete")
    runtimes = manifest["runtimes"]
    if (not isinstance(runtimes, dict) or set(runtimes) != {"suite", "dashboard"}
            or pointer.get("runtimes") != runtimes):
        raise ValueError("release runtime identity mismatch")
    selected = dict(manifest=manifest, install_id=pointer["install_id"], build_id=manifest["build_id"],
                    install_root=str(root), release_root=str(release_root),
                    suite_root=str(_relative(release_root, "suite")),
                    dashboard_root=str(_relative(release_root, "dashboard")))
    for name, exe in (("suite", "python.exe"), ("dashboard", "pythonw.exe")):
        runtime = _relative(root, runtimes[name])
        if runtimes[name] != ".venv" and not runtimes[name].startswith("runtimes/"):
            raise ValueError("runtime must be private to the install")
        interpreter = _relative(runtime, "Scripts/" + exe)
        if not interpreter.is_file():
            raise ValueError("private runtime interpreter missing")
        selected[name + "_python"] = str(interpreter)
    return selected


def spawn_backend(release, ready_handle, log_path):
    startup = subprocess.STARTUPINFO()
    startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow = 0
    startup.lpAttributeList = {"handle_list": [ready_handle]}
    env = dict(os.environ, VIDEOSUITE_PYTHON=release["suite_python"],
               VIDEOSUITE_ROOT=release["suite_root"], VIDEOSUITE_OFFLINE="1",
               PIP_NO_INDEX="1", PIP_DISABLE_PIP_VERSION_CHECK="1", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    # Never inherit a developer module search path into an immutable release.
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    models = Path(release["release_root"]) / "models"
    env.update(TORCH_HOME=str(models / "torch"), HF_HOME=str(models / "huggingface"),
               CLIP_CACHE_DIR=str(models / "clip"))
    with Path(log_path).open("ab", buffering=0) as log:
        return subprocess.Popen([release["dashboard_python"], "-I", "-B", str(Path(release["dashboard_root"]) / "app_host.py"),
                                 "--ready-handle", str(ready_handle)],
            cwd=release["dashboard_root"], env=env, shell=False, close_fds=True,
            startupinfo=startup, creationflags=subprocess.CREATE_NO_WINDOW,
            stdin=subprocess.DEVNULL, stdout=log, stderr=log)


class ReadinessIdentityError(ValueError):
    """Only fixed, credential-free diagnostics may be surfaced by launch()."""


def validate_readiness(record, expected, pid, lookup=None, *, tree=None):
    record = parse_record(record)
    if any(not hmac.compare_digest(str(record.get(key)), str(value)) for key, value in expected.items()):
        raise ReadinessIdentityError("backend readiness identity mismatch: install/build/session/pipe authentication failed; restart the app and check its selected release")
    try:
        if tree is not None:
            tree.verify(record["pid"], record["process_created"])
        elif record["pid"] != pid or (lookup or process_created)(pid) != record["process_created"]:
            raise ValueError("process mismatch")
    except (OSError, ValueError):
        raise ReadinessIdentityError("backend readiness identity mismatch: PID/creation time is not a live verified descendant of the launched interpreter; restart the app and check the private Python runtime") from None
    return record


class Backend:
    def __init__(self, process, channel, job, record, tree):
        self.process, self.channel, self.job, self.record = process, channel, job, record
        self.tree = tree

    def wait(self):
        # No browser tracking, idle timeout or disconnect-driven cancellation.
        result = self.tree.members[self.record["pid"]].wait()
        return result

    def close(self):
        # Quit/crash cleanup must reach the real server tree even if one step
        # fails; closing the Job kills its members, the tree covers the rest.
        try:
            self.channel.close()
        finally:
            try:
                if self.job: self.job.close()
            finally:
                self.tree.close()
                try:
                    if self.process.poll() is None:
                        self.process.wait(timeout=5)  # Reap our own redirector.
                except subprocess.TimeoutExpired:
                    pass  # Its retained identity was already terminated above.


def start_backend(release, lease, log_path):
    parent, child = private_duplex(current_user_sid())
    process, job, tree = None, None, None
    identity = dict(install_id=release["install_id"], build_id=release["build_id"],
                    session_id=secrets.token_hex(16), control_secret=secrets.token_hex(32), pipe_name=lease.pipe_name)
    try:
        try:
            job = SupervisorJob()
        except OSError:
            pass
        handle = child.fileno()
        os.set_handle_inheritable(handle, True)
        try:
            process = spawn_backend(release, handle, log_path)
        finally:
            os.set_handle_inheritable(handle, False)
            child.close()
        tree = ProcessTree(process)
        assigned = bool(job and job.assign(process))
        # A venv redirector may have spawned its real interpreter before the
        # Job assignment. Discover/assign that already-running subtree too.
        tree.discover()
        for member in tree.members.values():
            if job and not job.assign(member):
                assigned = False
        if not assigned:
            with Path(log_path).open("a", encoding="utf-8", newline="\n") as log:
                log.write("Launcher Job Object assignment unavailable; crash cleanup is best effort.\n")
        parent.send_bytes(json.dumps(dict(release=release, identity=identity)).encode("utf-8"))
        deadline = time.monotonic() + READINESS_TIMEOUT_S
        while not parent.poll(0.05):
            if process.poll() is not None:
                tree.discover()
                if not any(p.poll() is None for p in tree.members.values()):
                    raise RuntimeError("backend exited before readiness")
            if time.monotonic() >= deadline:
                raise TimeoutError("backend readiness timed out")
        message = json.loads(parent.recv_bytes(32768).decode("utf-8"))
        if not isinstance(message, dict) or set(message) != {"record", "checks"} or not isinstance(message["checks"], list):
            raise ValueError("invalid backend readiness message")
        record = validate_readiness(message["record"], identity, process.pid, tree=tree)
        tree.discover()
        if job:
            for member in tree.members.values():
                if not job.assign(member):
                    with Path(log_path).open("a", encoding="utf-8") as log:
                        log.write("Backend Job assignment unavailable; retained tree cleanup is best effort on supervisor crash.\n")
        return Backend(process, parent, job, record, tree)
    except Exception:
        parent.close()
        child.close()
        if job: job.close()
        if tree: tree.close()  # Verified descendants only; never raises.
        if process:
            try:
                if process.poll() is None:
                    process.kill()  # Only the child returned by our own Popen.
                process.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass  # Never mask the startup error being reported.
        raise


def launch(install_root: Path, *, open_browser: Callable[[str], bool], dialog: Callable[[str], None]) -> int:
    lease, backend = None, None
    log_path = None
    try:
        logs = data_root() / "logs"
        refuse_reparse(logs)
        logs.mkdir(parents=True, exist_ok=True)
        log_path = logs / ("launcher-" + secrets.token_hex(8) + ".log")
        # Acquire before opening a pointer: even a second/broken install reuses
        # the already verified active install rather than launching a competitor.
        lease = acquire_instance(current_user_sid(), "pending")
        if not lease.primary:
            lease.activate()
            dialog("VideoSuite is already running from install " + lease.record["install_id"]
                   + " (build " + lease.record["build_id"] + "). "
                   + getattr(lease, "active_install", "") + " The active app was opened.")
            return 0
        selected = resolve_release(install_root)
        lease.install_id = selected["install_id"]
        lease.install_root = selected["install_root"]
        def activate(origin):
            try:
                if open_browser(origin):
                    return
            except Exception:
                pass
            dialog("The app is running, but the browser could not open. Open " + origin
                   + " manually. Log: " + str(log_path))
        lease.on_activate = activate
        backend = start_backend(selected, lease, log_path)
        lease.publish(backend.record)
        activate(backend.record["origin"])
        return backend.wait()
    except Exception as exc:
        # Readiness/IPC exceptions may originate in credential-bearing code.
        # Only our fixed identity diagnostic is safe to show; never arbitrary
        # exception text, argv, environment or pipe bodies.
        detail = str(exc) if isinstance(exc, ReadinessIdentityError) else ""
        if log_path:
            try:
                with log_path.open("a", encoding="utf-8", newline="\n") as log:
                    log.write("Startup failed: " + type(exc).__name__ + "\n")
                    if detail: log.write(detail + "\n")
            except OSError:
                pass  # A dialog must still work when the log directory is unwritable.
        dialog("VideoSuite could not start or verify its active instance. " + (detail + ". " if detail else "") + "Log: "
               + (str(log_path) if log_path else "app data folder unavailable"))
        return 1
    finally:
        if backend: backend.close()
        if lease: lease.close()
