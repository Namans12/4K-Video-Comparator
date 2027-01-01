"""Launcher tests use synthetic release trees and injected owned process seams."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "setup"))
import app_launcher as launcher
import app_instance as instance

PIPE = r"\\.\pipe\VideoSuite-test"


def release_tree(tmp_path):
    root = tmp_path / "Non default & % Кириллица"
    release = root / "app/releases/build-A"
    for name in ("dashboard/app_host.py", "dashboard/dist/index.html", "suite/videosuite/__init__.py"):
        path = release / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture")
    for runtime in ("suite", "dashboard"):
        for exe in ("python.exe", "pythonw.exe"):
            path = root / f"runtimes/lock/{runtime}/.venv/Scripts/{exe}"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"private Python fixture")
    files = [dict(path=p.relative_to(release).as_posix(), size=p.stat().st_size,
                  sha256=hashlib.sha256(p.read_bytes()).hexdigest())
             for p in release.rglob("*") if p.is_file()]
    manifest = dict(schema="videosuite-app-release/1", build_id="build-A",
        install_profile="rtx3050ti-cu126-py311", sources={k: dict(revision="a"*40, tree_hash="b"*64)
        for k in ("comparizer", "dashboard")},
        suite=dict(version="0.7.0", capabilities=["offline_payload"], schemas={}, facts_version=3,
                   engine_tag="6661bb8f", rules_versions={}),
        frontend=dict(build_id="build-A", entry="dist/index.html"),
        backend=dict(build_id="build-A", entry="app_host.py"),
        locks={k: "c"*64 for k in ("suite_sha256", "dashboard_sha256", "npm_sha256")},
        files=files, tools=[], models=[], runtimes={k: f"runtimes/lock/{k}/.venv" for k in ("suite","dashboard")},
        required_free_bytes=0)
    data = json.dumps(manifest).encode()
    (release / "release.json").write_bytes(data)
    pointer = dict(schema="videosuite-app-pointer/1", install_id="install-A", build_id="build-A",
                   release="app/releases/build-A", runtimes=manifest["runtimes"],
                   manifest_sha256=hashlib.sha256(data).hexdigest())
    (root / "app/current.json").write_text(json.dumps(pointer))
    return root, pointer, manifest


def test_launcher_resolves_install_from_its_file_not_cwd(tmp_path, monkeypatch):
    nondefault_install, _, _ = release_tree(tmp_path)
    monkeypatch.chdir(tmp_path)
    root = launcher.install_from_launcher(nondefault_install / "setup/launch_app.pyw")
    assert root == nondefault_install


def test_release_resolution_checks_hash_paths_runtime_and_identity(tmp_path):
    root, _, _ = release_tree(tmp_path)
    selected = launcher.resolve_release(root)
    assert selected["suite_python"] == str(root / "runtimes/lock/suite/.venv/Scripts/python.exe")
    assert selected["dashboard_python"].endswith("pythonw.exe")
    (root / "app/releases/build-A/dashboard/app_host.py").write_text("tampered")
    with pytest.raises(ValueError, match="hash|size"):
        launcher.resolve_release(root)


@pytest.mark.parametrize("change", [dict(release="../escape"), dict(release="app/releases/../bad"),
    dict(release="C:/outside"), dict(build_id="other"), dict(manifest_sha256="0"*64),
    dict(runtimes=dict(suite="../outside", dashboard="runtimes/lock/dashboard/.venv"))])
def test_malformed_pointer_fails_closed(tmp_path, change):
    root, pointer, _ = release_tree(tmp_path)
    pointer.update(change)
    (root / "app/current.json").write_text(json.dumps(pointer))
    with pytest.raises(ValueError):
        launcher.resolve_release(root)


def test_missing_pointer_keeps_error_dialog_path(tmp_path, monkeypatch):
    lease = SimpleNamespace(primary=True, close=lambda: None)
    monkeypatch.setattr(launcher, "acquire_instance", lambda *args: lease)
    monkeypatch.setattr(launcher, "current_user_sid", lambda: "sid")
    dialogs = []
    assert launcher.launch(tmp_path, open_browser=lambda u: pytest.fail("opened"), dialog=dialogs.append) == 1
    assert dialogs and "log" in dialogs[0].lower()


def test_double_launch_activates_one_verified_instance(tmp_path, monkeypatch):
    root, _, _ = release_tree(tmp_path)
    calls, opened, dialogs = [], [], []
    item = dict(install_id="install-A", build_id="build-A", session_id="a"*32, pid=456,
        process_created="133000000000000001", origin="http://127.0.0.1:49152",
        pipe_name=r"\\.\pipe\VideoSuite-test", control_secret="b"*64)
    class Lease:
        primary = True
        record = None
        pipe_name = item["pipe_name"]
        def publish(self, value): self.record = value
        def close(self): pass
        def activate(self):
            self.on_activate(self.record["origin"])
            return self.record["origin"]
    lease = Lease()
    monkeypatch.setattr(launcher, "acquire_instance", lambda *args: lease)
    monkeypatch.setattr(launcher, "current_user_sid", lambda: "sid")
    monkeypatch.setattr(launcher, "start_backend", lambda *a: (calls.append(1) or SimpleNamespace(
        record=item, wait=lambda: 0, close=lambda: None)))
    assert launcher.launch(root, open_browser=lambda u: opened.append(u) or True, dialog=dialogs.append) == 0
    lease.primary = False
    # A different install reuses the verified instance before reading its own pointer.
    assert launcher.launch(tmp_path / "other-install", open_browser=lambda u: opened.append(u) or True,
                           dialog=dialogs.append) == 0
    server_starts = len(calls)
    assert server_starts == 1
    assert opened == [item["origin"], item["origin"]]
    assert "install-A" in dialogs[-1]


def test_hidden_spawn_uses_argument_array_private_pythonw(tmp_path, monkeypatch):
    root, _, _ = release_tree(tmp_path)
    selected = launcher.resolve_release(root)
    calls = []
    monkeypatch.setattr(subprocess, "Popen", lambda args, **kw: calls.append((args, kw)) or object())
    launcher.spawn_backend(selected, 123, tmp_path / "backend.log")
    args, kw = calls[0]
    assert args[0] == selected["dashboard_python"]
    assert args[0].endswith("pythonw.exe")
    assert args[1:3] == ["-I", "-B"]
    assert kw["creationflags"] & subprocess.CREATE_NO_WINDOW
    assert kw["startupinfo"].dwFlags & subprocess.STARTF_USESHOWWINDOW
    assert kw["startupinfo"].lpAttributeList == {"handle_list": [123]}
    assert kw.get("shell", False) is False
    assert "cmd" not in args and "/c" not in args


def test_runtime_python_subprocess_inventory_has_explicit_bytecode_protection():
    """List every Python launch/transport site, fail if new subprocess sites appear.

    Magnet facts/quick/compare helpers share SuiteClient._run; libtorrent itself
    runs in-process. fsutil/media tools/taskkill/git are explicitly classified.
    """
    import ast
    from collections import Counter
    root = Path(launcher.__file__).parents[1]
    # The sibling Dashboard checkout carries its own inventory test
    # (tests/test_suite_client.py); cover it here too whenever it is present.
    dashboard = Path(r"D:\Videolyzer\videolyzer-dashboard")
    with_dashboard = (dashboard / "suite_client.py").is_file()
    files = [("dashboard/" + p.name, p) for p in dashboard.glob("*.py")] if with_dashboard else []
    files += [(p.relative_to(root).as_posix(), p) for p in (root / "videosuite").rglob("*.py")]
    files += [(p.relative_to(root).as_posix(), p) for p in [root / "setup/app_launcher.py",
        root / "setup/app_instance.py", root / "setup/launch_app.pyw",
        root / "tools/activate_app_release.py", root / "tools/verify_app_release.py",
        root / "tools/stage_app_payload.py"]]
    sites = Counter()
    sources = {}
    for name, path in files:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            call = ast.unparse(node.func)
            if call not in {"subprocess.Popen", "subprocess.run", "subprocess.call", "subprocess.check_call",
                "subprocess.check_output", "asyncio.create_subprocess_exec", "asyncio.create_subprocess_shell",
                "self._popen", "runner", "hidden", "proc_guard.run_tool"}:
                continue
            owner = node
            while owner in parents and not isinstance(owner, (ast.FunctionDef, ast.AsyncFunctionDef)):
                owner = parents[owner]
            key = (name, getattr(owner, "name", "module"), call)
            sites[key] += 1
            sources.setdefault(key, []).append(node)
        # All Python launches through the offline step helper use -I -B. The
        # sole non-Python helper call is PowerShell shortcut creation.
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "hidden":
                assert isinstance(node.args[0], ast.List), name
                argv = node.args[0].elts
                if any(isinstance(v, ast.Constant) and v.value == "-I" for v in argv):
                    assert isinstance(argv[2], ast.Constant) and argv[2].value == "-B", name
                else:
                    assert name == "tools/activate_app_release.py" and "powershell.exe" in ast.unparse(argv[0])
    dashboard_sites = Counter({
        ("dashboard/suite_client.py", "_run", "self._popen"): 1,
        ("dashboard/suite_client.py", "taskkill_tree", "subprocess.run"): 1,  # taskkill
        ("dashboard/proc_guard.py", "run_tool", "subprocess.Popen"): 1,  # preflight Python or media/fsutil
        ("dashboard/analysis.py", "run_command", "proc_guard.run_tool"): 1,  # media tools
        ("dashboard/app_preflight.py", "_run", "proc_guard.run_tool"): 1,  # _probe supplies -I -B
        ("dashboard/app_preflight.py", "export_payload", "subprocess.check_output"): 3,  # git
        ("dashboard/magnet.py", "fetch_magnet_metadata", "proc_guard.run_tool"): 1,  # fsutil
        ("dashboard/size_choice.py", "_spot", "proc_guard.run_tool"): 1,  # media tools
        ("dashboard/size_choice.py", "_thumbs", "proc_guard.run_tool"): 1,  # media tools
        ("dashboard/best_of_both.py", "_loudness", "proc_guard.run_tool"): 1,  # ffmpeg
        ("dashboard/best_of_both.py", "_picture_facts", "proc_guard.run_tool"): 1,  # ffprobe
        ("dashboard/best_of_both.py", "work", "proc_guard.run_tool"): 1,  # ffmpeg
        ("dashboard/film_length.py", "read_picture", "proc_guard.run_tool"): 1,  # ffprobe
        ("dashboard/comparison_routes.py", "_show_in_folder", "subprocess.Popen"): 1,  # explorer.exe
    })
    assert sites == (dashboard_sites if with_dashboard else Counter()) + Counter({
        ("setup/app_launcher.py", "spawn_backend", "subprocess.Popen"): 1,
        ("videosuite/calibration/clips.py", "run", "runner"): 1,  # ffmpeg/ffprobe/dovi
        ("videosuite/calibration/excerpt.py", "_run", "runner"): 1,  # ffmpeg/ffprobe/dovi
        ("tools/verify_app_release.py", "hidden", "subprocess.Popen"): 1,
        ("tools/verify_app_release.py", "_stop_tree", "subprocess.run"): 1,  # taskkill
        ("tools/verify_app_release.py", "verify_release", "hidden"): 1,
        ("tools/activate_app_release.py", "launcher_health", "hidden"): 1,
        ("tools/activate_app_release.py", "install_shortcuts", "hidden"): 1,  # PowerShell
        ("tools/stage_app_payload.py", "runtime_matches", "hidden"): 1,
        ("tools/stage_app_payload.py", "create_runtimes", "hidden"): 2,
        ("tools/stage_app_payload.py", "build_release", "hidden"): 1,
        ("tools/stage_app_payload.py", "source_snapshot", "subprocess.check_output"): 3,  # git
    })
    # pixel.run_pair deliberately supports an injected runner alias.
    pixel_source = (root / "videosuite/pixel.py").read_text(encoding="utf-8")
    assert 'run = runner or subprocess.run' in pixel_source
    assert 'run(pixel_command(' in pixel_source and 'env=env' in pixel_source
    assert 'PYTHONDONTWRITEBYTECODE="1"' in pixel_source
    assert '[command[0], "-B", str(ROOT / "videosuite/offline_runtime.py")' in pixel_source
    backend = (root / "setup/app_launcher.py").read_text(encoding="utf-8")
    assert '[release["dashboard_python"], "-I", "-B",' in backend
    helper = (root / "tools/verify_app_release.py").read_text(encoding="utf-8")
    assert "PYTHONDONTWRITEBYTECODE='1'" in helper
    if with_dashboard:
        preflight = (dashboard / "app_preflight.py").read_text(encoding="utf-8")
        assert "[str(python), '-I', '-B', '-c'" in preflight
        suite = (dashboard / "suite_client.py").read_text(encoding="utf-8")
        assert '[py, "-B", "-m", "videosuite"]' in suite
        assert 'overrides["PYTHONDONTWRITEBYTECODE"] = "1"' in suite
        assert 'prefix.insert(1, "-B")' in suite


def test_readiness_rejects_every_identity_mismatch():
    expected = dict(install_id="i", build_id="b", session_id="a"*32, control_secret="b"*64,
                    pipe_name=r"\\.\pipe\VideoSuite-test")
    ready = dict(expected, pid=456, process_created="133000000000000001", origin="http://127.0.0.1:49152")
    assert launcher.validate_readiness(ready, expected, 456, lambda pid: ready["process_created"])
    for key in expected:
        wrong = dict(ready, **{key: "wrong"})
        with pytest.raises(ValueError):
            launcher.validate_readiness(wrong, expected, 456, lambda pid: ready["process_created"])
    with pytest.raises(ValueError):
        launcher.validate_readiness(ready, expected, 999, lambda pid: ready["process_created"])


@pytest.mark.parametrize("damage", ["wrong-schema", "missing-source", "mixed-build", "wrong-facts", "runtime-mismatch"])
def test_malformed_manifest_is_rejected_even_with_matching_pointer_hash(tmp_path, damage):
    root, pointer, manifest = release_tree(tmp_path)
    if damage == "wrong-schema": manifest["schema"] = "wrong/1"
    if damage == "missing-source": manifest["sources"] = {}
    if damage == "mixed-build": manifest["frontend"]["build_id"] = "other"
    if damage == "wrong-facts": manifest["suite"]["facts_version"] = 2
    if damage == "runtime-mismatch": manifest["runtimes"]["suite"] = ".venv"
    data = json.dumps(manifest).encode()
    (root / "app/releases/build-A/release.json").write_bytes(data)
    pointer["manifest_sha256"] = hashlib.sha256(data).hexdigest()
    (root / "app/current.json").write_text(json.dumps(pointer))
    with pytest.raises(ValueError):
        launcher.resolve_release(root)


def test_browser_failure_preserves_supervisor_and_log_path(tmp_path, monkeypatch):
    root, _, _ = release_tree(tmp_path)
    events, dialogs = [], []
    lease = SimpleNamespace(primary=True, publish=lambda record: events.append("published"),
                            close=lambda: events.append("lease-closed"))
    backend = SimpleNamespace(record={"origin": "http://127.0.0.1:49152"},
        wait=lambda: events.append("waited-for-backend") or 0,
        close=lambda: events.append("backend-closed"))
    monkeypatch.setattr(launcher, "current_user_sid", lambda: "sid")
    monkeypatch.setattr(launcher, "acquire_instance", lambda *args: lease)
    monkeypatch.setattr(launcher, "start_backend", lambda *args: backend)
    assert launcher.launch(root, open_browser=lambda u: False, dialog=dialogs.append) == 0
    assert events == ["published", "waited-for-backend", "backend-closed", "lease-closed"]
    assert "manually" in dialogs[0] and "Log:" in dialogs[0]


def test_identity_failure_dialog_and_log_offer_safe_action(tmp_path, monkeypatch):
    root, _, _ = release_tree(tmp_path)
    monkeypatch.setenv("VIDEOLYZER_DATA_ROOT", str(tmp_path / "app-data"))
    monkeypatch.setattr(launcher, "current_user_sid", lambda: "sid")
    monkeypatch.setattr(launcher, "acquire_instance", lambda *a: SimpleNamespace(primary=True, close=lambda: None))
    def fail(*args):
        expected = dict(install_id="i", build_id="b", session_id="a"*32,
                        control_secret="b"*64, pipe_name=r"\\.\pipe\VideoSuite-test")
        ready = dict(expected, pid=123, process_created="123", origin="http://127.0.0.1:49152")
        launcher.validate_readiness(ready, expected, 456, lambda p: "123")
    monkeypatch.setattr(launcher, "start_backend", fail)
    dialogs = []
    assert launcher.launch(root, open_browser=lambda u: pytest.fail("opened"), dialog=dialogs.append) == 1
    log = next((tmp_path / "app-data/logs").glob("*.log")).read_text()
    for message in (log, dialogs[0]):
        assert "PID/creation time" in message and "restart the app" in message
        assert "b"*64 not in message and "a"*32 not in message


def test_supervisor_crash_kills_child_spawned_before_job_assignment(tmp_path):
    """Real crash: the redirector child predates assignment of the redirector."""
    import time
    root, _, _ = release_tree(tmp_path)
    selected = launcher.resolve_release(root)
    selected["dashboard_python"] = str(Path(sys.executable).with_name("pythonw.exe"))
    ids, ready = tmp_path / "ids.json", tmp_path / "ready.json"
    script = Path(selected["dashboard_root"]) / "app_host.py"
    script.write_text(
        "import json,os,sys,subprocess\nfrom pathlib import Path\n"
        f"sys.path.insert(0,{str(Path(launcher.__file__).parent)!r})\n"
        "from app_instance import process_created\nfrom multiprocessing.connection import PipeConnection\n"
        "h=int(sys.argv[-1])\n"
        "if '--child' not in sys.argv:\n"
        " os.set_handle_inheritable(h,True)\n"
        " p=subprocess.Popen([sys.executable,'-I','-B',__file__,'--child',str(h)],close_fds=False)\n"
        f" Path({str(ids)!r}).write_text(json.dumps([os.getpid(),p.pid]))\n"
        " sys.exit(p.wait())\n"
        "c=PipeConnection(h)\ne=json.loads(c.recv_bytes().decode())\n"
        "r=dict(e['identity'],pid=os.getpid(),process_created=process_created(os.getpid()),origin='http://127.0.0.1:49152')\n"
        "c.send_bytes(json.dumps(dict(record=r,checks=[])).encode())\n"
        "c.recv_bytes()\n", encoding="utf-8")
    config = tmp_path / "release.json"
    config.write_text(json.dumps(selected), encoding="utf-8")
    supervisor_script = tmp_path / "supervisor.py"
    supervisor_script.write_text(
        "import sys,json,time\nfrom pathlib import Path\nfrom types import SimpleNamespace\n"
        f"sys.path.insert(0,{str(Path(launcher.__file__).parent)!r})\nimport app_launcher as l\n"
        "spawn=l.spawn_backend\n"
        "def redirect(*args):\n"
        " p=spawn(*args)\n deadline=time.monotonic()+10\n"
        f" while not Path({str(ids)!r}).exists() and time.monotonic()<deadline: time.sleep(.01)\n"
        " return p\n"
        "l.spawn_backend=redirect\n"
        f"b=l.start_backend(json.loads(Path({str(config)!r}).read_text()),SimpleNamespace(pipe_name={PIPE!r}),Path({str(tmp_path / 'child.log')!r}))\n"
        f"Path({str(ready)!r}).write_text(json.dumps(b.record))\n"
        "time.sleep(30)\n", encoding="utf-8")
    with (tmp_path / "supervisor.log").open("wb") as log:
        supervisor = subprocess.Popen([sys.executable, "-B", str(supervisor_script)],
            stdin=subprocess.DEVNULL, stdout=log, stderr=log, creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            deadline = time.monotonic() + 10
            while not ready.exists() and supervisor.poll() is None and time.monotonic() < deadline:
                time.sleep(.02)
            assert ready.exists(), (tmp_path / "supervisor.log").read_text()
            assert instance.validate_process(json.loads(ready.read_text()))
            supervisor.kill()
            supervisor.wait(timeout=5)
            owned_pids = json.loads(ids.read_text())
            deadline = time.monotonic() + 5
            while any(instance.process_created(pid) for pid in owned_pids) and time.monotonic() < deadline:
                time.sleep(.02)
            assert all(instance.process_created(pid) is None for pid in owned_pids)
        finally:
            if supervisor.poll() is None:
                supervisor.kill()
                supervisor.wait(timeout=5)
            # Only test-created identities may be stopped on assertion failure.
            if ids.exists():
                for pid in json.loads(ids.read_text()):
                    created = instance.process_created(pid)
                    if created:
                        owned = instance.RetainedProcess(pid, created)
                        owned.kill()
                        owned.wait()
                        owned.close()


@pytest.mark.parametrize("bad_identity", [False, True])
def test_inherited_handle_bootstrap_and_owned_failure_cleanup(tmp_path, monkeypatch, bad_identity):
    """Real hidden child and inherited duplex handle; synthetic backend has no socket."""
    import os
    root, _, _ = release_tree(tmp_path)
    selected = launcher.resolve_release(root)
    # Exercise transport with the explicitly configured test interpreter's pythonw.
    selected["dashboard_python"] = str(Path(sys.executable).with_name("pythonw.exe"))
    script = Path(selected["dashboard_root"]) / "app_host.py"
    script.write_text(
        "import json,os,sys,time\n"
        "from multiprocessing.connection import PipeConnection\n"
        f"sys.path.insert(0,{str(Path(launcher.__file__).parent)!r})\n"
        "from app_instance import process_created\n"
        "c=PipeConnection(int(sys.argv[-1]))\n"
        "e=json.loads(c.recv_bytes().decode())\n"
        "r=dict(e['identity'],pid=os.getpid(),process_created=process_created(os.getpid()),origin='http://127.0.0.1:49152')\n"
        + ("r['session_id']='c'*32\n" if bad_identity else "") +
        "assert e['identity']['control_secret'] not in str(sys.argv)\n"
        "assert e['identity']['control_secret'] not in str(dict(os.environ))\n"
        "c.send_bytes(json.dumps(dict(record=r,checks=[])).encode())\n"
        "c.recv_bytes()\n")
    actual_spawn = launcher.spawn_backend
    owned = []
    def spawn(*args):
        proc = actual_spawn(*args)
        owned.append(proc)
        return proc
    monkeypatch.setattr(launcher, "spawn_backend", spawn)
    lease = SimpleNamespace(pipe_name=r"\\.\pipe\VideoSuite-test")
    log = tmp_path / "transport.log"
    if bad_identity:
        with pytest.raises(ValueError, match="identity mismatch"):
            launcher.start_backend(selected, lease, log)
        assert owned[0].poll() is not None
    else:
        backend = launcher.start_backend(selected, lease, log)
        try:
            assert backend.process.poll() is None
            assert instance.validate_process(backend.record)
            backend.channel.send_bytes(b"exit")
            assert backend.wait() == 0
            assert backend.record["control_secret"] not in log.read_text()
        finally:
            backend.close()


def test_concurrent_second_install_launch_uses_real_uuid_mutex_and_authenticated_pipe(tmp_path, monkeypatch):
    import os
    import threading
    import uuid
    root, _, _ = release_tree(tmp_path)
    monkeypatch.setenv("VIDEOLYZER_DATA_ROOT", str(tmp_path / "app"))
    namespace = "VideoSuite-test-" + uuid.uuid4().hex
    sid = instance.current_user_sid()
    monkeypatch.setattr(launcher, "acquire_instance", lambda user, install: instance.InstanceLease(
        user, install, namespace=namespace, timeout=5))
    published, release = threading.Event(), threading.Event()
    starts, opened, dialogs, results = [], [], [], []
    def start(selected, lease, log):
        starts.append(selected["install_id"])
        record = instance.make_record(install_id=selected["install_id"], build_id=selected["build_id"],
            session_id="a"*32, pid=os.getpid(), process_created=instance.process_created(os.getpid()),
            origin="http://127.0.0.1:49321", pipe_name=lease.pipe_name, control_secret="b"*64)
        def wait():
            published.set()
            assert release.wait(10)
            return 0
        return SimpleNamespace(record=record, wait=wait, close=lambda: None)
    monkeypatch.setattr(launcher, "start_backend", start)
    first = threading.Thread(target=lambda: results.append(launcher.launch(root,
        open_browser=lambda url: opened.append(url) or True, dialog=dialogs.append)))
    first.start()
    try:
        assert published.wait(5)
        assert launcher.launch(tmp_path / "second-install", open_browser=lambda url: pytest.fail("secondary browser"),
                               dialog=dialogs.append) == 0
        assert starts == ["install-A"]
        assert opened == ["http://127.0.0.1:49321"] * 2
        assert "install-A" in dialogs[0]
    finally:
        release.set()
        first.join(10)
    assert not first.is_alive()
    assert results == [0]


def test_release_runtime_junction_is_refused(tmp_path):
    import _winapi
    root, pointer, manifest = release_tree(tmp_path)
    target = tmp_path / "foreign-runtime"
    target.mkdir()
    junction = root / "runtimes/redirect"
    _winapi.CreateJunction(str(target), str(junction))
    pointer["runtimes"]["suite"] = "runtimes/redirect"
    manifest["runtimes"]["suite"] = "runtimes/redirect"
    data = json.dumps(manifest).encode()
    (root / "app/releases/build-A/release.json").write_bytes(data)
    pointer["manifest_sha256"] = hashlib.sha256(data).hexdigest()
    (root / "app/current.json").write_text(json.dumps(pointer))
    with pytest.raises(ValueError, match="reparse"):
        launcher.resolve_release(root)


def test_backend_readiness_wait_is_the_named_budget_and_stops_its_own_child(tmp_path, monkeypatch):
    """The readiness wait covers the Dashboard's whole bounded preflight (task
    InstFix2), and an expired wait still stops only the launcher's own child."""
    assert launcher.READINESS_TIMEOUT_S >= 1500
    root, _, _ = release_tree(tmp_path)
    selected = launcher.resolve_release(root)
    selected["dashboard_python"] = str(Path(sys.executable).with_name("pythonw.exe"))
    (Path(selected["dashboard_root"]) / "app_host.py").write_text("import time\ntime.sleep(60)\n")
    actual_spawn = launcher.spawn_backend
    owned = []
    monkeypatch.setattr(launcher, "spawn_backend", lambda *args: owned.append(actual_spawn(*args)) or owned[-1])
    monkeypatch.setattr(launcher, "READINESS_TIMEOUT_S", 1.0)
    with pytest.raises(TimeoutError, match="readiness"):
        launcher.start_backend(selected, SimpleNamespace(pipe_name=r"\\.\pipe\VideoSuite-test"), tmp_path / "log")
    assert owned and owned[0].poll() is not None


@pytest.mark.parametrize("damage", [None, "unrelated", "created", "secret"])
@pytest.mark.parametrize("job_available", [True, False])
def test_real_redirector_readiness_and_tree_cleanup(tmp_path, monkeypatch, damage, job_available):
    """A real Windows parent redirects to a real child holding the readiness pipe."""
    import os
    import time
    root, _, _ = release_tree(tmp_path)
    selected = launcher.resolve_release(root)
    selected["dashboard_python"] = str(Path(sys.executable).with_name("pythonw.exe"))
    script = Path(selected["dashboard_root"]) / "app_host.py"
    ids = tmp_path / "owned-pids.json"
    (script.parent / "sealed_import.py").write_text("value = 1\n", encoding="utf-8")
    script.write_text(
        "import json,os,sys,subprocess,time\n"
        "from pathlib import Path\n"
        "sys.path.insert(0,str(Path(__file__).parent))\n"
        "import sealed_import\n"
        "assert sys.dont_write_bytecode\n"
        f"sys.path.insert(0,{str(Path(launcher.__file__).parent)!r})\n"
        "from app_instance import process_created\n"
        "from multiprocessing.connection import PipeConnection\n"
        "h=int(sys.argv[-1])\n"
        "if '--child' not in sys.argv:\n"
        " os.set_handle_inheritable(h,True)\n"
        " p=subprocess.Popen([sys.executable,'-I','-B',__file__,'--child',str(h)],close_fds=False)\n"
        f" Path({str(ids)!r}).write_text(json.dumps([os.getpid(),p.pid]))\n"
        " sys.exit(p.wait())\n"
        "c=PipeConnection(h)\n"
        "e=json.loads(c.recv_bytes().decode())\n"
        "r=dict(e['identity'],pid=os.getpid(),process_created=process_created(os.getpid()),origin='http://127.0.0.1:49152')\n"
        + (f"r.update(pid={os.getpid()},process_created={instance.process_created(os.getpid())!r})\n" if damage == "unrelated" else "")
        + ("r['process_created']=str(int(r['process_created'])+1)\n" if damage == "created" else "")
        + ("r['control_secret']='f'*64\n" if damage == "secret" else "")
        + "c.send_bytes(json.dumps(dict(record=r,checks=[])).encode())\n"
        "try: c.recv_bytes()\n"
        "except EOFError: time.sleep(30)\n", encoding="utf-8")
    if not job_available:
        monkeypatch.setattr(launcher, "SupervisorJob", lambda: (_ for _ in ()).throw(OSError("test")))
    lease = SimpleNamespace(pipe_name=r"\\.\pipe\VideoSuite-test")
    backend = None
    try:
        if damage:
            with pytest.raises(ValueError, match="identity mismatch"):
                launcher.start_backend(selected, lease, tmp_path / "log")
        else:
            backend = launcher.start_backend(selected, lease, tmp_path / "log")
            parent_pid, child_pid = json.loads(ids.read_text())
            assert backend.process.pid == parent_pid
            assert backend.record["pid"] == child_pid != parent_pid
            assert instance.validate_process(backend.record)
            # Kill only our redirector: supervision must still follow the real server.
            backend.process.kill()
            backend.process.wait(timeout=5)
            assert instance.validate_process(backend.record)
            backend.channel.send_bytes(b"quit")
            assert backend.wait() == 0
            assert not list(root.rglob("__pycache__"))
    finally:
        if backend:
            backend.close()
        if ids.exists():
            owned_pids = json.loads(ids.read_text())
            deadline = time.monotonic() + 5
            while any(instance.process_created(p) for p in owned_pids) and time.monotonic() < deadline:
                time.sleep(.02)
            alive = [p for p in owned_pids if instance.process_created(p)]
            # Test-owned emergency cleanup only, even when the RED implementation leaks.
            import ctypes
            from ctypes import wintypes
            win = instance.Windows()
            win.k.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
            for pid in alive:
                handle = win.k.OpenProcess(1, False, pid)
                if handle:
                    win.k.TerminateProcess(handle, 1)
                    win.k.CloseHandle(handle)
            assert alive == [], f"owned backend survived cleanup: {alive}"


def _emergency_stop(pids):
    """Test-owned emergency cleanup only (PIDs recorded by our own stub)."""
    import ctypes
    from ctypes import wintypes
    win = instance.Windows()
    win.k.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    for pid in pids:
        if instance.process_created(pid):
            handle = win.k.OpenProcess(1, False, pid)
            if handle:
                win.k.TerminateProcess(handle, 1)
                win.k.CloseHandle(handle)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows venv redirector")
@pytest.mark.parametrize("damage", [None, "secret"])
def test_actual_windows_venv_pythonw_redirector_readiness_quit_and_no_bytecode(tmp_path, damage):
    """Installed QA F1/F2 layout: a REAL private-venv pythonw.exe redirector.

    The venv launcher re-spawns the base pythonw.exe, so Popen returns the
    redirector PID while the readiness record carries the real child's PID.
    Readiness must accept exactly that verified descendant, Quit must reach the
    real server, and nothing may write bytecode into the sealed dashboard root.
    """
    import time
    venv = tmp_path / "private venv"
    subprocess.run([sys.executable, "-I", "-B", "-m", "venv", "--without-pip", str(venv)], check=True,
                   stdin=subprocess.DEVNULL, capture_output=True, timeout=120,
                   creationflags=subprocess.CREATE_NO_WINDOW)
    redirector = venv / "Scripts/pythonw.exe"
    assert redirector.is_file()
    root, _, _ = release_tree(tmp_path)
    selected = launcher.resolve_release(root)
    selected["dashboard_python"] = str(redirector)
    dashboard = Path(selected["dashboard_root"])
    (dashboard / "sealed_import.py").write_text("value = 1\n", encoding="utf-8")
    ids = tmp_path / "server-pid.json"
    (dashboard / "app_host.py").write_text(
        "import json,os,sys\n"
        "from pathlib import Path\n"
        "sys.path.insert(0,str(Path(__file__).parent))\n"
        "import sealed_import\n"
        f"sys.path.insert(0,{str(Path(launcher.__file__).parent)!r})\n"
        "from app_instance import process_created\n"
        "from multiprocessing.connection import PipeConnection\n"
        f"Path({str(ids)!r}).write_text(json.dumps(os.getpid()))\n"
        "c=PipeConnection(int(sys.argv[-1]))\n"
        "e=json.loads(c.recv_bytes().decode())\n"
        "r=dict(e['identity'],pid=os.getpid(),process_created=process_created(os.getpid()),origin='http://127.0.0.1:49152')\n"
        + ("r['control_secret']='f'*64\n" if damage == "secret" else "")
        + "c.send_bytes(json.dumps(dict(record=r,checks=[])).encode())\n"
        "c.recv_bytes()\n", encoding="utf-8")
    lease = SimpleNamespace(pipe_name=PIPE)
    backend, pids = None, []
    try:
        if damage:
            with pytest.raises(launcher.ReadinessIdentityError, match="authentication failed"):
                launcher.start_backend(selected, lease, tmp_path / "log")
        else:
            backend = launcher.start_backend(selected, lease, tmp_path / "log")
            server = json.loads(ids.read_text())
            pids = [backend.process.pid, server]
            assert backend.record["pid"] == server != backend.process.pid
            assert instance.process_parents()[server] == backend.process.pid
            assert instance.validate_process(backend.record)
            backend.channel.send_bytes(b"quit")
            assert backend.wait() == 0
        if ids.exists():
            pids = sorted({*pids, json.loads(ids.read_text())})
        assert not list(dashboard.rglob("__pycache__")), "backend wrote bytecode into the sealed release"
    finally:
        if backend:
            backend.close()
        deadline = time.monotonic() + 5
        while any(instance.process_created(p) for p in pids) and time.monotonic() < deadline:
            time.sleep(.02)
        alive = [p for p in pids if instance.process_created(p)]
        _emergency_stop(alive)
        assert alive == [], f"owned backend survived cleanup: {alive}"


def test_stable_launcher_disables_bytecode_before_importing_supervisor_code():
    """The shortcut runs the private base pythonw.exe without -B; the launcher
    must not leave __pycache__ beside the installed stable launcher files."""
    import ast
    source = (Path(launcher.__file__).parent / "launch_app.pyw").read_text(encoding="utf-8")
    body = ast.parse(source).body
    flag = next(i for i, node in enumerate(body) if ast.unparse(node) == "sys.dont_write_bytecode = True")
    first_local = next(i for i, node in enumerate(body)
                       if isinstance(node, ast.ImportFrom) and node.module == "app_launcher")
    assert flag < first_local


def test_retained_kill_tolerates_a_process_that_is_already_exiting():
    """TerminateProcess refuses (ACCESS_DENIED) a process that is exiting; the
    handle signals moments later. That race must not raise from cleanup."""
    class Refuse:
        argtypes = None
        def __call__(self, handle, code):
            return 0  # ERROR_ACCESS_DENIED from an exiting process
    # An immediate poll still reports "running"; only a bounded wait sees the exit.
    k = SimpleNamespace(TerminateProcess=Refuse(), WaitForSingleObject=lambda handle, ms: 0x102 if ms == 0 else 0)
    process = instance.RetainedProcess.__new__(instance.RetainedProcess)
    process.win, process.pid, process._handle = SimpleNamespace(k=k), 7, 99
    process.kill()  # must not raise


def test_tree_close_stops_every_member_even_when_one_refuses(monkeypatch):
    killed, closed = [], []
    def member(pid, created, refuse=False):
        def kill():
            killed.append(pid)
            if refuse:
                raise PermissionError(5, "Access is denied")
        return SimpleNamespace(pid=pid, created=created, kill=kill, poll=lambda: 0, _handle=pid,
                               close=lambda: closed.append(pid),
                               win=SimpleNamespace(k=SimpleNamespace(WaitForSingleObject=lambda h, ms: 0)))
    tree = instance.ProcessTree.__new__(instance.ProcessTree)
    tree.members = {1: member(1, "100", refuse=True), 2: member(2, "200"), 3: member(3, "300", refuse=True)}
    monkeypatch.setattr(tree, "discover", lambda: None)
    assert tree.close() == []
    assert killed == [3, 2, 1] and sorted(closed) == [1, 2, 3]


def test_backend_close_reaches_the_real_server_tree_when_earlier_steps_fail():
    events = []
    def fail(name):
        def run(*a, **k):
            events.append(name)
            raise OSError(name)
        return run
    backend = launcher.Backend(
        SimpleNamespace(poll=lambda: None, wait=lambda timeout: events.append("redirector-waited")),
        SimpleNamespace(close=fail("channel")), SimpleNamespace(close=fail("job")), {"pid": 2},
        SimpleNamespace(close=lambda: events.append("tree-closed") or []))
    with pytest.raises(OSError):
        backend.close()
    assert events == ["channel", "job", "tree-closed", "redirector-waited"]
