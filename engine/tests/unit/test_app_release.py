"""Transactional upgrades: faults must leave the existing installation launchable."""
import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
import activate_app_release as activate
import verify_app_release as verify
import stage_app_payload as stage


CAPS = ['offline_payload', 'calibration', 'compare_all', 'quick_recommendations']


def complete_release(tmp_path, version='0.7.0', caps=None):
    """Tiny hash-complete release; native smoke alone is injected."""
    caps = list(CAPS if caps is None else caps)
    root = tmp_path / 'install with spaces'
    release = root / 'app/releases/previous'
    names = ['dashboard/app_host.py', 'dashboard/app_preflight.py',
             'dashboard/dist/index.html', 'dashboard/app-payload.json',
             'suite/videosuite/__init__.py', 'suite/videosuite/cli.py', 'suite/videosuite/offline_runtime.py',
             'suite/videosuite/calibration/__init__.py', 'suite/videosuite/calibration/catalogue.json',
             'suite/installer/requirements-suite-plan4b.txt',
             'dashboard/requirements-app-lock.txt', 'dashboard/package-lock.json']
    stable = ['setup/launch_app.pyw', 'setup/app_launcher.py', 'setup/app_instance.py',
              'tools/activate_app_release.py', 'tools/verify_app_release.py', 'tools/stage_app_payload.py']
    for name in names + ['suite/' + n for n in stable]:
        path = release / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('fixture')
    (release / 'suite/videosuite/__init__.py').write_text('__version__ = %r\n' % version)
    (release / 'suite/videosuite/cli.py').write_text('CAPABILITIES = %r\n' % (caps,))
    (release / 'suite/videosuite/offline_runtime.py').write_text(
        'def verify_offline_assets(manifest, root): return []\n')
    sources = {k: dict(revision='a'*40, tree_hash='b'*64) for k in ('comparizer', 'dashboard')}
    locks = {k: verify.digest(release / n) for k, n in zip(
        ('suite_sha256', 'dashboard_sha256', 'npm_sha256'),
        ('suite/installer/requirements-suite-plan4b.txt', 'dashboard/requirements-app-lock.txt', 'dashboard/package-lock.json'))}
    frontend = dict(build_id='previous', entry='dist/index.html')
    backend = dict(build_id='previous', entry='app_host.py')
    component = dict(schema='videosuite-dashboard-artifact/1', build_id='previous',
                     frontend=frontend, backend=backend, source=sources['dashboard'],
                     locks={k:v for k,v in locks.items() if k != 'suite_sha256'}, files=[])
    (release / 'dashboard/dashboard-manifest.json').write_text(json.dumps(component))
    manifest = dict(schema='videosuite-app-release/1', build_channel='release', qa_dirty=False,
        build_id='previous', install_profile='rtx3050ti-cu126-py311', sources=sources,
        suite=dict(version=version, facts_version=3, engine_tag='f0e29493',
                   capabilities=caps, schemas={}, rules_versions={}),
        frontend=frontend, backend=backend, locks=locks, tools=[], models=[],
        runtimes={k:'runtimes/lock/'+k for k in ('suite','dashboard')}, required_free_bytes=0,
        files=[dict(path=p.relative_to(release).as_posix(), size=p.stat().st_size,
                    sha256=verify.digest(p)) for p in release.rglob('*') if p.is_file()])
    (release / 'release.json').write_text(json.dumps(manifest))
    current = dict(build_id='current', install_id='test-install', runtimes=manifest['runtimes'])
    (root / 'app/current.json').write_text(json.dumps(current))
    (root / 'app/previous.json').write_bytes(b'old previous pointer')
    for name in stable + ['runtimes/lock/suite/Scripts/python.exe', 'shortcuts/old.lnk']:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b'old bytes')
    return root, manifest


@pytest.mark.parametrize('smoke_ok', [True, False])
def test_standalone_activation_real_verifier_clean_shell(tmp_path, monkeypatch, smoke_ok):
    import contextlib
    import os
    root, manifest = complete_release(tmp_path)
    before = {p.relative_to(root):p.read_bytes() for p in root.rglob('*') if p.is_file()}
    monkeypatch.delenv('VIDEOLYZER_DATA_ROOT', raising=False)
    monkeypatch.setattr(activate, 'maintenance_lease', lambda *_: contextlib.nullcontext())
    smoke_roots = []
    def smoke(argv, *, budget, **kwargs):
        assert budget == 'preflight'
        scratch = Path(argv[-1])
        assert scratch.is_dir() and str(scratch) == os.environ['VIDEOLYZER_DATA_ROOT']
        smoke_roots.append(scratch)
        return json.dumps([dict(status='ok' if smoke_ok else 'error')])
    monkeypatch.setattr(verify, 'hidden', smoke)
    monkeypatch.setattr(activate, 'launcher_health', lambda *_: None)
    monkeypatch.setattr(activate, 'install_shortcuts', lambda *_: [])
    monkeypatch.setattr(sys, 'argv', ['activate', '--install-root', str(root),
        '--release-id', 'previous', '--expected-previous', 'current'])
    if smoke_ok:
        activate.main()
        assert json.loads((root / 'app/current.json').read_text())['build_id'] == 'previous'
    else:
        with pytest.raises(ValueError, match='preflight refused'):
            activate.main()
        assert {p.relative_to(root):p.read_bytes() for p in root.rglob('*') if p.is_file()} == before
    assert smoke_roots and all(not p.exists() for p in smoke_roots)
    assert 'VIDEOLYZER_DATA_ROOT' not in os.environ


def test_qa_manifest_cannot_verify_as_distributable_release(tmp_path):
    root, manifest = complete_release(tmp_path)
    manifest['build_channel'] = 'qa'
    with pytest.raises(ValueError, match='QA|channel'):
        verify.verify_release(root / 'app/releases/previous', manifest,
                              smoke=False, expected_channel='release')


def test_release_provisions_from_fresh_extraction_without_qa_ledger(tmp_path, monkeypatch):
    import contextlib
    import shutil
    original, manifest = complete_release(tmp_path / 'fixture')
    payload = tmp_path / 'ordinary temp extraction'
    shutil.copytree(original / 'app/releases/previous', payload / 'release')
    root = tmp_path / 'new install'
    monkeypatch.setenv('VIDEOLYZER_DATA_ROOT', str(tmp_path / 'smoke data'))
    monkeypatch.setattr(stage, 'maintenance_lease', lambda *_:contextlib.nullcontext())
    monkeypatch.setattr(stage, 'fixed_local_drive', lambda *_:pytest.fail('QA disk queried'))
    monkeypatch.setattr(stage, 'check_remaining_peak', lambda **kw:pytest.fail('QA ledger used'))
    monkeypatch.setattr(stage, 'create_runtimes', lambda *a, **kw:None)
    monkeypatch.setattr(stage, 'check_install_space', lambda *a, **kw:dict(required_bytes=kw['required_bytes']))
    monkeypatch.setattr(verify, 'hidden', lambda *_, **__:json.dumps([dict(status='ok')]))
    monkeypatch.setattr(activate, 'launcher_health', lambda *_:None)
    monkeypatch.setattr(activate, 'install_shortcuts', lambda *_:[])
    stage.provision_release(payload, manifest, root)
    assert json.loads((root / 'app/current.json').read_text())['build_id'] == 'previous'
    assert not (payload / 'space-state.json').exists()


def test_qa_activation_preserves_production_shortcut_bytes(tmp_path, monkeypatch):
    import os
    root, manifest = complete_release(tmp_path)
    manifest['build_channel'] = 'qa'
    (root / 'app/releases/previous/release.json').write_text(json.dumps(manifest))
    (root / 'app/current.json').write_text(json.dumps(dict(release='app/releases/previous')))
    monkeypatch.setenv('APPDATA', str(tmp_path / 'roaming'))
    monkeypatch.setenv('USERPROFILE', str(tmp_path / 'profile'))
    icon = root / 'app/releases/previous/suite/assets/app.ico'
    icon.parent.mkdir(parents=True, exist_ok=True)
    icon.write_bytes(b'icon')
    folders = [tmp_path / 'roaming/Microsoft/Windows/Start Menu/Programs', tmp_path / 'profile/Desktop']
    for folder in folders:
        folder.mkdir(parents=True)
        (folder / '4K Video Comparator.lnk').write_bytes(b'production shortcut')
    def shortcut(argv, *, budget, **kwargs):
        assert budget == 'shortcut'
        assert Path(os.environ['VC_ICON']) == icon and 'IconLocation' in argv[-1]
        Path(os.environ['VC_LINK']).write_bytes(b'QA shortcut')
    monkeypatch.setattr(activate, 'hidden', shortcut)
    saved = activate.install_shortcuts(root)
    assert all((p / '4K Video Comparator.lnk').read_bytes() == b'production shortcut' for p in folders)
    assert all((p / '4K Video Comparator QA.lnk').read_bytes() == b'QA shortcut' for p in folders)
    activate.restore(saved)
    assert all((p / '4K Video Comparator.lnk').read_bytes() == b'production shortcut' for p in folders)
    assert all(not (p / '4K Video Comparator QA.lnk').exists() for p in folders)


@pytest.mark.parametrize('phase', ['after_copy', 'after_env', 'after_verification', 'before_switch'])
def test_failed_upgrade_keeps_previous_pointer_runtime_and_shortcut(tmp_path, monkeypatch, phase):
    from test_app_launcher import release_tree, launcher
    root, pointer, manifest = release_tree(tmp_path)
    current = root / 'app/current.json'
    old_current = current.read_bytes()
    old_runtime = {str(p.relative_to(root)): p.read_bytes() for p in (root / 'runtimes').rglob('*') if p.is_file()}
    shortcut = root / 'old.lnk'
    shortcut.write_bytes(b'legacy shortcut')
    import contextlib
    monkeypatch.setattr(stage, 'maintenance_lease', lambda *a: contextlib.nullcontext())
    monkeypatch.setattr(stage, 'check_install_space', lambda *a, **kw: {})
    payload=tmp_path/'payload'
    (payload/'release').mkdir(parents=True)
    (payload/'release/new-code.py').write_text('new release')
    (payload/'acquisitions.json').write_text('{"runtime_reuse":{"proven":true}}')
    def environment(*a, **kw):
        path=root/'runtimes/new/Scripts/python.exe'
        path.parent.mkdir(parents=True)
        path.write_bytes(b'new runtime')
    monkeypatch.setattr(stage, 'create_runtimes', environment)
    monkeypatch.setattr(stage, 'verify_release', lambda *a, **kw: dict(releasable=True))
    def fault(value):
        if value == phase:
            raise RuntimeError('injected '+phase)
    with pytest.raises(RuntimeError, match='injected'):
        stage.provision_release(payload, {'build_id':'new','build_channel':'release'}, root, fault=fault)
    current_bytes = current.read_bytes()
    assert current_bytes == old_current
    assert all((root/name).read_bytes()==data for name,data in old_runtime.items())
    assert (root/'app/releases/new/new-code.py').read_text()=='new release'
    assert shortcut.read_bytes() == b'legacy shortcut'
    assert launcher.resolve_release(root)['build_id'] == pointer['build_id']


def test_upgrade_refuses_any_active_comparison_or_calibration_write(tmp_path, monkeypatch):
    import contextlib
    calls=[]
    @contextlib.contextmanager
    def busy(*args):
        raise RuntimeError('active comparison/calibration; use Quit before upgrade')
        yield
    monkeypatch.setattr(stage, 'maintenance_lease', busy)
    monkeypatch.setattr(stage, 'copy_release', lambda *a, **k: calls.append('copy'))
    switched = False
    with pytest.raises(RuntimeError, match='active'):
        stage.provision_release(tmp_path / 'payload', {}, tmp_path)
        switched = True
    assert switched is False and calls == []


def test_activation_health_failure_restores_both_pointers_and_stable_launcher(tmp_path, monkeypatch):
    from test_app_launcher import release_tree
    import contextlib
    import shutil
    root, pointer, manifest = release_tree(tmp_path)
    current = root / 'app/current.json'
    old_current = current.read_bytes()
    previous = root / 'app/previous.json'
    previous.write_bytes(b'previous evidence')
    old = root / pointer['release']
    new = old.with_name('build-B')
    shutil.copytree(old, new)
    manifest['build_id'] = 'build-B'
    manifest['frontend']['build_id'] = manifest['backend']['build_id'] = 'build-B'
    (new / 'release.json').write_text(json.dumps(manifest))
    stable=('setup/launch_app.pyw','setup/app_launcher.py','setup/app_instance.py',
            'tools/activate_app_release.py','tools/verify_app_release.py','tools/stage_app_payload.py')
    for name in stable:
        source=new/'suite'/name
        source.parent.mkdir(parents=True,exist_ok=True)
        source.write_bytes(b'new launcher')
        target=root/name
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(b'old launcher')
    monkeypatch.setattr(activate, 'maintenance_lease', lambda *a: contextlib.nullcontext())
    monkeypatch.setattr(activate, 'verify_release', lambda *a, **k: {'releasable': True})
    monkeypatch.setattr(activate, 'launcher_health', lambda *a: (_ for _ in ()).throw(RuntimeError('health failed')))
    with pytest.raises(RuntimeError, match='health failed'):
        activate.activate_release(root, 'build-B', expected_previous='build-A')
    assert current.read_bytes() == old_current
    assert previous.read_bytes() == b'previous evidence'
    assert all((root/name).read_bytes()==b'old launcher' for name in stable)


def test_verify_release_rejects_component_and_file_hash_drift(tmp_path):
    from test_app_launcher import release_tree
    root, pointer, manifest = release_tree(tmp_path)
    release = root / pointer['release']
    manifest['backend']['build_id'] = 'foreign'
    manifest.update(build_channel='release', qa_dirty=False)
    with pytest.raises(ValueError, match='identity'):
        verify.verify_release(release, manifest, smoke=False)


def test_sealed_release_still_rejects_unlisted_bytecode(tmp_path):
    root, manifest = complete_release(tmp_path)
    release = root / 'app/releases/previous'
    verify.verify_release(release, manifest, smoke=False)
    cache = release / 'dashboard/__pycache__/app_host.cpython-311.pyc'
    cache.parent.mkdir()
    cache.write_bytes(b'unlisted bytecode')
    with pytest.raises(ValueError, match='unlisted or missing files'):
        verify.verify_release(release, manifest, smoke=False)


def test_real_maintenance_lease_refuses_launcher_and_calibration_lock(tmp_path,monkeypatch):
    import app_instance
    from types import SimpleNamespace
    from videosuite.calibration.lock import locked,LockTimeout
    settings=tmp_path/'isolated/settings.json'
    monkeypatch.setenv('VIDEOSUITE_SETTINGS',str(settings))
    closed=[]
    lease=SimpleNamespace(primary=False,close=lambda:closed.append(True))
    monkeypatch.setattr(app_instance,'acquire_instance',lambda *a:lease)
    monkeypatch.setattr(app_instance,'current_user_sid',lambda:'test-sid')
    with pytest.raises(RuntimeError,match='active'):
        with activate.maintenance_lease(tmp_path): pytest.fail('entered active maintenance')
    assert closed==[True] and not settings.parent.exists()
    lease.primary=True
    with locked(settings,timeout_s=0):
        with pytest.raises(LockTimeout):
            with activate.maintenance_lease(tmp_path): pytest.fail('entered locked calibration')
    with activate.maintenance_lease(tmp_path): pass
    assert closed==[True,True,True]


def _rehash(release, manifest):
    manifest['files'] = [dict(path=p.relative_to(release).as_posix(), size=p.stat().st_size,
                              sha256=verify.digest(p))
                         for p in release.rglob('*') if p.is_file() and p.name != 'release.json']


@pytest.mark.parametrize('version', ['0.7.0', '0.8.0'])
def test_verify_derives_suite_version_and_capabilities_from_staged_content(tmp_path, version):
    root, manifest = complete_release(tmp_path, version=version)
    result = verify.verify_release(root / 'app/releases/previous', manifest, smoke=False)
    assert result['releasable'] is True


def test_verify_rejects_manifest_version_not_matching_staged_suite(tmp_path):
    root, manifest = complete_release(tmp_path)
    manifest['suite']['version'] = '0.6.0'
    with pytest.raises(ValueError, match='suite identity'):
        verify.verify_release(root / 'app/releases/previous', manifest, smoke=False)
    del manifest['suite']['version']
    with pytest.raises(ValueError, match='suite identity'):
        verify.verify_release(root / 'app/releases/previous', manifest, smoke=False)


@pytest.mark.parametrize('caps', [CAPS[:-1], CAPS + ['unlisted_extra'], ['offline_payload'], []])
def test_verify_rejects_unlisted_or_missing_capability_set(tmp_path, caps):
    root, manifest = complete_release(tmp_path)
    manifest['suite']['capabilities'] = caps
    with pytest.raises(ValueError, match='suite identity'):
        verify.verify_release(root / 'app/releases/previous', manifest, smoke=False)


@pytest.mark.parametrize('name,text', [
    ('suite/videosuite/__init__.py', '__version__ = "0.6.0"'),
    ('suite/videosuite/cli.py', 'CAPABILITIES = ["offline_payload"]')])
def test_verify_rejects_tampered_suite_content_hash_mismatch(tmp_path, name, text):
    root, manifest = complete_release(tmp_path)
    release = root / 'app/releases/previous'
    (release / name).write_text(text)
    with pytest.raises(ValueError, match='hash mismatch'):
        verify.verify_release(release, manifest, smoke=False)


@pytest.mark.parametrize('name,text', [
    ('suite/videosuite/__init__.py', 'x = 1'),
    ('suite/videosuite/cli.py', 'CAPABILITIES = [i for i in range(3)]')])
def test_verify_rejects_undeclared_suite_identity_even_when_rehashed(tmp_path, name, text):
    root, manifest = complete_release(tmp_path)
    release = root / 'app/releases/previous'
    (release / name).write_text(text)
    _rehash(release, manifest)
    with pytest.raises(ValueError, match='suite identity'):
        verify.verify_release(release, manifest, smoke=False)


# --- Per-step subprocess budgets, streaming and failure causes (task InstFix2) ---

def _alive(pid):
    import ctypes
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.restype = ctypes.c_void_p
    handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    try:
        code = ctypes.c_ulong()
        kernel.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(code))
        return code.value == 259  # STILL_ACTIVE
    finally:
        kernel.CloseHandle(ctypes.c_void_p(handle))


def test_install_budgets_are_explicit_and_consistent():
    """Every child kind has its own documented budget. Native preflight and the
    launcher's readiness wait cover the Dashboard preflight's bounded total."""
    sys.path.insert(0, str(ROOT / 'setup'))
    import app_instance
    import app_launcher
    budgets = verify.BUDGETS
    assert set(budgets) == {'probe', 'venv', 'pip_suite', 'pip_dashboard', 'preflight',
                            'launcher_resolution', 'shortcut'}
    # Installed QA resume 3 measured the suite install (115 wheels) at 3090.6 s on
    # the exFAT QA disk: 86 % of the old 3600 s. Keep at least twice that worst
    # measured case, but stay a bounded budget (installed QA F2).
    assert budgets['pip_suite'] == 7200 and budgets['pip_suite'] >= 2 * 3090.6
    assert budgets['pip_suite'] > budgets['pip_dashboard'] > budgets['venv']
    assert budgets['pip_dashboard'] >= 600 and budgets['venv'] >= 300
    assert budgets['preflight'] >= verify.DASHBOARD_PREFLIGHT_TOTAL_S + 300
    assert app_launcher.READINESS_TIMEOUT_S >= verify.DASHBOARD_PREFLIGHT_TOTAL_S + 300
    assert app_instance.STARTUP_WAIT_S >= app_launcher.READINESS_TIMEOUT_S
    dashboard = Path(r'D:\Videolyzer\videolyzer-dashboard\app_preflight.py')
    if dashboard.is_file():
        import ast
        values = {node.targets[0].id: ast.literal_eval(node.value) for node in ast.parse(
            dashboard.read_text(encoding='utf-8')).body if isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name) and node.targets[0].id.endswith('_S')}
        assert values['PREFLIGHT_TOTAL_BUDGET_S'] == verify.DASHBOARD_PREFLIGHT_TOTAL_S


def test_step_runner_streams_output_and_stops_the_whole_tree_at_its_budget(tmp_path, monkeypatch, capsys):
    import re
    import time
    marker = tmp_path / 'grandchild.pid'
    code = ("import subprocess,sys,time;"
            "g=subprocess.Popen([sys.executable,'-c','import time;time.sleep(120)']);"
            "open(sys.argv[1],'w').write(str(g.pid));"
            "print('Processing torch wheel',flush=True);"
            "sys.stderr.write('pip warning line'+chr(10));sys.stderr.flush();"
            "time.sleep(120)")
    monkeypatch.setitem(verify.BUDGETS, 'pip_suite', 4)
    monkeypatch.setattr(verify, 'HEARTBEAT_S', 1)
    grandchild = None
    started = time.monotonic()
    try:
        with pytest.raises(verify.StepTimeout) as caught:
            verify.hidden([sys.executable, '-c', code, marker], budget='pip_suite', stream=True)
        elapsed = time.monotonic() - started
        grandchild = int(marker.read_text())
        deadline = time.monotonic() + 10
        while _alive(grandchild) and time.monotonic() < deadline:
            time.sleep(0.1)
        assert not _alive(grandchild), 'timeout left a grandchild running'
    finally:
        if grandchild and _alive(grandchild):
            import subprocess
            subprocess.run(['taskkill', '/PID', str(grandchild), '/F'], capture_output=True)
    assert elapsed < 30
    message = str(caught.value)
    assert "'pip_suite'" in message and '4 s budget' in message and 'Processing torch wheel' in message
    assert 'time.sleep(120)' not in message and len(message) < 5000  # one concise cause, no argv dump
    err = capsys.readouterr().err
    assert 'Processing torch wheel' in err and 'pip warning line' in err
    assert 'still running' in err
    assert re.search(r'\[\d\d:\d\d:\d\d\]', err)


def test_step_runner_returns_stdout_and_reports_a_failure_tail(capsys):
    out = verify.hidden([sys.executable, '-c', 'import sys;print(sys.argv[1]);sys.stderr.write("note"+chr(10))', '{"ok": 1}'],
                        budget='probe')
    assert json.loads(out) == {'ok': 1}
    with pytest.raises(RuntimeError, match='exit 3.*boom') as caught:
        verify.hidden([sys.executable, '-c', 'import sys;sys.stderr.write("boom"+chr(10));sys.exit(3)'], budget='probe')
    assert not isinstance(caught.value, verify.StepTimeout)
    with pytest.raises(KeyError):
        verify.hidden([sys.executable, '-c', 'pass'], budget='unbudgeted')


def test_step_children_never_inherit_a_module_or_python_path(monkeypatch):
    monkeypatch.setenv('PSModulePath', r'C:\Program Files\PowerShell\7\Modules')
    monkeypatch.setenv('PYTHONPATH', r'C:\foreign')
    out = verify.hidden([sys.executable, '-c', 'import os,json;print(json.dumps([os.environ.get(k) for k in '
                         '("PSModulePath","PYTHONPATH","PIP_NO_INDEX")]))'], budget='probe')
    assert json.loads(out) == [None, None, '1']


def test_each_runtime_step_uses_its_own_budget_and_pip_streams(tmp_path, monkeypatch):
    calls = []
    def record(argv, *, budget, stream=False, **kwargs):
        calls.append((budget, stream))
        if budget == 'venv':
            (Path(argv[-1]) / 'Scripts').mkdir(parents=True)
        return ''
    monkeypatch.setattr(stage, 'hidden', record)
    monkeypatch.setattr(stage, 'load_acquisitions', lambda *_: [])
    monkeypatch.setattr(stage, 'approved_wheels', lambda payload, rows, tag: [Path(tag + '.whl')])
    monkeypatch.setattr(stage, 'runtime_matches', lambda *a, **k: True)
    root = tmp_path / 'install'
    (root / 'app/releases/b').mkdir(parents=True)
    manifest = dict(build_id='b', runtimes={'suite': 'runtimes/s/suite', 'dashboard': 'runtimes/d/dashboard'})
    stage.create_runtimes(tmp_path / 'payload', manifest, root)
    assert calls == [('venv', False), ('pip_suite', True), ('venv', False), ('pip_dashboard', True)]


def test_runtime_probe_timeout_is_reported_not_treated_as_a_mismatch(monkeypatch):
    def slow(argv, *, budget, **kwargs):
        assert budget == 'probe'
        raise verify.StepTimeout("Offline step 'probe' exceeded its 300 s budget")
    monkeypatch.setattr(stage, 'hidden', slow)
    with pytest.raises(verify.StepTimeout):
        stage.runtime_matches('python.exe', 'lock.txt')
    def mismatch(argv, **kwargs):
        raise RuntimeError('Offline subprocess failed: AssertionError')
    monkeypatch.setattr(stage, 'hidden', mismatch)
    assert stage.runtime_matches('python.exe', 'lock.txt') is False


def test_launcher_resolution_uses_its_own_budget(tmp_path, monkeypatch):
    from test_app_launcher import release_tree
    root, _, _ = release_tree(tmp_path)
    budgets = []
    monkeypatch.setattr(activate, 'hidden', lambda argv, *, budget, **k: budgets.append(budget) or '')
    activate.launcher_health(root)
    assert budgets == ['launcher_resolution']


def test_provision_log_records_phases_and_ends_with_a_one_line_cause(tmp_path, monkeypatch):
    install = tmp_path / 'Install With Spaces'
    install.mkdir()
    log = install / 'install_log.txt'
    manifest = tmp_path / 'release.json'
    manifest.write_text(json.dumps({'build_channel': 'release'}))
    def provision(payload, document, root):
        with stage.phase('suite runtime: offline pip install'):
            raise verify.StepTimeout("Offline step 'suite runtime: offline pip install' exceeded its 7200 s "
                                     "budget after 7200 s; process tree stopped. Last output:\nProcessing torch")
    monkeypatch.setattr(stage, 'provision_release', provision)
    monkeypatch.setattr(sys, 'argv', ['stage', '--provision', '--channel', 'release', '--offline-payload',
        str(tmp_path), '--manifest', str(manifest), '--install-dir', str(install), '--log', str(log)])
    before = (sys.stdout, sys.stderr)
    assert stage.main() == 1
    assert (sys.stdout, sys.stderr) == before
    text = log.read_text(encoding='utf-8')
    assert 'PHASE suite runtime: offline pip install started' in text
    assert 'PHASE suite runtime: offline pip install FAILED after' in text
    assert 'Traceback' in text
    last = text.rstrip().splitlines()[-1]
    assert last.startswith('STOP: StepTimeout:') and '7200 s budget' in last and 'Processing torch' in last


def _qa_provision_fixture(tmp_path, monkeypatch):
    """QA provision with every heavy step faked; space checks and tree scans run
    for real over a tiny QA root that contains the payload and the install."""
    import contextlib
    qa_root = tmp_path / 'plan4b-qa-fixture'
    payload = qa_root / 'payload'
    (payload / 'release/suite').mkdir(parents=True)
    (payload / 'release/suite/engine.py').write_bytes(b'x' * 1000)
    (payload / 'wheelhouse').mkdir()
    (payload / 'wheelhouse/torch.whl').write_bytes(b'w' * 5000)
    (payload / 'acquisitions.json').write_text('{"runtime_reuse":{"proven":true}}')
    (payload / 'space-state.json').write_text(json.dumps({'build_channel': 'qa', 'qa_root': str(qa_root)}))
    (qa_root / 'python-seed').mkdir()
    (qa_root / 'python-seed/python.exe').write_bytes(b's' * 300)
    root = qa_root / 'Install With Spaces'
    root.mkdir()
    payload_bytes = sum(p.stat().st_size for p in payload.rglob('*') if p.is_file())
    ledgers, scans = [], []
    original_tree_bytes = stage.tree_bytes
    def counting_tree_bytes(path, **kwargs):
        scans.append((Path(path), tuple(Path(p) for p in kwargs.get('exclude', ()))))
        return original_tree_bytes(path, **kwargs)
    def grow_install(*a, **k):
        # Each step adds real bytes to the install, so every check must see them.
        ledgers_seen = len(ledgers)
        (root / f'step{ledgers_seen}.bin').write_bytes(b'i' * 100)
    def runtimes(payload_arg, manifest, install_root, *, space_check):
        for _ in range(4):  # venv + pip for each runtime
            space_check()
            grow_install()
    monkeypatch.setattr(stage, 'tree_bytes', counting_tree_bytes)
    monkeypatch.setattr(stage, 'maintenance_lease', lambda *a: contextlib.nullcontext())
    monkeypatch.setattr(stage, 'validate_qa_root', lambda value: Path(value))
    monkeypatch.setattr(stage, 'check_remaining_peak', lambda **kw: ledgers.append(kw))
    monkeypatch.setattr(stage, 'copy_release', grow_install)
    monkeypatch.setattr(stage, 'create_runtimes', runtimes)
    monkeypatch.setattr(stage, 'verify_release', lambda *a, **k: None)
    monkeypatch.setattr(stage, 'activate_release', lambda *a, **k: None)
    stage.provision_release(payload, {'build_id': 'new', 'build_channel': 'qa'}, root)
    return dict(qa_root=qa_root, payload=payload, root=root, payload_bytes=payload_bytes,
                ledgers=ledgers, scans=scans)


def test_space_checks_are_timestamped_phases_in_the_install_log(tmp_path, monkeypatch, capsys):
    """Installed QA F3: about 5.5 min between phases had no log line. Every space
    check is now its own PHASE with start/end timestamps."""
    import re
    run = _qa_provision_fixture(tmp_path, monkeypatch)
    err = capsys.readouterr().err
    started = re.findall(r'^\[\d\d:\d\d:\d\d\] PHASE space check started$', err, re.M)
    done = re.findall(r'^\[\d\d:\d\d:\d\d\] PHASE space check done in \d+\.\d s$', err, re.M)
    assert len(started) == len(done) == len(run['ledgers']) == 7, err
    # The first line of the provision log is the first space check, before the copy.
    assert err.index('PHASE space check started') < err.index('PHASE copy release started')


def test_space_checks_measure_the_immutable_payload_once_and_never_rescan_it(tmp_path, monkeypatch, capsys):
    run = _qa_provision_fixture(tmp_path, monkeypatch)
    payload, qa_root = run['payload'], run['qa_root']
    payload_scans = [s for s in run['scans'] if s[0] == payload]
    assert len(payload_scans) == 1, run['scans']
    root_scans = [s for s in run['scans'] if s[0] == qa_root]
    assert len(root_scans) == 7 and all(s[1] == (payload,) for s in root_scans), run['scans']
    # Same ledger values as the old full rescans: QA physical = whole root minus payload,
    # and the install's growth is seen by every later check.
    physical = [kw['materialized']['qa'] for kw in run['ledgers']]
    assert all(kw['materialized']['qa_scratch'] == run['payload_bytes'] for kw in run['ledgers'])
    assert physical[0] == 300 and physical == sorted(physical) and physical[-1] == 300 + 5 * 100
    whole = sum(p.stat().st_size for p in qa_root.rglob('*') if p.is_file())
    assert physical[-1] == whole - run['payload_bytes']


def test_release_space_checks_measure_the_expanded_release_once(tmp_path, monkeypatch, capsys):
    import contextlib
    payload = tmp_path / 'payload'
    (payload / 'release').mkdir(parents=True)
    (payload / 'release/big.bin').write_bytes(b'r' * 2048)
    (payload / 'acquisitions.json').write_text('{"runtime_reuse":{"proven":true}}')
    root = tmp_path / 'install'
    root.mkdir()
    scans, required = [], []
    original_tree_bytes = stage.tree_bytes
    monkeypatch.setattr(stage, 'tree_bytes', lambda path, **k: scans.append(Path(path)) or original_tree_bytes(path, **k))
    monkeypatch.setattr(stage, 'maintenance_lease', lambda *a: contextlib.nullcontext())
    monkeypatch.setattr(stage, 'runtime_matches', lambda *a, **k: False)
    monkeypatch.setattr(stage, 'check_install_space', lambda r, **kw: required.append(kw['required_bytes']))
    monkeypatch.setattr(stage, 'copy_release', lambda *a: None)
    monkeypatch.setattr(stage, 'create_runtimes', lambda p, m, r, *, space_check: [space_check() for _ in range(4)])
    monkeypatch.setattr(stage, 'verify_release', lambda *a, **k: None)
    monkeypatch.setattr(stage, 'activate_release', lambda *a, **k: None)
    stage.provision_release(payload, {'build_id': 'new', 'build_channel': 'release'}, root)
    assert scans == [payload / 'release']
    assert required == [max(20 * stage.GIB, 2048 + 9 * stage.GIB + 5 * stage.GIB)] * 7
    assert capsys.readouterr().err.count('PHASE space check done in') == 7


def test_tree_bytes_excludes_a_measured_subtree_and_still_refuses_reparse_points(tmp_path):
    import subprocess
    root = tmp_path / 'root'
    (root / 'a/b').mkdir(parents=True)
    (root / 'a/b/f.bin').write_bytes(b'1' * 10)
    (root / 'skip/deep').mkdir(parents=True)
    (root / 'skip/deep/g.bin').write_bytes(b'2' * 20)
    (root / 'top.bin').write_bytes(b'3' * 5)
    assert stage.tree_bytes(root) == 35
    assert stage.tree_bytes(root, exclude=[root / 'skip']) == 15
    assert stage.tree_bytes(tmp_path / 'absent') == 0
    target = tmp_path / 'target'
    target.mkdir()
    made = subprocess.run(['cmd', '/c', 'mklink', '/J', str(root / 'a/link'), str(target)], capture_output=True)
    if made.returncode:
        pytest.skip('cannot create a junction here')
    try:
        with pytest.raises(ValueError, match='reparse'):
            stage.tree_bytes(root)
        with pytest.raises(ValueError, match='reparse'):
            stage.tree_bytes(root / 'a/link')
    finally:
        import os
        os.rmdir(root / 'a/link')  # the junction only, never its target
