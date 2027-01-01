"""Finite Plan 4B acquisition boundary; all download tests use fake bytes."""
import hashlib
import importlib.util
import json
import re
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
INVENTORY = ROOT / "installer/acquisitions.json"


def runtime():
    spec = importlib.util.spec_from_file_location(
        "plan4b_stage", ROOT / "tools/stage_app_payload.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_release_channel_cannot_accept_dirty_or_qa_root(tmp_path):
    stage = runtime()
    for kwargs in ({'allow_dirty': True}, {'qa_root': tmp_path}):
        with pytest.raises(ValueError, match='release|QA'):
            stage.build_release(tmp_path, tmp_path, tmp_path, tmp_path, 'test',
                                tmp_path / 'out', channel='release', **kwargs)


def test_packaged_build_tools_contain_no_builder_qa_root():
    for name in ('tools/stage_app_payload.py', 'installer/build_installer.ps1',
                 'installer/provision.ps1'):
        data = (ROOT / name).read_text()
        assert 'plan4b-qa-p1a-' not in data
        assert 'E:\\' not in data


@pytest.mark.parametrize('channel', ['release', 'qa'])
def test_real_stage_seals_channel_and_release_has_no_qa_paths(tmp_path, monkeypatch, channel):
    import zipfile
    import os
    import tempfile
    if os.environ.get('PLAN4B_COMPILE_SCRATCH'):
        tmp_path = Path(tempfile.mkdtemp(prefix='stage-'+channel+'-', dir=os.environ['PLAN4B_COMPILE_SCRATCH']))
    from test_app_release import complete_release
    stage = runtime()
    install, previous = complete_release(tmp_path / 'fixture')
    old = install / 'app/releases/previous'
    source = old / 'suite'
    (source / 'tools/batch_compare.py').write_text('example = '+repr('E:\\sample.mp4'))
    payload = tmp_path / 'inputs'
    payload.mkdir()
    (payload / 'offline-assets.json').write_text('{"models":[]}')
    (payload / 'python-3.11.9-amd64.exe').write_bytes(b'never execute')
    inventory = payload / 'acquisitions.json'
    # Use the real sealed inventory metadata as well as its pinned artifact rows:
    # a tiny synthetic inventory previously missed the builder's QA-root leak.
    inventory_bytes = INVENTORY.read_bytes()
    inventory.write_bytes(inventory_bytes)
    (source / 'installer/acquisitions.json').write_bytes(inventory_bytes)
    original_inventory = json.loads(inventory_bytes)
    validate_inventory = stage.load_acquisitions
    component = json.loads((old / 'dashboard/dashboard-manifest.json').read_text())
    component['source']['dirty'] = False
    component['files'] = [dict(path=p.relative_to(old / 'dashboard').as_posix(),
        size=p.stat().st_size, sha256=stage.digest(p)) for p in (old / 'dashboard').rglob('*')
        if p.is_file() and p.name != 'dashboard-manifest.json']
    artifact = tmp_path / 'dashboard.zip'
    with zipfile.ZipFile(artifact, 'w') as archive:
        for row in component['files']:
            archive.write(old / 'dashboard' / row['path'], row['path'])
        archive.writestr('dashboard-manifest.json', json.dumps(component))
    artifact.with_suffix('.sha256').write_text(stage.digest(artifact))
    files = {p.relative_to(source).as_posix():dict(size=p.stat().st_size, sha256=stage.digest(p))
             for p in source.rglob('*') if p.is_file()}
    monkeypatch.setattr(stage, 'load_acquisitions', lambda *_: [])
    monkeypatch.setattr(stage, 'approved_wheels', lambda *_: [])
    def space(**kwargs):
        assert kwargs['channel'] == channel
        assert ('qa_scratch' in kwargs['measured']) == (channel == 'qa')
        return dict(required_bytes={'E':1} if channel == 'qa' else {'D':1})
    monkeypatch.setattr(stage, 'check_remaining_peak', space)
    monkeypatch.setattr(stage, 'validate_qa_root', lambda p:Path(p))
    monkeypatch.setattr(stage, 'source_snapshot', lambda *_:dict(revision='a'*40, dirty=False, files=files))
    def emitted(argv, *, budget, **kwargs):
        assert budget == 'probe'  # build-time suite identity emission is a small probe
        return json.dumps(dict(tool_version='0.7.0', **{
            k:v for k,v in previous['suite'].items() if k != 'version'}))
    monkeypatch.setattr(stage, 'hidden', emitted)
    destination = tmp_path / 'stage'
    manifest = stage.build_release(source, payload, artifact, inventory, 'previous', destination,
        channel=channel, qa_root=tmp_path if channel == 'qa' else None)
    assert manifest['build_channel'] == channel and manifest['qa_dirty'] is False
    assert (destination / 'compile.ini').read_text() == '[Build]\nChannel='+channel+'\n'
    assert (destination / 'space-state.json').exists() == (channel == 'qa')
    staged_inventory = json.loads((destination / 'acquisitions.json').read_text())
    bootstrap_inventory = json.loads((destination / 'source/installer/acquisitions.json').read_text())
    assert INVENTORY.read_bytes() == inventory_bytes
    assert staged_inventory['artifacts'] == original_inventory['artifacts']
    assert validate_inventory(destination / 'acquisitions.json') == original_inventory['artifacts']
    assert staged_inventory == bootstrap_inventory
    if channel == 'release':
        assert staged_inventory['space_ledger'] == {}
        for path in destination.rglob('*'):
            if path.is_file():
                assert str(tmp_path).encode() not in path.read_bytes()
                assert b'plan4b-qa-p1a-' not in path.read_bytes()
                assert b'E:\\' not in path.read_bytes()
    else:
        assert staged_inventory == original_inventory


@pytest.mark.parametrize("field,value", [
    ("url", "https://example.invalid/unlisted.whl"),
    ("version", "999.0"),
    ("destination", "../outside.whl"),
])
def test_unlisted_url_version_or_destination_is_refused(tmp_path, monkeypatch, field, value):
    stage = runtime()
    document = json.loads(INVENTORY.read_text(encoding="utf-8"))
    document["artifacts"][0][field] = value
    altered = tmp_path / "altered.json"
    altered.write_text(json.dumps(document), encoding="utf-8")
    calls = []
    monkeypatch.setattr(stage, "_download", lambda *a: calls.append("network"))
    monkeypatch.setattr(shutil, "copyfile", lambda *a: calls.append("copy"))
    with pytest.raises(ValueError, match="approved|inventory|unlisted"):
        stage.stage_artifacts(altered, tmp_path / "payload", acquire=True)
    assert calls == []
    assert not (tmp_path / "payload").exists()


def test_corrupt_artifact_fails_before_install(tmp_path, monkeypatch):
    stage = runtime()
    source = tmp_path / "bad.whl"
    source.write_bytes(b"corrupt")
    row = dict(id="fake", source=str(source), url=None, destination="bad.whl",
               size=7, sha256=hashlib.sha256(b"correct").hexdigest())
    monkeypatch.setattr(stage, "load_acquisitions", lambda p: [row])
    monkeypatch.setattr(stage, "PAYLOAD_ROOT", tmp_path / "payload")
    monkeypatch.setattr(stage, "_check_space", lambda **kw: {})
    installed = []
    monkeypatch.setattr(shutil, "copyfile", lambda *a: installed.append(a))
    with pytest.raises(ValueError, match="SHA256|hash|corrupt"):
        stage.stage_artifacts(INVENTORY, tmp_path / "payload", acquire=True)
    assert installed == []
    assert not (tmp_path / "payload").exists()


def test_suite_lock_has_one_cuda_opencv_and_no_dashboard_web_pins():
    text = (ROOT / "installer/requirements-suite-plan4b.txt").read_text(encoding="utf-8")
    pins = dict(re.findall(r"^([\w.-]+)==([^\s]+)", text, re.M))
    opencv_distributions = [n for n in pins if n.startswith("opencv")]
    assert opencv_distributions == ["opencv-cuda"]
    assert not set(pins) & {"fastapi", "starlette", "pydantic", "uvicorn", "libtorrent"}
    stage = runtime()
    rows = stage.load_acquisitions(INVENTORY)
    expected = {r["name"]: r["version"] for r in rows if "S" in r.get("install", [])}
    assert pins == expected
    for row in rows:
        if "S" in row.get("install", []):
            assert "--hash=sha256:" + row["sha256"] in text


@pytest.mark.parametrize("reuse,d_threshold", [(True, 40), (False, 48), (None, 48)])
@pytest.mark.parametrize("drive", ["C", "D"])
def test_acquisition_stops_before_network_or_copy_below_either_drive_budget_plus_margin(
    tmp_path, monkeypatch, reuse, d_threshold, drive
):
    stage = runtime()
    gib = 1024 ** 3
    exact = {"C": 29 * gib, "D": d_threshold * gib}
    assert stage._check_space(reuse=reuse, free_by_drive=exact)
    insufficient = dict(exact)
    insufficient[drive] -= 1
    calls = []
    original = stage._check_space
    monkeypatch.setattr(stage, "_check_space", lambda **kw: original(
        reuse=reuse, free_by_drive=insufficient))
    monkeypatch.setattr(stage, "load_acquisitions", lambda p: [])
    monkeypatch.setattr(stage, "PAYLOAD_ROOT", tmp_path / "payload")
    monkeypatch.setattr(stage, "_download", lambda *a: calls.append("network"))
    monkeypatch.setattr(shutil, "copyfile", lambda *a: calls.append("copy"))
    with pytest.raises(ValueError, match="space|budget"):
        stage.stage_artifacts(INVENTORY, tmp_path / "payload", acquire=True)
    assert calls == []
    assert not (tmp_path / "payload").exists()


def test_release_manifest_requiring_unlisted_artifact_is_refused(tmp_path):
    stage = runtime()
    rows = stage.load_acquisitions(INVENTORY)
    assert len([r for r in rows if r.get("url")]) == 122
    with pytest.raises(ValueError, match="unlisted"):
        stage.validate_required_artifacts({"required_artifacts": ["not-approved"]}, rows)
    stage.validate_required_artifacts({"required_artifacts": [rows[0]["id"]]}, rows)
