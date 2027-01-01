"""Offline workers fail before execution and keep the engine's scoring contract."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from videosuite import pixel
from videosuite.record import FACTS_VERSION


def _assets(tmp_path, monkeypatch):
    from videosuite import offline_runtime as offline
    required = {"models/clip/test.bin": (3, hashlib.sha256(b"abc").hexdigest())}
    monkeypatch.setattr(offline, "REQUIRED_ASSETS", required)
    root = tmp_path / "release"
    root.mkdir()
    p = root / "models/clip/test.bin"
    p.parent.mkdir(parents=True)
    p.write_bytes(b"abc")
    manifest = {"models": [dict(path=k, size=v[0], sha256=v[1]) for k, v in required.items()]}
    (root / "release.json").write_text(json.dumps(manifest), encoding="utf-8")
    suite = root / "suite"
    suite.mkdir()
    return offline, root, suite, p, manifest


@pytest.mark.parametrize("damage", ["missing", "corrupt", "unlisted", "wrong-hash", "traversal"])
def test_full_preflight_rejects_missing_or_corrupt_model_without_network(tmp_path, monkeypatch, damage):
    offline, root, suite, p, manifest = _assets(tmp_path, monkeypatch)
    if damage == "missing":
        p.unlink()
    elif damage == "corrupt":
        p.write_bytes(b"bad")
    elif damage == "unlisted":
        manifest["models"] = []
    elif damage == "wrong-hash":
        manifest["models"][0]["sha256"] = "0" * 64
    else:
        manifest["models"][0]["path"] = "../escape"
    (root / "release.json").write_text(json.dumps(manifest), encoding="utf-8")
    engine_started = False
    network_calls = []

    def engine(*a, **kw):
        nonlocal engine_started
        engine_started = True

    def network(*a, **kw):
        network_calls.append(a)
        raise AssertionError("preflight attempted network access")

    monkeypatch.setattr(offline.runpy, "run_path", engine)
    monkeypatch.setattr(offline.socket, "getaddrinfo", network)
    monkeypatch.setattr(offline.socket.socket, "connect", network)
    monkeypatch.setattr(offline.socket.socket, "sendto", network)
    monkeypatch.setattr(offline, "install_network_denial", lambda: pytest.fail("policy installed before asset validation"))
    with pytest.raises(offline.OfflineAssetsError):
        offline.run_engine(["a", "b", "--accurate"], root=suite, assets=root / "models")
    assert engine_started is False
    assert network_calls == []


def test_pair_preflight_happens_before_full_worker_or_output(tmp_path, monkeypatch):
    from videosuite import offline_runtime as offline
    monkeypatch.setenv("VIDEOSUITE_OFFLINE", "1")
    monkeypatch.setattr(offline, "preflight", lambda root: (_ for _ in ()).throw(offline.OfflineAssetsError("missing model")))
    calls = []
    with pytest.raises(offline.OfflineAssetsError):
        pixel.run_pair("a", "b", tmp_path / "out", "accurate", runner=lambda *a, **k: calls.append(a))
    assert calls == []
    assert not (tmp_path / "out").exists()


def test_offline_and_direct_engine_receive_identical_scoring_arguments(tmp_path, monkeypatch):
    offline, root, suite, _, _ = _assets(tmp_path, monkeypatch)
    monkeypatch.delenv("VIDEOSUITE_OFFLINE", raising=False)
    original = pixel.pixel_command("A & % Кириллица.mkv", "B.mkv", tmp_path / "reports", "accurate", python="PY")
    monkeypatch.setattr(offline, "install_network_denial", lambda: None)
    received = []
    cwd = Path.cwd()
    saved = sys.argv

    def engine(path, run_name):
        received.extend(sys.argv)
        assert Path.cwd() == cwd and run_name == "__main__"
        assert os.environ["TORCH_HOME"] == str(root / "models/torch")
        assert os.environ["HF_HOME"] == str(root / "models/huggingface")
        assert os.environ["HF_HUB_OFFLINE"] == os.environ["TRANSFORMERS_OFFLINE"] == "1"
        raise SystemExit(7)

    monkeypatch.setattr(offline.runpy, "run_path", engine)
    assert offline.run_engine(original[2:], root=suite, assets=root / "models") == 7
    assert received == [str(suite / "video_comparator.py"), *original[2:]]
    assert sys.argv is saved and Path.cwd() == cwd
    monkeypatch.setenv("VIDEOSUITE_OFFLINE", "1")
    wrapped = pixel.pixel_command("A & % Кириллица.mkv", "B.mkv", tmp_path / "reports", "accurate", python="PY")
    assert wrapped[:3] == ["PY", "-B", str(pixel.ROOT / "videosuite/offline_runtime.py")]
    assert wrapped[wrapped.index("--") + 1:] == original[2:]


def test_offline_wrapper_denies_library_download_before_socket_connect(tmp_path):
    # A separate worker owns the irreversible audit policy; no test runner sockets are patched.
    script = r'''
import socket, urllib.request, requests, torch.hub, huggingface_hub
from videosuite.offline_runtime import install_network_denial, OfflineNetworkError
existing = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
install_network_denial()
attempts = [lambda: urllib.request.urlopen("https://example.invalid/model"),
            lambda: requests.get("https://example.invalid/model", timeout=1),
            lambda: torch.hub.download_url_to_file("https://example.invalid/model", "unused-model"),
            lambda: huggingface_hub.hf_hub_download("plan4b/never-download", "model.bin", local_files_only=False),
            lambda: socket.socket(socket.AF_INET6),
            lambda: existing.connect(("127.0.0.1", 9)),
            lambda: existing.sendto(b"x", ("127.0.0.1", 9)),
            lambda: existing.send(b"x"), lambda: existing.sendall(b"x")]
for attempt in attempts:
    try: attempt()
    except (OSError, RuntimeError): pass
    else: raise AssertionError("network was allowed")
print("DENIED urllib requests torch HF IPv6 connected UDP sendto send sendall")
'''
    p = subprocess.run([sys.executable, "-B", "-c", script], cwd=pixel.ROOT,
                       env=dict(os.environ), capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "DENIED" in p.stdout


def test_offline_capability_does_not_change_engine_or_facts():
    from videosuite import __version__, cli
    assert (pixel.ENGINE_TAG, FACTS_VERSION) == ("6661bb8f", 3)
    assert __version__ == "0.7.0"
    preserved = ["devices", "version", "device_quality", "best_player", "guards", "settings", "score_partial", "pair_progress", "calibration", "offline_payload", "compare_all", "compare_plan", "neutral_only", "record_snapshot"]
    assert cli.CAPABILITIES[:len(preserved)] == preserved
    assert "quick_recommendations" in cli.CAPABILITIES
    assert "offline_runtime.py" not in pixel.engine_import_closure()


def test_asset_verifier_rejects_duplicate_and_reparse_entries(tmp_path, monkeypatch):
    offline, root, _, _, manifest = _assets(tmp_path, monkeypatch)
    assert offline.verify_offline_assets(manifest, root) == []
    manifest["models"] *= 2
    assert offline.verify_offline_assets(manifest, root)
    manifest["models"] = manifest["models"][:1]
    original = Path.lstat
    from types import SimpleNamespace

    def reparse(path, *args, **kwargs):
        value = original(path, *args, **kwargs)
        if path.name == 'test.bin':
            return SimpleNamespace(st_mode=value.st_mode, st_file_attributes=0x400)
        return value

    monkeypatch.setattr(Path, 'lstat', reparse)
    assert any('reparse' in error for error in offline.verify_offline_assets(manifest, root))


def test_magnet_prerequisites_are_magnet_only_and_check_loaded_module_paths(tmp_path, monkeypatch):
    from videosuite import offline_runtime as offline
    system = tmp_path / 'Windows/System32'
    system.mkdir(parents=True)
    monkeypatch.setenv('SystemRoot', str(system.parent))
    pins = {}
    for name in offline._OPENSSL:
        path = system / name
        path.write_bytes(b'prerequisite fixture')
        pins[name] = (path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest())
    monkeypatch.setattr(offline, '_OPENSSL', pins)
    monkeypatch.setattr(offline, '_restricted_magnet_import', lambda *a: {n: system / n for n in pins})
    kwargs = dict(vc_runtime=tmp_path / 'vc', python_dlls=tmp_path / 'python/DLLs')
    module = tmp_path / 'packaged/libtorrent/__init__.cp311-win_amd64.pyd'
    assert offline.verify_magnet_prerequisites(module, **kwargs)['status'] == 'ok'
    monkeypatch.setattr(offline, '_restricted_magnet_import', lambda *a: {n: tmp_path / n for n in pins})
    result = offline.verify_magnet_prerequisites(module, **kwargs)
    assert result['capability'] == 'magnets' and result['status'] == 'missing'
    assert result['message'] == offline.MAGNET_UNAVAILABLE
    def unloadable(*args):
        raise ImportError('OpenSSL DLL failed to load')
    monkeypatch.setattr(offline, '_restricted_magnet_import', unloadable)
    assert offline.verify_magnet_prerequisites(module, **kwargs)['message'] == offline.MAGNET_UNAVAILABLE
    (system / next(iter(pins))).unlink()
    calls = []
    monkeypatch.setattr(offline, '_restricted_magnet_import', lambda *a: calls.append(a))
    assert offline.verify_magnet_prerequisites(module, **kwargs)['message'] == offline.MAGNET_UNAVAILABLE
    assert calls == []

