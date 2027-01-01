"""Verify the fixed model payload, then execute the unchanged engine offline.

This module is deliberately outside the engine import closure. The network policy
is permanent for the short-lived engine process; never install it in the host.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import re
import runpy
import socket
import stat
import sys
from typing import Any, Dict, List, Sequence

_HF = "models/huggingface/hub/models--timm--inception_resnet_v2.tf_in1k"
_TIMM = "dbea26b13a5fc8351919fed6a94222c0577ce324b2765fd081a798f837ca9d72"
_REV = "836b07d7d599da247de92f148c7a07fda18afced"
_BPE = "models/clip/bpe_simple_vocab_16e6.txt.gz"
REQUIRED_ASSETS = {
    "suite/models/brisque_model_live.yml": (567815, "4c44c7eec9e5139830c0bb0e4a044c9cd351ba5bbc9e3798beca3243e2782ff4"),
    "suite/models/brisque_range_live.yml": (1356, "a18427f4f7ad087524bd0d63389649a3899b51ca6d44a4d5f8d8171f1f914a9c"),
    "models/torch/hub/pyiqa/NIMA_InceptionV2_ava-b0c77c00.pth": (218027161, "b0c77c00c789565be8e6af96c1641bbad716c1592bff1cdc749c6006b95bd34e"),
    f"{_HF}/blobs/{_TIMM}": (223748230, _TIMM),
    f"{_HF}/snapshots/{_REV}/model.safetensors": (223748230, _TIMM),
    f"{_HF}/refs/main": (40, "57c705c28bf1ad783165da499c352d6de5384a5d087b8ac232086e924d54d24c"),
    "models/clip/ViT-B-32.pt": (353976522, "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"),
    _BPE: (1356917, "924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a"),
}
MAGNET_UNAVAILABLE = "Magnet links are unavailable on this PC (OpenSSL 1.1 files not found); file comparison still works"
_OPENSSL = {
    "libcrypto-1_1-x64.dll": (3015592, "ba485625776661186e664cc1fb5b5b460a96406fe05ac2f17ead060eabdd7f84"),
    "libssl-1_1-x64.dll": (804776, "a2a8ca61ed7490251332e9792f797e76fbcd3afda51d8fed6cc8e7165faae295"),
}


class OfflineAssetsError(OSError):
    """Full comparison is unavailable until the exact payload is repaired."""


class OfflineNetworkError(OSError):
    """The offline engine cannot contact a network, including loopback."""


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _path(root: Path, value: str) -> Path:
    if (not isinstance(value, str) or not value or "\\" in value or ":" in value
            or value.startswith("/") or any(ord(c) < 32 for c in value)
            or any(p in ("", ".", "..") for p in value.split("/"))):
        raise ValueError("unsafe model path")
    candidate = root.joinpath(*PurePosixPath(value).parts)
    for part in (candidate, *candidate.parents):
        if part.exists() or part.is_symlink():
            info = part.lstat()
            if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
                raise ValueError("model reparse path refused")
    if not candidate.resolve().is_relative_to(root.resolve()):
        raise ValueError("model path escaped release")
    return candidate


def verify_offline_assets(manifest: Dict[str, Any], root: Path) -> List[str]:
    """Return actionable errors for missing/corrupt assets; never fetch or import models.

    ``root`` is the release root. ``models`` uses the release-manifest row shape;
    the required filenames, sizes and content revisions are independently pinned.
    """
    errors: List[str] = []
    rows = manifest.get("models") if isinstance(manifest, dict) else None
    if not isinstance(rows, list):
        return ["offline model inventory missing"]
    indexed = {}
    for row in rows:
        try:
            if not isinstance(row, dict):
                raise ValueError("invalid model row")
            name = row.get("path")
            _path(Path(root), name)
            if name.casefold() in indexed:
                raise ValueError("duplicate model path")
            if (type(row.get("size")) is not int or row["size"] <= 0
                    or not isinstance(row.get("sha256"), str)
                    or not re.fullmatch(r"[a-f0-9]{64}", row["sha256"])):
                raise ValueError("invalid model size/hash")
            indexed[name.casefold()] = row
        except (OSError, ValueError, TypeError) as exc:
            errors.append(str(exc))
    for name, (size, digest) in REQUIRED_ASSETS.items():
        try:
            row = indexed.get(name.casefold())
            if row is None or (row["size"], row["sha256"]) != (size, digest):
                raise ValueError("required pinned inventory entry missing or changed")
            path = _path(Path(root), name)
            if not path.is_file() or path.stat().st_size != size:
                raise ValueError("missing or wrong size")
            if _hash(path) != digest:
                raise ValueError("SHA256 mismatch")
        except (OSError, ValueError) as exc:
            errors.append(f"{name}: {exc}")
    return errors


def _load_manifest(path: Path) -> Dict[str, Any]:
    if path.stat().st_size > 20 * 1024 * 1024:
        raise OfflineAssetsError("release manifest too large")
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise OfflineAssetsError("duplicate release manifest key")
            result[key] = value
        return result
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=pairs)


def preflight(root: Path) -> None:
    """Host/CLI check before starting any pixel worker or creating report output."""
    try:
        errors = verify_offline_assets(_load_manifest(Path(root).parent / "release.json"), Path(root).parent)
    except (OSError, ValueError) as exc:
        raise OfflineAssetsError(f"offline preflight: {exc}") from exc
    if errors:
        raise OfflineAssetsError("offline preflight: " + "; ".join(errors))


def _loaded_dll(kernel, name: str) -> Path:
    kernel.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
    kernel.GetModuleHandleW.restype = ctypes.c_void_p
    kernel.GetModuleFileNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32]
    kernel.GetModuleFileNameW.restype = ctypes.c_uint32
    handle = kernel.GetModuleHandleW(name)
    buffer = ctypes.create_unicode_buffer(32768)
    if not handle or not kernel.GetModuleFileNameW(handle, buffer, len(buffer)):
        raise OSError("required OpenSSL module not loaded")
    return Path(buffer.value)


def _restricted_magnet_import(module: Path, vc_runtime: Path, python_dlls: Path) -> Dict[str, Path]:
    """Call only in a disposable private cp311 preflight process, never a server.

    Loading the explicit extension cannot be satisfied by a developer's sys.path.
    No torrent session or socket is created and no PATH directory is added.
    """
    if os.name != "nt" or sys.version_info[:2] != (3, 11):
        raise OSError("magnet preflight requires private Python 3.11")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    if not kernel.SetDefaultDllDirectories(0x1000):  # LOAD_LIBRARY_SEARCH_DEFAULT_DIRS
        raise OSError("restricted DLL search unavailable")
    with os.add_dll_directory(str(vc_runtime)), os.add_dll_directory(str(python_dlls)):
        spec = importlib.util.spec_from_file_location("libtorrent", module)
        if spec is None or spec.loader is None:
            raise OSError("packaged libtorrent extension missing")
        native = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(native)
        if Path(native.__file__).resolve() != module.resolve():
            raise OSError("libtorrent resolved outside packaged module")
        return {name: _loaded_dll(kernel, name) for name in _OPENSSL}


def verify_magnet_prerequisites(module: Path, *, vc_runtime: Path, python_dlls: Path) -> Dict[str, Any]:
    """Magnet-only status check for L6's isolated private-runtime preflight.

    Existing System32 prerequisites are read/checked, never copied or acquired.
    An unavailable magnet capability must not disable file comparison.
    """
    result = dict(id="magnet_runtime", status="missing", message=MAGNET_UNAVAILABLE, capability="magnets")
    system = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    try:
        for name, (size, digest) in _OPENSSL.items():
            path = _path(system, name)
            if not path.is_file() or path.stat().st_size != size or _hash(path) != digest:
                return result
        module, vc_runtime, python_dlls = Path(module).absolute(), Path(vc_runtime).absolute(), Path(python_dlls).absolute()
        if not module.name.endswith(".cp311-win_amd64.pyd"):
            raise ValueError("expected packaged cp311 libtorrent module")
        for path in (module, vc_runtime, python_dlls):
            _path(path.parent, path.name)
        try:
            loaded = _restricted_magnet_import(module, vc_runtime, python_dlls)
        except (ImportError, OSError):
            return result
        if any(name not in loaded or loaded[name].resolve() != (system / name).resolve() for name in _OPENSSL):
            return result
        return dict(result, status="ok", message="Packaged libtorrent and existing System32 OpenSSL 1.1 verified")
    except (OSError, ImportError, ValueError) as exc:
        return dict(result, status="error", message=f"Packaged magnet preflight failed: {exc}")


def install_network_denial() -> None:
    """Deny Python library traffic at sockets, including IPv6 and connected UDP.

    The audit hook also covers the native _socket entry points. Patching socket's
    send methods covers already-connected datagrams, which have no send audit event.
    """
    def denied(*args, **kwargs):
        raise OfflineNetworkError("network disabled in offline engine")

    def audit(event, args):
        if event in {"socket.connect", "socket.sendto", "socket.getaddrinfo", "socket.gethostbyname",
                     "socket.gethostbyaddr", "socket.bind"} or event == "socket.__new__":
            denied()

    sys.addaudithook(audit)
    for name in ("connect", "connect_ex", "send", "sendall", "sendto", "sendmsg"):
        if hasattr(socket.socket, name):
            setattr(socket.socket, name, denied)
    socket.create_connection = denied
    socket.getaddrinfo = denied


def run_engine(argv: Sequence[str], *, root: Path, assets: Path) -> int:
    """Run the original engine with exactly its scoring argv and caller cwd."""
    root, assets = Path(root).absolute(), Path(assets).absolute()
    if root.parent / "models" != assets or root.name != "suite":
        raise OfflineAssetsError("offline assets must belong to the selected release")
    preflight(root)
    # OpenAI CLIP reads this vocabulary from its installed package, not CLIP_CACHE_DIR.
    if _BPE in REQUIRED_ASSETS:
        spec = importlib.util.find_spec("clip")
        if spec is None or not spec.origin:
            raise OfflineAssetsError("required openai-clip package missing")
        vocabulary = Path(spec.origin).parent / "bpe_simple_vocab_16e6.txt.gz"
        try:
            if (vocabulary.stat().st_size, _hash(vocabulary)) != REQUIRED_ASSETS[_BPE]:
                raise OfflineAssetsError("installed CLIP BPE vocabulary corrupt")
        except OSError as exc:
            raise OfflineAssetsError(f"installed CLIP BPE vocabulary unavailable: {exc}") from exc
    os.environ.update(TORCH_HOME=str(assets / "torch"), HF_HOME=str(assets / "huggingface"),
                      HF_HUB_CACHE=str(assets / "huggingface/hub"),
                      HUGGINGFACE_HUB_CACHE=str(assets / "huggingface/hub"),
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CLIP_CACHE_DIR=str(assets / "clip"))
    install_network_denial()
    saved = sys.argv
    sys.argv = [str(root / "video_comparator.py"), *argv]
    # A script entry point has the suite root on sys.path, as the direct engine does.
    saved_path = sys.path[:]
    sys.path.insert(0, str(root))
    try:
        try:
            runpy.run_path(sys.argv[0], run_name="__main__")
        except SystemExit as exc:
            if exc.code is None:
                return 0
            if isinstance(exc.code, int):
                return exc.code
            print(exc.code, file=sys.stderr)
            return 1
        return 0
    finally:
        sys.argv = saved
        sys.path[:] = saved_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("engine_argv", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    argv = args.engine_argv[1:] if args.engine_argv[:1] == ["--"] else args.engine_argv
    try:
        return run_engine(argv, root=args.root, assets=args.assets)
    except OfflineAssetsError as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
