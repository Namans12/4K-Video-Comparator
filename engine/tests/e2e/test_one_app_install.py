"""Opt-in installed Part 1 QA assertions; never installs or launches an app.

The QA operator prepares the isolated install and runs the destructive scenarios
first. Set VC_RUN_E2E=1 (the existing parent e2e collection gate),
PLAN4B_INSTALL_E2E=1, PLAN4B_QA_ROOT (an existing owned scratch root),
PLAN4B_QA_INSTALL (its installed child), and PLAN4B_QA_EVIDENCE (a JSON child).
Every runtime/data/cache override below must also point inside that root, with
one documented exception: when the QA root's volume cannot hold the user-only
IPC ACL state (the QA's E: is exFAT), set PLAN4B_QA_NTFS_ROOT to a second
existing, explicitly owned plan4b-qa-* folder on an NTFS volume; then
VIDEOLYZER_DATA_ROOT (the app data/IPC root) alone may be inside it instead.

Evidence schema videosuite-installed-qa/1 contains build_id, install_id and
scenarios, mapping each required scenario name below to {status: "PASS",
log: "relative/path"}. Logs must be nonempty files inside the QA root. This is
evidence acceptance, not a substitute for running installer/lifecycle scenarios.
The score scenario also names direct_report and wrapped_report JSON children.
Missing evidence with opt-in enabled is a failure, never a skip/pass.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess

import pytest


OVERRIDES = ("VIDEOSUITE_SETTINGS", "VIDEOSUITE_CALIBRATION", "VC_CACHE_DIR",
             "VIDEOLYZER_DATA_ROOT", "TORCH_HOME", "HF_HOME", "CLIP_CACHE_DIR")
# Only the app data/IPC root may live on the separate NTFS QA root.
NTFS_ROOT_OVERRIDES = ("VIDEOLYZER_DATA_ROOT",)
# verify_app_release.py's native preflight child may take its whole 1800 s
# budget (tools/verify_app_release.py BUDGETS['preflight']) plus hashing.
VERIFY_TIMEOUT_S = 2100
CLEAN = ("corrupt_payload_refused", "missing_model_refused", "libtorrent_unavailable_refused",
         "network_denied", "clean_install", "upgrade", "failed_health_rollback",
         "interrupted_upgrade", "nondefault_path_with_spaces", "two_private_runtimes",
         "cuda_opencv", "libtorrent_no_peer_session", "source_installed_identity")
LIFECYCLE = ("occupied_port", "double_launch", "browser_close_reopen", "keep_running",
             "quit_when_finished", "stop_and_cancel", "owned_descendant_cleanup")
installed = pytest.mark.skipif(os.environ.get("PLAN4B_INSTALL_E2E") != "1",
                               reason="installed QA requires PLAN4B_INSTALL_E2E=1")


def owned(root: Path, value: str) -> Path:
    """No root itself, traversal, junctions or symlinks, including ancestors."""
    if not value:
        raise ValueError("explicit QA child path required")
    path = Path(value)
    if not path.is_absolute():
        path = root / path
    for ancestor in (path, *path.parents):
        if ancestor.exists() or ancestor.is_symlink():
            info = ancestor.lstat()
            if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
                raise ValueError("QA reparse path refused")
    path = path.resolve()
    if path == root.resolve() or root.resolve() not in path.parents:
        raise ValueError("path must be inside the explicit QA root")
    return path


def volume_filesystem(path: Path) -> str:
    """File system name of the volume holding ``path`` (e.g. NTFS, exFAT)."""
    import ctypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    volume = ctypes.create_unicode_buffer(1024)
    if not kernel.GetVolumePathNameW(str(path), volume, len(volume)):
        raise ValueError("cannot resolve the QA volume")
    name = ctypes.create_unicode_buffer(64)
    if not kernel.GetVolumeInformationW(volume.value, None, 0, None, None, None, name, len(name)):
        raise ValueError("cannot read the QA volume file system")
    return name.value


def ntfs_root(value: str):
    """Optional separate root for the user-only IPC/data ACL state."""
    if not value:
        return None
    path = Path(value)
    if not path.is_absolute() or not path.name.startswith("plan4b-qa-") or not path.is_dir():
        raise ValueError("PLAN4B_QA_NTFS_ROOT must be an existing absolute plan4b-qa-* folder")
    for ancestor in (path, *path.parents):
        info = ancestor.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise ValueError("QA reparse path refused")
    if volume_filesystem(path) != "NTFS":
        raise ValueError("PLAN4B_QA_NTFS_ROOT must be on an NTFS volume")
    return path


def checked_overrides(root: Path, environ) -> dict:
    """Every override inside the QA root; the data/IPC root may instead be
    inside the explicitly supplied NTFS root."""
    separate = ntfs_root(environ.get("PLAN4B_QA_NTFS_ROOT", ""))
    paths = {}
    for key in OVERRIDES:
        value = environ.get(key, "")
        if (separate is not None and key in NTFS_ROOT_OVERRIDES and value and Path(value).is_absolute()
                and separate.resolve() in Path(value).resolve().parents):
            paths[key] = owned(separate, value)
        else:
            paths[key] = owned(root, value)
    return paths


def require_scenarios(root, evidence, names):
    scenarios = evidence.get("scenarios", {})
    for name in names:
        row = scenarios.get(name, {})
        assert row.get("status") == "PASS", f"required installed scenario not passed: {name}"
        log = owned(root, row.get("log", ""))
        assert log.is_file() and log.stat().st_size > 0, f"missing measured log: {name}"


@pytest.fixture(scope="module")
def installed_qa():
    raw = os.environ.get("PLAN4B_QA_ROOT", "")
    assert raw and Path(raw).is_absolute(), "explicit absolute PLAN4B_QA_ROOT required"
    root = Path(raw)
    assert root.is_dir() and root.name.startswith("plan4b-qa-"), "use an existing owned plan4b-qa-* root"
    install = owned(root, os.environ.get("PLAN4B_QA_INSTALL", ""))
    checked_overrides(root, os.environ)
    pointer = json.loads((install / "app/current.json").read_text(encoding="utf-8"))
    assert pointer["schema"] == "videosuite-app-pointer/1"
    release = owned(install, pointer["release"])
    assert pointer["release"] == "app/releases/" + pointer["build_id"]
    manifest_path = release / "release.json"
    assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == pointer["manifest_sha256"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["build_channel"] == "qa", "production installs are excluded"
    assert manifest["build_id"] == pointer["build_id"]
    evidence = json.loads(owned(root, os.environ.get("PLAN4B_QA_EVIDENCE", "")).read_text(encoding="utf-8"))
    assert evidence["schema"] == "videosuite-installed-qa/1"
    assert (evidence["build_id"], evidence["install_id"]) == (pointer["build_id"], pointer["install_id"])
    return root, install, release, manifest, evidence


@installed
def test_installed_offline_clean_upgrade_rollback(installed_qa):
    root, install, release, manifest, evidence = installed_qa
    require_scenarios(root, evidence, CLEAN)
    python = owned(install, manifest["runtimes"]["dashboard"]) / "Scripts/python.exe"
    suite_python = owned(install, manifest["runtimes"]["suite"]) / "Scripts/python.exe"
    assert python.is_file() and suite_python.is_file() and python != suite_python
    env = dict(os.environ, PIP_NO_INDEX="1", PIP_DISABLE_PIP_VERSION_CHECK="1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    # Actual immutable installed closure + actual native preflight; no source fake.
    result = subprocess.run([str(python), "-I", "-B",
        str(release / "suite/tools/verify_app_release.py"), "--root", str(release), "--channel", "qa"],
        cwd=root, env=env, capture_output=True, text=True, timeout=VERIFY_TIMEOUT_S,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert result.returncode == 0, result.stdout + result.stderr
    verified = json.loads(result.stdout)
    assert verified["smoke"] is True and verified["build_id"] == manifest["build_id"]
    assert verified["checks"] and all(c["status"] == "ok" for c in verified["checks"])


@installed
def test_installed_port_collision_double_launch_and_quit(installed_qa):
    root, _, _, _, evidence = installed_qa
    require_scenarios(root, evidence, LIFECYCLE)


def score_fields(value, path=""):
    """Every score in an engine report, keyed by its JSON path: each value whose
    key contains 'score' (video1_score, category_scores, total_score, ...)."""
    found = {}
    if isinstance(value, dict):
        for key, item in value.items():
            where = f"{path}.{key}" if path else str(key)
            if "score" in str(key).lower():
                found[where] = item
            else:
                found.update(score_fields(item, where))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found.update(score_fields(item, f"{path}[{index}]"))
    return found


def assert_engine_scores_agree(direct: dict, wrapped: dict) -> None:
    """Direct engine report vs installed-wrapper report (both are the engine's own
    report JSON). The engine nests its scores under "comparison" (top-level keys:
    comparison, enhanced_comparison, fast_comparison, video1, video2); timings
    such as comparison.elapsed_seconds may differ, scores may not."""
    for report in (direct, wrapped):
        comparison = report.get("comparison")
        assert isinstance(comparison, dict), "engine report without a comparison object"
        for key in ("video1_score", "video2_score", "category_scores"):
            assert key in comparison, f"comparison.{key} missing"
        assert isinstance(comparison["category_scores"], dict) and comparison["category_scores"]
    expected, actual = score_fields(direct), score_fields(wrapped)
    assert expected.keys() == actual.keys(), sorted(expected.keys() ^ actual.keys())
    for where in sorted(expected):
        assert expected[where] == actual[where], where


@installed
def test_installed_direct_and_wrapped_scores_agree(installed_qa):
    root, _, _, manifest, evidence = installed_qa
    require_scenarios(root, evidence, ("direct_wrapped_real_scores",))
    row = evidence["scenarios"]["direct_wrapped_real_scores"]
    assert row["engine_tag"] == manifest["suite"]["engine_tag"]
    direct, wrapped = [json.loads(owned(root, row[key]).read_text(encoding="utf-8"))
                       for key in ("direct_report", "wrapped_report")]
    assert_engine_scores_agree(direct, wrapped)


def _engine_report(v1=29.09316657509415, v2=30.227646592012285, elapsed=189.0):
    """The real engine report shape (video_comparator.py results)."""
    comparison = {"video1_score": v1, "video2_score": v2, "winner": "video2",
                  "elapsed_seconds": elapsed,
                  "category_scores": {"sharpness": {"video1": 31.5, "video2": 30.1}},
                  "metrics": [{"name": "vmaf", "counted_in_score": True, "value_v1": 90.1}]}
    return {"video1": {"filename": "a.mkv", "total_score": v1, "audio_quality_score": 0},
            "video2": {"filename": "b.mkv", "total_score": v2, "audio_quality_score": 0},
            "comparison": comparison, "enhanced_comparison": True, "fast_comparison": False}


def test_videosuite_installed_score_gate_reads_the_real_nested_report_shape():
    direct, wrapped = _engine_report(elapsed=189.0), _engine_report(elapsed=211.0)
    assert_engine_scores_agree(direct, wrapped)  # timing differences are allowed
    assert "comparison.video1_score" in score_fields(direct)
    assert "video1.total_score" in score_fields(direct)


def test_videosuite_installed_score_gate_refuses_flat_or_differing_scores():
    flat = _engine_report()["comparison"]  # the old, wrong top-level expectation
    with pytest.raises(AssertionError, match="comparison"):
        assert_engine_scores_agree(flat, flat)
    for change in (lambda r: r["comparison"].__setitem__("video2_score", 30.23),
                   lambda r: r["comparison"]["category_scores"]["sharpness"].__setitem__("video1", 0.0),
                   lambda r: r["video1"].__setitem__("total_score", 1.0),
                   lambda r: r["comparison"].pop("category_scores")):
        wrapped = _engine_report()
        change(wrapped)
        with pytest.raises(AssertionError):
            assert_engine_scores_agree(_engine_report(), wrapped)


def test_videosuite_installed_qa_refuses_missing_failed_or_logless_evidence(tmp_path):
    for evidence in ({}, {"scenarios": {"clean_install": {"status": "SKIP"}}},
                     {"scenarios": {"clean_install": {"status": "PASS", "log": "absent.log"}}}):
        with pytest.raises((AssertionError, ValueError)):
            require_scenarios(tmp_path, evidence, ("clean_install",))


def test_videosuite_installed_qa_refuses_paths_outside_root(tmp_path):
    for value in ("", "..", str(tmp_path.parent / "foreign.json"), str(tmp_path)):
        with pytest.raises(ValueError):
            owned(tmp_path, value)


def test_videosuite_installed_qa_accepts_measured_owned_log(tmp_path):
    (tmp_path / "measured.log").write_text("actual scenario output\n", encoding="utf-8")
    require_scenarios(tmp_path, {"scenarios": {"clean_install": {
        "status": "PASS", "log": "measured.log"}}}, ("clean_install",))


def _qa_roots(tmp_path):
    root = tmp_path / "plan4b-qa-large"
    ntfs = tmp_path / "plan4b-qa-ntfs"
    root.mkdir()
    ntfs.mkdir()
    environ = {key: str(root / key.lower()) for key in OVERRIDES}
    return root, ntfs, environ


def test_videosuite_installed_qa_data_root_on_separate_ntfs_root_needs_explicit_opt_in(tmp_path):
    root, ntfs, environ = _qa_roots(tmp_path)
    environ["VIDEOLYZER_DATA_ROOT"] = str(ntfs / "app")
    with pytest.raises(ValueError, match="inside the explicit QA root"):
        checked_overrides(root, environ)
    environ["PLAN4B_QA_NTFS_ROOT"] = str(ntfs)
    paths = checked_overrides(root, environ)
    assert paths["VIDEOLYZER_DATA_ROOT"] == (ntfs / "app").resolve()
    assert all(paths[key].is_relative_to(root.resolve()) for key in OVERRIDES if key != "VIDEOLYZER_DATA_ROOT")


@pytest.mark.parametrize("key", [k for k in OVERRIDES if k != "VIDEOLYZER_DATA_ROOT"])
def test_videosuite_installed_qa_ntfs_root_holds_only_ipc_data(tmp_path, key):
    root, ntfs, environ = _qa_roots(tmp_path)
    environ.update(PLAN4B_QA_NTFS_ROOT=str(ntfs))
    environ[key] = str(ntfs / "elsewhere")
    with pytest.raises(ValueError, match="inside the explicit QA root"):
        checked_overrides(root, environ)


def test_videosuite_installed_qa_ntfs_root_must_be_an_owned_ntfs_folder(tmp_path, monkeypatch):
    root, ntfs, environ = _qa_roots(tmp_path)
    environ["VIDEOLYZER_DATA_ROOT"] = str(ntfs / "app")
    for value in ("relative", str(tmp_path / "missing-plan4b-qa"), str(tmp_path),
                  str(ntfs / "app")):
        with pytest.raises(ValueError):
            checked_overrides(root, dict(environ, PLAN4B_QA_NTFS_ROOT=value))
    assert volume_filesystem(ntfs) == "NTFS"
    import test_one_app_install as module
    monkeypatch.setattr(module, "volume_filesystem", lambda path: "exFAT")
    with pytest.raises(ValueError, match="NTFS"):
        checked_overrides(root, dict(environ, PLAN4B_QA_NTFS_ROOT=str(ntfs)))
