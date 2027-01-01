"""Opt-in installed Part 2 comparison QA gate (plan V-U4); never installs, launches or drives an app.

The QA operator first runs the real installed scenarios (browser plus the
installed app's own HTTP API, generated clips only) and records evidence. This
gate then accepts that evidence. It is the comparison counterpart of
``test_one_app_install.py`` and shares its environment contract:

    VC_RUN_E2E=1 PLAN4B_INSTALL_E2E=1
    PLAN4B_QA_ROOT        existing owned plan4b-qa-* root (all evidence lives inside it)
    PLAN4B_QA_INSTALL     the installed child (app/current.json is read, never written)
    PLAN4B_QA_EVIDENCE    JSON child, schema videosuite-installed-qa/1
    PLAN4B_QA_NTFS_ROOT   optional separate NTFS root for VIDEOLYZER_DATA_ROOT only

Evidence rows map scenario names to ``{"status": "PASS", "log": "<child>"}``;
logs must be nonempty files inside the QA root. Extra fields used here:

* ``six_modes.runs``: ``{"quick_overall"|"quick_device"|"quick_both"|"full_overall"|
  "full_device"|"full_both": "<child JSON>"}``, each the installed app's
  ``GET /comparison/runs/{id}`` detail ``{"run": ..., "result": RunResult}``.
* ``three_candidates_all_pairs.run`` and ``failed_pair_coverage.run``: details as above.
* ``second_launch_reconnect``: ``run_id_before``/``run_id_after`` and
  ``backend_pid_before``/``backend_pid_after`` measured around the second launch.
* ``private_loopback_swarm.pieces``: JSON child
  ``{"files": {name: {"selected": [...], "requested": [...]}}, "external_connections": 0,
  "sessions_open_after": 0, "peers": ["127.0.0.1:<port>", ...]}``.

Opt-in with missing, skipped, failed or logless evidence is a failure, never a pass.
Without the opt-in the installed tests skip; a skip is not QA evidence.
"""
from __future__ import annotations

import json

import pytest

from test_one_app_install import installed, installed_qa, owned, require_scenarios  # noqa: F401

MODES = {f"{depth}_{results}": (depth, results)
         for depth in ("quick", "full") for results in ("overall", "device", "both")}
FAULTS = ("overall_profile_failure_refused", "quick_model_network_denied",
          "full_missing_asset_refused", "stale_settings_before_rank_refused")
HANDOFF = ("browser_close_during_pixels", "compare_rank_handoff", "second_launch_reconnect",
           "cancel_between_stages")


def load_detail(root, value):
    detail = json.loads(owned(root, value).read_text(encoding="utf-8"))
    assert isinstance(detail, dict) and isinstance(detail.get("result"), dict), "run detail without a result"
    result = detail["result"]
    assert result.get("schema") == "videosuite-comparison-run/1"
    assert detail.get("run", {}).get("run_id") == result.get("run_id")
    return result


def check_mode(result, depth, results, manifest=None):
    """The requested depth/answer and the stages it implies; nothing silently substituted."""
    request = result["request"]
    assert (request["depth"], request["results"]) == (depth, results), "evidence filed under the wrong mode"
    stages = set(result["completed_stages"])
    if depth == "quick":
        assert result["measurement"] == "metadata"
        assert "quick" in stages and not stages & {"pixels", "rank"}, "Quick ran pixel stages"
    else:
        assert result["measurement"] == "pixels"
        assert {"pixels", "rank"} <= stages and "quick" not in stages, "Full skipped pixel/rank stages"
    assert (result["overall"] is not None) == (results in ("overall", "both")), "overall answer presence"
    assert (result["device"] is not None) == (results in ("device", "both")), "device answer presence"
    if manifest is not None:
        provenance = result["provenance"]
        assert provenance["engine_tag"] == manifest["suite"]["engine_tag"]
        assert provenance["tool_version"] == manifest["suite"]["version"]


@installed
def test_installed_six_modes_and_skipped_stages(installed_qa):
    root, _, _, manifest, evidence = installed_qa
    # Expected refusals/skips are verified before any positive result is accepted.
    require_scenarios(root, evidence, FAULTS)
    require_scenarios(root, evidence, ("six_modes",))
    runs = evidence["scenarios"]["six_modes"].get("runs", {})
    assert set(runs) == set(MODES), "all six Quick/Full x Overall/Device/Both runs are required"
    seen = set()
    for key, (depth, results) in MODES.items():
        result = load_detail(root, runs[key])
        check_mode(result, depth, results, manifest)
        seen.add(result["run_id"])
    assert len(seen) == 6, "each mode needs its own run"


@installed
def test_installed_disconnect_handoff_reconnect_and_cancel(installed_qa):
    root, _, _, _, evidence = installed_qa
    require_scenarios(root, evidence, HANDOFF)
    row = evidence["scenarios"]["second_launch_reconnect"]
    assert row.get("run_id_before") and row["run_id_before"] == row.get("run_id_after"), "reconnect changed runs"
    assert row.get("backend_pid_before") and row["backend_pid_before"] == row.get("backend_pid_after"), \
        "second launch started a duplicate backend"


@installed
def test_installed_full_all_candidates_and_failed_pair_coverage(installed_qa):
    root, _, _, manifest, evidence = installed_qa
    require_scenarios(root, evidence, ("three_candidates_all_pairs", "failed_pair_coverage"))
    three = load_detail(root, evidence["scenarios"]["three_candidates_all_pairs"].get("run", ""))
    check_mode(three, "full", three["request"]["results"], manifest)
    coverage = three["coverage"]
    assert coverage["submitted"] == coverage["readable"] == 3 and len(three["facts"]) == 3, "candidates deduplicated"
    assert coverage["expected_pairs"] == coverage["completed_pairs"] == 3 and coverage["complete"] is True
    failed = load_detail(root, evidence["scenarios"]["failed_pair_coverage"].get("run", ""))
    coverage = failed["coverage"]
    assert coverage["complete"] is False and coverage["missing_pairs"] >= 1, "failed pair hidden from coverage"
    assert any(f["stage"] in ("facts", "pixels") for f in failed["failures"]), "failure not reported"


@installed
def test_private_loopback_swarm_only_downloads_selected_probe_pieces(installed_qa):
    root, _, _, _, evidence = installed_qa
    require_scenarios(root, evidence, ("private_loopback_swarm",))
    check_swarm(json.loads(owned(root, evidence["scenarios"]["private_loopback_swarm"].get("pieces", ""))
                           .read_text(encoding="utf-8")))


def check_swarm(pieces):
    files = pieces.get("files")
    assert isinstance(files, dict) and len(files) >= 2, "MKV and MP4 probes are required"
    for name, row in files.items():
        requested, selected = set(row.get("requested", [])), set(row.get("selected", []))
        assert requested and requested <= selected, f"{name}: pieces outside the selected probe ranges"
    assert pieces.get("external_connections") == 0, "connections outside loopback"
    assert pieces.get("sessions_open_after") == 0, "torrent session left open"
    peers = pieces.get("peers")
    assert peers and all(str(p).startswith("127.0.0.1:") for p in peers), "non-loopback peer"


# --- Always-run self-tests of the acceptance rules (no installed app needed) ---

def _result(depth, results, **changes):
    result = dict(schema="videosuite-comparison-run/1", run_id="run-1",
                  request=dict(depth=depth, results=results),
                  measurement="metadata" if depth == "quick" else "pixels",
                  completed_stages=["planning", "facts"] + (["quick"] if depth == "quick" else ["pixels", "rank"]),
                  overall={} if results in ("overall", "both") else None,
                  device={} if results in ("device", "both") else None,
                  provenance=dict(engine_tag="6661bb8f", tool_version="0.7.0"))
    result.update(changes)
    return result


@pytest.mark.parametrize("key", sorted(MODES))
def test_videosuite_comparison_gate_accepts_each_honest_mode(key):
    depth, results = MODES[key]
    check_mode(_result(depth, results), depth, results,
               dict(suite=dict(engine_tag="6661bb8f", version="0.7.0")))


@pytest.mark.parametrize("change", [
    dict(completed_stages=["planning", "facts", "quick", "pixels"]),
    dict(measurement="pixels"),
    dict(device={}),
    dict(overall=None),
    dict(request=dict(depth="full", results="overall")),
])
def test_videosuite_comparison_gate_refuses_substituted_quick_overall(change):
    with pytest.raises(AssertionError):
        check_mode(_result("quick", "overall", **change), "quick", "overall")


def test_videosuite_comparison_gate_refuses_full_without_pixels_or_wrong_engine():
    with pytest.raises(AssertionError):
        check_mode(_result("full", "both", completed_stages=["planning", "facts", "rank"]), "full", "both")
    with pytest.raises(AssertionError):
        check_mode(_result("full", "both"), "full", "both", dict(suite=dict(engine_tag="other", version="0.7.0")))


def test_videosuite_comparison_gate_refuses_skipped_or_logless_scenarios(tmp_path):
    for evidence in ({}, {"scenarios": {name: {"status": "SKIP"} for name in FAULTS}}):
        with pytest.raises((AssertionError, ValueError)):
            require_scenarios(tmp_path, evidence, FAULTS)


@pytest.mark.parametrize("change", [
    dict(files={"a.mkv": {"selected": [0, 1], "requested": [0, 1]}}),
    dict(files={"a.mkv": {"selected": [0, 1], "requested": [0, 5]}, "b.mp4": {"selected": [7], "requested": [7]}}),
    dict(files={"a.mkv": {"selected": [0], "requested": []}, "b.mp4": {"selected": [7], "requested": [7]}}),
    dict(external_connections=1), dict(sessions_open_after=1), dict(peers=["192.168.1.5:6881"]),
])
def test_videosuite_comparison_gate_refuses_unselected_or_external_swarm_traffic(change):
    pieces = dict(files={"a.mkv": {"selected": [0, 1, 2, 3], "requested": [0, 1, 2, 3]},
                         "b.mp4": {"selected": [72, 73, 80, 81], "requested": [72, 81]}},
                  external_connections=0, sessions_open_after=0, peers=["127.0.0.1:50001"])
    check_swarm(pieces)
    pieces.update(change)
    with pytest.raises(AssertionError):
        check_swarm(pieces)


def test_videosuite_comparison_gate_load_refuses_paths_outside_root(tmp_path):
    for value in ("", "..", str(tmp_path.parent / "foreign.json")):
        with pytest.raises(ValueError):
            load_detail(tmp_path, value)
