"""The data behind the short answer on top of a result: the other devices and the picture areas of each pair. Both are
extra: they come from the same frozen facts and measurements, and a result without them is still a complete result."""
import copy
import json
import os

import pytest

import comparison_contracts as cc
import comparison_reports as reports
import comparison_runs as cr
import jobs as jobs_module
import native_chooser
from suite_client import SuiteError
from test_comparison_runs import FakeSuite, fixture4b, request, run_to_end, seams  # noqa: F401

OTHERS = [("galaxy_tab_s9_ultra", "vlc"), ("vivobook_pro_16x", "vlc")]


def for_device(kwargs, name):
    """The real emitted answer, under the device and player that were asked for."""
    if kwargs.get("device") in (None, "sony_bravia_8_ii"):
        return None
    doc = fixture4b(name)
    doc["devices"] = {f"{kwargs['device']}/{kwargs['player']}": doc["devices"]["sony_bravia_8_ii/builtin_usb"]}
    if "alternatives" in doc:
        doc.update(alternatives=[], selected=dict(device=kwargs["device"], player=kwargs["player"]))
    return doc


@pytest.mark.parametrize("depth,command,name", [("full", "rank", "rank_device"), ("quick", "quick", "quick_device")])
def test_a_device_run_also_answers_the_other_devices(seams, depth, command, name):
    client = FakeSuite(**{command: lambda k: for_device(k, name)})
    run_id, job_id = run_to_end(request("both", depth), client)
    result = cr.store.result(run_id)
    assert jobs_module.jobs.get(job_id)["status"] == "done"
    assert [(o["device"], o["primary_player"]) for o in result["other_devices"]] == OTHERS
    assert all(f"{d}/{p}" in o["answer"]["devices"] for o, (d, p) in zip(result["other_devices"], OTHERS))
    asked = [k for n, k in client.calls if n == command and k.get("device") in dict(OTHERS)]
    assert all(k["fs"] is None and k["audio_output"] is None and k["lang"] == "eng" for k in asked)
    snaps = {(k.get("records") or k.get("snapshot"))["records_digest"] for k in asked}
    assert snaps == {result["snapshot"]["records_digest"]}                      # the frozen facts, nothing read again
    assert cc.validate_run_result(result) == result


@pytest.mark.parametrize("error", [SuiteError("timeout", "videosuite timed out."), OSError("disk full")])
@pytest.mark.parametrize("depth,command", [("full", "rank"), ("quick", "quick")])
def test_a_failing_other_device_never_costs_the_answer(seams, depth, command, error):
    def hook(kwargs):
        if kwargs.get("device") not in (None, "sony_bravia_8_ii"):
            raise error
    run_id, job_id = run_to_end(request("both", depth), FakeSuite(**{command: hook}))
    result = cr.store.result(run_id)
    assert jobs_module.jobs.get(job_id)["status"] == "done" and result["overall"] and result["device"]
    assert "other_devices" not in result and result["failures"] == []


def test_cancel_while_asking_the_other_devices_cancels_the_run(seams):
    def hook(kwargs):
        if kwargs.get("device") == "galaxy_tab_s9_ultra":
            jobs_module.jobs.request_cancel(cr.store.list_all()[0]["job_id"])
            return "cancel"
    run_id, _ = run_to_end(request("device", "full"), FakeSuite(rank=hook))
    assert cr.store.get(run_id)["stage"] == "cancelled" and "other_devices" not in cr.store.result(run_id)


def test_contract_refuses_a_wrong_other_device(seams):
    run_id, _ = run_to_end(request("both", "quick"), FakeSuite(quick=lambda k: for_device(k, "quick_device")))
    good = cr.store.result(run_id)
    for change in (dict(device="sony_bravia_8_ii"), dict(device="fridge"), dict(primary_player="kodi"), dict(answer={})):
        bad = copy.deepcopy(good)
        bad["other_devices"][0].update(change)
        with pytest.raises(cc.ContractError):
            cc.validate_run_result(bad)
    run_id, _ = run_to_end(request("overall", "quick"), FakeSuite())
    bad = dict(cr.store.result(run_id), other_devices=good["other_devices"])
    with pytest.raises(cc.ContractError):
        cc.validate_run_result(bad)


def test_picture_areas_follow_the_report_and_skip_what_it_did_not_use(tmp_path):
    axes = [dict(name="detail_preservation", score_v1=15.0, score_v2=19.4, winner="video2", active=True),
            dict(name="motion_integrity", score_v1=70.8, score_v2=71.9, winner="tie"),
            dict(name="hdr_fidelity", score_v1=50, score_v2=50, winner="tie", active=False),
            dict(name="noise_handling", score_v1=None, score_v2=37.5, winner="video2", active=True)]
    path = tmp_path / "r.json"
    path.write_text(json.dumps(dict(video1=dict(filename="A.mkv"), video2=dict(filename="B.mkv"), comparison=dict(axis_results=axes))), encoding="utf-8")
    assert reports.read_pair(path)["areas"] == [dict(key="detail_preservation", values=[15.0, 19.4], better=1),
                                                dict(key="motion_integrity", values=[70.8, 71.9], better=None)]
    path.write_text("not json", encoding="utf-8")
    assert reports.read_pair(path)["areas"] == []


GOOD = dict(winner="video1", classification="hard_win", video1_score=49.4, video2_score=45.1, alignment_confidence=0.95, confidence_basis="measured_picture")


@pytest.mark.parametrize("change,want", [
    ({}, dict(lead=0, clear=True, weak=False)),
    (dict(winner="video2", video1_score=45.1, video2_score=49.4), dict(lead=1, clear=True, weak=False)),
    (dict(winner="tie", classification="tie"), dict(lead=None, clear=False, weak=False)),
    (dict(classification="soft_preference", video1_score=60), dict(lead=0, clear=False, weak=False)),
    (dict(video1_score=45, video2_score=50), dict(lead=0, clear=False, weak=False)),             # won by checks, not by score
    (dict(confidence_notes=["Only 7 of 30 sampled frame pairs could be decoded and analysed (truncated or damaged file?)"]), dict(lead=0, clear=True, weak=True)),
    (dict(video2_score=46), dict(lead=0, clear=False, weak=False)),
    (dict(video2_score=None), dict(lead=0, clear=False, weak=False)),
    (dict(alignment_confidence=0.56), dict(lead=0, clear=True, weak=True)),                       # a tie there has no warning of its own
    (dict(alignment_confidence=None), dict(lead=0, clear=True, weak=True)),
    (dict(match_warning="The frames matched only partly."), dict(lead=0, clear=True, weak=True)),
    (dict(confidence_basis="picture_uncertain"), dict(lead=0, clear=True, weak=True)),
    (dict(confidence_notes=["Content check: the two files look like DIFFERENT content"]), dict(lead=0, clear=True, weak=True)),
])
def test_a_pairs_own_result_and_how_far_to_trust_it(tmp_path, change, want):
    path = tmp_path / "r.json"
    path.write_text(json.dumps(dict(video1=dict(filename="A.mkv"), video2=dict(filename="B.mkv"), comparison={**GOOD, **change})), encoding="utf-8")
    assert reports.read_pair(path)["standing"] == want


def test_run_result_carries_the_areas_with_the_reports_own_order(seams):
    client = FakeSuite()
    original = client.compare

    def compare(paths, out_dir, *args, **kwargs):
        doc = original(paths, out_dir, *args, **kwargs)
        for pair in doc["pairs"]:
            names = [os.path.basename(pair["b"]), os.path.basename(pair["a"])]           # the report lists them the other way round
            body = dict(video1=dict(filename=names[0]), video2=dict(filename=names[1]),
                        comparison=dict(axis_results=[dict(name="detail_preservation", score_v1=9, score_v2=4, winner="video1", active=True)]))
            open(pair["report"], "w", encoding="utf-8").write(json.dumps(body))
        return doc
    client.compare = compare
    run_id, _ = run_to_end(request("overall", "full"), client)
    result = cr.store.result(run_id)
    names = {c["record_id"]: os.path.basename(c["path"]) for c in result["snapshot"]["candidates"]}
    assert [[names[i] for i in p["ids"]] for p in result["pair_areas"]] == [["B.mkv", "A.mkv"], ["C.mkv", "A.mkv"], ["C.mkv", "B.mkv"]]
    assert all(p["areas"] == [dict(key="detail_preservation", values=[9.0, 4.0], better=0)] for p in result["pair_areas"])


# ── the file window opens on top of the browser ─────────────────────────────────

def test_the_file_window_belongs_to_an_always_on_top_window(monkeypatch):
    owners = []
    monkeypatch.setattr(native_chooser, "_open_dialog", lambda owner: owners.append(owner) or [])

    @native_chooser.contextmanager
    def front():
        yield 4242
    monkeypatch.setattr(native_chooser, "_front_window", front)
    assert native_chooser._dialog(None) == [] and native_chooser._dialog(7) == []
    assert owners == [4242, 7]                                                  # a given owner is kept


@pytest.mark.skipif(os.name != "nt", reason="Windows only")
def test_the_front_window_is_on_top_has_no_size_and_goes_away():
    import ctypes
    from ctypes import wintypes as w
    user = ctypes.WinDLL("user32")
    user.IsWindow.argtypes = [w.HWND]
    with native_chooser._front_window() as hwnd:
        area = w.RECT()
        user.GetWindowRect(w.HWND(hwnd), ctypes.byref(area))
        assert user.GetWindowLongW(w.HWND(hwnd), -20) & 0x8                     # WS_EX_TOPMOST
        assert (area.right - area.left, area.bottom - area.top) == (0, 0)
    assert not user.IsWindow(hwnd)
