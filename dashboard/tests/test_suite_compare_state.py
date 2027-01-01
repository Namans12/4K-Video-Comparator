"""QA round 3, task DFIX2 (NEW-7): the Suite tab can find a comparison it started that is still running, and it gets a
default reports folder inside the app's data folder.

``GET /suite/compare/state`` -> ``{"job": null | {job_id, paths, out_dir, mode, top}, "default_out_dir": str}``.
"""
from __future__ import annotations

from pathlib import Path

import pytest

import jobs as jobs_module
import suite_routes


@pytest.fixture
def videos(tmp_path):
    a, b = tmp_path / "a.mkv", tmp_path / "b.mp4"
    a.write_bytes(b"x")
    b.write_bytes(b"x")
    return [str(a), str(b)]


@pytest.fixture(autouse=True)
def no_allowed_roots(monkeypatch):
    monkeypatch.delenv("VIDEOLYZER_ALLOWED_ROOTS", raising=False)


@pytest.fixture
def held_runner(monkeypatch):
    """The compare runner does nothing, so the job the route created stays running (a long comparison)."""
    monkeypatch.setattr(suite_routes, "run_compare_job", lambda *a, **k: None)


def test_no_comparison_running_gives_no_job_and_the_default_folder(client, isolated_run_store):
    r = client.get("/suite/compare/state")
    assert r.status_code == 200
    assert r.json() == {"job": None, "last": None,
                        "default_out_dir": str(Path(isolated_run_store.data_root()).absolute() / "suite-reports")}


def test_a_running_comparison_is_found_with_its_files_folder_mode_and_top(client, videos, tmp_path, held_runner):
    out = tmp_path / "reports"
    r = client.post("/suite/compare", json={"paths": videos, "out_dir": str(out), "mode": "accurate", "top": 3})
    assert r.status_code == 200
    job_id = r.json()["job_id"]
    state = client.get("/suite/compare/state").json()
    assert state["job"] == {"job_id": job_id, "paths": videos, "out_dir": str(out), "mode": "accurate", "top": 3,
                            "options": None, "rank_job_id": None}
    # once the job ends it is no longer offered
    jobs_module.jobs.finish(job_id)
    assert client.get("/suite/compare/state").json()["job"] is None


def test_a_cancelled_or_purged_job_is_not_offered(client, videos, tmp_path, held_runner):
    job_id = client.post("/suite/compare", json={"paths": videos, "out_dir": str(tmp_path / "o"), "mode": "fast"}).json()["job_id"]
    jobs_module.jobs.request_cancel(job_id)
    jobs_module.jobs.finish(job_id)
    assert client.get("/suite/compare/state").json()["job"] is None


def test_a_job_the_store_no_longer_holds_is_not_offered(client, videos, tmp_path, held_runner):
    client.post("/suite/compare", json={"paths": videos, "out_dir": str(tmp_path / "o"), "mode": "fast"})
    jobs_module.jobs.clear()
    assert client.get("/suite/compare/state").json()["job"] is None


def test_a_refused_comparison_is_not_remembered(client, videos, tmp_path):
    r = client.post("/suite/compare", json={"paths": videos, "out_dir": str(tmp_path / "missing" / "deeper"), "mode": "fast"})
    assert r.status_code in (400, 403, 404)
    assert client.get("/suite/compare/state").json()["job"] is None


# ── DFIX2 fix round 1 (M1, M7): a fresh per-run subfolder of the default is accepted ───────────────────────────────

def test_the_backend_accepts_a_per_run_subfolder_of_the_default_and_makes_only_its_base(client, videos, held_runner):
    base = Path(client.get("/suite/compare/state").json()["default_out_dir"])
    assert not base.exists()                                   # a fresh app data folder has no reports yet
    run1 = base / "20261217-153000"
    r = client.post("/suite/compare", json={"paths": videos, "out_dir": str(run1), "mode": "fast"})
    assert r.status_code == 200, r.text
    assert base.is_dir() and not run1.exists()                 # the engine makes the run folder itself
    assert client.get("/suite/compare/state").json()["job"]["out_dir"] == str(run1)


def test_a_missing_parent_elsewhere_is_still_refused(client, videos, tmp_path, held_runner):
    r = client.post("/suite/compare", json={"paths": videos, "out_dir": str(tmp_path / "no" / "such" / "run"), "mode": "fast"})
    assert r.status_code in (400, 403, 404)
    assert not (tmp_path / "no").exists()


# ── QA round 4, DFIX4-A: busy (no folder on a refusal), M4 (the run's choices on the server), M5 (one ranking, started
# by the server), M6 (a finished comparison is offered with its ranking while the app runs) ──────────────────────────

RANK = {"device": "sony_bravia_8_ii", "fs": "exfat", "lang": "eng"}


@pytest.fixture
def suite(tmp_path):
    """A fake engine: the comparison makes its folder (as the engine does) and returns the fixture document."""
    import main
    from suite_client import get_suite_client
    from test_suite_routes import FakeClient, fixture_doc

    def compare(paths, out_dir, mode, top, **kwargs):
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        return fixture_doc("compare.json")
    fake = FakeClient(compare=compare)
    main.app.dependency_overrides[get_suite_client] = lambda: fake
    return fake


def _rank_calls(fake):
    return [c for c in fake.calls if c[0] == "rank"]


def test_a_busy_refusal_makes_no_folder(client, videos):
    base = Path(client.get("/suite/compare/state").json()["default_out_dir"])
    assert suite_routes._slots.acquire("compare")            # another comparison holds the slot
    try:
        r = client.post("/suite/compare", json={"paths": videos, "out_dir": str(base / "20261222-101500"), "mode": "fast"})
    finally:
        suite_routes._slots.release("compare")
    assert r.status_code == 409
    assert not base.exists()
    assert client.get("/suite/compare/state").json()["job"] is None


def test_compare_stores_the_rank_choices_and_state_returns_them(client, videos, tmp_path, held_runner):
    out = tmp_path / "reports"
    job_id = client.post("/suite/compare", json={"paths": videos, "out_dir": str(out), "mode": "fast", "top": 2,
                                                 "rank": RANK}).json()["job_id"]
    state = client.get("/suite/compare/state").json()
    assert state["job"]["job_id"] == job_id and state["job"]["options"] == RANK
    assert state["job"]["rank_job_id"] is None


def test_bad_rank_choices_are_refused_like_a_rank_request(client, videos, tmp_path, held_runner):
    r = client.post("/suite/compare", json={"paths": videos, "out_dir": str(tmp_path / "o"), "mode": "fast",
                                            "rank": {"fs": "hfs"}})
    assert r.status_code == 422
    assert client.get("/suite/compare/state").json()["job"] is None


def test_the_server_ranks_once_when_the_comparison_ends(client, videos, tmp_path, suite):
    out = tmp_path / "reports"
    job_id = client.post("/suite/compare", json={"paths": videos, "out_dir": str(out), "mode": "fast",
                                                 "rank": RANK}).json()["job_id"]
    compare_job = jobs_module.jobs.get(job_id)
    assert compare_job["status"] == "done"
    rank_id = compare_job["rank_job_id"]
    assert jobs_module.jobs.get(rank_id)["status"] == "done" and jobs_module.jobs.get(rank_id)["kind"] == "suite_rank"
    calls = _rank_calls(suite)
    assert len(calls) == 1
    assert calls[0][1] == (videos, str(out)) and {k: calls[0][2][k] for k in RANK} == RANK
    # a second tab asking again gets the same ranking, never a second one
    assert client.post(f"/suite/compare/{job_id}/rank", json={}).json() == {"job_id": rank_id}
    assert len(_rank_calls(suite)) == 1


def test_a_finished_comparison_is_offered_with_its_ranking(client, videos, tmp_path, suite):
    out = tmp_path / "reports"
    job_id = client.post("/suite/compare", json={"paths": videos, "out_dir": str(out), "mode": "accurate", "top": 3,
                                                 "rank": RANK}).json()["job_id"]
    state = client.get("/suite/compare/state").json()
    assert state["job"] is None
    assert state["last"] == {"job_id": job_id, "paths": videos, "out_dir": str(out), "mode": "accurate", "top": 3,
                             "options": RANK, "rank_job_id": jobs_module.jobs.get(job_id)["rank_job_id"],
                             "status": "done"}


def test_a_comparison_without_rank_choices_is_not_ranked_by_the_server(client, videos, tmp_path, suite):
    job_id = client.post("/suite/compare", json={"paths": videos, "out_dir": str(tmp_path / "o"), "mode": "fast"}).json()["job_id"]
    assert "rank_job_id" not in jobs_module.jobs.get(job_id)
    assert _rank_calls(suite) == []
    assert client.post(f"/suite/compare/{job_id}/rank", json={}).status_code == 404


def test_busy_rank_slot_is_reported_not_lost_and_retry_is_idempotent(client, videos, tmp_path, suite):
    for _ in range(suite_routes.MAX_SCORE_RANK_JOBS):        # two score/rank jobs already run
        assert suite_routes._slots.acquire("score_rank")
    try:
        job_id = client.post("/suite/compare", json={"paths": videos, "out_dir": str(tmp_path / "o"), "mode": "fast",
                                                     "rank": RANK}).json()["job_id"]
    finally:
        for _ in range(suite_routes.MAX_SCORE_RANK_JOBS):
            suite_routes._slots.release("score_rank")
    compare_job = jobs_module.jobs.get(job_id)
    assert compare_job["status"] == "done" and compare_job["rank_error_kind"] == "busy"
    assert compare_job["rank_error"] == suite_routes.SCORE_RANK_BUSY_DETAIL and "rank_job_id" not in compare_job
    assert client.get("/suite/compare/state").json()["last"]["rank_job_id"] is None
    first = client.post(f"/suite/compare/{job_id}/rank", json={})
    second = client.post(f"/suite/compare/{job_id}/rank", json={})
    assert first.status_code == 200 and first.json() == second.json()
    assert len(_rank_calls(suite)) == 1
    assert client.get("/suite/compare/state").json()["last"]["rank_job_id"] == first.json()["job_id"]


def test_a_cancelled_last_comparison_is_not_offered(client, videos, tmp_path, held_runner):
    job_id = client.post("/suite/compare", json={"paths": videos, "out_dir": str(tmp_path / "o"), "mode": "fast",
                                                 "rank": RANK}).json()["job_id"]
    jobs_module.jobs.request_cancel(job_id)
    jobs_module.jobs.finish(job_id)
    state = client.get("/suite/compare/state").json()
    assert state["job"] is None and state["last"] is None


# ── QA round 4, DFIX4-A fix round 1 (I3, m5, m6, m7, m10) ────────────────────────────────────────────────────────────

def _start(client, videos, out):
    return client.post("/suite/compare", json={"paths": videos, "out_dir": str(out), "mode": "fast", "rank": RANK}).json()["job_id"]


def _slots_free():
    taken = [suite_routes._slots.acquire("score_rank") for _ in range(suite_routes.MAX_SCORE_RANK_JOBS)]
    for _ in filter(None, taken):
        suite_routes._slots.release("score_rank")
    compare = suite_routes._slots.acquire("compare")
    if compare:
        suite_routes._slots.release("compare")
    return all(taken) and compare


@pytest.mark.parametrize("ending", ["error", "crash", "cancelled"])
def test_a_ranking_that_did_not_finish_can_be_started_again(client, videos, tmp_path, suite, ending):
    from suite_client import SuiteError
    good = suite.rank

    def bad(*args, **kwargs):
        if ending == "cancelled":
            return None                                         # the engine was cancelled
        raise SuiteError("failed", "ranking failed") if ending == "error" else RuntimeError("surprise")
    suite.rank = bad
    job_id = _start(client, videos, tmp_path / "o")
    first = jobs_module.jobs.get(job_id)["rank_job_id"]
    assert jobs_module.jobs.get(job_id)["status"] == "done"
    assert jobs_module.jobs.get(first)["status"] == ("cancelled" if ending == "cancelled" else "error")
    assert _slots_free()
    suite.rank = good
    again = client.post(f"/suite/compare/{job_id}/rank", json={}).json()["job_id"]
    assert again != first and jobs_module.jobs.get(again)["status"] == "done"
    assert client.get("/suite/compare/state").json()["last"]["rank_job_id"] == again
    assert _slots_free()


def test_the_slots_are_free_after_a_failed_comparison(client, videos, tmp_path, suite):
    suite.compare = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("surprise"))
    job_id = _start(client, videos, tmp_path / "o")
    assert jobs_module.jobs.get(job_id)["status"] == "error" and _slots_free()
    assert _rank_calls(suite) == []


def test_a_missing_reports_folder_is_said_before_the_engine_is_asked(client, videos, tmp_path, suite):
    import shutil
    out, make = tmp_path / "o", suite.compare

    def compare(*args, **kwargs):
        doc = make(*args, **kwargs)
        shutil.rmtree(out)
        return doc
    suite.compare = compare
    job_id = _start(client, videos, out)
    job = jobs_module.jobs.get(job_id)
    assert job["status"] == "done" and job["rank_error_kind"] == "not_found" and "rank_job_id" not in job
    assert client.post(f"/suite/compare/{job_id}/rank", json={}).status_code == 404
    assert _rank_calls(suite) == [] and _slots_free()


def test_a_cancel_right_after_the_ranking_was_made_leaves_no_ranking(client, videos, tmp_path, suite, monkeypatch):
    real = suite_routes._claim_rank

    def claim(compare_id, *args):
        out = real(compare_id, *args)
        jobs_module.jobs.request_cancel(compare_id)
        return out
    monkeypatch.setattr(suite_routes, "_claim_rank", claim)
    job_id = _start(client, videos, tmp_path / "o")
    job = jobs_module.jobs.get(job_id)
    assert job["status"] == "cancelled" and jobs_module.jobs.get(job["rank_job_id"])["status"] == "cancelled"
    assert _rank_calls(suite) == [] and _slots_free()


def test_quit_when_finished_waits_for_the_ranking_too(client, videos, tmp_path, suite):
    make = suite.compare

    def compare(*args, **kwargs):
        jobs_module.jobs.accept_work(False)                     # "Quit when the current job finishes" pressed meanwhile
        return make(*args, **kwargs)
    suite.compare = compare
    try:
        job_id = _start(client, videos, tmp_path / "o")
    finally:
        jobs_module.jobs.accept_work(True)
    job = jobs_module.jobs.get(job_id)
    assert "rank_error" not in job and jobs_module.jobs.get(job["rank_job_id"])["status"] == "done"


def test_only_a_step_of_a_running_job_starts_while_the_app_waits_to_quit():
    store = jobs_module.JobStore()
    running, ended, cancelled = (store.create("suite_compare") for _ in range(3))
    store.finish(ended)
    store.request_cancel(cancelled)
    store.accept_work(False)
    assert store.create("suite_rank", step_of=running) in store
    for parent in (None, "unknown", ended, cancelled):
        with pytest.raises(RuntimeError):
            store.create("suite_rank", step_of=parent)
