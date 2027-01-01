"""``/suite/...`` endpoints: the installed VideoSuite as guarded Dashboard jobs.

* ``GET  /suite/devices``  the CLI's device catalogue, cached 60 s (``reset_state`` clears it).
* ``GET  /suite/settings`` the owner-settings facts of the cached devices document; same gate, cache and errors as ``/suite/devices``.
  503 ``SuiteUnavailable`` (or a process that cannot start), 504 timeout, 502 every other
  failure (exit code 2 = a suite older than 0.3.0 without ``devices``: 502 with ``DEVICES_TOO_OLD_DETAIL``).
  HTTP errors never carry stderr text.
* ``POST /suite/score``    ``{paths, device?, player?, fs?, lang?, deep_dv?}`` -> ``{job_id}``
* ``POST /suite/rank``     ``{paths, reports_dir, device?, player?, fs?, lang?, wq?, wp?}`` -> ``{job_id}``
* ``POST /suite/compare``  ``{paths, out_dir, mode, top?, rank?}`` -> ``{job_id}`` (progress = stderr lines;
  cancel with ``POST /job/{id}/cancel``). With ``rank`` (device, player, fs, lang) the server keeps the run's choices
  and starts its one ranking itself when the comparison ends (``rank_job_id`` on the comparison job).
* ``POST /suite/compare/{job_id}/rank`` ``{}`` -> ``{job_id}``: Retry ranking of a finished comparison; idempotent.
* ``GET  /suite/compare/state`` -> ``{job: null | {job_id, paths, out_dir, mode, top, options, rank_job_id},
  last: null | {... , status}, default_out_dir}``: the comparison this app started that is still running (so a
  reloaded Suite tab can show it again), the newest finished one with its ranking (in memory only, while the app
  runs), and the default reports folder inside the app's data folder. Read only; nothing is started.

Request bodies are pydantic models (``extra="forbid"``) whose value rules are the D10 client's own
``_check_*`` functions (one source of truth). Every path goes through the D3 path guard (400/403/404, never
an echo of exception text): ``paths`` are video FILES, ``reports_dir`` an existing folder, ``out_dir`` a
folder that need not exist but whose parent must (and ``out_dir`` may not contain shell metacharacters).

Jobs (kinds ``suite_score|suite_rank|suite_compare``) answer HTTP 200 whatever happens; the outcome is
``status``: ``done`` with ``results`` = the CLI JSON, ``error`` with ``error`` (short message), ``error_kind``
(a ``suite_client.ERROR_KINDS`` value, or ``busy``/``internal``), ``error_detail`` (the last 500 characters of
stderr) and, when the CLI got as far as exiting, ``exit_code``; or ``cancelled`` (a running job has its CLI process
tree killed; a job cancelled while queued never starts the CLI). A compare whose CLI reported ``failed > 0`` keeps ``results`` and ends ``error`` /
``failed_pairs``.

Calibration routes are installed from ``calibration_routes.py`` and share these slots and path guards.
Concurrency: one heavy job (compare, deep-DV score, calibration build or deep-DV calibration plan) at a time
(409), at most two score/rank jobs (409; calibration reports use one). The
route takes the slot atomically and hands it to the runner (``_slot_held=True``); a runner called directly takes
the slot itself and ends its job ``busy`` if there is none. The slot is released in ``finally``.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import Annotated, Any, Callable, Dict, List, Literal, Mapping, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StringConstraints, field_validator, model_validator

from comparison_contracts import record_id
from comparison_reports import display_names, pair_note, read_pair
from jobs import TERMINAL, jobs
import suite_version
from path_guard import PathRejected, validate_user_path
from suite_client import (SuiteArgumentError, SuiteError, SuiteUnavailable, _check_dir, _check_fs, _check_lang,
                          _check_name, _check_weight, get_suite_client)

logger = logging.getLogger("video-analyzer.suite")

router = APIRouter(prefix="/suite", tags=["suite"])

DEVICES_TOO_OLD_DETAIL = ("VideoSuite does not support 'devices'; reinstall the 4K Video Comparator "
                          "(videosuite 0.3.0 or later)")
UNAVAILABLE_DETAIL = "VideoSuite is not installed (set VIDEOSUITE_PYTHON and VIDEOSUITE_ROOT)"
COMPARE_BUSY_DETAIL = "a comparison is already running"
SCORE_RANK_BUSY_DETAIL = "too many suite jobs are running"
HEAVY_TEXT = {"compare": "a comparison is already running", "deep_dv": "a deep Dolby Vision scan is already running",
              "calibration": "a calibration kit job is already running"}
HEAVY_SUFFIX = "only one heavy job (a picture comparison or a deep Dolby Vision scan) runs at a time"
HEAVY_SUFFIX_CALIBRATION = ("only one heavy job (a picture comparison, a deep Dolby Vision scan or a calibration "
                            "kit job) runs at a time")

MAX_PATHS = 50
MAX_SCORE_RANK_JOBS = 2
DEVICES_CACHE_SECONDS = 60.0
MAX_PROGRESS_EVENTS = 2000
_MAX_LINE = 500
_MAX_DETAIL = 500

_clock: Callable[[], float] = time.monotonic        # patched by tests


# ── state: devices cache and concurrency slots ───────────────────────────────────

_cache_lock = threading.Lock()
_devices_cache: "Optional[tuple[float, dict]]" = None


class _Slots:
    """One heavy job (a comparison, a deep-DV score or a calibration kit job), ``MAX_SCORE_RANK_JOBS`` score/rank
    jobs; check-and-take is atomic. The ``calibration`` slot is heavy and takes no score/rank capacity."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._heavy: Optional[str] = None
        self._score_rank = 0

    def acquire(self, slot: str) -> bool:
        return self.try_acquire(slot) is None

    def try_acquire(self, slot: str) -> Optional[str]:
        with self._lock:
            if slot not in ("compare", "calibration") and self._score_rank >= MAX_SCORE_RANK_JOBS:
                return SCORE_RANK_BUSY_DETAIL
            if slot in ("compare", "calibration", "score_rank+deep_dv") and self._heavy is not None:
                if slot == "compare" and self._heavy == "compare":
                    return COMPARE_BUSY_DETAIL
                if slot == "calibration" and self._heavy == "calibration":
                    return HEAVY_TEXT["calibration"]
                suffix = HEAVY_SUFFIX_CALIBRATION if "calibration" in (slot, self._heavy) else HEAVY_SUFFIX
                return f"{HEAVY_TEXT[self._heavy]}; {suffix}"
            if slot == "compare":
                self._heavy = "compare"
            elif slot == "calibration":
                self._heavy = "calibration"
            else:
                self._score_rank += 1
                if slot == "score_rank+deep_dv":
                    self._heavy = "deep_dv"
            return None

    def release(self, slot: str) -> None:
        with self._lock:
            if slot == "calibration":
                if self._heavy == "calibration":                # never frees another heavy job's slot
                    self._heavy = None
            elif slot == "compare":
                self._heavy = None
            else:
                self._score_rank = max(0, self._score_rank - 1)
                if slot == "score_rank+deep_dv":
                    self._heavy = None

    def reset(self) -> None:
        with self._lock:
            self._heavy = None
            self._score_rank = 0


_slots = _Slots()


def reset_state() -> None:
    """Forget the cached devices document and free every job slot (tests: ``clean_state``)."""
    global _devices_cache
    with _cache_lock:
        _devices_cache = None
    _slots.reset()
    with _compare_requests_lock:
        _compare_requests.clear()


# ── request models ───────────────────────────────────────────────────────────────

PathList = Annotated[List[Annotated[str, StringConstraints(max_length=4096)]], Field(min_length=1, max_length=MAX_PATHS)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _DeviceOptions(_Strict):
    device: Optional[str] = None
    player: Optional[str] = None
    fs: Optional[str] = None
    lang: Optional[str] = None

    @field_validator("device", "player")
    @classmethod
    def _names(cls, value: Optional[str], info: Any) -> Optional[str]:
        return None if value is None else _check_name(value, info.field_name)

    @field_validator("fs")
    @classmethod
    def _fs(cls, value: Optional[str]) -> Optional[str]:
        return _check_fs(value)

    @field_validator("lang")
    @classmethod
    def _lang(cls, value: Optional[str]) -> Optional[str]:
        return None if value is None else _check_lang(value)


class ScoreRequest(_DeviceOptions):
    paths: PathList
    deep_dv: Optional[StrictBool] = None


class RankRequest(_DeviceOptions):
    paths: PathList
    reports_dir: str = Field(max_length=4096)
    wq: Optional[float] = None
    wp: Optional[float] = None

    @field_validator("wq", "wp", mode="before")
    @classmethod
    def _weights(cls, value: Any, info: Any) -> Optional[float]:
        return None if value is None else _check_weight(value, info.field_name)

    @model_validator(mode="after")
    def _not_both_zero(self) -> "RankRequest":
        if self.wq == 0 and self.wp == 0:
            raise ValueError("wq and wp cannot both be zero")
        return self


class CompareRequest(_Strict):
    paths: PathList
    out_dir: str = Field(max_length=4096)
    mode: Literal["fast", "accurate"]
    top: Optional[Annotated[int, Field(strict=True, ge=1, le=6)]] = None
    # The device, player, USB file system and language to rank with when the comparison ends (QA round 4, M4/M5):
    # kept with the comparison on the server, and the server starts that one ranking itself.
    rank: Optional[_DeviceOptions] = None


# ── path guard glue ──────────────────────────────────────────────────────────────

def _guarded_path(raw: str, **kwargs: Any) -> str:
    try:
        return str(validate_user_path(raw, **kwargs))
    except PathRejected as exc:
        detail = exc.file_message(raw) if kwargs.get("must_be") == "file" else exc.message
        raise HTTPException(status_code=exc.status, detail=detail) from None


def _guarded_paths(paths: List[str], *, must_exist: bool = True) -> List[str]:
    """Guard video file paths. ``must_exist=False`` accepts a source that is offline (its file is missing) as long
    as its folder exists; the raw ADS/UNC/control-character and extension checks still apply."""
    return [_guarded_path(p, must_be="file", must_exist=must_exist) for p in paths]


def _guarded_folder(raw: str, what: str, *, must_exist: bool) -> str:
    resolved = _guarded_path(raw, must_be="dir", must_exist=must_exist)
    try:
        return _check_dir(resolved, what)
    except SuiteArgumentError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


def _options(**values: Any) -> Dict[str, Any]:
    return {k: v for k, v in values.items() if v is not None}


# ── job plumbing ─────────────────────────────────────────────────────────────────

def _cut_at_word(line: str, limit: int) -> str:
    """``line`` unchanged when it fits; otherwise cut at the last space before ``limit`` (never mid-word)."""
    if len(line) <= limit:
        return line
    head = line[:limit]
    space = head.rfind(' ')
    return (head[:space] if space > limit // 2 else head).rstrip()


def _emit(job_id: str, msg: str) -> None:
    jobs.append_event(job_id, msg)


def _fail(job_id: str, message: str, kind: str, detail: str = "", exit_code: Optional[int] = None) -> None:
    """Emit the failure event, THEN end the job (a cancel flag turns it into ``cancelled``)."""
    _emit(job_id, "Cancelled." if jobs.is_cancelled(job_id) else f"Error: {message}")
    if detail:
        jobs.update(job_id, error_detail=detail[-_MAX_DETAIL:])
    if exit_code is not None:
        jobs.update(job_id, exit_code=exit_code)
    jobs.fail(job_id, message, kind)


def _done(job_id: str, doc: Any, msg: str = "Done.") -> None:
    _emit(job_id, "Cancelled." if jobs.is_cancelled(job_id) else msg)
    jobs.update(job_id, progress="1/1")
    jobs.finish(job_id, dict(doc))


def _end_cancelled(job_id: str) -> None:
    """End a job that was cancelled (while queued, or after the client killed the CLI) as ``cancelled``."""
    jobs.request_cancel(job_id)                         # (no-op when the flag is already set)
    _emit(job_id, "Cancelled.")
    jobs.finish(job_id)


def _progress_forwarder(job_id: str) -> Callable[[str], None]:
    """An ``on_line`` callback: the last stderr line is ``current``; the first ``MAX_PROGRESS_EVENTS`` become events."""
    lines = 0

    def on_line(line: str) -> None:
        nonlocal lines
        jobs.update(job_id, current=_cut_at_word(line, _MAX_LINE))
        lines += 1
        if lines <= MAX_PROGRESS_EVENTS:
            _emit(job_id, _cut_at_word(line, _MAX_LINE))
        elif lines == MAX_PROGRESS_EVENTS + 1:
            _emit(job_id, "(further progress lines are not recorded)")

    return on_line


def _run_slotted(job_id: str, slot: str, slot_held: bool, body: Callable[[], None]) -> None:
    """Run ``body`` holding ``slot`` and map every failure to an honest job end.

    A job that was cancelled while it was still queued never starts the CLI."""
    if not slot_held:
        detail = _slots.try_acquire(slot)
        if detail is not None:
            _fail(job_id, detail, "busy")
            return
    try:
        if jobs.is_cancelled(job_id):
            _end_cancelled(job_id)
            return
        body()
    except SuiteError as exc:
        _fail(job_id, exc.message, exc.kind, exc.stderr_tail, exc.exit_code)
    except SuiteArgumentError as exc:
        _fail(job_id, str(exc), "usage")
    except SuiteUnavailable:
        _fail(job_id, "VideoSuite is not available.", "unavailable")
    except Exception:                                   # never let a runner end without ending its job
        logger.exception("suite job %s failed", job_id)
        _fail(job_id, "internal error", "internal")
    finally:
        _slots.release(slot)


def run_score_job(job_id: str, client: Any, paths: List[str], *, device: Optional[str] = None,
                  player: Optional[str] = None, fs: Optional[str] = None, lang: Optional[str] = None,
                  deep_dv: Optional[bool] = None, _slot_held: bool = False) -> None:
    def body() -> None:
        _emit(job_id, f"Scoring {len(paths)} file(s)")
        doc = client.score(paths, cancel=lambda: jobs.is_cancelled(job_id),
                           **_options(device=device, player=player, fs=fs, lang=lang, deep_dv=deep_dv))
        if doc is None:                                 # the client was cancelled and killed the process tree
            _end_cancelled(job_id)
            return
        _done(job_id, doc)

    _run_slotted(job_id, "score_rank+deep_dv" if deep_dv else "score_rank", _slot_held, body)


def _names_by_id(paths: List[str]) -> Dict[str, str]:
    """Record id to display name, only when two of the files have the same name (capitals do not count): the engine's
    labels are plain file names, so the screen needs the folder to tell them apart (QA round 4, R1)."""
    plain = [os.path.basename(p) for p in paths]
    names = display_names(paths)
    if names == plain:
        return {}
    out = {}
    for path, name in zip(paths, names):
        try:
            st = os.stat(path)
        except OSError:
            continue
        out[record_id(path, st.st_size, st.st_mtime_ns)] = name
    return out


def _pair_notes(doc: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The measured leans and size notes of a finished comparison's own reports."""
    rows = [p for p in doc.get("pairs") or [] if isinstance(p, dict) and isinstance(p.get("report"), str)]
    notes = [pair_note(read_pair(Path(p["report"]), [p.get("a"), p.get("b")])) for p in rows]
    return [n for n in notes if n is not None]


def run_rank_job(job_id: str, client: Any, paths: List[str], reports_dir: str, *, device: Optional[str] = None,
                 player: Optional[str] = None, fs: Optional[str] = None, lang: Optional[str] = None,
                 wq: Optional[float] = None, wp: Optional[float] = None, _slot_held: bool = False) -> None:
    def body() -> None:
        _emit(job_id, f"Ranking {len(paths)} file(s)")
        doc = client.rank(paths, reports_dir, cancel=lambda: jobs.is_cancelled(job_id),
                          **_options(device=device, player=player, fs=fs, lang=lang, wq=wq, wp=wp))
        if doc is None:                                 # the client was cancelled and killed the process tree
            _end_cancelled(job_id)
            return
        names = _names_by_id(paths)
        if names:
            doc = dict(doc, names=names)
        _done(job_id, doc)

    _run_slotted(job_id, "score_rank", _slot_held, body)


def run_compare_job(job_id: str, client: Any, paths: List[str], out_dir: str, mode: str = "fast",
                    top: Optional[int] = None, *, rank: Optional[Dict[str, Any]] = None,
                    _slot_held: bool = False) -> None:
    """Run the comparison; with ``rank`` (the run's device choices) the server then ranks it once (M5).

    The ranking job is made BEFORE the comparison job ends, so whoever sees the finished comparison also sees its
    ``rank_job_id`` (or ``rank_error``/``rank_error_kind`` when no ranking could start). It runs after the comparison
    slot is free."""
    ranking: Dict[str, str] = {}

    def body() -> None:
        _emit(job_id, f"Comparing {len(paths)} file(s) ({mode})")
        doc = client.compare(paths, out_dir, mode, 4 if top is None else top, on_line=_progress_forwarder(job_id),
                             cancel=lambda: jobs.is_cancelled(job_id))
        if doc is None:                                 # the client was cancelled and killed the process tree
            _end_cancelled(job_id)
            return
        if rank is not None and not jobs.is_cancelled(job_id):
            rank_id, detail, kind = _claim_rank(job_id, len(paths), out_dir)
            if rank_id is not None:
                ranking["job_id"] = rank_id
                jobs.update(job_id, rank_job_id=rank_id)
            else:
                jobs.update(job_id, rank_error=detail, rank_error_kind=kind)
        failed, notes = doc.get("failed", 0), _pair_notes(doc)
        extra = {"pair_notes": notes} if notes else {}
        if failed:
            jobs.update(job_id, results=dict(doc, **extra), progress="1/1")
            _fail(job_id, f"{failed} comparison pair(s) failed", "failed_pairs", getattr(doc, "stderr_tail", ""),
                  getattr(doc, "exit_code", None))
            return
        _done(job_id, dict(doc, **extra))

    _run_slotted(job_id, "compare", _slot_held, body)
    if "job_id" in ranking:
        if (jobs.get(job_id) or {}).get("status") == "cancelled":
            # Cancelled in the moment after its ranking was made: no ranking runs behind a cancelled comparison.
            _end_cancelled(ranking["job_id"])
            _slots.release("score_rank")
            return
        run_rank_job(ranking["job_id"], client, paths, out_dir, _slot_held=True, **(rank or {}))


# ── routes ───────────────────────────────────────────────────────────────────────

def _suite_unavailable(_request: Any, _exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": UNAVAILABLE_DETAIL})


def install(app: FastAPI) -> None:
    """Mount the router (and the calibration router) and the 503 mapping for a client that cannot be built."""
    import calibration_routes                           # imported here: it builds on this module's slots and guards

    app.include_router(router)
    app.include_router(calibration_routes.router)
    app.add_exception_handler(SuiteUnavailable, _suite_unavailable)


@router.get("/version")
def suite_version_status(request: Request, refresh: bool = False) -> Any:
    # Discovery happens inside the route so absence is a 200 handshake result.
    factory = request.app.dependency_overrides.get(get_suite_client, get_suite_client)
    return suite_version.ensure(suite_version._discover(factory), refresh=refresh)


_fill_lock = threading.Lock()


def _fresh_devices() -> Optional[dict]:
    with _cache_lock:
        cached = _devices_cache
        if cached is not None and _clock() - cached[0] < DEVICES_CACHE_SECONDS:
            return cached[1]
    return None


def _devices_document(client: Any, *, refresh: bool = False) -> Dict[str, Any]:
    """Version gate first; serialized cache fills; errors are never cached."""
    global _devices_cache
    version = suite_version.ensure(client)
    if version["status"] == "too_old":
        raise HTTPException(status_code=502, detail=version["message"])
    doc = None if refresh else _fresh_devices()
    if doc is not None:
        return doc
    with _fill_lock:
        if refresh:
            with _cache_lock:
                _devices_cache = None
        doc = _fresh_devices()
        if doc is not None:
            return doc
        try:
            doc = dict(client.devices())
        except SuiteError as exc:
            if exc.kind == "unavailable":
                raise HTTPException(status_code=503, detail=UNAVAILABLE_DETAIL) from None
            if exc.kind == "timeout":
                raise HTTPException(status_code=504, detail="VideoSuite timed out.") from None
            if exc.kind == "usage":
                raise HTTPException(status_code=502, detail=DEVICES_TOO_OLD_DETAIL) from None
            if exc.kind == "contract":
                raise HTTPException(status_code=502, detail="VideoSuite returned an unusable response.") from None
            raise HTTPException(status_code=502, detail="VideoSuite failed.") from None
        with _cache_lock:
            _devices_cache = (_clock(), doc)
        return doc


def invalidate_devices_cache() -> None:
    """Forget the cached devices/settings document, UNDER the fill lock (so a fill that started before the caller's
    write cannot store its stale document afterwards). Unlike ``reset_state`` it never touches the job slots."""
    global _devices_cache
    with _fill_lock:
        with _cache_lock:
            _devices_cache = None


@router.get("/devices")
def suite_devices(client: Any = Depends(get_suite_client), refresh: bool = False) -> Any:
    return _devices_document(client, refresh=refresh)


def _opt_str(value: Any) -> Optional[str]:
    return value if isinstance(value, str) else None


def _list(value: Any) -> list:
    return value if isinstance(value, list) else []


def settings_view(doc: Mapping[str, Any]) -> Dict[str, Any]:
    """Read-only settings facts; malformed optional values never cause a 500."""
    block = doc.get("settings")
    supported = isinstance(block, dict)
    block = block if supported else {}
    count = block.get("applied_count")
    devices: Dict[str, Any] = {}
    for dev in _list(doc.get("devices")):
        if not isinstance(dev, dict) or not isinstance(dev.get("id"), str):
            continue
        own = dev.get("settings") if isinstance(dev.get("settings"), dict) else {}
        overrides = []
        for player in _list(dev.get("players")):
            if not isinstance(player, dict):
                continue
            for item in _list(player.get("overrides")):
                if isinstance(item, dict):
                    overrides.append({"player": _opt_str(player.get("id")), "rule": _opt_str(item.get("rule")),
                                      "source": _opt_str(item.get("source")), "reason": _opt_str(item.get("reason")),
                                      "confidence": _opt_str(item.get("confidence"))})
        devices[dev["id"]] = {"label": _opt_str(dev.get("label")) or dev["id"],
                              "usb_filesystem": _opt_str(own.get("usb_filesystem")),
                              "audio_output": _opt_str(own.get("audio_output")), "overrides": overrides}
    return {"tool_version": _opt_str(doc.get("tool_version")), "supported": supported,
            "path": _opt_str(block.get("path")), "loaded": block.get("loaded") is True,
            "errors": [e for e in _list(block.get("errors")) if isinstance(e, str)],
            "applied_count": count if isinstance(count, int) and not isinstance(count, bool) else 0,
            "devices": devices}


@router.get("/settings")
def suite_settings(client: Any = Depends(get_suite_client), refresh: bool = False) -> Any:
    """Owner settings reported by VideoSuite; never reads the settings file itself."""
    return settings_view(_devices_document(client, refresh=refresh))


def _take_slot(slot: str) -> None:
    detail = _slots.try_acquire(slot)
    if detail is not None:
        raise HTTPException(status_code=409, detail=detail)


class SlotLease:
    """One held slot for a whole multi-stage chain (Plan 4B: a Full run's compare AND rank share one heavy lease).

    ``release`` is idempotent: a second call never frees a slot that another holder took afterwards."""

    def __init__(self, slot: str) -> None:
        self.slot = slot
        self._lock = threading.Lock()
        self._released = False

    def release(self) -> None:
        with self._lock:
            if self._released:
                return
            self._released = True
        _slots.release(self.slot)

    @property
    def released(self) -> bool:
        with self._lock:
            return self._released


def acquire_lease(slot: str) -> SlotLease:
    """Take ``slot`` atomically (409 with the usual busy detail) and return its lease."""
    _take_slot(slot)
    return SlotLease(slot)


def _start(slot: str, kind: str, total: int, background_tasks: BackgroundTasks, runner: Callable[..., None],
           *args: Any, **kwargs: Any) -> Dict[str, str]:
    _take_slot(slot)
    try:
        job_id = jobs.create(kind, progress="0/1", current="", total=total)
        background_tasks.add_task(runner, job_id, *args, _slot_held=True, **kwargs)
    except BaseException:
        _slots.release(slot)
        raise
    return {"job_id": job_id}


@router.post("/score")
def suite_score(body: ScoreRequest, background_tasks: BackgroundTasks, client: Any = Depends(get_suite_client)):
    paths = _guarded_paths(body.paths)
    return _start("score_rank+deep_dv" if body.deep_dv else "score_rank", "suite_score", len(paths),
                  background_tasks, run_score_job, client, paths,
                  device=body.device, player=body.player, fs=body.fs, lang=body.lang, deep_dv=body.deep_dv)


@router.post("/rank")
def suite_rank(body: RankRequest, background_tasks: BackgroundTasks, client: Any = Depends(get_suite_client)):
    paths = _guarded_paths(body.paths)
    reports_dir = _guarded_folder(body.reports_dir, "reports_dir", must_exist=True)
    return _start("score_rank", "suite_rank", len(paths), background_tasks, run_rank_job, client, paths, reports_dir,
                  device=body.device, player=body.player, fs=body.fs, lang=body.lang, wq=body.wq, wp=body.wp)


# The request of each Suite comparison this app started, by job id, so a reloaded Suite tab can show the one still running.
_compare_requests: Dict[str, Dict[str, Any]] = {}
_compare_requests_lock = threading.Lock()


def _default_reports_base() -> Path:
    """``suite-reports`` in the app's data folder; the Suite tab offers a fresh subfolder of it for every run."""
    import comparison_runs  # lazy: comparison_runs is the owner of the app's data folder
    return Path(comparison_runs.store.data_root()).absolute() / "suite-reports"


def _make_default_base_for(raw: str) -> None:
    """A per-run default folder sits directly in ``suite-reports``, which may not exist yet: make that one folder (and the
    data folder) so the usual guard (``out_dir``'s parent must exist) accepts it. Any other folder is left to the guard."""
    base = _default_reports_base()
    try:
        same = os.path.normcase(os.path.abspath(os.path.dirname(raw))) == os.path.normcase(str(base))
    except (TypeError, ValueError):
        return
    if same and not base.is_symlink():
        try:
            base.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass  # the guard below gives the usual answer


@router.post("/compare")
def suite_compare(body: CompareRequest, background_tasks: BackgroundTasks, client: Any = Depends(get_suite_client)):
    paths = _guarded_paths(body.paths)
    # The slot first: a refused (busy) comparison answers 409 before anything is made on disk (QA round 4, busy).
    lease = acquire_lease("compare")
    try:
        _make_default_base_for(body.out_dir)
        out_dir = _guarded_folder(body.out_dir, "out_dir", must_exist=False)
        options = None if body.rank is None else body.rank.model_dump(exclude_none=True)
        job_id = jobs.create("suite_compare", progress="0/1", current="", total=len(paths))
        with _compare_requests_lock:
            _compare_requests[job_id] = {"job_id": job_id, "paths": list(paths), "out_dir": out_dir,
                                         "mode": body.mode, "top": body.top, "options": options, "rank_job_id": None}
        background_tasks.add_task(run_compare_job, job_id, client, paths, out_dir, body.mode, body.top,
                                  rank=options, _slot_held=True)
    except BaseException:
        lease.release()
        raise
    return {"job_id": job_id}


_rank_claim_lock = threading.Lock()


def _claim_rank(compare_id: str, total: int, reports_dir: str) -> "tuple[Optional[str], str, str]":
    """Take a score/rank slot and make the ranking job of a finished comparison: ``(rank_job_id, "", "")``, or
    ``(None, detail, kind)`` when it cannot start (``busy`` when two score/rank jobs already run, ``not_found`` when
    the reports folder is gone, checked as ``/suite/rank`` checks it). Never raises."""
    try:
        _guarded_folder(reports_dir, "reports_dir", must_exist=True)
    except HTTPException as exc:
        return None, str(exc.detail), "not_found"
    try:
        detail = _slots.try_acquire("score_rank")
        if detail is not None:
            return None, detail, "busy"
        try:
            rank_id = jobs.create("suite_rank", step_of=compare_id, progress="0/1", current="", total=total)
        except BaseException:
            _slots.release("score_rank")
            raise
        with _compare_requests_lock:
            if compare_id in _compare_requests:
                _compare_requests[compare_id]["rank_job_id"] = rank_id
        return rank_id, "", ""
    except Exception:
        logger.exception("the ranking of comparison %s could not start", compare_id)
        return None, "the ranking could not start", "internal"


def _ranked(job: Optional[Dict[str, Any]]) -> bool:
    """A comparison with an answer to rank: done, or done with some failed pairs."""
    return job is not None and (job["status"] == "done"
                                or (job["status"] == "error" and job.get("error_kind") == "failed_pairs"))


@router.post("/compare/{job_id}/rank")
def suite_compare_rank(job_id: str, background_tasks: BackgroundTasks, client: Any = Depends(get_suite_client)):
    """Start (again) the ranking of a finished comparison that was started with ``rank`` choices (Retry ranking).
    Idempotent: while its ranking runs or after it finished, the same ``job_id`` comes back (two tabs, a double click)."""
    with _compare_requests_lock:
        request = dict(_compare_requests.get(job_id) or {})
    job = jobs.get(job_id)
    if not request or job is None or request.get("options") is None:
        raise HTTPException(status_code=404, detail="comparison not found")
    if not _ranked(job):
        raise HTTPException(status_code=409, detail="the comparison has not finished")
    with _rank_claim_lock:
        with _compare_requests_lock:
            current = (_compare_requests.get(job_id) or {}).get("rank_job_id") or job.get("rank_job_id")
        held = jobs.get(current) if current else None
        if held is not None and held["status"] in ("running", "done"):
            return {"job_id": current}
        rank_id, detail, kind = _claim_rank(job_id, len(request["paths"]), request["out_dir"])
        if rank_id is None:
            raise HTTPException(status_code=404 if kind == "not_found" else 409, detail=detail)
    background_tasks.add_task(run_rank_job, rank_id, client, request["paths"], request["out_dir"], _slot_held=True,
                              **request["options"])
    return {"job_id": rank_id}


@router.get("/compare/state")
def suite_compare_state() -> Dict[str, Any]:
    """The Suite comparison still running (newest first), the newest finished one with its ranking (kept only while the
    app runs and the job store holds it; null when the newest finished one was cancelled or failed), and the base of
    the default reports folders (the Suite tab adds a fresh subfolder per run)."""
    running: Optional[Dict[str, Any]] = None
    last: Optional[Dict[str, Any]] = None
    with _compare_requests_lock:
        for job_id in list(_compare_requests):
            job = jobs.get(job_id)
            if job is None:
                del _compare_requests[job_id]
            elif job["status"] in TERMINAL:
                entry = dict(_compare_requests[job_id])
                if entry.get("rank_job_id") is None and job.get("rank_job_id"):
                    entry["rank_job_id"] = job["rank_job_id"]
                last = dict(entry, status=job["status"]) if _ranked(job) else None
            else:
                running = dict(_compare_requests[job_id])
    return {"job": running, "last": last, "default_out_dir": str(_default_reports_base())}
