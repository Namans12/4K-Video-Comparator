# runtime_bootstrap MUST be the first import (loads torch before numpy/cv2/scipy).
# Project root is on sys.path for `uvicorn server.app:app` run from the root; fall back otherwise.
try:
    import runtime_bootstrap  # noqa: F401
except ImportError:  # pragma: no cover - launched from another cwd
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
    import runtime_bootstrap  # noqa: F401

import os
import hmac
import time
import uuid
import json
import threading
import queue
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Header, HTTPException, UploadFile, File, Request
from fastapi.responses import StreamingResponse, Response
from pydantic import BaseModel, Field

from .torrent_stream import fetch_metadata, stream_compare, wait_for_range, iter_file_range

APP_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = Path(
    os.environ.get("VIDEO_COMPARATOR_REPORTS_DIR", str(APP_ROOT / "reports"))
).expanduser()
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

API_KEY = os.environ.get("VIDEO_COMPARE_API_KEY", "").strip()


class CompareRequest(BaseModel):
    magnet1: Optional[str] = Field(default=None)
    magnet2: Optional[str] = Field(default=None)
    torrent1_path: Optional[str] = Field(default=None)
    torrent2_path: Optional[str] = Field(default=None)


app = FastAPI(title="Video Comparator Torrent API")

ACTIVE_JOBS = {}
ACTIVE_JOBS_LOCK = threading.Lock()


def _require_auth(x_api_key: Optional[str]):
    if not API_KEY:
        return
    # compare_digest: constant-time, so the key cannot be recovered by timing.
    if not x_api_key or not hmac.compare_digest(x_api_key.encode("utf-8"), API_KEY.encode("utf-8")):
        raise HTTPException(status_code=401, detail="Invalid API key")


def _parse_range(range_header: str, file_size: int):
    """
    Parse a single HTTP ``Range: bytes=...`` header into inclusive (start, end).

    Supports ``N-M``, ``N-`` and the suffix form ``-N`` (the LAST N bytes). The suffix
    form used to be read as "first N+1 bytes", so a demuxer that probes the end of the
    file (e.g. MP4 with a trailing moov atom) received the wrong data.
    Raises ValueError for anything unsatisfiable.
    """
    spec = range_header.strip()
    if not spec.lower().startswith("bytes="):
        raise ValueError("unsupported range unit")
    spec = spec[len("bytes="):].split(",", 1)[0].strip()  # multi-range: serve the first
    start_str, end_str = spec.split("-", 1)
    if file_size <= 0:
        raise ValueError("empty file")
    if start_str == "":
        suffix = int(end_str)
        if suffix <= 0:
            raise ValueError("empty suffix range")
        start = max(0, file_size - suffix)
        end = file_size - 1
    else:
        start = int(start_str)
        end = int(end_str) if end_str else file_size - 1
    start = max(0, start)
    end = min(end, file_size - 1)
    if end < start:
        raise ValueError("unsatisfiable range")
    return start, end


@app.get("/health")
def health():
    return {"ok": True}


def _run_job(req: CompareRequest, job_dir: Path, job_id: str, progress_q: Optional[queue.Queue] = None):
    info1 = fetch_metadata(req.magnet1, req.torrent1_path, job_dir / "t1")
    info2 = fetch_metadata(req.magnet2, req.torrent2_path, job_dir / "t2")

    if not info1.main_video_path or not info2.main_video_path:
        raise RuntimeError("Failed to identify main video files in torrents")

    token = uuid.uuid4().hex
    with ACTIVE_JOBS_LOCK:
        ACTIVE_JOBS[job_id] = {
            "info1": info1,
            "info2": info2,
            "token": token,
        }

    def progress_callback(pct: float, msg: str):
        if progress_q is not None:
            progress_q.put({"type": "progress", "percent": pct, "message": msg})

    t_start = time.time()
    # ffmpeg reads the torrent through THIS server's /stream endpoint, so the URL must
    # use the port uvicorn is really listening on. It was hard-coded to :8000, which
    # silently broke every comparison when the server ran on any other port.
    base_url = os.environ.get("VIDEO_COMPARATOR_STREAM_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
    ffmpeg_input1 = f"{base_url}/stream/{job_id}/t1?token={token}"
    ffmpeg_input2 = f"{base_url}/stream/{job_id}/t2?token={token}"
    try:
        result_paths = stream_compare(
            info1,
            info2,
            output_dir=job_dir,
            progress_callback=progress_callback,
            ffmpeg_input1=ffmpeg_input1,
            ffmpeg_input2=ffmpeg_input2,
        )
    finally:
        # Always unregister the job. On failure the entry (holding both libtorrent
        # sessions and a still-valid stream token) used to be left in ACTIVE_JOBS forever.
        with ACTIVE_JOBS_LOCK:
            ACTIVE_JOBS.pop(job_id, None)
    elapsed = time.time() - t_start
    return result_paths, elapsed


@app.post("/compare")
def compare(req: CompareRequest, x_api_key: Optional[str] = Header(default=None)):
    _require_auth(x_api_key)

    if not (req.magnet1 or req.torrent1_path) or not (req.magnet2 or req.torrent2_path):
        raise HTTPException(status_code=400, detail="Provide magnet1/magnet2 or torrent1_path/torrent2_path")

    job_id = str(uuid.uuid4())
    job_dir = REPORTS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    try:
        result_paths, elapsed = _run_job(req, job_dir, job_id)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    return {
        "job_id": job_id,
        "elapsed_seconds": round(elapsed, 2),
        "winner": result_paths.get("winner"),
        "report_json": str(result_paths.get("json_path")),
        "report_text": str(result_paths.get("text_path")),
        "report_html": str(result_paths.get("html_path")),
    }


@app.post("/compare_upload")
def compare_upload(
    torrent1: UploadFile = File(...),
    torrent2: UploadFile = File(...),
    x_api_key: Optional[str] = Header(default=None),
):
    _require_auth(x_api_key)
    job_id = str(uuid.uuid4())
    job_dir = REPORTS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    t1_path = job_dir / "t1.torrent"
    t2_path = job_dir / "t2.torrent"
    t1_path.write_bytes(torrent1.file.read())
    t2_path.write_bytes(torrent2.file.read())

    req = CompareRequest(torrent1_path=str(t1_path), torrent2_path=str(t2_path))
    try:
        result_paths, elapsed = _run_job(req, job_dir, job_id)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    return {
        "job_id": job_id,
        "elapsed_seconds": round(elapsed, 2),
        "winner": result_paths.get("winner"),
        "report_json": str(result_paths.get("json_path")),
        "report_text": str(result_paths.get("text_path")),
        "report_html": str(result_paths.get("html_path")),
    }


@app.post("/compare_stream")
def compare_stream(req: CompareRequest, x_api_key: Optional[str] = Header(default=None)):
    _require_auth(x_api_key)

    if not (req.magnet1 or req.torrent1_path) or not (req.magnet2 or req.torrent2_path):
        raise HTTPException(status_code=400, detail="Provide magnet1/magnet2 or torrent1_path/torrent2_path")

    job_id = str(uuid.uuid4())
    job_dir = REPORTS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    progress_q: queue.Queue = queue.Queue()
    result_holder = {}

    def worker():
        try:
            result_paths, elapsed = _run_job(req, job_dir, job_id, progress_q)
            result_holder["result"] = {
                "job_id": job_id,
                "elapsed_seconds": round(elapsed, 2),
                "winner": result_paths.get("winner"),
                "report_json": str(result_paths.get("json_path")),
                "report_text": str(result_paths.get("text_path")),
                "report_html": str(result_paths.get("html_path")),
            }
        except Exception as e:
            result_holder["error"] = str(e)
        finally:
            progress_q.put({"type": "done"})

    threading.Thread(target=worker, daemon=True).start()

    def event_stream():
        while True:
            evt = progress_q.get()
            if evt.get("type") == "progress":
                yield f"data: {json.dumps(evt)}\n\n"
            elif evt.get("type") == "done":
                if "error" in result_holder:
                    yield f"data: {json.dumps({'type':'error','message': result_holder['error']})}\n\n"
                else:
                    yield f"data: {json.dumps({'type':'result', **result_holder['result']})}\n\n"
                break

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/stream/{job_id}/{which}")
def stream_range(job_id: str, which: str, request: Request, token: Optional[str] = None):
    if request.client and request.client.host not in ("127.0.0.1", "::1"):
        raise HTTPException(status_code=403, detail="Forbidden")
    with ACTIVE_JOBS_LOCK:
        job = ACTIVE_JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Unknown job")
    if token is None or token != job.get("token"):
        raise HTTPException(status_code=403, detail="Invalid token")
    info = job["info1"] if which == "t1" else job["info2"] if which == "t2" else None
    if not info or not info.main_video_path:
        raise HTTPException(status_code=404, detail="Video not found")

    file_path = info.main_video_path
    try:
        file_size = file_path.stat().st_size
    except OSError:
        raise HTTPException(status_code=404, detail="Video not available yet")
    range_header = request.headers.get("range")
    if not range_header or not range_header.lower().startswith("bytes="):
        raise HTTPException(status_code=416, detail="Range required")

    try:
        start, end = _parse_range(range_header, file_size)
    except Exception:
        raise HTTPException(status_code=416, detail="Invalid range")

    timeout_s = int(os.getenv("TORRENT_RANGE_WAIT_S", "1800") or "1800")
    ok = wait_for_range(info.handle, file_path, start, end, timeout_s=timeout_s)
    if not ok:
        raise HTTPException(status_code=503, detail="Range not available yet")

    headers = {
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Accept-Ranges": "bytes",
        "Content-Length": str(end - start + 1),
    }
    return StreamingResponse(
        iter_file_range(file_path, start, end),
        status_code=206,
        media_type="application/octet-stream",
        headers=headers,
    )
