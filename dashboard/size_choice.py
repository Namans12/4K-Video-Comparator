"""Is the bigger file worth its size? How different two versions of one film look to a viewer, measured next to the engine's
comparison and never part of its scores. ffmpeg's VMAF rates the smaller file against the bigger one (100 = looks the same; about
6 points is where people start to notice). A changed look (brightness, contrast, colours) is undone first and reported on its own, because
it is a matter of taste and not of quality. Colour bands, which VMAF does not see, are measured beside it (CAMBI). Only for normal (SDR) films of the same size and speed: VMAF is not made for HDR."""
from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, wait
from typing import Any, Callable, Dict, List, Optional, Tuple

import proc_guard

logger = logging.getLogger(__name__)

SPOTS = 10                          # moments spread over the film
SECONDS = 2.0
MIN_SPOTS = 6                       # fewer moments that line up: no answer
THUMB = (160, 90)                   # brightness is compared on small pictures, where compression no longer matters
MATCHED = 0.97                      # how alike the small pictures of one moment must be
LOOK_LEVELS = 2.5                   # average brightness or colour change (of 255) from which it is another look
MIN_SAVING = 1_000_000_000          # bytes; below this, or when the smaller file is not at least a fifth smaller, size is no question
_TIMEOUT = 60                       # seconds for one tool
_LIMIT = 240                        # seconds for one pair; the moments not started by then are left out


def worth_checking(small: Dict[str, Any], big: Dict[str, Any], pair: Optional[Dict[str, Any]]) -> bool:
    """Two media records (the smaller file first) and what their report says: a real difference in size, the same normal (SDR)
    film in the same frame, and a picture that did not measure the same or better in the smaller file."""
    a, b = small.get("video") or {}, big.get("video") or {}
    sizes = [(r.get("container") or {}).get("size_bytes") for r in (small, big)]
    lengths = [(r.get("container") or {}).get("duration_s") for r in (small, big)]
    if pair is None or pair["weak"] or None in sizes or None in lengths or sizes[1] - sizes[0] < MIN_SAVING or sizes[0] > 0.8 * sizes[1]:
        return False
    if any((r.get("hdr") or {}).get("formats") or (r.get("hdr") or {}).get("dolby_vision", {}).get("status") != "no_dv" for r in (small, big)):
        return False
    if any(v.get("color_transfer") in ("smpte2084", "arib-std-b67") for v in (a, b)):
        return False
    same = all(a.get(k) and a.get(k) == b.get(k) for k in ("width", "height", "fps")) and abs(lengths[0] - lengths[1]) < 2 and min(lengths) > 60
    led_by_small = pair["lead"] is not None and pair["ids"][pair["lead"]] == small["id"]
    even = pair["lead"] is None and all(area["better"] is None for area in pair["areas"])
    return bool(same and not led_by_small and not even)


def _thumbs(ffmpeg: str, path: str, at: float, frames: int) -> List[List[List[int]]]:
    """Small pictures from one moment on, each as its brightness and its two colour planes."""
    w, h = THUMB
    done = proc_guard.run_tool([ffmpeg, "-v", "error", "-nostdin", "-ss", f"{at:.3f}", "-i", path, "-map", "0:v:0", "-frames:v", str(frames),
                                "-vf", f"scale={w}:{h}:flags=area,format=yuv444p10le", "-f", "rawvideo", "-"], timeout=_TIMEOUT, text=False)
    data = memoryview(done.stdout[:len(done.stdout) // 2 * 2]).cast("H")
    size = w * h
    planes = [list(data[i:i + size]) for i in range(0, len(data) - size + 1, size)]
    return [planes[i:i + 3] for i in range(0, len(planes) - 2, 3)]


def _alike(a: List[int], b: List[int]) -> float:
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    va, vb = sum((x - ma) ** 2 for x in a), sum((y - mb) ** 2 for y in b)
    if va < n * 16 or vb < n * 16:                                        # an almost even picture (black, white) proves nothing
        return 0.0
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (va * vb) ** 0.5


def _curve(small: List[List[int]], big: List[List[int]]) -> List[Tuple[int, float]]:
    """The brightness of the bigger file for each brightness of the smaller one, as a rising curve of up to 17 points."""
    pairs = sorted((x, y) for a, b in zip(small, big) for x, y in zip(a, b))
    step, points = len(pairs) / 17, []
    for i in range(17):
        part = pairs[int(i * step):int((i + 1) * step)]
        x, y = sum(p[0] for p in part) / len(part), sum(p[1] for p in part) / len(part)
        if points and x - points[-1][0] < 4:
            continue
        points.append((round(x), max(y, points[-1][1]) if points else y))
    return points


def _expression(points: List[Tuple[int, float]]) -> str:
    """The curve for ffmpeg's lut filter; beyond both ends the change of the end point goes on."""
    first, last = points[0], points[-1]
    out = f"val+{last[1] - last[0]:.2f}"
    for (x0, y0), (x1, y1) in reversed(list(zip(points, points[1:]))):
        out = f"if(lt(val,{x1}),{y0:.2f}+(val-{x0})*{(y1 - y0) / (x1 - x0):.5f},{out})"
    return f"clip(if(lt(val,{first[0]}),val+{first[1] - first[0]:.2f},{out}),0,1023)"


def _spot(ffmpeg: str, small: str, big: str, at: float, fps: float, uhd: bool, work: str) -> Optional[Dict[str, float]]:
    a, b = _thumbs(ffmpeg, small, at, 9), _thumbs(ffmpeg, big, at, 9)
    if len(a) < 9 or len(b) < 9:
        return None
    # The same moment may sit a few frames apart; the middle picture of one is looked for in the other.
    alike, shift = max((_alike(a[4][0], b[4 + s][0]), s) for s in range(-4, 5))
    if alike < MATCHED:
        return None
    twins = [(a[i][0], b[i + shift][0]) for i in range(9) if 0 <= i + shift < 9]
    points = _curve([x for x, _ in twins[::2]], [y for _, y in twins[::2]])
    levels = [abs(y - x) / 4 for x, y in points]
    tint = max(sum(abs(x - y) for x, y in zip(a[4][c], b[4 + shift][c])) / len(a[4][c]) / 4 for c in (1, 2))
    same_tone = sum(levels) / len(levels) < LOOK_LEVELS
    tone = "" if same_tone or len(points) < 2 else f",lutyuv=y='{_expression(points)}'"
    model = "vmaf_4k_v0.6.1" if uhd else "vmaf_v0.6.1"
    ta, tb = (at, at + shift / fps) if shift >= 0 else (at - shift / fps, at)
    graph = (f"[0:v:0]format=yuv420p10le{tone},setpts=PTS-STARTPTS[d];[1:v:0]format=yuv420p10le,setpts=PTS-STARTPTS[r];"
             f"[d][r]libvmaf=model=version={model}:feature='name=cambi\\:full_ref=true':n_threads=4:n_subsample=3:log_fmt=json:log_path={at:.0f}.json")
    proc_guard.run_tool([ffmpeg, "-v", "error", "-nostdin", "-ss", f"{ta:.3f}", "-t", f"{SECONDS}", "-i", small, "-ss", f"{tb:.3f}", "-t", f"{SECONDS}",
                         "-i", big, "-filter_complex", graph, "-an", "-sn", "-f", "null", "-"], timeout=_TIMEOUT, cwd=work)
    with open(os.path.join(work, f"{at:.0f}.json"), encoding="utf-8") as stream:
        frames = [f["metrics"] for f in json.load(stream)["frames"]]
    if not frames:
        return None
    scores = [f["vmaf"] for f in frames]
    bands = sum(f["cambi"] - f["cambi_source"] for f in frames) / len(frames)
    mean = lambda rows: sum(map(sum, rows)) / sum(map(len, rows))                      # noqa: E731
    return dict(at=at, score=sum(scores) / len(scores), bands=bands, look=0.0 if same_tone and tint < LOOK_LEVELS else max(tint, sum(levels) / len(levels)), tint=tint,
                brighter=(mean([y for _, y in twins]) / max(1.0, mean([x for x, _ in twins])) - 1) * 100)


def measure(ffmpeg: str, small: str, big: str, *, duration: float, fps: float, width: int, height: int, cancel: Callable[[], bool] = lambda: False) -> Optional[Dict[str, Any]]:
    """``typical`` and ``worst`` moment (0 to 100), ``bands`` (the most the smaller file adds in one moment), ``scenes`` used, and
    ``look``: None, or when the two have a different look in any moment, how much brighter in percent the bigger file is. None when too few
    moments line up."""
    spots = [duration * (0.06 + 0.86 * i / (SPOTS - 1)) for i in range(SPOTS)]
    owner, started = proc_guard.owner_id(), time.monotonic()               # Quit and Cancel find the tools of this run by it
    with tempfile.TemporaryDirectory(prefix="size-") as work, ThreadPoolExecutor(3) as pool:
        def one(at: float) -> Optional[Dict[str, float]]:
            if cancel() or time.monotonic() - started > _LIMIT:
                return None
            try:
                with proc_guard.owner(owner):
                    return _spot(ffmpeg, small, big, at, fps, width > 2560 or height > 1440, work)
            except Exception as exc:                                       # one moment that cannot be read is left out
                logger.info("size check: no result at one moment (%s)", type(exc).__name__)
                return None
        jobs = [pool.submit(one, at) for at in spots]
        while wait(jobs, timeout=0.25).not_done:
            if cancel():
                proc_guard.cancel_tools(owner)
        rows = [r for r in (job.result() for job in jobs) if r is not None]
    if cancel() or len(rows) < MIN_SPOTS:
        return None
    changed = [r for r in rows if r["look"] > 0]
    return dict(typical=round(sum(r["score"] for r in rows) / len(rows), 1), worst=round(min(r["score"] for r in rows), 1), scenes=len(rows),
                bands=round(max(r["bands"] for r in rows), 1),
                look=round(sum(r["brighter"] for r in rows) / len(rows)) if changed else None)
