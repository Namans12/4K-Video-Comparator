"""How long the picture of each version runs, and which version is clearly shorter (another cut, or a part is missing).

Container lengths alone mislead: a long extra track makes an MP4 look minutes longer than its film. So when two files differ,
the picture's own length is read from the file header (no decoding). Two files with the same number of pictures are one
length: the same film at 24 and at 25 pictures a second."""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import proc_guard

logger = logging.getLogger(__name__)

SHORTER_SECONDS = 60.0             # the engine's ranking uses the same limits (videosuite/ranking.py)
SHORTER_SHARE = 0.05
_CLOCK = re.compile(r"(\d+):(\d{2}):(\d{2}(?:\.\d+)?)")


def _number(value: Any) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if 0 < out < 1e9 else None


def read_picture(ffprobe: str, path: str) -> Dict[str, Optional[float]]:
    """``{"seconds", "frames"}`` of the first picture track, from the file header; None where the file does not say."""
    done = proc_guard.run_tool([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=duration,nb_frames,avg_frame_rate:stream_tags",
                                "-of", "json", path], timeout=30)
    streams = (json.loads(done.stdout or "{}").get("streams") or [{}])[0]
    tags = {str(k).upper().split("-")[0]: v for k, v in (streams.get("tags") or {}).items()}
    seconds = _number(streams.get("duration"))
    clock = _CLOCK.match(str(tags.get("DURATION") or ""))
    if seconds is None and clock:
        seconds = _number(int(clock[1]) * 3600 + int(clock[2]) * 60 + float(clock[3]))
    frames = _number(streams.get("nb_frames")) or _number(tags.get("NUMBER_OF_FRAMES"))
    up, _, down = str(streams.get("avg_frame_rate") or "").partition("/")
    rate = (_number(up) or 0) / (_number(down) or 1)
    if seconds is None and frames and rate > 0:
        seconds = frames / rate
    if frames and seconds and (rate <= 0 or abs(frames / rate - seconds) > 0.02 * seconds):
        frames = None                                          # a count left over from the file this one was made from
    return dict(seconds=seconds, frames=frames)


def missing_seconds(a: Dict[str, Optional[float]], b: Dict[str, Optional[float]]) -> Optional[float]:
    """How much shorter ``a`` runs than ``b`` (negative: longer), or None when they are one length or it is not known."""
    if not a.get("seconds") or not b.get("seconds"):
        return None
    if a.get("frames") and b.get("frames") and abs(a["frames"] - b["frames"]) <= 0.005 * max(a["frames"], b["frames"]):
        return None
    gap = b["seconds"] - a["seconds"]
    return gap if abs(gap) >= min(SHORTER_SECONDS, SHORTER_SHARE * max(a["seconds"], b["seconds"])) else None


def shorter(records: List[Dict[str, Any]], ffprobe: Optional[str], *, local: bool = True) -> List[Dict[str, Any]]:
    """``[{"id", "than", "seconds"}]`` for every version that is clearly shorter than another one. Files whose container
    lengths agree are never opened again; links (``local`` False) are compared by their container length."""
    known = {r["id"]: dict(seconds=_number((r.get("container") or {}).get("duration_s")), frames=None) for r in records}
    differ = {i for i in known for j in known if i != j and missing_seconds(known[i], known[j]) is not None}
    if local and ffprobe is not None:
        for r in records:
            if r["id"] in differ:
                try:
                    read = read_picture(ffprobe, r["source"]["path"])
                except Exception as exc:                              # a header that cannot be read: its container length stays
                    logger.warning("picture length not read (%s)", type(exc).__name__)
                    continue
                if read["seconds"]:
                    known[r["id"]] = read
    pairs: List[Tuple[str, str]] = [(i, j) for i in known for j in known if i != j]
    found = [(i, j, missing_seconds(known[i], known[j])) for i, j in pairs]
    return [dict(id=i, than=j, seconds=round(gap, 1)) for i, j, gap in found if gap is not None and gap > 0]
