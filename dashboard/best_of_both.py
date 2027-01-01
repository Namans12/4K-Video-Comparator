"""Make best of both: one new file with the picture of one version and the sound of another. Nothing is re-compressed.

Local files only. The two originals are only read, never changed or deleted. Before anything is written the app checks that both
are the same version of the film (length) and that the sound keeps the same distance to the picture from start to end (the
loudness pattern of the same language is compared at nine places). A constant distance is corrected; anything else is refused with
the reason. The new file is written under a temporary name and gets its real name only after the final check."""
from __future__ import annotations

import array
import json
import logging
import math
import os
import re
import shutil
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import film_length
import proc_guard

logger = logging.getLogger(__name__)

# What the TV's own player decodes from USB, and how much one kbps of it is worth next to Dolby Digital. TrueHD is silent there,
# of DTS-HD at most the DTS core is heard. FLAC and DTS-HD are never taken over: nobody has heard them on the TV yet.
_WORTH = {"ac3": 1.0, "eac3": 1.5, "aac": 1.8, "opus": 2.2, "vorbis": 1.6, "dts": 0.7}
_PCM = 5000.0
_ENOUGH = 1100.0                    # above this more bitrate is not heard, so it does not count as better
_CLEARLY = 1.4                      # this many times the worth is a clearly better sound
_TEXT_SUBTITLES = {"mov_text": "srt", "tx3g": "srt"}      # MP4 text subtitles do not exist in an MKV: the same words as SRT
CONTAINERS = ("matroska", "mp4")

RATE, HOP = 4000, 40                # loudness every 10 ms
PATTERN, REACH = 40.0, 30.0         # seconds compared at one place, and how far off the other file may be
PLACES = 9
IN_TIME = 0.04                      # seconds: what the distances may differ and still be one distance (one film frame)
ALIKE = 0.6
MARGIN = 1_000_000_000              # free bytes that stay after the new file is written


class Refused(Exception):
    """These two files cannot be combined; the message is for the owner."""


class CheckFailed(Exception):
    """The new file did not pass the final check."""


class Cancelled(Exception):
    pass


# ── which sound is better ────────────────────────────────────────────────────────

def _language(code: Any) -> str:
    text = str(code or "").strip().lower().split("-")[0]
    return "" if text in ("", "und", "mul", "zxx") else {"en": "eng", "hi": "hin"}.get(text, text)


def language(records: Sequence[Dict[str, Any]]) -> str:
    """The owner's rule for a run that names no language: English if any version has it, else Hindi. One language for all files."""
    spoken = {_language(t.get("lang")) for r in records for t in r.get("audio") or []}
    return "hin" if "hin" in spoken and "eng" not in spoken else "eng"


def _key(track: Dict[str, Any]) -> str:
    codec = str(track.get("codec") or "").lower()
    if codec == "dts" and re.search(r"hd|ma\b|x\b", str(track.get("profile") or ""), re.I):
        return "dts_hd"
    return "pcm" if codec.startswith("pcm") else codec


def _spoken(record: Dict[str, Any], lang: str) -> List[Dict[str, Any]]:
    """The tracks in ``lang``, or the unlabelled ones when no track has a label."""
    tracks = list(record.get("audio") or [])
    return [t for t in tracks if _language(t.get("lang")) == lang] or ([] if any(_language(t.get("lang")) for t in tracks) else tracks)


def sound(record: Dict[str, Any], lang: str) -> Optional[Dict[str, Any]]:
    """The best track in ``lang`` that the TV is known to play, or None."""
    return max((t for t in _spoken(record, lang) if _key(t) in _WORTH or _key(t) == "pcm"), default=None,
               key=lambda t: (min(int(t.get("channels") or 0), 6), worth(t) or 0.0, int(t.get("channels") or 0)))


def worth(track: Dict[str, Any]) -> Optional[float]:
    if _key(track) == "pcm":
        return _PCM
    rate = track.get("bitrate_kbps")
    return float(rate) * _WORTH[_key(track)] if rate else None


def clearly_better(a: Optional[Dict[str, Any]], b: Optional[Dict[str, Any]]) -> bool:
    """Sound ``a`` is clearly better than ``b``: surround against stereo, or much more bitrate for its kind."""
    if a is None or b is None:
        return False
    ca, cb = int(a.get("channels") or 0), int(b.get("channels") or 0)
    if min(ca, 6) != min(cb, 6):
        return min(ca, 6) > min(cb, 6)
    wa, wb = worth(a), worth(b)
    return wa is not None and wb is not None and wb < _ENOUGH and wa >= _CLEARLY * wb


def _gains(other: Dict[str, Any], picture: Dict[str, Any], lang: str) -> bool:
    own = _spoken(picture, lang)
    if own and all(_key(t) == "truehd" for t in own):           # silent on the TV: any track that plays is better
        return sound(other, lang) is not None
    return clearly_better(sound(other, lang), sound(picture, lang))


def offer(records: Sequence[Dict[str, Any]], pairs: Sequence[Dict[str, Any]], lang: str, shorter: Sequence[Dict[str, Any]] = (),
          no_picture: Sequence[str] = ()) -> Optional[Dict[str, Any]]:
    """``{"picture", "sound", "shorter", "seconds"}`` when the file with the best picture has clearly worse sound than another one,
    else None. ``pairs`` is what the reports say (``pair_areas``); ``no_picture``: files the TV does not open. A file that fits is
    taken before one that is another version of the film (``shorter`` then names the shorter one and ``seconds`` how much)."""
    by_id = {r["id"]: r for r in records if (r.get("container") or {}).get("format") in CONTAINERS}
    beats = {(p["ids"][p["lead"]], p["ids"][1 - p["lead"]]) for p in pairs if p["lead"] is not None and not p["weak"]}
    pictures = [i for i in by_id if i not in no_picture and not any(b == i and a not in no_picture for a, b in beats)]
    if not pictures:
        return None
    wins = {i: sum(1 for a, _ in beats if a == i) for i in pictures}
    top = [i for i in pictures if wins[i] == max(wins.values())]
    picture = next((i for i in top if not any(_gains(by_id[o], by_id[i], lang) for o in top if o != i)), None)
    if picture is None:
        return None
    apart = {frozenset((s["id"], s["than"])): s for s in shorter}
    better = [i for i in by_id if (picture, i) in beats and _gains(by_id[i], by_id[picture], lang)]
    if not better:
        return None
    rank = lambda i: (frozenset((i, picture)) not in apart, min(int(sound(by_id[i], lang).get("channels") or 0), 6), worth(sound(by_id[i], lang)) or 0.0)  # noqa: E731
    best = max(better, key=rank)
    cut = apart.get(frozenset((best, picture)))
    return dict(picture=picture, sound=best, shorter=cut["id"] if cut else None, seconds=float(cut["seconds"]) if cut else None)


# ── the plan ─────────────────────────────────────────────────────────────────────

def movie_name(path: str) -> str:
    """ "Heat (1995)", "True Detective S01E01", or the file's own name when neither is in it."""
    stem = re.sub(r"^\d{1,2}\.\s+", "", os.path.splitext(os.path.basename(path))[0])      # "2. Troy": the owner's own numbering
    clean = lambda t: re.sub(r"\s+", " ", re.sub(r"[._]+", " ", t)).strip(" -([{")                    # noqa: E731
    episode = re.match(r"(.+?)[\s._-]+(s\d{1,2}e\d{1,3})(?!\d)", stem, re.I)
    if episode and clean(episode[1]):
        return f"{clean(episode[1])} {episode[2].upper()}"
    year = re.match(r"(.+?)[\s._(\[-]+((?:19|20)\d{2})(?!\d|p)", stem)
    return f"{clean(year[1])} ({year[2]})" if year and clean(year[1]) else stem


def free_name(folder: str, movie: str) -> str:
    n, name = 1, f"{movie} (Best of both).mkv"
    while os.path.exists(os.path.join(folder, name)):
        n += 1
        name = f"{movie} (Best of both {n}).mkv"
    return name


def make_plan(picture: Dict[str, Any], other: Dict[str, Any], lang: str) -> Dict[str, Any]:
    """What goes into the new file, how big it gets and if there is room for it. Reads no film."""
    track, own = sound(other, lang), sound(picture, lang) or next(iter(_spoken(picture, lang)), None)
    if track is None:
        raise Refused("The app found no sound track it could take over.")
    wanted = lambda r: [s for s in r.get("subtitles") or [] if _language(s.get("lang")) == lang]       # noqa: E731
    subtitles_from, subtitles = ("picture", wanted(picture)) if wanted(picture) else (
        "sound", [s for s in wanted(other) if str(s.get("format") or "") not in _TEXT_SUBTITLES])        # those cannot be moved exactly
    size, seconds = picture["container"]["size_bytes"] or 0, picture["container"].get("duration_s") or 0
    rate = lambda t: (t.get("bitrate_kbps") or 0) * 125 * seconds                                      # noqa: E731
    dropped = sum(rate(t) for t in picture.get("audio") or [])
    path = picture["source"]["path"]
    folder = os.path.dirname(path)
    need = int(size + rate(track))
    free = shutil.disk_usage(folder).free
    return dict(picture=picture["id"], sound=other["id"], folder=folder, name=free_name(folder, movie_name(path)),
                bytes=int(max(size * 0.5, need - dropped)), need_bytes=need + MARGIN, free_bytes=free, enough_space=free >= need + MARGIN,
                track=dict(index=track["index"], codec=track.get("codec") or "", channels=int(track.get("channels") or 0), lang=_language(track.get("lang"))),
                reference=own["index"] if own else None, subtitles_from=subtitles_from if subtitles else None,
                subtitles=[dict(index=s["index"], format=str(s.get("format") or "")) for s in subtitles])


# ── does the sound fit ───────────────────────────────────────────────────────────

def _loudness(ffmpeg: str, path: str, index: int, start: float, seconds: float) -> List[float]:
    """How loud one sound track is, every 10 ms from ``start`` on (silence where the track has nothing)."""
    lead = max(0.0, -start)
    done = proc_guard.run_tool([ffmpeg, "-v", "error", "-nostdin", "-ss", f"{max(0.0, start):.3f}", "-t", f"{seconds - lead:.3f}", "-i", path, "-map", f"0:{index}",
                                "-af", f"aresample={RATE}:async=1:first_pts=0", "-ac", "1", "-f", "s16le", "-"], timeout=180, text=False)
    data = array.array("h", done.stdout[:len(done.stdout) // 2 * 2])
    total = int(round(seconds * RATE / HOP))
    first = int(round(lead * RATE / HOP))
    out = [0.0] * first
    for i in range(0, len(data) - HOP + 1, HOP):
        block = data[i:i + HOP]
        out.append(sum(x * x for x in block) / HOP)
    out = [min(9.0, max(0.0, _log(x))) for x in out[:total]]
    return out + [0.0] * (total - len(out))


def _log(power: float) -> float:
    return math.log10(power + 1.0)


def _match(pattern: List[float], field: List[float]) -> Tuple[float, int]:
    """The best place of ``pattern`` in ``field`` as ``(likeness -1..1, position)``."""
    n = len(pattern)
    mean = sum(pattern) / n
    flat = [x - mean for x in pattern]
    own = sum(x * x for x in flat) ** 0.5
    if own < 0.05 * n ** 0.5:                                  # near silence has no pattern
        return 0.0, 0
    best = (-1.0, 0)
    total, squares = sum(field[:n]), sum(x * x for x in field[:n])
    for at in range(len(field) - n + 1):
        if at:
            gone, new = field[at - 1], field[at + n - 1]
            total += new - gone
            squares += new * new - gone * gone
        spread = squares - total * total / n
        if spread > 1e-6:
            like = sum(map(float.__mul__, flat, field[at:at + n])) / (own * spread ** 0.5)
            if like > best[0]:
                best = (like, at)
    return best


def distance(ffmpeg: str, a: Tuple[str, int], b: Tuple[str, int], at: float, reach: float = REACH) -> Tuple[float, float]:
    """``(likeness, seconds)``: the sound heard at ``at`` in ``a`` is heard ``seconds`` later in ``b``."""
    one, two = _loudness(ffmpeg, *a, at, PATTERN), _loudness(ffmpeg, *b, at - reach, PATTERN + 2 * reach)
    step = 5                                                    # first in steps of 50 ms, then exactly around the best place
    rough = lambda v: [sum(v[i:i + step]) / step for i in range(0, len(v) - step + 1, step)]           # noqa: E731
    like, place = _match(rough(one), rough(two))
    if like < ALIKE * 0.8:
        return like, 0.0
    first = max(0, place * step - 2 * step)
    like, fine = _match(one, two[first:first + len(one) + 4 * step])
    return like, (first + fine) * HOP / RATE - reach


def check_timing(ffmpeg: str, a: Tuple[str, int], b: Tuple[str, int], seconds: float, cancelled: Callable[[], bool] = lambda: False,
                 places: int = PLACES, reach: float = REACH) -> float:
    """The one distance between the two sound tracks, in seconds, or ``Refused`` with the reason."""
    found: List[Tuple[int, float]] = []
    last = max(0.0, seconds - PATTERN - 5)
    for i in range(places):
        if cancelled():
            raise Cancelled()
        like, off = distance(ffmpeg, a, b, 0.03 * last + 0.94 * last * i / (places - 1), reach)
        if like >= ALIKE:
            found.append((i, off))
    # One odd place between two that agree is a chance likeness (repeated music); an odd one at an end may be a real cut.
    found = [x for n, x in enumerate(found) if not (0 < n < len(found) - 1 and abs(found[n - 1][1] - found[n + 1][1]) <= IN_TIME < abs(x[1] - found[n - 1][1]))]
    third = lambda i: i * 3 // places                                                                  # noqa: E731
    if len(found) < (2 * places + 2) // 3 or len({third(i) for i, _ in found}) < 3:
        raise Refused("The app could not match the sound of the two files well enough to be sure that it fits the picture.")
    offs = sorted(off for _, off in found)
    middle = offs[len(offs) // 2]
    if offs[-1] - offs[0] <= IN_TIME:
        return middle
    steps = [y[1] - x[1] for x, y in zip(found, found[1:])]
    if all(s >= -0.02 for s in steps) or all(s <= 0.02 for s in steps):
        if max(abs(s) for s in steps) < 0.6 * (offs[-1] - offs[0]):
            raise Refused("The sound slowly drifts away from the picture, so it would not stay in time.")
    raise Refused("The two films are cut a little differently in some places, so the sound would not stay in time.")


# ── making the file ──────────────────────────────────────────────────────────────

def command(ffmpeg: str, picture: str, other: str, plan: Dict[str, Any], video_index: int, shift: float, target: str) -> List[str]:
    """One ffmpeg call: it copies the parts into ``target`` and, from the same packets, prints a checksum of picture and sound."""
    move = ["-ss", f"{shift:.3f}"] if shift > 0.0005 else ["-itsoffset", f"{-shift:.3f}"] if shift < -0.0005 else []
    cut = ["-copypriorss:a", "0"] if shift > 0.0005 else []                   # drop what lies before the start instead of keeping it
    streams = ["-map", f"0:{video_index}", "-map", f"1:{plan['track']['index']}"]
    source = 0 if plan["subtitles_from"] == "picture" else 1
    cut_subtitles = ["-copypriorss:s", "0"] if cut and source == 1 else []
    subtitles, kinds = [], []
    for n, s in enumerate(plan["subtitles"]):
        subtitles += ["-map", f"{source}:{s['index']}"]
        kinds += [f"-c:s:{n}", _TEXT_SUBTITLES.get(s["format"], "copy")]
    fonts = ["-map", f"{source}:t?"] if any(s["format"] in ("ass", "ssa") for s in plan["subtitles"]) else []
    return [ffmpeg, "-v", "error", "-nostdin", "-y", "-i", picture, *move, "-i", other,
            *streams, *subtitles, *fonts, "-map_metadata", "0", "-map_chapters", "0", "-c", "copy", *cut, *cut_subtitles, *kinds, "-disposition:a:0", "default",
            "-max_interleave_delta", "0", "-f", "matroska", target, *streams, "-c", "copy", *cut, "-f", "streamhash", "-hash", "md5", "-"]


def _hashes(text: str) -> Dict[str, str]:
    return {m[1]: m[2].lower() for m in re.finditer(r"^\d+,([va]),MD5=([0-9A-Fa-f]{32})\s*$", text or "", re.M)}


def _picture_facts(ffprobe: str, path: str) -> Dict[str, Any]:
    done = proc_guard.run_tool([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_streams", "-show_entries", "format=start_time", "-of", "json", path], timeout=60)
    data = json.loads(done.stdout or "{}")
    stream = (data.get("streams") or [{}])[0]
    start = float(stream.get("start_time") or 0) - float((data.get("format") or {}).get("start_time") or 0)
    dovi = next((d for d in stream.get("side_data_list") or [] if "dv_profile" in d), {})
    return dict({k: stream.get(k) for k in ("index", "codec_name", "width", "height", "pix_fmt", "color_transfer")},
                start=start, dv=(dovi.get("dv_profile"), dovi.get("dv_bl_signal_compatibility_id")))


def make(plan: Dict[str, Any], picture: str, other: str, *, tell: Callable[..., None], cancelled: Callable[[], bool]) -> Dict[str, Any]:
    """Check, copy, check again. ``tell(step=..., **more)`` reports where it is. Returns ``{"path", "name", "bytes", "shift"}``."""
    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if ffmpeg is None or ffprobe is None:
        raise Refused("The tool that copies the parts (ffmpeg) is not available.")
    lengths = [film_length.read_picture(ffprobe, p) for p in (picture, other)]
    gap = film_length.missing_seconds(*lengths)
    if gap is not None:
        minutes = max(1, round(abs(gap) / 60))
        raise Refused(f"They are different versions of the film: one is {minutes} minute{'' if minutes == 1 else 's'} shorter. The sound would not fit the picture.")
    if plan["reference"] is None:
        raise Refused("The file with the better picture has no sound in this language, so the app cannot check if the other sound fits.")
    seconds = min([x["seconds"] for x in lengths if x["seconds"]] or [0.0])
    if seconds < 5 * PATTERN:
        raise Refused("The film is too short to check that the sound fits.")
    tell(step="timing")
    shift = check_timing(ffmpeg, (picture, plan["reference"]), (other, plan["track"]["index"]), seconds, cancelled)
    if abs(shift) < 0.015:                                      # below the size of one sound packet: nothing to correct
        shift = 0.0
    before = _picture_facts(ffprobe, picture)
    if shutil.disk_usage(plan["folder"]).free < plan["need_bytes"]:
        raise Refused("There is not enough free space on this drive any more.")
    tell(step="copying", shift=round(shift, 3), percent=0)
    part = os.path.join(plan["folder"], f"{plan['name']}.unfinished")
    if os.path.exists(part):
        raise Refused(f"A file named {os.path.basename(part)} is already there. Remove it and try again.")
    kept = False

    def grown() -> None:
        if os.path.exists(part):
            tell(step="copying", percent=min(99, int(100 * os.path.getsize(part) / max(1, plan["bytes"]))))

    try:
        done = _long_tool(command(ffmpeg, picture, other, plan, before["index"] or 0, shift, part), cancelled, grown)
        wanted = _hashes(done.stdout)
        if done.returncode != 0 or set(wanted) != {"v", "a"}:
            logger.warning("best of both: ffmpeg ended with %s: %s", done.returncode, (done.stderr or "")[-400:])
            raise CheckFailed()
        tell(step="checking")
        read = _long_tool([ffmpeg, "-v", "error", "-nostdin", "-i", part, "-map", "0:v:0", "-map", "0:a:0", "-c", "copy", "-f", "streamhash", "-hash", "md5", "-"],
                          cancelled)
        after = _picture_facts(ffprobe, part)
        if _hashes(read.stdout) != wanted or any(before[k] != after[k] for k in before if k not in ("index", "start")):
            raise CheckFailed()
        try:
            left = check_timing(ffmpeg, (picture, plan["reference"]), (part, 1), seconds, cancelled, places=3, reach=2.0)
        except Refused:
            raise CheckFailed() from None
        if abs(left - (after["start"] - before["start"])) > IN_TIME:        # against the picture: both may have moved together
            raise CheckFailed()
        target = os.path.join(plan["folder"], free_name(plan["folder"], movie_name(picture)))
        os.rename(part, target)                                 # Windows refuses when the name exists: nothing is overwritten
        kept = True
        return dict(path=target, name=os.path.basename(target), bytes=os.path.getsize(target), shift=round(shift, 3))
    finally:
        if not kept and os.path.exists(part):
            _remove(part)


def _long_tool(args: List[str], cancelled: Callable[[], bool], tick: Callable[[], None] = lambda: None) -> Any:
    """Run a tool that reads or writes a whole film; Cancel stops it within a second."""
    result: Dict[str, Any] = {}

    def work() -> None:
        try:
            result["done"] = proc_guard.run_tool(args, timeout=12 * 3600)
        except BaseException as exc:                            # handed to the caller below
            result["error"] = exc

    worker = threading.Thread(target=proc_guard.inherit_owner(work), daemon=True)
    worker.start()
    while worker.is_alive():
        worker.join(1.0)
        if cancelled():
            proc_guard.cancel_tools(proc_guard.owner_id())
        else:
            tick()
    if cancelled():
        raise Cancelled()
    if "error" in result:
        raise result["error"]
    return result["done"]


def _remove(path: str) -> None:
    for _ in range(20):                                         # the stopped tool may hold the file for a moment
        try:
            os.remove(path)
            return
        except OSError:
            time.sleep(0.25)
    logger.warning("best of both: the unfinished file could not be removed")
