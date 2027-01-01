#!/usr/bin/env python3
"""
Best-of-breed remux planning.

When a comparison finds that one file has the better video and another the better
audio, the right answer is usually neither file - it is a remux that takes the best
stream of each kind. This module turns a comparison result into the exact command to
build that file, with the safety checks that make the output trustworthy.

Why the checks matter more than the command: a remux across two different releases
silently desyncs unless the sources really are frame-compatible. So a plan is only
emitted as SAFE when the sources agree on duration, frame rate and frame count.
Otherwise the plan is downgraded and the reason is stated.

Also encodes two container hazards learned the hard way:

  1. Cover art. Many releases embed a poster as an MJPEG video stream flagged
     `attached_pic`. A naive `-map 0:v` copies it as a second *real* video track and
     the flag is lost, which makes some players mis-route or drop audio entirely.
     Always select the specific video stream, never the whole `v` set.

  2. Container delay. An audio stream can carry a delay relative to video. Copying it
     into a different container without carrying that delay shifts sync.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
from bounded_subprocess import run_bounded
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from ffmpeg_locator import find_ffmpeg, find_ffprobe
except ImportError:                                     # pragma: no cover - always present in-tree
    def find_ffmpeg(*_a, **_k):                         # type: ignore[misc]
        return None

    def find_ffprobe(*_a, **_k):                        # type: ignore[misc]
        return None

logger = logging.getLogger(__name__)

# Sources must agree this closely before a cross-file remux is considered safe.
DURATION_TOLERANCE_S = 0.5
FPS_TOLERANCE = 0.001
# A container start-time mismatch of up to one frame is tolerated as-is. A larger one is
# compensated with -itsoffset, up to this cap; beyond it the sources are different edits
# and the remux is refused.
MAX_ITSOFFSET_S = 10.0
# The same film is often sold at two speeds: 24.000 fps (WEB-DL) and 23.976 fps (Blu-ray), or 25 fps (PAL). Both hold
# the SAME frames, so the durations differ by exactly the frame-rate ratio. The video can then be retimed (a lossless
# timestamp change) to play at the audio source's speed. Beyond this ratio the files are different masters.
RETIME_MAX_RATIO = 1.05
RETIME_TOLERANCE = 3e-4        # how closely the duration ratio must equal the frame-rate ratio
# Counting packets demuxes the whole file (no decode), but a 4K remux is tens of GB.
PROBE_TIMEOUT_S = 180
PACKET_COUNT_TIMEOUT_S = 900


@dataclass
class StreamPick:
    """One chosen stream and why it was chosen."""
    file_path: str
    file_label: str
    stream_index: int
    stream_type: str                      # 'video' | 'audio' | 'subtitle'
    itsoffset_s: float = 0.0              # applied to this pick's input (see compute_input_offset)
    codec: str = ""
    language: str = ""
    description: str = ""
    reason: str = ""
    score: Optional[float] = None


@dataclass
class RemuxPlan:
    """A complete, checked plan for building the best-of-breed file."""
    safe: bool = False
    safety_reasons: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    video: Optional[StreamPick] = None
    audio: List[StreamPick] = field(default_factory=list)
    subtitles: List[StreamPick] = field(default_factory=list)

    output_path: str = ""
    # Executable forms: argument lists for subprocess (no shell, so no quoting hazards).
    ffmpeg_argv: List[str] = field(default_factory=list)
    mkvmerge_argv: List[str] = field(default_factory=list)
    verify_argv: List[str] = field(default_factory=list)
    # Copy-paste forms. ffmpeg_command / mkvmerge_command / verify_command are PowerShell
    # syntax (single-quoted); the *_cmd variants are for cmd.exe.
    ffmpeg_command: str = ""
    mkvmerge_command: str = ""
    verify_command: str = ""
    ffmpeg_command_cmd: str = ""
    verify_command_cmd: str = ""
    command_note: str = ""
    explanation: List[str] = field(default_factory=list)
    needed: bool = True
    skip_reason: str = ""
    # The video source plays at a different speed from the audio source (same frames, e.g. 24.000 vs 23.976 fps):
    # its timestamps are multiplied by this factor (ffmpeg -itsscale) so picture and sound line up. 1.0 = untouched.
    video_time_scale: float = 1.0
    retime_note: str = ""
    # per-track audio comparison (audio_analyzer.summarize_audio_comparison), shown in the pair reports
    audio_comparison: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ==================== PROBING ====================

def probe_file(path: str) -> Dict[str, Any]:
    """Full stream inventory plus the fields the safety checks need."""
    ffprobe = _ffprobe_exe()
    if not ffprobe:
        logger.warning("ffprobe not found; cannot probe %s", path)
        return {}
    try:
        p = run_bounded(
            [ffprobe, "-v", "error", "-show_streams", "-show_format", "-of", "json", path],
            capture_output=True, text=True, timeout=PROBE_TIMEOUT_S, errors="replace",
            creationflags=_NO_WINDOW)
        if p.returncode != 0:
            return {}
        data = json.loads(p.stdout or "{}")
    except (subprocess.TimeoutExpired, OSError, json.JSONDecodeError):
        return {}

    fmt = data.get("format") or {}
    streams = data.get("streams") or []
    out: Dict[str, Any] = {
        "path": path,
        "duration": _f(fmt.get("duration")),
        "start_time": _f(fmt.get("start_time")),
        "size": _i(fmt.get("size")),
        "format_name": str(fmt.get("format_name") or ""),
        "video": [], "audio": [], "subtitle": [], "attachments": [],
    }
    for s in streams:
        tags = s.get("tags") or {}
        disp = s.get("disposition") or {}
        entry = {
            "index": _i(s.get("index")) or 0,
            "start_time": _f(s.get("start_time")),
            "codec": str(s.get("codec_name") or ""),
            "language": str(tags.get("language") or ""),
            "title": str(tags.get("title") or ""),
            "default": bool(disp.get("default")),
            "forced": bool(disp.get("forced")),
            "attached_pic": bool(disp.get("attached_pic")),
        }
        kind = s.get("codec_type")
        if kind == "video":
            entry.update({
                "width": _i(s.get("width")), "height": _i(s.get("height")),
                "fps": _fps(s.get("r_frame_rate")),
                "avg_fps": _fps(s.get("avg_frame_rate")),
                "pix_fmt": str(s.get("pix_fmt") or ""),
                "nb_frames": _i(s.get("nb_frames")),
                "bitrate_kbps": _kbps(_bps_tag(tags) or s.get("bit_rate")),
                "profile": str(s.get("profile") or ""),
                "level": _i(s.get("level")),
                "color_transfer": str(s.get("color_transfer") or ""),
                "color_primaries": str(s.get("color_primaries") or ""),
                "color_space": str(s.get("color_space") or ""),
                "bit_depth": _i(s.get("bits_per_raw_sample")),
            })
            # Cover art is not a video track, even though the container says video.
            if entry["attached_pic"] or (entry.get("codec") in ("mjpeg", "png")
                                        and (entry.get("width") or 0) < 1000):
                out["attachments"].append(entry)
            else:
                out["video"].append(entry)
        elif kind == "audio":
            entry.update({
                "channels": _i(s.get("channels")) or 0,
                "channel_layout": str(s.get("channel_layout") or ""),
                "sample_rate": _i(s.get("sample_rate")) or 0,
                "bitrate_kbps": _audio_kbps(entry["codec"], _bps_tag(tags), s.get("bit_rate")),
                "profile": str(s.get("profile") or ""),
            })
            out["audio"].append(entry)
        elif kind == "subtitle":
            out["subtitle"].append(entry)
    return out


_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


def _ffprobe_exe() -> Optional[str]:
    """ffprobe resolved the same way as the rest of the app (not whatever PATH has)."""
    try:
        return find_ffprobe()
    except Exception:                                   # locator must never break planning
        return None


# Counting reads the whole file. A fixed 15 minutes was not enough for a 44 GB file on a busy USB drive (the plan then
# failed safe as "frame count unavailable"), so the limit scales with the file at a pessimistic 30 MB/s.
PACKET_COUNT_MIN_MBPS = 30.0
PACKET_COUNT_MAX_TIMEOUT_S = 7200


def _packet_count_timeout(path: str) -> float:
    try:
        size = os.path.getsize(path)
    except OSError:
        return PACKET_COUNT_TIMEOUT_S
    return float(min(PACKET_COUNT_MAX_TIMEOUT_S, max(PACKET_COUNT_TIMEOUT_S, size / (PACKET_COUNT_MIN_MBPS * 1024 * 1024))))


def _packet_cache_path() -> Optional[Path]:
    base = os.environ.get("VC_CACHE_DIR") or os.path.join(
        os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), ".cache"), "VideoComparator", "cache")
    try:
        os.makedirs(base, exist_ok=True)
        return Path(base) / "packet_counts.json"
    except OSError:
        return None


def _packet_cache_key(path: str, stream_index: int) -> Optional[str]:
    import hashlib
    try:
        st = os.stat(path)
    except OSError:
        return None
    ident = f"{os.path.normcase(os.path.abspath(path))}|{st.st_size}|{st.st_mtime_ns}|{int(stream_index)}"
    return hashlib.sha1(ident.encode("utf-8", "replace")).hexdigest()


def _packet_cache_load() -> Dict[str, int]:
    f = _packet_cache_path()
    try:
        return {k: int(v) for k, v in json.loads(f.read_text(encoding="utf-8")).items()} if f and f.exists() else {}
    except (OSError, ValueError, AttributeError):
        return {}


def _packet_cache_store(key: str, n: int) -> None:
    f = _packet_cache_path()
    if f is None:
        return
    try:
        data = _packet_cache_load()
        data[key] = int(n)
        if len(data) > 2000:                              # keep the file small
            data = dict(list(data.items())[-1000:])
        tmp = f.with_name(f"{f.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        os.replace(str(tmp), str(f))
    except OSError:
        pass


def count_video_packets(path: str, stream_index: int,
                        timeout: Optional[float] = None) -> Optional[int]:
    """
    Count the packets of one stream by demuxing (no decode).

    One video packet is one frame, so this stands in for the frame count when the
    container does not store one (Matroska normally does not). Returns None on any
    failure - callers must treat that as "unknown", never as a match.

    The count of an unchanged file (same path, size, modification time) is remembered, so a file that takes part
    in several plans is not read end to end each time.
    """
    ffprobe = _ffprobe_exe()
    if not ffprobe:
        return None
    key = _packet_cache_key(path, stream_index)
    if key:
        cached = _packet_cache_load().get(key)
        if cached and cached > 0:
            return cached
    if timeout is None:
        timeout = _packet_count_timeout(path)
    try:
        p = run_bounded(
            [ffprobe, "-v", "error", "-count_packets", "-select_streams", str(int(stream_index)),
             "-show_entries", "stream=nb_read_packets", "-of", "json", path],
            capture_output=True, text=True, timeout=timeout, errors="replace",
            creationflags=_NO_WINDOW)
        if p.returncode != 0:
            return None
        streams = (json.loads(p.stdout or "{}").get("streams") or [])
        n = _i(streams[0].get("nb_read_packets")) if streams else None
        if n is not None and n > 0:
            if key:
                _packet_cache_store(key, n)
            return n
        return None
    except (subprocess.TimeoutExpired, OSError, json.JSONDecodeError, IndexError, AttributeError):
        return None


def _f(v: Any) -> Optional[float]:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _i(v: Any) -> Optional[int]:
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _fps(r: Any) -> Optional[float]:
    try:
        num, den = str(r).split("/")
        return float(num) / float(den) if float(den) else None
    except (ValueError, ZeroDivisionError, AttributeError):
        return None


def _bps_tag(tags: Any) -> Any:
    """The stream's bits-per-second tag: ``BPS``, or ``BPS-eng`` (the name older mkvmerge writes), in any letter case."""
    if not isinstance(tags, dict):
        return None
    for key, value in tags.items():
        if str(key).upper() == "BPS" and value:
            return value
    for key, value in tags.items():
        if str(key).upper().startswith("BPS-") and value:
            return value
    return None


def _kbps(v: Any) -> int:
    try:
        return int(int(v) / 1000)
    except (TypeError, ValueError):
        return 0


def _audio_kbps(codec: str, tag: Any, header: Any) -> int:
    """The tag's rate, else the header's. Dolby Digital (Plus) states its exact rate in the sound itself, so a tag more
    than three times that is a wrong label from another file."""
    stated, own = _kbps(tag), _kbps(header)
    return own if not stated or (codec in ("ac3", "eac3") and 0 < own * 3 < stated) else stated


# ==================== SAFETY ====================

def _ensure_frame_count(probe: Dict[str, Any], stream: Dict[str, Any]) -> Optional[int]:
    """Frame count of a video stream: the container's, else measured by counting packets."""
    n = stream.get("nb_frames")
    if n:
        stream.setdefault("nb_frames_source", "container")
        return n
    path = probe.get("path")
    if path and stream.get("index") is not None:
        n = count_video_packets(path, stream["index"])
        if n:
            stream["nb_frames"] = n
            stream["nb_frames_source"] = "measured"
            return n
    return None


def _start_tolerance_s(video: Dict[str, Any]) -> float:
    """One frame duration: sync errors below this are invisible."""
    fps = video.get("fps")
    return 1.0 / fps if fps else 0.05


def compute_input_offset(v_probe: Dict[str, Any], a_probe: Dict[str, Any]
                         ) -> Tuple[Optional[float], str]:
    """
    The -itsoffset (seconds) audio file B needs so its audio lines up with file A's video.

    ffmpeg shifts every input by minus its container start_time, so each input's streams
    land relative to that input's own start. B's audio is in sync with B's video; to keep
    that against A's video, B's input needs
        (A.video.start - A.container.start) - (B.video.start - B.container.start).
    Returns (None, reason) when the start times are not all known - the caller must then
    refuse rather than assume zero.
    """
    va = (v_probe.get("video") or [{}])[0]
    vb = (a_probe.get("video") or [{}])[0]
    vals = (v_probe.get("start_time"), va.get("start_time"),
            a_probe.get("start_time"), vb.get("start_time"))
    if any(x is None for x in vals):
        return None, "stream start times unavailable - cannot verify audio/video offset"
    a_fmt, a_vid, b_fmt, b_vid = vals
    return (a_vid - a_fmt) - (b_vid - b_fmt), ""


def compute_retime_factor(video_probe: Dict[str, Any], audio_probe: Dict[str, Any]) -> Optional[float]:
    """Factor to multiply the VIDEO file's timestamps by so it plays at the AUDIO file's speed, or None.

    Applies only when both files hold the same number of frames and the duration ratio equals the frame-rate
    ratio (a constant speed change: 24.000 vs 23.976 fps, 25 vs 24). Different cuts fail the frame-count test, so
    they are never "fixed" by stretching. None when no retiming is needed or possible.
    """
    da, db = video_probe.get("duration"), audio_probe.get("duration")
    va = (video_probe.get("video") or [{}])[0]
    vb = (audio_probe.get("video") or [{}])[0]
    fa, fb = va.get("fps"), vb.get("fps")
    if not (da and db and fa and fb):
        return None
    if abs(da - db) <= DURATION_TOLERANCE_S and abs(fa - fb) <= FPS_TOLERANCE:
        return None                                   # same speed already
    na, nb = _ensure_frame_count(video_probe, va), _ensure_frame_count(audio_probe, vb)
    if not na or not nb or na != nb:
        return None
    ratio = db / da                                   # how much longer the audio file plays
    if ratio > RETIME_MAX_RATIO or ratio < 1.0 / RETIME_MAX_RATIO:
        return None
    if abs(ratio / (fa / fb) - 1.0) > RETIME_TOLERANCE:
        return None                                   # durations do not follow the frame rates: not a pure speed change
    # the exact speed ratio is the frame-rate ratio (exact fractions: 24 / (24000/1001) = 1.001); the measured duration
    # ratio only had to agree with it
    return fa / fb


def check_remux_compatibility(probe_a: Dict[str, Any], probe_b: Dict[str, Any]
                              ) -> Tuple[bool, List[str]]:
    """
    Decide whether audio from one file may be muxed against video from another.

    This is the check that stops the tool from producing a confidently desynced file.
    Anything that cannot be established (duration, frame rate, frame count, start
    offsets) fails the check: compatibility is never assumed.
    """
    reasons: List[str] = []
    ok = True
    factor = compute_retime_factor(probe_a, probe_b)

    da, db = probe_a.get("duration"), probe_b.get("duration")
    if da is None or db is None:
        ok = False
        reasons.append("could not read duration from one of the files")
    else:
        delta = abs(da - db)
        if delta > DURATION_TOLERANCE_S and factor:
            reasons.append(
                f"durations differ by {delta:.3f}s ({da:.3f} vs {db:.3f}) because the two files run at different "
                "speeds; both hold the same frames, so the video is retimed to match")
        elif delta > DURATION_TOLERANCE_S:
            ok = False
            reasons.append(
                f"durations differ by {delta:.3f}s ({da:.3f} vs {db:.3f}) - "
                "these are different cuts/masters, audio would drift out of sync"
            )
        else:
            reasons.append(f"durations match to {delta:.3f}s")

    va = (probe_a.get("video") or [{}])[0]
    vb = (probe_b.get("video") or [{}])[0]
    fa, fb = va.get("fps"), vb.get("fps")
    if fa and fb:
        if abs(fa - fb) > FPS_TOLERANCE and factor:
            reasons.append(
                f"frame rates differ ({fa:.5f} vs {fb:.5f}) but both files hold the same frames: the video's "
                f"timestamps are multiplied by {factor:.6f} (-itsscale), a lossless change, so it plays at the "
                "audio source's speed")
        elif abs(fa - fb) > FPS_TOLERANCE:
            ok = False
            reasons.append(f"frame rates differ ({fa:.5f} vs {fb:.5f}) - sync would drift")
        else:
            reasons.append(f"frame rates match ({fa:.5f} fps)")
    else:
        ok = False
        reasons.append("frame rate unavailable for one file - cannot verify compatibility")

    # Frame counts: use the container's, else count packets. MKV usually stores none, and
    # skipping the check there is exactly when a re-cut with dropped frames slips through.
    na, nb = _ensure_frame_count(probe_a, va), _ensure_frame_count(probe_b, vb)
    if na is None or nb is None:
        ok = False
        if na is None and nb is None:
            missing = "both files"
        else:
            missing = Path(str(probe_a.get("path", "first file") if na is None
                               else probe_b.get("path", "second file"))).name
        reasons.append(
            f"frame count unavailable for {missing} (not stored in the container and "
            "counting packets failed or timed out) - cannot verify, refusing to assume a match")
    elif na != nb:
        ok = False
        reasons.append(f"frame counts differ ({na} vs {nb})")
    else:
        src = "/".join(sorted({va.get("nb_frames_source", "container"),
                               vb.get("nb_frames_source", "container")}))
        reasons.append(f"frame counts match ({na}, {src})")

    # Start offsets (audio from B against video from A).
    offset, why = compute_input_offset(probe_a, probe_b)
    if offset is None:
        ok = False
        reasons.append(why)
    else:
        tol = _start_tolerance_s(va)
        if abs(offset) <= tol:
            reasons.append(f"stream start offsets agree within one frame ({offset * 1000:+.1f} ms)")
        elif abs(offset) <= MAX_ITSOFFSET_S:
            reasons.append(
                f"stream start offsets differ by {offset:+.3f}s; the plan compensates with "
                f"-itsoffset {offset:.3f} on the audio source")
        else:
            ok = False
            reasons.append(
                f"stream start offsets differ by {offset:+.3f}s (more than {MAX_ITSOFFSET_S:.0f}s) - "
                "different edits, refusing to guess an offset")

    return ok, reasons


# ==================== PLANNING ====================

def _audio_reason(pick: Dict[str, Any]) -> str:
    """Why this audio track was chosen (not its defects, which used to be shown as the reason)."""
    why = pick.get("why_selected") or "highest measured audio score"
    defects = pick.get("reasons") or []
    if defects:
        why += " - measured: " + "; ".join(defects)
    return why


def build_remux_plan(
    files: List[str],
    video_winner_index: int,
    audio_best_per_language: Optional[Dict[str, Dict[str, Any]]] = None,
    output_path: Optional[str] = None,
    preferred_languages: Optional[List[str]] = None,
    include_subtitles: bool = True,
    labels: Optional[List[str]] = None,
) -> RemuxPlan:
    """
    Build the best-of-breed plan.

    files                    paths being compared
    video_winner_index       0-based index of the file with the better video
    audio_best_per_language  from audio_analyzer.compare_audio().best_track_per_language
    preferred_languages      languages to carry, best first (default ['eng'])
    """
    plan = RemuxPlan()
    langs = preferred_languages or ["eng"]
    labels = labels or [f"#{i+1}" for i in range(len(files))]
    probes = {p: probe_file(p) for p in files}

    if not (0 <= video_winner_index < len(files)):
        plan.safety_reasons.append("invalid video winner index")
        return plan

    v_path = files[video_winner_index]
    v_probe = probes[v_path]
    if not v_probe:
        plan.safety_reasons.append(
            f"could not probe {Path(v_path).name} (ffprobe missing or file unreadable)")
        return plan
    if not v_probe.get("video"):
        plan.safety_reasons.append(f"no usable video stream found in {Path(v_path).name}")
        return plan

    v_stream = v_probe["video"][0]
    plan.video = StreamPick(
        file_path=v_path, file_label=labels[video_winner_index],
        stream_index=v_stream["index"], stream_type="video", codec=v_stream["codec"],
        description=f"{v_stream.get('width')}x{v_stream.get('height')} "
                    f"{v_stream['codec']} {v_stream.get('bitrate_kbps', 0)} kb/s",
        reason=f"won the video comparison ({labels[video_winner_index]})",
    )

    if v_probe.get("attachments"):
        plan.warnings.append(
            f"{Path(v_path).name} embeds {len(v_probe['attachments'])} cover-art/attached-picture "
            "stream(s); the plan selects the video stream explicitly so they are not copied as "
            "a second video track (that defect can silently break audio playback)"
        )

    # ---- audio: best track per requested language, from whichever file holds it ----
    audio_best_per_language = audio_best_per_language or {}
    for lang in langs:
        pick = audio_best_per_language.get(lang)
        if pick:
            a_path = pick["file"]
            idx = files.index(a_path) if a_path in files else video_winner_index
            plan.audio.append(StreamPick(
                file_path=a_path, file_label=labels[idx],
                stream_index=int(pick["stream_index"]), stream_type="audio",
                codec=str(pick.get("codec", "")), language=lang,
                description=f"{pick.get('codec','')} {pick.get('channels','?')}ch",
                reason=_audio_reason(pick),
                score=_f(pick.get("score")),
            ))
        else:
            # Fall back to the winner's own track in that language.
            cand = [a for a in v_probe.get("audio", []) if a["language"] == lang]
            if cand:
                a = max(cand, key=lambda x: (x.get("channels", 0), x.get("bitrate_kbps", 0)))
                plan.audio.append(StreamPick(
                    file_path=v_path, file_label=labels[video_winner_index],
                    stream_index=a["index"], stream_type="audio", codec=a["codec"],
                    language=lang, description=f"{a['codec']} {a.get('channels')}ch",
                    reason="no cross-file audio analysis available; used the video winner's track",
                ))

    if not plan.audio:
        any_audio = v_probe.get("audio") or []
        if any_audio:
            a = any_audio[0]
            plan.audio.append(StreamPick(
                file_path=v_path, file_label=labels[video_winner_index],
                stream_index=a["index"], stream_type="audio", codec=a["codec"],
                language=a["language"], description=f"{a['codec']} {a.get('channels')}ch",
                reason="fallback: first available audio track",
            ))
            plan.warnings.append("no track matched the preferred languages; using the first audio track")
        else:
            plan.safety_reasons.append("no audio stream found in any source")
            return plan

    # ---- subtitles: prefer the video winner's, in the requested languages ----
    if include_subtitles:
        for s in v_probe.get("subtitle", []):
            if not langs or s["language"] in langs or not s["language"]:
                plan.subtitles.append(StreamPick(
                    file_path=v_path, file_label=labels[video_winner_index],
                    stream_index=s["index"], stream_type="subtitle", codec=s["codec"],
                    language=s["language"],
                    description=f"{s['codec']} {s['language'] or 'und'}"
                                + (f" ({s['title']})" if s["title"] else ""),
                    reason="carried from the video source",
                ))

    # ---- safety: only needed when audio comes from a different file than video ----
    cross_file = {a.file_path for a in plan.audio} - {v_path}
    if cross_file:
        all_ok = True
        for other in sorted(cross_file):
            other_probe = probes.get(other) or probe_file(other)
            ok, reasons = check_remux_compatibility(v_probe, other_probe)
            plan.safety_reasons.extend(
                f"[{Path(v_path).name} vs {Path(other).name}] {r}" for r in reasons)
            factor = compute_retime_factor(v_probe, other_probe) if ok else None
            if factor:
                if plan.video_time_scale not in (1.0, factor):
                    ok = False
                    plan.safety_reasons.append(
                        "the audio sources run at different speeds from each other - one retimed video cannot match both")
                else:
                    plan.video_time_scale = factor
                    plan.retime_note = (
                        f"the video from {Path(v_path).name} is retimed by x{factor:.6f} (ffmpeg -itsscale: a lossless "
                        f"timestamp change, no re-encode) so it plays at the speed of the audio from {Path(other).name}; "
                        "chapters are not carried over because their times belong to the other speed")
            if ok:
                # Carry the start offset into the command (only if beyond one frame).
                offset, _ = compute_input_offset(v_probe, other_probe)
                tol = _start_tolerance_s(v_probe["video"][0])
                have = {x["index"] for x in other_probe.get("audio", [])}
                for a in plan.audio:
                    if a.file_path != other:
                        continue
                    if a.stream_index not in have:
                        ok = False
                        plan.safety_reasons.append(
                            f"[{Path(other).name}] audio stream {a.stream_index} not found - "
                            "cannot verify its start time")
                    elif offset is not None and abs(offset) > tol:
                        a.itsoffset_s = round(offset, 3)
            all_ok = all_ok and ok
        plan.safe = all_ok
        if not all_ok:
            plan.warnings.append(
                "sources are NOT frame-compatible - do not use the cross-file remux; "
                "keep the winning file's own audio instead"
            )
    else:
        plan.safe = True
        plan.needed = False
        plan.skip_reason = (
            "the best video and the best audio are both in "
            f"{labels[video_winner_index]} - no remux needed, just keep that file"
        )
        plan.safety_reasons.append("single-source output; no cross-file sync risk")

    # ---- output path ----
    if output_path:
        plan.output_path = output_path
    else:
        stem = Path(v_path).stem
        for junk in (".REMUX", ".remux"):
            stem = stem.replace(junk, "")
        plan.output_path = str(Path(v_path).with_name(f"{stem}.BESTOF.mkv"))

    _emit_commands(plan, probes)
    _explain(plan, labels, files)
    return plan


def _fps_arg(fps: Optional[float]) -> Optional[str]:
    """mkvmerge frame-rate argument: the exact NTSC fraction when it is one, else a decimal."""
    if not fps:
        return None
    for num in (24000, 30000, 48000, 60000, 120000):
        if abs(fps - num / 1001.0) < 1e-3:
            return f"{num}/1001p"
    return f"{fps:.5f}p"


def _emit_commands(plan: RemuxPlan, probes: Dict[str, Dict[str, Any]]) -> None:
    """
    Render the ffmpeg / mkvmerge commands for the plan.

    The argv lists (ffmpeg_argv, ...) are what code should execute: no shell is involved,
    so no path can be mangled. The *_command strings exist only to be read and pasted, and
    are rendered with correct quoting for PowerShell (default) and cmd.exe.
    """
    if not plan.video:
        return

    # One -i per (file, itsoffset): audio taken from a file that needs a start-offset
    # correction cannot share an input with the same file's unshifted streams.
    inputs: List[Tuple[str, float]] = []
    index_of: Dict[Tuple[str, int], int] = {}
    scale = plan.video_time_scale if plan.video_time_scale and plan.video_time_scale != 1.0 else None

    def input_for(pick: StreamPick) -> int:
        key = (pick.file_path, int(round(pick.itsoffset_s * 1000)))
        if key not in index_of:
            index_of[key] = len(inputs)
            inputs.append((pick.file_path, pick.itsoffset_s))
        return index_of[key]

    ffmpeg_exe = find_ffmpeg() or "ffmpeg"
    argv: List[str] = [ffmpeg_exe]
    maps: List[str] = []
    # Select the exact video stream - never bare '-map 0:v', which would also pull in
    # attached_pic cover art as a second real video track.
    maps += ["-map", f"{input_for(plan.video)}:{plan.video.stream_index}"]
    for a in plan.audio:
        maps += ["-map", f"{input_for(a)}:{a.stream_index}"]
    for s_ in plan.subtitles:
        maps += ["-map", f"{input_for(s_)}:{s_.stream_index}"]

    for path, offset in inputs:
        if scale and path == plan.video.file_path:
            # every stream of this input (video, subtitles, any audio taken from it) is retimed together
            argv += ["-itsscale", f"{scale:.9f}"]
        if offset:
            argv += ["-itsoffset", f"{offset:.3f}"]
        argv += ["-i", path]
    argv += maps
    argv += ["-c", "copy"]
    # MP4 text subtitles (mov_text / tx3g) cannot be stream-copied into Matroska: ffmpeg refuses the whole command.
    # They are converted to SRT, a text-only change that keeps every line and timing.
    for i, s_ in enumerate(plan.subtitles):
        if str(s_.codec).lower() in ("mov_text", "tx3g"):
            argv += [f"-c:s:{i}", "srt"]
    # Make the intended tracks the defaults so players do not pick a dub.
    argv += ["-disposition:v:0", "default", "-disposition:a:0", "default"]
    for i, a in enumerate(plan.audio):
        if a.language:
            argv += [f"-metadata:s:a:{i}", f"language={a.language}"]
    argv += ["-map_chapters", "-1" if scale else str(input_for(plan.video)), plan.output_path]
    plan.ffmpeg_argv = argv

    # mkvmerge equivalent; it handles Matroska track flags and delays more faithfully.
    mk: List[str] = ["mkvmerge", "-o", plan.output_path, "--video-tracks", str(plan.video.stream_index),
                     "--no-audio"]
    if plan.subtitles:
        # Subtitles come from the video source.
        mk += ["--subtitle-tracks", ",".join(str(x.stream_index) for x in plan.subtitles)]
    else:
        mk += ["--no-subtitles"]
    if scale and plan.video.file_path:
        target = _fps_arg((probes.get(plan.audio[0].file_path, {}).get("video") or [{}])[0].get("fps")) if plan.audio else None
        if target:
            mk += ["--default-duration", f"{plan.video.stream_index}:{target}"]
    mk += [plan.video.file_path]
    for a in plan.audio:
        mk += ["--audio-tracks", str(a.stream_index), "--no-video", "--no-subtitles"]
        if a.itsoffset_s:
            mk += ["--sync", f"{a.stream_index}:{int(round(a.itsoffset_s * 1000))}"]
        mk += [a.file_path]
    plan.mkvmerge_argv = mk

    plan.verify_argv = [
        _ffprobe_exe() or "ffprobe", "-v", "error", "-show_entries",
        "stream=index,codec_name,codec_type,channels:stream_tags=language",
        "-of", "default=noprint_wrappers=1", plan.output_path,
    ]

    # Display forms use bare tool names (they are meant to be run from a shell where the
    # tools are on PATH); the argv above uses the resolved executables.
    show_ffmpeg = ["ffmpeg"] + argv[1:]
    show_verify = ["ffprobe"] + plan.verify_argv[1:]
    plan.ffmpeg_command = to_powershell(show_ffmpeg)
    plan.mkvmerge_command = to_powershell(mk)
    plan.verify_command = to_powershell(show_verify)
    plan.ffmpeg_command_cmd = to_cmd(show_ffmpeg)
    plan.verify_command_cmd = to_cmd(show_verify)
    plan.command_note = (
        "Commands are shown in PowerShell syntax; for cmd.exe use the cmd.exe form.")

    if any(("%" in str(x)) for x in argv):
        plan.warnings.append(
            "a path contains '%': cmd.exe may expand %NAME% sequences inside it - "
            "use the PowerShell command (or this tool's own execution) instead")


# ---------------------------------------------------------------- shell quoting

_PS_SAFE = re.compile(r"[A-Za-z0-9_.+:=\\/-]+")
# PowerShell treats these typographic quotes as single quotes too, so they must be doubled.
_PS_QUOTES = "'\u2018\u2019\u201a\u201b"


def _ps_quote(arg: str) -> str:
    """Quote one argument for PowerShell: bare if plainly safe, else single-quoted."""
    s = str(arg)
    if s and _PS_SAFE.fullmatch(s):
        return s
    out = "".join(ch + ch if ch in _PS_QUOTES else ch for ch in s)
    return "'" + out + "'"


def to_powershell(argv: List[str]) -> str:
    """argv -> a PowerShell command line (single-quoted where needed)."""
    return " ".join(_ps_quote(a) for a in argv)


_CMD_SAFE = re.compile(r"[A-Za-z0-9_.+:=\\/-]+")


def _cmd_quote(arg: str) -> str:
    """
    Quote one argument for cmd.exe + the MS C runtime parser (what ffmpeg uses).

    Anything but plainly safe characters is wrapped in double quotes, which also neutralises
    & ^ | < > ( ) , ; ! inside the quotes. Embedded quotes and backslashes before them
    follow the CommandLineToArgvW rules (the same ones subprocess.list2cmdline uses).
    """
    s = str(arg)
    if s and _CMD_SAFE.fullmatch(s):
        return s
    out: List[str] = []
    backslashes = 0
    for ch in s:
        if ch == "\\":
            backslashes += 1
        elif ch == '"':
            out.append("\\" * (backslashes * 2 + 1) + '"')
            backslashes = 0
        else:
            out.append("\\" * backslashes + ch)
            backslashes = 0
    out.append("\\" * (backslashes * 2))        # trailing backslashes precede the closing quote
    return '"' + "".join(out) + '"'


def to_cmd(argv: List[str]) -> str:
    """argv -> a cmd.exe command line. (A literal % cannot be made safe in interactive cmd.)"""
    return " ".join(_cmd_quote(a) for a in argv)


def execute_remux_plan(plan: RemuxPlan, timeout: Optional[float] = None
                       ) -> "subprocess.CompletedProcess[str]":
    """
    Run a SAFE plan with subprocess and no shell. Refuses unsafe/unneeded plans and will
    not overwrite an existing output file.
    """
    if not plan.needed or not plan.safe or not plan.ffmpeg_argv:
        raise ValueError("plan is not a safe, needed cross-file remux; refusing to execute")
    if os.path.exists(plan.output_path):
        raise FileExistsError(f"output already exists: {plan.output_path}")
    return run_bounded(plan.ffmpeg_argv, capture_output=True, text=True, errors="replace",
                          timeout=timeout, creationflags=_NO_WINDOW)


def _explain(plan: RemuxPlan, labels: List[str], files: List[str]) -> None:
    """Human-readable rationale, so the command is never a black box."""
    e = plan.explanation
    if not plan.needed:
        e.append(plan.skip_reason)
        return
    if plan.video:
        e.append(f"VIDEO from {plan.video.file_label}: {plan.video.description} - {plan.video.reason}")
    for a in plan.audio:
        e.append(f"AUDIO ({a.language or 'und'}) from {a.file_label}: {a.description} - {a.reason}"
                 + (f" [start offset {a.itsoffset_s:+.3f}s applied via -itsoffset]"
                    if a.itsoffset_s else ""))
    if plan.subtitles:
        converted = sum(1 for x in plan.subtitles if str(x.codec).lower() in ("mov_text", "tx3g"))
        e.append(f"SUBTITLES: {len(plan.subtitles)} track(s) from {plan.subtitles[0].file_label}"
                 + (f" ({converted} MP4 text track(s) converted to SRT: Matroska cannot hold mov_text)" if converted else ""))
    if plan.safe:
        e.append("Sources verified frame-compatible, so this is a lossless stream copy "
                 "with no re-encode and no sync risk.")
        if plan.retime_note:
            e.append("RETIMED: " + plan.retime_note)
    else:
        e.append("NOT SAFE: see warnings. Do not run the cross-file command.")


# ==================== TOP-LEVEL CONVENIENCE ====================

def plan_best_of_breed(
    files: List[str],
    video_winner_index: int,
    preferred_languages: Optional[List[str]] = None,
    output_path: Optional[str] = None,
    labels: Optional[List[str]] = None,
    run_audio_analysis: bool = True,
) -> RemuxPlan:
    """
    One call: measure the audio, then plan the best-of-breed remux.

    video_winner_index comes from the video comparison; audio is decided here by
    measurement rather than by codec name.
    """
    audio_best: Dict[str, Dict[str, Any]] = {}
    audio_summary: Dict[str, Any] = {}
    if run_audio_analysis:
        try:
            import audio_analyzer
            durations = [probe_file(f).get("duration") for f in files]
            prefer = files[video_winner_index] if 0 <= video_winner_index < len(files) else None
            cmp_result = audio_analyzer.compare_audio(
                files, durations=durations, preferred_languages=preferred_languages,
                prefer_file=prefer)
            audio_best = cmp_result.best_track_per_language
            audio_summary = audio_analyzer.summarize_audio_comparison(
                cmp_result, files, labels=labels, preferred_languages=preferred_languages)
        except Exception as exc:                    # analysis is best-effort
            logger.warning("audio analysis unavailable, falling back to metadata: %s", exc)

    plan = build_remux_plan(
        files=files, video_winner_index=video_winner_index,
        audio_best_per_language=audio_best, output_path=output_path,
        preferred_languages=preferred_languages, labels=labels,
    )
    plan.audio_comparison = audio_summary
    return plan


def format_plan_report(plan: RemuxPlan) -> str:
    """Render the plan as text for the console/report."""
    L: List[str] = []
    L.append("=" * 70)
    L.append("BEST-OF-BREED REMUX PLAN")
    L.append("=" * 70)
    if not plan.needed:
        L.append(f"\nNo remux needed: {plan.skip_reason}\n")
        return "\n".join(L)

    L.append("")
    for line in plan.explanation:
        L.append(f"  {line}")

    L.append("")
    L.append(f"  Status: {'SAFE - verified frame-compatible' if plan.safe else 'UNSAFE - do not run'}")
    if plan.safety_reasons:
        L.append("  Compatibility checks:")
        for r in plan.safety_reasons:
            L.append(f"    - {r}")
    if plan.warnings:
        L.append("  Warnings:")
        for w in plan.warnings:
            L.append(f"    ! {w}")

    if plan.safe:
        L.append("")
        L.append("  Command (lossless stream copy) - PowerShell:")
        L.append(f"    {plan.ffmpeg_command}")
        if plan.ffmpeg_command_cmd and plan.ffmpeg_command_cmd != plan.ffmpeg_command:
            L.append("")
            L.append("  Same command for cmd.exe:")
            L.append(f"    {plan.ffmpeg_command_cmd}")
        if plan.command_note:
            L.append(f"  ({plan.command_note})")
        L.append("")
        L.append("  Verify afterwards:")
        L.append(f"    {plan.verify_command}")
    L.append("=" * 70)
    return "\n".join(L)
