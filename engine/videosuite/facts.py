"""Build a media record from probe data. Pure functions first; the only I/O is in the ``detect_*``/``dv_tier*``/``build_record`` functions.

Dolby Vision is read in two tiers: tier 1 (default) reads the stream's signalling with one 20-second ffprobe call
(profile, base-layer compatibility, enhancement-layer flag; FEL/MEL stay ``unknown``); tier 2 (``deep_dv``) also
extracts the RPU (minutes for a big remux) and adds FEL/MEL, scene data and the HDR light levels.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from videosuite.record import FACTS_VERSION, new_record

log = logging.getLogger(__name__)

__all__ = ["FACTS_VERSION", "build_record", "dv_from_signaling", "ffprobe_version", "detect_hdr10plus", "parse_claims",
           "parse_frame_side_data", "record_from_probe"]

_CONTAINER_TOKENS = (("matroska", "matroska"), ("webm", "matroska"), ("mp4", "mp4"), ("mov", "mp4"),
                     ("mpegts", "mpegts"), ("mpeg", "mpeg"), ("avi", "avi"))
_VIDEO_CODECS = {"hevc": "hevc", "h265": "hevc", "h264": "h264", "avc": "h264", "av1": "av1",
                 "vp9": "vp9", "vp8": "vp8", "mpeg4": "mpeg4"}
_LOSSLESS = ("truehd", "flac", "alac")
_BASE_LAYER = {"hdr10": "hdr10", "sdr": "sdr", "hlg": "hlg"}
# the engine's release classes (axis_scoring.classify_release_name) in the spec's vocabulary
_SOURCE_CLASS_SPEC = {"remux": "remux", "web-dl": "webdl", "webrip": "webrip", "encode": "encode", "bluray": "encode",
                      "dvdrip": "encode", "hdtv": "unknown", "cam": "unknown", "unknown": "unknown"}
_DV_BASE_BY_COMPAT_ID = {1: "HDR10", 2: "SDR", 4: "HLG", 6: "HDR10"}
_DV_8_LABEL = {1: "8.1", 2: "8.2", 4: "8.4"}
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0

_RE_DV = re.compile(r"(?<![a-z0-9])(dv|dovi|dolby[ ._-]?vision)(?![a-z0-9])", re.I)
_RE_HDR10P = re.compile(r"hdr10(\+|plus)", re.I)
_RE_ATMOS = re.compile(r"(?<![a-z0-9])atmos(?![a-z0-9])", re.I)
_RE_RES_PX = re.compile(r"(?<![a-z0-9])(\d{3,4})p(?![a-z0-9])", re.I)          # an explicit pixel height: 2160p, 1080p, 720p, 480p
_RE_RES_WEAK = re.compile(r"(?<![a-z0-9])(4k|uhd)(?![a-z0-9])", re.I)          # marketing words: "4K Restoration 1080p" is a 1080p file
_RE_NV_DEPTH = re.compile(r"^p[024](10|12|16)(?:le|be)?$")                      # p010le, p012le, p210le ...
_RE_PLANAR_DEPTH = re.compile(r"(\d{1,2})(?:le|be)$")                           # yuv420p10le, gray12le, yuv420p9le


def normalise_container(format_name: str) -> str:
    """The container as the profiles name it (``matroska``, ``mp4``, ``mpegts``...) from ffprobe's ``format_name`` list."""
    parts = [p.strip() for p in (format_name or "").lower().split(",") if p.strip()]
    for token, out in _CONTAINER_TOKENS:
        if token in parts:
            return out
    return parts[0] if parts else "unknown"


def normalise_video_codec(name: Optional[str]) -> str:
    """ffprobe's codec name as the profiles name it (``hevc``, ``h264``, ``av1``...)."""
    n = (name or "").lower()
    return _VIDEO_CODECS.get(n, n or "unknown")


def bit_depth(entry: Dict[str, Any]) -> int:
    """Bits per component: the probe's ``bit_depth`` when usable, else from ``pix_fmt``; 8 when nothing says otherwise."""
    try:
        explicit = int(entry.get("bit_depth") or 0)
    except (TypeError, ValueError):
        explicit = 0
    if explicit:
        return explicit
    pix = str(entry.get("pix_fmt") or "").lower()
    m = _RE_NV_DEPTH.match(pix)
    if m:
        return int(m.group(1))
    m = _RE_PLANAR_DEPTH.search(pix)
    if m and 9 <= int(m.group(1)) <= 16:
        return int(m.group(1))
    return 8


def object_audio(codec: str, profile: str) -> str:
    """'atmos' / 'dtsx' / 'none' / 'unknown' (TrueHD and E-AC-3 without a profile string may still carry Atmos)."""
    c, p = (codec or "").lower(), (profile or "").lower()
    if "atmos" in p or (c == "eac3" and "joc" in p):
        return "atmos"
    if "dts:x" in p or "dts-x" in p or "dtsx" in p:
        return "dtsx"
    if c in ("truehd", "eac3") and not p:
        return "unknown"
    return "none"


def is_lossless(codec: str, profile: str) -> bool:
    """True for TrueHD, FLAC, ALAC, PCM and DTS-HD MA."""
    c, p = (codec or "").lower(), (profile or "").lower()
    return c in _LOSSLESS or c.startswith("pcm") or "dts-hd ma" in p


def parse_claims(filename: str) -> Dict[str, Any]:
    """What the release name CLAIMS. Never used as a fact (see verification.py).

    ``source_class`` is the engine's raw class (``remux``, ``web-dl``, ``webrip``, ``hdtv``, ``cam``, ``encode``,
    ``bluray``, ``dvdrip``, ``unknown``); ``source_class_spec`` maps it to ``remux|webdl|webrip|encode|unknown``.
    ``claimed_resolution`` prefers an explicit ``NNNp`` token; ``uhd``/``4k`` alone claim 2160p WEAKLY
    (``claimed_resolution_weak``), which verification never turns into a veto.
    """
    name = os.path.basename(filename or "")
    try:
        from axis_scoring import classify_release_name
        source_class = classify_release_name(name)
    except ImportError as exc:
        log.debug("axis_scoring is not importable (%s); the source class is unknown", exc)
        source_class = "unknown"
    hdr = []
    if _RE_DV.search(name):
        hdr.append("dolby_vision")
    if _RE_HDR10P.search(name):
        hdr.append("hdr10plus")
    px, weak_word = _RE_RES_PX.search(name), _RE_RES_WEAK.search(name)
    resolution, weak = None, False
    if px:
        resolution = f"{int(px.group(1))}p"
    elif weak_word:
        resolution, weak = "2160p", True
    return {"release_name": name, "source_class": source_class, "source_class_spec": _SOURCE_CLASS_SPEC.get(source_class, "unknown"),
            "claimed_hdr": hdr, "claimed_audio": ["atmos"] if _RE_ATMOS.search(name) else [],
            "claimed_resolution": resolution, "claimed_resolution_weak": weak}


PARTIAL_CAVEATS = {"head": "only the start of the file was downloaded and probed",
                   "head_tail": "only the start and the end of the file were downloaded and probed"}
_PARTIAL_FIXED_CAVEATS = ("duration and bitrate come from the container header and are not verified",
                          "HDR10+ and Dolby Vision were read from the first frames only")
# Transfer characteristics that mean standard dynamic range. "unknown"/"unspecified"/"" are NOT here: a transfer that was not
# actually read never makes a partial file SDR.
SDR_TRANSFERS = frozenset(("bt709", "smpte170m", "bt470m", "bt470bg", "smpte240m", "linear", "iec61966-2-1", "iec61966-2-4",
                           "bt1361e", "bt2020-10", "bt2020-12", "gamma22", "gamma28"))
_TS_HEAD_CAVEAT = "the duration of a transport stream is estimated from the downloaded bytes, so the bitrate is unknown"


def rate_fits_file(kbps: Any, overall: Any) -> bool:
    """False when a stated picture rate is clearly above the rate of the whole file: a wrong label, left over from another
    file. The 20 percent are for a container that is longer than its picture. An unknown total, or one too small
    to hold any picture (under 50 kb/s), proves nothing."""
    numbers = all(isinstance(x, (int, float)) and not isinstance(x, bool) and x > 0 for x in (kbps, overall))
    return not numbers or overall < 50 or kbps <= overall * 1.2


def video_rate_from_total(overall: Optional[float], audio: Any, audio_list_complete: bool = True) -> tuple:
    """The video rate of a file whose video stream states none: ``(kbps, source)``.

    The container total is never the video rate. When every audio track has a known rate and they sum to less than the total,
    the video rate is the total minus the audio, marked ``container_minus_audio`` (an estimate). Otherwise it is unknown
    (``None``, ``unknown``): a total that still holds an unknown audio rate would be a wrong video rate.
    """
    if not isinstance(overall, (int, float)) or isinstance(overall, bool) or overall <= 0:
        return None, "unknown"
    if not audio and not audio_list_complete:      # a head that shows no audio may simply not list it: never call the total "picture"
        return None, "unknown"
    rates = [(a or {}).get("bitrate_kbps") for a in audio or []]
    if any(not isinstance(r, (int, float)) or isinstance(r, bool) or r <= 0 for r in rates):
        return None, "unknown"
    rest = overall - sum(rates)
    if rest <= 0:
        return None, "unknown"
    return round(rest), "container_minus_audio"


def mark_partial(rec: Dict[str, Any], *, probed_bytes: int, real_size: int, real_name: str, coverage: str) -> Dict[str, Any]:
    """Turn the record of a partial download (a head, or a head and tail, of a larger file) into a record of the whole file.

    The size and the release name are the real ones, the bitrate is derived from the real size, and ``source`` says what was
    probed and what is therefore not verified. A complete file's record never has a ``partial`` key. A probe that failed
    stays ``failed`` (it is not turned into ``head``). The head of a transport stream has no container header with a
    duration (ffprobe estimates it from the bytes it has), so its bitrate is unknown. Returns ``rec`` (changed in place).
    """
    source = rec["source"]
    if source.get("probe_coverage") != "failed":
        source["probe_coverage"] = coverage
    caveats = [PARTIAL_CAVEATS[coverage], *_PARTIAL_FIXED_CAVEATS]
    container = rec["container"]
    ts_head = container.get("format") == "mpegts" and coverage == "head"
    if ts_head:
        caveats[1] = _TS_HEAD_CAVEAT
    elif str(rec["video"].get("color_transfer") or "").lower() in SDR_TRANSFERS:
        del caveats[2]                                    # an SDR picture has no HDR10+ to sample; its Dolby Vision is in the header
    source.update({"partial": True, "probed_bytes": probed_bytes, "real_name": real_name, "caveats": caveats})
    container["size_bytes"] = real_size
    duration = container.get("duration_s")
    overall = None
    if not ts_head and isinstance(duration, (int, float)) and not isinstance(duration, bool) and duration > 0:
        try:
            overall = round(real_size * 8 / duration / 1000)
        except (OverflowError, ValueError):                           # a size too large for a float: no bitrate, never a crash
            overall = None
    container["overall_bitrate_kbps"] = overall
    if rec["video"].get("bitrate_source") != "stream" or not rate_fits_file(rec["video"].get("bitrate_kbps"), overall):
        # not stated (the probed total was the head's, not the whole file's), or a label that cannot be true
        rec["video"]["bitrate_kbps"], rec["video"]["bitrate_source"] = video_rate_from_total(
            overall, rec.get("audio"), container.get("format") in ("matroska", "mp4"))
    rec["claims"] = parse_claims(real_name)
    return rec


def dv_from_signaling(sig: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Tier-1 Dolby Vision facts from ffprobe's signalling, in the shape ``describe_inspection`` returns.

    ``sig`` is what ``DolbyVisionAnalyzer._probe_dv_signaling`` returns (``has_dv``, ``rpu_present``, ``profile``,
    ``level``, ``bl_compatible_id``, ``el_present``). Without an RPU extraction the enhancement layer type is unknown:
    ``profile_variant`` is None, so a profile 7 file with an enhancement layer is later treated as FEL (the worse case).
    """
    sig = sig or {}
    compat = sig.get("bl_compatible_id")
    out: Dict[str, Any] = {
        "message": "read from the container's Dolby Vision signalling (no RPU extraction)",
        "signaled_profile": sig.get("profile") or None, "signaled_level": sig.get("level") or None,
        "signaled_bl_compatible_id": compat, "rpu_present_flag": sig.get("rpu_present"), "el_present_flag": sig.get("el_present"),
    }
    if not sig.get("has_dv"):
        out.update({"status": "no_dv", "base_layer": None})
        return out
    if not sig.get("rpu_present", True):
        out.update({"status": "rpu_missing", "base_layer": None})
        return out
    profile = int(sig.get("profile") or 0)
    if profile == 8:
        label = _DV_8_LABEL.get(compat, "8")
    else:
        label = str(profile)
    out.update({"status": "ok", "profile": profile, "profile_label": label, "profile_variant": None, "level": sig.get("level") or None,
                "bl_compatible_id": compat, "base_layer": _DV_BASE_BY_COMPAT_ID.get(compat), "el_present": bool(sig.get("el_present"))})
    return out


def _fraction(value: Any) -> Optional[float]:
    """ffprobe prints rationals as '1000/10000' strings; plain numbers pass through."""
    try:
        if isinstance(value, str) and "/" in value:
            num, den = value.split("/", 1)
            return float(num) / float(den) if float(den) else None
        return float(value)
    except (TypeError, ValueError):
        return None


def parse_frame_side_data(payload: Any) -> Dict[str, Any]:
    """Read HDR10+ and the static HDR metadata from ``ffprobe -show_frames -show_entries frame=side_data_list`` JSON.

    ``status`` is ``confirmed`` when a frame carries SMPTE 2094-40 (HDR10+) data, ``not_found_in_sample`` when frames
    were read and none did, ``not_scanned`` when there were no frames to read.
    """
    frames = (payload or {}).get("frames") if isinstance(payload, dict) else None
    frames = [f for f in frames or [] if isinstance(f, dict)]
    result: Dict[str, Any] = {"status": "not_scanned", "frames": len(frames), "max_cll": None, "max_fall": None, "mastering": None}
    if not frames:
        return result
    result["status"] = "not_found_in_sample"
    for frame in frames:
        for sd in frame.get("side_data_list") or []:
            kind = str(sd.get("side_data_type", "")) if isinstance(sd, dict) else ""
            low = kind.lower()
            if "2094-40" in kind or "hdr10+" in low:
                result["status"] = "confirmed"
            elif "content light level" in low:
                result["max_cll"] = _fraction(sd.get("max_content")) or result["max_cll"]
                result["max_fall"] = _fraction(sd.get("max_average")) or result["max_fall"]
            elif "mastering display" in low:
                lo, hi = _fraction(sd.get("min_luminance")), _fraction(sd.get("max_luminance"))
                if lo is not None and hi is not None:
                    result["mastering"] = [round(lo, 4), round(hi, 1)]
    return result


def _dv_block(dv: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not dv:
        return {"status": "unknown", "profile": None, "sub_profile": None, "base_layer": None,
                "el_present": None, "el_type": "unknown"}
    variant = str(dv.get("profile_variant") or "").upper()
    el_present = dv.get("el_present")
    if variant in ("FEL", "MEL"):
        el_type = variant
    elif el_present is False:
        el_type = "none"
    else:
        el_type = "unknown"
    return {"status": dv.get("status") or "unknown", "profile": dv.get("profile"),
            "sub_profile": str(dv.get("profile_label") or "") or None,
            "base_layer": _BASE_LAYER.get(str(dv.get("base_layer") or "").lower()),
            "el_present": el_present, "el_type": el_type}


def _count(v: Any) -> Optional[int]:
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None


def _hdr10plus_sample(transfer: str, plus: Optional[Dict[str, Any]], status: str) -> Dict[str, Any]:
    """How much of the video the HDR10+ check read (additive keys; a record made before them has none: "not recorded").

    ``frames_scanned`` frames from ``slices_scanned`` places (the start only); ``stop_reason``: ``first_frames_only`` (a
    bounded sample by design), ``not_pq`` (not PQ video, so no HDR10+ to look for) or ``not_read`` (the sample failed).
    ``frames_scanned`` is None when the sample does not say how many frames it read.
    """
    if transfer != "smpte2084":
        return {"frames_scanned": 0, "slices_scanned": 0, "stop_reason": "not_pq"}
    if status == "not_scanned":
        return {"frames_scanned": 0, "slices_scanned": 0, "stop_reason": "not_read"}
    return {"frames_scanned": _count((plus or {}).get("frames")), "slices_scanned": 1, "stop_reason": "first_frames_only"}


def _dv_sample(codec: Optional[str], dv: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """How much of the video the Dolby Vision read covered (additive keys, like ``_hdr10plus_sample``).

    ``frames_scanned`` frames had their RPU read; ``stop_reason``: ``signalling_only`` (tier 1: the container signalling,
    no RPU frame), ``whole_file`` (tier 2 read the RPU of every frame), ``not_hevc`` (no Dolby Vision to look for) or
    ``not_read`` (the look failed; ``frames_scanned`` None).
    """
    if codec != "hevc":
        return {"frames_scanned": 0, "stop_reason": "not_hevc"}
    if not dv:
        return {"frames_scanned": None, "stop_reason": "not_read"}
    total = _count(dv.get("total_frames"))
    if total is not None:
        return {"frames_scanned": total, "stop_reason": "whole_file"}
    return {"frames_scanned": 0, "stop_reason": "signalling_only"}


def _wider_than_rounding(low: float, high: float, average: float) -> bool:
    """True when a frame rate range is more than timestamps rounded to a millisecond make of a constant rate.

    A constant 23.976 fps file with millisecond timestamps has frames of 41 and 42 ms, which reads as 23.81 to 24.39 fps.
    """
    step = 1000.0 / average
    return 1000.0 / low > step + 1.001 or 1000.0 / high < step - 1.001


def frame_rate_facts(sample: Optional[Dict[str, Any]], fps: Any = None, avg_fps: Any = None) -> Dict[str, Any]:
    """``{"fps_mode", "fps_min", "fps_max"}`` (additive keys; a record without them: "not recorded").

    ``sample`` is what ``detect_frame_rate`` read. MediaInfo also says "variable" for constant files (an MKV copied to MP4, a
    transport stream), so a file is variable only when the range it gives is wider than rounding explains; otherwise the
    mode is unknown. ffprobe's two rates prove nothing either way and only supply the average.
    """
    sample = sample or {}
    low, high = sample.get("min"), sample.get("max")
    mode = sample.get("mode") if sample.get("mode") in ("cfr", "vfr") else None
    average = avg_fps or fps
    if mode == "vfr" and not (low and high and average and _wider_than_rounding(low, high, average)):
        mode = None
    if mode != "vfr":
        low = high = None
    return {"fps_mode": mode, "fps_min": low, "fps_max": high}


def frame_rate_from_track(track: Any) -> Dict[str, Any]:
    """``{"mode", "min", "max"}`` of a MediaInfo video track (``frame_rate_mode`` is CFR or VFR)."""
    def number(name: str) -> Optional[float]:
        value = _fraction(getattr(track, name, None))
        return round(value, 3) if value and value > 0 else None

    mode = str(getattr(track, "frame_rate_mode", None) or "").strip().lower()
    return {"mode": {"cfr": "cfr", "constant": "cfr", "vfr": "vfr", "variable": "vfr"}.get(mode),
            "min": number("minimum_frame_rate") or number("framerate_minimum"),
            "max": number("maximum_frame_rate") or number("framerate_maximum")}


def detect_frame_rate(path: str) -> Optional[Dict[str, Any]]:
    """MediaInfo's frame rate mode of the first video track, or None when MediaInfo cannot be used."""
    try:
        from pymediainfo import MediaInfo
        for track in MediaInfo.parse(str(path)).tracks:
            if track.track_type == "Video":
                return frame_rate_from_track(track)
    except Exception as exc:
        log.debug("frame rate mode not read for %s: %s", path, exc)
    return None


def record_from_probe(path: str, probe: Dict[str, Any], dv: Optional[Dict[str, Any]] = None,
                      size_bytes: Optional[int] = None, mtime_ns: Optional[int] = None,
                      hdr10plus: Optional[Dict[str, Any]] = None, tools: Optional[Dict[str, str]] = None,
                      frame_rate: Optional[Dict[str, Any]] = None, whole_file: bool = True) -> Dict[str, Any]:
    """The media record for one file from its probe, Dolby Vision facts (``dv``), HDR10+ sample (``hdr10plus``) and
    frame rate mode (``frame_rate``, see ``detect_frame_rate``). ``whole_file=False`` is a head of a larger file: its size
    says nothing about a stated rate, ``mark_partial`` checks that against the real size."""
    probe = probe or {}
    size = size_bytes if size_bytes is not None else probe.get("size")
    rec = new_record(path, size, mtime_ns)
    rec["source"]["tools"] = dict(tools or {"ffprobe": ""})
    rec["claims"] = parse_claims(path)
    if not probe.get("video"):
        rec["source"]["probe_coverage"] = "failed"
        return rec
    duration = probe.get("duration")
    overall = round(size * 8 / duration / 1000) if size and duration and duration > 0 else None
    rec["container"].update({"format": normalise_container(probe.get("format_name", "")),
                             "duration_s": duration, "overall_bitrate_kbps": overall})
    v = probe["video"][0]
    stream_kbps = v.get("bitrate_kbps") or None
    if whole_file and not rate_fits_file(stream_kbps, overall):
        stream_kbps = None
    rec["video"].update({
        "codec": normalise_video_codec(v.get("codec")), "profile": v.get("profile") or None, "level": v.get("level"),
        "width": v.get("width"), "height": v.get("height"), "fps": v.get("fps"), "bit_depth": bit_depth(v),
        "bitrate_kbps": stream_kbps, "bitrate_source": "stream" if stream_kbps else "unknown"})
    rate = frame_rate_facts(frame_rate, v.get("fps"), v.get("avg_fps"))
    if rate["fps_mode"]:                                                                    # only when something was read
        rec["video"].update(rate)
    if (v.get("color_transfer") or "").strip():
        rec["video"]["color_transfer"] = str(v["color_transfer"]).strip().lower()          # only when ffprobe actually read one
    block = _dv_block(dv)
    plus = hdr10plus or {}
    plus_status = plus.get("status") if plus.get("status") in ("confirmed", "not_found_in_sample") else "not_scanned"
    formats = []
    if block["status"] == "ok":
        formats.append("dolby_vision")
    transfer = (v.get("color_transfer") or "").lower()
    if transfer == "smpte2084":
        formats.append("hdr10")
    elif transfer == "arib-std-b67":
        formats.append("hlg")
    if plus_status == "confirmed":
        formats.append("hdr10plus")
    dv = dv or {}
    rec["hdr"].update({"formats": formats, "dolby_vision": block,
                       "max_cll": dv.get("max_cll_nits") or plus.get("max_cll"), "max_fall": dv.get("max_fall_nits") or plus.get("max_fall"),
                       "mastering": dv.get("mastering_display_nits") or plus.get("mastering")})
    rec["hdr"]["hdr10plus"] = {"status": plus_status, "coverage": 0.0, **_hdr10plus_sample(transfer, hdr10plus, plus_status)}
    rec["hdr"]["dolby_vision"].update(_dv_sample(rec["video"]["codec"], dv))
    for a in probe.get("audio") or []:
        codec, profile = (a.get("codec") or "").lower(), a.get("profile") or ""
        rec["audio"].append({"index": a.get("index"), "lang": a.get("language") or "", "codec": codec, "profile": profile,
                             "channels": a.get("channels") or 0, "bitrate_kbps": a.get("bitrate_kbps") or None,
                             "lossless": is_lossless(codec, profile), "object_audio": object_audio(codec, profile),
                             "default": bool(a.get("default")), "measured": {}})
    if not stream_kbps:
        rec["video"]["bitrate_kbps"], rec["video"]["bitrate_source"] = video_rate_from_total(overall, rec["audio"])
    for s in probe.get("subtitle") or []:
        rec["subtitles"].append({"index": s.get("index"), "lang": s.get("language") or "", "format": (s.get("codec") or "").lower(),
                                 "forced": bool(s.get("forced")), "default": bool(s.get("default"))})
    return rec


@functools.lru_cache(maxsize=1)
def ffprobe_version() -> str:
    """First line of ``ffprobe -version`` (cached for the process); '' when ffprobe is missing or fails."""
    try:
        from bounded_subprocess import run_bounded
        from remux_planner import _ffprobe_exe
        exe = _ffprobe_exe()
        if not exe:
            return ""
        res = run_bounded([exe, "-version"], capture_output=True, text=True, timeout=15, creationflags=_NO_WINDOW)
        if res.returncode != 0:
            return ""
        lines = (res.stdout or "").strip().splitlines()
        return lines[0].strip() if lines else ""
    except Exception as exc:                                   # a version string is never worth failing a build
        log.debug("ffprobe -version failed: %s", exc)
        return ""


def detect_hdr10plus(path: str, timeout: float = 30.0) -> Dict[str, Any]:
    """Sample the first three frames of the video stream for HDR10+ and static HDR metadata (about a quarter of a second).

    Returns ``parse_frame_side_data``'s dict; ``status`` is ``not_scanned`` when ffprobe is missing or fails.
    """
    not_scanned: Dict[str, Any] = {"status": "not_scanned", "frames": 0, "max_cll": None, "max_fall": None, "mastering": None}
    try:
        from bounded_subprocess import run_bounded
        from remux_planner import _ffprobe_exe
        exe = _ffprobe_exe()
        if not exe:
            return not_scanned
        cmd = [exe, "-v", "error", "-select_streams", "v:0", "-read_intervals", "%+#3", "-show_frames",
               "-show_entries", "frame=side_data_list", "-of", "json", str(path)]
        res = run_bounded(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, creationflags=_NO_WINDOW)
        if res.returncode != 0:
            return not_scanned
        return parse_frame_side_data(json.loads(res.stdout or "{}"))
    except Exception as exc:
        log.debug("HDR10+ sample failed for %s: %s", path, exc)
        return not_scanned


def dv_tier1(path: str) -> Optional[Dict[str, Any]]:
    """Default Dolby Vision reader: the container's signalling only (20 seconds at most, no RPU extraction)."""
    try:
        from bounded_subprocess import run_bounded
        from dolby_vision_analyzer import DolbyVisionAnalyzer
        exe = DolbyVisionAnalyzer().ffprobe_path
        if not exe:
            return None                                        # cannot tell "no Dolby Vision" from "could not look"
        # The analyzer's own signalling probe returns the all-zero "no DV" answer for a timeout or an error, so it cannot be used
        # here: a failed look must be None (unknown, never cached), never "no_dv".
        cmd = [exe, "-v", "error", "-select_streams", "v:0", "-show_entries",
               "stream_side_data=side_data_type,dv_profile,dv_level,rpu_present_flag,el_present_flag,bl_present_flag,dv_bl_signal_compatibility_id",
               "-of", "json", str(path)]
        res = run_bounded(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20, creationflags=_NO_WINDOW)
        if res.returncode != 0:
            return None
        streams = json.loads(res.stdout or "").get("streams")
        if not isinstance(streams, list) or not streams:
            return None                                        # ffprobe found no video stream to look at
        sig = None
        for stream in streams:
            for side in (stream.get("side_data_list") or []) if isinstance(stream, dict) else []:
                if isinstance(side, dict) and str(side.get("side_data_type", "")).lower() == "dovi configuration record":
                    sig = {"has_dv": True, "rpu_present": bool(side.get("rpu_present_flag", 0)),
                           "profile": int(side.get("dv_profile", 0) or 0), "level": int(side.get("dv_level", 0) or 0),
                           "bl_compatible_id": int(side.get("dv_bl_signal_compatibility_id", 0) or 0),
                           "el_present": bool(side.get("el_present_flag", 0))}
                    break
            if sig:
                break
        return dv_from_signaling(sig)                          # a parsed probe without the record is a real "no Dolby Vision"
    except Exception as exc:
        log.debug("Dolby Vision signalling failed for %s: %s", path, exc)
        return None


def dv_tier2(path: str) -> Optional[Dict[str, Any]]:
    """``--deep-dv``: extract the RPU (minutes for a big remux, 1-3 seconds when the RPU cache holds the file).

    The signalling look (tier 1) runs first: a failed look stays unknown and a file without Dolby Vision skips the slow step.
    The analyzer's own "no Dolby Vision" answer is never trusted (it also reports a timed-out or failed probe that way).
    """
    sig = dv_tier1(path)
    if sig is None or sig.get("status") != "ok":
        return sig
    print(f"Dolby Vision: reading the RPU of {os.path.basename(path)} (can take several minutes on a large remux)...", file=sys.stderr, flush=True)
    try:
        from dolby_vision_analyzer import DolbyVisionAnalyzer, describe_inspection
        out = describe_inspection(DolbyVisionAnalyzer().inspect(Path(path)))
        return sig if out.get("status") == "no_dv" else out
    except Exception as exc:
        log.debug("Dolby Vision RPU reading failed for %s: %s", path, exc)
        return None


def build_record(path: str, probe_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
                 dv_fn: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
                 hdr10plus_fn: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
                 deep_dv: bool = False, whole_file: bool = True) -> Dict[str, Any]:
    """Probe one file. ``probe_fn``/``dv_fn``/``hdr10plus_fn`` are injectable; defaults use the Comparizer's own probes.

    Dolby Vision is only looked for in HEVC; the HDR10+ sample is only taken for PQ (``smpte2084``) video.
    """
    default_probe = probe_fn is None
    if probe_fn is None:
        from remux_planner import probe_file as probe_fn
    try:
        st = os.stat(path)
        size, mtime = st.st_size, st.st_mtime_ns
    except OSError:
        size, mtime = None, None
    probe = probe_fn(path) or {}
    video = (probe.get("video") or [{}])[0]
    dv = plus = None
    if normalise_video_codec(video.get("codec")) == "hevc":
        dv = (dv_fn or (dv_tier2 if deep_dv else dv_tier1))(path)
    if (video.get("color_transfer") or "").lower() == "smpte2084":
        plus = (hdr10plus_fn or detect_hdr10plus)(path)
    tools = {"ffprobe": ffprobe_version() if default_probe else ""}
    return record_from_probe(path, probe, dv=dv, size_bytes=size, mtime_ns=mtime, hdr10plus=plus, tools=tools,
                             frame_rate=detect_frame_rate(path) if default_probe and probe.get("video") else None,
                             whole_file=whole_file)
