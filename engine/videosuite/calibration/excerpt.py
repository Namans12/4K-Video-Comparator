"""Bounded stream-copy excerpts, published only after preservation checks."""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from videosuite.facts import normalise_video_codec
from videosuite.playback import audio_key, hdr_key


MAX_EXCERPT_BYTES = 500 * 2**20
SUPPORTED_SELECTOR_KEYS = frozenset({
    "audio_codec", "audio_default_codec", "object_audio", "hdr_key", "el_type",
    "hdr10plus_verified", "container", "subtitle_format", "min_audio_tracks",
    # Catalogue spellings in addition to the public C6 selector vocabulary.
    "atmos", "default", "default_audio_codec", "compatibility_audio", "dv_profile",
    "verify_el", "profile", "subtitle_codec", "hdr10plus", "verified",
})
_COMPATIBILITY_AUDIO = frozenset({"aac", "ac3", "eac3"})


class ExcerptUnavailable(RuntimeError):
    """A source cannot produce a bounded, verified, applicable excerpt."""


def _positive(value: Any) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value > 0)


def excerpt_window(record: Dict[str, Any], *, target_s: float = 45.0,
                   max_bytes: int = MAX_EXCERPT_BYTES) -> Optional[Tuple[float, float]]:
    """Start at 40%; enforce the byte estimate before the ten-second floor.

    Bitrate is the whole container bitrate in kbps, including all copied tracks.
    Unknown facts are not replaced by filename claims or video-only estimates.
    The actual file and duration are checked again after ffmpeg's hard stop.
    """
    container = record.get("container") or {}
    duration, kbps = container.get("duration_s"), container.get("overall_bitrate_kbps")
    if not all(_positive(v) for v in (duration, kbps, target_s, max_bytes)):
        return None
    start = duration * 0.4
    length = min(max(10.0, target_s), duration - start, 0.8 * max_bytes * 8 / (kbps * 1000))
    return (start, length) if length >= 2.0 else None


def _output_check(src: Path, dst: Path) -> None:
    source = Path(os.path.realpath(src))
    destination = Path(os.path.realpath(dst))
    if source == destination or source.parent == destination.parent:
        raise ExcerptUnavailable("Excerpt must be outside the source file's folder")
    if dst.exists() or dst.is_symlink():
        raise ExcerptUnavailable(f"Output already exists: {dst}")


def excerpt_command(src: Path, dst: Path, start_s: float, length_s: float, *,
                    max_bytes: int = MAX_EXCERPT_BYTES, ffmpeg: str = "ffmpeg") -> List[str]:
    """An argument array; never a shell command, never overwrite an output."""
    src, dst = Path(src), Path(dst)
    _output_check(src, dst)
    if (not isinstance(start_s, (int, float)) or isinstance(start_s, bool)
            or not math.isfinite(start_s) or start_s < 0
            or not _positive(length_s) or not _positive(max_bytes)
            or not isinstance(max_bytes, int)):
        raise ExcerptUnavailable("Invalid excerpt window or byte cap")
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
            "-ss", str(start_s), "-i", str(src), "-t", str(length_s),
            "-map", "0", "-c", "copy", "-avoid_negative_ts", "make_zero",
            "-fs", str(max_bytes)]
    if dst.suffix.lower() in {".mp4", ".m4v", ".mov"}:
        # MOV-family muxers require unofficial mode to retain DOVI records.
        command += ["-strict", "unofficial"]
    return command + [str(dst)]


def _matches(record: Dict[str, Any], selector: Dict[str, Any]) -> bool:
    audio = record.get("audio") or []
    hdr = record.get("hdr") or {}
    dv = hdr.get("dolby_vision") or {}
    plus = hdr.get("hdr10plus") or {}
    verified_el = dv.get("status") == "ok" and dv.get("el_type") in ("FEL", "MEL")
    if "container" in selector and (record.get("container") or {}).get("format") != selector["container"]:
        return False
    if "min_audio_tracks" in selector and len(audio) < selector["min_audio_tracks"]:
        return False
    if "hdr_key" in selector and hdr_key(record) != selector["hdr_key"]:
        return False
    if "dv_profile" in selector and (dv.get("status") != "ok" or dv.get("profile") != selector["dv_profile"]):
        return False
    if "el_type" in selector and (not verified_el or dv.get("el_type") != selector["el_type"]):
        return False
    if selector.get("verify_el") and not verified_el:
        return False
    if "hdr10plus_verified" in selector:
        if selector["hdr10plus_verified"] is not (plus.get("status") == "confirmed"):
            return False
    if "hdr10plus" in selector:
        expected = "confirmed" if selector["hdr10plus"] else "not_found_in_sample"
        if plus.get("status") != expected:
            return False
    if selector.get("verified") and not (
            (selector.get("hdr10plus") and plus.get("status") == "confirmed") or verified_el):
        return False
    for key in ("subtitle_format", "subtitle_codec"):
        if key in selector and not any(s.get("format") == selector[key] for s in record.get("subtitles") or []):
            return False
    for key in ("audio_default_codec", "default_audio_codec"):
        if key in selector and not any(a.get("default") and audio_key(a) == selector[key] for a in audio):
            return False
    if "compatibility_audio" in selector:
        codecs = _COMPATIBILITY_AUDIO
        if (record.get("container") or {}).get("format") == "matroska":
            codecs = codecs | {"dts", "dts_hd"}  # DTS-HD's decodable core; DTS is silent in MP4.
        compatible = any(audio_key(a) in codecs and not a.get("default") for a in audio)
        if compatible != selector["compatibility_audio"]:
            return False
    # Track-specific predicates must hold together, never on separate tracks.
    track_keys = {"audio_codec", "profile", "object_audio", "atmos", "default"} & selector.keys()
    if track_keys:
        def track_matches(track):
            values = {"audio_codec": audio_key(track), "profile": track.get("profile"),
                      "object_audio": track.get("object_audio"),
                      "atmos": track.get("object_audio") == "atmos", "default": bool(track.get("default"))}
            return all(values[key] == selector[key] for key in track_keys)
        if not any(track_matches(a) for a in audio):
            return False
    return True


def select_source(records: List[Dict[str, Any]], selector: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Smallest matching known-size file; lexical source path breaks ties.

    Unsupported selectors fail closed. FEL/MEL comes only from verified facts,
    never from hdr_key's playback fallback for an unknown enhancement layer.
    """
    if not isinstance(selector, dict) or selector.keys() - SUPPORTED_SELECTOR_KEYS:
        return None
    candidates = []
    for record in records:
        size = (record.get("container") or {}).get("size_bytes")
        path = (record.get("source") or {}).get("path")
        if not _positive(size) or not isinstance(path, str) or not path:
            continue
        try:
            if _matches(record, selector):
                candidates.append((size, path, record))
        except (TypeError, ValueError):
            continue
    return min(candidates, key=lambda item: item[:2])[2] if candidates else None


def _run(argv, *, timeout, runner=subprocess.run):
    result = runner(argv, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    if result.returncode:
        raise ExcerptUnavailable(f"{Path(argv[0]).name} failed ({result.returncode}): {(result.stderr or '')[-1500:]}")
    return result


def default_probe(path: Path, *, timeout: int = 600) -> Dict[str, Any]:
    """Return raw ffprobe JSON (streams, format, and DOVI side data)."""
    result = _run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)], timeout=timeout)
    return json.loads(result.stdout)


def default_dovi_check(path: Path, *, timeout: int = 600) -> bool:
    """Require actual RPU extraction; a successful exit without RPUs is failure."""
    dovi = shutil.which("dovi_tool")
    if not dovi:
        raise ExcerptUnavailable("Missing required tool: dovi_tool")
    with tempfile.TemporaryDirectory(prefix=".excerpt-dovi-", dir=Path(path).parent) as folder:
        hevc, rpu = Path(folder) / "video.hevc", Path(folder) / "rpu.bin"
        _run(["ffmpeg", "-v", "error", "-nostdin", "-n", "-i", str(path), "-map", "0:v:0",
              "-c", "copy", "-bsf:v", "hevc_mp4toannexb", "-f", "hevc", str(hevc)], timeout=timeout)
        _run([dovi, "extract-rpu", "-i", str(hevc), "-o", str(rpu)], timeout=timeout)
        return rpu.is_file() and rpu.stat().st_size > 0


def _dovi_configuration(data):
    videos = [s for s in data["streams"] if s.get("codec_type") == "video"]
    return [side for video in videos for side in video.get("side_data_list", [])
            if side.get("side_data_type") == "DOVI configuration record"]


def _verify(data, source_record, length):
    streams = data["streams"]
    videos = [s for s in streams if s.get("codec_type") == "video"]
    video = source_record["video"]
    if (not videos or not video.get("codec")
            or normalise_video_codec(videos[0].get("codec_name")) != video["codec"]
            or (videos[0].get("profile") or None) != video.get("profile")):
        raise ExcerptUnavailable("Video codec/profile changed")
    audio = [s for s in streams if s.get("codec_type") == "audio"]
    actual = [(a.get("codec_name"), (a.get("tags") or {}).get("language") or "",
               bool((a.get("disposition") or {}).get("default"))) for a in audio]
    expected = [(a.get("codec"), a.get("lang") or "", bool(a.get("default"))) for a in source_record["audio"]]
    if actual != expected:
        raise ExcerptUnavailable("Audio tracks changed (count/order/codec/language/default)")
    if sum(s.get("codec_type") == "subtitle" for s in streams) != len(source_record["subtitles"]):
        raise ExcerptUnavailable("Subtitle count changed")
    duration = float(data["format"]["duration"])
    if not _positive(duration) or duration < length * 0.9:
        raise ExcerptUnavailable("Excerpt duration is truncated (below 90% of planned length)")


def cut_excerpt(src: Path, dst: Path, window: Tuple[float, float], source_record: Dict[str, Any], *,
                runner=subprocess.run, probe=default_probe, dovi_check=default_dovi_check,
                disk_free: Callable[[Path], int], timeout: int = 600,
                max_bytes: int = MAX_EXCERPT_BYTES) -> Path:
    """Cut privately, verify, then publish exclusively. Any failure is unavailable.

    Injected probe(path) returns raw ffprobe JSON; dovi_check(path) returns bool
    and must prove RPU extraction. disk_free(parent) returns available bytes.
    max_bytes is additive to the C6 interface, for an end-to-end custom hard cap.
    """
    src, dst = Path(src), Path(dst)
    published = False
    try:
        start, length = window
        # Validate before any write or invocation, including with injected runners.
        excerpt_command(src, dst, start, length, max_bytes=max_bytes)
        if length < 2:
            raise ExcerptUnavailable("Excerpt would be shorter than two seconds")
        if disk_free(dst.parent) < max_bytes:
            raise ExcerptUnavailable("Insufficient free space for excerpt byte cap")
        dv = (source_record.get("hdr") or {}).get("dolby_vision") or {}
        needs_dv = (dv.get("profile") is not None or dv.get("status") == "ok"
                    or "dolby_vision" in (source_record.get("hdr") or {}).get("formats", []))
        read_probe = (lambda path: default_probe(path, timeout=timeout)) if probe is default_probe else probe
        check_dovi = (lambda path: default_dovi_check(path, timeout=timeout)) if dovi_check is default_dovi_check else dovi_check
        source_facts = read_probe(src)
        source_config = _dovi_configuration(source_facts)
        needs_dv = needs_dv or bool(source_config)
        if needs_dv and not source_config:
            raise ExcerptUnavailable("Source DOVI configuration record missing")
        with tempfile.TemporaryDirectory(prefix=".excerpt-", dir=dst.parent) as folder:
            staged = Path(folder) / dst.name
            argv = excerpt_command(src, staged, start, length, max_bytes=max_bytes)
            _run(argv, timeout=timeout, runner=runner)
            size = staged.stat().st_size
            if not 0 < size <= max_bytes:
                raise ExcerptUnavailable(f"Excerpt size {size} outside byte cap {max_bytes}")
            data = read_probe(staged)
            if (sum(s.get('codec_type') == 'video' for s in data['streams'])
                    != sum(s.get('codec_type') == 'video' for s in source_facts['streams'])):
                raise ExcerptUnavailable('Video stream count changed')
            _verify(data, source_record, length)
            if needs_dv:
                if _dovi_configuration(data) != source_config:
                    raise ExcerptUnavailable("DOVI configuration record changed")
                if not check_dovi(staged):
                    raise ExcerptUnavailable("Dolby Vision RPU extraction failed")
            # Exclusive creation protects a destination created during verification.
            with dst.open("xb") as destination:
                published = True
                with staged.open("rb") as source:
                    shutil.copyfileobj(source, destination)
        return dst
    except Exception as exc:
        if published:
            dst.unlink(missing_ok=True)
        if isinstance(exc, ExcerptUnavailable):
            raise
        raise ExcerptUnavailable(f"Excerpt build/verification failed: {exc}") from exc
