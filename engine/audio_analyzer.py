#!/usr/bin/env python3
"""
Audio signal analysis for the comparator.

Before this module the comparator scored audio purely from container metadata
(codec name, channel count, bitrate) and only ever used it to break an otherwise
unresolved visual tie. That cannot answer the questions that actually decide which
track to keep, because metadata lies in both directions:

  - a "DD+ 5.1 640 kb/s" track can be an upmix of stereo, or a transcode of a lossy
    source, and still advertise 6 channels at 640 kb/s
  - a lower-bitrate track can be the better master

So this decodes the audio and measures it. Everything here comes from the signal,
not the header.

Measured per track:
  loudness_i        EBU R128 integrated loudness (LUFS)
  loudness_range    LRA (LU) - low values indicate heavy dynamic-range compression
  true_peak         dBFS true peak; > -0.1 suggests clipping/overs
  channels[]        per-channel RMS/peak/flat-factor/zero-crossing rate
  spectral_cutoff   highest frequency carrying real energy (Hz)
  upmix_suspect     surround channels merely derived from the front pair
  dead_channels     channels that are silent for the whole sampled window
  clipping_pct      fraction of samples at full scale

Requires ffmpeg on PATH. All parsing is against formats verified against the
installed ffmpeg build rather than assumed.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
from bounded_subprocess import run_bounded
from ffmpeg_locator import find_tool
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Codec families, used only to describe a track - never to score it.
LOSSLESS_CODECS = {"truehd", "flac", "alac", "mlp", "pcm_s16le", "pcm_s24le", "pcm_bluray", "dts_hd_ma"}
LOSSY_CODECS = {"eac3", "ac3", "aac", "dts", "opus", "vorbis", "mp3"}

# A lossy encoder's lowpass is a fingerprint of its bitrate. If the measured cutoff
# sits well below what the declared bitrate should support, the track was very likely
# transcoded from an already-lossy source.
EXPECTED_CUTOFF_HZ = {
    # (codec, kbps_per_channel_floor): expected cutoff
    "eac3": [(96, 20000), (64, 18000), (40, 16000), (0, 14000)],
    "ac3": [(96, 19000), (64, 17000), (40, 15000), (0, 13000)],
    "aac": [(64, 19000), (48, 17000), (32, 15000), (0, 13000)],
    "dts": [(128, 21000), (96, 20000), (0, 18000)],
}


@dataclass
class ChannelStats:
    index: int
    rms_db: float
    peak_db: float
    flat_factor: float
    zero_crossing_rate: float

    @property
    def is_silent(self) -> bool:
        return not np.isfinite(self.rms_db) or self.rms_db < -90.0


@dataclass
class AudioTrackAnalysis:
    """Signal-derived description of one audio track."""

    file_path: str
    stream_index: int
    codec: str = ""
    language: str = ""
    channels: int = 0
    channel_layout: str = ""
    sample_rate: int = 0
    bitrate_kbps: int = 0
    title: str = ""
    # Dolby Atmos delivered as E-AC-3 JOC: ffmpeg decodes only the 5.1 BED (the objects are rendered by an
    # Atmos decoder), so what is measured here is not the whole mix. See _derive_flags.
    atmos: bool = False

    # Signal measurements
    loudness_i: Optional[float] = None
    loudness_range: Optional[float] = None
    true_peak: Optional[float] = None
    spectral_cutoff: Optional[float] = None
    clipping_pct: Optional[float] = None
    channel_stats: List[ChannelStats] = field(default_factory=list)
    front_surround_correlation: Optional[float] = None

    # Derived flags
    dead_channels: List[int] = field(default_factory=list)
    upmix_suspect: bool = False
    transcode_suspect: bool = False
    heavy_drc_suspect: bool = False
    clipping_suspect: bool = False
    notes: List[str] = field(default_factory=list)
    analysis_failed: bool = False

    @property
    def is_lossless(self) -> bool:
        return self.codec.lower() in LOSSLESS_CODECS

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["is_lossless"] = self.is_lossless
        return d


def _run(cmd: List[str], timeout: int = 600) -> Tuple[int, str]:
    """Run a command, returning (returncode, combined stderr+stdout)."""
    try:
        p = run_bounded(cmd, capture_output=True, text=True, timeout=timeout,
                           errors="replace")
        return p.returncode, (p.stderr or "") + (p.stdout or "")
    except subprocess.TimeoutExpired:
        logger.warning("audio analysis command timed out: %s", " ".join(cmd[:6]))
        return -1, ""
    except FileNotFoundError:
        logger.error("ffmpeg/ffprobe not found on PATH")
        return -1, ""


def probe_audio_streams(file_path: str) -> List[Dict[str, Any]]:
    """List audio streams with their container metadata."""
    rc, out = _run([
        find_tool("ffprobe") or "ffprobe", "-v", "error", "-select_streams", "a",
        "-show_entries",
        "stream=index,codec_name,profile,channels,channel_layout,sample_rate,bit_rate:"
        "stream_tags=language,title:stream_disposition=default",
        "-of", "json", file_path,
    ])
    if rc != 0:
        return []
    try:
        streams = json.loads(out).get("streams", [])
    except (json.JSONDecodeError, TypeError):
        return []

    result = []
    for s in streams:
        tags = s.get("tags") or {}
        br = s.get("bit_rate")
        result.append({
            "index": int(s.get("index", 0)),
            "codec": str(s.get("codec_name") or ""),
            "profile": str(s.get("profile") or ""),
            "channels": int(s.get("channels") or 0),
            "channel_layout": str(s.get("channel_layout") or ""),
            "sample_rate": int(s.get("sample_rate") or 0),
            "bitrate_kbps": int(int(br) / 1000) if br and str(br).isdigit() else 0,
            "language": str(tags.get("language") or ""),
            "title": str(tags.get("title") or ""),
            "default": bool((s.get("disposition") or {}).get("default")),
        })
    return result


def _parse_ebur128(text: str) -> Dict[str, Optional[float]]:
    """Parse the ebur128 Summary block."""
    out: Dict[str, Optional[float]] = {"loudness_i": None, "loudness_range": None, "true_peak": None}
    # Summary block, e.g. "    I:         -23.3 LUFS"
    m = re.search(r"Integrated loudness:.*?\bI:\s*(-?[\d.]+|-inf)\s*LUFS", text, re.S)
    if m:
        out["loudness_i"] = _to_float(m.group(1))
    m = re.search(r"Loudness range:.*?\bLRA:\s*(-?[\d.]+|-inf)\s*LU", text, re.S)
    if m:
        out["loudness_range"] = _to_float(m.group(1))
    m = re.search(r"True peak:.*?\bPeak:\s*(-?[\d.]+|-inf)\s*dBFS", text, re.S)
    if m:
        out["true_peak"] = _to_float(m.group(1))
    return out


def _to_float(tok: str) -> Optional[float]:
    tok = tok.strip()
    if tok in ("-inf", "inf", "nan"):
        return float("-inf") if tok == "-inf" else None
    try:
        return float(tok)
    except ValueError:
        return None


def _parse_astats(text: str) -> List[ChannelStats]:
    """Parse astats per-channel blocks."""
    stats: List[ChannelStats] = []
    cur: Dict[str, Any] = {}
    for line in text.splitlines():
        line = re.sub(r"^\[Parsed_astats_\d+\s*@\s*[0-9a-fx]+\]\s*", "", line).strip()
        m = re.match(r"^Channel:\s*(\d+)$", line)
        if m:
            if cur.get("index") is not None:
                stats.append(_mk_channel(cur))
            cur = {"index": int(m.group(1))}
            continue
        if not cur:
            continue
        for key, field_name in (("Peak level dB", "peak_db"), ("RMS level dB", "rms_db"),
                                ("Flat factor", "flat_factor"),
                                ("Zero crossings rate", "zero_crossing_rate")):
            if line.startswith(key):
                cur[field_name] = _to_float(line.split(":", 1)[1]) if ":" in line else None
    if cur.get("index") is not None:
        stats.append(_mk_channel(cur))
    return stats


def _mk_channel(d: Dict[str, Any]) -> ChannelStats:
    def g(k: str) -> float:
        v = d.get(k)
        return float(v) if v is not None else float("nan")
    return ChannelStats(index=int(d["index"]), rms_db=g("rms_db"), peak_db=g("peak_db"),
                        flat_factor=g("flat_factor"), zero_crossing_rate=g("zero_crossing_rate"))


def _decode_samples(file_path: str, stream_index: int, start: float, duration: float,
                    sample_rate: int = 48000, channels: Optional[int] = None
                    ) -> Optional[np.ndarray]:
    """
    Decode a window to float32 PCM. Returns shape (n_samples, n_channels), or None.

    Channel count is preserved so per-channel correlation stays meaningful.
    """
    ch_args = ["-ac", str(channels)] if channels else []
    cmd = [find_tool("ffmpeg") or "ffmpeg", "-v", "error", "-ss", str(start), "-t", str(duration),
           "-i", file_path, "-map", f"0:{stream_index}",
           "-f", "f32le", "-acodec", "pcm_f32le", "-ar", str(sample_rate)] + ch_args + ["-"]
    try:
        p = run_bounded(cmd, capture_output=True, timeout=300)
        if p.returncode != 0 or not p.stdout:
            return None
        buf = np.frombuffer(p.stdout, dtype=np.float32)
    except (subprocess.TimeoutExpired, FileNotFoundError, ValueError):
        return None
    if buf.size == 0:
        return None
    nch = channels or 1
    usable = (buf.size // nch) * nch
    return buf[:usable].reshape(-1, nch)


def _spectral_cutoff(samples: np.ndarray, sample_rate: int) -> Optional[float]:
    """
    Highest frequency still carrying meaningful energy.

    A lossy encoder lowpasses; where that shelf sits is a fingerprint of the
    encode chain. Measured on a downmix so it reflects the whole track.
    """
    if samples.size == 0:
        return None
    mono = samples.mean(axis=1) if samples.ndim > 1 else samples
    # Average the spectrum over many windows so a single quiet moment cannot skew it.
    win = 8192
    if mono.size < win * 4:
        return None
    n_win = min(120, mono.size // win)
    acc = np.zeros(win // 2 + 1)
    hann = np.hanning(win)
    for i in range(n_win):
        seg = mono[i * win:(i + 1) * win]
        if seg.size < win:
            break
        acc += np.abs(np.fft.rfft(seg * hann))
    if not acc.any():
        return None
    acc /= n_win
    freqs = np.fft.rfftfreq(win, 1.0 / sample_rate)

    # Reference level = median magnitude across the audible band, then find the highest
    # bin sustaining a small fraction of it. -40 dB relative is a conservative shelf.
    band = (freqs > 300) & (freqs < 4000)
    ref = float(np.median(acc[band])) if band.any() else float(acc.max())
    if ref <= 0:
        return None
    thresh = ref * (10 ** (-40.0 / 20.0))
    above = np.where(acc > thresh)[0]
    if above.size == 0:
        return None
    return float(freqs[above[-1]])


def _expected_cutoff(codec: str, bitrate_kbps: int, channels: int) -> Optional[float]:
    table = EXPECTED_CUTOFF_HZ.get(codec.lower())
    if not table or channels <= 0 or bitrate_kbps <= 0:
        return None
    per_ch = bitrate_kbps / max(1, channels)
    for floor, cutoff in table:
        if per_ch >= floor:
            return float(cutoff)
    return None


def analyze_audio_track(file_path: str, stream_index: int, meta: Optional[Dict[str, Any]] = None,
                        probe_windows: Optional[List[Tuple[float, float]]] = None,
                        total_duration: Optional[float] = None) -> AudioTrackAnalysis:
    """
    Measure one audio track.

    probe_windows: (start, duration) pairs. Defaults to three spread-out windows so a
    single atypical scene cannot characterise the whole track.
    """
    meta = meta or {}
    a = AudioTrackAnalysis(
        file_path=file_path, stream_index=stream_index,
        codec=str(meta.get("codec", "")), language=str(meta.get("language", "")),
        channels=int(meta.get("channels", 0) or 0),
        channel_layout=str(meta.get("channel_layout", "")),
        sample_rate=int(meta.get("sample_rate", 0) or 0),
        bitrate_kbps=int(meta.get("bitrate_kbps", 0) or 0),
        title=str(meta.get("title", "")),
        atmos="atmos" in str(meta.get("profile", "")).lower(),
    )

    if probe_windows is None:
        dur = total_duration or 0.0
        if dur > 600:
            probe_windows = [(dur * 0.25, 60.0), (dur * 0.50, 60.0), (dur * 0.75, 60.0)]
        elif dur > 120:
            probe_windows = [(dur * 0.3, 30.0), (dur * 0.6, 30.0)]
        else:
            probe_windows = [(0.0, min(60.0, dur or 60.0))]

    # --- EBU R128 loudness over the union of windows -------------------------------
    ffmpeg = find_tool("ffmpeg") or "ffmpeg"
    li, lra, tp = [], [], []
    for start, dur in probe_windows:
        rc, out = _run([ffmpeg, "-hide_banner", "-ss", str(start), "-t", str(dur),
                        "-i", file_path, "-map", f"0:{stream_index}",
                        "-af", "ebur128=peak=true", "-f", "null", "-"])
        if rc != 0:
            continue
        vals = _parse_ebur128(out)
        for key, bucket in (("loudness_i", li), ("loudness_range", lra), ("true_peak", tp)):
            v = vals.get(key)
            if v is not None and np.isfinite(v):
                bucket.append(v)
    a.loudness_i = float(np.mean(li)) if li else None
    a.loudness_range = float(np.mean(lra)) if lra else None
    a.true_peak = float(max(tp)) if tp else None

    # --- per-channel statistics ----------------------------------------------------
    start, dur = probe_windows[len(probe_windows) // 2]
    rc, out = _run([ffmpeg, "-hide_banner", "-ss", str(start), "-t", str(dur),
                    "-i", file_path, "-map", f"0:{stream_index}",
                    "-af", "astats=measure_overall=none:measure_perchannel="
                           "RMS_level+Peak_level+Flat_factor+Zero_crossings_rate",
                    "-f", "null", "-"])
    if rc == 0:
        a.channel_stats = _parse_astats(out)

    # --- decoded-sample measurements ----------------------------------------------
    samples = _decode_samples(file_path, stream_index, start, min(dur, 45.0),
                              channels=a.channels or None)
    if samples is not None and samples.size:
        a.spectral_cutoff = _spectral_cutoff(samples, 48000)
        # Clipping: samples within a hair of full scale.
        a.clipping_pct = float((np.abs(samples) >= 0.999).mean() * 100.0)
        # Upmix test: are the surround channels just the fronts again?
        a.front_surround_correlation = _front_surround_correlation(samples, a.channel_layout)
    else:
        a.analysis_failed = True
        a.notes.append("could not decode audio for signal analysis")

    _derive_flags(a)
    return a


def _front_surround_correlation(samples: np.ndarray, layout: str) -> Optional[float]:
    """
    Correlation between the front pair and the surround pair.

    A genuine discrete mix has largely independent surrounds. A matrix upmix leaves
    the surrounds highly correlated with the fronts.
    """
    if samples.ndim < 2 or samples.shape[1] < 6:
        return None
    # Standard 5.1 order in ffmpeg: FL FR FC LFE BL/SL BR/SR
    fl, fr, sl, sr = samples[:, 0], samples[:, 1], samples[:, 4], samples[:, 5]
    front = fl + fr
    surround = sl + sr
    if front.std() < 1e-7 or surround.std() < 1e-7:
        return None
    try:
        return float(abs(np.corrcoef(front, surround)[0, 1]))
    except (ValueError, FloatingPointError):
        return None


def _derive_flags(a: AudioTrackAnalysis) -> None:
    """Turn raw measurements into flags, recording why each fired."""
    a.dead_channels = [c.index for c in a.channel_stats if c.is_silent]
    # LFE being quiet in a dialogue window is normal; only flag non-LFE channels.
    non_lfe_dead = [i for i in a.dead_channels if i != 4]
    if non_lfe_dead:
        a.notes.append(f"silent non-LFE channel(s): {non_lfe_dead}")

    if a.front_surround_correlation is not None and a.front_surround_correlation > 0.95:
        a.upmix_suspect = True
        a.notes.append(
            f"surround channels correlate {a.front_surround_correlation:.3f} with the front pair "
            "- likely a matrix upmix rather than a discrete mix"
        )

    if a.atmos:
        a.notes.append(
            "Dolby Atmos (E-AC-3 JOC): only the 5.1 bed is decoded, not the objects, so the spectral cutoff of the "
            "bed says nothing about a transcode and no bandwidth inference is made; object content is not measured")
    elif a.spectral_cutoff is not None:
        exp = _expected_cutoff(a.codec, a.bitrate_kbps, a.channels)
        if exp and a.spectral_cutoff < exp * 0.85:
            a.transcode_suspect = True
            a.notes.append(
                f"spectral cutoff {a.spectral_cutoff/1000:.1f} kHz is well below the "
                f"~{exp/1000:.1f} kHz expected for {a.codec} at {a.bitrate_kbps} kb/s "
                "- suggests it was transcoded from an already-lossy source"
            )
        if a.is_lossless and a.spectral_cutoff < 20000:
            a.transcode_suspect = True
            a.notes.append(
                f"lossless codec but energy stops at {a.spectral_cutoff/1000:.1f} kHz "
                "- lossless wrapper around lossy content"
            )

    if a.loudness_range is not None and a.loudness_range < 5.0:
        a.heavy_drc_suspect = True
        a.notes.append(f"loudness range only {a.loudness_range:.1f} LU - heavily compressed dynamics")

    if a.true_peak is not None and a.true_peak > -0.1:
        a.clipping_suspect = True
        a.notes.append(f"true peak {a.true_peak:+.2f} dBFS - clipping/intersample overs")
    if a.clipping_pct is not None and a.clipping_pct > 0.01:
        a.clipping_suspect = True
        a.notes.append(f"{a.clipping_pct:.3f}% of samples at full scale")


# ==================== COMPARISON ====================

@dataclass
class AudioComparison:
    """Result of comparing audio tracks across files."""
    winner: str = "tie"                       # 'file1' | 'file2' | ... | 'tie'
    confidence: str = "low"
    reasons: List[str] = field(default_factory=list)
    per_file: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    best_track_per_language: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


ATMOS_CAPABILITY_POINTS = 8.0


def _track_quality_score(a: AudioTrackAnalysis) -> Tuple[float, List[str]]:
    """
    Score a track from measurements, not from its header.

    Deliberately conservative: channel count and codec tier contribute, but measured
    defects (upmix, transcode, clipping, crushed dynamics) dominate, because those are
    what make a nominally-better track actually worse.
    """
    score = 50.0
    why: List[str] = []

    if a.analysis_failed:
        return 0.0, ["signal analysis failed"]

    # Capability: discrete channels are worth something, but only if genuine.
    if a.channels >= 8:
        score += 10
    elif a.channels >= 6:
        score += 7
    elif a.channels >= 2:
        score += 3

    if a.is_lossless:
        score += 12
        why.append("lossless codec")

    # Dolby Atmos carries height/object information the 5.1 bed alone does not. The objects
    # cannot be measured, so this is a declared capability (like channel count), and it also
    # offsets the bandwidth credit a plain track earns that an Atmos bed is not eligible for.
    if a.atmos:
        score += ATMOS_CAPABILITY_POINTS

    # Measured defects.
    if a.upmix_suspect:
        score -= 18
        why.append("surround appears upmixed, not discrete")
    if a.transcode_suspect:
        score -= 15
        why.append("evidence of a lossy->lossy transcode chain")
    if a.clipping_suspect:
        score -= 10
        why.append("clipping present")
    if a.heavy_drc_suspect:
        score -= 8
        why.append("dynamics heavily compressed")
    non_lfe_dead = [i for i in a.dead_channels if i != 4]
    if non_lfe_dead:
        score -= 12
        why.append(f"{len(non_lfe_dead)} silent channel(s)")

    # Bandwidth actually delivered (not meaningful for the bed of an Atmos stream).
    if a.spectral_cutoff is not None and not a.atmos:
        if a.spectral_cutoff >= 20000:
            score += 6
        elif a.spectral_cutoff >= 18000:
            score += 3
        elif a.spectral_cutoff < 15000:
            score -= 6
            why.append(f"limited bandwidth ({a.spectral_cutoff/1000:.1f} kHz)")

    return max(0.0, min(100.0, score)), why


def analyze_file_audio(file_path: str, total_duration: Optional[float] = None,
                       languages: Optional[List[str]] = None) -> List[AudioTrackAnalysis]:
    """Measure every audio track in a file (optionally filtered by language)."""
    tracks = []
    for meta in probe_audio_streams(file_path):
        if languages and meta.get("language") and meta["language"] not in languages:
            continue
        logger.info("  analysing audio stream %s (%s %s %dch)", meta["index"],
                    meta.get("language", "und"), meta["codec"], meta["channels"])
        tracks.append(analyze_audio_track(file_path, meta["index"], meta,
                                          total_duration=total_duration))
    return tracks


# A track from another file must beat the video winner's own track by at least this many
# score points to justify a cross-file remux; closer than that is a tie and the audio stays
# with the picture (no remux, no sync risk).
AUDIO_TIE_MARGIN = 3.0


def _pick_best_track(entries: List[Tuple[str, Dict[str, Any]]],
                     prefer_file: Optional[str]) -> Tuple[str, Dict[str, Any], str]:
    """Choose one (file, track) among candidates of the same language, deterministically.

    Order of the inputs never matters: a score within AUDIO_TIE_MARGIN of the best counts
    as a tie; ties go to the track already in ``prefer_file`` (the video winner's file),
    then to the richer track (more channels, higher bitrate, lossless), then to the path.
    Returns (file, track, why_selected).
    """
    top = max(e[1]["score"] for e in entries)
    near = [e for e in entries if e[1]["score"] >= top - AUDIO_TIE_MARGIN]
    if prefer_file is not None:
        own = [e for e in near if e[0] == prefer_file]
        if own:
            path, tr = max(own, key=lambda e: (e[1]["score"], e[1]["channels"]))
            others = [e for e in entries if e[0] != prefer_file]
            if not others:
                why = "the video file's own track (only candidate)"
            elif tr["score"] >= top:
                why = (f"the video file's own track is the best measured audio "
                       f"(score {tr['score']:.1f}); no other file is better")
            else:
                why = (f"the video file's own track (score {tr['score']:.1f}) is within "
                       f"{AUDIO_TIE_MARGIN:.0f} points of the best other track ({top:.1f}) - "
                       "not worth a cross-file remux")
            return path, tr, why
    def rank(e):
        t = e[1]
        a = t.get("analysis") or {}
        return (round(t["score"] / AUDIO_TIE_MARGIN), t["channels"], a.get("bitrate_kbps") or 0,
                1 if a.get("is_lossless") else 0)
    best_rank = max(rank(e) for e in near)
    finalists = sorted((e for e in near if rank(e) == best_rank), key=lambda e: e[0])
    path, tr = finalists[0]
    if len(near) > 1:
        why = f"highest measured audio score (score {tr['score']:.1f}; ties broken by channels and bitrate)"
    else:
        why = f"highest measured audio score ({tr['score']:.1f})"
    return path, tr, why


def compare_audio(files: List[str], durations: Optional[List[float]] = None,
                  preferred_languages: Optional[List[str]] = None,
                  prefer_file: Optional[str] = None) -> AudioComparison:
    """
    Compare audio across N files and identify the best track per language.

    ``prefer_file`` is the file that holds the winning video: when its own track is within
    AUDIO_TIE_MARGIN points of the best, it is kept so no pointless cross-file remux is
    proposed. Returns an AudioComparison whose best_track_per_language feeds the remux planner.
    """
    result = AudioComparison()
    durations = durations or [None] * len(files)
    all_tracks: Dict[str, List[AudioTrackAnalysis]] = {}

    # Only measure the languages we might actually carry. Decoding every track is very
    # expensive on releases that ship a dozen dubs (one file here has 10 audio tracks),
    # and the extra languages cannot change which track gets picked.
    for i, path in enumerate(files):
        dur = durations[i] if i < len(durations) else None
        tracks = analyze_file_audio(path, total_duration=dur,
                                    languages=preferred_languages)
        all_tracks[path] = tracks
        scored = []
        for t in tracks:
            s, why = _track_quality_score(t)
            scored.append({"stream_index": t.stream_index, "language": t.language,
                           "codec": t.codec, "channels": t.channels,
                           "score": s, "reasons": why, "analysis": t.to_dict()})
        result.per_file[path] = {
            "tracks": scored,
            "best_score": max((s["score"] for s in scored), default=0.0),
        }

    # Best track per language across all files.
    by_lang: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {}
    for path, info in result.per_file.items():
        for tr in info["tracks"]:
            lang = tr["language"] or "und"
            by_lang.setdefault(lang, []).append((path, tr))
    for lang, entries in by_lang.items():
        path, tr, why = _pick_best_track(entries, prefer_file)
        result.best_track_per_language[lang] = {
            "file": path, "stream_index": tr["stream_index"], "score": tr["score"],
            "codec": tr["codec"], "channels": tr["channels"],
            # "reasons" = measured DEFECTS of the chosen track (kept for compatibility);
            # "why_selected" = why this track was chosen.
            "reasons": tr["reasons"], "why_selected": why,
            "candidates": [{"file": f, "stream_index": t["stream_index"], "score": t["score"]}
                           for f, t in sorted(entries, key=lambda e: e[0])],
        }

    # Overall winner = file holding the best track in the preferred language.
    langs = preferred_languages or ["eng"]
    target = next((l for l in langs if l in result.best_track_per_language), None)
    if target is None and result.best_track_per_language:
        target = max(result.best_track_per_language,
                     key=lambda l: result.best_track_per_language[l]["score"])
    if target:
        best = result.best_track_per_language[target]
        idx = files.index(best["file"]) + 1
        scores = sorted((result.per_file[f]["best_score"] for f in files), reverse=True)
        gap = (scores[0] - scores[1]) if len(scores) > 1 else 0.0
        if gap <= AUDIO_TIE_MARGIN:
            result.winner, result.confidence = "tie", "low"
            result.reasons.append(f"audio quality within {gap:.1f} pts - no meaningful difference")
        else:
            result.winner = f"file{idx}"
            result.confidence = "high" if gap >= 10 else "medium"
            result.reasons.append(
                f"best '{target}' track is in file{idx} "
                f"({best['codec']} {best['channels']}ch, score {best['score']:.1f}, gap {gap:.1f})"
            )
            result.reasons.extend(best["reasons"])
    return result


# ==================== REPORT SUMMARY ====================

def summarize_audio_comparison(cmp: "AudioComparison", files: List[str], labels: Optional[List[str]] = None,
                               preferred_languages: Optional[List[str]] = None) -> Dict[str, Any]:
    """Compact, JSON-friendly description of an audio comparison for the pair reports.

    Lists every measured track of every file with its score, measured values and defects, the
    verdict, and which track would be used per language and why. ``files`` order is video1, video2.
    """
    labels = list(labels or [])
    labels += [os.path.basename(f) for f in files[len(labels):]]
    label_of = dict(zip(files, labels))
    chosen = {(d["file"], d["stream_index"]): lang for lang, d in cmp.best_track_per_language.items()}

    out_files, any_atmos, any_failed = [], False, False
    for path in files:
        tracks = []
        for t in (cmp.per_file.get(path) or {}).get("tracks", []):
            a = t.get("analysis") or {}
            any_atmos |= bool(a.get("atmos"))
            any_failed |= bool(a.get("analysis_failed"))
            cutoff = a.get("spectral_cutoff")
            tracks.append({
                "stream_index": t["stream_index"], "language": t["language"] or "und", "codec": t["codec"],
                "channels": t["channels"], "bitrate_kbps": a.get("bitrate_kbps") or 0,
                "atmos": bool(a.get("atmos")), "lossless": bool(a.get("is_lossless")),
                "score": t["score"], "notes": list(a.get("notes") or []),
                # "lossless codec" is recorded among the score reasons but is a strength, not a defect
                "defects": [r for r in t["reasons"] if r != "lossless codec"],
                "loudness_lufs": a.get("loudness_i"), "loudness_range_lu": a.get("loudness_range"),
                "true_peak_dbfs": a.get("true_peak"),
                "bandwidth_khz": round(cutoff / 1000.0, 1) if cutoff else None,
                "analysis_failed": bool(a.get("analysis_failed")),
                "selected": (path, t["stream_index"]) in chosen,
            })
        out_files.append({"label": label_of[path], "path": path, "tracks": tracks})

    winner = cmp.winner
    if winner.startswith("file") and winner[4:].isdigit() and 0 < int(winner[4:]) <= len(labels):
        winner_label = labels[int(winner[4:]) - 1]
    else:
        winner, winner_label = "tie", ""
    selected = {lang: {"label": label_of.get(d["file"], d["file"]), "stream_index": d["stream_index"],
                       "score": d["score"], "why": d.get("why_selected", "")}
                for lang, d in cmp.best_track_per_language.items()}
    caveats = []
    if any_atmos:
        caveats.append("Dolby Atmos: only the 5.1 bed is decoded, so the height / object layer is not measured; "
                       "an Atmos track earns a fixed capability credit instead.")
    if any_failed:
        caveats.append("The signal analysis failed for at least one track; its score is 0 and says nothing about its quality.")
    langs = ", ".join(preferred_languages or []) or "all"
    caveats.append(f"Measured: tracks in {langs} and tracks with no language tag. Tracks in other languages were not analysed.")
    return {"verdict": winner, "verdict_label": winner_label, "confidence": cmp.confidence,
            "reasons": list(cmp.reasons), "files": out_files, "selected": selected, "caveats": caveats}


def audio_comparison_lines(summary: Optional[Dict[str, Any]]) -> List[str]:
    """Plain-text lines for the console / text / GUI / HTML report (empty when there is nothing to show)."""
    if not summary or not summary.get("files"):
        return []
    L: List[str] = []
    if summary.get("verdict") == "tie":
        L.append(f"Audio verdict: TIE ({summary.get('confidence', 'low')} confidence) - no meaningful difference between the files' best tracks.")
    else:
        L.append(f"Audio verdict: better audio in {summary.get('verdict_label')} ({summary.get('confidence')} confidence).")
    for r in summary.get("reasons") or []:
        L.append(f"  - {r}")
    for f in summary["files"]:
        L.append(f"{f['label']}:")
        if not f["tracks"]:
            L.append("  (no measurable audio track in the requested languages)")
        for t in f["tracks"]:
            kind = "lossless" if t["lossless"] else "lossy"
            desc = f"{t['codec']} {t['channels']}ch" + (f" {t['bitrate_kbps']} kb/s" if t["bitrate_kbps"] else "")
            desc += " Dolby Atmos" if t["atmos"] else ""
            L.append(f"  #{t['stream_index']} [{t['language']}] {desc} ({kind}) - score {t['score']:.0f}"
                     + ("  <- best of its language" if t["selected"] else ""))
            m = []
            if t.get("loudness_lufs") is not None:
                m.append(f"loudness {t['loudness_lufs']:.1f} LUFS")
            if t.get("loudness_range_lu") is not None:
                m.append(f"range {t['loudness_range_lu']:.1f} LU")
            if t.get("true_peak_dbfs") is not None:
                m.append(f"true peak {t['true_peak_dbfs']:+.1f} dBFS")
            if t.get("bandwidth_khz") and not t["atmos"]:
                m.append(f"bandwidth {t['bandwidth_khz']:.1f} kHz")
            if m:
                L.append("      measured: " + ", ".join(m))
            L.append("      defects: " + ("; ".join(t["defects"]) if t["defects"] else "none found"))
    for lang, d in (summary.get("selected") or {}).items():
        L.append(f"Track to use for [{lang}]: #{d['stream_index']} from {d['label']} (score {d['score']:.0f}) - {d['why']}")
    for c in summary.get("caveats") or []:
        L.append(f"Note: {c}")
    return L
