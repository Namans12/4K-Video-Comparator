"""HDR10+ confirmation via hdr10plus_tool — multi-slice edition.

MediaInfo only reports HDR10+ when the SMPTE ST 2094-40 SEI lives where it
can see — which on a partial magnet probe often isn't true. This module is
the fallback: extract small HEVC bitstream slices from multiple positions
through the file, run hdr10plus_tool on each, return confirmed as soon as
any slice produces ≥1 HDR10+ frame.

Why multi-slice instead of one big extraction?
    The magnet pipeline downloads sparse pieces: head + tail + ~1 piece per
    10 GB. `ffmpeg -c copy` reads sequentially, so a single extraction would
    hit the sparse zero region right after the head and either error out or
    fill the temp drive with zero bytes (we cap that with `-fs`, but it's
    still wasted). Instead we do N small extractions, each seeking with
    `-ss <time>` to a position where we know libtorrent has real bytes.

Outcomes:
    "confirmed"   — hdr10plus_tool found ≥1 HDR10+ metadata frame somewhere
    "negative"    — every slice scanned cleanly, none had HDR10+
    "unavailable" — hdr10plus_tool or ffmpeg not on PATH; skip
    "error"       — every slice failed (extraction or scan); inconclusive

Returns a dict shaped like the rest of analysis.py's tool-report blocks so
build_tool_reports() can render it the same way.
"""

from __future__ import annotations

import json
import logging
import os
import struct
import time
import zlib
from typing import Any, Callable

from analysis import (
    resolve_tool, run_command, command_failed,
    make_temp_path, remove_if_exists,
    FFMPEG_TIMEOUT_SECONDS,
)

logger = logging.getLogger("video-analyzer.hdr10plus_scan")

# Cap on frames hdr10plus_tool will read. The default scans the whole
# bitstream which can hang on huge files. 5000 frames is ~3.5 min of
# 24 fps content — more than enough to see HDR10+ presence.
HDR10PLUS_FRAME_LIMIT = 5000
HDR10PLUS_TIMEOUT_S   = 90

# Per-slice caps live next to `_extract_slice` further down — see the
# `PER_SLICE_*` constants there. We deliberately removed the old
# whole-file caps; multi-slice extraction never needs them because each
# `-ss <time>` seek lands in a small window we explicitly bound.

# Fallback locations for hdr10plus_tool.exe when it isn't on PATH.
# These are checked in order after `shutil.which` fails. Add more
# paths here if you install the tool elsewhere.
HDR10PLUS_FALLBACK_PATHS = [
    r"C:\hdr10plustool\hdr10plus_tool.exe",
    r"C:\hdr10plus_tool.exe",
    r"C:\Tools\hdr10plus_tool.exe",
    r"C:\Program Files\hdr10plus_tool\hdr10plus_tool.exe",
]


def _resolve_hdr10plus_tool() -> str | None:
    """Find hdr10plus_tool — first via PATH, then via known install spots."""
    found = resolve_tool("hdr10plus_tool")
    if found:
        return found
    if os.name == "nt":
        for candidate in HDR10PLUS_FALLBACK_PATHS:
            if os.path.isfile(candidate):
                return candidate
    return None


def _magnet_sample_sizes() -> tuple[int, int, int, int]:
    """(head, tail, middle interval, smallest file with middle samples) of magnet.py's piece schedule."""
    try:
        from magnet import (
            HEAD_BYTES, TAIL_BYTES,
            MIDDLE_SAMPLE_INTERVAL_BYTES, MIDDLE_SAMPLE_MIN_FILE_SIZE,
        )
        return HEAD_BYTES, TAIL_BYTES, MIDDLE_SAMPLE_INTERVAL_BYTES, MIDDLE_SAMPLE_MIN_FILE_SIZE
    except ImportError:
        # Standalone use (e.g. CLI test): fall back to fixed thresholds.
        return 32 * 1024 * 1024, 64 * 1024 * 1024, 10 * 1024 * 1024 * 1024, 15 * 1024 * 1024 * 1024


# ── Slice position planner ──────────────────────────────────────────────────
# These must stay in sync with magnet.py's middle-piece schedule so the
# time positions we ask ffmpeg to seek to actually have real bytes
# (libtorrent leaves the gaps between pieces as sparse zeros). Importing
# the magnet constants directly couples them safely.
def _build_slice_positions(file_size: int,
                            duration_seconds: float | None) -> list[tuple[str, float]]:
    """Return a list of (label, time_seconds) to scan, in priority order.

    The head is always scanned first — most HDR10+ releases announce the
    SEI in the very first scene, so the common case never needs more than
    one ffmpeg pass. Middle samples + tail come after, and we only emit
    them when the file is large enough that magnet.py would have also
    fetched extra pieces (otherwise the gaps don't exist).
    """
    positions: list[tuple[str, float]] = [("head", 0.0)]

    # Without a duration we can't seek by time. Bail with just the head —
    # behaviour matches the old single-extraction path.
    if not duration_seconds or duration_seconds <= 0 or file_size <= 0:
        return positions

    HEAD_BYTES, TAIL_BYTES, MIDDLE_SAMPLE_INTERVAL_BYTES, MIDDLE_SAMPLE_MIN_FILE_SIZE = _magnet_sample_sizes()

    # Linear byte→time map. Works well for CBR/quasi-CBR HEVC; on highly
    # VBR content the actual frame at that timestamp might be ±a few seconds
    # off, but we extract a 500-frame slice from each point so a few seconds
    # of drift is irrelevant.
    bytes_to_seconds = lambda b: duration_seconds * (b / file_size)

    if file_size >= MIDDLE_SAMPLE_MIN_FILE_SIZE:
        offset = HEAD_BYTES + MIDDLE_SAMPLE_INTERVAL_BYTES
        # Stop one interval before the tail so the seek lands inside a
        # piece that libtorrent actually downloaded.
        last_offset = file_size - TAIL_BYTES - MIDDLE_SAMPLE_INTERVAL_BYTES
        i = 1
        while offset < last_offset:
            positions.append((f"mid-{i}", bytes_to_seconds(offset)))
            offset += MIDDLE_SAMPLE_INTERVAL_BYTES
            i += 1
        # And a tail sample if there's room.
        if file_size > TAIL_BYTES * 2:
            positions.append(("tail", bytes_to_seconds(file_size - TAIL_BYTES)))

    # Cap at 8 positions so the worst case stays bounded
    # (8 × ~2 s ffmpeg + ~1 s hdr10plus_tool ≈ 24 s wall time).
    return positions[:8]


# ── Per-slice helpers ───────────────────────────────────────────────────────

# Per-slice frame cap (each ffmpeg call extracts at most this many frames).
# 500 frames @ 24 fps ≈ 21 s of content — enough to span a few scene cuts
# and capture any per-scene HDR10+ SEI.
PER_SLICE_FRAME_LIMIT = 500
# Per-slice byte cap. With UHD HEVC averaging ~1 MB/frame, 500 frames ~=
# 500 MB worst case. We cap at 300 MB which truncates the noisiest scenes
# but always catches the SEI carriers (which sit on IDR frames at the top
# of each GOP — first few frames after the seek).
PER_SLICE_BYTE_LIMIT = 300_000_000


def _extract_slice(ffmpeg_bin: str, file_path: str,
                    start_seconds: float, out_path: str,
                    timeout: int = FFMPEG_TIMEOUT_SECONDS) -> bool:
    """Use ffmpeg to copy a short HEVC slice starting at `start_seconds`.
    Returns True if the output file looks usable (≥ 1 KB)."""
    # `-ss` BEFORE `-i` does an input-side fast seek to the nearest
    # keyframe — critical here because we don't want ffmpeg decoding
    # from the start through the sparse middle.
    args = [
        ffmpeg_bin, "-y", "-v", "error",
    ]
    if start_seconds > 0.5:
        args += ["-ss", f"{start_seconds:.3f}"]
    args += [
        "-i", file_path,
        "-map", "0:v:0", "-an", "-sn", "-dn",
        "-bsf:v", "hevc_mp4toannexb",
        "-c", "copy",
        "-frames:v", str(PER_SLICE_FRAME_LIMIT),
        "-fs", str(PER_SLICE_BYTE_LIMIT),
        "-f", "hevc",
        out_path,
    ]
    result = run_command(args, timeout=timeout)
    if command_failed(result):
        return False
    return os.path.isfile(out_path) and os.path.getsize(out_path) >= 1024


def _scan_slice(hdr10_bin: str, hevc_path: str,
                timeout: int = HDR10PLUS_TIMEOUT_S) -> dict | None:
    """Run hdr10plus_tool against one slice. Return:
        {"frames": int, "first_scene": dict | None}  on a clean run
        None                                         on failure (caller skips)
    """
    json_path = make_temp_path(".json")
    try:
        result = run_command(
            [
                hdr10_bin, "extract",
                "-i", hevc_path,
                "-o", json_path,
                "--limit", str(HDR10PLUS_FRAME_LIMIT),
            ],
            timeout=timeout,
        )
        if command_failed(result):
            stderr = (result.stderr or "").lower() if result else ""
            # "No metadata" / "File doesn't contain dynamic metadata" (exit 1) is
            # a clean negative, not a failure.
            if "no metadata" in stderr or "doesn't contain dynamic metadata" in stderr:
                return {"frames": 0, "first_scene": None}
            return None
        if not os.path.isfile(json_path) or os.path.getsize(json_path) < 4:
            return {"frames": 0, "first_scene": None}
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            return None
        scene_info = data.get("SceneInfo") or []
        frames = len(scene_info) if isinstance(scene_info, list) else 0
        first_scene = scene_info[0] if frames and isinstance(scene_info[0], dict) else None
        return {"frames": frames, "first_scene": first_scene}
    finally:
        remove_if_exists(json_path)


# ── Reading one downloaded place of a partial (magnet) file ─────────────────
# QA round 4, review I1: a time seek cannot reach a piece from the middle of a partial file. An MKV has its seek index
# at the end, which is never downloaded; in an MP4 ffmpeg starts at the key frame before the piece and reads zeros. So
# the place is read by its bytes, from the exact ranges the torrent session holds: the complete frames found there.

PLACE_TIMEOUT_S  = 10          # one tool call on one place (tens of MB at most, so normally well under a second)
PLACES_BUDGET_S  = 60          # all places of one file together; what is left then counts as not read
PLACE_MAX_BYTES  = 64 * 1024 * 1024
FRAME_MAX_BYTES  = 16 * 1024 * 1024    # one unpacked frame; a real UHD frame stays well below this
_SETUP_MAX_BYTES = 1024 * 1024         # the codec setup of a track (normally a few hundred bytes)
_MP4_MAX_SAMPLES = 10_000_000          # more frames than any film; a larger count is a damaged index
_INDEX_MAX_BYTES = 256 * 1024 * 1024   # an MP4 index (moov) larger than this is not loaded

_EBML, _SEGMENT, _TRACKS, _CLUSTER = b"\x1a\x45\xdf\xa3", b"\x18\x53\x80\x67", b"\x16\x54\xae\x6b", b"\x1f\x43\xb6\x75"
# What may sit inside a Cluster: Timestamp, SimpleBlock, BlockGroup, Position, PrevSize, SilentTracks, CRC-32, Void.
_CLUSTER_CHILDREN = {b"\xe7", b"\xa3", b"\xa0", b"\xa7", b"\xab", b"\x58\x54", b"\xbf", b"\xec"}


class _LimitReached(Exception):
    """A place unpacks to more than this reader accepts: it could not be read fully, which says nothing about HDR10+."""


class _Stopped(Exception):
    """The time for all places is used up, or the owner cancelled or quit, in the middle of one place."""


def _no_check() -> None:
    """The default ``check``: a reader calls it in every loop, and it raises ``_Stopped`` when the scan must end."""


def _ebml_element(buf: bytes, at: int) -> tuple[bytes, int | None, int] | None:
    """(id, size or None when unknown, where the content starts) of the Matroska element at ``at``; None if invalid."""
    if at >= len(buf) or buf[at] < 0x10:
        return None
    id_len = 9 - buf[at].bit_length()
    p = at + id_len
    if p >= len(buf) or buf[p] == 0:
        return None
    n = 9 - buf[p].bit_length()
    if p + n > len(buf):
        return None
    size = int.from_bytes(buf[p:p + n], "big") & ((1 << (7 * n)) - 1)
    return buf[at:at + id_len], (None if size == (1 << (7 * n)) - 1 else size), p + n


def _children(buf: bytes, at: int, end: int, check: Callable[[], None] = _no_check):
    """(id, content start, content end) of the Matroska elements in ``buf[at:end]``."""
    while at < end:
        check()
        element = _ebml_element(buf, at)
        if element is None or element[1] is None or element[2] + element[1] > end:
            return
        kind, size, content = element
        yield kind, content, content + size
        at = content + size


def _hevc_setup(conf: bytes) -> tuple[bytes, int]:
    """(VPS, SPS and PPS as a plain HEVC stream, NAL length bytes) of an ``hvcC`` record."""
    params, p = bytearray(), 23
    for _ in range(conf[22]):
        count, p = int.from_bytes(conf[p + 1:p + 3], "big"), p + 3
        for _ in range(count):
            if p + 2 > len(conf):
                break
            n = int.from_bytes(conf[p:p + 2], "big")
            params += b"\0\0\0\1" + conf[p + 2:p + 2 + n]
            p += 2 + n
    return bytes(params), (conf[21] & 3) + 1


def _mkv_packing(buf: bytes, check: Callable[[], None] = _no_check) -> list[tuple[int, int, bytes]] | None:
    """How a track's bytes are packed (``ContentEncodings``), as (scope, method, stripped header) in the order to undo
    it. None when it cannot be undone here (encryption, bzip2, LZO)."""
    found = []
    for kind, a, b in _children(buf, 0, len(buf), check):
        if kind != b"\x62\x40":
            continue
        fields = {k: buf[x:y] for k, x, y in _children(buf, a, b, check)}
        packed = fields.get(b"\x50\x34", b"")
        how = {k: packed[x:y] for k, x, y in _children(packed, 0, len(packed), check)}
        order, scope, encrypted = (int.from_bytes(fields.get(k, default), "big")
                                   for k, default in ((b"\x50\x31", b"\0"), (b"\x50\x32", b"\1"), (b"\x50\x33", b"\0")))
        method = int.from_bytes(how.get(b"\x42\x54", b"\0"), "big")
        if encrypted or method not in (0, 3):                    # 0: zlib, 3: a header left out of every frame
            return None
        found.append((order, scope, method, how.get(b"\x42\x55", b"")))
    return [step[1:] for step in sorted(found, key=lambda step: -step[0])]


def _unpack(data: bytes, packing: list[tuple[int, int, bytes]], part: int, check: Callable[[], None] = _no_check) -> bytes:
    """``data`` as it was before packing. ``part``: 1 for a frame, 2 for the codec setup. Empty when it cannot be read;
    ``_LimitReached`` when it is larger than a frame can be."""
    for scope, method, header in packing:
        check()
        if scope & part:
            try:
                data = header + data if method == 3 else zlib.decompressobj().decompress(data, FRAME_MAX_BYTES + 1)
            except zlib.error:
                return b""
            if len(data) > FRAME_MAX_BYTES:
                raise _LimitReached
    return data


def _mkv_setup(src: Any, check: Callable[[], None] = _no_check) -> dict[str, Any] | None:
    """The HEVC track of an MKV from the track list before its first Cluster: ``track``, ``params``, ``nal_len`` and ``packing``."""
    at = 0
    while True:
        check()
        src.seek(at)
        element = _ebml_element(src.read(16), 0)
        if element is None or (at == 0 and element[0] != _EBML):
            return None
        kind, size, content = element
        if kind == _SEGMENT:
            at += content
            continue
        if kind == _CLUSTER or size is None:
            return None
        if kind == _TRACKS and size <= PLACE_MAX_BYTES:
            src.seek(at + content)
            tracks = src.read(size)
            for entry, a, b in _children(tracks, 0, len(tracks), check):
                fields = {k: tracks[x:y] for k, x, y in _children(tracks, a, b, check)} if entry == b"\xae" else {}
                packing = _mkv_packing(fields.get(b"\x6d\x80", b""), check)
                if packing is None:
                    continue
                if not fields.get(b"\x86", b"").startswith(b"V_MPEGH"):
                    continue
                conf = _unpack(fields.get(b"\x63\xa2", b""), packing, 2, check)
                if 23 <= len(conf) <= _SETUP_MAX_BYTES:
                    params, nal_len = _hevc_setup(conf)
                    return {"track": int.from_bytes(fields.get(b"\xd7", b""), "big"), "params": params, "nal_len": nal_len,
                            "packing": packing}
            return None
        at += content + size


def _mkv_frames(buf: bytes, track: int, check: Callable[[], None] = _no_check) -> list[bytes]:
    """The complete frames of ``track`` in the first run of valid Clusters in ``buf`` (it may start and end anywhere).
    The search only moves forward: a run without frames is never walked twice."""
    start = buf.find(_CLUSTER)
    while start >= 0:
        frames, at = [], start
        while True:
            check()
            cluster = _ebml_element(buf, at)
            if cluster is None or cluster[0] != _CLUSTER:
                break
            _kind, size, at = cluster
            stop = None if size is None else at + size
            while stop is None or at < stop:
                check()
                child = _ebml_element(buf, at)
                if child is None or child[0] not in _CLUSTER_CHILDREN or child[1] is None or child[2] + child[1] > len(buf):
                    break
                kind, content, at = child[0], child[2], child[2] + child[1]
                if kind == b"\xa0":              # BlockGroup: its Block
                    content, end = next(((x, y) for k, x, y in _children(buf, content, at, check) if k == b"\xa1"), (at, at))
                else:
                    end = at
                if kind in (b"\xa3", b"\xa0") and end - content > 4 and buf[content] == 0x80 | track:
                    frames.append(buf[content + 4:end])     # track number, 2 time bytes, flags, then the frame
        if frames:
            return frames
        start = buf.find(_CLUSTER, max(at, start + 1))
    return []


def _boxes(buf: bytes, at: int = 0, end: int | None = None, check: Callable[[], None] = _no_check):
    """(type, content start, content end) of the MP4 boxes in ``buf[at:end]``."""
    end = len(buf) if end is None else end
    while at + 8 <= end:
        check()
        size, kind, content = int.from_bytes(buf[at:at + 4], "big"), buf[at + 4:at + 8], at + 8
        if size == 1:
            size, content = int.from_bytes(buf[at + 8:at + 16], "big"), at + 16
        elif size == 0:
            size = end - at
        if size < content - at or at + size > end:
            return
        yield kind, content, at + size
        at += size


def _box(buf: bytes, span: tuple[int, int], *path: bytes, check: Callable[[], None] = _no_check) -> tuple[int, int] | None:
    for kind in path:
        found = next(((a, b) for k, a, b in _boxes(buf, *span, check) if k == kind), None)
        if found is None:
            return None
        span = found
    return span


def _u32s(buf: bytes, at: int, count: int, width: int = 4) -> list[int]:
    if count > 3 * _MP4_MAX_SAMPLES:
        raise ValueError("MP4 table too large")
    raw = buf[at:at + count * width]
    if len(raw) != count * width:
        raise ValueError("short MP4 table")
    return list(struct.unpack(f">{count}{'I' if width == 4 else 'Q'}", raw))


def _mp4_index(src: Any, file_size: int, check: Callable[[], None] = _no_check) -> dict[str, Any] | None:
    """The HEVC track's sample table: ``samples`` [(offset, size)], ``params`` (VPS/SPS/PPS) and ``nal_len``. None when the index is not there or is of another kind (a fragmented MP4)."""
    at, moov = 0, None
    while at + 8 <= file_size:
        check()
        src.seek(at)
        head = src.read(16)
        size = int.from_bytes(head[:4], "big")
        if size == 1:
            size = int.from_bytes(head[8:16], "big")
        elif size == 0:
            size = file_size - at
        if size < 8:
            return None
        if head[4:8] == b"moov":
            if size > _INDEX_MAX_BYTES:
                return None
            src.seek(at)
            moov = src.read(size)
            break
        at += size
    if moov is None:
        return None
    for kind, a, b in _boxes(moov, 8, None, check):
        stbl = _box(moov, (a, b), b"mdia", b"minf", b"stbl", check=check) if kind == b"trak" else None
        stsd = _box(moov, stbl, b"stsd", check=check) if stbl else None
        if stsd is None:
            continue
        entry = next(((x, y) for _k, x, y in _boxes(moov, stsd[0] + 8, stsd[1], check)), None)
        hvcc = _box(moov, (entry[0] + 78, entry[1]), b"hvcC", check=check) if entry else None   # 78: the fixed video entry fields
        if hvcc is None or hvcc[1] - hvcc[0] < 23:
            continue
        params, nal_len = _hevc_setup(moov[hvcc[0]:hvcc[1]])
        table = {k: x for k, x, _y in _boxes(moov, *stbl, check)}
        wide = b"co64" in table
        chunks_at = table[b"co64" if wide else b"stco"]
        chunks = _u32s(moov, chunks_at + 8, _u32s(moov, chunks_at + 4, 1)[0], 8 if wide else 4)
        fixed, count = _u32s(moov, table[b"stsz"] + 4, 2)
        if count > _MP4_MAX_SAMPLES:
            return None
        sizes = [fixed] * count if fixed else _u32s(moov, table[b"stsz"] + 12, count)
        runs = _u32s(moov, table[b"stsc"] + 8, 3 * _u32s(moov, table[b"stsc"] + 4, 1)[0])
        samples: list[tuple[int, int]] = []
        for r in range(0, len(runs), 3):
            last = runs[r + 3] - 1 if r + 3 < len(runs) else len(chunks)
            for chunk in range(runs[r] - 1, last):
                check()
                if len(samples) >= len(sizes):
                    break
                offset = chunks[chunk]
                for size in sizes[len(samples):len(samples) + runs[r + 1]]:
                    samples.append((offset, size))
                    offset += size
        if samples:
            return {"samples": samples, "params": params, "nal_len": nal_len}
    return None


def _write_frames(frames: Any, setup: dict[str, Any], out_path: str, check: Callable[[], None] = _no_check) -> bool:
    """Write frames as a plain HEVC stream. The parameter sets go first, so it need not start at a key frame. False when
    there is no frame, or when a frame is empty or not picture data (those bytes were not really downloaded).
    ``_LimitReached`` before the stream would pass ``PER_SLICE_BYTE_LIMIT``."""
    nal_len, written, size = setup["nal_len"], 0, len(setup["params"])
    with open(out_path, "wb") as out:
        out.write(setup["params"])
        for frame in frames:
            if written >= PER_SLICE_FRAME_LIMIT:
                break
            if not frame:
                return False
            p = 0
            while p < len(frame):
                check()
                n = int.from_bytes(frame[p:p + nal_len], "big")
                p += nal_len
                if n < 2 or p + n > len(frame):
                    return False
                size += 4 + n
                if size > PER_SLICE_BYTE_LIMIT:
                    raise _LimitReached
                out.write(b"\0\0\0\1" + frame[p:p + n])
                p += n
            written += 1
    return written > 0


class _PartialFile:
    """One partial file, read place by place. ``extract`` leaves a small HEVC stream for hdr10plus_tool.

    ``doubtful`` after ``extract``: this reader refused the start and ffmpeg read it instead, so some of it is damaged or
    missing. HDR10+ found there is real; finding none proves nothing."""

    def __init__(self, path: str, file_size: int, check: Callable[[], None] = _no_check):
        self.path, self.file_size, self.check, self.doubtful = path, file_size, check, False
        self.ext = os.path.splitext(path)[1].lower()
        self._setup: Any = False                # read once, on the first place

    def extract(self, ffmpeg_bin: str, start: int, end: int, out_path: str) -> bool:
        self.doubtful = False
        end = min(end, start + PLACE_MAX_BYTES)
        if end <= start:
            return False
        with open(self.path, "rb") as src:
            if self.ext in (".mkv", ".mp4"):
                if self._setup is False:
                    self._setup = (_mkv_setup(src, self.check) if self.ext == ".mkv"
                                   else _mp4_index(src, self.file_size, self.check))
                if self._setup is None and start > 0:
                    return False
            if self.ext == ".mp4":
                def frames():
                    for offset, size in self._setup["samples"]:
                        self.check()
                        if size > FRAME_MAX_BYTES:
                            raise _LimitReached
                        if offset >= start and offset + size <= end:
                            src.seek(offset)
                            yield src.read(size)
                if self._setup is not None and _write_frames(frames(), self._setup, out_path, self.check):
                    return True
                if start > 0:
                    return False
                # An index this reader does not know, or a frame it refuses: ffmpeg may still read the start.
                self.doubtful = self._setup is not None
                return _extract_slice(ffmpeg_bin, self.path, 0.0, out_path, timeout=PLACE_TIMEOUT_S)
            src.seek(start)
            data = src.read(end - start)
        if self.ext == ".mkv":
            found = _mkv_frames(data, self._setup["track"], self.check) if self._setup else []
            if found and _write_frames((_unpack(f, self._setup["packing"], 1, self.check) for f in found), self._setup, out_path, self.check):
                return True
            if start > 0:
                return False
            self.doubtful = self._setup is not None
        # .ts, .m2ts and plain HEVC can be read from anywhere: the downloaded bytes as they are. So can the start of an
        # MKV whose track this reader does not know (for example LZO packing) or that holds a frame it refuses.
        part = make_temp_path(self.ext)
        try:
            with open(part, "wb") as dst:
                dst.write(data)
            return _extract_slice(ffmpeg_bin, part, 0.0, out_path, timeout=PLACE_TIMEOUT_S)
        finally:
            remove_if_exists(part)


def scan_hdr10_plus(file_path: str,
                     duration_seconds: float | None = None,
                     read_all: bool = False,
                     places: list[tuple[str, int, int]] | None = None,
                     real_size: int | None = None,
                     cancelled: Callable[[], bool] | None = None) -> dict[str, Any]:
    """Run ffmpeg + hdr10plus_tool against `file_path` at multiple time
    positions. Return a report dict.

    Args:
        file_path:        the probe file (head-only for MKV, head+tail for MP4)
                          or a fully-local file for non-magnet analyses.
        duration_seconds: optional duration hint, used to compute the
                          time positions for `-ss` seek. When omitted, only
                          the head is scanned (matches the old behaviour).
        read_all:         the owner asked for the Deep HDR10+ scan (QA round 4, B2): read every planned place
                          instead of stopping at the first one with HDR10+ (up to 500 frames each).
        places:           a partial magnet file: the places its download planned, as (label, start, end) in bytes of
                          the film, holding only what really arrived (start == end when nothing did). They replace the
                          time plan, and each is read by its bytes.
        real_size:        with `places`: the film's real size (a partial file on disk can be shorter).
        cancelled:        true when the owner cancelled or quit; asked between places and all through each one.

    Always returns a dict with `status`, `headline`, `details`, `frames`,
    `confirmed`, plus `slices_scanned` and `slices_with_hdr10_plus` so the
    UI tool-report panel can show where the confirmation came from. Never
    raises — failure modes are encoded in `status`.
    """
    ffmpeg_bin = resolve_tool("ffmpeg")
    hdr10_bin  = _resolve_hdr10plus_tool()
    if not ffmpeg_bin or not hdr10_bin:
        missing = ", ".join(
            n for n, p in [("ffmpeg", ffmpeg_bin), ("hdr10plus_tool", hdr10_bin)] if not p
        )
        return {
            "status":    "unavailable",
            "headline":  f"HDR10+ scan skipped — {missing} not installed.",
            "details":   [],
            "frames":    0,
            "confirmed": False,
            "slices_scanned": 0,
            "slices_with_hdr10_plus": 0,
        }

    try:
        file_size = os.path.getsize(file_path)
    except OSError:
        file_size = 0

    began = time.monotonic()

    def check() -> None:
        if (cancelled is not None and cancelled()) or time.monotonic() - began > PLACES_BUDGET_S:
            raise _Stopped

    if places is not None:
        partial = _PartialFile(file_path, real_size or file_size, check)
        positions: list[tuple[str, Any]] = [(label, (start, end)) for label, start, end in places]
        logger.info("HDR10+ scan plan for a partial file: %s", places)
    else:
        partial = None
        positions = list(_build_slice_positions(file_size, duration_seconds))
        logger.info("HDR10+ scan plan for %s: %d slice(s) at %s",
                     file_path, len(positions),
                     [f"{lbl}@{t:.1f}s" for lbl, t in positions])

    total_frames           = 0
    slices_scanned         = 0
    slices_with_metadata   = 0
    extract_failures       = 0
    scan_failures          = 0
    consecutive_failures   = 0
    first_confirmed_scene  : dict | None = None
    first_confirmed_label  : str  | None = None
    confirmed_locations    : list[str]   = []
    places_checked         : list[str]   = []
    places_found           : list[str]   = []
    stop_reason            = "all_planned_scanned"

    # If interior extractions keep failing, the middle pieces simply aren't on
    # disk (common: partial magnet probe, or deep scan on a release with no
    # downloaded middle). Bail after this many consecutive extraction failures
    # rather than grinding through all 8 positions at ~45 s each — that runaway
    # was pushing analyze_file past its 6-min ceiling and silently dropping the
    # whole file. The head is always position 0, so a real HDR10+ release still
    # confirms before we ever hit this.
    MAX_CONSECUTIVE_EXTRACT_FAILURES = 2

    for label, start in positions:
        if (cancelled is not None and cancelled()) or (partial is not None and time.monotonic() - began > PLACES_BUDGET_S):
            stop_reason = "extraction_failed"
            break
        slice_path = make_temp_path(".hevc")
        try:
            extracted = (partial.extract(ffmpeg_bin, *start, slice_path) if partial is not None
                         else _extract_slice(ffmpeg_bin, file_path, start, slice_path))
            if not extracted:
                extract_failures += 1
                if partial is not None:
                    continue                    # quick to find out, and the other places may still be there
                consecutive_failures += 1
                if consecutive_failures >= MAX_CONSECUTIVE_EXTRACT_FAILURES:
                    logger.info("hdr10plus: %d consecutive extraction failures — "
                                "interior pieces unavailable; stopping scan early.",
                                consecutive_failures)
                    stop_reason = "extraction_failed"
                    break
                continue
            consecutive_failures = 0

            slice_result = (_scan_slice(hdr10_bin, slice_path, timeout=PLACE_TIMEOUT_S) if partial is not None
                            else _scan_slice(hdr10_bin, slice_path))
            if slice_result is None or (partial is not None and partial.doubtful and slice_result["frames"] == 0):
                scan_failures += 1
                continue

            slices_scanned += 1
            places_checked.append(label)
            frames = slice_result["frames"]
            total_frames += frames
            if frames > 0:
                slices_with_metadata += 1
                places_found.append(label)
                confirmed_locations.append(f"{label} (+{frames}f)")
                if first_confirmed_scene is None:
                    first_confirmed_scene = slice_result["first_scene"]
                    first_confirmed_label = label
                # Early exit on the FIRST confirming slice keeps the common
                # "HDR10+ announced in the head" case fast (≈ 4 s total).
                # Mid/tail slices only get scanned when the head didn't, unless the Deep scan asked for every place.
                if not read_all:
                    stop_reason = "first_match"
                    break
        except _Stopped:
            extract_failures += 1
            stop_reason = "extraction_failed"
            break
        except _LimitReached:
            logger.warning("hdr10plus slice %s unpacks to more than the limit; it counts as not read", label)
            extract_failures += 1
        except Exception as exc:  # noqa: BLE001
            logger.exception("hdr10plus slice %s @ %s failed", label, start)
            scan_failures += 1
        finally:
            remove_if_exists(slice_path)

    # ── Build the report ────────────────────────────────────────────────
    common: dict[str, Any] = {
        "slices_scanned":         slices_scanned,
        "slices_with_hdr10_plus": slices_with_metadata,
        # Honest coverage (QA round 3, N07): how many slices were planned, why the scan
        # stopped, and the per-slice frame cap, so a short sample is never shown as the film.
        "slices_planned":         len(positions),
        "stop_reason":            stop_reason,
        "frames_per_slice_limit": PER_SLICE_FRAME_LIMIT,
        # QA round 4, B2: which places were planned, read and had HDR10+ ("head", "mid-1", "tail"), and the Deep outcome
        # (None when Deep was not asked for): "all_places" only when every planned place was really read.
        "places_planned":         [label for label, _where in positions],
        "places_checked":         places_checked,
        "places_found":           places_found,
        "deep":                   None if not read_all else ("all_places" if len(places_checked) == len(positions)
                                                             else "some_places"),
    }
    coverage_line = {
        "first_match": (f"Stopped after the first slice with HDR10+ data (up to {PER_SLICE_FRAME_LIMIT} "
                        f"frames per slice); the rest of the film was not scanned."),
        "all_planned_scanned": (f"All {len(positions)} planned slice(s) were read (up to {PER_SLICE_FRAME_LIMIT} "
                                f"frames each); the film between them was not scanned."
                                if slices_scanned == len(positions) else
                                f"Only {slices_scanned} of {len(positions)} planned slice(s) were read "
                                f"(up to {PER_SLICE_FRAME_LIMIT} frames each); the rest of the film was not scanned."),
        "extraction_failed": ("Stopped early because later parts of the file could not be read; "
                              "the rest of the film was not scanned."),
    }[stop_reason]

    if total_frames > 0:
        details: list[str] = [
            f"Found HDR10+ across {total_frames} frame(s) in slice "
            f"'{first_confirmed_label}'." if slices_with_metadata == 1 else
            f"Found HDR10+ across {total_frames} frame(s) in {slices_with_metadata} of {slices_scanned} slices read.",
        ]
        if first_confirmed_scene:
            if isinstance(first_confirmed_scene.get("AverageMaxRGB"), (int, float)):
                details.append(f"First frame AvgMaxRGB: {first_confirmed_scene['AverageMaxRGB']}")
            if isinstance(first_confirmed_scene.get("MaxScl"), list) and first_confirmed_scene["MaxScl"]:
                details.append(f"MaxScl: {first_confirmed_scene['MaxScl']}")
        details.append(coverage_line)
        return dict(common, status="confirmed",
                    headline=f"HDR10+ confirmed by hdr10plus_tool ({total_frames} frames).",
                    details=details, frames=total_frames, confirmed=True)

    # No frames found in anything we successfully scanned.
    if slices_scanned > 0:
        details = [
            f"Scanned {slices_scanned} slice(s); no HDR10+ frames present.",
            coverage_line,
        ]
        if extract_failures or scan_failures:
            details.append(
                f"({extract_failures} extraction failure(s), {scan_failures} scan failure(s))"
            )
        return dict(common, status="negative",
                    headline=f"hdr10plus_tool scanned {slices_scanned} slice(s) — no HDR10+ metadata.",
                    details=details, frames=0, confirmed=False)

    # Nothing scanned cleanly — everything either failed to extract or to
    # scan. Inconclusive.
    return dict(common, status="error",
                headline="HDR10+ scan inconclusive — all slice extractions or scans failed.",
                details=[f"{extract_failures} extraction failure(s), "
                          f"{scan_failures} scan failure(s) "
                          f"across {len(positions)} planned slice(s)."],
                frames=0, confirmed=False)


# The single-slice extraction body that lived here through earlier
# revisions was replaced by `scan_hdr10_plus` above. If you need to look
# at the old shape, see commit history (git blame on this file).
