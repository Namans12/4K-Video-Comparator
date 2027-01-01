#!/usr/bin/env python
"""
Genuine Dolby Vision / HDR10+ test-clip generator for the HDR-format end-to-end tests.

Everything is built from ONE deterministic source (the same lavfi expression as
tools/make_test_clips.py) encoded twice with x265:

    ref   : 10-bit, CRF 16, HDR10 static metadata (BT.2020 / PQ / mastering display / MaxCLL)
    heavy : 10-bit, CRF 40 (the same, heavily compressed)

and then the *same* two elementary streams are re-labelled with different dynamic-range
metadata, so that clips of different formats carry IDENTICAL pixels:

    hdr10_ref / hdr10_heavy         plain HDR10 (the baseline)
    dv81_ref / dv81_heavy           HDR10 base layer + Dolby Vision profile 8.1 RPU on every frame
                                    (dovi_tool generate + inject-rpu) AND a DV configuration record
                                    in the container
    hdr10plus_ref / hdr10plus_heavy HDR10 + HDR10+ (SMPTE ST 2094-40) SEI on every frame
                                    (hdr10plus_tool inject)
    dv81_rpu_stripped               container still says "Dolby Vision 8.1, RPU present" but every
                                    RPU NAL was removed from the bitstream (damaged DV)
    hdr10plus_stripped              HDR10+ SEI removed again (plain HDR10, "HDR10+ lost")
    hdr10plus_partial               HDR10+ SEI on only the first third of the frames (damaged HDR10+)

What was found to work (see ``describe_findings()`` / the test-suite docstring):

* The raw HEVC elementary stream is encoded with ``bframes=0``: ffmpeg cannot synthesise
  presentation timestamps for a raw stream with B-frames, so ``-c copy`` into a container
  fails ("Can't write packet with unknown timestamp").  With bframes=0 ``-r <fps> -i x.hevc``
  works.
* MediaInfo (the library the app uses) does NOT detect Dolby Vision from RPU NAL units alone;
  it needs the DOVIDecoderConfigurationRecord in the container.  The app itself additionally
  requires ffprobe to report a "DOVI configuration record" side-data entry before it will
  extract any RPU (dolby_vision_analyzer._probe_dv_signaling).  ffmpeg cannot create that
  record from a raw stream, and neither mkvmerge nor MP4Box is installed, so
  ``mp4_add_dv_config()`` below inserts a ``dvvC`` box (24-byte record) into the ``hvc1``
  sample entry of an ffmpeg-written MP4 (moov-at-end, so no chunk offsets move); a stream-copy
  MP4 -> MKV with ffmpeg then carries the record into Matroska (BlockAdditionMapping).
* HDR10+ needs only ``hdr10plus_tool inject`` with a JSON in its own schema (needs the fields
  ``JSONInfo, ToolInfo, SceneInfo[].{BezierCurveData, LuminanceParameters, NumberOfWindows,
  TargetedSystemDisplayMaximumLuminance, SceneId, SceneFrameIndex, SequenceFrameIndex},
  SceneInfoSummary``; Bezier anchors are in 1/1024 units).

Output goes to ``$VC_HDRFMT_CLIP_DIR`` (default: scratchpad/hdr_fmt_clips); a ``manifest.json``
lists every clip with the tool commands used and (with ``--probe-app``) what the app's own
MetadataExtractor reports for it.

Usage:
    python tools/make_hdr_format_clips.py                       # 1080p x 6 s
    python tools/make_hdr_format_clips.py --size 640x360 --duration 2 --quick   # dev clips
    python tools/make_hdr_format_clips.py --also-2160 --probe-app
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

TOOLS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TOOLS_DIR.parent

DEFAULT_CLIP_DIR = (
    r"C:\Users\naman\AppData\Local\Temp\claude\C--Users-naman-Desktop-Video---Claude2"
    r"\28622235-de03-4b12-ac81-e068a0efc253\scratchpad\hdr_fmt_clips"
)


# --------------------------------------------------------------------------- #
# reuse of the SDR/HDR10 generator (source expression, ffmpeg discovery, HDR x265 params)
# --------------------------------------------------------------------------- #
def _load_mtc():
    spec = importlib.util.spec_from_file_location("make_test_clips_for_hdrfmt", TOOLS_DIR / "make_test_clips.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


_MTC = None


def mtc():
    global _MTC
    if _MTC is None:
        _MTC = _load_mtc()
    return _MTC


def clip_dir() -> Path:
    return Path(os.environ.get("VC_HDRFMT_CLIP_DIR") or DEFAULT_CLIP_DIR)


def find_tool(name: str) -> Optional[str]:
    """Locate dovi_tool / hdr10plus_tool / mediainfo."""
    exe = shutil.which(name)
    if exe:
        return exe
    extra = {"dovi_tool": [r"C:\dovi_tool"], "hdr10plus_tool": [r"C:\hdr10plustool", r"C:\hdr10plus_tool"],
             "mediainfo": [r"C:\Program Files\MediaInfoCLI", r"C:\Program Files\MediaInfo"]}.get(name, [])
    for d in extra:
        for suffix in (".exe", ""):
            cand = Path(d) / (name + suffix)
            if cand.is_file():
                return str(cand)
    return None


def tools_available() -> Dict[str, Optional[str]]:
    return {"ffmpeg": mtc().find_ffmpeg() if mtc().have_encoder("libx265") else None,
            "dovi_tool": find_tool("dovi_tool"), "hdr10plus_tool": find_tool("hdr10plus_tool"),
            "mediainfo": find_tool("mediainfo")}


def missing_tools() -> List[str]:
    return [k for k, v in tools_available().items() if k != "mediainfo" and not v]


def _run(cmd: List[str], log=print, what: str = "", timeout: int = 3600) -> subprocess.CompletedProcess:
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, timeout=timeout,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"{what or cmd[0]} failed (rc={r.returncode}): {' '.join(map(str, cmd))}\n"
                           f"{(r.stdout or '')[-800:]}\n{(r.stderr or '')[-1500:]}")
    return r


# --------------------------------------------------------------------------- #
# Dolby Vision container record
# --------------------------------------------------------------------------- #
def dv_level(width: int, height: int, fps: float) -> int:
    """Dolby Vision level id from pixel rate (Dolby's table: 1=720p24 ... 6=2160p24 ... 9=2160p60)."""
    pr = width * height * fps
    bins = [(1280 * 720 * 24.5, 1), (1280 * 720 * 30.5, 2), (1920 * 1080 * 24.5, 3), (1920 * 1080 * 30.5, 4),
            (1920 * 1080 * 60.5, 5), (3840 * 2160 * 24.5, 6), (3840 * 2160 * 30.5, 7), (3840 * 2160 * 48.5, 8),
            (3840 * 2160 * 60.5, 9)]
    for limit, lvl in bins:
        if pr <= limit:
            return lvl
    return 10


def dv_config_box(profile: int, level: int, compat_id: int, rpu: bool = True, el: bool = False,
                  bl: bool = True) -> bytes:
    """``dvcC`` (profile <= 7) / ``dvvC`` (profile > 7) box holding a DOVIDecoderConfigurationRecord."""
    flags = (profile << 9) | (level << 3) | (int(rpu) << 2) | (int(el) << 1) | int(bl)
    payload = bytes([1, 0]) + struct.pack(">H", flags) + struct.pack(">I", compat_id << 28) + bytes(16)
    assert len(payload) == 24
    return struct.pack(">I", 8 + len(payload)) + (b"dvcC" if profile <= 7 else b"dvvC") + payload


def _boxes(buf: bytes, start: int, end: int):
    p = start
    while p + 8 <= end:
        size, = struct.unpack(">I", buf[p:p + 4])
        typ = buf[p + 4:p + 8]
        if size == 0:
            size = end - p
        if size < 8:
            raise ValueError(f"corrupt MP4 box at {p}")
        yield p, size, typ
        p += size


def mp4_add_dv_config(src: Path, dst: Path, box: bytes) -> None:
    """Insert ``box`` (dvvC/dvcC) as the last child of the first video sample entry of an MP4.

    Requires moov AFTER mdat (ffmpeg's default without +faststart) so that no stco/co64 chunk
    offset has to be rewritten; only the sizes of the containing boxes are patched.
    """
    buf = bytearray(Path(src).read_bytes())
    top = list(_boxes(buf, 0, len(buf)))
    mdat_pos = next((p for p, _, t in top if t == b"mdat"), None)
    moov = next(((p, s) for p, s, t in top if t == b"moov"), None)
    if moov is None or mdat_pos is None or moov[0] < mdat_pos:
        raise ValueError("expected an MP4 with moov after mdat (write it without +faststart)")
    chain: List[Tuple[int, int]] = [moov]            # (position, size) of every ancestor to grow
    start, end = moov[0] + 8, moov[0] + moov[1]
    for want in (b"trak", b"mdia", b"minf", b"stbl", b"stsd"):
        found = None
        for p, s, t in _boxes(buf, start, end):
            if t == want:
                found = (p, s)
                break
        if found is None:
            raise ValueError(f"box {want!r} not found")
        chain.append(found)
        start, end = found[0] + 8, found[0] + found[1]
        if want == b"stsd":
            start += 8                                # version/flags + entry_count
    entry_p, entry_s, entry_t = next(_boxes(buf, start, end))
    if entry_t not in (b"hvc1", b"hev1", b"dvh1", b"dvhe"):
        raise ValueError(f"unexpected sample entry {entry_t!r}")
    chain.append((entry_p, entry_s))
    insert_at = entry_p + entry_s
    buf[insert_at:insert_at] = box
    for p, s in chain:
        struct.pack_into(">I", buf, p, s + len(box))
    Path(dst).write_bytes(bytes(buf))


# --------------------------------------------------------------------------- #
# metadata authoring
# --------------------------------------------------------------------------- #
def shot_plan(nframes: int, n_shots: int = 4) -> List[Tuple[int, int]]:
    n_shots = max(1, min(n_shots, nframes))
    base = nframes // n_shots
    shots, s = [], 0
    for i in range(n_shots):
        d = base if i < n_shots - 1 else nframes - s
        shots.append((s, d))
        s += d
    return shots


def write_dv_config(path: Path, nframes: int) -> None:
    """dovi_tool generator config: profile 8.1 content, dynamic L1 per shot, an L2 trim, L6 static."""
    l1 = [(0, 2800, 1100), (10, 3300, 1400), (0, 2400, 900), (5, 3000, 1250)]
    shots = []
    for i, (start, dur) in enumerate(shot_plan(nframes, 4)):
        mn, mx, av = l1[i % len(l1)]
        shots.append({"start": start, "duration": dur,
                      "metadata_blocks": [{"Level1": {"min_pq": mn, "max_pq": mx, "avg_pq": av}}]})
    cfg = {
        "cm_version": "V29", "length": nframes,
        "level6": {"max_display_mastering_luminance": 1000, "min_display_mastering_luminance": 1,
                   "max_content_light_level": 1000, "max_frame_average_light_level": 400},
        "default_metadata_blocks": [{"Level2": {"target_display_index": 1, "trim_slope": 2048,
                                                "trim_offset": 2048, "trim_power": 2048,
                                                "trim_chroma_weight": 2048, "trim_saturation_gain": 2048,
                                                "ms_weight": 2048}}],
        "shots": shots,
    }
    Path(path).write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def write_hdr10plus_json(path: Path, nframes: int, n_scenes: int = 4) -> None:
    """Minimal valid hdr10plus_tool JSON (profile B: 1 window + Bezier tone curve), dynamic per scene."""
    scenes = shot_plan(nframes, n_scenes)
    infos = []
    for sid, (start, dur) in enumerate(scenes):
        peak = [3500, 4500, 3000, 4000][sid % 4]
        for f in range(dur):
            infos.append({
                "BezierCurveData": {"Anchors": [102, 205, 307, 410, 512, 614, 717, 819, 921],
                                    "KneePointX": 100 * (sid + 1), "KneePointY": 50 * (sid + 1)},
                "LuminanceParameters": {
                    "AverageRGB": 1000 + 100 * sid,
                    "LuminanceDistributions": {"DistributionIndex": [1, 5, 10, 25, 50, 75, 90, 95, 99],
                                               "DistributionValues": [10, 50, 100, 300, 800, 1500, 2500, 3200, peak]},
                    "MaxScl": [peak, peak, peak]},
                "NumberOfWindows": 1, "TargetedSystemDisplayMaximumLuminance": 400,
                "SceneId": sid, "SceneFrameIndex": f, "SequenceFrameIndex": start + f})
    doc = {"JSONInfo": {"HDR10plusProfile": "B", "Version": "1.0"},
           "ToolInfo": {"Tool": "make_hdr_format_clips", "Version": "1.0"},
           "SceneInfo": infos,
           "SceneInfoSummary": {"SceneFirstFrameIndex": [s for s, _ in scenes],
                                "SceneFrameNumbers": [d for _, d in scenes]}}
    Path(path).write_text(json.dumps(doc), encoding="utf-8")


# --------------------------------------------------------------------------- #
# base encodes
# --------------------------------------------------------------------------- #
def quick_source(w: int, h: int, duration: float) -> str:
    """Small, cheap, deterministic source for development runs (not used by the real tests)."""
    r = mtc().FPS_STR
    return (f"testsrc2=s={w}x{h}:r={r}:d={duration:.3f},format=yuv420p10le,"
            f"noise=alls=6:allf=t:all_seed=11,format=yuv420p10le[src]")


HLG_X265 = ("repeat-headers=1:colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc:range=limited")


def encode_base(out_hevc: Path, w: int, h: int, duration: float, crf: int, preset: str = "fast",
                quick: bool = False, log=print, transfer: str = "pq") -> float:
    """HDR10 (or HLG) 10-bit raw HEVC elementary stream (bframes=0, see module docstring)."""
    m = mtc()
    use_zscale = m.have_filter("zscale")
    if quick:
        graph = quick_source(w, h, duration)
        chain = []
    else:
        graph = m.source_graph(duration)
        chain = [] if (w, h) == (m.MASTER_W, m.MASTER_H) else [f"scale={w}:{h}:flags=lanczos"]
    if use_zscale:
        t = "arib-std-b67" if transfer == "hlg" else "smpte2084"
        chain.append(f"zscale=rin=tv:pin=bt709:tin=bt709:min=bt709:p=bt2020:t={t}:m=bt2020nc:r=tv:npl=203")
    chain.append("format=yuv420p10le")
    graph = graph + ";[src]" + ",".join(chain) + "[out]"
    cmd = [m.find_ffmpeg(), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
           "-filter_complex", graph, "-map", "[out]", "-an", "-r", m.FPS_STR,
           "-c:v", "libx265", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p10le",
           "-x265-params", m.x265_params("bframes=0:" + (HLG_X265 if transfer == "hlg" else m.HDR_X265)),
           "-color_primaries", "bt2020", "-color_trc", "arib-std-b67" if transfer == "hlg" else "smpte2084",
           "-colorspace", "bt2020nc", "-color_range", "tv",
           "-f", "hevc", str(out_hevc)]
    t0 = time.time()
    _run(cmd, what=f"x265 encode crf{crf}")
    dt = time.time() - t0
    log(f"  base {out_hevc.name:<22} {out_hevc.stat().st_size / 1e6:8.2f} MB  {dt:6.1f}s")
    return dt


def count_packets(hevc: Path) -> int:
    m = mtc()
    r = _run([m.find_ffprobe(), "-v", "error", "-count_packets", "-select_streams", "v:0",
              "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(hevc)], what="ffprobe count")
    return int(r.stdout.strip().split(",")[0])


def mux(hevc: Path, out: Path, fmt: str = "matroska", extra: Optional[List[str]] = None) -> None:
    m = mtc()
    cmd = [m.find_ffmpeg(), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
           "-r", m.FPS_STR, "-i", str(hevc), "-c", "copy"] + (extra or []) + ["-f", fmt, str(out)]
    _run(cmd, what=f"ffmpeg mux {out.name}")


def ffprobe_side_data(path: Path) -> dict:
    """Stream-level side data as ffprobe reports it (this is what dolby_vision_analyzer looks at)."""
    m = mtc()
    try:
        r = _run([m.find_ffprobe(), "-v", "error", "-select_streams", "v:0", "-show_entries",
                  "stream=codec_tag_string:stream_side_data", "-of", "json", str(path)], what="ffprobe side data")
        st = (json.loads(r.stdout).get("streams") or [{}])[0]
        return {"codec_tag": st.get("codec_tag_string"),
                "side_data": [{k: v for k, v in sd.items()} for sd in st.get("side_data_list", [])]}
    except Exception as exc:
        return {"error": repr(exc)}


def mediainfo_hdr(path: Path) -> dict:
    """MediaInfo CLI view of the HDR fields (independent of pymediainfo's bundled library)."""
    exe = find_tool("mediainfo")
    if not exe:
        return {}
    try:
        r = subprocess.run([exe, "--Output=JSON", str(path)], capture_output=True, text=True, timeout=120)
        tracks = json.loads(r.stdout)["media"]["track"]
        v = next(t for t in tracks if t.get("@type") == "Video")
        return {k: v[k] for k in v if k.startswith("HDR_") or k in ("transfer_characteristics", "colour_primaries")}
    except Exception as exc:
        return {"error": repr(exc)}


# --------------------------------------------------------------------------- #
# building the clip family
# --------------------------------------------------------------------------- #
# name -> (description, base ("ref"/"heavy"), kind)
CLIPS: Dict[str, Tuple[str, str, str]] = {
    "hdr10_ref": ("HDR10, CRF16 (baseline)", "ref", "hdr10"),
    "hdr10_heavy": ("HDR10, CRF40", "heavy", "hdr10"),
    "dv81_ref": ("hdr10_ref pixels + Dolby Vision 8.1 RPU + DV config record", "ref", "dv81"),
    "dv81_heavy": ("hdr10_heavy pixels + Dolby Vision 8.1 RPU + DV config record", "heavy", "dv81"),
    "hdr10plus_ref": ("hdr10_ref pixels + HDR10+ dynamic metadata", "ref", "hdr10plus"),
    "hdr10plus_heavy": ("hdr10_heavy pixels + HDR10+ dynamic metadata", "heavy", "hdr10plus"),
    "dv81_rpu_stripped": ("dv81_ref with every RPU removed but the container still claiming DV 8.1",
                          "ref", "dv81_stripped"),
    "hdr10plus_stripped": ("hdr10plus_ref with the HDR10+ SEI removed again", "ref", "hdr10plus_stripped"),
    "hdr10plus_partial": ("HDR10+ SEI on the first third of the frames only", "ref", "hdr10plus_partial"),
    # optional (with_dv84=True): HLG base layer, different pixels from the PQ family
    "hlg_ref": ("HLG, CRF16 (optional)", "hlg", "hlg"),
    "dv84_ref": ("hlg_ref pixels + Dolby Vision 8.4 RPU (optional)", "hlg", "dv84"),
}
OPTIONAL_CLIPS = ("hlg_ref", "dv84_ref")
# pixel-identical groups (same elementary-stream pixels, different dynamic-range labelling)
IDENTICAL_PIXELS = {"ref": ["hdr10_ref", "dv81_ref", "hdr10plus_ref", "dv81_rpu_stripped", "hdr10plus_stripped",
                            "hdr10plus_partial"],
                    "heavy": ["hdr10_heavy", "dv81_heavy", "hdr10plus_heavy"],
                    "hlg": ["hlg_ref", "dv84_ref"]}


def _build_dv(base: Path, nframes: int, w: int, h: int, work: Path, out: Path, strip: bool, log,
              profile: str = "8.1") -> dict:
    m = mtc()
    dovi = find_tool("dovi_tool")
    info: dict = {}
    cfg, rpu = work / "dv_cfg.json", work / f"rpu_{profile}.bin"
    if not rpu.exists():
        write_dv_config(cfg, nframes)
        _run([dovi, "generate", "-j", cfg, "-p", profile, "-o", rpu], what="dovi_tool generate")
    stem = out.stem
    dv_hevc = work / f"{stem}.dv.hevc"
    _run([dovi, "inject-rpu", "-i", base, "--rpu-in", rpu, "-o", dv_hevc], what="dovi_tool inject-rpu")
    src = dv_hevc
    if strip:
        stripped = work / f"{stem}.stripped.hevc"
        _run([dovi, "remove", dv_hevc, "-o", stripped], what="dovi_tool remove")
        src = stripped
        info["rpu_removed"] = True
    mp4_plain, mp4_dv = work / f"{stem}.plain.mp4", work / f"{stem}.dv.mp4"
    mux(src, mp4_plain, "mp4", ["-tag:v", "hvc1"])
    mp4_add_dv_config(mp4_plain, mp4_dv,
                      dv_config_box(8, dv_level(w, h, 24000 / 1001), compat_id=4 if profile == "8.4" else 1,
                                    rpu=True, el=False, bl=True))
    # MP4 -> MKV stream copy: ffmpeg converts the dvvC box into a Matroska DV BlockAdditionMapping
    mux_cmd = [m.find_ffmpeg(), "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", str(mp4_dv),
               "-c", "copy", "-f", "matroska", str(out)]
    _run(mux_cmd, what="ffmpeg mp4->mkv")
    sd = ffprobe_side_data(out)
    info["ffprobe_dovi_config"] = [s for s in sd.get("side_data", [])
                                   if "dovi" in str(s.get("side_data_type", "")).lower()]
    if not info["ffprobe_dovi_config"]:
        # Matroska lost the record: keep the MP4 (which has it) as the deliverable
        log(f"  WARNING: ffmpeg dropped the DV record in MKV for {out.name}; using MP4 instead")
        final = out.with_suffix(".mp4")
        shutil.copyfile(mp4_dv, final)
        out.unlink(missing_ok=True)
        info["container"] = "mp4"
        info["path_override"] = str(final)
        info["ffprobe_dovi_config"] = [s for s in ffprobe_side_data(final).get("side_data", [])
                                       if "dovi" in str(s.get("side_data_type", "")).lower()]
    else:
        info["container"] = "mkv"
    for f in (dv_hevc, mp4_plain, mp4_dv):
        f.unlink(missing_ok=True)
    return info


def _split_annexb(data: bytes) -> List[bytes]:
    """Annex-B byte stream -> list of NAL units (without start codes)."""
    nals, i, n = [], 0, len(data)
    starts = []
    while True:
        j = data.find(b"\x00\x00\x01", i)
        if j < 0:
            break
        starts.append(j)
        i = j + 3
    for k, st in enumerate(starts):
        end = starts[k + 1] if k + 1 < len(starts) else n
        nal = data[st + 3:end]
        nals.append(nal.rstrip(b"\x00") if k + 1 < len(starts) else nal)
    return nals


def _is_hdr10plus_sei(nal: bytes) -> bool:
    """Prefix SEI (type 39) carrying an ITU-T T.35 / Samsung HDR10+ (ST 2094-40) message."""
    if (nal[0] >> 1) & 0x3F != 39 or len(nal) < 12 or nal[2] != 4:
        return False
    i = 3
    while i < len(nal) and nal[i] == 0xFF:
        i += 1
    return nal[i + 1:i + 7] == bytes([0xB5, 0x00, 0x3C, 0x00, 0x01, 0x04])


def strip_nals_from_frame(src: Path, dst: Path, n_keep: int, what: str) -> int:
    """Copy an Annex-B HEVC stream, dropping the HDR10+ SEI ("hdr10plus") or the DV RPU ("rpu")
    of every frame with index >= n_keep.  Returns how many NALs were dropped."""
    nals = _split_annexb(Path(src).read_bytes())
    frame, dropped = 0, 0
    out = bytearray()
    for nal in nals:
        t = (nal[0] >> 1) & 0x3F
        if t < 32 and len(nal) > 2 and nal[2] & 0x80:      # first slice segment of a picture
            frame += 1
        drop = False
        if what == "hdr10plus" and _is_hdr10plus_sei(nal) and frame >= n_keep:
            drop = True                                    # SEI precedes its picture: idx == frame
        if what == "rpu" and t == 62 and frame - 1 >= n_keep:
            drop = True                                    # RPU follows its picture: idx == frame-1
        if drop:
            dropped += 1
            continue
        out += b"\x00\x00\x00\x01" + nal
    Path(dst).write_bytes(bytes(out))
    return dropped


def _build_hdr10plus(base: Path, nframes: int, work: Path, out: Path, mode: str) -> dict:
    h10 = find_tool("hdr10plus_tool")
    stem = out.stem
    js = work / f"{stem}.h10p.json"
    write_hdr10plus_json(js, nframes)
    injected = work / f"{stem}.inj.hevc"
    _run([h10, "inject", "-i", base, "-j", js, "-o", injected], what="hdr10plus_tool inject")
    src, info = injected, {}
    if mode == "stripped":
        stripped = work / f"{stem}.rm.hevc"
        _run([h10, "remove", injected, "-o", stripped], what="hdr10plus_tool remove")
        src = stripped
        info["hdr10plus_removed"] = True
    elif mode == "partial":
        keep = max(1, nframes // 3)
        part = work / f"{stem}.part.hevc"
        info["hdr10plus_frames"] = keep
        info["total_frames"] = nframes
        info["sei_dropped"] = strip_nals_from_frame(injected, part, keep, "hdr10plus")
        src = part
    mux(src, out)
    for f in (injected, src):
        f.unlink(missing_ok=True)
    return info


def probe_app_metadata(paths: List[Path]) -> Dict[str, dict]:
    """What the app's own MetadataExtractor (enhanced_comparator) reports, in a subprocess."""
    code = r"""
import sys, json, logging
sys.path.insert(0, sys.argv[1])
try:
    import torch  # noqa  (must precede numpy/cv2 on this machine)
except Exception:
    pass
from pathlib import Path
from enhanced_comparator import MetadataExtractor
ex = MetadataExtractor(logging.getLogger("probe"))
out = {}
for p in sys.argv[2:]:
    m = ex.extract(Path(p))
    out[p] = {"hdr_format": m.hdr_format, "color_space": m.color_space, "bit_depth": m.bit_depth,
              "codec": m.codec, "codec_family": m.codec_family, "primaries": m.color_primaries,
              "transfer": m.transfer_characteristics, "width": m.width, "height": m.height,
              "fps": m.fps, "frames": m.frame_count, "bitrate_kbps": m.bitrate_kbps}
    try:
        from pymediainfo import MediaInfo
        t = next(t for t in MediaInfo.parse(p).tracks if t.track_type == "Video")
        out[p]["pymediainfo"] = {"hdr_format": t.hdr_format, "hdr_format_commercial": t.hdr_format_commercial,
                                 "hdr_format_compatibility": t.hdr_format_compatibility,
                                 "hdr_format_profile": t.hdr_format_profile, "hdr_format_version": t.hdr_format_version,
                                 "hdr_format_settings": t.hdr_format_settings}
    except Exception as exc:
        out[p]["pymediainfo"] = {"error": repr(exc)}
print("@@JSON@@" + json.dumps(out))
"""
    r = subprocess.run([sys.executable, "-c", code, str(PROJECT_ROOT)] + [str(p) for p in paths],
                       capture_output=True, text=True, timeout=900, cwd=str(PROJECT_ROOT),
                       encoding="utf-8", errors="replace")
    for line in (r.stdout or "").splitlines():
        if line.startswith("@@JSON@@"):
            return json.loads(line[len("@@JSON@@"):])
    raise RuntimeError(f"app metadata probe failed rc={r.returncode}\n{(r.stderr or '')[-1500:]}")


def build_clips(out_dir: Optional[Path] = None, width: int = 1920, height: int = 1080, duration: float = 6.0,
                names: Optional[List[str]] = None, preset: str = "fast", quick: bool = False, force: bool = False,
                probe_app: bool = False, tag: str = "", log=print, with_dv84: bool = False) -> dict:
    """Create the clip family in ``out_dir/<tag or f'{height}p'>``; returns the manifest dict."""
    miss = missing_tools()
    if miss:
        raise RuntimeError(f"missing tools: {miss}")
    out_dir = Path(out_dir) if out_dir else clip_dir()
    sub = out_dir / (tag or f"{height}p")
    work = sub / "work"
    work.mkdir(parents=True, exist_ok=True)
    mpath = sub / "manifest.json"
    names = names or [n for n in CLIPS if with_dv84 or n not in OPTIONAL_CLIPS]
    if mpath.exists() and not force:
        try:
            old = json.loads(mpath.read_text(encoding="utf-8"))
            if (old.get("width"), old.get("height"), old.get("duration"), old.get("quick")) == \
                    (width, height, duration, quick) and all(
                    n in old["clips"] and Path(old["clips"][n]["path"]).exists() for n in names):
                return old
        except Exception:
            pass
    log(f"[hdrfmt {width}x{height} {duration}s{' quick' if quick else ''}] -> {sub}")
    bases: Dict[str, Path] = {}
    for key, crf in (("ref", 16), ("heavy", 40), ("hlg", 16)):
        if not any(CLIPS[n][1] == key for n in names):
            continue
        b = work / f"base_{key}.hevc"
        if force or not b.exists():
            encode_base(b, width, height, duration, crf, preset, quick, log, "hlg" if key == "hlg" else "pq")
        bases[key] = b
    nframes = {k: count_packets(b) for k, b in bases.items()}
    manifest = {"version": 1, "width": width, "height": height, "duration": duration, "quick": quick,
                "fps": mtc().FPS_STR, "clip_dir": str(sub), "tools": tools_available(), "clips": {},
                "identical_pixels": IDENTICAL_PIXELS, "frames": nframes}
    for name in names:
        desc, key, kind = CLIPS[name]
        out = sub / f"{name}.mkv"
        t0 = time.time()
        extra: dict = {}
        if kind in ("hdr10", "hlg"):
            mux(bases[key], out)
        elif kind == "dv84":
            extra = _build_dv(bases[key], nframes[key], width, height, work, out, False, log, "8.4")
        elif kind == "dv81":
            extra = _build_dv(bases[key], nframes[key], width, height, work, out, False, log)
        elif kind == "dv81_stripped":
            extra = _build_dv(bases[key], nframes[key], width, height, work, out, True, log)
        elif kind == "hdr10plus":
            extra = _build_hdr10plus(bases[key], nframes[key], work, out, "full")
        elif kind == "hdr10plus_stripped":
            extra = _build_hdr10plus(bases[key], nframes[key], work, out, "stripped")
        elif kind == "hdr10plus_partial":
            extra = _build_hdr10plus(bases[key], nframes[key], work, out, "partial")
        path = Path(extra.pop("path_override", out))
        entry = {"path": str(path), "description": desc, "kind": kind, "base": key,
                 "size_mb": round(path.stat().st_size / 1e6, 3), **extra}
        entry["mediainfo_cli"] = mediainfo_hdr(path)
        entry["ffprobe_stream_side_data"] = [s.get("side_data_type") for s in
                                             ffprobe_side_data(path).get("side_data", [])]
        manifest["clips"][name] = entry
        log(f"  {name:<20} {entry['size_mb']:7.2f} MB  {time.time() - t0:5.1f}s  "
            f"MI={entry['mediainfo_cli'].get('HDR_Format')} / {entry['mediainfo_cli'].get('HDR_Format_Compatibility')}")
    if probe_app:
        app = probe_app_metadata([Path(c["path"]) for c in manifest["clips"].values()])
        for c in manifest["clips"].values():
            c["app_metadata"] = app.get(c["path"])
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", default="1920x1080", help="WxH (default 1920x1080)")
    ap.add_argument("--duration", type=float, default=6.0)
    ap.add_argument("--out-dir", default=None, help="default: $VC_HDRFMT_CLIP_DIR or the built-in scratch path")
    ap.add_argument("--clips", default="", help="comma list (default: all)")
    ap.add_argument("--preset", default="fast")
    ap.add_argument("--quick", action="store_true", help="cheap testsrc2 source (development only)")
    ap.add_argument("--with-dv84", action="store_true", help="also build hlg_ref + dv84_ref (HLG base, DV 8.4)")
    ap.add_argument("--also-2160", action="store_true", help="also build a 3840x2160 x 4 s family")
    ap.add_argument("--probe-app", action="store_true", help="record the app's MetadataExtractor view of every clip")
    ap.add_argument("--tag", default="", help="sub-directory name (default <height>p)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    w, h = (int(x) for x in a.size.lower().split("x"))
    names = [n for n in a.clips.split(",") if n] or None
    out = Path(a.out_dir) if a.out_dir else None
    t0 = time.time()
    m = build_clips(out, w, h, a.duration, names, a.preset, a.quick, a.force, a.probe_app, a.tag,
                    with_dv84=a.with_dv84)
    if a.also_2160:
        build_clips(out, 3840, 2160, 4.0, ["hdr10_ref", "dv81_ref", "hdr10plus_ref", "dv81_heavy", "hdr10_heavy"]
                    if not names else names, a.preset, False, a.force, a.probe_app, "")
    print(f"done in {time.time() - t0:.0f}s -> {m['clip_dir']}\\manifest.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
