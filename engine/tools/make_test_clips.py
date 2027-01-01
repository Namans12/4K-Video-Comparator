#!/usr/bin/env python
"""
Deterministic synthetic test-clip generator for the end-to-end accuracy tests.

For each requested resolution (720p / 1080p / 1440p / 2160p) it renders ONE
procedural source (ffmpeg lavfi: moving gradients, testsrc2 pattern, mandelbrot
fractal, "life" pattern in the shadows, SMPTE bars in the highlights, a very
shallow luma ramp for banding, panning and film-grain noise) and encodes the
SAME content several ways with a known quality ordering:

    ref      x265 CRF 16, 10-bit 4:2:0, BT.709 SDR           (the best)
    mild     x265 CRF 26, 10-bit                             (slightly worse)
    heavy    x265 CRF 40, 10-bit                             (blocky / smeared)
    soft     half-res -> upscale back, then CRF 16           (lost detail)
    banded   8-bit, un-dithered, posterised luma/chroma      (banding)
    fpsdrop  every 4th frame dropped and the previous frame duplicated
    lowres   native lower-resolution version (e.g. 1080p vs 2160p)
    ref_hdr / heavy_hdr / soft_hdr   HDR10 (PQ / BT.2020, mastering metadata)
             versions of ref / heavy / soft (only for --hdr-resolutions)

Everything is always rendered from a 3840x2160 virtual master so that the
content is identical across resolutions (lower resolutions are lanczos
down-scales of the 2160p master).  Nothing lossless is written to disk (the
master is re-generated in-filtergraph for every encode), so disk use is small.

A ``manifest.json`` is written to the clip directory describing every clip and
the expected quality ordering ("reference must beat X").

Usage:
    python tools/make_test_clips.py                       # all resolutions, 12 s
    python tools/make_test_clips.py --resolutions 720,1080 --duration 6
    python tools/make_test_clips.py --duration-map 2160=8
    VC_E2E_CLIP_DIR=D:\\clips python tools/make_test_clips.py

Also importable: ``ensure_clips(...)`` returns the manifest dict.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

FPS_NUM, FPS_DEN = 24000, 1001
FPS_STR = f"{FPS_NUM}/{FPS_DEN}"

DEFAULT_CLIP_DIR = (
    r"C:\Users\naman\AppData\Local\Temp\claude\C--Users-naman-Desktop-Video---Claude2"
    r"\28622235-de03-4b12-ac81-e068a0efc253\scratchpad\e2e_clips"
)

RESOLUTIONS: Dict[int, tuple] = {
    720: (1280, 720),
    1080: (1920, 1080),
    1440: (2560, 1440),
    2160: (3840, 2160),
}
# native lower-resolution counterpart used for the "lowres" (mixed-resolution) variant
LOWRES_OF = {2160: 1080, 1440: 720, 1080: 720, 720: 480}
LOWRES_DIMS = {1080: (1920, 1080), 720: (1280, 720), 480: (854, 480)}

MASTER_W, MASTER_H = 3840, 2160

HDR_X265 = (
    "hdr10=1:hdr10-opt=1:repeat-headers=1:colorprim=bt2020:transfer=smpte2084:"
    "colormatrix=bt2020nc:range=limited:"
    "master-display=G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)"
    "L(10000000,1):max-cll=1000,400"
)

# variant -> (description, hdr?)
VARIANTS = {
    "ref": "reference: x265 CRF16 10-bit",
    "mild": "x265 CRF26 10-bit",
    "heavy": "x265 CRF40 10-bit (heavy compression)",
    "soft": "half-res then upscaled back (soft), CRF16",
    "banded": "8-bit, un-dithered posterised luma/chroma (banding)",
    "fpsdrop": "every 4th frame dropped + previous duplicated (judder)",
    "lowres": "native lower-resolution version of the same source",
    "ref_hdr": "HDR10 reference",
    "heavy_hdr": "HDR10 heavy compression",
    "soft_hdr": "HDR10 soft (half-res)",
}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
_FFMPEG_CACHE: Dict[str, str] = {}


def _candidate_dirs() -> List[str]:
    dirs = []
    env = os.environ.get("VC_E2E_FFMPEG")
    if env:
        dirs.append(str(Path(env).parent) if Path(env).suffix else env)
    dirs += [r"C:fmpeg-master-latest-win64-gpl-sharedin", r"C:fmpegin",
             r"C:\Program Filesfmpegin"]
    dirs += [d for d in os.environ.get("PATH", "").split(os.pathsep) if d]
    seen, out = set(), []
    for d in dirs:
        k = os.path.normcase(os.path.normpath(d))
        if k not in seen:
            seen.add(k)
            out.append(d)
    return out


def find_ffmpeg() -> str:
    """First ffmpeg on the search path that has libx265 (the conda env's ffmpeg does not)."""
    if "ffmpeg" in _FFMPEG_CACHE:
        return _FFMPEG_CACHE["ffmpeg"]
    exe = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    first = None
    for d in _candidate_dirs():
        cand = os.path.join(d, exe)
        if not os.path.isfile(cand):
            continue
        first = first or cand
        try:
            out = subprocess.run([cand, "-hide_banner", "-encoders"], capture_output=True,
                                 text=True, timeout=30).stdout
        except Exception:
            continue
        if " libx265 " in out:
            _FFMPEG_CACHE["ffmpeg"] = cand
            return cand
    _FFMPEG_CACHE["ffmpeg"] = first or "ffmpeg"
    return _FFMPEG_CACHE["ffmpeg"]


def find_ffprobe() -> str:
    d = os.path.dirname(find_ffmpeg())
    cand = os.path.join(d, "ffprobe.exe" if os.name == "nt" else "ffprobe")
    return cand if os.path.isfile(cand) else "ffprobe"



def clip_dir() -> Path:
    return Path(os.environ.get("VC_E2E_CLIP_DIR") or DEFAULT_CLIP_DIR)


def have_encoder(name: str) -> bool:
    try:
        out = subprocess.run([find_ffmpeg(), "-hide_banner", "-encoders"],
                             capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return False
    return any(line.split()[1:2] == [name] for line in out.splitlines() if line.startswith(" V"))


def have_filter(name: str) -> bool:
    try:
        out = subprocess.run([find_ffmpeg(), "-hide_banner", "-filters"],
                             capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return False
    return any(len(l.split()) > 1 and l.split()[1] == name for l in out.splitlines())


def probe(path: Path) -> Optional[dict]:
    try:
        r = subprocess.run(
            [find_ffprobe(), "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height,pix_fmt,nb_frames,r_frame_rate,color_transfer:format=duration",
             "-of", "json", str(path)],
            capture_output=True, text=True, timeout=60)
        if r.returncode != 0:
            return None
        d = json.loads(r.stdout)
        s = d["streams"][0]
        return {"width": s["width"], "height": s["height"], "pix_fmt": s.get("pix_fmt"),
                "color_transfer": s.get("color_transfer"),
                "duration": float(d["format"]["duration"])}
    except Exception:
        return None


def source_graph(duration: float) -> str:
    """Filtergraph producing label [src] = 3840x2160 yuv420p10le, deterministic."""
    d = f"{duration:.3f}"
    r = FPS_STR
    return (
        # smooth moving gradient with dark + bright zones
        f"gradients=s={MASTER_W}x{MASTER_H}:r={r}:d={d}:speed=0.015:"
        f"c0=0x0b0b10:c1=0xdcc8a0:c2=0x1c3458:nb_colors=3:seed=7,format=yuv420p10le[bg];"
        # shallow near-black luma ramp strip -> banding stress (96 levels over 3840 px)
        f"gradients=s={MASTER_W}x300:r={r}:d={d}:speed=0:c0=0x181818:c1=0x3a3a3a:nb_colors=2:"
        f"x0=0:y0=0:x1={MASTER_W}:y1=0,format=yuv420p10le[ramp];"
        # fine-detail pattern, panned
        f"testsrc2=s=1920x1080:r={r}:d={d},format=yuv420p10le[ts];"
        # fractal, zooming
        f"mandelbrot=s=1280x1080:r={r}:maxiter=400:start_scale=3:end_scale=0.02,"
        f"trim=duration={d},setpts=PTS-STARTPTS,format=yuv420p10le[mb];"
        # dark, low-contrast cellular pattern (shadow detail)
        f"life=s=480x270:r={r}:ratio=0.08:death_color=0x040404:life_color=0x2c2c2c:"
        f"mold=12:mold_color=0x101010:random_seed=3,trim=duration={d},setpts=PTS-STARTPTS,"
        f"scale=960x540:flags=neighbor,format=yuv420p10le[lf];"
        # bright highlight bars
        f"smptebars=s=960x270:r={r}:d={d},format=yuv420p10le[bars];"
        # fine scrolling high-frequency texture (stresses detail / texture-retention metrics)
        f"cellauto=s=1200x520:r={r}:rule=110:random_fill_ratio=0.5:scroll=1:seed=5,"
        f"trim=duration={d},setpts=PTS-STARTPTS,format=yuv420p10le,"
        f"lutyuv=y='val*0.22+330':u=512:v=512[tex];"
        f"[bg][ramp]overlay=x=0:y=1860[a1];"
        f"[a1][ts]overlay=x='140+60*sin(t*0.9)':y='110+30*cos(t*0.7)':eval=frame[a2];"
        f"[a2][mb]overlay=x=2250:y=140:shortest=1[a3];"
        f"[a3][lf]overlay=x=220:y=1230:shortest=1[a4];"
        f"[a4][bars]overlay=x=2400:y=1400:shortest=1[a5];"
        f"[a5][tex]overlay=x=1150:y=1180:shortest=1,"
        # film-ish temporal grain on everything
        f"noise=alls=8:allf=t:all_seed=11,format=yuv420p10le[src]"
    )


def x265_params(extra: str = "") -> str:
    base = "log-level=error"
    return base + (":" + extra if extra else "")


def build_cmd(variant: str, res: int, duration: float, out_tmp: Path,
              preset: str, use_zscale_hdr: bool) -> List[str]:
    w, h = RESOLUTIONS[res]
    base = variant.replace("_hdr", "")
    hdr = variant.endswith("_hdr")
    g = source_graph(duration)
    chain: List[str] = []

    # resolution of the content (all derived from the 2160p virtual master)
    if variant == "lowres":
        lr = LOWRES_OF[res]
        lw, lh = LOWRES_DIMS[lr]
        chain.append(f"scale={lw}:{lh}:flags=lanczos")
    elif res != 2160:
        chain.append(f"scale={w}:{h}:flags=lanczos")

    if base == "soft":
        chain.append(f"scale={(w // 2) & ~1}:{(h // 2) & ~1}:flags=bilinear")
        chain.append(f"scale={w}:{h}:flags=bicubic")
    elif base == "banded":
        chain.append("scale=in_range=tv:out_range=tv:flags=bicubic:sws_dither=none,format=yuv420p")
        chain.append("lutyuv=y='trunc(val/6)*6+3':u='trunc(val/4)*4+2':v='trunc(val/4)*4+2'")
    elif base == "fpsdrop":
        chain.append("select='not(eq(mod(n\\,4)\\,3))'")
        chain.append(f"fps={FPS_STR}")

    if hdr:
        if use_zscale_hdr:
            chain.append("zscale=rin=tv:pin=bt709:tin=bt709:min=bt709:"
                         "p=bt2020:t=smpte2084:m=bt2020nc:r=tv:npl=203")
        chain.append("format=yuv420p10le")
    elif base == "banded":
        chain.append("format=yuv420p")
    else:
        chain.append("format=yuv420p10le")

    graph = g + ";[src]" + ",".join(chain) + "[out]"

    cmd = [find_ffmpeg(), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
           "-filter_complex", graph, "-map", "[out]", "-an",
           "-r", FPS_STR if base != "fpsdrop" else FPS_STR]
    crf = {"ref": 16, "mild": 26, "heavy": 40, "soft": 16, "banded": 16,
           "fpsdrop": 16, "lowres": 16}[base]
    cmd += ["-c:v", "libx265", "-preset", preset, "-crf", str(crf)]
    if hdr:
        cmd += ["-pix_fmt", "yuv420p10le", "-x265-params", x265_params(HDR_X265),
                "-color_primaries", "bt2020", "-color_trc", "smpte2084",
                "-colorspace", "bt2020nc", "-color_range", "tv"]
    elif base == "banded":
        cmd += ["-pix_fmt", "yuv420p", "-x265-params", x265_params(),
                "-color_primaries", "bt709", "-color_trc", "bt709",
                "-colorspace", "bt709", "-color_range", "tv"]
    else:
        cmd += ["-pix_fmt", "yuv420p10le", "-x265-params", x265_params(),
                "-color_primaries", "bt709", "-color_trc", "bt709",
                "-colorspace", "bt709", "-color_range", "tv"]
    cmd += ["-f", "matroska", str(out_tmp)]
    return cmd


def render(variant: str, res: int, duration: float, out_path: Path,
           preset: str, use_zscale_hdr: bool, force: bool = False, log=print) -> float:
    if out_path.exists() and not force:
        info = probe(out_path)
        if info and abs(info["duration"] - duration) < 0.6:
            return 0.0
    tmp = out_path.with_name(out_path.stem + ".partial.mkv")
    cmd = build_cmd(variant, res, duration, tmp, preset, use_zscale_hdr)
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not tmp.exists():
        raise RuntimeError(f"ffmpeg failed for {variant}@{res}p:\n{r.stderr[-2000:]}")
    if out_path.exists():
        out_path.unlink()
    tmp.replace(out_path)
    dt = time.time() - t0
    log(f"  {out_path.name:<26} {out_path.stat().st_size / 1e6:8.1f} MB  {dt:6.1f}s")
    return dt


def expectations_for(res: int, has_hdr: bool) -> dict:
    must_beat = [["ref", "heavy"], ["ref", "mild"], ["ref", "soft"],
                 ["ref", "banded"], ["ref", "fpsdrop"], ["ref", "lowres"],
                 ["mild", "heavy"]]
    exp = {
        "must_beat": must_beat,
        # strict total-order chains considered unambiguous
        "chains": [["ref", "mild", "heavy"]],
        "reference": "ref",
        # variants that should be strictly worse than the reference
        "worse_than_ref": ["mild", "heavy", "soft", "banded", "fpsdrop", "lowres"],
    }
    if has_hdr:
        exp["hdr_must_beat"] = [["ref_hdr", "heavy_hdr"], ["ref_hdr", "soft_hdr"]]
    return exp


# --------------------------------------------------------------------------- #
# public API
# --------------------------------------------------------------------------- #
def parse_res_list(s: str) -> List[int]:
    out = []
    for tok in s.replace(" ", "").split(","):
        if not tok:
            continue
        tok = tok.lower().rstrip("p")
        if tok == "4k":
            tok = "2160"
        out.append(int(tok))
    return out


def ensure_clips(resolutions=(720, 1080, 1440, 2160), duration: float = 12.0,
                 duration_map: Optional[Dict[int, float]] = None,
                 out_dir: Optional[Path] = None, hdr_resolutions=(1080, 2160),
                 variants: Optional[List[str]] = None, preset: str = "fast",
                 short: bool = True, force: bool = False, log=print) -> dict:
    out_dir = Path(out_dir) if out_dir else clip_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    duration_map = duration_map or {}
    use_zscale = have_filter("zscale")
    mpath = out_dir / "manifest.json"
    manifest = {"version": 1, "fps": FPS_STR, "clip_dir": str(out_dir), "resolutions": {}, "short": None}
    if mpath.exists():
        try:
            old = json.loads(mpath.read_text(encoding="utf-8"))
            manifest["resolutions"] = old.get("resolutions", {})
            manifest["short"] = old.get("short")
        except Exception:
            pass

    for res in resolutions:
        if res not in RESOLUTIONS:
            raise ValueError(f"unsupported resolution {res}")
        dur = float(duration_map.get(res, duration))
        names = [v for v in VARIANTS if v != "lowres" or res in LOWRES_OF]
        want_hdr = res in hdr_resolutions
        names = [v for v in names if want_hdr or not v.endswith("_hdr")]
        if variants:
            names = [v for v in names if v in variants]
        log(f"[{res}p] duration={dur}s variants={names}")
        clips = {}
        for v in names:
            p = out_dir / f"{res}p_{v}.mkv"
            render(v, res, dur, p, preset, use_zscale, force=force, log=log)
            clips[v] = {"path": str(p), "description": VARIANTS[v], "hdr": v.endswith("_hdr"),
                        **(probe(p) or {})}
        manifest["resolutions"][str(res)] = {
            "width": RESOLUTIONS[res][0], "height": RESOLUTIONS[res][1],
            "duration": dur, "clips": clips,
            "expectations": expectations_for(res, want_hdr),
        }

    if short:
        sdur = 2.0
        clips = {}
        for v in ("ref", "heavy"):
            p = out_dir / f"short_720p_{v}.mkv"
            render(v, 720, sdur, p, preset, use_zscale, force=force, log=log)
            clips[v] = {"path": str(p), "description": f"2 s clip, {VARIANTS[v]}", **(probe(p) or {})}
        manifest["short"] = {"duration": sdur, "clips": clips,
                             "expectations": {"must_beat": [["ref", "heavy"]]}}

    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--resolutions", default="720,1080,1440,2160",
                    help="comma list, e.g. 720,1080,2160 (default: all four)")
    ap.add_argument("--duration", type=float, default=12.0, help="seconds per clip (default 12)")
    ap.add_argument("--duration-map", default="", help="per-resolution override, e.g. 2160=8,1440=10")
    ap.add_argument("--out-dir", default=None, help="default: $VC_E2E_CLIP_DIR or built-in scratch path")
    ap.add_argument("--hdr-resolutions", default="1080,2160", help="resolutions that also get HDR10 clips ('' = none)")
    ap.add_argument("--variants", default="", help="restrict to these variants (comma list)")
    ap.add_argument("--preset", default="fast", help="x265 preset (default fast)")
    ap.add_argument("--no-short", action="store_true", help="skip the 2 s short clips")
    ap.add_argument("--force", action="store_true", help="re-render existing clips")
    a = ap.parse_args(argv)

    if not have_encoder("libx265"):
        print("ffmpeg lacks libx265", file=sys.stderr)
        return 2
    dmap = {}
    for tok in filter(None, a.duration_map.split(",")):
        k, v = tok.split("=")
        dmap[parse_res_list(k)[0]] = float(v)
    t0 = time.time()
    m = ensure_clips(parse_res_list(a.resolutions), a.duration, dmap, a.out_dir,
                     tuple(parse_res_list(a.hdr_resolutions)) if a.hdr_resolutions else (),
                     [v for v in a.variants.split(",") if v] or None, a.preset,
                     short=not a.no_short, force=a.force)
    print(f"done in {time.time() - t0:.0f}s -> {m['clip_dir']}\\manifest.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
