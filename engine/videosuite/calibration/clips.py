"""Small deterministic calibration clips; no owner media or tools-module imports."""
from __future__ import annotations

import json
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable, List, Optional


class ClipUnavailable(RuntimeError):
    """The recipe could not produce a verified, applicable clip."""


_RECIPES = ("av1", "dv_p8_1_mkv", "dv_p8_1_mp4", "mov_text_mp4",
            "opus", "pcm", "srt_mkv", "subtitles_38", "truehd_only")
_AUDIO = {"opus": "opus", "pcm": "pcm_s24le", "truehd_only": "truehd"}


def recipe_ids() -> List[str]:
    return list(_RECIPES)


def tools_for(recipe: str) -> List[str]:
    if recipe not in _RECIPES:
        raise ClipUnavailable(f"Unknown clip recipe: {recipe}")
    return ["ffmpeg", "dovi_tool"] if recipe.startswith("dv_") else ["ffmpeg"]


def _subtitle_count(recipe):
    return 38 if recipe == "subtitles_38" else int(recipe in ("srt_mkv", "mov_text_mp4"))


def recipe_steps(recipe: str, out_path: Path, work_dir: Path, *,
                 ffmpeg: str = "ffmpeg", dovi_tool: str = "dovi_tool") -> List[List[str]]:
    """Return subprocess argument arrays without reading or writing anything.

    DV stage four writes plain.mp4. The builder inserts the configuration box
    into tagged.mp4 (or the MP4 output) before executing the optional MKV stage.
    Companion SRT and generator JSON inputs are prepared by the builder.
    """
    tools_for(recipe)
    out, work = Path(out_path), Path(work_dir)
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-n"]
    source = ["-f", "lavfi", "-i", "testsrc2=size=640x360:rate=24:duration=8"]
    if recipe.startswith("dv_"):
        base = cmd + source + ["-an", "-c:v", "libx265", "-preset", "ultrafast", "-crf", "28",
            "-pix_fmt", "yuv420p10le", "-x265-params",
            "bframes=0:pools=2:frame-threads=2:repeat-headers=1:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:range=limited:master-display=G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(10000000,1):max-cll=1000,400",
            "-f", "hevc", str(work / "base.hevc")]
        steps = [base,
            [dovi_tool, "generate", "-j", str(work / "dv.json"), "-p", "8.1", "-o", str(work / "rpu.bin")],
            [dovi_tool, "inject-rpu", "-i", str(work / "base.hevc"), "--rpu-in", str(work / "rpu.bin"), "-o", str(work / "dv.hevc")],
            cmd + ["-r", "24", "-i", str(work / "dv.hevc"), "-map", "0:v:0", "-c", "copy", "-tag:v", "hvc1", "-f", "mp4", str(work / "plain.mp4")]]
        if recipe.endswith("mkv"):
            steps.append(cmd + ["-i", str(work / "tagged.mp4"), "-map", "0", "-c", "copy", "-f", "matroska", str(out)])
        return steps
    args = cmd + source
    if recipe in _AUDIO:
        # A distinct, audible frequency in every channel of the 5.1 bed.
        tones = "|".join(f"0.08*sin(2*PI*{hz}*t)" for hz in (440, 550, 660, 80, 770, 880))
        args += ["-f", "lavfi", "-i", f"aevalsrc={tones}:s=48000:d=8:c=5.1"]
    count = _subtitle_count(recipe)
    for index in range(count):
        args += ["-i", str(work / f"subtitle-{index + 1:02d}.srt")]
    args += ["-map", "0:v:0"]
    if recipe in _AUDIO:
        args += ["-map", "1:a:0", "-c:a", "libopus" if recipe == "opus" else _AUDIO[recipe]]
        if recipe == "truehd_only":
            args += ["-strict", "-2"]
    for index in range(count):
        args += ["-map", f"{index + 1}:s:0", f"-metadata:s:s:{index}", f"title=Calibration subtitle {index + 1:02d}"]
    if count:
        args += ["-c:s", "mov_text" if recipe == "mov_text_mp4" else "srt"]
    args += ["-c:v", "libsvtav1" if recipe == "av1" else "libx264", "-preset", "12" if recipe == "av1" else "ultrafast", "-crf", "35", "-pix_fmt", "yuv420p"]
    if recipe == "av1":
        args += ["-svtav1-params", "lp=2"]
    return [args + ["-t", "8", "-f", "mp4" if recipe.endswith("mp4") else "matroska", str(out)]]


def _boxes(buf, start, end):
    p = start
    while p + 8 <= end:
        size = struct.unpack_from(">I", buf, p)[0]
        if size == 0:
            size = end - p
        if size < 8 or p + size > end:
            raise ValueError(f"corrupt MP4 box at {p}")
        yield p, size, bytes(buf[p + 4:p + 8])
        p += size


def add_dv_config_box(src: Path, dst: Path, box: bytes) -> None:
    """Insert dvvC into a moov-at-end MP4 without moving media offsets.

    Vendored from tools/make_hdr_format_clips.py::mp4_add_dv_config;
    kept package-local per Plan 4A R20. Extended boxes are refused.
    """
    buf = bytearray(Path(src).read_bytes())
    top = list(_boxes(buf, 0, len(buf)))
    mdat = next((p for p, _, t in top if t == b"mdat"), None)
    moov = next(((p, s) for p, s, t in top if t == b"moov"), None)
    if moov is None or mdat is None or moov[0] < mdat:
        raise ValueError("expected MP4 moov after mdat")
    chain = [moov]
    start, end = moov[0] + 8, moov[0] + moov[1]
    for want in (b"trak", b"mdia", b"minf", b"stbl", b"stsd"):
        found = next(((p, s) for p, s, t in _boxes(buf, start, end) if t == want), None)
        if found is None:
            raise ValueError(f"MP4 box {want!r} missing")
        chain.append(found)
        start, end = found[0] + 8, found[0] + found[1]
        if want == b"stsd":
            start += 8
    p, size, kind = next(_boxes(buf, start, end))
    if kind not in (b"hvc1", b"hev1", b"dvh1", b"dvhe"):
        raise ValueError(f"unexpected video sample entry {kind!r}")
    chain.append((p, size))
    buf[p + size:p + size] = box
    for p, size in chain:
        struct.pack_into(">I", buf, p, size + len(box))
    Path(dst).write_bytes(buf)


def _dv_box():
    # Profile 8, level 1 (<=720p24), RPU+BL, no EL, HDR10 compatibility.
    payload = bytes([1, 0]) + struct.pack(">H", (8 << 9) | (1 << 3) | 5)
    payload += struct.pack(">I", 1 << 28) + bytes(16)
    return struct.pack(">I", 32) + b"dvvC" + payload


def _prepare(recipe, work):
    for index in range(_subtitle_count(recipe)):
        (work / f"subtitle-{index + 1:02d}.srt").write_text(
            f"1\n00:00:00,000 --> 00:00:08,000\nCalibration subtitle {index + 1:02d}: this sentence should appear.\n", encoding="utf-8")
    if recipe.startswith("dv_"):
        cfg = {"cm_version": "V29", "length": 192,
            "level6": {"max_display_mastering_luminance": 1000, "min_display_mastering_luminance": 1,
                       "max_content_light_level": 1000, "max_frame_average_light_level": 400},
            "shots": [{"start": 0, "duration": 192, "metadata_blocks": [
                {"Level1": {"min_pq": 0, "max_pq": 2800, "avg_pq": 1100}}]}]}
        (work / "dv.json").write_text(json.dumps(cfg), encoding="utf-8")


def _verify(recipe, data):
    streams = data["streams"]
    video = [s for s in streams if s.get("codec_type") == "video"]
    audio = [s for s in streams if s.get("codec_type") == "audio"]
    subs = [s for s in streams if s.get("codec_type") == "subtitle"]
    expected = "av1" if recipe == "av1" else "hevc" if recipe.startswith("dv_") else "h264"
    valid = len(video) == 1 and video[0].get("codec_name") == expected
    valid = valid and 0 < int(video[0]["width"]) <= 1280 and 0 < int(video[0]["height"]) <= 720
    valid = valid and 7.9 <= float(data["format"]["duration"]) <= 12
    container = "mp4" if recipe.endswith("mp4") else "matroska"
    valid = valid and container in data["format"]["format_name"].split(",")
    valid = valid and len(audio) == int(recipe in _AUDIO)
    if recipe in _AUDIO and audio:
        valid = valid and audio[0].get("codec_name") == _AUDIO[recipe] and audio[0].get("channels") == 6
    valid = valid and len(subs) == _subtitle_count(recipe)
    valid = valid and all(s.get("codec_name") == ("mov_text" if recipe == "mov_text_mp4" else "subrip") for s in subs)
    if recipe.startswith("dv_") and video:
        valid = valid and any(s.get("side_data_type") == "DOVI configuration record"
            and s.get("dv_profile") == 8 and s.get("dv_level") == 1
            and s.get("dv_bl_signal_compatibility_id") == 1
            and s.get("rpu_present_flag") == 1 and s.get("bl_present_flag") == 1
            and s.get("el_present_flag") == 0 for s in video[0].get("side_data_list", []))
    if not valid:
        raise ClipUnavailable(f"{recipe}: ffprobe verification failed")


def build_clip(recipe: str, out_path: Path, *, runner: Callable[..., Any] = subprocess.run,
               which: Callable[[str], Optional[str]] = shutil.which,
               box_writer: Callable[[Path, Path, bytes], None] = add_dv_config_box,
               log: Callable[[str], None] = print, timeout: int = 600) -> Path:
    """Build in a private sibling directory; publish only verified output, exclusively."""
    required = tools_for(recipe) + ["ffprobe"]
    out = Path(out_path)
    if out.exists() or out.is_symlink():
        raise ClipUnavailable(f"Output already exists: {out}")
    executables = {name: which(name) for name in required}
    missing = [name for name, path in executables.items() if not path]
    if missing:
        raise ClipUnavailable("Missing required tool(s): " + ", ".join(missing))
    published = False
    try:
        with tempfile.TemporaryDirectory(prefix=".clip-", dir=out.parent) as private:
            work = Path(private)
            staged = work / ("result.mp4" if recipe.endswith("mp4") else "result.mkv")
            _prepare(recipe, work)
            steps = recipe_steps(recipe, staged, work, ffmpeg=executables["ffmpeg"],
                                 dovi_tool=executables.get("dovi_tool", "dovi_tool"))
            def run(argv):
                result = runner(argv, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
                if result.returncode:
                    raise ClipUnavailable(f"{recipe}: {Path(argv[0]).name} failed ({result.returncode}): {(result.stderr or '')[-1500:]}")
                return result
            for index, argv in enumerate(steps):
                log(f"{recipe}: stage {index + 1}/{len(steps)}")
                run(argv)
                if recipe.startswith("dv_") and index == 3:
                    box_writer(work / "plain.mp4", staged if recipe.endswith("mp4") else work / "tagged.mp4", _dv_box())
            probe = run([executables["ffprobe"], "-v", "error", "-show_streams", "-show_format", "-of", "json", str(staged)])
            _verify(recipe, json.loads(probe.stdout))
            if staged.stat().st_size == 0:
                raise ClipUnavailable(f"{recipe}: empty output")
            with out.open("xb") as destination:
                published = True
                with staged.open("rb") as source:
                    shutil.copyfileobj(source, destination)
        return out
    except Exception as exc:
        if published:
            out.unlink(missing_ok=True)
        if isinstance(exc, ClipUnavailable):
            raise
        raise ClipUnavailable(f"{recipe}: build/verification failed: {exc}") from exc
