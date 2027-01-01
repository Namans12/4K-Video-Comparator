"""python -m videosuite facts|score|rank|compare|devices|version ...

``devices`` lists the loaded device profiles and their players; it takes no files and needs neither ffprobe nor the cache.
``version`` reports schemas, engine content and capabilities; it also needs no files, ffprobe or cache.
Exit codes: 0 ok, 1 a pixel comparison failed, 2 bad usage or a bad profile, 3 no readable file, 4 ffprobe not found.
Every ``--json`` output is an object ``{"schema": "videosuite-<command>/1", "tool_version": ..., ...}``.
"""

from __future__ import annotations

import argparse
import copy
import functools
import itertools
import json
import math
import os
import platform
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from videosuite import __version__
from videosuite import settings as suite_settings
from videosuite.device_profile import CONFIDENCE, ProfileError, get_player, load_profiles
from videosuite.facts import FACTS_VERSION, build_record, mark_partial
from videosuite.fusion import _SEVERITY_RANK, best_player, fuse
from videosuite.pipeline import default_cache_dir, estimate_pixel_minutes, load_or_build_record, shortlist
from videosuite.playback import evaluate
from videosuite.ranking import (SHARE_SCALE, demote_format_wins, equivalence_classes, head_to_head_conflicts, merge_pairs,
                                no_clear_pick, pair_from_report, rank_quality, rule_sentence)
from videosuite.verification import apply_verification

MAX_REPORT_BYTES = 50 * 1024 * 1024
EXIT_OK, EXIT_FAILED, EXIT_USAGE, EXIT_NO_FILES, EXIT_NO_FFPROBE = 0, 1, 2, 3, 4
CAPABILITIES = ["devices", "version", "device_quality", "best_player", "guards", "settings", "score_partial", "pair_progress", "calibration", "offline_payload", "compare_all", "compare_plan", "neutral_only", "record_snapshot", "quick_recommendations"]
_MODES = ("fast", "accurate")
_RULE_SECTIONS = ("video_codecs", "containers", "hdr_map", "audio", "subtitles", "limits", "behaviour")
_SHOWN = {"dolby_vision": "Dolby Vision", "hdr10plus": "HDR10+", "hdr10": "HDR10", "hlg": "HLG", "sdr": "SDR"}
LAYER_TEXT = {"none": "no enhancement layer", "FEL": "FEL", "MEL": "MEL", "unknown": "enhancement layer unknown"}
EVIDENCE_LEGEND = ("Evidence (weakest rule used): official = the maker's documentation; owner = tested by you; reviewed = a professional review; "
                   "forum = user reports; inferred = our deduction; unknown = no information. A score range (for example 69-99) means the result is uncertain.")
_FS_NAMES = {"fat32": "FAT32", "exfat": "exFAT", "ntfs": "NTFS"}
_TEXT_SEVERITY = dict(_SEVERITY_RANK, info=len(_SEVERITY_RANK))      # the one order of fusion, then info


class UsageError(Exception):
    """A problem with the command line itself; ``main`` prints it and exits with code 2."""


class _PixelModule:
    """Keep metadata dispatch independent of the pixel module/import closure."""
    def __getattr__(self, name):
        from videosuite import pixel as module
        return getattr(module, name)


pixel = _PixelModule()


def run_pair(*args, **kwargs):
    from videosuite.pixel import run_pair as run
    return run(*args, **kwargs)


def _report_mode(report_path: Path, sidecar: Optional[Dict[str, Any]]) -> Optional[str]:
    if sidecar and sidecar.get("mode") in _MODES:
        return sidecar["mode"]
    for mode in _MODES:                                               # reports made by an older tool carry the mode in their name
        if f"_{mode}_" in report_path.name:
            return mode
    return None


def _read_object(path: Path) -> Optional[Dict[str, Any]]:
    try:
        if path.stat().st_size > MAX_REPORT_BYTES:
            return None
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):                                      # ValueError covers bad JSON and non-UTF-8 bytes
        return None
    return data if isinstance(data, dict) else None


def _valid_file_list(files: Any) -> Optional[List[Dict[str, Any]]]:
    """The sidecar's ``files`` list when it is a non-empty list of ``{path: str, size: int, mtime_ns: int}``; otherwise None."""
    if not isinstance(files, list) or not files:
        return None
    for e in files:
        if not (isinstance(e, dict) and isinstance(e.get("path"), str)
                and all(isinstance(e.get(k), int) and not isinstance(e.get(k), bool) for k in ("size", "mtime_ns"))):
            return None
    return files


def _scan_pair_reports(report_dir: Union[str, Path], lang: Optional[str] = None) -> List[Dict[str, Any]]:
    """``load_pair_reports`` plus the sidecar's ``engine_tag`` (internal: used to tell stale reports from current ones)."""
    out = []
    for f in sorted(Path(report_dir).glob("*.json"), key=lambda p: p.name):
        if f.name.endswith((".partial.json", ".meta.json")):
            continue
        rep = _read_object(f)
        try:
            n1, n2, comparison = rep["video1"]["filename"], rep["video2"]["filename"], rep["comparison"]
        except (KeyError, TypeError):
            continue
        if not (isinstance(n1, str) and isinstance(n2, str) and isinstance(comparison, dict)):
            continue
        sidecar = _read_object(f.with_suffix(".meta.json"))
        finished = (sidecar or {}).get("finished_at")
        try:
            mtime = float(finished) if isinstance(finished, (int, float)) and not isinstance(finished, bool) else f.stat().st_mtime
        except OSError:
            mtime = 0.0
        pair = pair_from_report(rep, _report_mode(f, sidecar), lang)
        pair["mtime"] = mtime
        out.append({"name1": n1, "name2": n2, "pair": pair, "mtime": mtime, "files": _valid_file_list((sidecar or {}).get("files")),
                    "engine_tag": (sidecar or {}).get("engine_tag")})
    return out


def load_pair_reports(report_dir: Union[str, Path]) -> List[Dict[str, Any]]:
    """Read the Comparizer pair reports of a folder: ``[{name1, name2, pair, mtime, files}, ...]`` (``pair`` carries the ``mode``).

    Skipped: ``*.partial.json`` and ``*.meta.json``, files over 50 MB, files that are not UTF-8 JSON objects, and
    reports whose two file names are not strings. The mode and the finish time come from the sidecar
    ``<name>.meta.json`` that ``pixel.run_pair`` writes (the report file's own time and name are the fallbacks).
    ``files`` is the sidecar's list of the files the report was made from (``[{path, size, mtime_ns}]``), or None when
    there is no sidecar or it has no valid list (a legacy report).
    """
    return [{k: v for k, v in item.items() if k != "engine_tag"} for item in _scan_pair_reports(report_dir)]


def _stale_reason(item: Dict[str, Any], current: Dict[str, Tuple[str, int, int]]) -> Optional[str]:
    """Why a report cannot be trusted any more, or None. ``current`` maps a normcased file name to (normcased path, size, mtime_ns).

    A report with no valid file list (a legacy one) is never stale. Otherwise it is stale when a listed file that has the
    name of a current input is another file (path, size or mtime) now, or when the engine that made it has changed.
    """
    files = item["files"]
    if files is None:
        return None
    for e in files:
        now = current.get(os.path.normcase(os.path.basename(e["path"])))
        if now is not None and now != (os.path.normcase(e["path"]), e["size"], e["mtime_ns"]):
            return "file changed"
    if item["engine_tag"] != pixel.ENGINE_TAG:
        return "engine changed"
    return None


def _current_file_states(recs: List[Dict[str, Any]]) -> Dict[str, Tuple[str, int, int]]:
    out: Dict[str, Tuple[str, int, int]] = {}
    for r in recs:
        p = r["source"]["path"]
        try:
            st = os.stat(p)                                            # a fresh stat: the record (cached) may describe an older file
        except OSError:
            continue
        out[os.path.normcase(os.path.basename(p))] = (os.path.normcase(p), st.st_size, st.st_mtime_ns)
    return out


def _select_targets(profiles: Dict[str, Any], device: str, player: str) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """(profile, player) pairs: every player of the chosen device(s); one player only for a specific device and player id."""
    if device != "all" and device not in profiles:
        raise UsageError(f"unknown device {device!r}; choose from {sorted(profiles)} or 'all'")
    if player != "all" and device == "all":
        raise UsageError("--player needs a specific --device (players belong to a device); use --device ID --player ID")
    chosen = list(profiles.values()) if device == "all" else [profiles[device]]
    if player == "all":
        return [(p, pl) for p in chosen for pl in p["players"]]
    try:
        return [(chosen[0], get_player(chosen[0], player))]
    except ProfileError as exc:
        raise UsageError(f"unknown player: {exc}") from exc


def _prepare_out_dir(out: str) -> None:
    """Create the ``--out`` folder when it is missing; a file, a missing drive or a folder that cannot be made is a usage error."""
    try:
        os.makedirs(out, exist_ok=True)
    except (OSError, ValueError) as exc:                               # FileExistsError (a file is in the way), a missing drive, no permission
        raise UsageError(f"--out folder cannot be used: {out}: {exc}") from exc
    if not os.path.isdir(out):
        raise UsageError(f"--out folder cannot be used: {out}: not a folder")


def _paths_from_file(list_file: str) -> List[str]:
    try:
        text = Path(list_file).read_text(encoding="utf-8-sig")
    except (OSError, ValueError) as exc:
        raise UsageError(f"cannot read --list file {list_file}: {exc}") from exc
    return [line.strip() for line in text.splitlines() if line.strip()]


def _gather_paths(args: argparse.Namespace) -> List[str]:
    paths = list(args.paths) + (_paths_from_file(args.list) if args.list else [])
    if not paths:
        raise UsageError("give at least one file (or --list FILE with one path per line)")
    return [os.path.abspath(p) for p in paths]


MAX_REAL_SIZE = 2 ** 50                                                # 1 PiB: far above any real file, far below what a float can hold
_BAD_NAME_RANGES = ((0x00, 0x1F), (0x7F, 0x9F), (0x2028, 0x202E), (0x2066, 0x2069))   # controls, DEL, C1, line separators, bidi controls


def _bad_name_char(c: str) -> bool:
    return any(lo <= ord(c) <= hi for lo, hi in _BAD_NAME_RANGES)


def _check_partial(args: argparse.Namespace) -> None:
    """Validate ``--real-size``, ``--real-name``, ``--coverage`` and ``--probed-bytes`` before anything is probed (only facts and score have them)."""
    real_size = getattr(args, "real_size", None)
    name, coverage = getattr(args, "real_name", None), getattr(args, "coverage", None)
    probed = getattr(args, "probed_bytes", None)
    if real_size is None:
        if name is not None or coverage is not None:
            raise UsageError("--real-name and --coverage describe a partial file and need --real-size")
        if probed is not None:
            raise UsageError("--probed-bytes describes a partial file and needs --real-size")
        return
    if real_size < 1:
        raise UsageError("--real-size must be 1 or more")
    if real_size > MAX_REAL_SIZE:
        raise UsageError("--real-size is too large")
    if probed is not None and not 0 <= probed <= real_size:
        raise UsageError("--probed-bytes must be between 0 and --real-size")
    paths = list(args.paths) + (_paths_from_file(args.list) if args.list else [])
    if len(paths) != 1:
        raise UsageError("--real-size describes ONE partial file; give exactly one path")
    if args.deep_dv:
        raise UsageError("--deep-dv needs the complete file; it cannot be used with --real-size")
    try:
        on_disk = os.path.getsize(paths[0]) if os.path.isfile(paths[0]) else 0
    except OSError:
        on_disk = 0
    if on_disk > real_size:
        raise UsageError("--real-size is smaller than the file on disk")
    if name is not None and (not name.strip() or "\\" in name or "/" in name or len(name) > 255
                             or any(_bad_name_char(c) for c in name)):
        raise UsageError("--real-name must be a plain file name (no folders, no control characters, at most 255 characters)")


def _check_unique(paths: List[str]) -> None:
    """Pair reports are matched by file name, so rank/compare refuse the same path twice and two files with one name."""
    seen_paths: Dict[str, str] = {}
    seen_names: Dict[str, str] = {}
    for p in paths:
        key = os.path.normcase(p)
        if key in seen_paths:
            raise UsageError(f"the same file is listed twice: {p}")
        seen_paths[key] = p
        name = os.path.normcase(os.path.basename(p))
        if name in seen_names:
            raise UsageError(f"two files have the same file name ({os.path.basename(p)}); pair reports are matched by file name, so rename one")
        seen_names[name] = p


def _ffprobe_available() -> bool:
    try:
        from remux_planner import _ffprobe_exe
        return bool(_ffprobe_exe())
    except Exception:                                                  # a broken locator means "cannot probe"
        return False


def _records(paths: List[str], build_fn: Callable[[str], Dict[str, Any]], cache_dir: Optional[Path],
             use_cache: bool) -> List[Dict[str, Any]]:
    recs: List[Dict[str, Any]] = []
    seen = set()
    for p in paths:
        key = os.path.normcase(p)
        if key in seen:                                                # the same file named twice is one file
            continue
        seen.add(key)
        if not os.path.exists(p):
            print(f"not found: {p}", file=sys.stderr)
            continue
        if not os.path.isfile(p):
            print(f"not a file: {p}", file=sys.stderr)
            continue
        recs.append(apply_verification(load_or_build_record(p, build_fn, cache_dir, use_cache)))
    return recs


def _profiles_and_settings(cli_fs: Optional[str] = None) -> Tuple[Dict[str, dict], Dict[str, Any]]:
    """The bundled device profiles with the owner's settings merged in, and the settings report.

    ``cli_fs`` is the command line ``--fs``: it decides which calibration entries measured under a USB file system are
    in force (R5). Every settings problem is printed once to stderr as ``videosuite: settings: ...`` and listed in the
    report; it never changes the exit code. A calibration entry that is correctly inactive (measured under other
    conditions) is not a problem: it is only listed in ``report["inactive"]`` (the JSON ``settings.inactive`` of score,
    rank, compare and devices) and prints nothing (B3 fix F5). A bad bundled profile still raises ``ProfileError``
    (exit 2 in ``main``).
    """
    profiles = load_profiles()
    merged, report = suite_settings.apply_settings(profiles, suite_settings.load_settings(), cli_fs=cli_fs)
    for error in report["errors"]:
        print(f"videosuite: settings: {error}", file=sys.stderr)
    return merged, report


def _settings_block(report: Dict[str, Any], *, include_inactive: bool = True) -> Dict[str, Any]:
    block = {"path": report["path"], "loaded": report["loaded"], "errors": list(report["errors"]), "applied_count": len(report["applied"])}
    if include_inactive:
        block["inactive"] = list(report.get("inactive", []))
    return block


def _evaluate_all(recs: List[Dict[str, Any]], targets, cli_fs: Optional[str], lang: str) -> Dict[str, Dict[str, Any]]:
    """Evaluate every file on every target; the USB file system is ``--fs``, else the owner's setting for that device."""
    pb: Dict[str, Dict[str, Any]] = {}
    for r in recs:
        r["playback"] = {}                                             # only the players asked for are reported
        for prof, pl in targets:
            owner = prof.get("settings") or {}
            fs = cli_fs or owner.get("usb_filesystem")
            res = evaluate(r, prof, pl, usb_filesystem=fs, lang=lang)
            res["usb_filesystem"] = fs
            res["usb_filesystem_source"] = "cli" if cli_fs else ("settings" if owner.get("usb_filesystem") else None)
            res["audio_output"] = owner.get("audio_output")
            pb.setdefault(r["id"], {})[f"{prof['id']}/{pl['id']}"] = res
            r["playback"][f"{prof['id']}/{pl['id']}"] = res
        r["best_player"] = {}                                          # per device with two or more evaluated players
        for prof in {p["id"]: p for p, _ in targets}.values():
            played = [pl for p, pl in targets if p["id"] == prof["id"]]
            if len(played) >= 2:
                default = next((pl["id"] for pl in played if pl["default"]), played[0]["id"])
                r["best_player"][prof["id"]] = best_player({pl["id"]: r["playback"][f"{prof['id']}/{pl['id']}"] for pl in played},
                                                           default, {pl["id"]: pl["label"] for pl in played})
    return pb


def _label(rec: Dict[str, Any]) -> str:
    return rec["source"].get("real_name") or os.path.basename(rec["source"]["path"])


def _print_table(rows: List[List[Any]]) -> None:
    widths = [max(len(str(r[i])) for r in rows) for i in range(len(rows[0]))]
    for r in rows:
        print("  ".join(str(c).ljust(w) for c, w in zip(r, widths)).rstrip())


def _emit(command: str, payload: Dict[str, Any]) -> None:
    doc = {"schema": f"videosuite-{command}/1", "tool_version": __version__}
    doc.update(payload)
    print(json.dumps(doc, indent=1, ensure_ascii=False))


def _fmt_score(v: Optional[float]) -> str:
    return "n/a" if v is None else f"{v:.0f}"


def _print_verification(recs: List[Dict[str, Any]]) -> None:
    lines = []
    for r in recs:
        v = r["verification"]
        for f in v["flags"]:
            lines.append(f"  {_label(r)}: [{f['severity']}] {f['code']}: {f['detail']}")
        if v["vetoes"]:
            lines.append(f"  {_label(r)}: VERIFICATION VETO ({', '.join(v['vetoes'])}): measured evidence contradicts the name; it is left out of compare shortlists")
    if lines:
        print("\nVerification:")
        print("\n".join(lines))


def _facts_line(r: Dict[str, Any]) -> str:
    line = _facts_line_core(r)
    src = r["source"]
    if src.get("partial"):
        line += f" [partial download: probed {src['probed_bytes'] / 2**20:.0f} MiB of {r['container']['size_bytes'] / 2**30:.1f} GiB, {src['probe_coverage']}]"
    return line


def _facts_line_core(r: Dict[str, Any]) -> str:
    if r["source"]["probe_coverage"] == "failed":
        return f"{_label(r)}: could not be probed (is ffprobe working?) trust {r['verification']['trust_score']}"
    v, h = r["video"], r["hdr"]
    fps_text = ""
    if v.get("fps_mode") == "vfr":
        low, high = v.get("fps_min"), v.get("fps_max")
        fps_text = ", variable frame rate" + (f" ({low:.2f} to {high:.2f} fps)" if low and high else "")
    dv = h["dolby_vision"]
    dv_text = f" (DV {dv['sub_profile'] or dv['profile']}, {LAYER_TEXT.get(dv['el_type'], dv['el_type'])})" if dv["status"] == "ok" else (
        " (DV state unknown)" if dv["status"] == "unknown" and v["codec"] == "hevc" else "")
    audio = "+".join(f"{a['codec']} {a['channels']}ch" for a in r["audio"]) or "no audio"
    return (f"{_label(r)}: {v['codec']} {v['width']}x{v['height']} {v['bit_depth']}-bit{fps_text}, HDR {'+'.join(h['formats']) or 'none'}{dv_text}, "
            f"{audio}, trust {r['verification']['trust_score']}")


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="videosuite", description="Facts, device playback scores, quality ranking and pixel comparison for video files.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(sp: argparse.ArgumentParser, devices: bool) -> None:
        """The options every command shares (the device options only where playback is evaluated)."""
        sp.add_argument("paths", nargs="*", help="video files")
        sp.add_argument("--list", metavar="FILE", help="a text file with one video path per line (UTF-8), added to the paths")
        sp.add_argument("--json", action="store_true", help="print one JSON object (schema videosuite-<command>/1)")
        sp.add_argument("--deep-dv", action="store_true", help="read the Dolby Vision RPU (FEL/MEL; minutes per large file) instead of only its signalling")
        sp.add_argument("--no-cache", action="store_true", help="do not read or write the per-file record cache")
        sp.add_argument("--cache-dir", metavar="DIR", help=f"record cache folder (default {default_cache_dir()})")
        if devices:
            sp.add_argument("--device", default="all", help="device id or 'all' (default)")
            sp.add_argument("--player", default="all", help="player id of a specific --device, or 'all' (default: every player of the device)")
            sp.add_argument("--fs", choices=("fat32", "exfat", "ntfs"), help="file system of the USB drive")
            sp.add_argument("--lang", default="eng", help="preferred audio and subtitle language (default eng)")

    def partial(sp: argparse.ArgumentParser) -> None:
        """Describe ONE partial download (only facts and score; rank and compare need complete files)."""
        sp.add_argument("--real-size", type=int, metavar="BYTES", help="size in bytes of the COMPLETE file when the path is a partial download")
        sp.add_argument("--real-name", metavar="NAME", help="file name of the complete file (default: the name of the path); use --real-name=NAME when it starts with '-'")
        sp.add_argument("--coverage", choices=("head", "head_tail"), help="which parts of the partial file were downloaded (default head)")
        sp.add_argument("--probed-bytes", type=int, metavar="BYTES",
                        help="how many bytes were really downloaded (default: the size of the path; a sparse probe file is larger on paper)")

    fc = sub.add_parser("facts", help="print what is known about each file")
    common(fc, devices=False)
    partial(fc)
    sc = sub.add_parser("score", help="what each file will look and sound like on each device")
    common(sc, devices=True)
    partial(sc)
    sc.add_argument("--verbose", action="store_true", help="text output: list every uncertain HDR rule note instead of one summary line")
    rk = sub.add_parser("rank", help="rank files by picture quality and per device")
    common(rk, devices=True)
    rk.add_argument("--reports", required=True, help="folder with Comparizer pair reports (*.json)")
    rk.add_argument("--wq", type=float, default=0.5, help="weight of picture quality (default 0.5)")
    rk.add_argument("--wp", type=float, default=0.5, help="weight of playback (default 0.5)")
    rk.add_argument('--results', choices=('overall', 'device', 'both'), default='both')
    rk.add_argument('--records', metavar='FILE')
    rk.add_argument('--audio-output', choices=('tv_speakers', 'soundbar', 'avr'))
    rk.add_argument('--primary-player', metavar='ID')
    cp = sub.add_parser("compare", help="run the pixel comparison on the shortlisted files")
    common(cp, devices=True)
    cp.add_argument("--out", required=True, help="folder for the pair reports")
    cp.add_argument("--mode", choices=_MODES, default=None, help="fast over the shortlist; afterwards run --mode accurate on the top two yourself (a hint is printed)")
    cp.add_argument("--top", type=lambda v: max(1, int(v)), default=4, help="shortlist size K: up to 2K files are compared (default 4)")
    from videosuite.comparison_plan import add_compare_options
    add_compare_options(cp)
    qk = sub.add_parser('quick', help='metadata estimates without pixel measurements')
    qk.add_argument('--records', required=True, metavar='FILE')
    qk.add_argument('--results', required=True, choices=('overall', 'device', 'both'))
    qk.add_argument('--device')
    qk.add_argument('--player', default='all')
    qk.add_argument('--primary-player')
    qk.add_argument('--fs', choices=('fat32', 'exfat', 'ntfs'))
    qk.add_argument('--lang', default='eng')
    qk.add_argument('--audio-output', choices=('tv_speakers', 'soundbar', 'avr'))
    qk.add_argument('--json', action='store_true')
    dv = sub.add_parser("devices", help="list the device profiles and their players (no files needed)")   # none of the common path options
    dv.add_argument("--json", action="store_true", help="print one JSON object (schema videosuite-devices/1)")
    vr = sub.add_parser("version", help="report the suite version, schemas and capabilities (no files needed)")
    vr.add_argument("--json", action="store_true", help="print one JSON object (schema videosuite-version/1)")
    try:
        from videosuite.calibration.commands import add_calibrate_parser
    except ImportError as exc:
        fallback = sub.add_parser('calibrate', help='calibration package unavailable')
        fallback.add_argument('calibration_args', nargs=argparse.REMAINDER)
        fallback.set_defaults(calibration_import_error=str(exc))
    else:
        add_calibrate_parser(sub)
    return ap


def _cmd_version(args: argparse.Namespace) -> int:
    profiles_error = None
    try:
        profiles, report = _profiles_and_settings()
    except ProfileError as exc:
        profiles_error = str(exc)
        profiles, report = suite_settings.apply_settings({}, suite_settings.load_settings())
        for error in report["errors"]:
            print(f"videosuite: settings: {error}", file=sys.stderr)
    result = {
        "schemas": {name: f"videosuite-{name}/1" for name in
                    ("facts", "score", "rank", "compare", "devices", "version", "settings")},
        "facts_version": FACTS_VERSION, "engine_tag": pixel.ENGINE_TAG, "engine_files": list(pixel.ENGINE_FILES),
        "rules_versions": {device: profile["rules_version"] for device, profile in profiles.items()},
        "python": platform.python_version(), "capabilities": CAPABILITIES, "settings": _settings_block(report, include_inactive=False),
    }
    result["schemas"]["record"] = "media-record/1"
    result['schemas'].update({'compare-plan': 'videosuite-compare-plan/1', 'record-snapshot': 'videosuite-record-snapshot/1', 'quick': 'videosuite-quick/1'})
    if profiles_error is not None:
        result["profiles_error"] = profiles_error
    if args.json:
        _emit("version", result)
    else:
        state = "loaded" if report["loaded"] else "not found"
        print(f"videosuite {__version__} (engine {pixel.ENGINE_TAG}, Python {result['python']}, facts version {FACTS_VERSION}); "
              f"settings: {report['path']} ({state})")
    return EXIT_OK


def _cmd_devices(args: argparse.Namespace, profiles: Dict[str, Dict[str, Any]], report: Dict[str, Any]) -> int:
    devices = []
    for prof in profiles.values():
        players = []
        for pl in prof["players"]:
            counts = dict.fromkeys(CONFIDENCE, 0)                      # all six keys, zero-filled; counted AFTER the owner's overrides
            for section in _RULE_SECTIONS:
                for rule in (pl.get(section) or {}).values():          # behaviour is optional (an absent section counts 0)
                    counts[rule["conf"]] += 1
            overrides = [{k: a[k] for k in ("rule", "source", "reason", "confidence")} for a in report["applied"]
                         if a["device"] == prof["id"] and a["player"] == pl["id"]]
            players.append({"id": pl["id"], "label": pl["label"], "default": bool(pl["default"]), "rule_counts": counts,
                            "overrides": overrides})
        owner = prof.get("settings") or {}
        devices.append({"id": prof["id"], "label": prof["label"], "rules_version": prof["rules_version"],
                        "verified_by_owner": prof["verified_by_owner"], "display": prof["display"], "players": players,
                        "settings": {"usb_filesystem": owner.get("usb_filesystem"), "audio_output": owner.get("audio_output")}})
    if args.json:
        _emit("devices", {"devices": devices, "settings": _settings_block(report)})
        return EXIT_OK
    state = "loaded" if report["loaded"] else ("could not be used; defaults in use" if report["errors"] else "not found; defaults in use")
    print(f"settings: {report['path']} ({state})")
    for d in devices:
        for p in d["players"]:
            c = p["rule_counts"]
            print(f"{d['id']}/{p['id']}{' (default)' if p['default'] else ''}: {d['label']} - {p['label']}; rules "
                  + ", ".join(f"{c[k]} {k}" for k in CONFIDENCE if c[k]) + (" (verified by owner)" if d["verified_by_owner"] else "")
                  + (f" ({len(p['overrides'])} rule(s) set by your settings)" if p["overrides"] else ""))
    return EXIT_OK


def _cmd_facts(args: argparse.Namespace, recs: List[Dict[str, Any]]) -> int:
    if args.json:
        _emit("facts", {"records": recs})
        return EXIT_OK
    print("\n".join(_facts_line(r) for r in recs))
    _print_verification(recs)
    return EXIT_OK


def _fs_line(result: Dict[str, Any]) -> Optional[str]:
    """``  USB drive file system: exFAT (from your settings)`` for a known file system, else None."""
    fs = result.get("usb_filesystem")
    if not fs:
        return None
    where = {"cli": "--fs", "settings": "from your settings"}.get(result.get("usb_filesystem_source"), "")
    return f"  USB drive file system: {_FS_NAMES.get(fs, fs)}" + (f" ({where})" if where else "")


def _cmd_score(args: argparse.Namespace, recs: List[Dict[str, Any]], targets, pb, report: Dict[str, Any]) -> int:
    if args.json:
        _emit("score", {"records": recs, "settings": _settings_block(report)})
        return EXIT_OK
    for prof, pl in targets:
        key = f"{prof['id']}/{pl['id']}"
        print(f"\n{prof['label']} - {pl['label']}  [{key}]")
        fs_line = _fs_line(pb[recs[0]["id"]][key])                     # one file system per device: the same for every file
        if fs_line:
            print(fs_line)
        rows = [["file", "verdict", "score", "range", "evidence", "you will see", "you will hear", "subtitles"]]
        for r in recs:
            e = pb[r["id"]][key]
            subs = e["subtitle_choice"] or ("none usable" if r.get("subtitles") else "-")
            rows.append([_label(r), e["verdict"], f"{e['score']:.0f}", f"{e['score_range'][0]:.0f}-{e['score_range'][1]:.0f}", e["evidence"],
                         e["effective_hdr"], e["effective_audio"] or "-", subs])
        _print_table(rows)
        for r in recs:
            e = pb[r["id"]][key]
            lines = _issue_lines(e["issues"], args.verbose) + [f"    hint: {h}" for h in e["hints"]]
            if lines:
                print(f"  {_label(r)}:")
                print("\n".join(lines))
    hints = [(r, prof) for r in recs for prof in {p["id"]: p for p, _ in targets}.values() if prof["id"] in r["best_player"]]
    if hints:
        print("\nBest player per device:")
        for r, prof in hints:
            print(f"  {_label(r)}: {prof['label']}: {r['best_player'][prof['id']]['reason']}")
    _print_verification(recs)
    print(f"\n{EVIDENCE_LEGEND}")
    return EXIT_OK


def _issue_lines(issues: List[Dict[str, Any]], verbose: bool) -> List[str]:
    """Every issue as ``    [severity/confidence] message``, in fusion's severity order (stable within a severity).

    The many ``hdr_uncertain`` notes (one per file and player, long, info level) are folded into one short line unless ``--verbose``."""
    ordered = sorted(issues, key=lambda i: _TEXT_SEVERITY.get(i["severity"], len(_TEXT_SEVERITY)))
    lines, folded = [], []
    for i in ordered:
        if i.get("code") == "hdr_uncertain" and not verbose:
            folded.append(i)
        else:
            lines.append(f"    [{i['severity']}/{i['confidence']}] {i['message']}")
    if folded:
        conf = max((i["confidence"] for i in folded), key=lambda c: CONFIDENCE.index(c) if c in CONFIDENCE else len(CONFIDENCE))
        lines.append(f"    [info/{conf}] the HDR picture path is not verified on this player (--verbose gives the reason)")   # info goes last
    return lines


_LEAN_WORDS = ("same", "even", "uncertain", None)           # picture_lean values that are words, not file ids
_PREFERENCE_WHY = {"same": "pictures measure the same", "even": "no overall picture lead",
                   "uncertain": "frames could not be matched well enough to call a difference"}


def _named_share_fields(row: Dict[str, Any], labels: Dict[str, str]) -> Dict[str, Any]:
    """The row with the ids in ``same_picture_as``, ``even_with``, ``partly_matched``,
    ``preferences[].other`` and the rule entries turned into
    file labels (as every other rank field)."""
    for key in ("same_picture_as", "even_with", "partly_matched"):
        if key in row:
            row[key] = [labels.get(i, i) for i in row[key]]
    if "preferences" in row:
        row["preferences"] = [dict(p, other=labels.get(p["other"], p["other"])) for p in row["preferences"]]
    for key in ("rule_wins", "rule_losses"):                   # format-rule decisions: the file and the picture lean by label
        if key in row:
            row[key] = [dict(r, other=labels.get(r["other"], r["other"]),
                             picture_lean=r["picture_lean"] if r["picture_lean"] in _LEAN_WORDS else labels.get(r["picture_lean"], r["picture_lean"]))
                        for r in row[key]]
    return row


_NO_CLEAR_PICK = {"uncertain": "the frames could not be matched well enough to call a picture difference",
                  "balanced": "the measured pictures show no overall lead"}


def _named_pick(pick: Optional[Dict[str, Any]], labels: Dict[str, str]) -> Optional[Dict[str, Any]]:
    """``no_clear_pick`` with the file labels next to the ids."""
    return dict(pick, labels=[labels[i] for i in pick["ids"]]) if pick else None


def _print_no_clear_pick(pick: Optional[Dict[str, Any]]) -> None:
    if pick:
        print(f"  no clear pick: {' and '.join(pick['labels'])} share first place ({_NO_CLEAR_PICK[pick['reason']]}); the smaller file is listed first")


def _cmd_rank(args: argparse.Namespace, recs: List[Dict[str, Any]], targets, pb, report: Dict[str, Any]) -> int:
    ids = [r["id"] for r in recs]
    id_of = {_label(r): r["id"] for r in recs}
    labels = {r["id"]: _label(r) for r in recs}
    sizes = {r["id"]: r["container"].get("size_bytes") or 0 for r in recs}
    items = []
    stale, legacy = [], []
    current = _current_file_states(recs)
    for item in _scan_pair_reports(args.reports, getattr(args, "lang", None)):
        if item["name1"] in id_of and item["name2"] in id_of:
            reason = _stale_reason(item, current)
            if reason:                                                 # made from other files or by another engine: it says nothing about these files
                stale.append({"name1": item["name1"], "name2": item["name2"], "mode": item["pair"]["mode"], "reason": reason})
                continue
            if item["files"] is None:
                legacy.append({"name1": item["name1"], "name2": item["name2"]})
            items.append((id_of[item["name1"]], id_of[item["name2"]], item["pair"]))
            if item["pair"]["warning"]:
                print(f"warning: {item['name1']} vs {item['name2']}: {item['pair']['warning']}", file=sys.stderr)
    pairs = merge_pairs(items)                                         # one pair per unordered pair: accurate over fast, then newest
    quality = rank_quality(ids, pairs, sizes, labels)
    conflicts = head_to_head_conflicts(quality, pairs)
    have = {frozenset(k) for k in pairs}
    result = {"quality": [_named_share_fields(dict(q, label=labels[q["id"]]), labels) for q in quality],
              "no_clear_pick": _named_pick(no_clear_pick(quality, pairs), labels),
              "share_scale": copy.deepcopy(SHARE_SCALE),
              "same_picture_groups": [[labels[i] for i in g] for g in equivalence_classes(ids, pairs)],
              "not_compared": [labels[q["id"]] for q in quality if q["games"] == 0],
              "missing_pairs": [[labels[a], labels[b]] for a, b in itertools.combinations(ids, 2) if frozenset((a, b)) not in have],
              "weights": {"quality": args.wq, "playback": args.wp}, "devices": {},
              "stale_reports": stale, "legacy_reports": legacy,
              "head_to_head_conflicts": [{"winner": labels[c["winner"]], "ranked_above": labels[c["ranked_above"]]} for c in conflicts]}
    neutral = {q["id"]: q for q in quality}
    for prof, pl in targets:
        key = f"{prof['id']}/{pl['id']}"
        eff = {i: pb[i][key]["effective_hdr_class"] for i in ids}
        dev_pairs, demoted = demote_format_wins(pairs, eff)           # a format win only counts where this player can show the format
        dev_quality = rank_quality(ids, dev_pairs, sizes, labels)
        fused = fuse(dev_quality, {i: pb[i][key] for i in ids}, args.wq, args.wp, labels)
        fused["quality_basis"] = "device" if demoted else "neutral"
        fused["no_clear_pick"] = _named_pick(no_clear_pick(fused["ranking"], dev_pairs, "device_rank"), labels)
        fused["format_credit_removed"] = [{"a": labels[d["a"]], "b": labels[d["b"]], "rule": d["rule"], "shown_as": d["shown_as"],
                                           "measured": d["measured"], "winner": labels[d["winner"]] if d["winner"] else None} for d in demoted]
        for section in ("ranking", "will_not_play", "not_compared"):
            for row in fused[section]:
                row["neutral_quality_score"] = neutral[row["id"]]["quality_score"]
                row["neutral_quality_rank"] = neutral[row["id"]]["rank"]
                _named_share_fields(row, labels)
        result["devices"][key] = fused
    result["settings"] = _settings_block(report) if report else None
    if hasattr(args, 'run_metadata'):
        result.update(args.run_metadata)
        expected = len(result['candidates']) * (len(result['candidates']) - 1) // 2
        scheduled = len(ids) * (len(ids) - 1) // 2
        result['coverage'] = dict(expected_pairs=expected, scheduled_pairs=scheduled,
                                  completed_pairs=len(pairs), missing_pairs=expected - len(pairs))
    if args.json:
        _emit("rank", result)
        return EXIT_OK
    print("Ranking share (device-neutral; 50 = even; relative to this set of files, not a picture grade):")
    _print_table([["#", "file", "share", "pairs"]] + [[q["rank"], q["label"], _fmt_score(q["quality_score"]), q["games"]] for q in result["quality"]])
    _print_no_clear_pick(result["no_clear_pick"])
    for group in result["same_picture_groups"]:
        if len(group) > 1:
            print("  same picture: " + " = ".join(group))
    for q in result["quality"]:
        for p in q.get("preferences") or []:
            if p["preferred"]:
                why = _PREFERENCE_WHY.get(p.get("picture"), _PREFERENCE_WHY["same"])
                print(f"  preference ({why}): {q['label']} over {p['other']}" + (f" ({p['rule']})" if p["rule"] else ""))
    for q in result["quality"]:
        for w in q.get("rule_wins") or []:                       # the same sentence as the device rows' rule_notes
            print("  format rule: " + rule_sentence(q["label"], w["other"], w["rule"], w["picture_lean"], w.get("score_gap"),
                                                    w.get("picture_checks"), w.get("picture_scores")))
    if result["not_compared"]:
        print("  not compared yet: " + ", ".join(result["not_compared"]))
    for c in result["head_to_head_conflicts"]:
        print(f"  note: {c['winner']} beat {c['ranked_above']} head to head but ranks below it overall "
              "(quality scores are averages over all pairs of this set)")
    if stale:
        print(f"  ignored {len(stale)} stale report(s) (made from files that have changed since, or by an older comparison engine): "
              + ", ".join(f"{s['name1']} vs {s['name2']} ({s['reason']})" for s in stale))
    _print_verification(recs)
    for prof, pl in targets:
        key = f"{prof['id']}/{pl['id']}"
        fused = result["devices"][key]
        print(f"\n{prof['label']} - {pl['label']}  [{key}]")
        if fused["ranking"]:
            _print_table([["#", "file", "score", "share", "playback", "verdict", "you will see"]] +
                         [[r["device_rank"], r["label"], f"{r['device_score']:.1f}", _fmt_score(r["quality_score"]), f"{r['playback_score']:.0f}",
                           r["verdict"], r["effective_hdr"]] for r in fused["ranking"]])
            scores = [r["device_score"] for r in fused["ranking"]]
            if scores != sorted(scores, reverse=True):
                print("  (ordered by ranking score: an uncertain playback score counts a little less, and a broken picture goes last)")
        _print_no_clear_pick(fused["no_clear_pick"])
        for why in dict.fromkeys(r["why"] for r in fused["ranking"] if r["why"]):          # both rows of a swapped pair share one text
            print(f"  why: {why}")
        for r in fused["will_not_play"]:
            print(f"  will not play: {r['label']}: {r['reasons'][0] if r['reasons'] else 'see the issues list'}")
        for d in fused["format_credit_removed"]:
            m1, m2 = d["measured"]
            if m1 is None or m2 is None:
                tail = "; no measured scores, so a tie)"
            elif d["winner"] is None:
                tail = f"; measured picture {m1:.1f} vs {m2:.1f}, a tie)"
            else:
                tail = f"; measured picture {m1:.1f} vs {m2:.1f}, {d['winner']} is ahead)"
            ca, cb = pb[id_of[d["a"]]][key]["effective_hdr_class"], pb[id_of[d["b"]]][key]["effective_hdr_class"]
            if ca == cb:
                print(f"  format credit not counted on this player (both files look the same here): {d['a']} vs {d['b']} "
                      f"({d['rule']}; both shown as {_SHOWN[ca]}{tail}")
            else:                                                       # the winner's format is shown no better than the loser's
                print(f"  format credit not counted on this player (it does not show the winner's advantage): {d['a']} vs {d['b']} "
                      f"({d['rule']}; shown as {_SHOWN[ca]} and {_SHOWN[cb]}{tail}")
        if fused["crossing_note"]:
            print(f"  crossing point: {fused['crossing_note']}")
        if fused["not_compared"]:
            print("  not compared (no picture data): " + ", ".join(f"{r['label']} (playback {r['playback_score']:.0f}, {r['verdict']})" for r in fused["not_compared"]))
    if result["missing_pairs"]:
        print(f"\n{len(result['missing_pairs'])} pair(s) have no comparison report yet; run: python -m videosuite compare FILES --out {args.reports}")
    print(f"\n{EVIDENCE_LEGEND}")
    return EXIT_OK


def _cmd_compare(args: argparse.Namespace, recs: List[Dict[str, Any]], pb, runner, report: Dict[str, Any]) -> int:
    if os.environ.get("VIDEOSUITE_OFFLINE") == "1":
        from videosuite.offline_runtime import preflight, OfflineAssetsError
        try:
            preflight(pixel.ROOT)
        except OfflineAssetsError as exc:
            print(str(exc), file=sys.stderr)
            return EXIT_FAILED
    by_id = {r["id"]: r for r in recs}
    sl = {'keep': list(by_id), 'dropped': []} if args.all_candidates else shortlist(recs, pb, k=args.top)
    keep = sorted((by_id[i] for i in sl["keep"]), key=lambda r: pixel.path_order_key(r["source"]["path"]))
    est = estimate_pixel_minutes(len(keep), args.mode, keep)
    log = sys.stderr if args.json else sys.stdout
    deep = "; reading the Dolby Vision metadata adds several minutes per file" if getattr(args, "deep_dv", False) else ""
    print(f"{len(keep)} file(s) shortlisted, {est['pairs']} pair(s), roughly {est['minutes']} minutes ({args.mode}; rough estimate{deep})",
          file=log, flush=True)
    for d in sl["dropped"]:
        print(f"  skipped {_label(by_id[d['id']])}: {d['reason']}", file=log)
    results = []
    failed = 0
    pairs = list(itertools.combinations(keep, 2))
    for i, (a, b) in enumerate(pairs, 1):
        prefix = f"  [{i}/{len(pairs)}] {_label(a)} vs {_label(b)}"

        def on_progress(pct, msg, elapsed, prefix=prefix):
            mins = int(elapsed // 60)
            if pct is None:
                line = f"{prefix}: still running ({mins} min elapsed)"
            else:
                eta = f", about {max(1, round(elapsed * (100 - pct) / pct / 60))} min left" if 5 <= pct < 100 else ""
                line = f"{prefix}: {pct}% {msg} ({mins} min elapsed{eta})"
            print(line, file=log, flush=True)

        print(f"{prefix}: started ({args.mode})", file=log, flush=True)
        try:
            out = run_pair(a["source"]["path"], b["source"]["path"], args.out, args.mode, runner=runner, on_progress=on_progress)
        except OSError as exc:                                         # a locked report, a failed unlink or replace: this pair fails, the others still run
            print(f"  {_label(a)} vs {_label(b)}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            out = None
        reason = None if out else pixel.failure_reason(a["source"]["path"], b["source"]["path"], args.out, args.mode)
        ended = "done" if out else "not the same film or cut, not compared" if reason else "FAILED"
        print(f"  {_label(a)} vs {_label(b)}: {ended}", file=log, flush=True)
        results.append({"a": _label(a), "b": _label(b), "report": str(out) if out else None,
                        **({"reason": reason, "ids": [a["id"], b["id"]]} if reason else {})})
        failed += 0 if out else 1
    if args.json:
        extra = {}
        if hasattr(args, 'plan_document'):
            plan = args.plan_document
            total = len(plan['candidates'])
            expected = total * (total - 1) // 2
            completed = len(results) - failed
            extra = {k: plan[k] for k in ('results', 'selection', 'records', 'candidates', 'records_digest', 'failures')}
            extra['coverage'] = dict(expected_pairs=expected, scheduled_pairs=len(pairs), completed_pairs=completed,
                                     missing_pairs=expected - completed)
            if 'selected' in plan:
                extra.update({k: plan[k] for k in ('selected', 'evaluated_players')})
        _emit("compare", {"mode": args.mode, "estimate": est, "shortlist": [_label(r) for r in keep],
                          "dropped": [{"file": _label(by_id[d["id"]]), "reason": d["reason"]} for d in sl["dropped"]],
                          "pairs": results, "failed": failed, "settings": _settings_block(report) if report else None, **extra})
    elif keep:
        print(f"\nNext: python -m videosuite rank FILES --reports {args.out}" + ("   (then compare --mode accurate on the top two)" if args.mode == "fast" else ""))
    return EXIT_FAILED if failed else EXIT_OK


def _run_comparison(args, build_fn, runner):
    """New compare paths validate immutable facts before any output or worker starts."""
    from videosuite.comparison_plan import build_candidates, plan_comparison, load_run_targets
    from videosuite.record_snapshot import read_record_snapshot
    if args.all_candidates and args.mode != 'accurate':
        raise UsageError('--all-candidates requires --mode accurate')
    paths = _gather_paths(args)
    _check_unique(paths)
    if args.plan and not args.all_candidates:
        raise UsageError('--plan requires --all-candidates')
    targets, report = [], {}
    if args.results != 'overall':
        targets, report = load_run_targets(device=args.device, player=args.player, primary_player=args.primary_player,
                                            fs=args.fs, audio_output=args.audio_output)
    if args.records:
        snapshot = read_record_snapshot(Path(args.records), paths)
        recs, candidates = snapshot['records'], snapshot['candidates']
    else:
        if build_fn is None and not _ffprobe_available():
            return EXIT_NO_FFPROBE
        build = build_fn or functools.partial(build_record, deep_dv=args.deep_dv)
        failures, recs = [], []
        for p in paths:
            try:
                built = _records([p], build, Path(args.cache_dir) if args.cache_dir else None,
                                 not args.no_cache and not args.plan)
                if not built or built[0]['source']['probe_coverage'] == 'failed':
                    raise ValueError('could not be probed')
                recs.extend(built)
            except (OSError, ValueError) as exc:
                failures.append(dict(path=p, reason=str(exc)))
        candidates = build_candidates(paths, recs, failures)
    args.plan_document = plan_comparison(recs, candidates, results=args.results)
    if args.primary_player and args.results != 'overall':
        args.plan_document.update(selected=dict(device=args.device, player=args.primary_player),
                                  evaluated_players=[pl['id'] for _, pl in targets])
    if args.plan:
        _emit('compare-plan', args.plan_document)
        return EXIT_OK
    if not recs:
        return EXIT_NO_FILES
    _prepare_out_dir(args.out)
    pb = _evaluate_all(recs, targets, args.fs, args.lang) if targets else {}
    return _cmd_compare(args, recs, pb, runner, report)


def _run_rank(args, build_fn):
    from videosuite.comparison_plan import build_candidates, load_run_targets
    from videosuite.record_snapshot import read_record_snapshot, make_record_snapshot
    for flag in ('wq', 'wp'):
        if not math.isfinite(getattr(args, flag)) or getattr(args, flag) < 0:
            raise UsageError(f'--{flag} must be a number that is zero or more')
    if args.wq + args.wp <= 0:
        raise UsageError('--wq and --wp cannot both be zero')
    if not os.path.isdir(args.reports):
        raise UsageError(f'--reports folder not found: {args.reports}')
    paths = _gather_paths(args)
    _check_unique(paths)
    targets, report = [], {}
    if args.results != 'overall':
        targets, report = load_run_targets(device=args.device, player=args.player, primary_player=args.primary_player,
                                            fs=args.fs, audio_output=args.audio_output)
    if args.records:
        snapshot = read_record_snapshot(Path(args.records), paths)
        recs = snapshot['records']
    else:
        if build_fn is None and not _ffprobe_available():
            return EXIT_NO_FFPROBE
        recs = _records(paths, build_fn or functools.partial(build_record, deep_dv=args.deep_dv),
                        Path(args.cache_dir) if args.cache_dir else None, not args.no_cache)
        recs = [r for r in recs if r['source']['probe_coverage'] != 'failed']
        snapshot = make_record_snapshot(recs, build_candidates(paths, recs))
    if not recs:
        return EXIT_NO_FILES
    args.run_metadata = dict(results=args.results, selection='all', candidates=snapshot['candidates'],
                             records_digest=snapshot['records_digest'])
    if args.primary_player and args.results != 'overall':
        args.run_metadata.update(selected=dict(device=args.device, player=args.primary_player),
                                  evaluated_players=[pl['id'] for _, pl in targets])
    pb = _evaluate_all(recs, targets, args.fs, args.lang) if targets else {}
    return _cmd_rank(args, recs, targets, pb, report)


def _run_quick(args):
    from videosuite.comparison_plan import load_run_targets
    from videosuite.record_snapshot import read_record_snapshot, MAX_BYTES
    from videosuite.quick import recommend
    try:
        with Path(args.records).open('rb') as stream:
            raw = stream.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError('snapshot exceeds 20 MiB')
        paths = [c['path'] for c in json.loads(raw)['candidates']]
    except (OSError, KeyError, TypeError, UnicodeError) as exc:
        raise UsageError(f'invalid snapshot: {exc}') from exc
    snapshot = read_record_snapshot(Path(args.records), paths, require_full=False)
    targets, report = [], {}
    if args.results != 'overall':
        if not args.device or args.device == 'all':
            raise UsageError('Quick Device/Both requires a specific --device')
        targets, report = load_run_targets(device=args.device, player=args.player, primary_player=args.primary_player,
                                            fs=args.fs, audio_output=args.audio_output)
    failures = [dict(path=c['path'], reason=c['reason']) for c in snapshot['candidates'] if c['status'] != 'ready']
    doc = recommend(snapshot['records'], results=args.results, device=args.device if targets else None,
                    player=args.player if targets else None, primary_player=args.primary_player if targets else None,
                    targets=targets, fs=args.fs, lang=args.lang, failures=failures)
    doc['settings'] = _settings_block(report) if report else None
    if args.json:
        _emit('quick', doc)
    else:
        print('Quick estimates from metadata; no measured picture or device quality scores.')
        for label, order in [('Overall', doc['overall']), *doc['devices'].items()]:
            if order is not None:
                print(label + ': ' + json.dumps(order, ensure_ascii=False))
    return EXIT_OK


def main(argv: Optional[Sequence[str]] = None, build_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
         runner: Optional[Callable[..., Any]] = None) -> int:
    """Run one command; returns the exit code. ``build_fn`` and ``runner`` are injectable for tests."""
    for stream in (sys.stdout, sys.stderr):      # a piped stdout is cp1252 on Windows: never crash on a Cyrillic/CJK file name
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass
    args = _build_parser().parse_args(argv)
    if args.cmd == 'compare' and args.mode is None:
        args.mode = 'accurate' if args.all_candidates else 'fast'
    if args.cmd == "calibrate":
        error = getattr(args, 'calibration_import_error', None)
        if error is not None:
            print(f'videosuite: calibration unavailable: {error}', file=sys.stderr)
            return EXIT_FAILED
        try:
            from videosuite.calibration.commands import dispatch
        except ImportError as exc:
            print(f'videosuite: calibration unavailable: {exc}', file=sys.stderr)
            return EXIT_FAILED
        return dispatch(args, build_fn=build_fn)
    if args.cmd == "version":
        return _cmd_version(args)
    if args.cmd == "devices":                                          # no paths, no ffprobe, no cache: dispatched before _gather_paths
        try:
            return _cmd_devices(args, *_profiles_and_settings())
        except ProfileError as exc:
            print(f"videosuite: {exc}", file=sys.stderr)
            return EXIT_USAGE
    try:
        if args.cmd == 'quick':
            return _run_quick(args)
        if args.cmd == 'compare' and (args.all_candidates or args.plan or args.records or args.results != 'both' or args.primary_player or args.audio_output):
            return _run_comparison(args, build_fn, runner)
        if args.cmd == 'rank' and (args.records or args.results != 'both' or args.primary_player or args.audio_output):
            return _run_rank(args, build_fn)
        _check_partial(args)
        if args.cmd == "rank":
            for flag in ("wq", "wp"):
                if not (math.isfinite(getattr(args, flag)) and getattr(args, flag) >= 0):
                    raise UsageError(f"--{flag} must be a number that is zero or more")
            if args.wq + args.wp <= 0:
                raise UsageError("--wq and --wp cannot both be zero")
            if not os.path.isdir(args.reports):
                raise UsageError(f"--reports folder not found: {args.reports}")
        if args.cmd == "compare":                                      # before the records are built (minutes): fail on an unusable --out at once
            _prepare_out_dir(args.out)
        paths = _gather_paths(args)
        if args.cmd in ("rank", "compare"):
            _check_unique(paths)
        targets, settings_report = [], {}
        if args.cmd != "facts":
            profiles, settings_report = _profiles_and_settings(args.fs)
            targets = _select_targets(profiles, args.device, args.player)
    except (UsageError, ProfileError, ValueError) as exc:
        print(f"videosuite: {exc}", file=sys.stderr)
        return EXIT_USAGE
    if build_fn is None:
        if not _ffprobe_available():
            print("videosuite: ffprobe was not found; install the Video Comparator's tools (setup\\setup_windows.bat) or put ffprobe on PATH", file=sys.stderr)
            return EXIT_NO_FFPROBE
        build = functools.partial(build_record, deep_dv=args.deep_dv)
        if getattr(args, "real_size", None) is not None:               # a head of a larger file
            build = functools.partial(build, whole_file=False)
    else:
        build = build_fn
    cache_dir = Path(args.cache_dir) if args.cache_dir else default_cache_dir()
    if args.deep_dv:
        cache_dir = cache_dir / "deep"                                 # records with RPU facts never mix with signalling-only ones
    use_cache = not args.no_cache
    real_size = getattr(args, "real_size", None)
    if real_size is not None:                                          # one partial file: its record is never cached
        base, use_cache = build, False
        probed = args.probed_bytes
        build = lambda p: mark_partial(base(p), probed_bytes=os.path.getsize(p) if probed is None else probed, real_size=real_size,   # noqa: E731
                                       real_name=args.real_name or os.path.basename(p), coverage=args.coverage or "head")
    recs = _records(paths, build, cache_dir, use_cache)
    if not recs:
        print("no readable files", file=sys.stderr)
        return EXIT_NO_FILES
    if args.cmd == "facts":
        return _cmd_facts(args, recs)
    pb = _evaluate_all(recs, targets, args.fs, args.lang)
    if args.cmd == "score":
        return _cmd_score(args, recs, targets, pb, settings_report)
    if args.cmd == "rank":
        return _cmd_rank(args, recs, targets, pb, settings_report)
    return _cmd_compare(args, recs, pb, runner, settings_report)
