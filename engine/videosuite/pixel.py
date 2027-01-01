"""The pixel stage: run the existing Comparizer CLI for one pair, safely and resumably.

Run ``--mode fast`` over the shortlist first, then ``--mode accurate`` on the top two: the two modes never satisfy each
other because the mode is part of the report name and of the sidecar that decides whether a finished report is reused.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from html_report_generator import DIFFERENT_PICTURES_TEXT
from videosuite.pipeline import atomic_write_json

ROOT = Path(__file__).resolve().parents[1]
_BAD = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
ENGINE_FILES = (
    "audio_analyzer.py", "axis_scoring.py", "bounded_subprocess.py", "brightness_bands.py", "color_analysis.py",
    "config.py", "decision_engine.py", "dolby_vision_analyzer.py", "enhanced_comparator.py", "error_handler.py",
    "exceptions.py", "fast_comparator.py", "ffmpeg_locator.py", "frame_cache.py", "frame_extractor.py",
    "gpu_accelerator.py", "grain_analyzer.py", "halo_detector.py", "hdr_implementation.py", "hdr_tonemap.py",
    "html_report_generator.py", "letterbox.py", "logging_config.py", "motion_integrity.py", "neural_iqa.py",
    "nriqa_metrics.py", "remux_planner.py", "runtime_bootstrap.py", "smart_sampler.py", "streaming_processor.py",
    "texture_analyzer.py", "utils.py", "video_comparator.py",
    "videosuite/facts.py",                  # the engine takes its video rate and frame rate mode from there
)
_STEM_LENGTH = 30
PROGRESS_POLL_S = 15.0                      # how often the engine log is read for a new "[NN%] message" line
HEARTBEAT_S = 300.0                         # a "still running" report after this long without a new percent
_PROGRESS_RE = re.compile(r"^\[(\d{1,3})%\]\s*(.*)$")


def engine_import_closure(root: Path = ROOT, entry: str = "video_comparator") -> List[str]:
    """Sorted top-level Python files reachable through absolute imports anywhere in the entry's code."""
    pending, seen = [entry], set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        tree = ast.parse((root / f"{name}.py").read_bytes())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imports = [node.module]
            else:
                continue
            for imported in imports:
                module = imported.split(".", 1)[0]
                if module not in seen and (root / f"{module}.py").is_file():
                    pending.append(module)
    return sorted(f"{name}.py" for name in seen)


def compute_engine_tag(root: Path = ROOT, files: Sequence[str] = ENGINE_FILES) -> str:
    """Eight hex characters over engine content, stable across mtimes and LF/CRLF checkouts."""
    h = hashlib.sha1()
    for name in sorted(files):
        try:
            data = (root / name).read_bytes().replace(b"\r\n", b"\n")
        except OSError:
            data = b"<missing>"
        h.update(name.encode("utf-8") + b"\0" + hashlib.sha1(data).digest())
    return h.hexdigest()[:8]


ENGINE_TAG = compute_engine_tag()


_TAIL_LENGTH = 14                          # the end of a long name (often the release group) kept in the report name
_CUT = " .-_+"                              # where a long name may be cut
_JOIN = "~"                                 # marks the cut between the start and the end of a long name


def _clean(name: str) -> str:
    return _BAD.sub("_", os.path.splitext(os.path.basename(name))[0]).rstrip(" .")


def _tail(stem: str) -> str:
    """The end of a long name (up to ``_TAIL_LENGTH``), starting after a separator where one is near."""
    tail = stem[-_TAIL_LENGTH:]
    for i in range(len(stem) - _TAIL_LENGTH, len(stem)):              # the longest end that starts after a separator
        if stem[i - 1] in _CUT:
            tail = stem[i:]
            break
    return tail.lstrip(_CUT) or stem[-_TAIL_LENGTH:]


def _head(stem: str, room: int) -> str:
    """The start of a name in at most ``room`` characters, ending at a separator where one is near."""
    if room <= 0:
        return ""
    head = stem[:room]
    cut = max((head.rfind(c) for c in _CUT), default=-1)
    if room < len(stem) and stem[room] not in _CUT and cut >= room // 2:
        head = head[:cut]
    return head.rstrip(_CUT) or stem[:room].strip(_CUT)


def _join(*parts: str) -> str:
    return _JOIN.join(p for p in parts if p)


def _same_char(a: str, b: str) -> bool:
    return a == b or a.lower() == b.lower()


def _differing_part(stem: str, other: str, same: Callable[[str, str], bool] = _same_char) -> str:
    """The part of ``stem`` between what it shares with ``other`` at the start and at the end (cut at separators).

    Capitals do not count as a difference (``same``), because two names that differ only in capitals read the same.
    """
    p = 0
    while p < min(len(stem), len(other)) and same(stem[p], other[p]):
        p += 1
    while p > 0 and stem[p - 1] not in _CUT:                          # back to the start of the token that differs
        p -= 1
    s = 0
    while s < min(len(stem), len(other)) - p and same(stem[-1 - s], other[-1 - s]):
        s += 1
    while s > 0 and stem[len(stem) - s] not in _CUT:                  # back to the end of the token that differs
        s -= 1
    return stem[p:len(stem) - s].strip(_CUT)


def _differing_folder(name: str, other: str) -> str:
    """For two files with one name: the nearest folder of ``name`` that is not the same in ``other`` ('' when all are)."""
    mine, theirs = Path(name).parent.parts[::-1], Path(other).parent.parts[::-1]
    for n, part in enumerate(mine):
        if n >= len(theirs) or part.casefold() != theirs[n].casefold():
            return _BAD.sub("_", part).strip(_CUT)
    return ""


def _same_name_stem(name: str, other: str) -> str:
    """The short form for two files whose names read the same: the folder tells them apart, else the file type or the
    capitals (``Movie.2026.1080p~Blu-ray``). At most ``_STEM_LENGTH`` characters."""
    stem, other_stem = _clean(name), _clean(other)
    pairs = ((_differing_folder(name, other), _differing_folder(other, name)),
             (os.path.splitext(name)[1].strip("."), os.path.splitext(other)[1].strip(".")),
             (_differing_part(stem, other_stem, str.__eq__), _differing_part(other_stem, stem, str.__eq__)))
    for mid, other_mid in pairs:
        if mid and mid.casefold() != other_mid.casefold():
            break
    else:
        mid = pairs[2][0]
    mid = mid[:_TAIL_LENGTH - 2].rstrip(_CUT)
    if len(_join(stem, mid)) <= _STEM_LENGTH:
        return _join(stem, mid)
    tail = _tail(stem) if len(stem) > _STEM_LENGTH else ""
    return _join(_head(stem, _STEM_LENGTH - 2 * len(_JOIN) - len(tail) - len(mid)), mid, tail)[:_STEM_LENGTH]


def _stem(name: str, other: Optional[str] = None) -> str:
    """A short, safe form of a file name for report names: the whole name when it fits in ``_STEM_LENGTH``, else its
    start and its end joined by ``~``.

    Versions of one film share a long start, so cutting every name at the same spot made the reports of different
    pairs differ only by their hash; the end of the name (release group, source, codec) is what tells them apart.
    When ``other`` (the pair's other file) would get the same short form, the part where the two names differ is kept
    between the start and the end instead (for example ``Spider~1080p~WEB.h264-GROUP``), so two versions that differ
    only in the middle of the name still read differently. Names that differ only in capitals, or not at all, use
    their folder (``_same_name_stem``). At most ``_STEM_LENGTH`` characters either way.
    """
    stem = _clean(name)
    if other is not None and _clean(other).casefold() == stem.casefold():
        return _same_name_stem(name, other)
    if len(stem) <= _STEM_LENGTH:
        return stem
    tail = _tail(stem)
    short = _join(_head(stem, _STEM_LENGTH - len(_JOIN) - len(tail)), tail)
    if other is None:
        return short
    other_stem = _clean(other)
    if _stem(other_stem + ".x").casefold() != short.casefold():
        return short                                                   # already distinguishable
    room = _STEM_LENGTH - 2 * len(_JOIN) - len(tail)
    mids = [m[:max(room - 6, 1)].rstrip(_CUT) or m[:1]                 # keep room for a short start of the name
            for m in (_differing_part(stem, other_stem), _differing_part(other_stem, stem))]
    if not mids[0]:
        return short
    head = _head(stem, room - max(len(m) for m in mids))               # the same start for both files of the pair
    return _join(head, mids[0], tail)[:_STEM_LENGTH]


def path_order_key(path: str) -> Tuple[str, str]:
    """The one sort key for file order everywhere: absolute path, compared case-insensitively on Windows, then exactly."""
    a = os.path.abspath(path)
    return (os.path.normcase(a), a)


def ordered_pair(v1: str, v2: str) -> Tuple[str, str]:
    """The two files as absolute paths in a fixed order (by path), so (A, B) and (B, A) are the same pair."""
    a, b = os.path.abspath(v1), os.path.abspath(v2)
    return (a, b) if path_order_key(a) <= path_order_key(b) else (b, a)


def _file_state(path: str) -> Dict[str, Any]:
    try:
        st = os.stat(path)
        return {"path": path, "size": st.st_size, "mtime_ns": st.st_mtime_ns}
    except OSError:
        return {"path": path, "size": 0, "mtime_ns": 0}


def pair_meta(v1: str, v2: str, mode: str, engine_tag: Optional[str] = None) -> Dict[str, Any]:
    """What a finished report was made from: both files (path, size, mtime), the mode and the engine tag."""
    a, b = ordered_pair(v1, v2)
    return {"files": [_file_state(a), _file_state(b)], "mode": mode, "engine_tag": engine_tag or ENGINE_TAG}


def pair_report_name(v1: str, v2: str, mode: str = "fast", engine_tag: Optional[str] = None) -> str:
    """``<stem1>_vs_<stem2>_<mode>_<hash>.json``; the hash covers both files' path, size and mtime, the mode and the engine tag."""
    a, b = ordered_pair(v1, v2)
    meta = pair_meta(a, b, mode, engine_tag)
    states = sorted(f"{f['path']}|{f['size']}|{f['mtime_ns']}" for f in meta["files"])
    digest = hashlib.sha1("\n".join(states + [mode, meta["engine_tag"]]).encode("utf-8", "replace")).hexdigest()[:10]
    return f"{_stem(a, b)}_vs_{_stem(b, a)}_{mode}_{digest}.json"


def pixel_command(v1: str, v2: str, work_dir: Union[str, Path], mode: str, python: Optional[str] = None) -> List[str]:
    """The comparator command line. All three outputs go into ``work_dir``: it never writes into the repository folder."""
    work = Path(work_dir)
    command = [python or sys.executable, str(ROOT / "video_comparator.py"), v1, v2,
            "--output-json", str(work / "report.json"), "--output-text", str(work / "report.txt"),
            "--output-html", str(work / "report.html"), "--no-remux-plan",
            "--accurate" if mode == "accurate" else "--fast"]
    if os.environ.get("VIDEOSUITE_OFFLINE") == "1":
        return [command[0], "-B", str(ROOT / "videosuite/offline_runtime.py"),
                "--root", str(ROOT), "--assets", str(ROOT.parent / "models"), "--", *command[2:]]
    return command


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _valid_report(path: Path) -> bool:
    report = _read_json(path)
    return bool(report and "comparison" in report)


def _is_current(final: Path, sidecar: Path, meta: Dict[str, Any]) -> bool:
    """A finished report is reused only when it is valid and its sidecar matches the files, mode and engine as they are now."""
    stored = _read_json(sidecar)
    return bool(stored and _valid_report(final) and all(stored.get(k) == meta[k] for k in ("files", "mode", "engine_tag")))


def read_progress(log_path: Path, offset: int) -> Tuple[int, Optional[Tuple[int, str]]]:
    """Read the engine log after ``offset``: (new offset, last ``(percent, message)`` seen or None).

    Only complete lines are consumed (a half-written last line is left for the next call). A missing file, or no
    complete line yet, leaves the offset unchanged.
    """
    try:
        with open(log_path, "rb") as fh:
            fh.seek(offset)
            data = fh.read()
    except OSError:
        return offset, None
    end = data.rfind(b"\n")
    if end < 0:
        return offset, None
    found: Optional[Tuple[int, str]] = None
    for line in data[:end].decode("utf-8", "replace").replace("\r", "").split("\n"):
        m = _PROGRESS_RE.match(line)
        if m:
            found = (min(100, int(m.group(1))), m.group(2).strip())
    return offset + end + 1, found


class _ProgressWatcher:
    """A daemon thread that polls the engine log and reports a new percent, or a heartbeat after a long silence."""

    def __init__(self, log_path: Path, on_progress: Callable[[Optional[int], str, float], None], poll_s: float,
                 clock: Callable[[], float]):
        self._log, self._cb, self._poll, self._clock = log_path, on_progress, poll_s, clock
        self._offset = 0
        self._last_pct: Optional[int] = None
        self._start = clock()
        self._last_report = self._start
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._loop, name="videosuite-progress", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.wait(self._poll):
            self.tick()

    def tick(self) -> None:
        with self._lock:
            self._offset, found = read_progress(self._log, self._offset)
            now = self._clock()
            elapsed = now - self._start
            if found is not None and found[0] != self._last_pct:
                self._last_pct, self._last_report = found[0], now
                report: Tuple[Optional[int], str] = (found[0], found[1][:120])
            elif now - self._last_report >= HEARTBEAT_S:
                self._last_report = now
                report = (None, "still running")
            else:
                return
            try:
                self._cb(report[0], report[1], elapsed)
            except Exception:                                          # a broken callback never stops the comparison
                pass

    def finish(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(5)
        self.tick()                                                    # the last percent is always reported


def failure_reason(v1: str, v2: str, out_dir: Union[str, Path], mode: str = "fast") -> Optional[str]:
    """``"different_pictures"`` when the engine refused the pair because the files share no picture; None for any other failure."""
    a, b = ordered_pair(v1, v2)
    try:
        log = (Path(out_dir) / pair_report_name(a, b, mode, ENGINE_TAG)).with_suffix(".log").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    return "different_pictures" if DIFFERENT_PICTURES_TEXT in log else None


def run_pair(v1: str, v2: str, out_dir: Union[str, Path], mode: str = "fast", runner: Optional[Callable[..., Any]] = None,
             python: Optional[str] = None, on_progress: Optional[Callable[[Optional[int], str, float], None]] = None,
             progress_poll_s: float = PROGRESS_POLL_S, clock: Callable[[], float] = time.monotonic) -> Optional[Path]:
    """Compare two files with the engine and return the final JSON report, or None when the run failed.

    The pair is always run in path order. The engine writes JSON, text and HTML into ``<name>.work``; on success the
    text and HTML are moved next to the final JSON, a sidecar ``<name>.meta.json`` is written, and the JSON is moved LAST
    (its existence means "complete"). A failed run removes the work folder and leaves no JSON. ``on_progress(percent,
    message, elapsed_seconds)`` is called from a helper thread while the engine runs (percent None = "still running").
    """
    if os.environ.get("VIDEOSUITE_OFFLINE") == "1":
        from videosuite.offline_runtime import preflight
        preflight(ROOT)
    a, b = ordered_pair(v1, v2)
    out = Path(os.path.abspath(out_dir))
    out.mkdir(parents=True, exist_ok=True)
    meta = pair_meta(a, b, mode)
    final = out / pair_report_name(a, b, mode, meta["engine_tag"])
    sidecar = final.with_suffix(".meta.json")
    if _is_current(final, sidecar, meta):
        return final
    for stale in (final, sidecar, final.with_suffix(".txt"), final.with_suffix(".html")):
        stale.unlink(missing_ok=True)                                  # a report we cannot vouch for is never left in place
    work = out / (final.stem + ".work")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    run = runner or subprocess.run
    try:
        log_path = final.with_suffix(".log")
        watcher = _ProgressWatcher(log_path, on_progress, progress_poll_s, clock) if on_progress is not None else None
        try:
            with open(log_path, "w", encoding="utf-8") as log:
                if watcher is not None:
                    watcher.start()
                proc = run(pixel_command(a, b, work, mode, python), cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT)
        finally:
            if watcher is not None:
                watcher.finish()                                       # after the log is closed: its last buffered lines are on disk
        if getattr(proc, "returncode", 1) != 0 or not _valid_report(work / "report.json"):
            return None
        for ext in (".txt", ".html"):
            if (work / f"report{ext}").exists():
                os.replace(work / f"report{ext}", final.with_suffix(ext))
        atomic_write_json(sidecar, dict(meta, finished_at=time.time()))      # never a half-written sidecar, no temp file left
        os.replace(work / "report.json", final)
        return final
    finally:
        shutil.rmtree(work, ignore_errors=True)
