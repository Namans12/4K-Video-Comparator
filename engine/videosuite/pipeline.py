"""Pipeline helpers: atomic JSON, per-file record cache, shortlist, cost estimate."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

from videosuite.record import FACTS_VERSION, record_id, validate_record

# Rough minutes per 4K pair on the owner's machine (accurate mode measured at 8-128 min depending on the drive).
MINUTES_PER_PAIR = {"fast": 4, "accurate": 15}
# Accurate mode by film, measured on the owner's laptop (Troy, Heat, Rush, True Detective): it grows with the length of the film,
# a Dolby Vision file has its metadata read first, and AV1 files are slow to read.
MINUTES_PER_FILM_HOUR, DOLBY_VISION_MINUTES, AV1_MINUTES = 7.5, 5, 8
MAX_CACHED_RECORD_BYTES = 2 * 1024 * 1024
_HDR_RANK = (("dolby_vision", 4), ("hdr10plus", 3), ("hdr10", 2), ("hlg", 1))


def atomic_write_json(path: Union[str, Path], obj: Any) -> None:
    """Write JSON so that a reader sees the old file or the new one, never a half-written one; no temp file is left behind."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    try:
        tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass


def default_cache_dir() -> Path:
    """The per-user record cache (``VC_CACHE_DIR`` overrides the base folder, as for the engine's other caches)."""
    base = os.environ.get("VC_CACHE_DIR") or os.path.join(
        os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), ".cache"), "VideoComparator", "cache")
    return Path(base) / "media_records"


def _cacheable(rec: Dict[str, Any]) -> bool:
    """A failed probe or an un-inspected HEVC file (dovi_tool missing) is a tool problem, not a fact about the file."""
    if (rec.get("source") or {}).get("probe_coverage") == "failed":
        return False
    dv = (rec.get("hdr") or {}).get("dolby_vision") or {}
    return not ((rec.get("video") or {}).get("codec") == "hevc" and dv.get("status") == "unknown")


def _read_cached(cached: Path, rid: str, path: str) -> Optional[Dict[str, Any]]:
    """The cached record, only if it is small, valid, belongs to this file and was built by the current facts version."""
    try:
        if cached.stat().st_size > MAX_CACHED_RECORD_BYTES:
            return None
        rec = json.loads(cached.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if validate_record(rec) or rec["id"] != rid or rec["source"]["path"] != path or rec["facts_version"] != FACTS_VERSION:
        return None
    from videosuite.facts import rate_fits_file                        # lazy: facts is only needed for this check
    if not rate_fits_file(rec["video"].get("bitrate_kbps"), rec["container"].get("overall_bitrate_kbps")):
        return None                                                    # read before wrong rate labels were recognised
    return rec


def load_or_build_record(path: str, build_fn: Callable[[str], Dict[str, Any]], cache_dir: Optional[Path] = None,
                         use_cache: bool = True) -> Dict[str, Any]:
    """The record for one file: from the cache when (path, size, mtime) and the facts version match, else built and cached.

    Failed probes and HEVC files whose Dolby Vision state could not be read are never cached. ``use_cache=False`` neither
    reads nor writes the cache.
    """
    if not use_cache:
        return build_fn(path)
    cache_dir = Path(cache_dir) if cache_dir else default_cache_dir()
    try:
        st = os.stat(path)
        rid = record_id(path, st.st_size, st.st_mtime_ns)
    except OSError:
        return build_fn(path)
    cached = cache_dir / f"{rid}.json"
    rec = _read_cached(cached, rid, path)
    if rec is not None:
        return rec
    rec = build_fn(path)
    if _cacheable(rec):
        try:
            atomic_write_json(cached, rec)
        except OSError:
            pass
    return rec


def _best_playback(results: Dict[str, Dict[str, Any]]) -> float:
    return max((v["score"] for v in results.values() if v["verdict"] != "WONT_PLAY"), default=0.0)


def picture_prior(record: Dict[str, Any]) -> Tuple[int, int, float, int]:
    """A metadata-only guess at picture quality: (picture width, HDR rank, bitrate, lossless audio present), larger is better."""
    video = record.get("video") or {}
    formats = (record.get("hdr") or {}).get("formats") or []
    hdr = next((rank for name, rank in _HDR_RANK if name in formats), 0)
    lossless = 1 if any(a.get("lossless") for a in record.get("audio") or []) else 0
    return (video.get("picture_width") or video.get("width") or 0, hdr, video.get("bitrate_kbps") or 0.0, lossless)


def shortlist(records: List[Dict[str, Any]], playback_by_id: Dict[str, Dict[str, Dict[str, Any]]], k: int = 4) -> Dict[str, Any]:
    """Choose the files worth a pixel comparison.

    Dropped: files with a verification veto, files that will not play anywhere, and duplicates (same size and duration).
    Of the rest, keep the UNION of the top ``k`` by best playback score and the top ``k`` by ``picture_prior`` (so the
    best-looking file is not lost because it plays poorly), which is at most ``2k`` files. Champion-versus-challenger
    scheduling for larger sets is deferred. Returns ``{"keep": [ids], "dropped": [{"id", "reason"}]}``.
    """
    dropped: List[Dict[str, str]] = []
    candidates: List[Tuple[float, Dict[str, Any]]] = []
    for r in records:
        vetoes = (r.get("verification") or {}).get("vetoes") or []
        results = playback_by_id.get(r["id"], {})
        if vetoes:
            dropped.append({"id": r["id"], "reason": "verification veto: " + ", ".join(vetoes)})
        elif results and all(v["verdict"] == "WONT_PLAY" for v in results.values()):
            dropped.append({"id": r["id"], "reason": "will not play on any device"})
        else:
            candidates.append((_best_playback(results), r))

    def path_of(r: Dict[str, Any]) -> str:
        """The record's file path (a stable, human-meaningful tie-break)."""
        return (r.get("source") or {}).get("path") or ""

    seen: Set[Tuple[Any, float]] = set()
    unique: List[Tuple[float, Dict[str, Any]]] = []
    for best, r in sorted(candidates, key=lambda x: (-x[0], path_of(x[1]), x[1]["id"])):
        size = r["container"].get("size_bytes")
        sig = (size, round(r["container"].get("duration_s") or 0, 1))
        if size and sig in seen:
            dropped.append({"id": r["id"], "reason": "duplicate of another file (same size and duration)"})
            continue
        seen.add(sig)
        unique.append((best, r))
    by_playback = [r for _, r in unique][:k]
    by_picture = sorted((r for _, r in unique), key=lambda r: tuple(-x for x in picture_prior(r)) + (path_of(r), r["id"]))[:k]
    chosen = {r["id"] for r in by_playback} | {r["id"] for r in by_picture}
    keep = [r["id"] for _, r in unique if r["id"] in chosen]
    for _, r in unique:
        if r["id"] not in chosen:
            dropped.append({"id": r["id"], "reason": f"outside the top {k} by playback score and by picture prior"})
    return {"keep": keep, "dropped": dropped}


def _pair_minutes(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    lengths = [(r.get("container") or {}).get("duration_s") for r in (a, b)]
    if not all(isinstance(s, (int, float)) and s > 0 for s in lengths):
        return MINUTES_PER_PAIR["accurate"]
    has = lambda test: any(test(r) for r in (a, b))                                                      # noqa: E731
    return (max(3.0, MINUTES_PER_FILM_HOUR * min(lengths) / 3600)
            + (DOLBY_VISION_MINUTES if has(lambda r: "dolby_vision" in ((r.get("hdr") or {}).get("formats") or [])) else 0)
            + (AV1_MINUTES if has(lambda r: (r.get("video") or {}).get("codec") == "av1") else 0))


def estimate_pixel_minutes(n_files: int, mode: str, records: Optional[List[Dict[str, Any]]] = None) -> Dict[str, int]:
    """Rough cost of a round robin: ``{"pairs", "minutes"}`` (a guess from the owner's machine), from the files themselves when
    ``records`` are given in accurate mode."""
    pairs = n_files * (n_files - 1) // 2
    if records is not None and mode == "accurate":
        return {"pairs": pairs, "minutes": round(sum(_pair_minutes(a, b) for i, a in enumerate(records) for b in records[i + 1:]))}
    return {"pairs": pairs, "minutes": pairs * MINUTES_PER_PAIR.get(mode, MINUTES_PER_PAIR["accurate"])}
