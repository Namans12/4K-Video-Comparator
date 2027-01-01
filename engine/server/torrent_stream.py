import json
import os
import time
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List, Tuple, Iterable

import libtorrent as lt
import cv2

from enhanced_comparator import EnhancedVideoComparator
from config import VideoAnalysisConfig


VIDEO_EXTS = {".mkv", ".mp4", ".m2ts", ".ts", ".mov", ".avi", ".webm", ".wmv"}
logger = logging.getLogger("torrent_stream")


@dataclass
class TorrentInfo:
    session: lt.session
    handle: lt.torrent_handle
    main_video_path: Optional[Path]
    save_path: Path


def _add_torrent(sess: lt.session, magnet: Optional[str], torrent_path: Optional[str], save_path: Path) -> lt.torrent_handle:
    save_path.mkdir(parents=True, exist_ok=True)
    if magnet:
        params = {
            "save_path": str(save_path),
            "storage_mode": lt.storage_mode_t.storage_mode_sparse,
        }
        handle = lt.add_magnet_uri(sess, magnet, params)
        return handle
    if torrent_path:
        info = lt.torrent_info(torrent_path)
        params = {
            "ti": info,
            "save_path": str(save_path),
            "storage_mode": lt.storage_mode_t.storage_mode_sparse,
        }
        return sess.add_torrent(params)
    raise ValueError("magnet or torrent_path required")


def _wait_for_metadata(handle: lt.torrent_handle, timeout_s: int = 120) -> None:
    start = time.time()
    while not handle.has_metadata():
        if time.time() - start > timeout_s:
            raise RuntimeError("Timed out waiting for torrent metadata")
        time.sleep(0.5)


def _select_main_video_file(handle: lt.torrent_handle, save_path: Path) -> Optional[Path]:
    ti = handle.get_torrent_info()
    files = ti.files()
    candidates: List[Tuple[int, Path]] = []
    for idx in range(files.num_files()):
        path = Path(files.file_path(idx))
        if path.suffix.lower() in VIDEO_EXTS:
            candidates.append((files.file_size(idx), save_path / path))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def _file_index_for_path(handle: lt.torrent_handle, file_path: Path) -> Optional[int]:
    ti = handle.get_torrent_info()
    fs = ti.files()
    try:
        rel = os.path.relpath(file_path, handle.save_path())
    except Exception:
        rel = str(file_path)
    rel = rel.replace("\\", "/")
    for i in range(fs.num_files()):
        if fs.file_path(i).replace("\\", "/") == rel:
            return i
    return None


def _file_offset_size(handle: lt.torrent_handle, file_path: Path) -> Optional[Tuple[int, int]]:
    idx = _file_index_for_path(handle, file_path)
    if idx is None:
        return None
    ti = handle.get_torrent_info()
    fs = ti.files()
    return fs.file_offset(idx), fs.file_size(idx)


def _pieces_for_range(handle: lt.torrent_handle, file_path: Path, start: int, end: int) -> List[int]:
    info = _file_offset_size(handle, file_path)
    if not info:
        return []
    file_offset, file_size = info
    piece_len = handle.get_torrent_info().piece_length()
    if piece_len <= 0:
        return []
    end = min(end, file_size - 1)
    if end < start:
        return []
    start_piece = int((file_offset + start) // piece_len)
    end_piece = int((file_offset + end) // piece_len)
    return list(range(start_piece, end_piece + 1))


def wait_for_range(
    handle: lt.torrent_handle,
    file_path: Path,
    start: int,
    end: int,
    timeout_s: int = 120,
    log_interval_s: float = 5.0,
) -> bool:
    buffer_mb = int(os.getenv("TORRENT_RANGE_BUFFER_MB", "128") or "128")
    buffer_bytes = max(0, buffer_mb) * 1024 * 1024
    wait_start = max(0, start - buffer_bytes)
    wait_end = end + buffer_bytes
    pieces = _pieces_for_range(handle, file_path, wait_start, wait_end)
    if not pieces:
        return False
    start_t = time.time()
    last_log = 0.0
    remaining = set(pieces)
    deadline_ms = int(os.getenv("TORRENT_PIECE_DEADLINE_MS", "500") or "500")
    last_deadline = 0.0
    while remaining:
        done = [p for p in list(remaining) if handle.have_piece(p)]
        for p in done:
            remaining.discard(p)
        if not remaining:
            return True
        now = time.time()
        if now - last_deadline >= 2.0:
            last_deadline = now
            for p in list(remaining):
                try:
                    handle.piece_priority(p, 7)
                    handle.set_piece_deadline(p, deadline_ms)
                except Exception:
                    pass
        if now - last_log >= log_interval_s:
            last_log = now
            logger.info(f"FFmpeg waiting for range bytes={start}-{end} ({len(remaining)} pieces remaining)")
        if time.time() - start_t > timeout_s:
            return False
        time.sleep(0.25)
    return True


def iter_file_range(path: Path, start: int, end: int, chunk_size: int = 1024 * 1024) -> Iterable[bytes]:
    with open(path, "rb") as f:
        f.seek(start)
        remaining = end - start + 1
        while remaining > 0:
            data = f.read(min(chunk_size, remaining))
            if not data:
                break
            remaining -= len(data)
            yield data


def _file_is_complete(handle: lt.torrent_handle, file_path: Path) -> bool:
    idx = _file_index_for_path(handle, file_path)
    if idx is None:
        return False
    try:
        progress = handle.file_progress()
    except Exception:
        return False
    if idx >= len(progress):
        return False
    ti = handle.get_torrent_info()
    size = ti.files().file_size(idx)
    return progress[idx] >= size and size > 0


def fetch_metadata(magnet: Optional[str], torrent_path: Optional[str], save_path: Path) -> TorrentInfo:
    sess = lt.session()
    sess.listen_on(6881, 6891)
    handle = _add_torrent(sess, magnet, torrent_path, save_path)
    _wait_for_metadata(handle)
    try:
        handle.set_sequential_download(True)
    except Exception:
        pass
    main_video = _select_main_video_file(handle, save_path)
    return TorrentInfo(session=sess, handle=handle, main_video_path=main_video, save_path=save_path)


def _preselect_pieces_for_sampling(handle: lt.torrent_handle, file_path: Path, sample_count: int) -> List[int]:
    # Heuristic: prioritize head/tail (container metadata) plus spread coverage
    ti = handle.get_torrent_info()
    fs = ti.files()
    file_index = _file_index_for_path(handle, file_path)
    if file_index is None:
        return []

    handle.file_priority(file_index, 7)
    handle.set_sequential_download(True)

    file_size = fs.file_size(file_index)
    piece_len = ti.piece_length()
    if file_size <= 0 or piece_len <= 0:
        return []

    file_offset = fs.file_offset(file_index)
    start_piece = int(file_offset // piece_len)
    end_piece = int((file_offset + file_size - 1) // piece_len)

    targets = []
    head_count = min(10, max(3, piece_len and (2 if file_size < piece_len * 8 else 8)))
    tail_count = min(10, head_count)
    for p in range(start_piece, min(start_piece + head_count, end_piece + 1)):
        targets.append(p)
    for p in range(max(end_piece - tail_count + 1, start_piece), end_piece + 1):
        targets.append(p)

    # Prefetch start/mid/end segments for better decode reliability
    seg_mb = int(os.getenv("TORRENT_PREFETCH_SEGMENT_MB", "512") or "512")
    seg_size = max(4 * 1024 * 1024, seg_mb * 1024 * 1024)
    segs = int(os.getenv("TORRENT_PREFETCH_SEGMENTS", "3") or "3")
    segs = max(1, min(segs, 5))
    if segs >= 1:
        ranges = []
        ranges.append((0, min(seg_size - 1, file_size - 1)))
        if segs >= 2:
            mid_start = max(0, (file_size // 2) - (seg_size // 2))
            ranges.append((mid_start, min(mid_start + seg_size - 1, file_size - 1)))
        if segs >= 3:
            tail_start = max(0, file_size - seg_size)
            ranges.append((tail_start, file_size - 1))
        for rs, re in ranges:
            targets.extend(_pieces_for_range(handle, file_path, rs, re))

    # Spread offsets across the file for better coverage
    target_count = max(6, min(sample_count, 120))
    for frac in [i / (target_count + 1) for i in range(1, target_count + 1)]:
        byte_offset = int(file_size * frac)
        piece = (file_offset + byte_offset) // piece_len
        targets.append(int(piece))

    # Mark pieces as priority
    pieces = sorted(set(targets))
    for p in pieces:
        handle.piece_priority(p, 7)
        try:
            handle.set_piece_deadline(p, 0)
        except Exception:
            pass
    return pieces


def _wait_for_pieces(handle: lt.torrent_handle, pieces: List[int], timeout_s: int = 300) -> None:
    if not pieces:
        return
    start = time.time()
    remaining = set(pieces)
    while remaining:
        done = [p for p in list(remaining) if handle.have_piece(p)]
        for p in done:
            remaining.discard(p)
        if not remaining:
            return
        if time.time() - start > timeout_s:
            return
        time.sleep(0.5)


def _wait_for_video_open(video_path: Path, timeout_s: int = 240) -> None:
    start = time.time()
    while time.time() - start < timeout_s:
        cap = cv2.VideoCapture(str(video_path))
        ok = cap.isOpened()
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if ok else 0
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if ok else 0
        cap.release()
        if ok and width > 0 and height > 0:
            return
        time.sleep(1.0)
    raise RuntimeError(f"Timed out waiting for video to become readable: {video_path}")


def stream_compare(
    info1: TorrentInfo,
    info2: TorrentInfo,
    output_dir: Path,
    progress_callback=None,
    ffmpeg_input1: Optional[str] = None,
    ffmpeg_input2: Optional[str] = None,
):
    # Configure high-precision comparator
    cfg = VideoAnalysisConfig()
    cfg.precision_mode = True
    cfg.enable_streaming = True
    cfg.cache_enabled = False
    cfg.sample_count = max(cfg.sample_count, 50)
    cfg.output_json = str(output_dir / "comparison_report.json")
    cfg.output_text = str(output_dir / "comparison_report.txt")
    cfg.output_html = str(output_dir / "comparison_report.html")

    # Improve resilience for sparse torrent reads
    os.environ.setdefault("VIDEO_STREAM_READ_RETRIES", "6")
    os.environ.setdefault("VIDEO_STREAM_READ_DELAY_S", "0.6")
    os.environ.setdefault("FFMPEG_STREAMING_ANALYSIS", "1")
    os.environ.setdefault("TEMPORAL_DOWNSCALE_W", "640")
    os.environ.setdefault("TEMPORAL_DOWNSCALE_H", "360")

    # Kick off piece prioritization
    pieces1 = _preselect_pieces_for_sampling(info1.handle, info1.main_video_path, cfg.sample_count)
    pieces2 = _preselect_pieces_for_sampling(info2.handle, info2.main_video_path, cfg.sample_count)
    _wait_for_pieces(info1.handle, pieces1)
    _wait_for_pieces(info2.handle, pieces2)
    _wait_for_video_open(info1.main_video_path)
    _wait_for_video_open(info2.main_video_path)

    dv_ok = _file_is_complete(info1.handle, info1.main_video_path) and _file_is_complete(info2.handle, info2.main_video_path)
    comparator = EnhancedVideoComparator(
        str(info1.main_video_path),
        str(info2.main_video_path),
        num_samples=cfg.sample_count,
        use_full_resolution=True,
        use_streaming=False,
        progress_callback=progress_callback,
        precision_mode=cfg.precision_mode,
        random_seed=cfg.random_seed,
        min_alignment_confidence=cfg.min_alignment_confidence,
        require_alignment_for_hard_rules=cfg.require_alignment_for_hard_rules,
        confidence_calibration=cfg.confidence_calibration,
        precision_bias_strength=cfg.precision_bias_strength,
        enable_audio_tiebreaker=getattr(cfg, "enable_audio_tiebreaker", True),
        audio_tiebreak_min_gap=getattr(cfg, "audio_tiebreak_min_gap", 12.0),
        samples_per_hour=cfg.samples_per_hour,
        enable_video_alignment=cfg.enable_video_alignment,
        auto_adjust_samples=cfg.auto_adjust_samples,
        min_sample_adequacy=cfg.min_sample_adequacy,
        min_samples=cfg.min_samples,
        max_samples=cfg.max_samples,
        disable_dv_analysis=not dv_ok,
        ffmpeg_input1=ffmpeg_input1,
        ffmpeg_input2=ffmpeg_input2,
    )

    results = comparator.compare()

    # Save reports via VideoComparator style
    from video_comparator import MovieVideoComparator
    mvc = MovieVideoComparator.__new__(MovieVideoComparator)
    mvc.config = cfg
    mvc.video1_path = Path(info1.main_video_path)
    mvc.video2_path = Path(info2.main_video_path)
    mvc.html_generator = None
    mvc.logger = None
    mvc.results = {
        "video1": {
            "filename": results.video1_metadata.filename,
            "metadata": {"video": results.video1_metadata.to_dict()},
            "total_score": results.video1_score,
        },
        "video2": {
            "filename": results.video2_metadata.filename,
            "metadata": {"video": results.video2_metadata.to_dict()},
            "total_score": results.video2_score,
        },
        "comparison": {
            "winner": results.winner,
            "confidence": "high" if results.confidence >= 75 else "medium" if results.confidence >= 50 else "low",
            "confidence_score": results.confidence,
            "axis_results": [],
            "tradeoffs": results.trade_offs,
            "hdr_warnings": results.hdr_warnings,
            "decision_stage": results.decision_stage,
            "hard_rule_applied": results.hard_rule_applied,
            "decision_confidence_reason": results.decision_confidence_reason,
            "alignment_confidence": results.alignment_confidence,
            "sample_adequacy": results.sample_adequacy,
            "confidence_notes": results.confidence_notes,
        }
    }

    # Write JSON/HTML/TXT using existing generator
    from html_report_generator import HTMLReportGenerator
    html = HTMLReportGenerator()
    html.generate_report(mvc.results, output_path=cfg.output_html)
    with open(cfg.output_json, "w", encoding="utf-8") as f:
        json.dump(mvc.results, f, indent=2, default=str)
    # minimal text report
    with open(cfg.output_text, "w", encoding="utf-8") as f:
        f.write(results.detailed_explanation)

    return {
        "winner": results.winner,
        "json_path": cfg.output_json,
        "text_path": cfg.output_text,
        "html_path": cfg.output_html,
    }
