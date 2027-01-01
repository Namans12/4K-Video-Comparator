#!/usr/bin/env python3
"""
Dolby Vision Metadata Analyzer

Extracts and compares Dolby Vision RPU (Reference Processing Unit) metadata
to evaluate DV implementation quality between two videos.

Checks:
1. DV Profile compatibility (5, 7, 8, 8.1, 8.4)
2. L1 metadata quality (min/max/avg PQ values)
3. RPU metadata completeness
4. Dynamic vs static metadata
5. Cross-component adaptation

Requires: dovi_tool (https://github.com/quietvoid/dovi_tool)
"""

import os
import re
import shutil
import subprocess
from bounded_subprocess import run_bounded
import logging
import time
import json
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass, field
import tempfile
from ffmpeg_locator import find_ffmpeg, find_ffprobe, find_tool, packaged_run


@dataclass
class DolbyVisionMetadata:
    """Dolby Vision RPU metadata"""
    profile: int  # 5, 7, 8, etc.
    level: int
    bl_compatible_id: int  # Base layer compatibility
    
    # L1 metadata (brightness/contrast mapping)
    min_pq: float  # Minimum PQ (brightness)
    max_pq: float  # Maximum PQ
    avg_pq: float  # Average PQ
    
    # RPU statistics
    total_frames: int
    rpu_count: int  # Number of frames with RPU
    has_dynamic_metadata: bool  # True if RPU varies frame-to-frame
    
    # Quality indicators
    l5_metadata_present: bool  # Advanced color metadata
    cross_component: bool  # Cross-component adaptation
    
    # NEW: Continuous quality metrics
    scene_count: int = 0  # Number of unique scene changes
    dynamic_trim_variance: float = 0.0  # Variance in L2 trims across scenes
    pq_range_utilization: float = 0.0  # How well the PQ range is used (0-100)
    metadata_coverage: float = 100.0  # % of frames with valid RPU
    
    # NEW: Sanity check flags
    raised_blacks: bool = False  # Mastering min luminance > RAISED_BLACK_NITS
    compressed_highlights: bool = False  # Max PQ < 800 (clipped whites)
    static_metadata: bool = False  # Trims don't vary across scenes

    # min_pq / max_pq hold the mastering display's min/max luminance in NITS (parsed
    # from the "RPU mastering display: min/max nits" line), despite the legacy names.
    # False when that line was missing: the values are then placeholders and must not
    # earn (or lose) any mastering-quality points.
    mastering_display_known: bool = True

    # Enhancement layer present (profile 7 dual-layer) and its type when dovi_tool says so.
    el_present: bool = False
    profile_variant: str = ""          # "FEL" / "MEL" (profile 7) when reported
    # Brightest content in the whole programme according to the RPU (L1 MaxCLL, nits) and its
    # highest average-frame level (MaxFALL). 0.0 when the RPU summary has no such line. This is the
    # grade's real peak - the mastering display is only the ceiling the colourist COULD use.
    max_cll_nits: float = 0.0
    max_fall_nits: float = 0.0

    # dv_bl_signal_compatibility_id -> what a non-Dolby display falls back to.
    _BASE_LAYER_BY_COMPAT_ID = {0: "none", 1: "HDR10", 2: "SDR", 4: "HLG", 6: "HDR10"}

    @property
    def profile_label(self) -> str:
        """Full profile name: '8.1' (HDR10 base), '8.2' (SDR base), '8.4' (HLG base), '5',
        '7 FEL' / '7 MEL'. 8.1 and 8.4 share dv_profile 8 and differ only in the base-layer
        compatibility id, so the bare profile number cannot tell them apart."""
        if self.profile == 8:
            return {1: "8.1", 2: "8.2", 4: "8.4"}.get(self.bl_compatible_id, "8")
        if self.profile == 7:
            return f"7 {self.profile_variant}".strip()
        return str(self.profile)

    @property
    def base_layer(self) -> str:
        """Signal a non-Dolby device falls back to: HDR10 / HLG / SDR / none (profile 5)."""
        if self.profile == 5:
            return "none"
        return self._BASE_LAYER_BY_COMPAT_ID.get(self.bl_compatible_id, "unknown")

    # A 0.005-nit mastering display is PQ ~0.0155 and even 0.0001 nits is PQ ~0.0017, so
    # a PQ-scale cut-off of 0.001 flagged every real display. Raised blacks means a
    # mastering minimum meaningfully above typical displays (OLED 0.0005, LCD zones 0.005).
    RAISED_BLACK_NITS = 0.05
    COMPRESSED_HIGHLIGHT_NITS = 800.0
    # Share of the 100-point score that depends on the mastering display (PQ utilisation).
    _MASTERING_POINTS = 15.0

    def __post_init__(self):
        """Calculate derived metrics"""
        self._run_sanity_checks()
        self.quality_score = self._calculate_quality_score()
        self.pq_range_utilization = (
            self._calculate_pq_utilization() if self.mastering_display_known else 0.0)
    
    def _calculate_pq_utilization(self) -> float:
        """Calculate how well the PQ range is utilized (0-100)"""
        pq_range = self.max_pq - self.min_pq
        # Ideal range: 0.0001 to 1000+ nits = ~1000
        # Good range: > 500
        # Poor range: < 200
        if pq_range >= 1000:
            return 100.0
        elif pq_range >= 500:
            return 50 + (pq_range - 500) / 10  # 500-1000 → 50-100
        elif pq_range >= 200:
            return (pq_range - 200) / 6  # 200-500 → 0-50
        else:
            return 0.0  # Very poor
    
    def _run_sanity_checks(self):
        """Detect common mastering errors"""
        if not self.mastering_display_known:
            self.raised_blacks = False
            self.compressed_highlights = False
            return

        # Raised blacks: mastering minimum luminance (nits) above typical displays
        self.raised_blacks = self.min_pq > self.RAISED_BLACK_NITS

        # Compressed highlights (clipped whites)
        self.compressed_highlights = self.max_pq < self.COMPRESSED_HIGHLIGHT_NITS
        
        # Static metadata (already set by parser)
        # This is detected during RPU analysis
    
    def quality_score_without_mastering(self) -> float:
        """Quality score with the mastering-display sub-scores excluded (rescaled to 0-100).

        Used by DolbyVisionAnalyzer.compare when either video lacks mastering-display
        metadata, so both videos are scored on exactly the same evidence.
        """
        return self._calculate_quality_score(include_mastering=False)

    def _calculate_quality_score(self, include_mastering: Optional[bool] = None) -> float:
        """
        Continuous quality score (0-100) evaluating DV implementation quality.
        
        NOT a format compatibility score - this evaluates:
        1. Dynamic behavior (not static conversion)
        2. Mastering sanity (proper PQ range, no obvious errors)
        3. Metadata completeness
        4. Scene-level adaptation
        
        Score breakdown:
        - 40 pts: Dynamic metadata quality (scene count, trim variance)
        - 30 pts: Mastering quality (PQ range utilization, no sanity issues)
        - 20 pts: Metadata completeness (RPU coverage)
        - 10 pts: Profile bonus (8 > 7 > 5)
        """
        if include_mastering is None:
            include_mastering = self.mastering_display_known
        score = 0.0
        
        # 1. DYNAMIC METADATA QUALITY (40 pts max)
        if self.scene_count > 0:
            # Scene diversity (0-20 pts): >1000 scenes = 20, <100 = ~2
            scene_score = min(20, self.scene_count / 50)
            score += scene_score
            
            # Trim variance (0-20 pts)
            if self.dynamic_trim_variance > 10:
                score += 20  # Highly dynamic
            elif self.dynamic_trim_variance > 5:
                score += 15  # Moderately dynamic
            elif self.dynamic_trim_variance > 1:
                score += 10  # Slightly dynamic
            elif self.dynamic_trim_variance > 0.1:
                score += 5  # Barely dynamic (suspicious)
            # else: 0 pts = static metadata
        else:
            # Fallback: use has_dynamic_metadata flag
            if self.has_dynamic_metadata:
                score += 20  # Some dynamic behavior detected
        
        # 2. MASTERING QUALITY (30 pts max)
        # PQ range utilization (0-15 pts)
        if include_mastering:
            pq_util = self._calculate_pq_utilization()
            score += (pq_util / 100) * self._MASTERING_POINTS
        
        # Sanity penalties
        penalties = 0
        if include_mastering and self.raised_blacks:
            penalties += 5
        if include_mastering and self.compressed_highlights:
            penalties += 5
        if self.static_metadata:
            penalties += 10
        score += max(0, 15 - penalties)
        
        # 3. METADATA COMPLETENESS (20 pts max)
        if self.total_frames > 0:
            coverage = (self.rpu_count / self.total_frames) * 100
            self.metadata_coverage = coverage
            score += (coverage / 100) * 20
        else:
            score += 20  # Assume 100% if unknown
        
        # 4. PROFILE BONUS (10 pts max) - compatibility, not quality
        profile_scores = {8: 10, 7: 7, 5: 5}
        score += profile_scores.get(self.profile, 10 if self.profile >= 8 else 0)

        if not include_mastering:
            # Unknown mastering display is neutral: drop its points from the maximum
            # and rescale so the remaining evidence still spans 0-100.
            score *= 100.0 / (100.0 - self._MASTERING_POINTS)
        
        return min(100, max(0, score))


# Per-file outcome of looking for Dolby Vision (see DolbyVisionAnalyzer.inspect):
#   ok           genuine DV: the container signals it AND a readable RPU was extracted
#   no_dv        the container carries no Dolby Vision signalling
#   rpu_missing  the container CLAIMS Dolby Vision but contains no RPU (stripped / damaged):
#                it decodes as its HDR10/HLG/SDR base layer and earns no DV credit
#   unknown      the check could not be completed (cancelled, timed out, tool error);
#                nothing may be concluded from it
DV_STATUS_OK = "ok"
DV_STATUS_NO_DV = "no_dv"
DV_STATUS_RPU_MISSING = "rpu_missing"

# What dovi_tool prints when it parsed a stream and found no RPU NAL units in it (lower-case substrings).
_NO_RPU_MESSAGES = ("no rpu was found", "no rpu found", "no rpus found")
DV_STATUS_UNKNOWN = "unknown"


@dataclass
class DolbyVisionInspection:
    status: str
    metadata: Optional["DolbyVisionMetadata"] = None
    signaling: Dict[str, Any] = field(default_factory=dict)
    message: str = ""

    @property
    def base_layer(self) -> str:
        """What the file decodes as without an RPU, from the container's compatibility id."""
        compat = int(self.signaling.get("bl_compatible_id", -1) or 0)
        return {1: "HDR10", 2: "SDR", 4: "HLG", 6: "HDR10"}.get(compat, "HDR10")


# ---------------------------------------------------------------- extracted-RPU cache
# Extracting the RPU reads the WHOLE video stream (8-10 minutes for a 60-80 GB remux on a USB drive). A file that
# takes part in several comparisons used to be read again for every pair; the small rpu.bin is now kept, keyed by
# path + size + modification time, so a changed or replaced file is never served a stale one.
RPU_CACHE_MAX_BYTES = 3 * 1024 ** 3


def _rpu_cache_dir() -> Optional[Path]:
    """Per-user cache folder (VC_CACHE_DIR overrides), or None when it cannot be created."""
    base = os.environ.get("VC_CACHE_DIR") or os.path.join(
        os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), ".cache"), "VideoComparator", "cache")
    try:
        d = Path(base) / "dv_rpu"
        d.mkdir(parents=True, exist_ok=True)
        return d
    except OSError:
        return None


def _rpu_cache_key(video_path: Path) -> Optional[str]:
    import hashlib
    try:
        st = os.stat(str(video_path))
        ident = f"{os.path.normcase(os.path.abspath(str(video_path)))}|{st.st_size}|{st.st_mtime_ns}"
    except OSError:
        return None
    return hashlib.sha1(ident.encode("utf-8", "replace")).hexdigest()


class DolbyVisionAnalyzer:
    """Analyzes Dolby Vision implementation quality"""

    def _rpu_cache_load(self, video_path: Path, rpu_path: str) -> bool:
        """Copy a cached rpu.bin for this exact file to ``rpu_path``; True on a hit."""
        try:
            d, key = _rpu_cache_dir(), _rpu_cache_key(video_path)
            if d is None or key is None:
                return False
            hit = d / f"{key}.bin"
            if not hit.exists() or hit.stat().st_size <= 0:
                return False
            shutil.copyfile(str(hit), rpu_path)
            os.utime(str(hit), None)                      # most recently used
            return True
        except Exception as exc:
            self.logger.debug(f"RPU cache read failed: {exc}")
            return False

    def _rpu_cache_store(self, video_path: Path, rpu_path: str) -> None:
        """Keep the freshly extracted rpu.bin (atomic write; oldest entries pruned over the size cap)."""
        try:
            d, key = _rpu_cache_dir(), _rpu_cache_key(video_path)
            if d is None or key is None or not os.path.exists(rpu_path) or os.path.getsize(rpu_path) <= 0:
                return
            tmp = d / f"{key}.{os.getpid()}.tmp"
            shutil.copyfile(rpu_path, str(tmp))
            os.replace(str(tmp), str(d / f"{key}.bin"))
            entries = sorted(d.glob("*.bin"), key=lambda f: f.stat().st_mtime, reverse=True)
            total = 0
            for f in entries:
                total += f.stat().st_size
                if total > RPU_CACHE_MAX_BYTES and f != d / f"{key}.bin":
                    f.unlink(missing_ok=True)
        except Exception as exc:
            self.logger.debug(f"RPU cache write failed: {exc}")

    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or logging.getLogger(__name__)
        self.dovi_tool_path = self._find_dovi_tool()
        self.ffmpeg_path = self._find_ffmpeg()
        self.ffprobe_path = self._find_ffprobe()
    
    def _find_dovi_tool(self) -> Optional[str]:
        """Find dovi_tool executable"""
        if packaged_run():                              # the packaged app's own copy, then PATH; never another copy on this PC
            return find_tool('dovi_tool')
        # The single-file installer's private copy lives next to the program: <app>\tools\bin
        ext = '.exe' if os.name == 'nt' else ''
        app_local = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tools', 'bin', f'dovi_tool{ext}')
        if os.path.exists(app_local):
            return app_local

        # Check PATH
        tool = find_tool('dovi_tool')
        if tool:
            return tool
        
        # Check common locations
        common_paths = [
            r"C:\dovi_tool\dovi_tool.exe",
            r"C:\Program Files\dovi_tool\dovi_tool.exe",
            r"C:\ffmpeg\dovi_tool.exe",
            r"C:\tools\dovi_tool.exe",
            "./dovi_tool.exe",
            "./dovi_tool",
        ]
        
        for path in common_paths:
            if os.path.exists(path):
                return path
        
        return None
    
    def is_available(self) -> bool:
        """Check if DV analysis is available"""
        return self.dovi_tool_path is not None

    @staticmethod
    def _find_ffmpeg() -> Optional[str]:
        """Locate ffmpeg executable for demux fallback."""
        return find_ffmpeg(prefer_cuda=False, prefer_libvmaf=False)

    @staticmethod
    def _find_ffprobe() -> Optional[str]:
        """Locate ffprobe executable for DV signaling detection."""
        ffmpeg_path = find_ffmpeg(prefer_cuda=False, prefer_libvmaf=False)
        return find_ffprobe(ffmpeg_path)
    
    def _run_cancellable(self, cmd: List[str], cancel_event: Optional[Any],
                         timeout_secs: int = 600, poll_interval: int = 2) -> Tuple[int, str]:
        """Run a subprocess with cancellation support.
        
        Returns:
            (returncode, stderr_text). Returns (-1, reason) if cancelled/timed out.
        """
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
        # stderr goes to a temp file, not a PIPE: this loop only poll()s and never drains
        # a pipe, so a child writing more than the OS pipe buffer (~64 KB - easy for
        # dovi_tool/ffmpeg on a damaged stream) blocked forever and the run was reported
        # as "timed out" after 10-30 minutes.
        with tempfile.TemporaryFile() as err_file:
            proc = subprocess.Popen(
                cmd, stdout=subprocess.DEVNULL, stderr=err_file,
                creationflags=creationflags
            )
            elapsed = 0
            while proc.poll() is None:
                if cancel_event and cancel_event.is_set():
                    proc.kill()
                    proc.wait()
                    return -1, "cancelled"
                if elapsed >= timeout_secs:
                    proc.kill()
                    proc.wait()
                    return -1, f"timed out after {timeout_secs}s"
                time.sleep(poll_interval)
                elapsed += poll_interval
            err_file.seek(0)
            stderr_text = err_file.read().decode('utf-8', errors='replace')
        return proc.returncode, stderr_text

    @staticmethod
    def _estimate_extraction_timeout(video_path: Path, base_timeout: int = 600) -> int:
        """
        Estimate extraction timeout for large/slow sources.

        UHD remux files on slower external storage may legitimately exceed 600s.
        """
        try:
            size_gb = float(video_path.stat().st_size) / (1024.0 ** 3)
        except Exception:
            return base_timeout

        # reading the whole stream at a pessimistic 30 MB/s (a USB drive shared with another job), at least the
        # old buckets (20 GB -> 15 min, 40 GB -> 20 min, 80 GB -> 30 min), at most two hours
        slow_read_s = size_gb * 1024.0 / 30.0
        floor = 1800 if size_gb >= 80.0 else 1200 if size_gb >= 40.0 else 900 if size_gb >= 20.0 else base_timeout
        return int(min(7200, max(floor, slow_read_s)))

    def _probe_dv_signaling(self, video_path: Path) -> Dict[str, Any]:
        """
        Probe DV signaling via ffprobe side data.

        Returns:
            {
                'has_dv': bool,
                'rpu_present': bool,
                'profile': int,
                'level': int,
            }
        """
        if not self.ffprobe_path:
            return {'has_dv': False, 'rpu_present': False, 'profile': 0, 'level': 0, 'bl_compatible_id': 0, 'el_present': False}

        cmd = [
            self.ffprobe_path,
            '-v', 'error',
            '-select_streams', 'v:0',
            '-show_entries',
            'stream_side_data=side_data_type,dv_profile,dv_level,rpu_present_flag,el_present_flag,bl_present_flag,dv_bl_signal_compatibility_id',
            '-of', 'json',
            str(video_path),
        ]
        try:
            result = run_bounded(
                cmd,
                capture_output=True,
                text=True,
                timeout=20,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
            )
            if result.returncode != 0:
                return {'has_dv': False, 'rpu_present': False, 'profile': 0, 'level': 0, 'bl_compatible_id': 0, 'el_present': False}
            payload = json.loads(result.stdout or '{}')
            streams = payload.get('streams') or []
            for stream in streams:
                for side_data in stream.get('side_data_list', []):
                    if str(side_data.get('side_data_type', '')).lower() == 'dovi configuration record':
                        return {
                            'has_dv': True,
                            'rpu_present': bool(side_data.get('rpu_present_flag', 0)),
                            'profile': int(side_data.get('dv_profile', 0) or 0),
                            'level': int(side_data.get('dv_level', 0) or 0),
                            'bl_compatible_id': int(side_data.get('dv_bl_signal_compatibility_id', 0) or 0),
                            'el_present': bool(side_data.get('el_present_flag', 0)),
                        }
            return {'has_dv': False, 'rpu_present': False, 'profile': 0, 'level': 0, 'bl_compatible_id': 0, 'el_present': False}
        except Exception:
            return {'has_dv': False, 'rpu_present': False, 'profile': 0, 'level': 0, 'bl_compatible_id': 0, 'el_present': False}

    def _demux_hevc_annexb(self, video_path: Path, hevc_path: str) -> Tuple[bool, str]:
        """Demux/remux first video stream to Annex-B HEVC elementary stream."""
        if not self.ffmpeg_path:
            return False, "ffmpeg not found"

        cmd = [
            self.ffmpeg_path,
            '-v', 'error',
            '-y',
            '-i', str(video_path),
            '-map', '0:v:0',
            '-c:v', 'copy',
            '-an', '-sn', '-dn',
            '-bsf:v', 'hevc_mp4toannexb',
            '-f', 'hevc',
            hevc_path
        ]
        self._demux_ok = False
        try:
            result = run_bounded(
                cmd,
                capture_output=True,
                text=True,
                timeout=self._estimate_extraction_timeout(Path(video_path), base_timeout=600),
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
            )
            if result.returncode != 0:
                stderr_text = result.stderr.strip() if result.stderr else "unknown ffmpeg error"
                return False, stderr_text
            if not os.path.exists(hevc_path) or os.path.getsize(hevc_path) <= 0:
                return False, "hevc elementary stream not created"
            self._demux_ok = True
            return True, ""
        except Exception as e:
            return False, str(e)
        finally:
            # a failed or timed-out demux leaves a partial stream of tens of GB: never leave it on the drive
            try:
                if os.path.exists(hevc_path) and not self._demux_ok:
                    os.remove(hevc_path)
            except OSError:
                pass

    def _extract_rpu_via_annexb_pipe(
        self,
        video_path: Path,
        rpu_path: str,
        cancel_event: Optional[Any],
        timeout_secs: int = 1200
    ) -> Tuple[bool, str]:
        """
        Stream Annex-B HEVC from ffmpeg to dovi_tool without giant temp files.
        """
        if not self.ffmpeg_path:
            return False, "ffmpeg not found"

        ffmpeg_cmd = [
            self.ffmpeg_path,
            '-v', 'error',
            '-i', str(video_path),
            '-map', '0:v:0',
            '-c:v', 'copy',
            '-an', '-sn', '-dn',
            '-bsf:v', 'hevc_mp4toannexb',
            '-f', 'hevc',
            '-'
        ]
        dovi_cmd = [
            self.dovi_tool_path,
            'extract-rpu',
            '-',
            '-o', rpu_path
        ]
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
        ffmpeg_proc = None
        dovi_proc = None
        # stderr of both processes goes to temp files (see _run_cancellable): the loop
        # below only poll()s, so a full stderr pipe would deadlock the whole pipeline.
        ffmpeg_err = tempfile.TemporaryFile()
        dovi_err = tempfile.TemporaryFile()
        try:
            ffmpeg_proc = subprocess.Popen(
                ffmpeg_cmd,
                stdout=subprocess.PIPE,
                stderr=ffmpeg_err,
                creationflags=creationflags
            )
            dovi_proc = subprocess.Popen(
                dovi_cmd,
                stdin=ffmpeg_proc.stdout,
                stdout=subprocess.DEVNULL,
                stderr=dovi_err,
                creationflags=creationflags
            )
            # Allow ffmpeg to receive SIGPIPE if dovi_tool exits.
            if ffmpeg_proc.stdout:
                ffmpeg_proc.stdout.close()

            elapsed = 0
            poll_interval = 2
            while dovi_proc.poll() is None:
                if cancel_event and cancel_event.is_set():
                    dovi_proc.kill()
                    ffmpeg_proc.kill()
                    dovi_proc.wait()
                    ffmpeg_proc.wait()
                    return False, "cancelled"
                if elapsed >= timeout_secs:
                    dovi_proc.kill()
                    ffmpeg_proc.kill()
                    dovi_proc.wait()
                    ffmpeg_proc.wait()
                    return False, f"timed out after {timeout_secs}s"
                time.sleep(poll_interval)
                elapsed += poll_interval

            try:
                ffmpeg_proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                ffmpeg_proc.kill()
                ffmpeg_proc.wait()
            dovi_err.seek(0)
            ffmpeg_err.seek(0)
            dovi_stderr = dovi_err.read().decode('utf-8', errors='replace')
            ffmpeg_stderr = ffmpeg_err.read().decode('utf-8', errors='replace')
            if dovi_proc.returncode == 0 and os.path.exists(rpu_path) and os.path.getsize(rpu_path) > 0:
                return True, ""
            msg = (dovi_stderr or ffmpeg_stderr or "Annex-B pipe extraction failed").strip()
            return False, msg
        except Exception as e:
            return False, str(e)
        finally:
            for proc in (dovi_proc, ffmpeg_proc):
                if proc and proc.poll() is None:
                    proc.kill()
            ffmpeg_err.close()
            dovi_err.close()

    def _extract_rpu_with_fallbacks(
        self,
        video_path: Path,
        rpu_path: str,
        cancel_event: Optional[Any]
    ) -> Tuple[bool, str, str]:
        """
        Extract RPU metadata with robust fallback pipeline.

        Returns:
            (success, method, message)
            method: 'direct', 'demux_hevc_annexb', or 'none'
        """
        direct_cmd = [
            self.dovi_tool_path,
            "extract-rpu",
            str(video_path),
            "-o", rpu_path
        ]
        direct_timeout = self._estimate_extraction_timeout(video_path, base_timeout=600)
        fallback_timeout = max(1200, direct_timeout)
        returncode, stderr_text = self._run_cancellable(
            direct_cmd, cancel_event, timeout_secs=direct_timeout
        )
        timed_out_direct = False
        if returncode == -1:
            msg = str(stderr_text or "").lower()
            if "cancelled" in msg:
                return False, 'none', stderr_text
            if "timed out" in msg:
                timed_out_direct = True
            else:
                return False, 'none', stderr_text
        if returncode == 0 and os.path.exists(rpu_path) and os.path.getsize(rpu_path) > 0:
            return True, 'direct', ''

        # Fallback path 1: stream Annex-B HEVC via ffmpeg pipe (no giant temp file).
        pipe_ok, pipe_msg = self._extract_rpu_via_annexb_pipe(
            video_path, rpu_path, cancel_event, timeout_secs=fallback_timeout
        )
        if pipe_ok:
            return True, 'annexb_pipe', ''

        # Fallback path 2: remux/demux to HEVC Annex-B elementary stream, then extract RPU
        # This is disk-heavy (the whole video stream is written out); keep as last resort only, and only when the
        # temp drive can hold it - an 80 GB remux once filled the system drive's last 12 GB before failing.
        try:
            need = os.path.getsize(str(video_path))
            free = shutil.disk_usage(tempfile.gettempdir()).free
        except OSError:
            need, free = 0, 1 << 60
        if need and free < need * 1.1 + (1 << 30):
            gb = 1024.0 ** 3
            msg = (f"not enough free disk space for the temporary video stream ({need / gb:.0f} GB needed, "
                   f"{free / gb:.0f} GB free in {tempfile.gettempdir()}); the streaming extraction also failed: "
                   f"{pipe_msg or stderr_text or 'unknown error'}")
            return False, 'none', msg
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp_dir:
            hevc_path = os.path.join(temp_dir, "video_annexb.hevc")
            demux_ok, demux_msg = self._demux_hevc_annexb(video_path, hevc_path)
            if not demux_ok:
                msg = pipe_msg or stderr_text or demux_msg or "all extraction paths failed"
                return False, 'none', msg

            fallback_cmd = [
                self.dovi_tool_path,
                "extract-rpu",
                hevc_path,
                "-o", rpu_path
            ]
            fb_returncode, fb_stderr_text = self._run_cancellable(
                fallback_cmd, cancel_event, timeout_secs=fallback_timeout
            )
            if fb_returncode == -1:
                return False, 'none', fb_stderr_text
            if fb_returncode == 0 and os.path.exists(rpu_path) and os.path.getsize(rpu_path) > 0:
                return True, 'demux_hevc_annexb', ''

            msg = fb_stderr_text or pipe_msg or stderr_text or "RPU extraction failed after fallback"
            if timed_out_direct and "timed out" not in str(msg).lower():
                msg = f"direct path timed out; {msg}"
            return False, 'none', msg

    def extract_metadata(self, video_path: Path, cancel_event: Optional[Any] = None) -> Optional[DolbyVisionMetadata]:
        """Extract Dolby Vision RPU metadata, or None. Use :meth:`inspect` to learn WHY
        there is none (no DV / RPU stripped / could not be checked)."""
        return self.inspect(video_path, cancel_event).metadata

    def inspect(self, video_path: Path, cancel_event: Optional[Any] = None) -> DolbyVisionInspection:
        """Find out whether ``video_path`` is genuine Dolby Vision and read its RPU.

        Returns a :class:`DolbyVisionInspection` whose ``status`` separates the cases that
        extract_metadata() used to collapse into a bare ``None``: a stream that merely
        carries a Dolby Vision *label* (container signalling, no RPU) is NOT Dolby Vision.
        """
        if not self.is_available():
            self.logger.debug("dovi_tool not found, skipping DV analysis")
            return DolbyVisionInspection(DV_STATUS_UNKNOWN, message="dovi_tool not available")

        try:
            probe = self._probe_dv_signaling(video_path)
            if not probe.get('has_dv', False):
                self.logger.info(f"   ℹ️ No DV signaling found in {video_path.name} (ffprobe)")
                return DolbyVisionInspection(DV_STATUS_NO_DV, signaling=probe)

            # The container says "no RPU" outright: nothing to extract.
            if not probe.get('rpu_present', True):
                self.logger.warning(f"   ⚠️ {video_path.name} signals Dolby Vision but declares no RPU")
                return DolbyVisionInspection(
                    DV_STATUS_RPU_MISSING, signaling=probe,
                    message="the container's Dolby Vision configuration declares rpu_present_flag=0")

            with tempfile.TemporaryDirectory() as temp_dir:
                rpu_path = os.path.join(temp_dir, "rpu.bin")

                # Step 1: Extract RPU from video (reads the whole stream: minutes for a full movie), unless this
                # exact file was extracted before
                if self._rpu_cache_load(video_path, rpu_path):
                    self.logger.info(f"   ♻️ RPU for {video_path.name} taken from the cache (file unchanged)")
                    success, method, message = True, 'cache', ''
                else:
                    self.logger.info(f"   📥 Extracting DV RPU from {video_path.name}...")
                    success, method, message = self._extract_rpu_with_fallbacks(
                        video_path, rpu_path, cancel_event
                    )
                    if success:
                        self._rpu_cache_store(video_path, rpu_path)

                if not success:
                    if message == "cancelled" or "timed out" in str(message).lower():
                        self.logger.info(f"   ⏹️ RPU extraction {message} for {video_path.name}")
                        return DolbyVisionInspection(DV_STATUS_UNKNOWN, signaling=probe, message=str(message))
                    # dovi_tool ran to completion and wrote an EMPTY rpu file: it parsed the
                    # stream and found no RPU in it. That is "claims DV, has no RPU". If the
                    # tool failed without producing the file we cannot tell, so say unknown.
                    empty_rpu = os.path.exists(rpu_path) and os.path.getsize(rpu_path) == 0
                    # dovi_tool 2.3.4 and later do not write an empty file for a stream without RPUs: they
                    # fail with "Error: No RPU was found in input file". Same meaning, different report.
                    tool_says_no_rpu = any(m in str(message).lower() for m in _NO_RPU_MESSAGES)
                    if empty_rpu or tool_says_no_rpu:
                        self.logger.warning(
                            f"   ⚠️ {video_path.name} signals Dolby Vision (profile {probe.get('profile', 0)}) "
                            "but contains no RPU - it is NOT Dolby Vision (stripped or damaged)")
                        return DolbyVisionInspection(
                            DV_STATUS_RPU_MISSING, signaling=probe,
                            message="Dolby Vision is signalled in the container but the video contains no RPU")
                    self.logger.warning(
                        "   ⚠️ RPU extraction failed despite DV RPU signaling "
                        f"(profile {probe.get('profile', 0)}): {str(message)[:200] if message else 'unknown error'}")
                    return DolbyVisionInspection(DV_STATUS_UNKNOWN, signaling=probe, message=str(message)[:300])

                if method == 'annexb_pipe':
                    self.logger.info("   ✅ RPU extracted via Annex-B stream fallback")
                elif method == 'demux_hevc_annexb':
                    self.logger.info("   ✅ RPU extracted via Annex-B demux fallback")
                self.logger.info(f"   ✅ RPU extracted ({os.path.getsize(rpu_path) / 1024 / 1024:.1f} MB)")

                # Step 2: Get summary info from RPU
                export_cmd = [
                    self.dovi_tool_path,
                    "info",
                    "-s",  # Summary mode
                    rpu_path
                ]

                result = run_bounded(
                    export_cmd,
                    capture_output=True,
                    text=True,
                    timeout=60,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
                )

                if result.returncode != 0:
                    self.logger.warning(f"   ⚠️ RPU info failed: {result.stderr[:200] if result.stderr else 'unknown error'}")
                    return DolbyVisionInspection(DV_STATUS_UNKNOWN, signaling=probe,
                                                 message=(result.stderr or "dovi_tool info failed")[:300])

                # Parse the summary output (text format, not JSON)
                metadata = self._parse_dovi_summary(result.stdout, probe)
                if metadata is None:
                    return DolbyVisionInspection(DV_STATUS_UNKNOWN, signaling=probe,
                                                 message="could not parse the dovi_tool summary")
                return DolbyVisionInspection(DV_STATUS_OK, metadata=metadata, signaling=probe)

        except Exception as e:
            self.logger.debug(f"DV extraction failed: {e}")
            return DolbyVisionInspection(DV_STATUS_UNKNOWN, message=str(e)[:300])

    @staticmethod
    def _parse_line_frames(line: str, ctx: Dict) -> None:
        match = re.search(r'Frames:\s*(\d+)', line)
        if match:
            ctx['total_frames'] = int(match.group(1))
            ctx['rpu_count'] = ctx['total_frames']

    @staticmethod
    def _parse_line_profile(line: str, ctx: Dict) -> None:
        match = re.search(r'Profile:\s*(\d+)', line)
        if match:
            ctx['profile'] = int(match.group(1))
            variant = re.search(r'\b(FEL|MEL)\b', line)
            if variant:
                ctx['profile_variant'] = variant.group(1)

    @staticmethod
    def _parse_line_dm_version(line: str, ctx: Dict) -> None:
        match = re.search(r'DM version:\s*(\d+)', line)
        if match and int(match.group(1)) > 0:
            ctx['has_dynamic'] = True

    @staticmethod
    def _parse_line_scene_count(line: str, ctx: Dict) -> None:
        match = re.search(r'(\d+)', line)
        if match:
            ctx['scene_count'] = int(match.group(1))
            if ctx['scene_count'] > 100:
                ctx['has_dynamic'] = True

    @staticmethod
    def _parse_line_mastering_display(line: str, ctx: Dict) -> None:
        match = re.search(r'([\d.]+)/([\d.]+)\s*nits', line)
        if match:
            ctx['min_pq'] = float(match.group(1))
            ctx['max_pq'] = float(match.group(2))

    @staticmethod
    def _parse_line_content_light(line: str, ctx: Dict) -> None:
        cll = re.search(r'MaxCLL:\s*([\d.]+)\s*nits', line)
        fall = re.search(r'MaxFALL:\s*([\d.]+)\s*nits', line)
        if cll:
            ctx['max_cll'] = float(cll.group(1))
        if fall:
            ctx['max_fall'] = float(fall.group(1))

    @staticmethod
    def _parse_line_l2_trims(line: str, ctx: Dict) -> None:
        trim_matches = re.findall(r'(\d+)\s*nits', line)
        ctx['trim_values'].extend([float(t) for t in trim_matches])

    @staticmethod
    def _parse_line_l5(line: str, ctx: Dict) -> None:
        ctx['l5_present'] = True

    # Line dispatch: (condition_fn, parser_fn) pairs
    _LINE_PARSERS = [
        (lambda line: line.startswith('Frames:'), lambda self, l, c: DolbyVisionAnalyzer._parse_line_frames(l, c)),
        (lambda line: line.startswith('Profile:'), lambda self, l, c: DolbyVisionAnalyzer._parse_line_profile(l, c)),
        (lambda line: 'DM version:' in line, lambda self, l, c: DolbyVisionAnalyzer._parse_line_dm_version(l, c)),
        (lambda line: 'Scene/shot count:' in line or 'scene count:' in line.lower(),
         lambda self, l, c: DolbyVisionAnalyzer._parse_line_scene_count(l, c)),
        (lambda line: 'RPU mastering display:' in line,
         lambda self, l, c: DolbyVisionAnalyzer._parse_line_mastering_display(l, c)),
        # "RPU content light level (L1): MaxCLL: 487.02 nits, MaxFALL: 49.49 nits" (the L6 line has the
        # same words but is the static HDR10 fallback and is usually 0).
        (lambda line: 'content light level (L1)' in line,
         lambda self, l, c: DolbyVisionAnalyzer._parse_line_content_light(l, c)),
        (lambda line: 'L2 trims:' in line, lambda self, l, c: DolbyVisionAnalyzer._parse_line_l2_trims(l, c)),
        (lambda line: 'L5' in line and 'offsets' in line,
         lambda self, l, c: DolbyVisionAnalyzer._parse_line_l5(l, c)),
    ]

    @staticmethod
    def _calc_trim_variance(trim_values: List[float]) -> float:
        if len(trim_values) > 1:
            import statistics
            try:
                return statistics.stdev(trim_values)
            except Exception:
                pass
        return 0.0

    def _parse_dovi_summary(self, summary_text: str, probe: Optional[Dict[str, Any]] = None) -> Optional[DolbyVisionMetadata]:
        """Parse dovi_tool info --summary text output"""
        try:
            self.logger.debug(f"Parsing DV summary:\n{summary_text[:500]}")
            
            ctx: Dict = {
                'profile': 0, 'total_frames': 0, 'rpu_count': 0,
                'min_pq': None, 'max_pq': None,   # nits; None = no mastering-display line
                'has_dynamic': False, 'l5_present': False,
                'scene_count': 0, 'trim_values': [], 'max_cll': 0.0, 'max_fall': 0.0,
            }
            
            for line in summary_text.strip().split('\n'):
                line = line.strip()
                for condition, parser in self._LINE_PARSERS:
                    if condition(line):
                        parser(self, line, ctx)
            
            dynamic_trim_variance = self._calc_trim_variance(ctx['trim_values'])
            static_metadata = ctx['scene_count'] > 100 and dynamic_trim_variance < 0.1
            
            if ctx['profile'] == 0:
                self.logger.warning("   ⚠️ Could not parse DV profile from summary")
                return None
            
            md_known = ctx['min_pq'] is not None and ctx['max_pq'] is not None
            min_nits = ctx['min_pq'] if md_known else 0.0
            max_nits = ctx['max_pq'] if md_known else 0.0
            avg_pq = (min_nits + max_nits) / 2
            
            display_txt = f"{min_nits}-{max_nits} nits" if md_known else "mastering display unknown"
            self.logger.info(
                f"   📊 Parsed: Profile {ctx['profile']}, "
                f"{ctx['total_frames']} frames, {display_txt}")
            if ctx['scene_count'] > 0:
                self.logger.info(
                    f"   🎬 Scenes: {ctx['scene_count']}, Trim variance: {dynamic_trim_variance:.2f}")
            
            probe = probe or {}
            return DolbyVisionMetadata(
                profile=ctx['profile'],
                # dovi_tool's summary has neither; ffprobe reads both from the DOVI
                # configuration record. They were hard-coded to 0, which made profile 8.1
                # (HDR10 base) and 8.4 (HLG base) indistinguishable.
                level=int(probe.get('level', 0) or 0),
                bl_compatible_id=int(probe.get('bl_compatible_id', 0) or 0),
                el_present=bool(probe.get('el_present', False)),
                profile_variant=ctx.get('profile_variant', ''),
                max_cll_nits=ctx['max_cll'],
                max_fall_nits=ctx['max_fall'],
                min_pq=min_nits,
                max_pq=max_nits,
                avg_pq=avg_pq,
                total_frames=ctx['total_frames'],
                rpu_count=ctx['rpu_count'],
                has_dynamic_metadata=ctx['has_dynamic'],
                l5_metadata_present=ctx['l5_present'],
                cross_component=False,
                scene_count=ctx['scene_count'],
                dynamic_trim_variance=dynamic_trim_variance,
                static_metadata=static_metadata,
                mastering_display_known=md_known,
            )
            
        except Exception as e:
            self.logger.debug(f"Failed to parse dovi_tool summary: {e}")
            return None
    
    _V1 = "Video 1"
    _V2 = "Video 2"

    @staticmethod
    def _dv_label(v1_condition: bool) -> str:
        """Return 'Video 1' or 'Video 2' based on condition."""
        return DolbyVisionAnalyzer._V1 if v1_condition else DolbyVisionAnalyzer._V2

    @staticmethod
    def _compare_dv_features(
        metadata1: 'DolbyVisionMetadata',
        metadata2: 'DolbyVisionMetadata'
    ) -> Tuple[List[str], List[str]]:
        """Compare DV features and return (reasons, warnings)."""
        reasons: List[str] = []
        warnings: List[str] = []
        lbl = DolbyVisionAnalyzer._dv_label
        v1_range = metadata1.max_pq - metadata1.min_pq
        v2_range = metadata2.max_pq - metadata2.min_pq

        if metadata1.profile != metadata2.profile:
            reasons.append(f"Profile difference: P{metadata1.profile_label} vs P{metadata2.profile_label}")
            reasons.append(f"{lbl(metadata1.profile > metadata2.profile)} uses newer DV profile")
        elif metadata1.profile_label != metadata2.profile_label:
            # Same dv_profile number but a different base layer, e.g. 8.1 (HDR10) vs 8.4 (HLG).
            reasons.append(
                f"Profile difference: P{metadata1.profile_label} ({metadata1.base_layer} base layer) vs "
                f"P{metadata2.profile_label} ({metadata2.base_layer} base layer)")

        if metadata1.base_layer != metadata2.base_layer:
            warnings.append(
                f"Different base layers ({metadata1.base_layer} vs {metadata2.base_layer}): the decoded "
                "pictures use different transfer functions, so pixel metrics are less comparable and "
                "the verdict deserves lower confidence")

        if metadata1.has_dynamic_metadata != metadata2.has_dynamic_metadata:
            reasons.append(f"{lbl(metadata1.has_dynamic_metadata)} has dynamic DV metadata (scene-optimized)")

        both_known = metadata1.mastering_display_known and metadata2.mastering_display_known

        if both_known and abs(v1_range - v2_range) > 100:
            hi, lo = max(v1_range, v2_range), min(v1_range, v2_range)
            reasons.append(f"{lbl(v1_range > v2_range)} wider HDR range ({hi:.0f} vs {lo:.0f} PQ)")

        if metadata1.l5_metadata_present != metadata2.l5_metadata_present:
            reasons.append(f"{lbl(metadata1.l5_metadata_present)} has advanced L5 color metadata")

        for idx, md in [(DolbyVisionAnalyzer._V1, metadata1), (DolbyVisionAnalyzer._V2, metadata2)]:
            rng = md.max_pq - md.min_pq
            if md.rpu_count < md.total_frames * 0.5:
                warnings.append(f"{idx}: Incomplete RPU metadata (<50% coverage)")
            if md.mastering_display_known and rng < 200:
                warnings.append(f"{idx}: Narrow HDR range (poor DV utilization)")

        return reasons, warnings

    def compare(
        self,
        metadata1: Optional[DolbyVisionMetadata],
        metadata2: Optional[DolbyVisionMetadata]
    ) -> Dict[str, Any]:
        """
        Compare DV implementations between two videos.
        
        Returns:
            Dict with comparison results and winner
        """
        if not metadata1 and not metadata2:
            return {'both_have_dv': False, 'winner': 'tie', 'reason': 'Neither video has Dolby Vision'}
        
        if metadata1 and not metadata2:
            return {
                'both_have_dv': False, 'winner': 'video1',
                'reason': 'Only Video 1 has Dolby Vision',
                'v1_profile': metadata1.profile, 'v1_quality': metadata1.quality_score,
                'v1_profile_label': metadata1.profile_label, 'v1_base_layer': metadata1.base_layer,
            }
        
        if metadata2 and not metadata1:
            return {
                'both_have_dv': False, 'winner': 'video2',
                'reason': 'Only Video 2 has Dolby Vision',
                'v2_profile': metadata2.profile, 'v2_quality': metadata2.quality_score,
                'v2_profile_label': metadata2.profile_label, 'v2_base_layer': metadata2.base_layer,
            }
        
        # Both have DV - compare quality
        if metadata1.mastering_display_known and metadata2.mastering_display_known:
            v1_score = metadata1.quality_score
            v2_score = metadata2.quality_score
        else:
            # Missing mastering metadata is unknown, not best-case: score both videos
            # without the mastering-display sub-scores so neither gets an advantage.
            v1_score = metadata1.quality_score_without_mastering()
            v2_score = metadata2.quality_score_without_mastering()
        reasons, warnings = self._compare_dv_features(metadata1, metadata2)
        
        # Determine winner
        score_diff = abs(v1_score - v2_score)
        
        if score_diff < 5:
            winner, confidence = 'tie', 50
            verdict = "DV implementations are equivalent"
        elif v1_score > v2_score:
            winner, confidence = 'video1', min(95, 60 + score_diff)
            verdict = f"Video 1 has superior DV implementation (+{score_diff:.0f} quality)"
        else:
            winner, confidence = 'video2', min(95, 60 + score_diff)
            verdict = f"Video 2 has superior DV implementation (+{score_diff:.0f} quality)"
        
        return {
            'both_have_dv': True,
            'winner': winner,
            'confidence': confidence,
            'verdict': verdict,
            'v1_quality': v1_score,
            'v2_quality': v2_score,
            'v1_profile': metadata1.profile,
            'v2_profile': metadata2.profile,
            'v1_profile_label': metadata1.profile_label,
            'v2_profile_label': metadata2.profile_label,
            'v1_base_layer': metadata1.base_layer,
            'v2_base_layer': metadata2.base_layer,
            'base_layer_mismatch': metadata1.base_layer != metadata2.base_layer,
            'v1_dynamic': metadata1.has_dynamic_metadata,
            'v2_dynamic': metadata2.has_dynamic_metadata,
            'v1_pq_range': metadata1.max_pq - metadata1.min_pq,
            'v2_pq_range': metadata2.max_pq - metadata2.min_pq,
            'reasons': reasons,
            'warnings': warnings
        }


def describe_inspection(inspection: "DolbyVisionInspection") -> Dict[str, Any]:
    """JSON-friendly summary of one file's Dolby Vision facts (used by the reports)."""
    sig = inspection.signaling or {}
    out: Dict[str, Any] = {
        'status': inspection.status,
        'message': inspection.message,
        'signaled_profile': sig.get('profile', 0) or None,
        'signaled_level': sig.get('level', 0) or None,
        'signaled_bl_compatible_id': sig.get('bl_compatible_id'),
        'rpu_present_flag': sig.get('rpu_present'),
        'el_present_flag': sig.get('el_present'),
    }
    md = inspection.metadata
    if md is not None:
        out.update({
            'profile': md.profile,
            'profile_label': md.profile_label,
            'level': md.level,
            'bl_compatible_id': md.bl_compatible_id,
            'base_layer': md.base_layer,
            'el_present': md.el_present,
            'profile_variant': md.profile_variant or None,
            'rpu_frames': md.rpu_count,
            'total_frames': md.total_frames,
            'dynamic_metadata': md.has_dynamic_metadata,
            'scene_count': md.scene_count,
            'quality_score': round(float(md.quality_score), 1),
            'mastering_display_nits': (
                [md.min_pq, md.max_pq] if md.mastering_display_known else None),
            'max_cll_nits': md.max_cll_nits or None,
            'max_fall_nits': md.max_fall_nits or None,
            'l5_metadata': md.l5_metadata_present,
            'raised_blacks': md.raised_blacks,
            'compressed_highlights': md.compressed_highlights,
        })
    else:
        out['base_layer'] = inspection.base_layer if sig else None
    return out


def dv_report_lines(dv_report: Optional[Dict[str, Any]]) -> List[str]:
    """Human-readable lines for the Dolby Vision part of a report (shared by the text and
    HTML reports so they always say the same thing)."""
    if not dv_report:
        return []
    lines: List[str] = []
    for idx in (1, 2):
        e = dv_report.get(f'video{idx}') or {}
        status = e.get('status')
        if status == DV_STATUS_OK:
            md = ""
            if e.get('mastering_display_nits'):
                lo, hi = e['mastering_display_nits']
                md = f"; mastering display {lo:g}-{hi:g} nits"
            if e.get('max_cll_nits'):
                md += f"; brightest content (RPU MaxCLL) {e['max_cll_nits']:g} nits"
            kind = f" {e['profile_variant']}" if e.get('profile_variant') and e.get('profile_label') in ('7', None) else ""
            lines.append(
                f"Video {idx}: Dolby Vision profile {e.get('profile_label')}{kind} "
                f"({e.get('base_layer')} base layer), level {e.get('level') or '?'}; "
                f"{e.get('rpu_frames')}/{e.get('total_frames')} frames carry an RPU, "
                f"{e.get('scene_count')} scenes, "
                f"{'dynamic' if e.get('dynamic_metadata') else 'static'} metadata{md}; "
                f"DV quality {e.get('quality_score')}/100.")
            signaled, actual = e.get('signaled_profile'), e.get('profile')
            if signaled and actual and signaled != actual:
                lines.append(
                    f"Video {idx}: the container signals Dolby Vision profile {signaled}, but the RPU in the "
                    f"video stream is profile {actual}; the RPU (what a player actually reads) is used.")
        elif status == DV_STATUS_RPU_MISSING:
            lines.append(
                f"Video {idx}: claims Dolby Vision (profile {e.get('signaled_profile') or '?'}) but contains NO RPU - "
                f"it is not Dolby Vision. Judged as {e.get('effective_hdr_format')} and given no Dolby Vision credit.")
        elif status == DV_STATUS_UNKNOWN:
            why = f" ({e['message']})" if e.get('message') else ""
            lines.append(f"Video {idx}: Dolby Vision is signalled but could not be verified{why}; "
                         "no conclusion is drawn from the label.")
        else:
            lines.append(f"Video {idx}: not Dolby Vision ({e.get('declared_hdr_format') or 'SDR'}).")
    cmp_ = dv_report.get('comparison')
    if cmp_ and cmp_.get('verdict'):
        lines.append(f"Dolby Vision comparison: {cmp_['verdict']}.")
        lines.extend(f"  - {r}" for r in (cmp_.get('reasons') or []))
    for w in dv_report.get('warnings') or []:
        lines.append(f"Warning: {w}")
    return lines


# Convenience function
def analyze_dolby_vision(
    video1_path: Path,
    video2_path: Path,
    logger: Optional[logging.Logger] = None
) -> Optional[Dict[str, Any]]:
    """
    Analyze and compare Dolby Vision between two videos.
    
    Returns None if DV analysis is not available.
    """
    analyzer = DolbyVisionAnalyzer(logger=logger)
    
    if not analyzer.is_available():
        return None
    
    dv1 = analyzer.extract_metadata(video1_path)
    dv2 = analyzer.extract_metadata(video2_path)
    
    return analyzer.compare(dv1, dv2)


if __name__ == '__main__':
    # Test
    logging.basicConfig(level=logging.INFO)
    
    analyzer = DolbyVisionAnalyzer()
    print(f"dovi_tool available: {analyzer.is_available()}")
    if analyzer.is_available():
        print(f"dovi_tool path: {analyzer.dovi_tool_path}")
