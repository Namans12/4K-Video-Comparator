#!/usr/bin/env python3
"""
Enhanced Video Comparator - Industry-Grade Quality Analysis

A comprehensive video quality comparison system that integrates:
- Full resolution analysis (no quality-degrading downscaling)
- Scene-aware smart sampling with content fingerprinting
- Industry-standard NR-IQA metrics (PIQE, BRISQUE)
- HDR implementation quality analysis
- Film grain vs compression noise detection
- Over-sharpening halo detection
- Motion integrity analysis (frame blending, judder)
- Color accuracy (Delta-E 2000)
- Metadata-aware comparison

This is designed for accurate, uncompromised video quality comparison
suitable for comparing different encodes of the same content.
"""

import runtime_bootstrap  # noqa: F401  (MUST be first: loads torch before numpy/cv2/scipy)
import os
# IMPORTANT: Set OpenCV/FFmpeg log levels BEFORE importing cv2
os.environ['OPENCV_LOG_LEVEL'] = 'ERROR'
os.environ['OPENCV_FFMPEG_LOGLEVEL'] = '-8'  # AV_LOG_QUIET
os.environ['OPENCV_FFMPEG_READ_ATTEMPTS'] = '65536'
os.environ['OPENCV_OPENCL_LOGGING'] = '0'    # Suppress OpenCL initialization messages
os.environ['OPENCV_OPENCL_DEBUG'] = '0'      # Suppress OpenCL debug messages
os.environ['OPENCV_VIDEOIO_DEBUG'] = '0'     # Suppress video I/O debug messages
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')  # Avoid OpenMP runtime clashes (NumPy/Torch)

# torch is preloaded by runtime_bootstrap (above) to avoid Windows DLL load-order issues.

import cv2
try:
    if hasattr(cv2, "setLogLevel"):
        cv2.setLogLevel(0)  # 0 = SILENT (most aggressive suppression)
except Exception:
    pass

import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional, Callable
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import re
import time
import hashlib
import threading
import copy
from PIL import Image
from ffmpeg_locator import find_ffmpeg, find_ffprobe
import subprocess
from bounded_subprocess import run_bounded
import brightness_bands

# Module-level logger for @staticmethod helpers, which have no access to self.logger.
logger = logging.getLogger(__name__)


class ComparisonCancelled(Exception):
    """Raised inside a comparison when the caller's cancel_event has been set."""


_LEADING_NUMBER_RE = re.compile(r'-?\d+(?:\.\d+)?')


def _leading_number(value, default=0, as_float: bool = False):
    """
    First number in a MediaInfo field, tolerant of multi-value strings.

    MediaInfo reports multi-layer / multi-value streams as e.g. '50000000 / 20000000' or
    '10 bits / 10 bits'; int() on those raises and used to abort the whole MediaInfo
    block, silently leaving bit depth, HDR format and bitrate at their defaults.
    """
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return float(value) if as_float else int(value)
    m = _LEADING_NUMBER_RE.search(str(value))
    if not m:
        return default
    return float(m.group()) if as_float else int(float(m.group()))

try:
    from skimage.metrics import structural_similarity as ssim
    SKIMAGE_SSIM_AVAILABLE = True
except Exception:
    ssim = None
    SKIMAGE_SSIM_AVAILABLE = False

# Import stderr suppression for FFmpeg warnings
from smart_sampler import suppress_stderr

# Try to import imagehash for perceptual hashing
try:
    import imagehash
    IMAGEHASH_AVAILABLE = True
except ImportError:
    IMAGEHASH_AVAILABLE = False
    imagehash = None

# Try to import MS-SSIM
try:
    from pytorch_msssim import ms_ssim
    import torch
    MSSSIM_AVAILABLE = True
except Exception:  # ImportError, or OSError from a broken torch/CUDA DLL load
    MSSSIM_AVAILABLE = False
    ms_ssim = None
    torch = None

# Import all analyzer modules
from smart_sampler import SmartSampler, SmartSamplingConfig, VideoAlignment
from nriqa_metrics import NRIQAMetrics
from hdr_implementation import HDRImplementationAnalyzer
from grain_analyzer import GrainAnalyzer
from halo_detector import HaloDetector
from motion_integrity import MotionIntegrityAnalyzer
from color_analysis import ColorAnalyzer
from neural_iqa import NeuralIQA
from utils import get_video_bit_depth
import hdr_tonemap
import letterbox
from axis_scoring import (
    AxisScoringEngine, AxisResult, AxisWinner, AxisScoringResult,
    SceneAxisWins, TOOL_GUARANTEE, HDRQualityAnalyzer
)
# The one definition of the picture result (basis, leader, plain words), shared with the reports and the ranking.
from html_report_generator import (DIFFERENT_PICTURES_TEXT, NO_LEAD_BASES, PARTLY_MATCHED_TEXT, PICTURE_BALANCED, PICTURE_SAME, PICTURE_UNCERTAIN,
                                   audio_text, bitrate_words, checks_won_text, classify_picture, codec_label,
                                   distinct_names, folder_name, fps_words, lean_score_note, measured_at_record,
                                   measured_pick_note, metric_display_name, picture_lean_lines, picture_leans,
                                   picture_words)

# Import hierarchical decision engine
try:
    from decision_engine import (
        HierarchicalDecisionEngine, VideoAttributes, DecisionResult,
        AXIS_WEIGHTS, IGNORED_AXES, make_decision
    )
    DECISION_ENGINE_AVAILABLE = True
except ImportError:
    DECISION_ENGINE_AVAILABLE = False
    HierarchicalDecisionEngine = None
    VideoAttributes = None
    DecisionResult = None

# Import texture analyzer (Fix C)
try:
    from texture_analyzer import TextureAnalyzer
    TEXTURE_ANALYZER_AVAILABLE = True
except ImportError:
    TEXTURE_ANALYZER_AVAILABLE = False
    TextureAnalyzer = None

# Import Dolby Vision analyzer
try:
    from dolby_vision_analyzer import DolbyVisionAnalyzer
    DOLBY_VISION_AVAILABLE = True
except ImportError:
    DOLBY_VISION_AVAILABLE = False
    DolbyVisionAnalyzer = None

# Import streaming processor for memory-efficient frame loading
try:
    from streaming_processor import VideoFrameGenerator, StreamingConfig, BatchProcessor
    STREAMING_AVAILABLE = True
except ImportError:
    STREAMING_AVAILABLE = False
    VideoFrameGenerator = None
    StreamingConfig = None
    BatchProcessor = None

# Try to import GPU acceleration
try:
    import cupy as cp
    from cupyx.scipy import ndimage as cp_ndimage
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False
    cp = None
    cp_ndimage = None

# Try to import pymediainfo for metadata
try:
    from pymediainfo import MediaInfo
    MEDIAINFO_AVAILABLE = True
except ImportError:
    MEDIAINFO_AVAILABLE = False


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class VideoMetadata:
    """Comprehensive video metadata"""
    path: Path
    filename: str
    file_size_bytes: int
    duration_seconds: float
    frame_count: int
    fps: float
    width: int
    height: int
    resolution_label: str  # "4K", "1080p", etc.
    bit_depth: int  # 8, 10, 12
    hdr_format: str  # "SDR", "HDR10", "HDR10+", "Dolby Vision", "HLG"
    color_space: str  # "BT.709", "BT.2020"
    color_primaries: str
    transfer_characteristics: str
    codec: str
    codec_profile: str
    codec_family: str  # "H.264/AVC", "H.265/HEVC", "VP9", "AV1", etc.
    bitrate_kbps: int
    audio_codec: str
    audio_channels: int
    audio_bitrate_kbps: int = 0
    # 'mediainfo_track', 'mediainfo_nominal', 'stream_size_duration', 'ffprobe_stream', 'ffprobe_stream_tag',
    # 'container_minus_audio' (an estimate) or 'unknown'. The whole-file rate is never the video rate.
    bitrate_source: str = "unknown"
    perceptual_hash: str = ""  # "|"-joined per-frame pHashes; content verification ONLY, never identity
    # Reported audio track's language (e.g. 'en'). Worth surfacing explicitly: a
    # release with foreign dubs ahead of the English track in the container can
    # otherwise report correct-looking codec/bitrate numbers for the wrong language.
    audio_language: str = ""
    # HDR10 static metadata: the brightest content in the programme (MaxCLL, nits) as written by the
    # encoder / mastering tool. 0.0 = not signalled. Often a generic or inflated value (1000 / 4000), so it is only
    # trusted when the decoded frames corroborate it (see hdr_tonemap.summarize_stats).
    max_cll_nits: float = 0.0
    # Frame rate mode as MediaInfo reports it: 'cfr', 'vfr' or None (not known). The range is only kept for 'vfr'.
    fps_mode: Optional[str] = None
    fps_min: Optional[float] = None
    fps_max: Optional[float] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """The metadata as exported (``metadata.enhanced``). A value that was not read (0: frame rate, duration, audio
        channels, audio bitrate) is exported as None, never as a measured 0."""
        return {
            'filename': self.filename,
            'file_size_mb': round(self.file_size_bytes / 1_000_000, 2),
            'duration': (f"{int(self.duration_seconds // 60)}m {int(self.duration_seconds % 60)}s"
                         if self.duration_seconds and self.duration_seconds > 0 else None),
            'resolution': f"{self.width}x{self.height} ({self.resolution_label})",
            'fps': round(self.fps, 3) if self.fps and self.fps > 0 else None,
            'fps_mode': self.fps_mode,
            'fps_min': self.fps_min,
            'fps_max': self.fps_max,
            'bit_depth': f"{self.bit_depth}-bit",
            'hdr_format': self.hdr_format,
            'color_space': self.color_space,
            'codec': f"{self.codec} ({self.codec_profile})" if self.codec_profile else self.codec,
            'codec_family': self.codec_family,
            'bitrate': f"{self.bitrate_kbps} kbps" if self.bitrate_kbps > 0 else "N/A",
            'bitrate_source': self.bitrate_source,
            'audio': (
                audio_text(self.audio_codec, self.audio_channels)
                + (f" @ {self.audio_bitrate_kbps} kbps" if self.audio_bitrate_kbps > 0 else "")
            ) if self.audio_codec else "N/A",
            'audio_codec': self.audio_codec,
            'audio_channels': self.audio_channels if (self.audio_channels or 0) > 0 else None,
            'audio_bitrate_kbps': self.audio_bitrate_kbps if (self.audio_bitrate_kbps or 0) > 0 else None,
            'audio_language': self.audio_language,
            'perceptual_hash': self.perceptual_hash
        }


@dataclass
class MetricScore:
    """Individual metric score with winner determination"""
    name: str
    display_name: str
    video1_value: float
    video2_value: float
    winner: str  # 'video1', 'video2', 'tie'
    margin_percent: float
    weight: float  # Importance weight for final scoring
    higher_is_better: bool
    category: str  # 'sharpness', 'noise', 'color', 'hdr', 'motion', 'artifacts'
    description: str = ""
    # Whether this metric actually contributed to the weighted verdict. A metric that
    # could not be computed (missing optional dependency) or that is structurally
    # incapable of telling the two files apart is reported for transparency but
    # excluded from scoring, so it cannot dilute a real difference into a near-tie.
    counted_in_score: bool = True
    exclusion_reason: str = ""


@dataclass
class FramePairAnalysis:
    """Analysis results for a single frame pair"""
    frame_index_v1: int
    frame_index_v2: int
    timestamp: float
    scene_category: str
    metrics: Dict[str, Tuple[float, float]]  # metric_name -> (video1_value, video2_value)
    # Presentation time (s from each stream's start) of the two pictures actually compared, when the reader knows it.
    pts_v1: Optional[float] = None
    pts_v2: Optional[float] = None


@dataclass
class EnhancedComparisonResult:
    """Complete enhanced comparison results"""
    winner: str
    confidence: float  # 0-100, how confident in the result
    # Overall axis-based score (weighted decision score, or the mean of the ACTIVE axes);
    # None when no axis could be compared (never a manufactured 50).
    video1_score: Optional[float]
    video2_score: Optional[float]
    video1_wins: int  # Axes won
    video2_wins: int
    ties: int
    
    # Detailed results
    video1_metadata: VideoMetadata
    video2_metadata: VideoMetadata
    metrics: List[MetricScore]
    per_frame_analysis: List[FramePairAnalysis]
    
    # NEW: Axis-based scoring results
    axis_results: List[AxisResult]  # Per-axis breakdown
    scene_analysis: List[SceneAxisWins]  # Scene-level axis wins

    # Category summaries (legacy, for backward compat)
    category_scores: Dict[str, Dict[str, float]]  # category -> {v1_score, v2_score, winner}
    
    # Analysis info
    frames_compared: int
    elapsed_seconds: float
    analysis_mode: str  # 'full_resolution', 'optimized'
    
    # Recommendations
    summary: str
    detailed_explanation: str
    
    # NEW: Trade-off analysis
    strengths_v1: List[str] = field(default_factory=list)
    strengths_v2: List[str] = field(default_factory=list)
    trade_offs: List[str] = field(default_factory=list)
    
    # NEW: HDR quality warnings
    hdr_warnings: List[str] = field(default_factory=list)
    hdr_analysis_mode: str = "standard"  # 'standard', 'dv_aware', 'fallback_partial', 'mixed_formats'
    
    # NEW: Hierarchical decision engine results
    decision_stage: str = ""  # 'hard_rule', 'weighted_score', 'tie_break'
    decision_reasons: List[str] = field(default_factory=list)  # e.g., ['SOURCE_CLASS', 'REMUX_VS_WEB']
    hard_rule_applied: str = ""  # e.g., 'REMUX > WEB-DL'
    decision_confidence_reason: str = ""  # Why this confidence level
    
    # NEW: Dolby Vision analysis
    dv_comparison: Optional[Dict[str, Any]] = None  # DV metadata comparison results
    # Per-file Dolby Vision facts for the reports: status ('ok' / 'rpu_missing' / 'unknown' /
    # 'not_dv'), full profile label (8.1 / 8.4 / 5 / 7 FEL), level, base layer, RPU stats and
    # quality score, plus the comparison and any warnings. None when neither file is DV.
    dv_report: Optional[Dict[str, Any]] = None
    # HDR / Dolby Vision versus SDR, judged on MEASUREMENTS (not labels): per-file measured peak
    # luminance and verdict ('genuine' / 'fake' / 'sdr'), whether the pictures were compared in a
    # common display domain, and how the dynamic-range question was decided. None for same-curve pairs.
    hdr_assessment: Optional[Dict[str, Any]] = None
    
    # NEW: Equivalence detection
    is_equivalent: bool = False  # True if videos are bit-identical or functionally equivalent
    # 'bit_identical_frames' (equal size + identical video-packet hash) or
    # 'equivalent_dv_implementation' (DV metadata equal AND the pixel measurement tied).
    # 'identical_encoding_parameters' is no longer produced: metadata cannot prove equivalence.
    equivalence_reason: Optional[str] = None
    
    # NEW: Result classification
    classification: str = "tie"  # 'equivalence', 'hard_win', 'soft_preference', 'tie'

    # Plain facts for the screens: how long each picture runs (seconds, from its own frames, never the container) and how
    # bright it is on the matched frames (mean luma 0-255, both on one scale). None where not known.
    picture_facts: Dict[str, Any] = field(default_factory=dict)

    # Precision context
    alignment_confidence: float = 1.0
    alignment_method: str = "unknown"
    sample_adequacy: Dict[str, Any] = field(default_factory=dict)
    confidence_notes: List[str] = field(default_factory=list)
    # Denoise detection: which file (if either) had grain/texture stripped, and which
    # "cleanliness" metric wins that explains away.
    denoise_finding: Dict[str, Any] = field(default_factory=dict)
    # How the two scores were calculated, copied from the objects that produced them (active axes,
    # their mean, the decision engine's weights and contributions). See _build_score_calculation.
    score_calculation: Dict[str, Any] = field(default_factory=dict)
    # What the exported confidence measures (html_report_generator.classify_picture is the definition):
    # 'measured_picture' (the recommended file's measured picture lead), 'rule_against_picture' (0: a rule
    # picked the file the pictures did not favour), or one of the three results with no overall picture
    # lead, all exporting 0: 'picture_same' (every compared axis tied, or the files are equivalent),
    # 'picture_balanced' (each file measured better on some axes, or the evidence was too mixed to call)
    # and 'picture_uncertain' (the frames could not be matched well enough to call a difference).
    confidence_basis: str = "measured_picture"
    confidence_meaning: str = ""
    # The measured picture result on its own: the file the measured pictures favour ('video1' / 'video2'),
    # or 'tie' when they show no overall lead; the winner when the measurements decided, the axis count when
    # a rule or the audio picked the file. Its confidence carries every cap the exported confidence has
    # (calibration, profile 5, low alignment); None without a leader.
    picture_leader: str = "tie"
    picture_leader_confidence: Optional[float] = None
    # The size the detail checks compared both pictures at, only when the two pictures differ in size
    # ({'detail': '1920x804', 'other': 'native', 'note': ...}); None when nothing was enlarged.
    measured_at: Optional[Dict[str, str]] = None
    # The plain warning of a pick that stands on weak frame alignment (the low-alignment cap applied); None otherwise.
    match_warning: Optional[str] = None


# =============================================================================
# METADATA EXTRACTOR
# =============================================================================

class MetadataExtractor:
    """Extract comprehensive video metadata using MediaInfo"""
    
    DOLBY_VISION_FORMAT = 'Dolby Vision'
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or logging.getLogger(__name__)
    
    def _parse_mediainfo_video_track(self, track) -> Dict[str, Any]:
        """Parse a MediaInfo video track into a metadata dict."""
        def _to_int(value, default=0):
            return _leading_number(value, default)

        def _to_float(value, default=0.0):
            return _leading_number(value, default, as_float=True)

        info = {
            'bit_depth': _to_int(track.bit_depth, 8) or 8,
            'codec': track.codec_id or track.format or "Unknown",
            'codec_profile': track.format_profile or "",
            'bitrate_kbps': 0,
            'bitrate_source': 'unknown',
            'stream_size_bytes': _to_int(getattr(track, "stream_size", None), 0),
            'color_primaries': track.color_primaries or "",
            'transfer_characteristics': track.transfer_characteristics or "",
            'width': _to_int(getattr(track, "width", None), 0),
            'height': _to_int(getattr(track, "height", None), 0),
            'fps': _to_float(getattr(track, "frame_rate", None), 0.0),
            'frame_count': _to_int(getattr(track, "frame_count", None), 0),
            'duration_s': _to_float(getattr(track, "duration", None), 0.0) / 1000.0,
            # MediaInfo: "Maximum Content Light Level: 1000 cd/m2" (HDR10 static metadata)
            'max_cll_nits': _to_float(getattr(track, "maximum_content_light_level", None), 0.0),
        }
        from videosuite.facts import frame_rate_facts, frame_rate_from_track
        info.update(frame_rate_facts(frame_rate_from_track(track), avg_fps=info['fps']))
        if _to_int(track.bit_rate) > 0:
            info['bitrate_kbps'] = _to_int(track.bit_rate) // 1000
            info['bitrate_source'] = 'mediainfo_track'
        elif _to_int(track.nominal_bit_rate) > 0:
            info['bitrate_kbps'] = _to_int(track.nominal_bit_rate) // 1000
            info['bitrate_source'] = 'mediainfo_nominal'
        elif info['stream_size_bytes'] > 0 and info['duration_s'] > 0:
            info['bitrate_kbps'] = int((info['stream_size_bytes'] * 8) / info['duration_s'] / 1000)
            info['bitrate_source'] = 'stream_size_duration'
        info['hdr_format'], info['color_space'] = self._detect_hdr_format(
            track, info['color_primaries'], info['transfer_characteristics']
        )
        return info

    def _extract_ffprobe_bitrate_kbps(self, video_path: Path) -> Tuple[int, str]:
        """The video stream's own bitrate from ffprobe; (0, 'unknown') when the stream states none (never the file's rate)."""
        import subprocess
        import json

        ffprobe = find_ffprobe()
        if not ffprobe:
            return 0, 'unknown'

        cmd = [
            ffprobe, '-v', 'error',
            '-select_streams', 'v:0',
            '-show_entries', 'stream=bit_rate,tags=BPS:format=bit_rate',
            '-of', 'json',
            str(video_path)
        ]
        try:
            result = run_bounded(
                cmd,
                capture_output=True,
                text=True,
                timeout=25,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
            )
            if result.returncode != 0:
                return 0, 'unknown'
            payload = json.loads(result.stdout or '{}')
            streams = payload.get('streams') or []
            if streams:
                stream = streams[0] or {}
                stream_br = stream.get('bit_rate')
                if stream_br:
                    return int(float(stream_br) / 1000), 'ffprobe_stream'
                tags = stream.get('tags') or {}
                bps_tag = tags.get('BPS') or tags.get('BPS-eng')
                if bps_tag:
                    return int(float(bps_tag) / 1000), 'ffprobe_stream_tag'
        except Exception:
            pass
        return 0, 'unknown'

    def _container_minus_audio_kbps(self, video_path: Path) -> Tuple[int, str]:
        """The video rate of a file that states none: file total minus audio when every audio rate is known, else unknown.

        The same rule and the same function as the facts record (videosuite.facts.video_rate_from_total).
        """
        try:
            from remux_planner import probe_file
            from videosuite.facts import video_rate_from_total
            probe = probe_file(str(video_path)) or {}
            size, duration = probe.get('size'), probe.get('duration')
            overall = round(size * 8 / duration / 1000) if size and duration and duration > 0 else None
            kbps, source = video_rate_from_total(overall, probe.get('audio'))
            return int(kbps or 0), source
        except Exception as exc:
            self.logger.debug(f"video bitrate could not be derived: {exc}")
            return 0, 'unknown'

    def extract(self, video_path: Path,
               preferred_audio_languages: Optional[List[str]] = None) -> VideoMetadata:
        """
        Extract all relevant metadata from video file.

        preferred_audio_languages: language codes to prefer for the reported audio
        track, best first (default ['eng']). Without this, the track picked was
        whichever came first in MediaInfo's list - on a release with foreign dubs
        ahead of the English track (observed: Russian dubs at indices 1-6, English at
        index 10), that reported a Russian 384kbps track as "the" audio, including into
        the metadata-based audio tiebreak, which then compared the wrong language
        entirely. The container's own 'default' flag doesn't reliably help either: on
        that release it was ALSO set on the Russian track, not the English one.
        """
        t0 = time.time()
        video_path = Path(video_path)
        preferred_audio_languages = preferred_audio_languages or ['eng']
        
        # Basic info from OpenCV (suppress FFmpeg warnings about DV metadata)
        width = 0
        height = 0
        fps = 0.0
        frame_count = 0
        duration = 0.0
        with suppress_stderr():
            cap = cv2.VideoCapture(str(video_path))
        try:
            if cap.isOpened():
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                duration = frame_count / fps if fps > 0 else 0.0
            else:
                self.logger.warning(f"OpenCV failed to open video for metadata: {video_path}")
        finally:
            cap.release()
        
        t1 = time.time()
        resolution_label = self._get_resolution_label(width, height)
        
        # Default values
        bit_depth = 8
        hdr_format = "SDR"
        color_space = "BT.709"
        color_primaries = ""
        transfer_characteristics = ""
        max_cll_nits = 0.0
        fps_mode, fps_min, fps_max = None, None, None
        codec = "Unknown"
        codec_profile = ""
        bitrate_kbps = 0
        bitrate_source = "unknown"
        audio_codec = ""
        audio_channels = 0
        audio_bitrate_kbps = 0
        audio_language = ""

        def _audio_rank(track) -> int:
            """
            Lower is more preferred: language match beats default-flag beats order.

            pymediainfo's `language` is the bare ISO 639-1 code ('en'), so comparing it
            directly against a 3-letter preference like 'eng' never matches, and a
            prefix check doesn't generalise (e.g. Japanese 'ja' vs 'jpn', German 'de'
            vs 'deu' share no prefix). `other_language` carries every representation
            MediaInfo has (name, 2-letter, 3-letter), so match against that set instead.
            """
            variants = {str(v).lower() for v in (getattr(track, "other_language", None) or [])}
            lang = getattr(track, "language", None)
            if lang:
                variants.add(str(lang).lower())
            for i, want in enumerate(preferred_audio_languages):
                if want.lower() in variants:
                    return i
            is_default = str(getattr(track, "default", "") or "").lower() in ("yes", "true", "1")
            return len(preferred_audio_languages) + (0 if is_default else 1)

        # Try to get detailed info from MediaInfo
        if MEDIAINFO_AVAILABLE:
            try:
                media_info = MediaInfo.parse(str(video_path))
                audio_tracks = []

                first_video_seen = False
                for track in media_info.tracks:
                    if track.track_type == 'Video':
                        # The frames we analyse come from the FIRST video stream (OpenCV /
                        # ffmpeg 0:v:0). With several video tracks the old loop let the
                        # LAST one overwrite codec/bit depth/HDR/bitrate, so the metadata
                        # described a stream that was never decoded.
                        if first_video_seen:
                            continue
                        first_video_seen = True
                        vi = self._parse_mediainfo_video_track(track)
                        bit_depth = vi['bit_depth']
                        codec = vi['codec']
                        codec_profile = vi['codec_profile']
                        bitrate_kbps = vi['bitrate_kbps']
                        bitrate_source = vi.get('bitrate_source', bitrate_source)
                        color_primaries = vi['color_primaries']
                        transfer_characteristics = vi['transfer_characteristics']
                        max_cll_nits = vi.get('max_cll_nits', 0.0)
                        fps_mode, fps_min, fps_max = vi.get('fps_mode'), vi.get('fps_min'), vi.get('fps_max')
                        hdr_format = vi['hdr_format']
                        color_space = vi['color_space']
                        if width <= 0 and vi['width'] > 0:
                            width = vi['width']
                        if height <= 0 and vi['height'] > 0:
                            height = vi['height']
                        if fps <= 0 and vi['fps'] > 0:
                            fps = vi['fps']
                        if frame_count <= 0 and vi['frame_count'] > 0:
                            frame_count = vi['frame_count']
                        if duration <= 0 and vi['duration_s'] > 0:
                            duration = vi['duration_s']
                    elif track.track_type == 'Audio':
                        audio_tracks.append(track)

                if audio_tracks:
                    # Stable sort: ties (e.g. no language tags at all) keep original
                    # order, so a single-track file behaves exactly as before.
                    best = min(audio_tracks, key=_audio_rank)
                    audio_codec = best.format or ""
                    audio_channels = _leading_number(best.channel_s, 0)
                    audio_language = str(getattr(best, "language", "") or "")
                    if _leading_number(getattr(best, "bit_rate", None), 0) > 0:
                        audio_bitrate_kbps = _leading_number(best.bit_rate, 0) // 1000
                    elif _leading_number(getattr(best, "nominal_bit_rate", None), 0) > 0:
                        audio_bitrate_kbps = _leading_number(best.nominal_bit_rate, 0) // 1000

            except Exception as e:
                self.logger.warning(f"MediaInfo parsing failed: {e}")
        else:
            bit_depth = get_video_bit_depth(str(video_path))
        
        t2 = time.time()
        if fps > 0 and frame_count <= 0 and duration > 0:
            frame_count = int(duration * fps)
        elif duration <= 0 and fps > 0 and frame_count > 0:
            duration = frame_count / fps

        # ffprobe's explicit video-stream bitrate is preferred. Without any stream rate the video rate is the
        # file total minus the audio, or unknown (0); it is never the whole file's rate.
        ffprobe_bitrate_kbps, ffprobe_source = self._extract_ffprobe_bitrate_kbps(video_path)
        if ffprobe_bitrate_kbps > 0 and ffprobe_source in ('ffprobe_stream', 'ffprobe_stream_tag'):
            bitrate_kbps, bitrate_source = ffprobe_bitrate_kbps, ffprobe_source
        elif bitrate_kbps <= 0:
            bitrate_kbps, bitrate_source = self._container_minus_audio_kbps(video_path)
        from videosuite.facts import rate_fits_file
        if duration > 0 and not rate_fits_file(bitrate_kbps, os.path.getsize(video_path) * 8 / duration / 1000):
            self.logger.info(f"the stated video bitrate ({bitrate_kbps} kbps) is above the whole file's: wrong label, not used")
            bitrate_kbps, bitrate_source = self._container_minus_audio_kbps(video_path)

        # Detect codec family
        codec_family = self._detect_codec_family(codec, codec_profile)
        
        # Calculate perceptual hash (optimized: downscaled frames, fewer samples)
        perceptual_hash = self._calculate_perceptual_hash(video_path, frame_count)
        
        t3 = time.time()
        self.logger.info(f"⏱️ Metadata timing for {video_path.name}: OpenCV={t1-t0:.2f}s, MediaInfo={t2-t1:.2f}s, Hash={t3-t2:.2f}s")
        
        return VideoMetadata(
            path=video_path,
            filename=video_path.name,
            file_size_bytes=video_path.stat().st_size,
            duration_seconds=duration,
            frame_count=frame_count,
            fps=fps,
            width=width,
            height=height,
            resolution_label=resolution_label,
            bit_depth=bit_depth,
            hdr_format=hdr_format,
            color_space=color_space,
            color_primaries=color_primaries,
            transfer_characteristics=transfer_characteristics,
            codec=codec,
            codec_profile=codec_profile,
            codec_family=codec_family,
            bitrate_kbps=bitrate_kbps,
            audio_codec=audio_codec,
            audio_channels=audio_channels,
            audio_bitrate_kbps=audio_bitrate_kbps,
            bitrate_source=bitrate_source,
            perceptual_hash=perceptual_hash,
            audio_language=audio_language,
            max_cll_nits=max_cll_nits,
            fps_mode=fps_mode, fps_min=fps_min, fps_max=fps_max,
        )
    
    def _get_resolution_label(self, width: int, height: int) -> str:
        """Get human-readable resolution label.

        Widescreen / scope releases are cropped to their picture: a 2160p scope encode is
        3840x1600 (or 3832x1600 after an encoder crop), not 3840x2160. Tiers therefore use
        the width with a small crop tolerance (3840 wide = 4K, 2560 = QHD, 1920 = FHD,
        1280 = HD) as well as the height, whichever says "bigger".
        """
        if height >= 2160 or width >= 3700:
            return "4K UHD"
        elif height >= 1440 or width >= 2500:
            return "1440p QHD"
        elif height >= 1080 or width >= 1860:
            return "1080p FHD"
        elif height >= 720 or width >= 1240:
            return "720p HD"
        elif height >= 480:
            return "480p SD"
        else:
            return "Low-res"
    
    @staticmethod
    def _detect_hdr_from_transfer(transfer_characteristics: str) -> Optional[str]:
        """Detect HDR format from transfer characteristics."""
        transfer_lower = transfer_characteristics.lower()
        if 'pq' in transfer_lower or 'smpte st 2084' in transfer_lower or 'smpte2084' in transfer_lower:
            return "HDR10"
        if 'hlg' in transfer_lower or 'arib std-b67' in transfer_lower:
            return "HLG"
        return None

    def _detect_hdr_format(
        self,
        track,
        color_primaries: str,
        transfer_characteristics: str
    ) -> Tuple[str, str]:
        """Detect HDR format from track metadata"""
        hdr_format = "SDR"
        COLOR_SPACE_BT2020 = "BT.2020"
        color_space = "BT.709"
        
        # Check for Dolby Vision
        hdr_format_str = getattr(track, 'hdr_format', '') or ""
        # MediaInfo reports HDR10+ as "SMPTE ST 2094 App 4" in hdr_format and puts the
        # "HDR10+" name in hdr_format_commercial / hdr_format_compatibility; searching only
        # hdr_format meant HDR10+ was never recognised (the HDR10+ rule could not fire and
        # reports said "HDR10"). Look at every field that can carry it.
        hdr_fields_lower = " | ".join(
            str(getattr(track, attr, '') or "")
            for attr in ('hdr_format', 'hdr_format_commercial', 'hdr_format_compatibility')
        ).lower()
        has_hdr10_plus = ('hdr10+' in hdr_fields_lower or 'hdr10 plus' in hdr_fields_lower
                          or 'st 2094' in hdr_fields_lower)
        if 'dolby vision' in hdr_format_str.lower():
            hdr_format = self.DOLBY_VISION_FORMAT
            color_space = COLOR_SPACE_BT2020
            # Log DV detection once (not per-file to avoid spam)
            if not hasattr(self, '_dv_warning_shown'):
                self.logger.info("ℹ️  Dolby Vision detected - RPU metadata is extracted and analysed separately; "
                                 "pixel metrics use the decoded base layer")
                self._dv_warning_shown = True
        elif has_hdr10_plus:
            hdr_format = "HDR10+"
            color_space = COLOR_SPACE_BT2020
        elif 'hdr10' in hdr_format_str.lower():
            hdr_format = "HDR10"
            color_space = COLOR_SPACE_BT2020
        elif 'hlg' in hdr_format_str.lower():
            hdr_format = "HLG"
            color_space = COLOR_SPACE_BT2020
        
        # Check transfer characteristics if HDR not detected yet
        if hdr_format == "SDR":
            detected = self._detect_hdr_from_transfer(transfer_characteristics)
            if detected:
                hdr_format = detected
                color_space = COLOR_SPACE_BT2020
        
        # Check color primaries for BT.2020
        if 'bt.2020' in color_primaries.lower() or 'rec.2020' in color_primaries.lower():
            color_space = COLOR_SPACE_BT2020
            if hdr_format == "SDR":
                hdr_format = "WCG"  # Wide Color Gamut but not HDR
        
        return hdr_format, color_space
    
    def _detect_codec_family(self, codec: str, _codec_profile: str) -> str:
        """Detect codec family from codec identifier"""
        codec_lower = codec.lower()
        
        # AV1
        if 'av1' in codec_lower or 'av01' in codec_lower:
            return "AV1"
        
        # HEVC / H.265
        if any(x in codec_lower for x in ['hevc', 'h265', 'h.265', 'hvc1', 'hev1']):
            return "H.265/HEVC"
        
        # AVC / H.264
        if any(x in codec_lower for x in ['avc', 'h264', 'h.264', 'x264']):
            return "H.264/AVC"
        
        # VP9
        if 'vp9' in codec_lower or 'vp09' in codec_lower:
            return "VP9"
        
        # VP8
        if 'vp8' in codec_lower:
            return "VP8"
        
        # MPEG-2
        if 'mpeg-2' in codec_lower or 'mpeg2' in codec_lower:
            return "MPEG-2"
        
        # ProRes
        if 'prores' in codec_lower:
            return "Apple ProRes"
        
        # DNxHD/DNxHR
        if 'dnx' in codec_lower:
            return "Avid DNx"
        
        return "Unknown"
    
    # Seconds allowed for one hash-frame extraction. The old 2 s limit killed ffmpeg on
    # any 4K HEVC / network-share file before the first frame was produced.
    HASH_FRAME_TIMEOUT_SECONDS = 30.0

    @staticmethod
    def _extract_single_hash_frame(ffmpeg: str, video_path: Path, ts: float,
                                    output_path: str, logger) -> Optional[str]:
        """
        Extract a single frame at timestamp and compute its perceptual hash (16 hex chars).

        The hash is for CONTENT VERIFICATION only ("is this the same title and cut?").
        It must never be used to declare two files identical or equivalent: any two
        encodes of the same film hash (nearly) the same.
        """
        import subprocess
        cmd = [
            ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin',
            '-ss', f"{ts:.3f}", '-i', str(video_path),
            '-map', '0:v:0', '-an', '-sn', '-frames:v', '1',
            '-vf', 'scale=640:-2', '-q:v', '2', '-y', output_path
        ]
        try:
            # capture_output=True together with stderr= raises ValueError("stderr and
            # capture_output may not be used together"), which the broad except below
            # swallowed - so this function returned None on every call and the hash
            # was always empty.
            run_bounded(
                cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
                timeout=MetadataExtractor.HASH_FRAME_TIMEOUT_SECONDS,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
            )
            if os.path.exists(output_path) and os.path.getsize(output_path) > 0 and imagehash is not None:
                # `with` releases the file handle; on Windows an open image keeps the
                # temp directory from being deleted.
                # black bars (a letterboxed remux against a cropped encode) must not decide whether two files
                # "look like" the same film: hash the picture area, squeezed to 256x256 as before
                frame = cv2.imread(output_path, cv2.IMREAD_COLOR)
                if frame is None:
                    return None
                frame = cv2.resize(letterbox.strip_black_borders(frame), (256, 256), interpolation=cv2.INTER_AREA)
                return str(imagehash.phash(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), hash_size=8))
        except subprocess.TimeoutExpired:
            logger.debug(f"FFmpeg timeout for hash frame at {ts:.1f}s")
        except Exception as e:
            logger.debug(f"FFmpeg hash frame failed at {ts:.1f}s: {e}")
        return None

    @staticmethod
    def _hash_picture_area(image_path: str, area) -> Optional[str]:
        """The same hash of a frame already written by _extract_single_hash_frame, cut at the bars of the whole film."""
        frame = cv2.imread(image_path, cv2.IMREAD_COLOR) if os.path.exists(image_path) and imagehash is not None else None
        if frame is None:
            return None
        frame = cv2.resize(letterbox.crop_to_rect(frame, area), (256, 256), interpolation=cv2.INTER_AREA)
        return str(imagehash.phash(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), hash_size=8))

    @staticmethod
    def perceptual_hash_distance(hash1: str, hash2: str) -> Optional[float]:
        """
        Mean Hamming distance (in bits, 0..64) between two '|'-joined per-frame pHash
        strings, over the positions both files managed to hash. None if nothing is
        comparable.
        """
        parts1 = (hash1 or "").split("|")
        parts2 = (hash2 or "").split("|")
        distances = []
        for a, b in zip(parts1, parts2):
            if not a or not b or a == "-" or b == "-":
                continue
            try:
                distances.append(bin(int(a, 16) ^ int(b, 16)).count("1"))
            except ValueError:
                continue
        if not distances:
            return None
        return float(sum(distances)) / len(distances)

    @staticmethod
    def _find_ffmpeg() -> Optional[str]:
        """Locate FFmpeg binary on the system."""
        return find_ffmpeg(prefer_cuda=True, prefer_libvmaf=False)

    def _calculate_perceptual_hash(self, video_path: Path, frame_count: int) -> str:
        """Calculate perceptual hash from multiple sample frames for content verification"""
        if not IMAGEHASH_AVAILABLE or frame_count < 10:
            return ""
        
        import tempfile
        
        ffmpeg = self._find_ffmpeg()
        if not ffmpeg:
            self.logger.debug("FFmpeg not found, skipping perceptual hash")
            return ""
            
        try:
            with suppress_stderr():
                cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                cap.release()
                return ""
            fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
            duration = frame_count / fps if fps > 0 else 0
            cap.release()
            
            if duration <= 0:
                return ""
            
            timestamps = [duration * 0.1, duration * 0.5, duration * 0.9]
            
            with tempfile.TemporaryDirectory() as temp_dir:
                # The three seeks are independent and ffmpeg start-up dominates each of
                # them (~1.4 s apiece with the shared CUDA build), so run them together.
                with ThreadPoolExecutor(max_workers=len(timestamps)) as pool:
                    futures = [
                        pool.submit(self._extract_single_hash_frame, ffmpeg, video_path, ts,
                                    os.path.join(temp_dir, f"hash_frame_{i}.jpg"), self.logger)
                        for i, ts in enumerate(timestamps)
                    ]
                    # keep positions aligned: a failed frame becomes "-"
                    hashes = [(f.result() or "-") for f in futures]
            
            if any(h != "-" for h in hashes):
                # Keep the per-frame hashes (not an md5 of them): content verification
                # needs a Hamming distance, and a digest only supports exact equality.
                return "|".join(hashes)
            return ""
            
        except Exception as e:
            self.logger.warning(f"Perceptual hash calculation failed: {e}")
            return ""


# =============================================================================
# ENHANCED COMPARATOR
# =============================================================================

class EnhancedVideoComparator:
    """
    Industry-grade video quality comparator.
    
    Features:
    - Full resolution analysis (no downscaling for critical metrics)
    - Scene-aware smart sampling with content fingerprinting
    - All integrated analyzers (NR-IQA, HDR, grain, halo, motion, color, neural)
    - Metadata-aware comparison
    - Industry-standard weighted scoring
    - Neural IQA tiebreaker for close scores
    """
    
    # String constants
    DOLBY_VISION_FORMAT = 'Dolby Vision'
    FFMPEG_VIDEO_STREAM = '0:v:0'

    # Metric weights for final scoring (sum = 1.0 per category, categories weighted separately)
    METRIC_WEIGHTS = {
        # Sharpness/Detail metrics (28% of total)
        'sharpness': {'weight': 0.08, 'higher_better': True, 'category': 'detail'},
        'acutance': {'weight': 0.03, 'higher_better': True, 'category': 'detail'},
        'edge_preservation': {'weight': 0.06, 'higher_better': True, 'category': 'detail'},
        'detail_variance': {'weight': 0.04, 'higher_better': True, 'category': 'detail'},
        'halo_score': {'weight': 0.04, 'higher_better': False, 'category': 'detail'},  # Over-sharpening
        'ssim': {'weight': 0.03, 'higher_better': True, 'category': 'detail'},  # Structural similarity
        'ms_ssim': {'weight': 0.03, 'higher_better': True, 'category': 'detail'},  # Multi-scale SSIM
        
        # Noise/Artifact metrics (24% of total)
        'noise_level': {'weight': 0.05, 'higher_better': False, 'category': 'noise'},
        'chroma_noise': {'weight': 0.04, 'higher_better': False, 'category': 'noise'},
        'blocking': {'weight': 0.04, 'higher_better': False, 'category': 'noise'},
        'banding': {'weight': 0.04, 'higher_better': False, 'category': 'noise'},
        'grain_quality': {'weight': 0.04, 'higher_better': True, 'category': 'noise'},  # Film grain preserved
        # Counterweight to the cleanliness metrics above. Without it, a denoised encode
        # wins noise_level/blocking/compression_noise/piqe/brisque purely for having
        # thrown detail away. 'edge_strength' is intentionally NOT weighted - it exists
        # only as context for denoise detection.
        'texture_retention': {'weight': 0.06, 'higher_better': True, 'category': 'noise'},
        'compression_noise': {'weight': 0.03, 'higher_better': False, 'category': 'noise'},  # Compression artifacts
        
        # NR-IQA metrics (20% of total) - includes Neural IQA
        'piqe': {'weight': 0.08, 'higher_better': False, 'category': 'nriqa'},
        'brisque': {'weight': 0.06, 'higher_better': False, 'category': 'nriqa'},
        'neural_iqa': {'weight': 0.06, 'higher_better': True, 'category': 'nriqa'},  # NIMA aesthetic score
        
        # HDR/Color metrics (18% of total) - with detailed subscores
        'dynamic_range': {'weight': 0.03, 'higher_better': True, 'category': 'hdr'},
        'shadow_detail': {'weight': 0.02, 'higher_better': True, 'category': 'hdr'},
        'highlight_detail': {'weight': 0.02, 'higher_better': True, 'category': 'hdr'},
        'hdr_implementation': {'weight': 0.03, 'higher_better': True, 'category': 'hdr'},
        'hdr_shadow_score': {'weight': 0.02, 'higher_better': True, 'category': 'hdr'},  # HDR shadow quality
        'hdr_midtone_score': {'weight': 0.02, 'higher_better': True, 'category': 'hdr'},  # HDR midtone quality
        'hdr_highlight_score': {'weight': 0.02, 'higher_better': True, 'category': 'hdr'},  # HDR highlight quality
        'color_accuracy': {'weight': 0.02, 'higher_better': True, 'category': 'hdr'},  # Delta-E based similarity
        
        # Motion metrics (10% of total)
        'motion_integrity': {'weight': 0.05, 'higher_better': True, 'category': 'motion'},
        'temporal_consistency': {'weight': 0.03, 'higher_better': True, 'category': 'motion'},
        'frame_blending': {'weight': 0.02, 'higher_better': False, 'category': 'motion'},
    }
    
    # Metrics that grade an HDR implementation. Against an SDR file the SDR side gets a placeholder
    # value for them, so they are not applicable in HDR-versus-SDR pairs (see _aggregate_metrics).
    HDR_IMPLEMENTATION_METRICS = ('hdr_implementation', 'hdr_shadow_score', 'hdr_midtone_score',
                                  'hdr_highlight_score')

    # Category display names and weights
    CATEGORY_WEIGHTS = {
        'detail': {'name': 'Detail & Sharpness', 'weight': 0.30},
        'noise': {'name': 'Noise & Artifacts', 'weight': 0.25},
        'nriqa': {'name': 'Perceptual Quality (NR-IQA)', 'weight': 0.20},
        'hdr': {'name': 'HDR & Color', 'weight': 0.15},
        'motion': {'name': 'Motion Quality', 'weight': 0.10},
    }

    METADATA_RULE_FAMILIES = {
        "SOURCE_CLASS",
        "DYNAMIC_RANGE",
        "CONTAINER",
        "HYBRID",
        "BIT_DEPTH",
        "DV_QUALITY",
    }
    MIN_RULE_NET_ADVANTAGE = 2
    MIN_RULE_DECISIVE_AXES = 2
    MIN_RULE_DECISIVE_MARGIN = 5.0
    LOW_ALIGNMENT_CONFIDENCE_CAP = 55.0
    VERY_LOW_ALIGNMENT_CONFIDENCE_CAP = 50.0
    AUDIO_TIEBREAK_CODEC_TIERS = (
        ("atmos", 6),
        ("truehd", 5),
        ("dts:x", 5),
        ("dts-hd", 4),
        ("dts-ma", 4),
        ("dts", 3),
        ("e-ac-3", 2),
        ("eac3", 2),
        ("dd+", 2),
        ("ac-3", 1),
        ("ac3", 1),
        ("aac", 0),
    )
    
    def __init__(
        self,
        video1_path: str,
        video2_path: str,
        num_samples: int = 30,
        use_full_resolution: bool = True,
        use_streaming: bool = False,
        precision_mode: bool = False,
        random_seed: Optional[int] = None,
        min_alignment_confidence: float = 0.75,
        require_alignment_for_hard_rules: bool = True,
        confidence_calibration: bool = True,
        precision_bias_strength: float = 0.6,
        samples_per_hour: int = 25,
        enable_video_alignment: bool = True,
        auto_adjust_samples: bool = True,
        min_sample_adequacy: float = 0.8,
        min_samples: int = 15,
        max_samples: int = 100,
        enable_gpu: bool = True,
        enable_audio_tiebreaker: bool = True,
        audio_tiebreak_min_gap: float = 12.0,
        disable_dv_analysis: bool = False,
        ffmpeg_input1: Optional[str] = None,
        ffmpeg_input2: Optional[str] = None,
        progress_callback: Optional[Callable[[float, str], None]] = None,
        logger: Optional[logging.Logger] = None,
        skip_start_seconds: Optional[float] = None,
        skip_end_seconds: Optional[float] = None,
        cancel_event: Optional[threading.Event] = None,
    ):
        """
        Initialize enhanced comparator.

        Args:
            skip_start_seconds / skip_end_seconds: intro/credits margins to skip when
                sampling (None = sampler defaults). Previously the CLI's --skip-intro /
                --skip-credits never reached this class.
            cancel_event: when set, the comparison aborts with ComparisonCancelled at the
                next progress checkpoint instead of running to completion.
            video1_path: Path to first video
            video2_path: Path to second video
            num_samples: Number of frame pairs to compare (default 30)
            use_full_resolution: If True, analyze at native resolution (recommended)
            use_streaming: If True, use streaming frame processing (memory-efficient)
            disable_dv_analysis: If True, skip Dolby Vision RPU analysis
            ffmpeg_input1: Optional override input for FFmpeg (e.g., HTTP range URL) for video1
            ffmpeg_input2: Optional override input for FFmpeg (e.g., HTTP range URL) for video2
            progress_callback: Optional callback(percent, message)
            logger: Optional logger
        """
        self.video1_path = Path(video1_path)
        self.video2_path = Path(video2_path)
        self.num_samples = num_samples
        self.use_full_resolution = use_full_resolution
        self.use_streaming = use_streaming
        self.precision_mode = precision_mode
        self.random_seed = random_seed
        self.min_alignment_confidence = min_alignment_confidence
        self.require_alignment_for_hard_rules = require_alignment_for_hard_rules
        self.confidence_calibration = confidence_calibration
        self.precision_bias_strength = precision_bias_strength
        self.samples_per_hour = samples_per_hour
        self.enable_video_alignment = enable_video_alignment
        self.auto_adjust_samples = auto_adjust_samples
        self.min_sample_adequacy = min_sample_adequacy
        self.min_samples = min_samples
        self.max_samples = max_samples
        self.enable_gpu = bool(enable_gpu)
        self.enable_audio_tiebreaker = bool(enable_audio_tiebreaker)
        self.audio_tiebreak_min_gap = max(0.0, float(audio_tiebreak_min_gap))
        self.disable_dv_analysis = disable_dv_analysis
        self.ffmpeg_input1 = ffmpeg_input1
        self.ffmpeg_input2 = ffmpeg_input2
        self.progress_callback = progress_callback
        self.cancel_event = cancel_event
        self.logger = logger or logging.getLogger(__name__)
        self._hdr_analysis_mode_note = ""

        # Initialize all analyzers
        self.metadata_extractor = MetadataExtractor(self.logger)
        sampling_kwargs: Dict[str, Any] = {}
        # The sampler honours these margins for every clip length (an explicit 0 means 0),
        # falling back to a central window only when they would consume the whole clip.
        if skip_start_seconds is not None:
            sampling_kwargs['skip_start_seconds'] = max(0.0, float(skip_start_seconds))
        if skip_end_seconds is not None:
            sampling_kwargs['skip_end_seconds'] = max(0.0, float(skip_end_seconds))
        self.smart_sampler = SmartSampler(
            config=SmartSamplingConfig(
                very_dark_samples=4,
                dark_samples=4,
                bright_samples=4,
                very_bright_samples=4,
                midtone_samples=5,
                high_motion_samples=3,
                high_detail_samples=3,
                skin_tone_samples=2,
                gradient_samples=3,
                enable_alignment=self.enable_video_alignment,
                **sampling_kwargs,
            ),
            logger=self.logger
        )
        self.smart_sampler.cancelled = lambda: self.cancel_event is not None and self.cancel_event.is_set()
        self.nriqa = NRIQAMetrics(logger=self.logger)
        self.hdr_analyzer = HDRImplementationAnalyzer(logger=self.logger)
        self.grain_analyzer = GrainAnalyzer(logger=self.logger)
        self.halo_detector = HaloDetector()  # Uses its own logger
        self.motion_analyzer = MotionIntegrityAnalyzer(logger=self.logger)
        self.color_analyzer = ColorAnalyzer(logger=self.logger)
        self.neural_iqa = NeuralIQA(device='cuda' if GPU_AVAILABLE else 'cpu', logger=self.logger)
        
        # Initialize texture analyzer (Fix C)
        if TEXTURE_ANALYZER_AVAILABLE:
            self.texture_analyzer = TextureAnalyzer(logger=self.logger)
            self.logger.info("📐 Texture Preservation analyzer enabled")
        else:
            self.texture_analyzer = None
        
        # GPU status
        self.use_gpu = bool(self.enable_gpu and GPU_AVAILABLE)
        if self.use_gpu:
            self.logger.info("🚀 GPU acceleration enabled (CuPy)")
        elif GPU_AVAILABLE and not self.enable_gpu:
            self.logger.info("GPU available but disabled by configuration")

        # Deterministic behavior (precision-first)
        if self.precision_mode:
            seed = 1337 if self.random_seed is None else int(self.random_seed)
            try:
                import random as _random
                _random.seed(seed)
                np.random.seed(seed)
                self.logger.info(f"🎯 Precision mode: deterministic seed set to {seed}")
            except Exception:
                self.logger.warning("⚠️ Failed to set deterministic seed")
    
    def _check_cancelled(self) -> None:
        """Raise ComparisonCancelled if the caller asked us to stop."""
        cancel_event = getattr(self, 'cancel_event', None)
        if cancel_event is not None and cancel_event.is_set():
            raise ComparisonCancelled("comparison cancelled by user")

    def _update_progress(self, percent: float, message: str):
        """Update progress if callback is set (also the cancellation checkpoint)"""
        self._check_cancelled()
        if self.progress_callback:
            self.progress_callback(percent, message)
        self.logger.info(f"[{percent:.0f}%] {message}")
    
    def _detect_episodic_content(self, filename1: str, filename2: str) -> bool:
        """
        Detect if content is episodic (TV series, web series) based on filenames.
        
        Episodic content gets softer motion penalty (k=25 instead of k=20) - Fix B.
        
        Common patterns:
        - S01E01, S1E1, 1x01
        - Season 1, Episode 1
        - E01, Ep01, Ep.01
        """
        import re
        
        patterns = [
            r'[Ss]\d{1,2}[Ee]\d{1,2}',      # S01E01, S1E1
            r'\d{1,2}[xX]\d{2}',             # 1x01, 01x01
            r'[Ee]p?\.?\s?\d{1,3}',          # E01, Ep01, Ep.01, Episode 1
            r'[Ss]eason\s?\d',               # Season 1
            r'[Ee]pisode\s?\d',              # Episode 1
            r'Part\s?\d',                    # Part 1
            r'Chapter\s?\d',                 # Chapter 1
            r'OVA|OAD|Special|SP\d',         # Anime specials
        ]
        
        for filename in [filename1, filename2]:
            for pattern in patterns:
                if re.search(pattern, filename, re.IGNORECASE):
                    return True
        
        return False
    
    # Perceptual-hash distance (mean bits of 64) above which two files are flagged as
    # probably not the same title/cut. Re-encodes of one picture land within ~0-10 bits
    # (pHash is built from low-frequency DCT terms, so it survives compression, grain,
    # sharpening and mild tone-mapping); unrelated pictures sit around 32.
    CONTENT_MISMATCH_HASH_BITS = 20.0

    def _check_initial_equivalence(self, metadata1, metadata2) -> tuple:
        """
        Decide whether the two files are provably the SAME video stream.

        The only thing allowed to short-circuit the measured comparison is a
        bit-identical video stream: equal file size AND an identical hash of the video
        packets. Metadata can never do that. Matching codec / resolution / HDR format /
        bitrate describes the container's label, not the picture: two different
        encoders, or two different CRF/preset settings at one bitrate, can differ a lot
        in quality. Equivalent Dolby Vision RPU metadata is likewise information, not a
        verdict. Neither perceptual hash nor metadata is used here.

        Returns (is_equivalent, reason); reason is "bit_identical_frames" when True.
        """
        if self._video_streams_bit_identical(metadata1, metadata2):
            self.logger.info("✅ Equivalence detected: bit-identical video stream "
                             "(equal size and identical video packet hash)")
            return True, "bit_identical_frames"

        if (metadata1.codec == metadata2.codec
                and metadata1.width == metadata2.width and metadata1.height == metadata2.height
                and metadata1.hdr_format == metadata2.hdr_format
                and metadata1.bitrate_kbps > 0 and metadata2.bitrate_kbps > 0
                and abs(metadata1.bitrate_kbps - metadata2.bitrate_kbps) < 100):
            self.logger.info(
                "ℹ️ Same codec, resolution, HDR format and bitrate (within 100 kbps) - this is NOT "
                "treated as equivalence; quality is decided from the decoded pixels"
            )
        return False, None

    def _video_streams_bit_identical(self, metadata1, metadata2) -> bool:
        """True only if the files have equal size and identical video-stream packet hashes."""
        try:
            if getattr(self, 'ffmpeg_input1', None) or getattr(self, 'ffmpeg_input2', None):
                return False  # remote/overridden inputs: cannot cheaply prove identity
            path1, path2 = Path(metadata1.path), Path(metadata2.path)
            size1, size2 = path1.stat().st_size, path2.stat().st_size
        except Exception:
            return False
        if size1 <= 0 or size1 != size2:
            return False  # sizes differ (or unknown): cannot be the same stream - no hashing
        try:
            if path1.resolve() == path2.resolve():
                return True  # literally the same file
        except Exception:
            pass
        ffmpeg = self._find_ffmpeg()
        if not ffmpeg:
            return False
        # Generous but finite: assume at least ~25 MB/s sustained read.
        timeout_s = float(min(3600.0, max(120.0, size1 / 25e6)))
        digest1 = self._video_stream_hash(ffmpeg, path1, timeout_s)
        if digest1 is None:
            return False
        digest2 = self._video_stream_hash(ffmpeg, path2, timeout_s)
        return digest2 is not None and digest1 == digest2

    @staticmethod
    def _video_stream_hash(ffmpeg: str, path: Path, timeout_s: float) -> Optional[str]:
        """MD5 of the first video stream's packets (no decode), or None on any failure."""
        import subprocess
        cmd = [ffmpeg, '-v', 'error', '-nostdin', '-i', str(path), '-map', '0:v:0',
               '-c', 'copy', '-f', 'streamhash', '-hash', 'md5', '-']
        try:
            proc = run_bounded(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                timeout=timeout_s,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
            )
        except Exception:  # includes TimeoutExpired
            return None
        if proc.returncode != 0:
            return None
        for line in (proc.stdout or b"").decode("utf-8", "replace").splitlines():
            if "MD5=" in line:
                return line.split("MD5=", 1)[1].strip().lower() or None
        return None

    def _verify_same_content(self, metadata1, metadata2) -> Tuple[Optional[bool], Optional[float], str]:
        """
        Perceptual-hash sanity check that both files show the same title and cut.

        Returns (same, distance_bits, note). ``same`` is None when it cannot be told.
        This only ever produces a WARNING; it never declares equivalence or identity.
        """
        distance = MetadataExtractor.perceptual_hash_distance(
            getattr(metadata1, 'perceptual_hash', ''), getattr(metadata2, 'perceptual_hash', ''))
        if distance is None:
            return None, None, ""
        if distance > self.CONTENT_MISMATCH_HASH_BITS:
            return False, distance, (
                f"Content check: the two files look like DIFFERENT content (sampled-frame perceptual "
                f"hashes differ by {distance:.0f}/64 bits on average). Verify these are the same "
                "title and cut before trusting this verdict."
            )
        return True, distance, ""

    def _recheck_content_on_aligned_pairs(self, frame_pairs, metadata1, metadata2) -> Optional[float]:
        """Mean pHash distance (bits) over three spread frame pairs that the ALIGNMENT matched; None if unreadable.

        The first content check hashes each file at the same RELATIVE position (10 %, 50 %, 90 %). Two copies of one
        film that differ in length by seconds (a longer logo, different credits) land on different shots there and
        were reported as "DIFFERENT content" although every aligned frame matched. Only the aligned pairs can tell.
        Each pair is looked at twice, cut at the bars of that frame and at the bars of the whole film, and the closer one
        counts: the dark side of a dark scene looks like a bar.
        """
        ffmpeg = self._find_ffmpeg()
        if not ffmpeg or len(frame_pairs) < 3 or not IMAGEHASH_AVAILABLE:
            return None
        import tempfile
        n = len(frame_pairs)
        picks = [frame_pairs[n // 6], frame_pairs[n // 2], frame_pairs[(5 * n) // 6]]
        fps1 = float(getattr(metadata1, 'fps', 0) or 24.0)
        fps2 = float(getattr(metadata2, 'fps', 0) or 24.0)
        try:
            distances = []
            areas = getattr(self, '_picture_rect', None) or {}
            with tempfile.TemporaryDirectory() as temp_dir:
                for i, (i1, i2) in enumerate(picks):
                    h1, h2 = [], []
                    h1.append(MetadataExtractor._extract_single_hash_frame(
                        ffmpeg, self.video1_path, i1 / fps1, os.path.join(temp_dir, f"a{i}.jpg"), self.logger) or "-")
                    h2.append(MetadataExtractor._extract_single_hash_frame(
                        ffmpeg, self.video2_path, i2 / fps2, os.path.join(temp_dir, f"b{i}.jpg"), self.logger) or "-")
                    h1.append(MetadataExtractor._hash_picture_area(os.path.join(temp_dir, f"a{i}.jpg"), areas.get(1)) or "-")
                    h2.append(MetadataExtractor._hash_picture_area(os.path.join(temp_dir, f"b{i}.jpg"), areas.get(2)) or "-")
                    views = [MetadataExtractor.perceptual_hash_distance(a, b) for a, b in zip(h1, h2)]
                    distances += [min(v for v in views if v is not None)] if any(v is not None for v in views) else []
            return float(sum(distances)) / len(distances) if distances else None
        except Exception:
            self.logger.debug("aligned content re-check failed", exc_info=True)
            return None

    def _analyze_dolby_vision(self, metadata1, metadata2) -> tuple:
        """Run parallel Dolby Vision RPU metadata analysis if both videos are DV."""
        self._dv_report = None
        self._dv_metadata = {1: metadata1, 2: metadata2}
        if self.disable_dv_analysis:
            self.logger.info("   ⚠️ DV analysis skipped (disabled for this run)")
            return None, False
        v1_is_dv = self.DOLBY_VISION_FORMAT in str(metadata1.hdr_format)
        v2_is_dv = self.DOLBY_VISION_FORMAT in str(metadata2.hdr_format)
        # A file that merely CARRIES a Dolby Vision label is not necessarily Dolby Vision, so
        # look inside every file that claims it - also when the other one is plain HDR10,
        # where the label would otherwise earn a hard-rule win unchecked.
        if not ((v1_is_dv or v2_is_dv) and DOLBY_VISION_AVAILABLE):
            return None, False

        self._update_progress(4, "Analyzing Dolby Vision RPU metadata...")
        self.logger.info("🎨 Analyzing Dolby Vision metadata...")
        try:
            dv_analyzer = DolbyVisionAnalyzer(logger=self.logger)
            if not dv_analyzer.is_available():
                self.logger.info("   ⚠️ dovi_tool not found - DV analysis skipped")
                self.logger.info("   💡 Install from: https://github.com/quietvoid/dovi_tool")
                return None, False
            return self._extract_and_compare_dv(dv_analyzer, v1_is_dv, v2_is_dv)
        except Exception as e:
            self.logger.error(f"   ❌ DV analysis error: {e}")
            return None, False

    def _collect_dv_futures(self, future_v1, future_v2, dv_metadata1, dv_metadata2):
        """Collect results from completed DV extraction futures after timeout."""
        for f, is_v1 in [(future_v1, True), (future_v2, False)]:
            if not f.done():
                continue
            try:
                result = f.result(timeout=0)
                if is_v1:
                    dv_metadata1 = result
                else:
                    dv_metadata2 = result
            except Exception:
                pass
        return dv_metadata1, dv_metadata2

    def _evaluate_dv_comparison(self, dv_analyzer, dv_metadata1, dv_metadata2):
        """Compare DV metadata if both extractions succeeded, return (comparison, equiv)."""
        if dv_metadata1 and dv_metadata2:
            dv_comparison = dv_analyzer.compare(dv_metadata1, dv_metadata2)
            self.logger.info(f"   DV Verdict: {dv_comparison['verdict']}")
            self.logger.info(f"   V1: Profile {dv_comparison.get('v1_profile_label', dv_comparison['v1_profile'])}, Quality {dv_comparison['v1_quality']:.1f}/100")
            self.logger.info(f"   V2: Profile {dv_comparison.get('v2_profile_label', dv_comparison['v2_profile'])}, Quality {dv_comparison['v2_quality']:.1f}/100")
            same_profile = (dv_comparison['v1_profile'] == dv_comparison['v2_profile']
                            and dv_comparison.get('v1_profile_label') == dv_comparison.get('v2_profile_label'))
            dv_equiv = (dv_comparison['winner'] == 'tie' and same_profile
                        and abs(dv_comparison['v1_quality'] - dv_comparison['v2_quality']) < 5)
            if dv_equiv:
                self.logger.info("   ✅ DV quality tie: Same profile, same quality")
            return dv_comparison, dv_equiv
        if dv_metadata1 or dv_metadata2:
            missing = "V2" if dv_metadata1 else "V1"
            self.logger.warning(f"   ⚠️ DV metadata extraction failed for {missing} - DV comparison disabled (asymmetric)")
        else:
            self.logger.warning("   ⚠️ DV metadata extraction failed for both videos - DV comparison disabled")
        return None, False

    def _dv_extraction_parallel_ok(self) -> bool:
        """Disable parallelism for large pairs on the same drive for stability."""
        try:
            v1_drive = Path(self.video1_path).drive.lower()
            v2_drive = Path(self.video2_path).drive.lower()
            same_drive = bool(v1_drive) and v1_drive == v2_drive
            size1_gb = self.video1_path.stat().st_size / (1024.0 ** 3)
            size2_gb = self.video2_path.stat().st_size / (1024.0 ** 3)
            if same_drive and max(size1_gb, size2_gb) >= 20.0:
                self.logger.info(
                    "   ℹ️ DV extraction: sequential mode enabled for large same-drive sources "
                    "(avoid I/O contention)"
                )
                return False
        except Exception:
            pass
        return True

    def _extract_and_compare_dv(self, dv_analyzer, want1: bool = True, want2: bool = True) -> tuple:
        """Inspect every file that claims Dolby Vision and compare when both are genuine.

        Each file is inspected independently (no early cancel when its sibling has no RPU),
        because the per-file status - ok / rpu_missing / unknown - is part of the report and
        of the decision. Returns (dv_comparison or None, dv_indicates_equivalence) and leaves
        the per-file facts in ``self._dv_report``.
        """
        self.logger.info("   ✅ dovi_tool found, extracting metadata...")
        extraction_start = time.time()
        cancel_event = threading.Event()
        jobs = []
        if want1:
            jobs.append((1, self.video1_path))
        if want2:
            jobs.append((2, self.video2_path))
        inspections: Dict[int, Any] = {}

        if len(jobs) < 2 or not self._dv_extraction_parallel_ok():
            for idx, path in jobs:
                inspections[idx] = dv_analyzer.inspect(path, cancel_event)
        else:
            with ThreadPoolExecutor(max_workers=2) as executor:
                futures = {executor.submit(dv_analyzer.inspect, path, cancel_event): idx for idx, path in jobs}
                for future in as_completed(futures):
                    idx = futures[future]
                    try:
                        inspections[idx] = future.result()
                    except Exception as e:
                        self.logger.debug(f"DV inspection thread {idx} failed: {e}")
        self.logger.debug(f"DV inspection completed in {time.time() - extraction_start:.1f}s")

        def _metadata_of(idx):
            insp = inspections.get(idx)
            return insp.metadata if insp is not None and insp.status == "ok" else None

        dv_comparison, dv_equiv = (None, False)
        if want1 and want2:
            dv_comparison, dv_equiv = self._evaluate_dv_comparison(dv_analyzer, _metadata_of(1), _metadata_of(2))
        self._dv_report = self._build_dv_report(inspections, dv_comparison)
        return dv_comparison, dv_equiv

    def _build_dv_report(self, inspections: Dict[int, Any], dv_comparison) -> Dict[str, Any]:
        """Per-file Dolby Vision facts for the reports and for the decision.

        ``effective_hdr_format`` is what the file really is: a file whose container claims
        Dolby Vision but which contains no RPU decodes as its HDR10 / HLG / SDR base layer
        and gets no Dolby Vision credit.
        """
        from dolby_vision_analyzer import describe_inspection, DV_STATUS_RPU_MISSING, DV_STATUS_OK
        report: Dict[str, Any] = {'video1': None, 'video2': None, 'comparison': dv_comparison,
                                  'warnings': [], 'notes': []}
        for idx, meta in ((1, self.metadata_cache_get(1)), (2, self.metadata_cache_get(2))):
            insp = inspections.get(idx)
            declared = str(getattr(meta, 'hdr_format', '') or '')
            if insp is None:
                entry = {'status': 'not_dv' if self.DOLBY_VISION_FORMAT not in declared else 'unknown'}
            else:
                entry = describe_inspection(insp)
            entry['declared_hdr_format'] = declared
            if insp is not None and insp.status == DV_STATUS_RPU_MISSING:
                entry['effective_hdr_format'] = insp.base_layer
                report['warnings'].append(
                    f"Video {idx} claims Dolby Vision (profile {entry.get('signaled_profile') or '?'}) but contains "
                    f"no RPU, so it is NOT Dolby Vision: it is treated as {insp.base_layer} and earns no DV credit")
            else:
                entry['effective_hdr_format'] = declared
            report[f'video{idx}'] = entry
        if dv_comparison:
            for w in dv_comparison.get('warnings') or []:
                report['warnings'].append(w)
        return report

    def metadata_cache_get(self, idx: int):
        """The VideoMetadata of video 1 or 2 captured when the comparison started."""
        return getattr(self, '_dv_metadata', {}).get(idx)

    def _decision_metadata(self, metadata1, metadata2):
        """Metadata as the decision engine must see it: a Dolby Vision label without an RPU
        is replaced by the base-layer format the file actually decodes as."""
        report = getattr(self, '_dv_report', None) or {}
        out = []
        for idx, md in ((1, metadata1), (2, metadata2)):
            entry = report.get(f'video{idx}') or {}
            if entry.get('status') == 'rpu_missing' and entry.get('effective_hdr_format'):
                md = copy.copy(md)
                md.hdr_format = entry['effective_hdr_format']
            out.append(md)
        return out[0], out[1]

    def _setup_axis_engine(self, metrics, per_frame_results, metadata1, metadata2,
                            alignment, grain_v1, grain_v2, sample_adequacy: float,
                            hdr_analysis_mode: str = "standard"):
        """Configure and return AxisScoringEngine with all necessary context."""
        aggregated_v1 = {m.name: m.video1_value for m in metrics}
        aggregated_v2 = {m.name: m.video2_value for m in metrics}
        aggregated_v1['bit_depth'] = metadata1.bit_depth
        aggregated_v2['bit_depth'] = metadata2.bit_depth

        frame_metrics_list = [fr.metrics for fr in per_frame_results]
        # Real mean luma, not 'dynamic_range' (which is P99-P1 contrast). Using contrast
        # here made scene classification meaningless: every frame landed in 'midtone'
        # around the ~148 average spread, high-contrast dark scenes were reported as
        # 'very_bright', and no frame could ever be classified 'dark'.
        frame_brightnesses = [
            fr.metrics['mean_luma'][0] if 'mean_luma' in fr.metrics
            else (fr.metrics['dynamic_range'][0] if 'dynamic_range' in fr.metrics else 128.0)
            for fr in per_frame_results
        ]

        is_episodic = self._detect_episodic_content(metadata1.filename, metadata2.filename)
        axis_engine = AxisScoringEngine(
            is_episodic_content=is_episodic,
            precision_mode=self.precision_mode,
            precision_bias_strength=self.precision_bias_strength,
            min_alignment_confidence=self.min_alignment_confidence,
            confidence_calibration=self.confidence_calibration
        )
        axis_engine.set_grain_analysis(grain_v1, grain_v2)
        axis_engine.set_hdr_analysis_mode(hdr_analysis_mode)
        axis_engine.axis_scorer.set_source_pipeline_info(metadata1.filename, metadata2.filename)
        axis_engine.set_alignment_confidence(alignment.confidence)
        axis_engine.set_sample_adequacy(sample_adequacy)

        src_v1 = axis_engine.axis_scorer._source_type_v1
        src_v2 = axis_engine.axis_scorer._source_type_v2
        if src_v1 != 'unknown' or src_v2 != 'unknown':
            self.logger.info(
                f"📦 Source pipeline: V1={src_v1} (trust={axis_engine.axis_scorer._source_trust_v1:.2f}), "
                f"V2={src_v2} (trust={axis_engine.axis_scorer._source_trust_v2:.2f})"
            )
        if is_episodic:
            self.logger.info("📺 Episodic content detected - using softer motion penalty (k=25)")
        if grain_v1.get('classification') == 'film_grain' or grain_v2.get('classification') == 'film_grain':
            self.logger.info("🎬 Film grain detected - reducing noise penalty")

        axis_result = axis_engine.score(
            aggregated_v1, aggregated_v2,
            frame_metrics_list, frame_brightnesses,
            v1_resolution=self._picture_resolution(metadata1, 1),
            v2_resolution=self._picture_resolution(metadata2, 2)
        )
        return axis_result, aggregated_v1, aggregated_v2

    @staticmethod
    def _rule_family(rule: str) -> str:
        if not rule:
            return ""
        return str(rule).split(":", 1)[0].strip().upper()

    def _visual_evidence_summary(self, axis_result, favored: Optional[str] = None) -> Dict[str, float]:
        """Summarize decisive visual evidence strength from axis results.

        With ``favored`` ('video1' / 'video2' - the video a metadata rule wants to win) the
        numbers are measured RELATIVE to that video: ``net_advantage`` is signed (negative
        means the pixels favour the other video) and only axes that favour ``favored`` count
        as supporting evidence. Without it the evidence is direction-blind (legacy callers).
        Direction matters: a metadata rule such as "Dolby Vision beats HDR10" must never be
        upheld because the pixels *strongly disagree* with it - the old absolute value
        counted exactly that as support, so a 184 kbps DV file beat a clean 10 Mbps HDR10
        file.
        """
        active = [r for r in axis_result.axis_results if r.active and r.winner != AxisWinner.TIE]
        decisive = [
            r for r in active
            if r.margin >= self.MIN_RULE_DECISIVE_MARGIN and getattr(r, 'significance', 0.5) >= 0.45
        ]
        wins_v1, wins_v2 = axis_result.axis_wins_v1, axis_result.axis_wins_v2
        if favored in ('video1', 'video2'):
            mine, other = (wins_v1, wins_v2) if favored == 'video1' else (wins_v2, wins_v1)
            net_advantage = float(mine - other)
            opposing = [r for r in decisive if getattr(r.winner, 'value', r.winner) not in (favored, 'tie')]
            decisive = [r for r in decisive if getattr(r.winner, 'value', r.winner) == favored]
        else:
            net_advantage = float(abs(wins_v1 - wins_v2))
            opposing = []
        mean_decisive_margin = float(np.mean([r.margin for r in decisive])) if decisive else 0.0
        return {
            "net_advantage": net_advantage,
            "decisive_axes": float(len(decisive)),
            "opposing_decisive_axes": float(len(opposing)),
            "mean_decisive_margin": mean_decisive_margin,
        }

    def _should_demote_metadata_rule(
        self,
        decision_result,
        axis_result,
        hdr_analysis_mode: str,
        alignment_confidence: float
    ) -> Tuple[bool, str]:
        """Determine if a metadata/policy rule should be demoted to annotation."""
        rule = decision_result.hard_rule_triggered or ""
        family = self._rule_family(rule)
        if family not in self.METADATA_RULE_FAMILIES:
            return False, ""

        winner = getattr(decision_result, 'winner', None)
        favored = winner if winner in ('video1', 'video2') else None
        evidence = self._visual_evidence_summary(axis_result, favored)

        # HDR (measured GENUINE) versus SDR, both pictures measured in one display domain: the
        # real extra range is a technical advantage, so a small pixel lead for the SDR file does
        # not overturn it - only clearly better SDR pictures do.
        a = getattr(self, '_hdr_assessment', None)
        if (family == "DYNAMIC_RANGE" and a and a.get('sdr_vs_hdr') and favored == f"video{a['hdr_side']}"
                and (a.get(favored) or {}).get('verdict') in ('genuine', 'limited')):
            if (evidence["net_advantage"] <= -self.MIN_RULE_NET_ADVANTAGE
                    and evidence["opposing_decisive_axes"] >= self.MIN_RULE_DECISIVE_AXES):
                return True, (
                    f"the HDR is genuine, but the SDR pictures are clearly better when both are measured on an "
                    f"SDR display (net axis advantage {evidence['net_advantage']:.0f}, "
                    f"{evidence['opposing_decisive_axes']:.0f} decisive axes)")
            return False, ""

        # Even a tie-break policy preference must not contradict the pixels.
        if favored and evidence["net_advantage"] < 0:
            return True, (
                f"pixel evidence favours the other video (net axis advantage "
                f"{evidence['net_advantage']:.0f} against the rule's winner)"
            )

        # Tie-break policy preferences are allowed only for strongly aligned pairs.
        if (
            decision_result.decision_stage == "tie_break"
            and family in {"CONTAINER", "HYBRID", "BIT_DEPTH", "DYNAMIC_RANGE"}
            and alignment_confidence >= 0.90
        ):
            return False, ""

        if hdr_analysis_mode == "fallback_partial" and family in {"DYNAMIC_RANGE", "DV_QUALITY"}:
            return True, "DV fallback-only HDR path cannot justify dynamic-range override"


        # Mixed SDR/HDR comparisons may still use dynamic-range rule if at least
        # one decisive visual axis supports separation and alignment is strong.
        if (
            family == "DYNAMIC_RANGE"
            and hdr_analysis_mode == "mixed_formats"
            and alignment_confidence >= 0.90
            and evidence["decisive_axes"] >= 1.0
            and evidence["mean_decisive_margin"] >= self.MIN_RULE_DECISIVE_MARGIN
        ):
            return False, ""

        if evidence["net_advantage"] < self.MIN_RULE_NET_ADVANTAGE:
            return True, f"net axis advantage {evidence['net_advantage']:.0f} < {self.MIN_RULE_NET_ADVANTAGE}"
        if evidence["decisive_axes"] < self.MIN_RULE_DECISIVE_AXES:
            return True, f"decisive axes {evidence['decisive_axes']:.0f} < {self.MIN_RULE_DECISIVE_AXES}"
        if evidence["mean_decisive_margin"] < self.MIN_RULE_DECISIVE_MARGIN:
            return True, (
                f"mean decisive margin {evidence['mean_decisive_margin']:.1f} < "
                f"{self.MIN_RULE_DECISIVE_MARGIN:.1f}"
            )
        return False, ""

    def _retry_decision_without_demoted_rule(
        self,
        axis_scores_dict: Dict[str, Tuple[float, float]],
        axis_result,
        metadata1,
        metadata2,
        dv_comparison,
        hdr_analysis_mode: str,
        alignment_confidence: float,
        demoted_family: str,
    ):
        """
        Re-run decision engine while skipping one demoted hard-rule family.

        This lets us recover a conservative tie-break/weighted outcome in cases
        where a metadata hard rule was rejected (e.g., fallback_partial DV path),
        instead of collapsing directly to raw axis tie.
        """
        if alignment_confidence < 0.90 or not demoted_family:
            return None

        try:
            retry = make_decision(
                metadata1, metadata2, axis_scores_dict,
                dv_comparison=dv_comparison, logger=self.logger,
                skip_hard_rule_families=sorted({demoted_family, *self._hdr_rule_skips()}),
                **({'skip_tie_break_families': self._hdr_rule_skips()} if self._hdr_rule_skips() else {})
            )
        except TypeError:
            return None

        if retry.hard_rule_triggered:
            demote_retry, _ = self._should_demote_metadata_rule(
                retry, axis_result, hdr_analysis_mode, alignment_confidence
            )
            if demote_retry:
                return None

        retry.confidence = min(float(retry.confidence), float(axis_result.confidence))
        if hasattr(retry, 'analytical_confidence'):
            retry.analytical_confidence = min(
                float(retry.analytical_confidence), float(axis_result.confidence)
            )

        if retry.winner == AxisWinner.TIE.value:
            return None
        return retry

    def _low_alignment_cap(self, alignment_confidence: float) -> Optional[float]:
        """The confidence cap weak frame alignment imposes, or None when the alignment is good enough."""
        if alignment_confidence >= self.min_alignment_confidence:
            return None
        if alignment_confidence < max(0.0, self.min_alignment_confidence - 0.10):
            return self.VERY_LOW_ALIGNMENT_CONFIDENCE_CAP
        return self.LOW_ALIGNMENT_CONFIDENCE_CAP

    def _apply_low_alignment_safeguards(
        self,
        winner: str,
        confidence: float,
        classification: str,
        v1_wins: int,
        v2_wins: int,
        alignment_confidence: float
    ) -> Tuple[str, float, str, List[str]]:
        """Apply conservative confidence/classification caps under weak alignment."""
        cap = self._low_alignment_cap(alignment_confidence)
        if cap is None:
            return winner, confidence, classification, []

        notes: List[str] = []
        net_advantage = abs(v1_wins - v2_wins)

        if confidence > cap:
            notes.append(f"Low alignment confidence capped verdict confidence to {cap:.0f}%")
            confidence = cap

        if classification == "hard_win":
            classification = "soft_preference"
            notes.append("Low alignment confidence demoted hard win to soft preference")

        if net_advantage <= 1:
            classification = "tie"
            winner = "tie"
            notes.append("Low alignment confidence + near-tie axis result treated as tie")

        return winner, confidence, classification, notes

    def _audio_codec_tier(self, codec: str) -> int:
        """Map audio codec text to a conservative ordinal quality tier."""
        codec_l = str(codec or "").lower()
        for token, tier in self.AUDIO_TIEBREAK_CODEC_TIERS:
            if token in codec_l:
                return tier
        return 0

    def _audio_quality_score(self, metadata: VideoMetadata) -> float:
        """
        Build a bounded audio quality proxy score for tie-break use only.

        Score components:
        - codec tier (strongest signal)
        - channel count (surround capacity proxy)
        - bitrate (only as a weak tertiary signal)
        """
        codec_tier = float(self._audio_codec_tier(getattr(metadata, "audio_codec", "")))
        channels = float(max(0, int(getattr(metadata, "audio_channels", 0) or 0)))
        bitrate_kbps = float(max(0, int(getattr(metadata, "audio_bitrate_kbps", 0) or 0)))

        codec_score = codec_tier * 8.0  # up to 48
        channel_score = min(20.0, (channels / 8.0) * 20.0)
        if bitrate_kbps >= 3000:
            bitrate_score = 12.0
        elif bitrate_kbps >= 1500:
            bitrate_score = 9.0
        elif bitrate_kbps >= 768:
            bitrate_score = 6.0
        elif bitrate_kbps >= 384:
            bitrate_score = 4.0
        elif bitrate_kbps > 0:
            bitrate_score = 2.0
        else:
            bitrate_score = 0.0
        return codec_score + channel_score + bitrate_score

    @staticmethod
    def _audio_words(metadata: VideoMetadata, language: bool = False) -> str:
        """'DTS-HD 8ch, 3000 kbps' (with the language when asked); unknown channels or bitrate are left out."""
        codec = str(getattr(metadata, 'audio_codec', '') or '')
        lang = getattr(metadata, 'audio_language', '') if language else ''
        rate = audio_text('', None, getattr(metadata, 'audio_bitrate_kbps', 0))[len('Unknown'):]
        return audio_text(codec, getattr(metadata, 'audio_channels', 0)) + (f" ({lang})" if lang else "") + rate

    def _apply_audio_tiebreak(
        self,
        winner: str,
        confidence: float,
        classification: str,
        metadata1: VideoMetadata,
        metadata2: VideoMetadata,
        alignment_confidence: float,
        is_equivalent: bool,
        decision_result: Optional[Any],
    ) -> Tuple[str, float, str, bool, str]:
        """
        Apply conservative audio tie-break on unresolved ties only.

        Audio must not override clear visual/metadata outcomes; it only resolves
        close ties with strong enough audio separation under acceptable alignment.
        """
        if not self.enable_audio_tiebreaker:
            return winner, confidence, classification, False, ""
        if is_equivalent or winner != "tie" or classification != "tie":
            return winner, confidence, classification, False, ""
        if alignment_confidence < self.min_alignment_confidence:
            return winner, confidence, classification, False, ""
        if decision_result and getattr(decision_result, "decision_stage", "") in {"hard_rules", "tie_break"}:
            return winner, confidence, classification, False, ""

        spoken = [str(getattr(m, 'audio_language', '') or '').strip().lower()[:2] for m in (metadata1, metadata2)]
        if all(spoken) and 'un' not in spoken and spoken[0] != spoken[1]:
            return winner, confidence, classification, False, ""      # two languages: a better track in another one is no gain

        score_v1 = self._audio_quality_score(metadata1)
        score_v2 = self._audio_quality_score(metadata2)
        delta = abs(score_v1 - score_v2)
        if delta < self.audio_tiebreak_min_gap:
            return winner, confidence, classification, False, ""

        preferred = "video1" if score_v1 > score_v2 else "video2"
        # The audio pick is a preference, not picture evidence: the confidence stays where the
        # picture caps left it (it used to be lifted to up to 55%, above the 50% tie cap).
        reason = (
            f"Audio tie-break preference: {preferred.upper()} "
            f"(V1 {self._audio_words(metadata1)} = {score_v1:.1f}, V2 {self._audio_words(metadata2)} = {score_v2:.1f})"
        )
        return preferred, float(confidence), "soft_preference", True, reason

    def _apply_decision_engine(
        self,
        axis_result,
        metadata1,
        metadata2,
        dv_comparison,
        alignment_confidence: float,
        hdr_analysis_mode: str
    ):
        """Run hierarchical decision engine if available, return (winner, confidence, decision_result)."""
        if not DECISION_ENGINE_AVAILABLE:
            return axis_result.winner.value, axis_result.confidence, None

        # Only ACTIVE axes reach the weighted score: an inactive axis (HDR fidelity when HDR meets
        # SDR) carries a placeholder 50/50 that used to sit in both the numerator and the denominator.
        axis_scores_dict = {
            ar.axis_name.lower().replace(' ', '_'): (ar.score_v1, ar.score_v2)
            for ar in axis_result.axis_results
            if getattr(ar, 'active', True)
        }
        hdr_skips = self._hdr_rule_skips()
        if hdr_skips:
            self.logger.info(f"🌈 HDR versus SDR decided on measured evidence: label rules skipped {hdr_skips}")
        extra = ({'skip_hard_rule_families': hdr_skips, 'skip_tie_break_families': hdr_skips}
                 if hdr_skips else {})
        decision_result = make_decision(
            metadata1, metadata2, axis_scores_dict,
            dv_comparison=dv_comparison, logger=self.logger, **extra
        )
        if decision_result.hard_rule_triggered:
            if (self.require_alignment_for_hard_rules and
                    alignment_confidence < self.min_alignment_confidence):
                self.logger.info(
                    f"📋 Decision: hard rule skipped due to alignment confidence "
                    f"{alignment_confidence:.2f} < {self.min_alignment_confidence:.2f}"
                )
                return axis_result.winner.value, axis_result.confidence, None
            demote_rule, demote_reason = self._should_demote_metadata_rule(
                decision_result, axis_result, hdr_analysis_mode, alignment_confidence
            )
            if demote_rule:
                note = (
                    f"Metadata rule '{decision_result.hard_rule_triggered}' demoted to annotation: "
                    f"{demote_reason}"
                )
                axis_result.confidence_notes.append(note)
                self.logger.info(f"📋 Decision: metadata rule demoted ({demote_reason})")
                demoted_family = self._rule_family(decision_result.hard_rule_triggered)
                retry = self._retry_decision_without_demoted_rule(
                    axis_scores_dict=axis_scores_dict,
                    axis_result=axis_result,
                    metadata1=metadata1,
                    metadata2=metadata2,
                    dv_comparison=dv_comparison,
                    hdr_analysis_mode=hdr_analysis_mode,
                    alignment_confidence=alignment_confidence,
                    demoted_family=demoted_family,
                )
                if retry:
                    self.logger.info(
                        "📋 Decision: recovered post-demotion winner via %s",
                        retry.decision_stage
                    )
                    return retry.winner, retry.confidence, retry
                return axis_result.winner.value, axis_result.confidence, None
            self.logger.info(f"📋 Decision: {decision_result.decision_stage} - {decision_result.hard_rule_triggered}")
        else:
            reasons = [r.value for r in decision_result.reasons[:3]]
            self.logger.info(f"📋 Decision: {decision_result.decision_stage} - {', '.join(reasons)}")
        # Precision-first: every decision path obeys the calibrated axis confidence
        # (including the near-tie cap), so the shown confidence matches the cap note.
        if self.confidence_calibration:
            decision_result.confidence = min(decision_result.confidence, axis_result.confidence)
            if hasattr(decision_result, 'analytical_confidence'):
                decision_result.analytical_confidence = min(
                    decision_result.analytical_confidence, axis_result.confidence
                )
            if axis_result.confidence_notes:
                decision_result.confidence_reason = (
                    (decision_result.confidence_reason + " | ") if decision_result.confidence_reason else ""
                ) + "; ".join(axis_result.confidence_notes)
        return decision_result.winner, decision_result.confidence, decision_result

    def _compute_display_scores(self, axis_result, decision_result):
        """Calculate display scores from active axes or decision engine."""
        active_axes = [ar for ar in axis_result.axis_results if ar.active]
        # No active axis means nothing was measured: report None, never a manufactured 50.
        v1_score = float(np.mean([ar.score_v1 for ar in active_axes])) if active_axes else None
        v2_score = float(np.mean([ar.score_v2 for ar in active_axes])) if active_axes else None
        if decision_result and decision_result.weighted_score_v1 > 0:
            v1_score = decision_result.weighted_score_v1
            v2_score = decision_result.weighted_score_v2
        for ar in axis_result.axis_results:
            if not ar.active:
                self.logger.debug(f"Axis '{ar.display_name}' disabled: {ar.inactive_reason}")
        return v1_score, v2_score

    @staticmethod
    def _lean_scores(axis_result, decision_result) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
        """(overall picture scores, picture averages) per side, for the words beside a lean by picture checks won.

        The overall scores are the weighted decision scores (the averages when there are none); under the Dolby Vision
        quality rule the decision score is not a picture score, so the averages stand alone. No new formula: the same
        values ``_compute_display_scores`` and ``_build_score_calculation`` export.
        """
        active = [ar for ar in axis_result.axis_results if getattr(ar, 'active', True)]
        averages = ({'video1': float(np.mean([ar.score_v1 for ar in active])),
                     'video2': float(np.mean([ar.score_v2 for ar in active]))} if active else None)
        rule = str(getattr(decision_result, 'hard_rule_triggered', '') or '') if decision_result else ''
        w1 = getattr(decision_result, 'weighted_score_v1', None) if decision_result else None
        w2 = getattr(decision_result, 'weighted_score_v2', None) if decision_result else None
        if rule.upper().startswith('DV_QUALITY') or not (isinstance(w1, (int, float)) and w1 > 0
                                                          and isinstance(w2, (int, float))):
            return averages, None
        return {'video1': float(w1), 'video2': float(w2)}, averages

    @staticmethod
    def _build_score_calculation(axis_result, decision_result) -> Dict[str, Any]:
        """How the two scores were calculated, copied from the objects that produced them.

        No new formula: the active axes and their mean are the inputs of _compute_display_scores, and
        the weighted block is the decision engine's own weights, contributions and result.
        ``score_basis`` names which of them the exported video*_score is.
        """
        active = [ar for ar in axis_result.axis_results if getattr(ar, 'active', True)]
        inactive = [ar for ar in axis_result.axis_results if not getattr(ar, 'active', True)]
        calc: Dict[str, Any] = {
            'score_basis': 'active_axis_mean',
            'active_axes': [{'name': ar.axis_name, 'score_v1': float(ar.score_v1), 'score_v2': float(ar.score_v2)}
                            for ar in active],
            'inactive_axes': [{'name': ar.axis_name, 'reason': getattr(ar, 'inactive_reason', '') or ''}
                              for ar in inactive],
            'active_count': len(active),
            'active_mean_v1': float(np.mean([ar.score_v1 for ar in active])) if active else None,
            'active_mean_v2': float(np.mean([ar.score_v2 for ar in active])) if active else None,
            'weighted': None,
        }
        if decision_result and decision_result.weighted_score_v1 > 0:
            contributions = {name: dict(c) for name, c in (getattr(decision_result, 'axis_contributions', None)
                                                           or {}).items()}
            calc['weighted'] = {
                'contributions': contributions,
                'total_weight': float(sum(c.get('weight', 0.0) for c in contributions.values()
                                          if c.get('status') == 'active')),
                'score_v1': float(decision_result.weighted_score_v1),
                'score_v2': float(decision_result.weighted_score_v2),
            }
            rule = str(getattr(decision_result, 'hard_rule_triggered', '') or '')
            calc['score_basis'] = 'dv_quality' if rule.upper().startswith('DV_QUALITY') else 'weighted_axes'
        return calc

    # One scale for every final picture tie: 0 means "no measured picture difference".
    PICTURE_TIE_CONFIDENCE = 0.0

    def _final_confidence(self, winner: str, confidence: float, v1_wins: int, v2_wins: int,
                          lead_confidence: float, decision_stage: str, is_equivalent: bool,
                          rule_label: str = "", audio_reason: str = "", low_alignment_tie: bool = False,
                          ties: int = 0, scores: Optional[Dict[str, Any]] = None,
                          averages: Optional[Dict[str, Any]] = None):
        """What the exported confidence may claim, after every cap, rule and the audio tie-break.

        Returns (confidence, basis, meaning, picture_leader, picture_leader_confidence). The basis and the
        leader come from ``classify_picture`` (one definition with the reports and the ranking). It never
        raises the value: a result with no overall picture lead exports PICTURE_TIE_CONFIDENCE, and a rule's
        pick that the pictures did not favour exports 0 instead of the other file's measured lead.
        ``lead_confidence`` is the measured lead with every cap the exported value has (profile 5, low alignment).
        ``ties``, ``scores`` (overall picture scores per side) and ``averages`` (picture averages) only feed the words
        of a rule pick against the picture checks; they change no number.
        """
        stage = "audio_tie_break" if audio_reason else decision_stage
        basis, picture_leader = classify_picture(winner, stage, v1_wins, v2_wins, is_equivalent, low_alignment_tie)
        picked_by = ("the audio tie-break" if audio_reason
                     else f"the rule {rule_label}" if rule_label else "a rule")
        not_guess = ("it is not a 50/50 guess. A 50% shown in the notes is only the upper limit for a near tie.")

        if basis in NO_LEAD_BASES:
            words = picture_words(basis, v1_wins, v2_wins)
            if basis == PICTURE_SAME:
                meaning = f"0% means the measurements found no picture difference between the two files; {not_guess}"
            else:
                meaning = f"0% because {words}; {not_guess}"
            if winner in ('video1', 'video2'):
                meaning += f" The recommended file was picked by {picked_by}, not by picture quality."
            return (self.PICTURE_TIE_CONFIDENCE, basis, meaning, 'tie', None)
        if basis == 'rule_against_picture':
            leader_conf = float(lead_confidence)
            won = {'video1': v1_wins, 'video2': v2_wins}
            checks = checks_won_text("the other file", "the recommended file", won[picture_leader], won[winner], ties)
            note = lean_score_note(picture_leader, {winner: "the recommended file", picture_leader: "the other file"},
                                   scores, averages)
            return (0.0, basis,
                    f"0% because {picked_by} picked the file that won fewer picture checks: {checks}"
                    + (f"; {note}" if note else "")
                    + f". {leader_conf:.0f}% is the confidence of the other file's lead in picture checks won, not a "
                    "confidence in the recommended file.",
                    picture_leader, leader_conf)
        note = measured_pick_note(picture_leader, scores, averages)
        return (float(confidence), 'measured_picture',
                f"{float(confidence):.0f}% is how sure the measurements are that the recommended file "
                "has the better picture." + (f" {note[:1].upper()}{note[1:]}." if note else ""),
                picture_leader, float(confidence))

    @staticmethod
    def _classify_comparison(is_equivalent, confidence, v1_wins, v2_wins):
        """Determine comparison classification from win counts."""
        win_margin = abs(v1_wins - v2_wins)
        if is_equivalent:
            return "equivalence"
        if confidence >= 70 and win_margin >= 3:
            return "hard_win"
        if win_margin >= 1:
            return "soft_preference"
        return "tie"

    def _resolve_winner(self, is_equivalent, equivalence_reason, classification,
                        winner, confidence, v1_wins, v2_wins, decision_stage: str = ""):
        """Apply equivalence/soft-preference overrides and return final (winner, confidence)."""
        if is_equivalent:
            self.logger.info(f"🔄 EQUIVALENCE DETECTED: {equivalence_reason}")
            return 'tie', 0.0
        # Never override explicit decision-engine outcomes (hard rules / tie-break rules).
        if classification == "soft_preference" and winner == 'tie' and decision_stage not in ('hard_rules', 'tie_break'):
            if v1_wins > v2_wins:
                preferred, winner = "Video 1", 'video1'
            elif v2_wins > v1_wins:
                preferred, winner = "Video 2", 'video2'
            else:
                preferred = "neither"
            self.logger.info(f"🔍 SOFT PREFERENCE: {preferred} (confidence: {confidence:.0f}%)")
        return winner, confidence

    def _get_hdr_warnings(self, aggregated_v1, aggregated_v2, metadata1, metadata2):
        """Analyze HDR quality issues and return warnings list."""
        hdr_analyzer = HDRQualityAnalyzer()
        v1_is_hdr = metadata1.hdr_format not in ('SDR', '', None)
        v2_is_hdr = metadata2.hdr_format not in ('SDR', '', None)
        warnings = hdr_analyzer.analyze(
            aggregated_v1, aggregated_v2, v1_is_hdr, v2_is_hdr,
            self.DOLBY_VISION_FORMAT in str(metadata1.hdr_format),
            self.DOLBY_VISION_FORMAT in str(metadata2.hdr_format)
        )
        if warnings:
            self.logger.warning(f"⚠️ HDR Quality Warnings: {', '.join(warnings)}")
        return warnings

    # ------------------------------------------------------------------ HDR versus SDR
    def _setup_common_domain(self, meta1, meta2, dv_report) -> None:
        """Decide whether the two pictures must be mapped to one brightness domain before measuring.

        An HDR (PQ / HLG) frame and an SDR frame hold code values on different curves, so detail,
        noise and texture metrics are not comparable across them. When the curves differ, every
        HDR side is tone-mapped to SDR-display values (hdr_tonemap) before the pixel metrics run.
        Equal curves (SDR/SDR, PQ/PQ, ...) are left untouched.
        """
        def base(side):
            return ((dv_report or {}).get(f'video{side}') or {}).get('base_layer')

        t = {}
        for side, meta in ((1, meta1), (2, meta2)):
            t[side] = hdr_tonemap.transfer_of(
                getattr(meta, 'hdr_format', ''), getattr(meta, 'transfer_characteristics', ''), base(side))
        self._hdr_transfer = t
        self._domain_map = hdr_tonemap.common_domain_transfers(t[1], t[2])
        self._hdr_stats = {1: [], 2: []}
        self._hdr_assessment = None

        def is_sdr(meta):
            return str(getattr(meta, 'hdr_format', 'SDR') or 'SDR').upper() in ('SDR', '')

        self._sdr_vs_hdr = bool(
            (t[1] is None and is_sdr(meta1) and t[2] is not None)
            or (t[2] is None and is_sdr(meta2) and t[1] is not None))
        # Dolby Vision profile 5 stores IPT-PQ-c2, not PQ / HLG RGB: its decoded pixels are not the picture
        # and cannot be put into a common domain, so against an SDR file nothing measured can be trusted.
        def _is_dv(meta):
            return self.DOLBY_VISION_FORMAT in str(getattr(meta, 'hdr_format', ''))

        self._p5_vs_sdr = bool(
            (t[1] is None and _is_dv(meta1) and t[2] is None and is_sdr(meta2))
            or (t[2] is None and _is_dv(meta2) and t[1] is None and is_sdr(meta1)))
        if self._p5_vs_sdr:
            self.logger.warning(
                "⚠️ Dolby Vision profile 5 (IPT-PQ-c2, no standard base layer) against an SDR file: the decoded "
                "pixels of the profile-5 file are not its true picture, so its pixel metrics are unreliable")
        if self._domain_map:
            self.logger.info(
                "🎛️ HDR versus SDR: mapping %s to SDR-display values so both pictures are measured in one "
                "brightness domain" % " and ".join(f"video {k} ({v.upper()})" for k, v in sorted(self._domain_map.items())))

    # ------------------------------------------------------------------ black bars
    CROP_BLACK_BARS = True

    def _setup_picture_area(self, meta1, meta2) -> None:
        """Find each video's black bars once; every analysis frame is then cropped to its picture area.

        A UHD remux of a 2.39:1 film is 3840x2160 with ~285 black rows above and below; the usual encode is cropped
        to 3840x1598. Resizing one onto the other squeezes the remux's picture, so alignment, every
        full-reference metric, colour and motion compared different pictures.
        """
        self._picture_rect = {1: None, 2: None}
        self._measured_rect = {1: None, 2: None}
        self._geometry_note = ""
        if not self.CROP_BLACK_BARS:
            return
        ffmpeg = self._find_ffmpeg()
        described = []
        for side, path, meta in ((1, self.video1_path, meta1), (2, self.video2_path, meta2)):
            try:
                rect = letterbox.probe_active_area(ffmpeg, self._ffmpeg_input_for(path),
                                                   float(getattr(meta, 'duration_seconds', 0) or 0),
                                                   width=int(getattr(meta, 'width', 0) or 0) or 1280)
            except Exception:
                self.logger.debug("black-bar detection failed", exc_info=True)
                rect = None
            self._picture_rect[side] = rect
        sizes = [(int(getattr(m, 'width', 0) or 0), int(getattr(m, 'height', 0) or 0)) for m in (meta1, meta2)]
        if all(min(s) > 0 for s in sizes):
            self._picture_rect[1], self._picture_rect[2] = letterbox.match_areas(
                self._picture_rect[1], sizes[0], self._picture_rect[2], sizes[1])
            self._measured_rect[1], self._measured_rect[2] = letterbox.inner_areas(
                self._picture_rect[1], sizes[0], self._picture_rect[2], sizes[1])
        for side, meta in ((1, meta1), (2, meta2)):
            rect = self._picture_rect[side]
            if rect:
                text = letterbox.describe(rect, int(getattr(meta, 'width', 0) or 0), int(getattr(meta, 'height', 0) or 0))
                self.logger.info(f"🎞️ Black bars on video {side}: {text} - compared on the picture area only")
                described.append(f"video {side}: {text}")
        if described:
            self._geometry_note = ("Black bars were removed before comparing (" + "; ".join(described) +
                                   "), so a letterboxed file is measured on its picture, not stretched onto the other file's frame.")

    def _measured_at(self) -> Optional[Dict[str, str]]:
        """The size the detail checks used, in the words of the reports (None when both pictures had one size)."""
        return measured_at_record(getattr(self, '_detail_size', None), getattr(self, '_detail_resized_from', None),
                                  bars_removed=any((getattr(self, '_picture_rect', None) or {}).values()))

    def _picture_resolution(self, meta, side: int) -> Tuple[int, int]:
        """(width, height) of the PICTURE: the stored frame minus black bars.

        The resolution gates (a lower-resolution file may not win Noise / Motion) and Information Preservation
        compare pixel counts. A 3840x2160 remux with 285-row bars and its 3840x1598 crop show the same picture
        at the same size; counting the bars made the crop look like a 26 % smaller (lower-resolution) file.
        """
        w, h = int(getattr(meta, 'width', 0) or 0), int(getattr(meta, 'height', 0) or 0)
        rect = (getattr(self, '_picture_rect', None) or {}).get(side)
        if rect and w > 0 and h > 0:
            w, h = int(round(w * (rect[2] - rect[0]))), int(round(h * (rect[3] - rect[1])))
        return w, h

    def _to_common_domain(self, frame, side: int):
        """Frame cropped to its picture area and, when this side needs mapping, shown as on an SDR display."""
        rect = ((getattr(self, '_measured_rect', None) or {}).get(side)
                or (getattr(self, '_picture_rect', None) or {}).get(side))
        if rect:
            frame = letterbox.crop_to_rect(frame, rect)
        transfer = (getattr(self, '_domain_map', None) or {}).get(side)
        return hdr_tonemap.tonemap_to_sdr(frame, transfer) if transfer else frame

    def _record_hdr_stats(self, raw1, raw2) -> None:
        """Measure real peak luminance on the RAW (not tone-mapped) HDR frames of this pair."""
        for side, raw in ((1, raw1), (2, raw2)):
            transfer = (getattr(self, '_hdr_transfer', None) or {}).get(side)
            if transfer:
                try:
                    self._hdr_stats[side].append(hdr_tonemap.frame_stats(raw, transfer))
                except Exception:
                    self.logger.debug("HDR frame statistics failed", exc_info=True)

    def _build_hdr_assessment(self, dv_report) -> Optional[Dict[str, Any]]:
        """Summarise HDR delivery per file. None unless at least one side is HDR with a known curve."""
        transfers = getattr(self, '_hdr_transfer', None) or {}
        if getattr(self, '_p5_vs_sdr', False):
            out = {'sdr_vs_hdr': False, 'common_domain': False, 'hdr_side': None, 'p5_vs_sdr': True,
                   'decision': ('Dolby Vision profile 5 stores its picture in IPT-PQ-c2, which cannot be measured or '
                                'shown correctly without a Dolby decoder: its pixel measurements are not reliable, so '
                                'confidence is capped and the result should be checked by eye.')}
            for side in (1, 2):
                out[f'video{side}'] = ({'verdict': 'sdr', 'reason': 'standard dynamic range'}
                                       if str(getattr(self.metadata_cache_get(side), 'hdr_format', 'SDR')).upper() in ('SDR', '')
                                       else {'verdict': 'unjudgeable', 'reason': 'Dolby Vision profile 5 (IPT-PQ-c2)'})
            self._hdr_assessment = out
            return out
        if not any(transfers.values()):
            return None
        out: Dict[str, Any] = {
            'sdr_vs_hdr': bool(getattr(self, '_sdr_vs_hdr', False)),
            'common_domain': bool(getattr(self, '_domain_map', None)),
            'hdr_side': next((side for side in (1, 2) if transfers.get(side)), None),
            'decision': '',
        }
        for side in (1, 2):
            if transfers.get(side):
                dv = ((dv_report or {}).get(f'video{side}') or {})
                static_cll = getattr(self.metadata_cache_get(side), 'max_cll_nits', 0.0) or None
                info = hdr_tonemap.summarize_stats(self._hdr_stats.get(side, []), transfers[side],
                                                   declared_peak_nits=dv.get('max_cll_nits') or static_cll)
                if dv.get('status') == 'ok':
                    info['dolby_vision'] = f"profile {dv.get('profile_label') or dv.get('profile')}, RPU valid, quality {dv.get('quality_score')}"
                out[f'video{side}'] = info
            else:
                out[f'video{side}'] = {'verdict': 'sdr', 'reason': 'standard dynamic range'}
        self._hdr_assessment = out
        return out

    def _hdr_rule_skips(self) -> List[str]:
        """Metadata rule families that must not decide an HDR-versus-SDR pair on labels alone.

        * HDR measured GENUINE: the filename-derived source class (WEB-DL, WEBRip, ...) must not
          outrank real, measured HDR - skip it; the dynamic-range rule then applies and is only
          overturned by clearly better SDR pictures (see _should_demote_metadata_rule).
        * HDR measured FAKE (an SDR grade in an HDR container): the HDR label has no substance - skip it.
        """
        a = getattr(self, '_hdr_assessment', None)
        if not a or not a.get('sdr_vs_hdr'):
            return []
        verdict = (a.get(f"video{a['hdr_side']}") or {}).get('verdict')
        if verdict in ('genuine', 'limited'):
            return ['SOURCE_CLASS']
        if verdict == 'fake':
            return ['DYNAMIC_RANGE']
        return []

    def _get_hdr_analysis_mode_note(
        self,
        metadata1: VideoMetadata,
        metadata2: VideoMetadata,
        dv_comparison: Optional[Dict[str, Any]]
    ) -> str:
        """Describe whether HDR analysis is DV-aware or fallback-only."""
        v1_is_dv = self.DOLBY_VISION_FORMAT in str(metadata1.hdr_format)
        v2_is_dv = self.DOLBY_VISION_FORMAT in str(metadata2.hdr_format)
        if not (v1_is_dv or v2_is_dv):
            if getattr(self, '_sdr_vs_hdr', False):
                return ("HDR analysis mode: HDR versus SDR - both pictures were mapped to one SDR display "
                        "domain before measuring; HDR delivery is assessed separately from the pixels.")
            return ""
        if v1_is_dv and v2_is_dv and dv_comparison:
            return "HDR analysis mode: DV-aware (RPU metadata extracted and compared)."
        if v1_is_dv and v2_is_dv and not dv_comparison:
            return (
                "HDR analysis mode: partial (Dolby Vision signaled, but RPU metadata unavailable; "
                "results reflect fallback layer behavior)."
            )
        if getattr(self, '_sdr_vs_hdr', False):
            return ("HDR analysis mode: HDR versus SDR - both pictures were mapped to one SDR display "
                    "domain before measuring; HDR delivery is assessed separately from the pixels.")
        return "HDR analysis mode: mixed formats (one stream has Dolby Vision signaling)."

    def _get_hdr_analysis_mode_key(
        self,
        metadata1: VideoMetadata,
        metadata2: VideoMetadata,
        dv_comparison: Optional[Dict[str, Any]]
    ) -> str:
        """Return normalized HDR analysis mode key for scoring calibration."""
        v1_is_dv = self.DOLBY_VISION_FORMAT in str(metadata1.hdr_format)
        v2_is_dv = self.DOLBY_VISION_FORMAT in str(metadata2.hdr_format)
        if getattr(self, '_sdr_vs_hdr', False):
            return "sdr_vs_hdr"
        if not (v1_is_dv or v2_is_dv):
            return "standard"
        if v1_is_dv and v2_is_dv and dv_comparison:
            return "dv_aware"
        if v1_is_dv and v2_is_dv and not dv_comparison:
            return "fallback_partial"
        return "mixed_formats"

    def compare(self) -> EnhancedComparisonResult:
        """Run comprehensive comparison between two videos."""
        start_time = time.time()
        self._temporal_note = ""
        self._detail_size = None
        self._detail_resized_from = None
        self._update_progress(0, "Starting enhanced comparison...")

        # Step 1: Extract metadata
        self._update_progress(2, "Extracting video metadata...")
        # English, else Hindi (the owner's rule); sounds in two different languages are never weighed against each other
        # (see _apply_audio_tiebreak).
        metadata1 = self.metadata_extractor.extract(self.video1_path, preferred_audio_languages=['eng', 'hin'])
        metadata2 = self.metadata_extractor.extract(self.video2_path, preferred_audio_languages=['eng', 'hin'])
        self.logger.info(f"📹 Video 1: {metadata1.resolution_label}, {metadata1.bit_depth}-bit, {metadata1.hdr_format}, {metadata1.codec_family}")
        self.logger.info(f"📹 Video 2: {metadata2.resolution_label}, {metadata2.bit_depth}-bit, {metadata2.hdr_format}, {metadata2.codec_family}")
        self.logger.info(
            f"🔊 Audio 1: {self._audio_words(metadata1, language=True)}"
        )
        self.logger.info(
            f"🔊 Audio 2: {self._audio_words(metadata2, language=True)}"
        )

        is_equivalent, equivalence_reason = self._check_initial_equivalence(metadata1, metadata2)
        same_content, content_distance, content_note = self._verify_same_content(metadata1, metadata2)
        if same_content is False:
            self.logger.warning(f"  ⚠ {content_note}")
        elif same_content:
            self.logger.info(f"  Content check: perceptual hashes agree (mean distance {content_distance:.1f}/64 bits)")
        dv_comparison, dv_indicates_equivalence = self._analyze_dolby_vision(metadata1, metadata2)
        dv_report = getattr(self, '_dv_report', None)
        # A file that claims Dolby Vision but has no RPU is judged as the HDR10 it really is.
        decision_meta1, decision_meta2 = self._decision_metadata(metadata1, metadata2)
        self._hdr_analysis_mode_note = self._get_hdr_analysis_mode_note(decision_meta1, decision_meta2, dv_comparison)
        self._setup_common_domain(decision_meta1, decision_meta2, dv_report)
        self._setup_picture_area(metadata1, metadata2)
        self._hdr_analysis_mode_note = self._get_hdr_analysis_mode_note(decision_meta1, decision_meta2, dv_comparison)
        hdr_analysis_mode = self._get_hdr_analysis_mode_key(decision_meta1, decision_meta2, dv_comparison)

        # Step 2: Align and sample
        areas = getattr(self, '_picture_rect', None) or {}
        self.smart_sampler.picture_areas = {str(path): areas[side] for side, path in
                                            ((1, self.video1_path), (2, self.video2_path)) if areas.get(side)}
        self._update_progress(5, "Aligning videos with content fingerprinting...")
        alignment = self.smart_sampler.align_videos(self.video1_path, self.video2_path)
        self.logger.info(f"📊 Alignment confidence: {alignment.confidence:.1%}, method: {alignment.method}")
        if alignment.method == SmartSampler.NO_SHARED_PICTURE:
            raise ValueError(DIFFERENT_PICTURES_TEXT)       # comparing scenes that have nothing in common would name a false winner

        # Precision-first: adjust sample count based on duration
        max_duration = max(metadata1.duration_seconds, metadata2.duration_seconds)
        duration_hours = max_duration / 3600.0 if max_duration > 0 else 0.0
        target_sph = max(1, self.samples_per_hour)
        desired_samples = int(round(target_sph * duration_hours)) if duration_hours > 0 else self.num_samples
        desired_samples = int(np.clip(desired_samples, self.min_samples, self.max_samples))
        current_adequacy = (self.num_samples / desired_samples) if desired_samples > 0 else 1.0
        if self.precision_mode and self.auto_adjust_samples and current_adequacy < self.min_sample_adequacy:
            self.logger.info(
                f"🎯 Precision mode: increasing samples {self.num_samples} → {desired_samples} "
                f"(adequacy {current_adequacy:.2f} < {self.min_sample_adequacy:.2f})"
            )
            self.num_samples = desired_samples

        self._update_progress(10, "Selecting diverse frame samples...")
        frame_pairs = self.smart_sampler.get_matched_frame_pairs(
            self.video1_path, self.video2_path,
            num_pairs=self.num_samples, alignment=alignment
        )
        # Clips shorter than the sampler's minimum window (or videos of very different
        # length) get their out-of-range indices clamped to the final frame, which
        # yields the same frame pair many times over (a 2 s clip produced 15 of 30
        # pairs == the last frame). Repeats would over-weight one frame and inflate
        # the apparent sample count, so keep each frame once.
        unique_pairs = self._dedupe_frame_pairs(frame_pairs)
        if len(unique_pairs) < len(frame_pairs):
            self.logger.warning(
                f"  ⚠ dropped {len(frame_pairs) - len(unique_pairs)} duplicate frame pair(s) "
                f"(clip shorter than the sampling window); comparing {len(unique_pairs)} unique pairs"
            )
        frame_pairs = unique_pairs

        if same_content is False:
            aligned_distance = self._recheck_content_on_aligned_pairs(frame_pairs, metadata1, metadata2)
            if aligned_distance is not None and aligned_distance <= self.CONTENT_MISMATCH_HASH_BITS:
                self.logger.info(
                    f"  Content check repeated on the aligned frames: they agree (mean distance {aligned_distance:.1f}/64 "
                    f"bits). The earlier warning compared the same relative position of files of different length.")
                same_content, content_distance, content_note = True, aligned_distance, ""
            elif aligned_distance is not None:
                content_distance = aligned_distance
                content_note = (
                    f"Content check: the two files look like DIFFERENT content (perceptual hashes of the ALIGNED frames "
                    f"differ by {aligned_distance:.0f}/64 bits on average). Verify these are the same title and cut "
                    "before trusting this verdict.")
                self.logger.warning(f"  ⚠ {content_note}")

        # Sample adequacy (precision-first)
        samples_per_hour_actual = (len(frame_pairs) / duration_hours) if duration_hours > 0 else 0.0
        sample_adequacy = min(1.0, samples_per_hour_actual / target_sph) if duration_hours > 0 else 1.0
        if not frame_pairs:
            raise ValueError("Could not find matching frames between videos")

        # Step 3-4: Analyze + aggregate
        self._update_progress(15, "Analyzing frame pairs...")
        per_frame_results, grain_v1, grain_v2 = self._analyze_frame_pairs(frame_pairs, metadata1, metadata2)
        if not per_frame_results:
            # Every pair failed to decode/analyse (corrupt or unreadable stream). Without
            # this the empty list flowed into the scorer and could come out as a
            # confident-looking "tie" built from zero evidence.
            raise ValueError(
                "No frame pairs could be decoded and analysed from both videos "
                "(file may be corrupt, truncated, or use an unsupported codec)"
            )
        # Report what was actually compared, not what was requested. A truncated file
        # decoded 7 of 30 pairs yet the report claimed 30 frames compared and full
        # sampling adequacy.
        requested_pairs = len(frame_pairs)
        analyzed_pairs = len(per_frame_results)
        decode_note = ""
        if analyzed_pairs < requested_pairs:
            decode_note = (
                f"Only {analyzed_pairs} of {requested_pairs} sampled frame pairs could be "
                "decoded and analysed (truncated or damaged file?) - verdict rests on fewer "
                "frames than planned"
            )
            self.logger.warning(f"  ⚠ {decode_note}")
        samples_per_hour_actual = (analyzed_pairs / duration_hours) if duration_hours > 0 else 0.0
        sample_adequacy = min(1.0, samples_per_hour_actual / target_sph) if duration_hours > 0 else 1.0
        if analyzed_pairs < 0.75 * requested_pairs:
            sample_adequacy = min(sample_adequacy, 0.6)
        self._update_progress(85, "Aggregating metrics...")
        metrics, category_scores = self._aggregate_metrics(per_frame_results)
        hdr_assessment = self._build_hdr_assessment(dv_report)
        if hdr_assessment:
            for side in (1, 2):
                info = hdr_assessment[f'video{side}']
                if info.get('verdict') in ('genuine', 'limited', 'fake'):
                    self.logger.info(f"🌈 HDR delivery, video {side}: {info['verdict'].upper()} - {info['reason']}")

        # Adequacy is not just "enough frames" - it is "enough of the RIGHT frames".
        # Density alone reported 1.0 (fully adequate) for a 30-frame sample of a
        # shadow-heavy film in which no dark frame was sampled at all, which is exactly
        # the material where encodes diverge. Downgrade when coverage is missing.
        sampled_brightnesses = [
            fr.metrics['mean_luma'][0] for fr in per_frame_results
            if 'mean_luma' in fr.metrics
        ]
        coverage_ok, coverage_notes = brightness_bands.coverage_report(sampled_brightnesses)
        band_distribution = brightness_bands.distribution(sampled_brightnesses)

        # Denoise detection: needed before the verdict is interpreted, because several
        # metrics score removed grain as an improvement.
        denoise_finding = self._detect_denoising(metrics, per_frame_results)
        if not coverage_ok:
            sample_adequacy = min(sample_adequacy, 0.6)
            for note in coverage_notes:
                self.logger.warning(f"  ⚠ sampling coverage: {note}")
        else:
            self.logger.info(f"  ✅ sampling coverage: {coverage_notes[-1]}")

        # Step 5-6: Axis scoring + decision engine
        self._update_progress(90, "Running axis-based degradation scoring...")
        axis_result, aggregated_v1, aggregated_v2 = self._setup_axis_engine(
            metrics, per_frame_results, metadata1, metadata2, alignment, grain_v1, grain_v2,
            sample_adequacy, hdr_analysis_mode
        )
        if decode_note:
            axis_result.confidence_notes.append(decode_note)
        if content_note:
            axis_result.confidence_notes.append(content_note)
        geometry_note = getattr(self, '_geometry_note', "")
        if geometry_note:
            axis_result.confidence_notes.append(geometry_note)
        temporal_note = getattr(self, '_temporal_note', "")
        if temporal_note:
            axis_result.confidence_notes.append(temporal_note)
        for warning in (dv_report or {}).get('warnings', []):
            axis_result.confidence_notes.append(warning)
        winner, confidence, decision_result = self._apply_decision_engine(
            axis_result, decision_meta1, decision_meta2, dv_comparison, alignment.confidence, hdr_analysis_mode
        )

        v1_wins, v2_wins, ties = axis_result.axis_wins_v1, axis_result.axis_wins_v2, axis_result.axis_ties

        if getattr(self, '_p5_vs_sdr', False):
            confidence = min(confidence, 40.0)
            axis_result.confidence_notes.append(
                "Dolby Vision profile 5 versus SDR: the profile-5 pixels cannot be measured correctly (confidence capped at 40%)")

        # Equivalent Dolby Vision RPU metadata is INFORMATION, not a verdict. It may label
        # a result "equivalent" only when the pixel measurement has already come out as a
        # tie (equal axis wins, negligible confidence, winner 'tie'); it can never turn a
        # measured preference into a tie.
        if dv_comparison and dv_indicates_equivalence:
            if (v1_wins == v2_wins and axis_result.confidence < 10.0 and winner == 'tie'
                    and not is_equivalent):
                is_equivalent, equivalence_reason = True, "equivalent_dv_implementation"
            elif not is_equivalent:
                axis_result.confidence_notes.append(
                    "Dolby Vision RPU metadata is equivalent for both files (same profile, "
                    "similar quality) - informational only; the verdict comes from the "
                    "measured pixels."
                )

        v1_score, v2_score = self._compute_display_scores(axis_result, decision_result)
        self.logger.info(f"🎯 Axis Scoring: V1 wins {v1_wins} axes, V2 wins {v2_wins} axes, {ties} ties")

        classification = self._classify_comparison(is_equivalent, confidence, v1_wins, v2_wins)
        winner, confidence, classification, low_align_notes = self._apply_low_alignment_safeguards(
            winner, confidence, classification, v1_wins, v2_wins, alignment.confidence
        )
        if low_align_notes:
            axis_result.confidence_notes.extend(low_align_notes)
        winner, confidence = self._resolve_winner(
            is_equivalent, equivalence_reason, classification, winner, confidence, v1_wins, v2_wins,
            decision_stage=decision_result.decision_stage if decision_result else ""
        )
        # A winner chosen by an explicit tie-break rule is a policy preference, not a measured
        # tie: classify it as such so the label agrees with the named winner (it used to say
        # "tie" next to a named winner whenever the axis win counts were level).
        if (not is_equivalent and winner in ('video1', 'video2') and classification == 'tie'
                and decision_result is not None
                and getattr(decision_result, 'decision_stage', '') == 'tie_break'):
            classification = 'soft_preference'
        audio_tiebreak_applied = False
        audio_tiebreak_reason = ""
        winner, confidence, classification, audio_tiebreak_applied, audio_tiebreak_reason = self._apply_audio_tiebreak(
            winner=winner,
            confidence=confidence,
            classification=classification,
            metadata1=metadata1,
            metadata2=metadata2,
            alignment_confidence=alignment.confidence,
            is_equivalent=is_equivalent,
            decision_result=decision_result,
        )
        if audio_tiebreak_applied:
            axis_result.confidence_notes.append(audio_tiebreak_reason)
            self.logger.info(f"🎵 {audio_tiebreak_reason}")

        # The exported confidence describes the PICTURE evidence for the recommended file: a picture
        # tie (whoever a rule or the audio then picked) exports one value, and a rule's pick never
        # inherits the other file's measured lead.
        # The measured lead carries every cap the exported confidence carries (it used to skip the
        # profile 5 and low-alignment caps).
        lead_confidence = float(axis_result.confidence)
        if getattr(self, '_p5_vs_sdr', False):
            lead_confidence = min(lead_confidence, 40.0)
        align_cap = self._low_alignment_cap(alignment.confidence)
        if align_cap is not None:
            lead_confidence = min(lead_confidence, align_cap)
        low_alignment_tie = (align_cap is not None and winner == 'tie' and abs(v1_wins - v2_wins) <= 1)
        lean_scores, lean_averages = self._lean_scores(axis_result, decision_result)
        confidence, confidence_basis, confidence_meaning, picture_leader, picture_leader_conf = \
            self._final_confidence(
                winner, confidence, v1_wins, v2_wins, lead_confidence,
                decision_result.decision_stage if decision_result else "", is_equivalent,
                rule_label=(decision_result.hard_rule_triggered or "") if decision_result else "",
                audio_reason=audio_tiebreak_reason if audio_tiebreak_applied else "",
                low_alignment_tie=low_alignment_tie, ties=ties, scores=lean_scores, averages=lean_averages)
        score_calculation = self._build_score_calculation(axis_result, decision_result)

        summary, detailed = self._generate_axis_summary(
            axis_result, metrics, metadata1, metadata2, decision_result, classification,
            alignment_confidence=alignment.confidence, sample_adequacy={
                'samples_per_hour': round(samples_per_hour_actual, 2),
                'target_samples_per_hour': float(target_sph),
                'adequacy': round(sample_adequacy, 3),
                'duration_hours': round(duration_hours, 3),
                'frames_compared': analyzed_pairs,
                # What was actually sampled, so a reader can see whether the verdict
                # rests on the scene types that matter for this content.
                'band_distribution': band_distribution,
                'brightness_coverage_ok': coverage_ok,
                'coverage_notes': coverage_notes,
            },
            final_winner=winner,
            final_confidence=confidence,
            denoise_finding=denoise_finding,
            audio_reason=audio_tiebreak_reason if audio_tiebreak_applied else "",
            picture_leader_confidence=picture_leader_conf,
            picture_basis=confidence_basis,
        )

        elapsed = time.time() - start_time
        self._update_progress(100, f"Complete in {elapsed:.1f}s")

        hdr_warnings = self._get_hdr_warnings(aggregated_v1, aggregated_v2, metadata1, metadata2)
        if self._hdr_analysis_mode_note and "partial" in self._hdr_analysis_mode_note.lower():
            hdr_warnings = [self._hdr_analysis_mode_note] + hdr_warnings

        # No decision-engine result means the engine was skipped or a metadata rule was
        # demoted to an annotation: the verdict then rests on the measured axis scores.
        # An empty stage left the report with no explanation of how the winner was chosen.
        effective_decision_stage = decision_result.decision_stage if decision_result else "axis_scoring"
        effective_decision_reasons = [r.value for r in decision_result.reasons] if decision_result else []
        effective_hard_rule = decision_result.hard_rule_triggered or "" if decision_result else ""
        effective_conf_reason = decision_result.confidence_reason if decision_result else ""
        if audio_tiebreak_applied:
            effective_decision_stage = "audio_tie_break"
            effective_decision_reasons = ["AUDIO_QUALITY"]
            effective_hard_rule = ""
            effective_conf_reason = (
                f"{effective_conf_reason} | {audio_tiebreak_reason}"
                if effective_conf_reason else audio_tiebreak_reason
            )
        if is_equivalent:
            # Avoid contradictory "tie + tie_break/hard_rule" messaging in UI/N-way logs.
            effective_decision_stage = "equivalence_override"
            effective_decision_reasons = []
            effective_hard_rule = ""

        if hdr_assessment and hdr_assessment.get('sdr_vs_hdr'):
            notes = [n for n in axis_result.confidence_notes if 'demoted' in str(n).lower()]
            how = effective_hard_rule or effective_decision_stage
            settled = (f"decided by {how}" if winner in ('video1', 'video2')
                       else f"nothing decided it, because {picture_words(confidence_basis, v1_wins, v2_wins)}")
            hdr_assessment['decision'] = (
                settled + (" | " + " | ".join(notes) if notes else "")
                + (f" | label rules set aside because of the measurements: {', '.join(self._hdr_rule_skips())}"
                   if self._hdr_rule_skips() else ""))

        return EnhancedComparisonResult(
            winner=winner, confidence=confidence,
            video1_score=v1_score, video2_score=v2_score,
            video1_wins=v1_wins, video2_wins=v2_wins, ties=ties,
            video1_metadata=metadata1, video2_metadata=metadata2,
            metrics=metrics, per_frame_analysis=per_frame_results,
            axis_results=axis_result.axis_results,
            scene_analysis=axis_result.scene_analysis,
            alignment_confidence=alignment.confidence,
            alignment_method=alignment.method,
            sample_adequacy={
                'samples_per_hour': round(samples_per_hour_actual, 2),
                'target_samples_per_hour': float(target_sph),
                'adequacy': round(sample_adequacy, 3),
                'duration_hours': round(duration_hours, 3),
                'frames_compared': analyzed_pairs,
                'band_distribution': band_distribution,
                'brightness_coverage_ok': coverage_ok,
                'coverage_notes': coverage_notes,
            },
            denoise_finding=denoise_finding,
            confidence_notes=axis_result.confidence_notes,
            category_scores=category_scores,
            frames_compared=analyzed_pairs, elapsed_seconds=elapsed,
            analysis_mode='full_resolution' if self.use_full_resolution else 'optimized',
            summary=summary, detailed_explanation=detailed,
            strengths_v1=axis_result.strengths_v1,
            strengths_v2=axis_result.strengths_v2,
            trade_offs=axis_result.trade_offs,
            hdr_warnings=hdr_warnings,
            hdr_analysis_mode=hdr_analysis_mode,
            decision_stage=effective_decision_stage,
            decision_reasons=effective_decision_reasons,
            hard_rule_applied=effective_hard_rule,
            decision_confidence_reason=effective_conf_reason,
            dv_comparison=dv_comparison if dv_comparison else None,
            dv_report=dv_report if dv_report else None,
            hdr_assessment=hdr_assessment if hdr_assessment else None,
            is_equivalent=is_equivalent, equivalence_reason=equivalence_reason,
            classification=classification,
            score_calculation=score_calculation,
            confidence_basis=confidence_basis,
            confidence_meaning=confidence_meaning,
            picture_leader=picture_leader,
            picture_leader_confidence=picture_leader_conf,
            measured_at=self._measured_at(),
            picture_facts=self._picture_facts(metadata1, metadata2, per_frame_results),
            match_warning=PARTLY_MATCHED_TEXT if align_cap is not None and winner in ('video1', 'video2') else None,
        )
    
    @staticmethod
    def _picture_facts(metadata1, metadata2, per_frame_results) -> Dict[str, Any]:
        """``{"seconds": [a, b], "frames": [a, b], "brightness": [a, b]}`` (see ``picture_facts`` of the result)."""
        frames = [int(getattr(m, 'frame_count', 0) or 0) or None for m in (metadata1, metadata2)]
        rates = [float(getattr(m, 'fps', 0) or 0) for m in (metadata1, metadata2)]
        luma = [fr.metrics['mean_luma'] for fr in per_frame_results if 'mean_luma' in fr.metrics]
        return {"seconds": [round(n / r, 1) if n and r > 0 else None for n, r in zip(frames, rates)], "frames": frames,
                "brightness": [round(float(np.mean([v[i] for v in luma])), 2) for i in (0, 1)] if luma else [None, None]}

    @staticmethod
    def _dedupe_frame_pairs(frame_pairs: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        """Keep the first occurrence of every frame: no frame may appear in two pairs."""
        seen1: set = set()
        seen2: set = set()
        unique: List[Tuple[int, int]] = []
        for idx1, idx2 in frame_pairs:
            if idx1 in seen1 or idx2 in seen2:
                continue
            seen1.add(idx1)
            seen2.add(idx2)
            unique.append((idx1, idx2))
        return unique

    def _find_ffmpeg(self) -> Optional[str]:
        """Locate the FFmpeg binary on the system."""
        return find_ffmpeg(prefer_cuda=True, prefer_libvmaf=False)

    def _check_cuda_available(self, ffmpeg: str) -> bool:
        """Check and cache FFmpeg CUDA hardware decode availability."""
        import subprocess
        cached = getattr(self, '_ffmpeg_cuda_available', None)
        if cached is not None:
            return cached
        try:
            result = run_bounded(
                [ffmpeg, '-hwaccels'], capture_output=True, text=True, timeout=2,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
            )
            available = 'cuda' in result.stdout.lower()
        except Exception:
            available = False
        self._ffmpeg_cuda_available = available
        if available:
            self.logger.info("⚡ CUDA hardware decode available - using GPU acceleration")
        else:
            self.logger.info("   CPU decode only (CUDA not available)")
        return available

    @staticmethod
    def _build_ffmpeg_cmd(ffmpeg: str, timestamp: float, video_path, output_path: str,
                          codec_type: str, cuda: bool, dolby_vision: bool,
                          video_stream: str) -> list:
        """Build an FFmpeg frame-extraction command with optional CUDA / DV flags."""
        cmd = [ffmpeg, "-hide_banner", "-loglevel", "error"]
        if cuda and codec_type in ('h264', 'hevc'):
            cmd += ['-hwaccel', 'cuda', '-c:v', f'{codec_type}_cuvid']
        cmd += ['-ss', str(timestamp), '-i', str(video_path)]
        if dolby_vision:
            cmd += ['-map', video_stream, '-pix_fmt', 'rgb24']
        cmd += ['-vframes', '1', '-y', output_path]
        return cmd

    @staticmethod
    def _run_ffmpeg_cmd(cmd, timeout_s):
        """Run an ffmpeg command and return the decoded frame or None."""
        import subprocess
        run_bounded(
            cmd, capture_output=True, timeout=timeout_s,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
        )
        out = cmd[-1]  # output_path is always last arg
        if os.path.exists(out) and os.path.getsize(out) > 0:
            frame = cv2.imread(out, cv2.IMREAD_COLOR)
            if frame is not None:
                return frame
        return None

    def _ffmpeg_input_for(self, video_path):
        try:
            vp = Path(video_path).resolve()
            if self.ffmpeg_input1 and vp == self.video1_path.resolve():
                return self.ffmpeg_input1
            if self.ffmpeg_input2 and vp == self.video2_path.resolve():
                return self.ffmpeg_input2
        except Exception:
            pass
        return video_path

    def _extract_single_frame(self, idx, fps, temp_dir, video_path, ffmpeg,
                               codec_type, use_cuda, is_dv):
        """Extract a single frame using FFmpeg (runs in thread pool)."""
        cancel_event = getattr(self, 'cancel_event', None)
        if cancel_event is not None and cancel_event.is_set():
            return idx, None  # cancelled: skip spawning another ffmpeg process
        timestamp = idx / fps
        output_path = os.path.join(temp_dir, f"frame_{idx}.png")
        ffmpeg_input = self._ffmpeg_input_for(video_path)
        try:
            cmd = self._build_ffmpeg_cmd(
                ffmpeg, timestamp, ffmpeg_input, output_path,
                codec_type, use_cuda, is_dv, self.FFMPEG_VIDEO_STREAM
            )
            frame = self._run_ffmpeg_cmd(cmd, 10.0)
            if frame is not None:
                return idx, frame
            # CPU fallback whenever the CUDA/cuvid attempt produced nothing. It used to be
            # DV-only, so any other file whose codec the (path-guessed) cuvid decoder
            # could not handle - e.g. an H.264 4K encode - lost every frame here.
            if use_cuda:
                cmd_cpu = self._build_ffmpeg_cmd(
                    ffmpeg, timestamp, ffmpeg_input, output_path,
                    codec_type, False, is_dv, self.FFMPEG_VIDEO_STREAM
                )
                frame = self._run_ffmpeg_cmd(cmd_cpu, 20.0)
                if frame is not None:
                    return idx, frame
        except Exception:
            pass
        return idx, None

    @staticmethod
    def _decode_hints(video_path, codec_family: Optional[str] = None,
                      hdr_format: Optional[str] = None) -> Tuple[Optional[str], bool]:
        """
        Pick (cuvid codec, is_dolby_vision) for a file.

        Uses the probed metadata when we have it. The legacy fallback guessed from the
        file PATH ('DV' / 'AVC' / 'H.264' anywhere in it), so a folder called "DVD rips"
        or "Advanced" made every file DV, and an H.264 4K encode named without 'AVC' was
        sent to hevc_cuvid.
        """
        if codec_family is not None or hdr_format is not None:
            family = (codec_family or '').upper()
            if 'HEVC' in family or '265' in family:
                codec_type: Optional[str] = 'hevc'
            elif 'AVC' in family or '264' in family:
                codec_type = 'h264'
            else:
                codec_type = None  # AV1 / VP9 / MPEG-2 ...: no cuvid decoder is selected
            return codec_type, 'DOLBY' in (hdr_format or '').upper()
        upper = str(video_path).upper()
        is_dv = 'DV' in upper or 'DOLBY' in upper
        codec_type = 'h264' if ('H.264' in upper or 'AVC' in upper) else 'hevc'
        return codec_type, is_dv

    def _extract_frames_ffmpeg(self, video_path: Path, frame_indices: List[int], fps: float,
                               codec_family: Optional[str] = None,
                               hdr_format: Optional[str] = None) -> Dict[int, np.ndarray]:
        """Extract multiple frames using FFmpeg (faster than cv2 for HEVC/4K)."""
        import subprocess
        import tempfile
        from concurrent.futures import ThreadPoolExecutor, as_completed

        frames: Dict[int, np.ndarray] = {}
        ffmpeg = self._find_ffmpeg()
        if not ffmpeg:
            self.logger.warning("FFmpeg not found, falling back to OpenCV")
            return frames

        codec_type, is_dv = self._decode_hints(video_path, codec_family, hdr_format)
        use_cuda = self._check_cuda_available(ffmpeg)
        temp_dir = tempfile.mkdtemp()

        if is_dv:
            max_workers = 3
        elif use_cuda:
            max_workers = 6
        else:
            max_workers = 2
        if use_cuda:
            self.logger.debug(f"⚡ Using CUDA hardware decode ({max_workers} parallel workers)")

        try:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {
                    executor.submit(
                        self._extract_single_frame, idx, fps, temp_dir,
                        video_path, ffmpeg, codec_type, use_cuda, is_dv
                    ): idx
                    for idx in frame_indices
                }
                for future in as_completed(futures):
                    try:
                        idx, frame = future.result()
                        if frame is not None:
                            frames[idx] = frame
                    except Exception:
                        pass
        finally:
            try:
                import shutil as sh
                sh.rmtree(temp_dir, ignore_errors=True)
            except Exception:
                pass

        return frames
    
    def _analyze_frame_pairs(
        self,
        frame_pairs: List[Tuple[int, int]],
        metadata1: VideoMetadata,
        metadata2: VideoMetadata
    ) -> Tuple[List[FramePairAnalysis], Dict, Dict]:
        """
        Analyze all frame pairs with all metrics.
        
        Returns:
            Tuple of (per_frame_results, grain_v1, grain_v2)
            grain_v1/v2 are used for film grain detection in axis scoring (Fix A)
        
        Uses streaming mode if enabled and available, otherwise uses bulk FFmpeg extraction.
        """
        # Use streaming if enabled and available
        if self.use_streaming and STREAMING_AVAILABLE:
            return self._analyze_frame_pairs_streaming(frame_pairs, metadata1, metadata2)

        if os.getenv("FFMPEG_STREAMING_ANALYSIS") == "1":
            return self._analyze_frame_pairs_ffmpeg_streamed(frame_pairs, metadata1, metadata2)
        
        # Default: bulk extraction
        return self._analyze_frame_pairs_bulk(frame_pairs, metadata1, metadata2)

    def _analyze_frame_pairs_ffmpeg_streamed(
        self,
        frame_pairs: List[Tuple[int, int]],
        metadata1: VideoMetadata,
        metadata2: VideoMetadata
    ) -> Tuple[List[FramePairAnalysis], Dict, Dict]:
        """Analyze frame pairs using per-frame FFmpeg extraction to reduce memory."""
        import tempfile

        results: List[FramePairAnalysis] = []
        max_dim = None if self.use_full_resolution else 1080
        self.logger.info("📐 Using FFmpeg streamed analysis (memory-safe)")

        ffmpeg = self._find_ffmpeg()
        if not ffmpeg:
            self.logger.warning("FFmpeg not found, falling back to bulk analysis")
            return self._analyze_frame_pairs_bulk(frame_pairs, metadata1, metadata2)

        codec1, is_dv1 = self._decode_hints(self.video1_path, metadata1.codec_family, metadata1.hdr_format)
        codec2, is_dv2 = self._decode_hints(self.video2_path, metadata2.codec_family, metadata2.hdr_format)
        use_cuda = self._check_cuda_available(ffmpeg)

        # Downscaled copies kept for the per-frame grain/texture statistics (these analyse at
        # <=720p anyway). Motion/judder/blend no longer use them - see _collect_temporal_bursts.
        temporal_w = int(os.getenv("TEMPORAL_DOWNSCALE_W", "1280") or "1280")
        temporal_h = int(os.getenv("TEMPORAL_DOWNSCALE_H", "720") or "720")
        frames1_sequence: List[np.ndarray] = []
        frames2_sequence: List[np.ndarray] = []

        with tempfile.TemporaryDirectory() as temp_dir:
            self._update_progress(15, "Reading frames with FFmpeg (streamed)...")
            for i, (idx1, idx2) in enumerate(frame_pairs):
                self._check_cancelled()
                _, f1 = self._extract_single_frame(idx1, metadata1.fps, temp_dir, self.video1_path, ffmpeg, codec1, use_cuda, is_dv1)
                _, f2 = self._extract_single_frame(idx2, metadata2.fps, temp_dir, self.video2_path, ffmpeg, codec2, use_cuda, is_dv2)
                if f1 is None or f2 is None:
                    continue
                if max_dim:
                    f1 = self._downscale_if_needed(f1, max_dim)
                    f2 = self._downscale_if_needed(f2, max_dim)

                # Store downscaled copies for temporal metrics (memory-safe)
                try:
                    f1_small = cv2.resize(self._to_common_domain(f1, 1), (temporal_w, temporal_h), interpolation=cv2.INTER_AREA)
                    f2_small = cv2.resize(self._to_common_domain(f2, 2), (temporal_w, temporal_h), interpolation=cv2.INTER_AREA)
                    frames1_sequence.append(f1_small)
                    frames2_sequence.append(f2_small)
                except Exception:
                    pass

                ns1 = self.neural_iqa.score_frame(self._to_common_domain(f1, 1))
                ns2 = self.neural_iqa.score_frame(self._to_common_domain(f2, 2))
                metrics = self._analyze_single_pair(
                    f1, f2, metadata1, metadata2, precomputed_neural=(ns1, ns2)
                )
                results.append(
                    FramePairAnalysis(
                        frame_index_v1=idx1,
                        frame_index_v2=idx2,
                        timestamp=idx1 / metadata1.fps,
                        scene_category=self._classify_scene(f1),
                        metrics=metrics,
                    )
                )
                pct = 25 + int(((i + 1) / len(frame_pairs)) * 60)
                self._update_progress(pct, f"Analyzed {i+1}/{len(frame_pairs)} frame pairs...")

        results.sort(key=lambda x: x.frame_index_v1)

        grain_v1 = {}
        grain_v2 = {}
        if len(frames1_sequence) >= 5:
            self.logger.info("ℹ️ Temporal metrics computed on downscaled frames to reduce memory")
            grain_v1, grain_v2 = self._add_temporal_metrics(
                results, frames1_sequence, frames2_sequence, metadata1, metadata2)

        return results, grain_v1, grain_v2
    
    def _analyze_frame_pairs_streaming(
        self,
        frame_pairs: List[Tuple[int, int]],
        metadata1: VideoMetadata,
        metadata2: VideoMetadata
    ) -> Tuple[List[FramePairAnalysis], Dict, Dict]:
        """
        Analyze frame pairs using streaming (memory-efficient).
        
        Loads frames on-demand instead of extracting all at once.
        """
        self.logger.info("🌊 Using STREAMING mode for frame analysis")
        results = []
        
        # Determine analysis resolution
        if self.use_full_resolution:
            max_dim = None
            self.logger.info("📐 Using FULL RESOLUTION analysis")
        else:
            max_dim = 1080
            self.logger.info("📐 Using 1080p analysis resolution")
        
        # Frames kept for the per-frame grain/texture statistics (limited buffer). Keep an
        # evenly spread subset of the whole run instead of "the last 10", which biased
        # those statistics toward the closing minutes. (Motion/judder/blend do not use
        # these frames at all any more - they read their own consecutive-frame bursts.)
        frames1_sequence = []
        frames2_sequence = []
        MAX_SEQUENCE_FRAMES = 10
        keep_positions = set(self._evenly_spaced_positions(len(frame_pairs), MAX_SEQUENCE_FRAMES))

        # Initialize streaming generators
        indices1 = [idx1 for idx1, idx2 in frame_pairs]
        indices2 = [idx2 for idx1, idx2 in frame_pairs]
        
        # Video 2's picture is read by the presentation time of video 1's picture (see _stream_frame_pairs).
        sampler_offsets = getattr(getattr(self, 'smart_sampler', None), 'last_pair_time_offsets', None) or {}
        self._stream_pair_offsets = [sampler_offsets.get((idx1, idx2)) for idx1, idx2 in frame_pairs]
        if frame_pairs and all(o is None for o in self._stream_pair_offsets):
            self.logger.info("No picture times known for these pairs; video 2 pictures are read by frame number")
        if self._frames_unevenly_timed(metadata1) or self._frames_unevenly_timed(metadata2):
            self._pair_by_picture(indices1, indices2)

        gen1 = VideoFrameGenerator(str(self.video1_path), indices1)
        gen2 = VideoFrameGenerator(str(self.video2_path), indices2)

        # Pre-compute neural IQA for all frames (batched for efficiency)
        try:
            self._update_progress(15, "Pre-computing neural IQA scores...")
            neural_scores = self._batch_neural_iqa_streaming(gen1, gen2, len(frame_pairs))
        finally:
            gen1.close()
            gen2.close()

        # Reset generators
        gen1 = VideoFrameGenerator(str(self.video1_path), indices1)
        gen2 = VideoFrameGenerator(str(self.video2_path), indices2)

        # Process frame pairs in streaming fashion
        frame_index = 0
        try:
            for pair_index, (frame1_info, frame2_info) in enumerate(self._stream_frame_pairs(gen1, gen2)):
                frame1 = frame1_info.frame
                frame2 = frame2_info.frame

                if frame1 is None or frame2 is None:
                    continue

                # Optional downscaling
                if max_dim:
                    frame1 = self._downscale_if_needed(frame1, max_dim)
                    frame2 = self._downscale_if_needed(frame2, max_dim)

                # Pre-computed neural scores are keyed by the PAIR position - the same
                # enumerate() index _batch_neural_iqa_streaming used. This loop used to
                # key them by a counter that only advanced on successfully decoded
                # pairs, so after any undecodable pair every later frame received the
                # previous pair's NIMA score (and a missing one became 50.0, i.e. 500
                # after the x10 rescale). A missing score is NaN = "unavailable", which
                # the aggregator drops instead of scoring.
                neural_score = neural_scores.get(pair_index, (float('nan'), float('nan')))

                # Analyze frame pair
                metrics = self._analyze_single_pair(
                    frame1, frame2, metadata1, metadata2, precomputed_neural=neural_score
                )

                result = FramePairAnalysis(
                    frame_index_v1=frame1_info.index,
                    frame_index_v2=frame2_info.index,
                    timestamp=frame1_info.timestamp,
                    scene_category='unknown',  # Could be enriched with smart sampling data
                    metrics=metrics,
                    pts_v1=getattr(frame1_info, 'pts', None),
                    pts_v2=getattr(frame2_info, 'pts', None),
                )
                results.append(result)

                if pair_index in keep_positions:
                    frames1_sequence.append(self._to_common_domain(frame1, 1))
                    frames2_sequence.append(self._to_common_domain(frame2, 2))

                # Update progress
                frame_index += 1
                pct = 25 + int((frame_index / len(frame_pairs)) * 60)
                self._update_progress(pct, f"Analyzed {frame_index}/{len(frame_pairs)} frame pairs (streaming)...")
        finally:
            # Always release the VideoCapture handles (errors and cancellation included)
            gen1.close()
            gen2.close()
        
        # Add temporal metrics from sequence
        grain_v1 = {}
        grain_v2 = {}
        if len(frames1_sequence) >= 5:
            grain_v1, grain_v2 = self._add_temporal_metrics(
                results, frames1_sequence, frames2_sequence, metadata1, metadata2)
        
        return results, grain_v1, grain_v2

    STEADY_RATES = (24000 / 1001, 24.0, 25.0, 30000 / 1001, 30.0, 50.0, 60000 / 1001, 60.0)
    UNEVEN_RATE = (2e-6, 1e-4)           # relative: this far beside a steady rate means a few frames are timed oddly
    PICTURE_REACH = 2                    # frames looked at either side
    PICTURE_CLEARLY_CLOSER = 0.6         # a neighbour is the same picture when its difference is under this share

    @classmethod
    def _frames_unevenly_timed(cls, metadata) -> bool:
        """True when not every frame of the file is shown equally long (one long frame is enough)."""
        fps = float(getattr(metadata, 'fps', 0) or 0)
        beside = min(abs(fps / rate - 1) for rate in cls.STEADY_RATES)
        return getattr(metadata, 'fps_mode', None) == 'vfr' or cls.UNEVEN_RATE[0] < beside < cls.UNEVEN_RATE[1]

    def _pair_by_picture(self, indices1, indices2) -> None:
        """Settle each pair on the picture of video 2 that shows the same moment, for files with oddly timed frames.

        One frame shown twice as long moves every later frame by one. Neither time nor frame number then finds the same
        picture all the way through: an Avatar .mp4 was compared one frame beside its own .mkv twin. Only a neighbour
        that is clearly closer is taken; in a still scene the pair stays as it was.
        """
        areas = getattr(self, '_picture_rect', None) or {}
        reach, moved = self.PICTURE_REACH, 0
        gen1 = VideoFrameGenerator(str(self.video1_path), indices1)
        gen2 = VideoFrameGenerator(str(self.video2_path), indices2)
        try:
            for k, (i1, i2) in enumerate(zip(indices1, indices2)):
                self._check_cancelled()
                one, offset = gen1.read_nearest(i1), self._stream_pair_offsets[k]
                if one.frame is None or one.pts is None:
                    continue
                around = gen2.read_around(i2, None if offset is None else one.pts + offset, reach)
                if not around:
                    continue
                wanted = SmartSampler._frame_signature(one.frame, area=areas.get(1))
                apart = [1.0 - SmartSampler._signature_similarity(wanted, SmartSampler._frame_signature(f.frame, area=areas.get(2)))
                         for f in around]
                best = int(np.argmin(apart))
                if apart[best] < self.PICTURE_CLEARLY_CLOSER * apart[reach]:
                    self._stream_pair_offsets[k] = around[best].pts - one.pts
                    moved += 1
        finally:
            gen1.close()
            gen2.close()
        self.logger.info(f"Some frames are timed unevenly: {moved} of {len(indices1)} pairs moved to the matching picture")

    def _stream_frame_pairs(self, gen1, gen2):
        """
        Yield (video1 frame, video2 frame) for each sampled pair, matched by presentation time.

        Video 1's picture is read at its index. Video 2's picture is the one shown nearest the time of video 1's
        picture (plus the sampler's alignment offset), with video 2's index only as the seek hint. Reading both by
        index paired pictures one frame apart when a container states a slightly wrong average frame rate.
        Pairs matched by frame number (same frames at a different speed), pictures without a timestamp, and
        readers without ``read_nearest`` keep plain index reads.
        """
        offsets = getattr(self, '_stream_pair_offsets', None) or []
        indices2 = getattr(gen2, 'frame_indices', None)
        by_time = hasattr(gen2, 'read_nearest') and indices2 is not None
        for k, info1 in enumerate(gen1):
            if by_time:
                if k >= len(indices2):
                    return
                offset = offsets[k] if k < len(offsets) else None
                pts1 = getattr(info1, 'pts', None)
                target = pts1 + offset if (offset is not None and pts1 is not None) else None
                info2 = gen2.read_nearest(indices2[k], target)
            else:
                try:
                    info2 = next(gen2)
                except StopIteration:
                    return
            yield info1, info2

    def _batch_neural_iqa_streaming(
        self,
        gen1: 'VideoFrameGenerator',
        gen2: 'VideoFrameGenerator',
        _total_frames: int
    ) -> Dict[int, Tuple[float, float]]:
        """Batch compute neural IQA scores for all frames."""
        neural_scores = {}

        try:
            for idx, (frame1_info, frame2_info) in enumerate(self._stream_frame_pairs(gen1, gen2)):
                self._check_cancelled()
                if frame1_info.frame is None or frame2_info.frame is None:
                    continue

                # Downscale for neural IQA
                f1 = self._to_common_domain(self._downscale_if_needed(frame1_info.frame, 512), 1)
                f2 = self._to_common_domain(self._downscale_if_needed(frame2_info.frame, 512), 2)

                score1 = self.neural_iqa.score_frame(f1)
                score2 = self.neural_iqa.score_frame(f2)

                neural_scores[idx] = (score1, score2)
        except ComparisonCancelled:
            raise
        except Exception as e:
            self.logger.warning(f"Neural IQA streaming failed: {e}")
        
        return neural_scores
    
    def _opencv_fallback_frames(self, video_path: Path, missing_indices: set,
                                 frames_dict: Dict[int, np.ndarray]) -> None:
        """Fill missing frames using OpenCV fallback."""
        if not missing_indices:
            return
        with suppress_stderr():
            cap = cv2.VideoCapture(str(video_path))
        try:
            for idx in missing_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if ret and frame is not None:
                    frames_dict[idx] = frame
        finally:
            cap.release()

    def _build_frame_data(self, frame_pairs, frames1_dict, frames2_dict, max_dim):
        """Pair extracted frames and optionally downscale."""
        frame_data = []
        frames1_seq, frames2_seq = [], []
        for idx1, idx2 in frame_pairs:
            f1, f2 = frames1_dict.get(idx1), frames2_dict.get(idx2)
            if f1 is None or f2 is None:
                continue
            if max_dim:
                f1 = self._downscale_if_needed(f1, max_dim)
                f2 = self._downscale_if_needed(f2, max_dim)
            frame_data.append((idx1, idx2, f1, f2))
            frames1_seq.append(self._to_common_domain(f1, 1))
            frames2_seq.append(self._to_common_domain(f2, 2))
        return frame_data, frames1_seq, frames2_seq

    def _classify_scene(self, frame: np.ndarray) -> str:
        """
        Classify a frame by mean luma using the canonical bands.

        Previously this had its own 3-band thresholds (dark < 50, bright > 200) that
        disagreed with both the sampler's and the scorer's, so the same frame could be
        labelled differently depending on which code path asked.
        """
        brightness = float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())
        return brightness_bands.classify(brightness)

    def _analyze_frame_pairs_bulk(
        self,
        frame_pairs: List[Tuple[int, int]],
        metadata1: VideoMetadata,
        metadata2: VideoMetadata
    ) -> Tuple[List[FramePairAnalysis], Dict, Dict]:
        """Analyze all frame pairs with all metrics (bulk extraction)."""
        results = []
        max_dim = None if self.use_full_resolution else 1080
        self.logger.info(f"📐 Using {'FULL RESOLUTION' if self.use_full_resolution else '1080p'} analysis")
        
        # Phase 1: Extract frames via FFmpeg
        self._update_progress(15, "Reading frames with FFmpeg...")
        indices1 = [idx1 for idx1, _ in frame_pairs]
        indices2 = [idx2 for _, idx2 in frame_pairs]
        
        self.logger.info(f"📷 Extracting {len(indices1)} frames from each video...")
        t_start = time.time()
        frames1_dict = self._extract_frames_ffmpeg(
            self.video1_path, indices1, metadata1.fps, metadata1.codec_family, metadata1.hdr_format)
        frames2_dict = self._extract_frames_ffmpeg(
            self.video2_path, indices2, metadata2.fps, metadata2.codec_family, metadata2.hdr_format)
        self.logger.info(f"⚡ FFmpeg extracted {len(frames1_dict)}+{len(frames2_dict)} frames in {time.time()-t_start:.1f}s")
        self._check_cancelled()

        # Fallback for missing frames
        self._opencv_fallback_frames(self.video1_path, set(indices1) - set(frames1_dict.keys()), frames1_dict)
        self._opencv_fallback_frames(self.video2_path, set(indices2) - set(frames2_dict.keys()), frames2_dict)
        
        frame_data, frames1_sequence, frames2_sequence = self._build_frame_data(
            frame_pairs, frames1_dict, frames2_dict, max_dim)
        if not frame_data:
            self.logger.warning("No valid frame pairs decoded; returning empty analysis.")
            return results, {}, {}
        
        # Phase 2: Batch Neural IQA scoring
        self._update_progress(20, "Running batch Neural IQA scoring...")
        all_frames1 = [d[2] for d in frame_data]
        all_frames2 = [d[3] for d in frame_data]
        self._batch_neural_scores = {
            'v1': self.neural_iqa.score_frames_batch([self._to_common_domain(f, 1) for f in all_frames1]),
            'v2': self.neural_iqa.score_frames_batch([self._to_common_domain(f, 2) for f in all_frames2])
        }
        
        # Phase 3: Parallel frame analysis
        self._update_progress(25, f"Analyzing {len(frame_data)} frame pairs...")
        
        def analyze_frame_pair(args):
            idx, (idx1, idx2, frame1, frame2) = args
            self._check_cancelled()
            ns1 = self._batch_neural_scores['v1'][idx] if idx < len(self._batch_neural_scores['v1']) else float('nan')
            ns2 = self._batch_neural_scores['v2'][idx] if idx < len(self._batch_neural_scores['v2']) else float('nan')
            metrics = self._analyze_single_pair(
                frame1, frame2, metadata1, metadata2, precomputed_neural=(ns1, ns2))
            return FramePairAnalysis(
                frame_index_v1=idx1, frame_index_v2=idx2,
                timestamp=idx1 / metadata1.fps,
                scene_category=self._classify_scene(frame1),
                metrics=metrics)
        
        max_workers = max(1, min(4, len(frame_data)))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(analyze_frame_pair, (i, d)): i for i, d in enumerate(frame_data)}
            completed = 0
            try:
                for future in as_completed(futures):
                    try:
                        results.append(future.result())
                        completed += 1
                        pct = 25 + int((completed / len(frame_data)) * 60)
                        self._update_progress(pct, f"Analyzed {completed}/{len(frame_data)} frame pairs...")
                    except ComparisonCancelled:
                        raise
                    except Exception as e:
                        self.logger.warning(f"Frame analysis failed: {e}")
            except ComparisonCancelled:
                # Don't let the executor drain the whole queue before we can stop.
                for pending in futures:
                    pending.cancel()
                raise
        
        results.sort(key=lambda x: x.frame_index_v1)
        
        # Phase 4: Temporal metrics
        grain_v1 = {}
        grain_v2 = {}
        if len(frames1_sequence) >= 5:
            grain_v1, grain_v2 = self._add_temporal_metrics(
                results, frames1_sequence, frames2_sequence, metadata1, metadata2)
        
        return results, grain_v1, grain_v2
    
    @staticmethod
    def _calc_ssim(gray1: np.ndarray, gray2: np.ndarray) -> Tuple[float, float]:
        """Calculate SSIM between two matched-resolution grayscale frames."""
        try:
            if gray1.shape == gray2.shape:
                if SKIMAGE_SSIM_AVAILABLE and ssim is not None:
                    ssim_scaled = ssim(gray1, gray2, data_range=255) * 100
                else:
                    # Fallback keeps comparator operational when scikit-image is unavailable
                    ssim_scaled = cv2.quality.QualitySSIM_compute(gray1, gray2)[0][0] * 100
                return (ssim_scaled, ssim_scaled)
        except Exception:
            logger.debug("SSIM computation failed", exc_info=True)
        # NaN means "unavailable" so the aggregator can exclude it. Returning 50.0 here
        # used to make an uncomputed metric look like a legitimate dead heat.
        return (float('nan'), float('nan'))

    # pytorch_msssim asserts min(H, W) > (win_size - 1) * 2**4 == 160 for its 5 scales.
    _MS_SSIM_MIN_SIDE = 161

    @staticmethod
    def _calc_ms_ssim(gray1: np.ndarray, gray2: np.ndarray) -> Tuple[float, float]:
        """
        Calculate MS-SSIM (x100) between two matched-resolution grayscale frames.

        Needs pytorch_msssim and both sides >= 161 px (5 scales, 11px window). Runs on CUDA
        when available (falling back to CPU on CUDA OOM) and releases GPU memory afterwards.
        Returns (NaN, NaN) when unavailable or not computable.
        """
        try:
            if MSSSIM_AVAILABLE and gray1.shape == gray2.shape and gray1.ndim == 2:
                h, w = gray1.shape
                if h < EnhancedVideoComparator._MS_SSIM_MIN_SIDE or w < EnhancedVideoComparator._MS_SSIM_MIN_SIDE:
                    logger.debug("MS-SSIM skipped: frame %dx%d is below the %dpx minimum",
                                 w, h, EnhancedVideoComparator._MS_SSIM_MIN_SIDE)
                else:
                    # Normalise to [0, 1] by dtype so data_range=1.0 is always correct
                    # (uint8 -> /255, uint16 -> /65535, float assumed already in [0, 1]).
                    if gray1.dtype == np.uint8:
                        scale = 255.0
                    elif gray1.dtype == np.uint16:
                        scale = 65535.0
                    else:
                        scale = 1.0
                    a = np.ascontiguousarray(gray1, dtype=np.float32) / scale
                    b = np.ascontiguousarray(gray2, dtype=np.float32) / scale

                    use_cuda = torch.cuda.is_available()
                    for device in (("cuda", "cpu") if use_cuda else ("cpu",)):
                        t1 = t2 = None
                        try:
                            with torch.no_grad():
                                t1 = torch.from_numpy(a)[None, None].to(device)
                                t2 = torch.from_numpy(b)[None, None].to(device)
                                value = float(ms_ssim(t1, t2, data_range=1.0).item()) * 100.0
                            if np.isfinite(value):
                                return (value, value)
                            break
                        except RuntimeError as exc:
                            # CUDA OOM (or other device failure): retry once on CPU.
                            if device == "cuda":
                                logger.debug("MS-SSIM on CUDA failed (%s); retrying on CPU", exc)
                                continue
                            raise
                        finally:
                            del t1, t2
                            if device == "cuda":
                                torch.cuda.empty_cache()
        except Exception:
            logger.debug("MS-SSIM computation failed", exc_info=True)
        # NaN = unavailable (pytorch_msssim/torch not installed), not a tie.
        return (float('nan'), float('nan'))

    def _analyze_single_pair(
        self,
        frame1: np.ndarray,
        frame2: np.ndarray,
        metadata1: VideoMetadata,
        metadata2: VideoMetadata,
        precomputed_neural: Optional[Tuple[float, float]] = None
    ) -> Dict[str, Tuple[float, float]]:
        """
        Analyze a single frame pair with all metrics.
        
        Args:
            frame1: First frame (BGR)
            frame2: Second frame (BGR)
            metadata1: Metadata for video 1
            metadata2: Metadata for video 2
            precomputed_neural: Optional pre-computed neural IQA scores (score1, score2)
        
        Returns:
            Dict of metric_name -> (video1_value, video2_value)
        """
        metrics = {}

        # HDR pictures hold PQ / HLG code values, SDR pictures gamma code values: measuring them
        # side by side compares encodings, not pictures. Real peak luminance is measured on the
        # RAW frames; every other metric runs on frames mapped to one SDR-display domain
        # (identity when both sides use the same curve).
        raw1, raw2 = frame1, frame2
        self._record_hdr_stats(raw1, raw2)
        frame1 = self._to_common_domain(raw1, 1)
        frame2 = self._to_common_domain(raw2, 2)

        # Convert to grayscale (original resolution)
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        
        # ===== RESOLUTION-MATCHED DETAIL ANALYSIS =====
        # The detail checks need both pictures at one size. The picture with fewer pixels is resized to the other's
        # size, so the larger file keeps the detail it really has. Every other check uses each picture as it is.
        gray1_matched, gray2_matched = self._match_brightness(*self._match_resolution(gray1, gray2))
        if gray1.shape != gray2.shape:
            self._detail_size = (gray1_matched.shape[1], gray1_matched.shape[0])
            resized = gray2 if gray1.shape == gray1_matched.shape else gray1
            self._detail_resized_from = (resized.shape[1], resized.shape[0])
        
        # ===== DETAIL & SHARPNESS (at matched resolution) =====
        
        # Sharpness (Laplacian variance) - compare at matched resolution
        sharp1 = self._calc_sharpness(gray1_matched)
        sharp2 = self._calc_sharpness(gray2_matched)
        metrics['sharpness'] = (sharp1, sharp2)

        # Acutance (high-percentile edge slope): robust fine-detail discriminator.
        acu1 = self._calc_acutance(gray1_matched)
        acu2 = self._calc_acutance(gray2_matched)
        metrics['acutance'] = (acu1, acu2)
        
        # Edge preservation (Sobel) - compare at matched resolution
        edge1 = self._calc_edge_density(gray1_matched)
        edge2 = self._calc_edge_density(gray2_matched)
        metrics['edge_preservation'] = (edge1, edge2)
        
        # Detail variance - compare at matched resolution
        var1 = float(gray1_matched.var())
        var2 = float(gray2_matched.var())
        metrics['detail_variance'] = (var1, var2)
        
        # Halo detection (over-sharpening)
        halo1 = self.halo_detector.analyze_single_frame(frame1)
        halo2 = self.halo_detector.analyze_single_frame(frame2)
        metrics['halo_score'] = (halo1['halo_score'], halo2['halo_score'])
        
        # SSIM & MS-SSIM
        metrics['ssim'] = self._calc_ssim(gray1_matched, gray2_matched)
        metrics['ms_ssim'] = self._calc_ms_ssim(gray1_matched, gray2_matched)
        
        # ===== NOISE & ARTIFACTS =====
        
        # Texture/grain retained in flat areas, plus edge strength for context.
        # Together these expose denoising, which every existing "cleanliness" metric
        # (noise_level, blocking, compression_noise, piqe, brisque) instead rewards.
        metrics['texture_retention'] = (
            self._calc_texture_retention(gray1_matched),
            self._calc_texture_retention(gray2_matched),
        )
        metrics['edge_strength'] = (
            self._calc_edge_strength(gray1_matched),
            self._calc_edge_strength(gray2_matched),
        )

        # Noise level
        noise1 = self._calc_noise(gray1)
        noise2 = self._calc_noise(gray2)
        metrics['noise_level'] = (noise1, noise2)
        
        # Chroma noise
        chroma1 = self._calc_chroma_noise(frame1)
        chroma2 = self._calc_chroma_noise(frame2)
        metrics['chroma_noise'] = (chroma1, chroma2)
        
        # Blocking artifacts
        block1 = self._calc_blocking(gray1)
        block2 = self._calc_blocking(gray2)
        metrics['blocking'] = (block1, block2)
        
        # Banding
        band1 = self._calc_banding(gray1)
        band2 = self._calc_banding(gray2)
        metrics['banding'] = (band1, band2)
        
        # ===== NR-IQA METRICS =====
        
        # PIQE (lower is better)
        piqe1 = self.nriqa.calculate_piqe(frame1, metadata1.bit_depth)
        piqe2 = self.nriqa.calculate_piqe(frame2, metadata2.bit_depth)
        metrics['piqe'] = (piqe1, piqe2)
        
        # BRISQUE (lower is better)
        brisque1 = self.nriqa.calculate_brisque(frame1, metadata1.bit_depth)
        brisque2 = self.nriqa.calculate_brisque(frame2, metadata2.bit_depth)
        metrics['brisque'] = (brisque1, brisque2)
        
        # Neural IQA (NIMA aesthetic score, higher is better)
        # Use precomputed batch scores if available, otherwise compute individually
        if precomputed_neural is not None:
            nima1, nima2 = precomputed_neural
        else:
            nima1 = self.neural_iqa.score_frame(frame1)
            nima2 = self.neural_iqa.score_frame(frame2)
        # Scale from 1-10 to 0-100
        metrics['neural_iqa'] = (nima1 * 10, nima2 * 10)
        
        # ===== HDR & COLOR =====

        # Mean luma. Diagnostic only - deliberately NOT in METRIC_WEIGHTS, so the
        # aggregator ignores it for scoring. It exists because scene classification
        # needs real brightness: that binning previously used 'dynamic_range', which
        # is P99-P1 contrast, so a dark scene containing a bright lamp was filed as
        # "very_bright" and genuinely dark scenes were essentially unreachable.
        metrics['mean_luma'] = (float(np.mean(gray1)), float(np.mean(gray2)))

        # Dynamic range
        dr1 = self._calc_dynamic_range(gray1)
        dr2 = self._calc_dynamic_range(gray2)
        metrics['dynamic_range'] = (dr1, dr2)
        
        # Shadow detail
        shadow1 = self._calc_shadow_detail(gray1)
        shadow2 = self._calc_shadow_detail(gray2)
        metrics['shadow_detail'] = (shadow1, shadow2)
        
        # Highlight detail
        highlight1 = self._calc_highlight_detail(gray1)
        highlight2 = self._calc_highlight_detail(gray2)
        metrics['highlight_detail'] = (highlight1, highlight2)
        
        # HDR implementation quality (only for HDR content)
        # Analyze each video according to its format with full subscores
        hdr1_score = 50.0  # Neutral default for SDR
        hdr2_score = 50.0  # Neutral default for SDR
        hdr1_shadow = 50.0
        hdr2_shadow = 50.0
        hdr1_midtone = 50.0
        hdr2_midtone = 50.0
        hdr1_highlight = 50.0
        hdr2_highlight = 50.0
        
        if metadata1.hdr_format != "SDR":
            # Determine transfer function based on HDR format
            tf1 = 'hlg' if 'HLG' in metadata1.hdr_format.upper() else 'pq'
            hdr1 = self.hdr_analyzer.analyze_frame(raw1, tf1, metadata1.bit_depth)
            hdr1_score = max(0, min(100, hdr1.get('implementation_score', 50)))
            hdr1_shadow = max(0, min(100, hdr1.get('shadow_score', 50)))
            hdr1_midtone = max(0, min(100, hdr1.get('midtone_score', 50)))
            hdr1_highlight = max(0, min(100, hdr1.get('highlight_score', 50)))
        
        if metadata2.hdr_format != "SDR":
            tf2 = 'hlg' if 'HLG' in metadata2.hdr_format.upper() else 'pq'
            hdr2 = self.hdr_analyzer.analyze_frame(raw2, tf2, metadata2.bit_depth)
            hdr2_score = max(0, min(100, hdr2.get('implementation_score', 50)))
            hdr2_shadow = max(0, min(100, hdr2.get('shadow_score', 50)))
            hdr2_midtone = max(0, min(100, hdr2.get('midtone_score', 50)))
            hdr2_highlight = max(0, min(100, hdr2.get('highlight_score', 50)))
        
        metrics['hdr_implementation'] = (hdr1_score, hdr2_score)
        metrics['hdr_shadow_score'] = (hdr1_shadow, hdr2_shadow)
        metrics['hdr_midtone_score'] = (hdr1_midtone, hdr2_midtone)
        metrics['hdr_highlight_score'] = (hdr1_highlight, hdr2_highlight)
        
        # Color accuracy - use Delta-E comparison between matched frames
        # This compares how similar the colors are between the two encodes
        delta_e_result = self.color_analyzer.calculate_delta_e(frame1, frame2, sample_points=50)
        delta_e_mean = delta_e_result.get('mean', 0)
        
        # Convert Delta-E to a quality score (lower delta-e = more similar colors)
        # Delta-E < 1 = imperceptible, < 2 = just noticeable, > 10 = different
        # We want lower scores, so both videos get same score but inverted
        # Score = 100 - delta_e (capped at 0)
        color_similarity = max(0, 100 - delta_e_mean * 10)
        metrics['color_accuracy'] = (color_similarity, color_similarity)  # Same for both (relative metric)
        
        # Also add saturation as separate metric
        hsv1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2HSV)
        hsv2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2HSV)
        sat1 = float(hsv1[:, :, 1].mean())
        sat2 = float(hsv2[:, :, 1].mean())
        metrics['saturation'] = (sat1, sat2)
        
        return metrics
    
    # --- temporal metrics ----------------------------------------------------------
    # The sampled frame pairs sit minutes apart, so "frame N vs N+1" metrics (motion
    # integrity, judder, frame blending, grain temporal consistency) are meaningless on
    # them - they would measure scene changes. They are computed instead on short bursts
    # of genuinely consecutive frames read from BOTH videos at the same aligned positions,
    # and only inside each burst.
    TEMPORAL_BURST_POINTS = 8       # sample positions that get a burst
    TEMPORAL_BURST_FRAMES = 6       # consecutive frames per burst (5 frame-to-frame steps)
    TEMPORAL_MIN_BURSTS = 3         # fewer usable bursts -> temporal metrics are excluded
    TEMPORAL_BURST_WIDTH = 1280     # decode width for bursts (grain needs ~720p)
    TEMPORAL_MOTION_WIDTH = 640     # motion metrics run on a further-downscaled copy
    TEMPORAL_BURST_TIMEOUT_S = 90.0
    TEMPORAL_METRIC_NAMES = ('motion_integrity', 'temporal_consistency', 'frame_blending')

    @staticmethod
    def _evenly_spaced_positions(n: int, k: int) -> List[int]:
        """k deterministic, strictly increasing positions spread over range(n)."""
        if n <= 0 or k <= 0:
            return []
        if k >= n:
            return list(range(n))
        return sorted({int(round(p)) for p in np.linspace(0, n - 1, k)})

    @staticmethod
    def _burst_geometry(metadata, max_width: int) -> Tuple[int, int]:
        """Even (width, height) for a burst: at most max_width wide, source aspect ratio kept."""
        w = int(getattr(metadata, 'width', 0) or 0)
        h = int(getattr(metadata, 'height', 0) or 0)
        if w <= 0 or h <= 0:
            return max_width, int(round(max_width * 9 / 16 / 2.0)) * 2
        out_w = min(max_width, w)
        out_w -= out_w % 2
        out_h = int(round(out_w * h / float(w) / 2.0)) * 2
        return max(out_w, 2), max(out_h, 2)

    BURST_SEEK_MARGIN = 4          # frames decoded before the burst, so seek artefacts fall outside it

    def _stream_start_time(self, video_path) -> float:
        """Start time (s) of the first video stream, cached per file: frame N is at start + N / fps."""
        cache = self.__dict__.setdefault('_burst_start_times', {})
        key = str(video_path)
        if key in cache:
            return cache[key]
        start = 0.0
        try:
            import subprocess
            ffprobe = find_ffprobe()
            if ffprobe:
                p = run_bounded(
                    [ffprobe, '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=start_time',
                     '-of', 'csv=p=0', key],
                    capture_output=True, text=True, timeout=60, errors='replace',
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
                start = float((p.stdout or '').strip().split(',')[0])
        except Exception:
            start = 0.0
        cache[key] = start
        return start

    def _read_frame_burst(self, ffmpeg: str, video_path, start_idx: int, fps: float,
                          count: int, width: int, height: int,
                          anchor_s: Optional[float] = None) -> List[np.ndarray]:
        """
        Decode ``count`` consecutive frames starting just after frame ``start_idx`` (CPU, one
        ffmpeg call, raw frames over a pipe). Returns [] on any failure; may return fewer
        than ``count`` frames at the end of a file.

        The frames are chosen by their OWN timestamps, not by position in the output. After an input seek
        ffmpeg may emit stale or repeated frames first (an .mp4 with negative decode timestamps did it; a
        position-based "drop the first frame" fixed one case and missed another: at one position of a real
        remux the .mp4 had two stale frames while the .mkv of the same stream had none, so the two bursts
        differed in their first frame and the motion axis split the identical pictures by 5 points).
        A few frames before the burst are decoded with the original timestamps kept (-copyts); each frame's
        index is round((pts - start_time) * fps) and exactly start_idx + 1 .. start_idx + count are taken.
        If the timestamps cannot be read the old positional rule (drop the first of count + 1) is used.
        With ``anchor_s`` (the presentation time of the sampled picture, s from the stream start) the burst is
        the ``count`` pictures right after that picture, counted from its own timestamp: the frame-rate rounding
        of start_idx can then not shift one file's burst by a picture.
        """
        import re
        import subprocess
        fps = fps if fps and fps > 0 else 24.0
        start = self._stream_start_time(video_path)
        margin = int(self.BURST_SEEK_MARGIN)
        seek_s = (anchor_s - margin / fps) if anchor_s is not None else (start_idx - margin) / fps
        cmd = [
            ffmpeg, '-hide_banner', '-loglevel', 'info', '-nostdin', '-copyts',
            '-ss', f"{max(0.0, seek_s + start):.4f}", '-i', str(self._ffmpeg_input_for(video_path)),
            '-map', self.FFMPEG_VIDEO_STREAM, '-an', '-sn', '-frames:v', str(int(count) + 2 * margin + 2),
            '-vf', f'showinfo,scale={width}:{height}:flags=area', '-fps_mode', 'passthrough',
            '-pix_fmt', 'bgr24', '-f', 'rawvideo', '-',
        ]
        try:
            proc = run_bounded(
                cmd, capture_output=True, stdin=subprocess.DEVNULL,
                timeout=self.TEMPORAL_BURST_TIMEOUT_S,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
            )
        except Exception as exc:  # includes TimeoutExpired
            self.logger.debug(f"burst read failed at frame {start_idx}: {exc}")
            return []
        data = proc.stdout or b""
        frame_bytes = width * height * 3
        n = len(data) // frame_bytes
        frames = [
            np.frombuffer(data, dtype=np.uint8, count=frame_bytes, offset=i * frame_bytes).reshape(height, width, 3).copy()
            for i in range(n)
        ]
        pts = [float(t) for t in re.findall(r"pts_time:\s*(-?[\d.]+)", (proc.stderr or b"").decode('utf-8', 'replace'))]
        if n and len(pts) >= n:
            if anchor_s is not None:
                by_index = {int(start_idx) + int(round((t - start - anchor_s) * fps)): f for t, f in zip(pts[:n], frames)}
            else:
                by_index = {int(round((t - start) * fps)): f for t, f in zip(pts[:n], frames)}
            wanted = range(int(start_idx) + 1, int(start_idx) + int(count) + 1)
            if all(i in by_index for i in wanted):
                return [by_index[i] for i in wanted]
        # timestamps unusable (or the burst runs past the end of the file): positional rule. The burst starts
        # ``margin`` frames early, so skip those and the one seek-artefact candidate.
        return frames[margin + 1:margin + 1 + int(count)]

    def _collect_temporal_bursts(
        self,
        results: List[FramePairAnalysis],
        metadata1,
        metadata2,
    ) -> Tuple[List[List[np.ndarray]], List[List[np.ndarray]], str]:
        """
        Read aligned runs of consecutive frames from both videos.

        Returns (bursts1, bursts2, problem). The two lists are index-aligned (a burst is
        kept only if BOTH videos delivered the full run, so both are judged on identical
        content positions); ``problem`` is non-empty when fewer than TEMPORAL_MIN_BURSTS
        survived.
        """
        ffmpeg = self._find_ffmpeg()
        if not ffmpeg:
            return [], [], "FFmpeg not found"
        count = int(self.TEMPORAL_BURST_FRAMES)
        fps1 = getattr(metadata1, 'fps', 0) or 24.0
        fps2 = getattr(metadata2, 'fps', 0) or 24.0
        total1 = int(getattr(metadata1, 'frame_count', 0) or 0)
        total2 = int(getattr(metadata2, 'frame_count', 0) or 0)

        candidates = [
            r for r in sorted(results, key=lambda r: (r.frame_index_v1, r.frame_index_v2))
            if (not total1 or r.frame_index_v1 + count + 1 <= total1)
            and (not total2 or r.frame_index_v2 + count + 1 <= total2)
        ]
        positions = self._evenly_spaced_positions(len(candidates), int(self.TEMPORAL_BURST_POINTS))
        w1, h1 = self._burst_geometry(metadata1, self.TEMPORAL_BURST_WIDTH)
        w2, h2 = self._burst_geometry(metadata2, self.TEMPORAL_BURST_WIDTH)

        bursts1: List[List[np.ndarray]] = []
        bursts2: List[List[np.ndarray]] = []
        for pos in positions:
            self._check_cancelled()
            pair = candidates[pos]
            self.logger.info(f"   burst at frame {pair.frame_index_v1} (video 1) / {pair.frame_index_v2} (video 2)")
            b1 = self._read_frame_burst(ffmpeg, self.video1_path, pair.frame_index_v1, fps1, count, w1, h1,
                                        anchor_s=getattr(pair, 'pts_v1', None))
            b2 = self._read_frame_burst(ffmpeg, self.video2_path, pair.frame_index_v2, fps2, count, w2, h2,
                                        anchor_s=getattr(pair, 'pts_v2', None))
            if len(b1) == count and len(b2) == count:
                bursts1.append([self._to_common_domain(f, 1) for f in b1])
                bursts2.append([self._to_common_domain(f, 2) for f in b2])
        if len(bursts1) < self.TEMPORAL_MIN_BURSTS:
            return [], [], (
                f"only {len(bursts1)} of {len(positions)} consecutive-frame bursts could be read "
                f"(need {self.TEMPORAL_MIN_BURSTS})"
            )
        return bursts1, bursts2, ""

    def _add_temporal_metrics(
        self,
        results: List[FramePairAnalysis],
        frames1: List[np.ndarray],
        frames2: List[np.ndarray],
        metadata1=None,
        metadata2=None,
    ) -> Tuple[Dict, Dict]:
        """
        Add sequence-level metrics: motion/temporal (from consecutive-frame bursts) and
        grain / texture (per-frame statistics over the sampled frames).

        ``frames1`` / ``frames2`` are the SAMPLED frames, minutes apart: they feed only
        order-independent per-frame statistics. Anything that compares a frame with its
        neighbour (motion integrity, judder, frame blending, grain temporal
        consistency) is computed inside bursts of real consecutive frames, or excluded
        from the verdict, with a note, when no such burst could be read.

        Returns:
            Tuple of (grain1, grain2) grain analysis results for axis scoring.
        """
        bursts1, bursts2, problem = self._collect_temporal_bursts(results, metadata1, metadata2)
        motion1 = motion2 = None
        motion_available = False
        if bursts1:
            mw = int(self.TEMPORAL_MOTION_WIDTH)

            def small(frame):
                h, w = frame.shape[:2]
                if w <= mw:
                    return frame
                return cv2.resize(frame, (mw, max(2, int(round(h * mw / float(w))))),
                                  interpolation=cv2.INTER_AREA)

            motion1 = self.motion_analyzer.analyze_bursts([[small(f) for f in b] for b in bursts1])
            motion2 = self.motion_analyzer.analyze_bursts([[small(f) for f in b] for b in bursts2])
            motion_available = bool(motion1.get('available') and motion2.get('available'))
            if not motion_available:
                problem = "no burst contained enough motion to judge frame cadence"
        if motion_available:
            self.logger.info(
                f"🎞️ Temporal metrics from {motion1['bursts_used']}/{motion2['bursts_used']} consecutive-frame "
                f"bursts of {self.TEMPORAL_BURST_FRAMES} frames (aligned positions, never across bursts)"
            )
        else:
            excluded = "motion integrity, judder, frame blending"
            if not bursts1:
                excluded += ", grain temporal consistency"
            self._temporal_note = (
                f"Temporal metrics ({excluded}) were excluded from the verdict: {problem}. "
                "They need consecutive frames, and the sampled frames are minutes apart."
            )
            self.logger.warning(f"  ⚠ {self._temporal_note}")

        # Grain vs noise: per-frame components over the sampled frames, temporal
        # component from the bursts (or dropped when there are none).
        grain_bursts1 = bursts1
        grain_bursts2 = bursts2
        grain1 = self.grain_analyzer.analyze_grain_vs_noise(frames1, temporal_bursts=grain_bursts1)
        grain2 = self.grain_analyzer.analyze_grain_vs_noise(frames2, temporal_bursts=grain_bursts2)
        del bursts1, bursts2, grain_bursts1, grain_bursts2

        # Analyze texture preservation (Fix C)
        texture1 = {}
        texture2 = {}
        if self.texture_analyzer:
            texture1 = self.texture_analyzer.analyze_texture_preservation(frames1)
            texture2 = self.texture_analyzer.analyze_texture_preservation(frames2)
            self.logger.info(f"📐 Texture V1: {texture1.get('texture_quality', 'unknown')}, V2: {texture2.get('texture_quality', 'unknown')}")

        # Add to all frame results (as sequence-level metrics)
        for result in results:
            # Motion metrics (only when measured on real consecutive frames; otherwise absent = not scored)
            if motion_available:
                result.metrics['motion_integrity'] = (
                    motion1.get('motion_integrity_score', 50),
                    motion2.get('motion_integrity_score', 50)
                )
                result.metrics['temporal_consistency'] = (
                    100 - motion1.get('judder_score', 0),
                    100 - motion2.get('judder_score', 0)
                )
                result.metrics['frame_blending'] = (
                    motion1.get('blend_ratio', 0) * 100,
                    motion2.get('blend_ratio', 0) * 100
                )
            # Grain metrics (use more analyzer outputs)
            result.metrics['grain_quality'] = (
                grain1.get('grain_score', 50),
                grain2.get('grain_score', 50)
            )
            # Noise penalty (lower is better - compression noise)
            result.metrics['compression_noise'] = (
                grain1.get('noise_penalty', 0.5) * 100,
                grain2.get('noise_penalty', 0.5) * 100
            )
            
            # Texture preservation metrics (Fix C)
            if texture1 and texture2:
                result.metrics['high_freq_energy'] = (
                    texture1.get('high_freq_energy', 50),
                    texture2.get('high_freq_energy', 50)
                )
                result.metrics['edge_microcontrast'] = (
                    texture1.get('edge_microcontrast', 50),
                    texture2.get('edge_microcontrast', 50)
                )
                result.metrics['texture_variance'] = (
                    texture1.get('texture_variance', 500),
                    texture2.get('texture_variance', 500)
                )
                result.metrics['smoothing_level'] = (
                    texture1.get('smoothing_level', 25),
                    texture2.get('smoothing_level', 25)
                )
        
        # Return grain analysis for axis scoring (Fix A)
        return grain1, grain2
    
    @staticmethod
    def _determine_metric_winner(v1_mean: float, v2_mean: float,
                                  higher_better: bool) -> Tuple[str, float]:
        """Determine winner and margin percent for a single metric."""
        if abs(v1_mean - v2_mean) < 0.001:
            return 'tie', 0.0
        if higher_better:
            better, _unused = ('video1', 'video2') if v1_mean > v2_mean else ('video2', 'video1')
            hi, lo = max(v1_mean, v2_mean), min(v1_mean, v2_mean)
        else:
            better, _unused = ('video1', 'video2') if v1_mean < v2_mean else ('video2', 'video1')
            hi, lo = max(v1_mean, v2_mean), min(v1_mean, v2_mean)
        margin = ((hi - lo) / max(abs(lo), 0.001)) * 100
        return better, margin

    @staticmethod
    def _normalize_category_value(v_mean: float, higher_better: bool) -> float:
        """Normalize a metric value to 0-100 for category aggregation."""
        if higher_better:
            return min(v_mean, 100)
        return max(0, min(100, 100 - v_mean))

    def _aggregate_metrics(
        self,
        per_frame_results: List[FramePairAnalysis]
    ) -> Tuple[List[MetricScore], Dict[str, Dict[str, float]]]:
        """Aggregate per-frame metrics into final scores"""
        
        aggregated = {}
        for frame_result in per_frame_results:
            for name, (v1, v2) in frame_result.metrics.items():
                if name not in aggregated:
                    aggregated[name] = {'v1': [], 'v2': []}
                # NaN marks "could not be computed" (e.g. an optional dependency is missing, or the check failed on
                # this frame). Such a sample is left out for BOTH files, so both averages cover the same frames.
                if v1 is not None and v2 is not None and np.isfinite(v1) and np.isfinite(v2):
                    aggregated[name]['v1'].append(v1)
                    aggregated[name]['v2'].append(v2)

        metrics = []
        category_scores = {cat: {'v1': 0, 'v2': 0, 'count': 0} for cat in self.CATEGORY_WEIGHTS}
        excluded: List[str] = []
        sdr_vs_hdr = bool(getattr(self, '_sdr_vs_hdr', False))

        for name, values in aggregated.items():
            config = self.METRIC_WEIGHTS.get(name)
            if not config:
                continue

            higher_better = config['higher_better']
            weight = config['weight']
            category = config['category']

            # A metric with no finite samples never ran. Report it as unavailable
            # instead of silently substituting a neutral value.
            if not values['v1'] or not values['v2']:
                metrics.append(MetricScore(
                    name=name, display_name=metric_display_name(name),
                    video1_value=float('nan'), video2_value=float('nan'),
                    winner='unavailable', margin_percent=0.0, weight=weight,
                    higher_is_better=higher_better, category=category,
                    counted_in_score=False,
                    exclusion_reason='metric could not be computed (missing optional dependency?)',
                ))
                excluded.append(f"{name} (not computed)")
                continue

            v1_mean = float(np.mean(values['v1']))
            v2_mean = float(np.mean(values['v2']))

            # HDR versus SDR: the SDR side has no HDR implementation to grade (its value is a fixed
            # placeholder), so these metrics are not applicable: they win nothing and stay out of the
            # category totals. The measured values are still reported.
            if sdr_vs_hdr and name in self.HDR_IMPLEMENTATION_METRICS:
                metrics.append(MetricScore(
                    name=name, display_name=metric_display_name(name),
                    video1_value=v1_mean, video2_value=v2_mean,
                    winner='not_applicable', margin_percent=0.0, weight=weight,
                    higher_is_better=higher_better, category=category,
                    counted_in_score=False,
                    exclusion_reason='one file is SDR: no HDR implementation to grade',
                ))
                excluded.append(f"{name} (not applicable: one file is SDR)")
                continue

            winner, margin = self._determine_metric_winner(v1_mean, v2_mean, higher_better)

            # Full-reference metrics such as SSIM/MS-SSIM describe the *pair*, so they
            # yield one number attributed to both files and can never favour either.
            # Keeping them in the weighted sum only drags the verdict toward parity.
            non_discriminating = (v1_mean == v2_mean)
            reason = ''
            if non_discriminating:
                reason = ('identical value for both files - cannot discriminate '
                          '(pairwise/full-reference metric or unavailable)')
                excluded.append(f"{name} (identical value)")

            metrics.append(MetricScore(
                name=name,
                display_name=metric_display_name(name),
                video1_value=v1_mean,
                video2_value=v2_mean,
                winner=winner,
                margin_percent=min(margin, 200),
                weight=weight,
                higher_is_better=higher_better,
                category=category,
                counted_in_score=not non_discriminating,
                exclusion_reason=reason,
            ))

            if category in category_scores and not non_discriminating:
                category_scores[category]['v1'] += self._normalize_category_value(v1_mean, higher_better) * weight
                category_scores[category]['v2'] += self._normalize_category_value(v2_mean, higher_better) * weight
                category_scores[category]['count'] += weight

        if excluded:
            counted = sum(m.weight for m in metrics if m.counted_in_score)
            total = sum(m.weight for m in metrics) or 1.0
            self.logger.warning(
                "⚠ %d metric(s) excluded from scoring (%.0f%% of nominal weight): %s",
                len(excluded), (1 - counted / total) * 100, ", ".join(excluded)
            )

        final_category_scores = self._finalize_category_scores(category_scores)
        return metrics, final_category_scores
    
    # Metrics that reward an absence of detail. A denoised encode wins these for the
    # wrong reason, so their wins are reported as suspect once denoising is detected.
    CLEANLINESS_METRICS = ('noise_level', 'blocking', 'compression_noise', 'piqe',
                           'brisque', 'chroma_noise')

    def _detect_denoising(self, metrics: List[MetricScore],
                          per_frame_results: List[FramePairAnalysis]) -> Dict[str, Any]:
        """
        Decide whether one file has been denoised relative to the other.

        The discriminator is texture loss in flat regions WITHOUT matching edge loss:

            denoised          flat texture down a lot, edge strength ~unchanged
            bitrate-starved   both down, plus blocking rises
            softer master     edge strength down too

        Returns a structured finding. This matters because the comparator's cleanliness
        metrics all treat removed grain as an improvement, so without this the tool
        reads a denoised encode as "cleaner" rather than "stripped".

        Both inputs are averaged straight from the per-frame results rather than from
        the aggregated MetricScore list, because 'edge_strength' is intentionally absent
        from METRIC_WEIGHTS (it is context, not a score) and _aggregate_metrics drops
        anything unregistered.
        """
        finding: Dict[str, Any] = {'detected': False, 'suspect_file': None,
                                   'texture_delta_pct': 0.0, 'edge_delta_pct': 0.0,
                                   'notes': [], 'suspect_metric_wins': []}

        def mean_pair(name: str) -> Optional[Tuple[float, float]]:
            v1 = [fr.metrics[name][0] for fr in per_frame_results
                  if name in fr.metrics and np.isfinite(fr.metrics[name][0])]
            v2 = [fr.metrics[name][1] for fr in per_frame_results
                  if name in fr.metrics and np.isfinite(fr.metrics[name][1])]
            if not v1 or not v2:
                return None
            return float(np.mean(v1)), float(np.mean(v2))

        tex = mean_pair('texture_retention')
        edge = mean_pair('edge_strength')
        by_name = {m.name: m for m in metrics}
        if tex is None or edge is None:
            finding['notes'].append(
                'denoise detection unavailable: texture_retention/edge_strength missing '
                'from per-frame results'
            )
            return finding

        def pct(a: float, b: float) -> float:
            return ((b - a) / a * 100.0) if a else 0.0

        t_delta = pct(tex[0], tex[1])     # v2 relative to v1
        e_delta = pct(edge[0], edge[1])
        finding['texture_delta_pct'] = round(t_delta, 1)
        finding['edge_delta_pct'] = round(e_delta, 1)

        TEXTURE_DROP = 10.0     # flat-region texture loss that counts as material
        EDGE_TOLERANCE = 6.0    # edges must be comparatively intact

        suspect = None
        if t_delta < -TEXTURE_DROP and e_delta > -EDGE_TOLERANCE:
            suspect = 'video2'
        elif t_delta > TEXTURE_DROP and e_delta < EDGE_TOLERANCE:
            suspect = 'video1'

        if not suspect:
            return finding

        loss = abs(t_delta)
        finding['detected'] = True
        finding['suspect_file'] = suspect
        finding['notes'].append(
            f"{suspect.upper()} retains {loss:.1f}% less flat-region texture while edge "
            f"strength differs by only {abs(e_delta):.1f}% - the signature of denoising / "
            "grain removal rather than a simple bitrate difference"
        )
        # Flag the wins that this explains away.
        for name in self.CLEANLINESS_METRICS:
            m = by_name.get(name)
            if m and m.winner == suspect:
                finding['suspect_metric_wins'].append(name)
        if finding['suspect_metric_wins']:
            finding['notes'].append(
                f"{suspect.upper()} wins {', '.join(finding['suspect_metric_wins'])}, but "
                "those metrics reward an absence of detail, so they are consistent with "
                "the denoising rather than independent evidence of higher quality"
            )
        self.logger.warning(f"  ⚠ denoising detected: {finding['notes'][0]}")
        return finding

    def _finalize_category_scores(self, category_scores: Dict) -> Dict:
        """Convert accumulated category scores to final normalized results."""
        final = {}
        for cat, data in category_scores.items():
            if data['count'] > 0:
                v1_norm = data['v1'] / data['count']
                v2_norm = data['v2'] / data['count']
                if v1_norm > v2_norm:
                    cat_winner = 'video1'
                elif v2_norm > v1_norm:
                    cat_winner = 'video2'
                else:
                    cat_winner = 'tie'
                final[cat] = {
                    'v1_score': round(v1_norm, 1),
                    'v2_score': round(v2_norm, 1),
                    'winner': cat_winner,
                    'name': self.CATEGORY_WEIGHTS[cat]['name']
                }
        return final
    
    def _calculate_overall_scores(
        self,
        metrics: List[MetricScore],
        _metadata1: Optional[VideoMetadata] = None,
        _metadata2: Optional[VideoMetadata] = None
    ) -> Tuple[float, float]:
        """
        Calculate weighted overall scores WITHOUT quality bonuses.
        
        NOTE: Quality bonuses have been REMOVED. We no longer award points for:
        - Resolution (4K doesn't automatically mean better quality)
        - Bitrate (high bitrate can encode garbage)
        - HDR format (Dolby Vision ≠ better encode, fake DV exists)
        
        The winner is now determined by AXIS SCORING - who wins more
        degradation axes, not by metadata bonuses.
        """
        v1_total = 0.0
        v2_total = 0.0
        weight_sum = 0.0
        
        for m in metrics:
            # Normalize values to 0-100 scale for fair weighting
            if m.higher_is_better:
                # Higher is better: use values directly (capped)
                v1_norm = min(m.video1_value, 100)
                v2_norm = min(m.video2_value, 100)
            else:
                # Lower is better: invert (100 - value, capped at 0-100)
                v1_norm = max(0, 100 - m.video1_value)
                v2_norm = max(0, 100 - m.video2_value)
            
            v1_total += v1_norm * m.weight
            v2_total += v2_norm * m.weight
            weight_sum += m.weight
        
        if weight_sum > 0:
            v1_base = v1_total / weight_sum
            v2_base = v2_total / weight_sum
        else:
            v1_base = v2_base = 50.0
        
        # NO BONUSES - scores based purely on measured quality
        return v1_base, v2_base
    
    @staticmethod
    def _format_bitrate(metadata: 'VideoMetadata') -> str:
        """The video bitrate and where it came from, in plain words."""
        return f"    Bitrate: {bitrate_words(metadata.bitrate_kbps * 1000, getattr(metadata, 'bitrate_source', None))}"

    @staticmethod
    def _fps_lines(metadata: 'VideoMetadata') -> List[str]:
        """The frame rate line, only when the frame rate varies."""
        if getattr(metadata, 'fps_mode', None) != 'vfr':
            return []
        return [f"    Frame rate: {fps_words({k: getattr(metadata, k) for k in ('fps', 'fps_mode', 'fps_min', 'fps_max')})}"]
    
    def _resolve_axis_winner(
        self,
        axis_result,
        decision_result,
        final_winner: Optional[str] = None,
        final_confidence: Optional[float] = None
    ):
        """Extract winner/confidence/policy from decision_result or axis_result."""
        from axis_scoring import AxisWinner
        if decision_result:
            winner = decision_result.winner
            confidence = float(decision_result.confidence)
            analytical_conf = float(
                getattr(decision_result, 'analytical_confidence', decision_result.confidence)
            )
            policy_pref = getattr(decision_result, 'policy_preference', None)
            policy_reason = getattr(decision_result, 'policy_reason', '')
        else:
            winner_map = {AxisWinner.VIDEO1: 'video1', AxisWinner.VIDEO2: 'video2'}
            winner = winner_map.get(axis_result.winner, 'tie')
            confidence = float(axis_result.confidence)
            analytical_conf = float(axis_result.confidence)
            policy_pref = None
            policy_reason = ''

        if final_winner in {'video1', 'video2', 'tie'}:
            winner = final_winner
            if winner == 'tie':
                policy_pref = None
                policy_reason = ''
        if final_confidence is not None:
            analytical_conf = float(final_confidence)
            confidence = float(final_confidence)

        return winner, confidence, analytical_conf, policy_pref, policy_reason

    @staticmethod
    def _render_scene_analysis(axis_result, lines):
        """Render scene-level analysis section."""
        from axis_scoring import AxisWinner
        if not axis_result.scene_analysis:
            return
        lines.extend(["=" * 70, "🎬 SCENE-LEVEL ANALYSIS", "=" * 70, "",
                       "Different encodes often perform differently in different scene types:", ""])
        for scene in axis_result.scene_analysis:
            if scene.frame_count == 0:
                continue
            wins = {AxisWinner.VIDEO1: 0, AxisWinner.VIDEO2: 0, AxisWinner.TIE: 0}
            for w in scene.axis_winners.values():
                wins[w] = wins.get(w, 0) + 1
            v1w, v2w, ties = wins[AxisWinner.VIDEO1], wins[AxisWinner.VIDEO2], wins[AxisWinner.TIE]
            if v1w > v2w:
                sw = "V1 🏆"
            elif v2w > v1w:
                sw = "V2 🏆"
            else:
                sw = "TIE ="
            lines.append(f"  {scene.scene_type.replace('_', ' ').title()} scenes ({scene.frame_count} frames): {sw}")
            lines.append(f"    Axis wins: V1={v1w}, V2={v2w}, Ties={ties}")
        lines.append("")

    @staticmethod
    def _render_strengths(axis_result, lines):
        """Render the axes each file won and the even ones."""
        lines.extend(["=" * 70, "📊 STRENGTHS AND EVEN AXES", "=" * 70, ""])
        lines.append(f"  Video 1 excels at: {', '.join(axis_result.strengths_v1) if axis_result.strengths_v1 else '(no decisive advantages)'}")
        lines.append(f"  Video 2 excels at: {', '.join(axis_result.strengths_v2) if axis_result.strengths_v2 else '(no decisive advantages)'}")
        if axis_result.trade_offs:
            lines.append("")
            lines.append("  Even axes (no winner):")
            for to in axis_result.trade_offs:
                lines.append(f"    • {to}")

    @staticmethod
    def _render_denoise_finding(denoise_finding: Optional[Dict[str, Any]], lines: List[str]) -> None:
        """
        Render the denoise-detection finding, if one fired.

        This exists in the printed report - not just a log line during processing -
        because it is the caveat that most changes how to read the verdict: several
        "cleanliness" metrics (noise_level, blocking, compression_noise, piqe, brisque)
        score removed grain as an improvement, so a reader who only sees those wins in
        isolation would draw the wrong conclusion about which file is better.
        """
        if not denoise_finding or not denoise_finding.get('detected'):
            return
        suspect = str(denoise_finding.get('suspect_file', '')).upper()
        lines.extend(["", "=" * 70, "⚠️  DENOISE DETECTION", "=" * 70, ""])
        lines.append(
            f"  {suspect} shows the signature of denoising / grain removal: "
            f"{abs(denoise_finding.get('texture_delta_pct', 0)):.1f}% less flat-region "
            f"texture while edge strength differs by only "
            f"{abs(denoise_finding.get('edge_delta_pct', 0)):.1f}%."
        )
        wins = denoise_finding.get('suspect_metric_wins') or []
        if wins:
            lines.append("")
            lines.append(
                f"  {suspect} wins the following metrics, but treat these as EXPLAINED "
                "by the denoising rather than independent evidence of higher quality "
                "(they reward an absence of detail, not its presence):"
            )
            for m in wins:
                lines.append(f"    - {m}")
        lines.append("")
        lines.append(
            "  If picture detail matters to you, weigh the Texture Preservation axis "
            "above more heavily than the noise/NR-IQA axes for this comparison."
        )

    TIE_CONFIDENCE_WORDS = ("  (0% means the measurements found no picture difference; it is not a 50/50 guess. "
                            "A 50% in the notes is only the upper limit for a near tie.)")

    @staticmethod
    def _no_lead_basis(axis_result, picture_basis: str = "") -> str:
        """The no-lead basis of this result: the one given, else from the counts (all even = same, else balanced)."""
        if picture_basis in NO_LEAD_BASES:
            return picture_basis
        if axis_result.axis_wins_v1 == axis_result.axis_wins_v2 == 0:
            return PICTURE_SAME
        return PICTURE_BALANCED

    @staticmethod
    def _no_lead_lines(axis_result, picture_basis: str = "") -> Tuple[str, str, str]:
        """(confidence label, 0% explanation, RESULT line) for a result with no overall picture lead."""
        basis = EnhancedVideoComparator._no_lead_basis(axis_result, picture_basis)
        if basis == PICTURE_SAME:
            return ("no quality difference detected", EnhancedVideoComparator.TIE_CONFIDENCE_WORDS,
                    "  RESULT: TIE (pictures are equal)")
        words = picture_words(basis, axis_result.axis_wins_v1, axis_result.axis_wins_v2)
        label = "no overall picture lead" if basis == PICTURE_BALANCED else "frames not matched well enough"
        explain = f"  (0% because {words}; it is not a 50/50 guess.)"
        result = "  RESULT: EVEN" if basis == PICTURE_BALANCED else "  RESULT: TIE"
        return label, explain, f"{result} ({words})"

    @staticmethod
    def _render_verdict_section(classification, analytical_conf, winner, policy_pref,
                                 policy_reason, axis_result, lines, audio_reason: str = "",
                                 picture_leader_confidence: Optional[float] = None, picture_basis: str = "",
                                 lean_lines: Optional[List[str]] = None):
        """Render the final verdict confidence/winner section (``lean_lines``: the lean with its basis, for a rule pick)."""
        from axis_scoring import AxisWinner
        own, other = EnhancedVideoComparator._winner_axis_counts(axis_result, winner)
        label, explain, result_line = EnhancedVideoComparator._no_lead_lines(axis_result, picture_basis)
        if classification != 'equivalence' and analytical_conf < 0.001 and own is not None and own == other:
            # No overall picture lead (every axis tied, or each file won as many): a rule or the audio picked the file.
            lines.append(f"  Analytical Confidence: 0% ({label})")
            lines.append(explain)
            lines.append(result_line)
            if audio_reason:
                lines.append(f"  RECOMMENDATION: {winner.upper()} (picked by audio, not by picture quality)")
                lines.append(f"  Reason: {audio_reason}")
            else:
                lines.append(f"  RECOMMENDATION: {winner.upper()} (picked by rule, not by picture quality)")
                if policy_reason:
                    lines.append(f"  Reason: {policy_reason}")
        elif classification != 'equivalence' and analytical_conf < 0.001 and own is not None and own < other:
            lines.append("  Analytical Confidence: 0% (no measured quality advantage for this file)")
            lines.append(f"  WINNER: {winner.upper()} (picked by rule; the other file won {other - own} more picture checks)")
            lines.extend(lean_lines or [])
            lines.append("  The rule decided the recommendation.")
            if policy_reason:
                lines.append(f"  Reason: {policy_reason}")
        elif classification == 'soft_preference':
            if winner in {'video1', 'video2', 'tie'}:
                aw = winner
            elif axis_result.axis_wins_v1 > axis_result.axis_wins_v2:
                aw = 'video1'
            elif axis_result.axis_wins_v2 > axis_result.axis_wins_v1:
                aw = 'video2'
            else:
                aw = 'tie'
            lines.append(f"  Analytical Confidence: {analytical_conf:.0f}% (quality difference detected)")
            lines.append(f"  WINNER: {aw.upper()}")
        elif analytical_conf > 0:
            lines.append(f"  Analytical Confidence: {analytical_conf:.0f}% (quality difference detected)")
            lines.append(f"  WINNER: {winner.upper()}")
        elif policy_pref:
            if classification == 'equivalence':
                label, explain = "no quality difference detected", EnhancedVideoComparator.TIE_CONFIDENCE_WORDS
            lines.append(f"  Analytical Confidence: 0% ({label})")
            lines.append(explain)
            lines.append("  RESULT: TIE (functionally equivalent)" if classification == 'equivalence' else result_line)
            lines.append(f"  RECOMMENDATION: {winner.upper()} (policy preference)")
            lines.append(f"  Reason: {policy_reason}")
        elif classification == 'equivalence' or EnhancedVideoComparator._no_lead_basis(
                axis_result, picture_basis) == PICTURE_SAME:
            lines.append("  Analytical Confidence: 0% (no quality difference detected)")
            lines.append(EnhancedVideoComparator.TIE_CONFIDENCE_WORDS)
            lines.append("  RESULT: TRUE TIE (no differentiating factors)")
        else:
            lines.append(f"  Analytical Confidence: 0% ({label})")
            lines.append(explain)
            lines.append(result_line)

    @staticmethod
    def _winner_axis_counts(axis_result, winner):
        """(axes won by the named winner, axes won by the other file), or (None, None) without a winner."""
        if winner == 'video1':
            return axis_result.axis_wins_v1, axis_result.axis_wins_v2
        if winner == 'video2':
            return axis_result.axis_wins_v2, axis_result.axis_wins_v1
        return None, None

    @staticmethod
    def _render_interpretation(analytical_conf, classification, policy_pref, axis_result, lines,
                               winner: Optional[str] = None, audio_reason: str = "", picture_basis: str = ""):
        """Render the interpretation guide section (names the final winner when given)."""
        interp_map = [
            (70, "Clear winner - one encode is demonstrably better"),
            (50, "Moderate confidence - winner is better but margin is small"),
            (30, "Low confidence - this is a trade-off scenario, choose based on priorities"),
            (0.001, "Very low confidence - encodes are nearly equivalent"),
        ]
        for threshold, text in interp_map:
            if analytical_conf >= threshold:
                lines.append(f"  Interpretation: {text}")
                return
        
        own, other = EnhancedVideoComparator._winner_axis_counts(axis_result, winner)
        basis = EnhancedVideoComparator._no_lead_basis(axis_result, picture_basis)
        words = picture_words(basis, axis_result.axis_wins_v1, axis_result.axis_wins_v2).split(';')[0]
        no_lead = ("No quality difference - the pictures are tied" if basis == PICTURE_SAME else
                   f"No overall picture lead - {words}" if basis == PICTURE_BALANCED else f"Uncertain - {words}")
        if classification != 'equivalence' and own is not None and own == other and audio_reason:
            lines.append(f"  Interpretation: {no_lead} and the file was picked for its better audio")
        elif classification != 'equivalence' and own is not None and own == other:
            lines.append(f"  Interpretation: {no_lead} and the winner was picked by a rule "
                         "(format/compatibility preference)")
        elif classification != 'equivalence' and own is not None and own < other:
            lines.append(f"  Interpretation: A rule picked this file although the other file won {other - own} more "
                         "picture checks")
        elif classification == 'soft_preference' and (own is None or own > other) and \
                abs(axis_result.axis_wins_v1 - axis_result.axis_wins_v2) >= 1:
            margin = abs(axis_result.axis_wins_v1 - axis_result.axis_wins_v2)
            if winner in ('video1', 'video2'):
                pref = "Video 1" if winner == 'video1' else "Video 2"
            else:
                pref = "Video 1" if axis_result.axis_wins_v1 > axis_result.axis_wins_v2 else "Video 2"
            lines.append(f"  Interpretation: {pref} shows small but consistent advantages (win margin: {margin})")
        elif classification == 'equivalence':
            lines.append("  Interpretation: Videos are functionally identical - use either file")
        elif policy_pref:
            lines.append(f"  Interpretation: {no_lead}; recommendation based on format/compatibility preference")
        elif basis == PICTURE_SAME:
            lines.append("  Interpretation: Perfect tie - no differentiating factors detected")
        else:
            lines.append(f"  Interpretation: {no_lead}")

    @staticmethod
    def _summary_leans(axis_result, metrics, picture_basis: str) -> Optional[Dict[str, Any]]:
        """``picture_leans`` for the engine's own summary, from the same values the JSON result exports."""
        if picture_basis not in (PICTURE_BALANCED, PICTURE_UNCERTAIN):
            return None
        return picture_leans({
            'confidence_basis': picture_basis, 'picture_leader': 'tie',
            'video1_wins': axis_result.axis_wins_v1, 'video2_wins': axis_result.axis_wins_v2, 'ties': axis_result.axis_ties,
            'axis_results': [{'name': ar.axis_name, 'display_name': ar.display_name, 'score_v1': ar.score_v1,
                              'score_v2': ar.score_v2, 'winner': ar.winner.value, 'active': getattr(ar, 'active', True)}
                             for ar in axis_result.axis_results],
            'category_winners': {m.name: {'winner': m.winner, 'video1_value': m.video1_value, 'video2_value': m.video2_value,
                                          'margin_percent': m.margin_percent, 'higher_is_better': m.higher_is_better,
                                          'counted_in_score': getattr(m, 'counted_in_score', True)}
                                 for m in metrics or []},
        })

    def _generate_axis_summary(
        self,
        axis_result: AxisScoringResult,
        _metrics: List[MetricScore],
        metadata1: VideoMetadata,
        metadata2: VideoMetadata,
        decision_result=None,
        classification: str = 'tie',
        alignment_confidence: float = 1.0,
        sample_adequacy: Optional[Dict[str, float]] = None,
        final_winner: Optional[str] = None,
        final_confidence: Optional[float] = None,
        denoise_finding: Optional[Dict[str, Any]] = None,
        audio_reason: str = "",
        picture_leader_confidence: Optional[float] = None,
        picture_basis: str = "",
    ) -> Tuple[str, str]:
        """Generate human-readable summary using HIERARCHICAL DECISION ENGINE."""
        from axis_scoring import AxisWinner

        winner, _confidence, analytical_conf, policy_pref, policy_reason = self._resolve_axis_winner(
            axis_result,
            decision_result,
            final_winner=final_winner,
            final_confidence=final_confidence,
        )

        name1, name2 = distinct_names(metadata1.filename, metadata2.filename,
                                      folder_name(getattr(metadata1, 'path', '')), folder_name(getattr(metadata2, 'path', '')))
        winner_name = {'video1': name1, 'video2': name2}.get(winner, "")

        # Average of the ACTIVE axes only: an inactive axis's placeholder 50/50 is not a measurement.
        active_axis_rows = [ar for ar in axis_result.axis_results if getattr(ar, 'active', True)]
        v1_avg = float(np.mean([ar.score_v1 for ar in active_axis_rows])) if active_axis_rows else None
        v2_avg = float(np.mean([ar.score_v2 for ar in active_axis_rows])) if active_axis_rows else None
        if v1_avg is None:
            avg_line = "  Avg Score:  not measured (no axis could be compared)"
        else:
            avg_line = (f"  Avg Score:  V1={v1_avg:.1f}, V2={v2_avg:.1f} "
                        f"(average of the {len(active_axis_rows)} compared axes, for this pair only)")

        # Build short summary
        # The winner's OWN axis wins over the real number of active axes (wins + losses + ties).
        own_wins, other_wins = (
            (axis_result.axis_wins_v1, axis_result.axis_wins_v2) if winner == 'video1'
            else (axis_result.axis_wins_v2, axis_result.axis_wins_v1)
        )
        active_axes = axis_result.axis_wins_v1 + axis_result.axis_wins_v2 + axis_result.axis_ties
        rule_name = (getattr(decision_result, 'hard_rule_triggered', None) if decision_result else None) or (
            policy_reason if policy_pref else None)
        decided_by_rule = bool(rule_name) and winner in ('video1', 'video2') and own_wins <= other_wins
        no_lead = self._no_lead_basis(axis_result, picture_basis)
        no_lead_words = picture_words(no_lead, axis_result.axis_wins_v1, axis_result.axis_wins_v2)
        # A rule's pick that won fewer picture checks: the lean, its basis and what the overall scores say.
        lean_note, lean_lines = "", []
        if decided_by_rule and own_wins < other_wins:
            other_side = 'video2' if winner == 'video1' else 'video1'
            lean_scores, lean_averages = self._lean_scores(axis_result, decision_result)
            lean_note = lean_score_note(other_side, {winner: "this file", other_side: "the other file"},
                                        lean_scores, lean_averages)
            checks = checks_won_text("the other file", "this file", other_wins, own_wins, axis_result.axis_ties)
            lead = (f" (confidence of that lead: {picture_leader_confidence:.0f}%)"
                    if picture_leader_confidence is not None else "")
            lean_lines = [f"  The measured pictures leaned to the other file by picture checks won: {checks}{lead}."]
            if lean_note:
                lean_lines.append(f"  {lean_note[:1].upper()}{lean_note[1:]}.")
        if no_lead == PICTURE_SAME:
            no_lead_words = "no measured picture difference"
        if audio_reason and winner in ('video1', 'video2') and own_wins == other_wins:
            summary = (f"⚖️ RESULT: {'TIE' if no_lead == PICTURE_SAME else 'EVEN'} ({no_lead_words})\n   💡 "
                       f"Recommendation: {winner_name} (picked by audio, not by picture quality: {audio_reason})")
        elif analytical_conf < 0.001 and policy_pref and own_wins == other_wins:
            head = ("TIE (no quality difference detected)" if no_lead == PICTURE_SAME
                    else f"EVEN ({no_lead_words})")
            summary = f"⚖️ RESULT: {head}\n   💡 Recommendation: {winner_name} ({policy_reason})"
        elif winner == AxisWinner.TIE.value:
            counts = f"V1 wins {axis_result.axis_wins_v1} axes, V2 wins {axis_result.axis_wins_v2} axes"
            if picture_basis == PICTURE_UNCERTAIN:
                summary = f"⚖️ RESULT: TIE ({no_lead_words}; {counts})"
            elif no_lead == PICTURE_SAME:
                summary = f"⚖️ RESULT: TIE (the pictures measure the same; {counts})"
            else:
                summary = f"⚖️ TIE: Both encodes have trade-offs ({counts}); no overall picture lead"
        elif decided_by_rule:
            # The rule's pick never carries the other file's measured lead as its own confidence.
            if own_wins < other_wins:
                lead = (f" (confidence of that lead {picture_leader_confidence:.0f}%)"
                        if picture_leader_confidence is not None else "")
                evidence = f"the measured pictures leaned to the other file by picture checks won{lead}"
                if lean_note:
                    evidence += f"; {lean_note}"
            else:
                evidence = no_lead_words
            summary = (
                f"🏆 WINNER: {winner_name} (picked by rule: {rule_name}; picture checks "
                f"{own_wins} won, {other_wins} lost, {axis_result.axis_ties} even; {evidence})"
            )
        elif analytical_conf >= 50:
            summary = f"🏆 WINNER: {winner_name} (wins {own_wins}/{active_axes} axes, {analytical_conf:.0f}% confidence)"
        else:
            summary = f"🏆 WINNER: {winner_name} has slight edge, but this is a TRADE-OFF scenario ({analytical_conf:.0f}% confidence)"
        
        # Build detailed report
        lines = [
            "=" * 70, "AXIS-BASED VIDEO QUALITY COMPARISON REPORT", "=" * 70, "",
            TOOL_GUARANTEE, "",
            "=" * 70, "📹 VIDEO INFORMATION (size, bit depth and colour sampling feed the Information preservation "
            "axis; a format rule that decided is named in the verdict)", "=" * 70, "",
            f"  Video 1: {name1}",
            f"    Resolution: {metadata1.width}x{metadata1.height} ({metadata1.resolution_label})",
            f"    Format: {codec_label(metadata1.codec)}, {metadata1.bit_depth}-bit, {metadata1.hdr_format}",
            f"    Audio: {self._audio_words(metadata1, language=True)}",
            self._format_bitrate(metadata1), *self._fps_lines(metadata1), "",
            f"  Video 2: {name2}",
            f"    Resolution: {metadata2.width}x{metadata2.height} ({metadata2.resolution_label})",
            f"    Format: {codec_label(metadata2.codec)}, {metadata2.bit_depth}-bit, {metadata2.hdr_format}",
            f"    Audio: {self._audio_words(metadata2, language=True)}",
            self._format_bitrate(metadata2), *self._fps_lines(metadata2), "",
            "=" * 70, "🎯 DEGRADATION AXIS RESULTS", "=" * 70, "",
            "Each axis answers: 'Which encode preserves original intent better in this dimension?'", "",
        ]
        if self._hdr_analysis_mode_note:
            lines.extend([self._hdr_analysis_mode_note, ""])
        size_note = (self._measured_at() or {}).get('note')
        if size_note:
            lines.extend([size_note, ""])
        
        # Axis results
        winner_labels = {AxisWinner.VIDEO1: "V1 🏆", AxisWinner.VIDEO2: "V2 🏆"}
        for axis in axis_result.axis_results:
            ws = winner_labels.get(axis.winner, "TIE =")
            lines.append(f"  {axis.display_name}")
            lines.append(f"    {axis.description}")
            if not getattr(axis, 'active', True):
                # Its 50/50 is a placeholder, not a tie: say it was not compared, and why.
                lines.append(f"    Not compared: {getattr(axis, 'inactive_reason', '') or 'no valid measurement'}")
                lines.append("")
                continue
            lines.append(f"    Evidence:  V1={axis.evidence_v1:.1f}, V2={axis.evidence_v2:.1f}")
            if axis.penalty_v1 > 0 or axis.penalty_v2 > 0:
                lines.append(f"    Penalties: V1={axis.penalty_v1:.1f}, V2={axis.penalty_v2:.1f}")
            lines.append(f"    Score:     V1={axis.score_v1:.1f}, V2={axis.score_v2:.1f} → {ws}")
            lines.append(f"    Stability: {axis.stability:.2f} (σ={axis.stability_std:.1f})")
            lines.append("")
        
        self._render_scene_analysis(axis_result, lines)
        if sample_adequacy:
            lines.extend(["", "PRECISION CONTEXT", "-" * 70])
            lines.append(f"  Alignment confidence: {alignment_confidence:.2f}")
            lines.append(
                f"  Sampling adequacy: {sample_adequacy.get('adequacy', 'N/A')} "
                f"(samples/hr: {sample_adequacy.get('samples_per_hour', 'N/A')}, "
                f"target: {sample_adequacy.get('target_samples_per_hour', 'N/A')})"
            )
            for note in axis_result.confidence_notes:
                lines.append(f"  - {note}")
        self._render_strengths(axis_result, lines)
        self._render_denoise_finding(denoise_finding, lines)

        # Final verdict
        lines.extend(["", "=" * 70, "📋 FINAL VERDICT", "=" * 70, "",
                       f"  Axis Wins:  V1={axis_result.axis_wins_v1}, V2={axis_result.axis_wins_v2}, Ties={axis_result.axis_ties}",
                       avg_line, ""])

        self._render_verdict_section(classification, analytical_conf, winner, policy_pref,
                                      policy_reason, axis_result, lines, audio_reason=audio_reason,
                                      picture_leader_confidence=picture_leader_confidence,
                                      picture_basis=picture_basis, lean_lines=lean_lines)
        if classification != 'equivalence' and winner in ('video1', 'video2') and own_wins > other_wins and (
                picture_basis not in NO_LEAD_BASES):
            note = measured_pick_note(winner, *self._lean_scores(axis_result, decision_result))
            if note:
                lines.append(f"  {note[:1].upper()}{note[1:]}.")
        lines.append("")
        lean_block = picture_lean_lines(self._summary_leans(axis_result, _metrics, picture_basis))
        if lean_block:
            lines.extend([f"  {lean_block[0]}", *(f"    {line}" for line in lean_block[1:]), ""])

        if decision_result and decision_result.hard_rule_triggered and winner in ('video1', 'video2'):
            lines.extend([
                f"  Decision Method: {decision_result.decision_stage.replace('_', ' ').title()}",
                f"  Rule Applied: {decision_result.hard_rule_triggered}", ""])
        elif audio_reason:
            lines.extend(["  Decision Method: Audio Tie Break (a preference; it adds no picture confidence)", ""])

        self._render_interpretation(analytical_conf, classification, policy_pref, axis_result, lines,
                                    winner=winner, audio_reason=audio_reason, picture_basis=picture_basis)
        lines.extend(["", "=" * 70])
        
        return summary, "\n".join(lines)
    
    @staticmethod
    def _build_summary_line(winner: str, v1_score: float, v2_score: float,
                            metadata1: 'VideoMetadata', metadata2: 'VideoMetadata') -> str:
        """Build the one-line summary string."""
        if winner == 'tie':
            return f"TIE: Both videos have comparable quality (scores: {v1_score:.1f} vs {v2_score:.1f})"
        winner_name = metadata1.filename if winner == 'video1' else metadata2.filename
        diff = (v1_score - v2_score) if winner == 'video1' else (v2_score - v1_score)
        if diff > 10:
            return f"🏆 {winner_name} is SIGNIFICANTLY better ({v1_score:.1f} vs {v2_score:.1f})"
        if diff > 5:
            return f"🏆 {winner_name} is notably better ({v1_score:.1f} vs {v2_score:.1f})"
        return f"🏆 {winner_name} is slightly better ({v1_score:.1f} vs {v2_score:.1f})"

    def _generate_summary(
        self,
        winner: str,
        v1_score: float,
        v2_score: float,
        metrics: List[MetricScore],
        category_scores: Dict[str, Dict[str, float]],
        metadata1: VideoMetadata,
        metadata2: VideoMetadata
    ) -> Tuple[str, str]:
        """Generate human-readable summary and detailed explanation"""
        
        summary = self._build_summary_line(winner, v1_score, v2_score, metadata1, metadata2)
        
        # Detailed explanation
        lines = [
            "=" * 60,
            "ENHANCED VIDEO QUALITY COMPARISON REPORT",
            "=" * 60,
            "",
            "📹 VIDEO METADATA:",
            f"  Video 1: {metadata1.filename}",
            f"    Resolution: {metadata1.width}x{metadata1.height} ({metadata1.resolution_label})",
            f"    Format: {codec_label(metadata1.codec)}, {metadata1.bit_depth}-bit, {metadata1.hdr_format}",
            self._format_bitrate(metadata1),
            "",
            f"  Video 2: {metadata2.filename}",
            f"    Resolution: {metadata2.width}x{metadata2.height} ({metadata2.resolution_label})",
            f"    Format: {codec_label(metadata2.codec)}, {metadata2.bit_depth}-bit, {metadata2.hdr_format}",
            self._format_bitrate(metadata2),
            "",
            "📊 CATEGORY SCORES:",
        ]
        
        for cat, data in category_scores.items():
            cat_name = data.get('name', cat)
            v1 = data.get('v1_score', 0)
            v2 = data.get('v2_score', 0)
            cat_winner = data.get('winner', 'tie')
            icon = "🏆" if cat_winner != 'tie' else "="
            lines.append(f"  {cat_name}: V1={v1:.1f}, V2={v2:.1f} → {cat_winner} {icon}")
        
        lines.extend([
            "",
            "📈 INDIVIDUAL METRICS:",
        ])
        
        for m in metrics:
            better = "↑" if m.higher_is_better else "↓"
            icon = "🏆" if m.winner != 'tie' else "="
            lines.append(
                f"  {m.display_name} ({better}): V1={m.video1_value:.2f}, V2={m.video2_value:.2f} "
                f"→ {m.winner} {icon} ({m.margin_percent:.1f}% diff)"
            )
        
        lines.extend([
            "",
            "=" * 60,
            f"OVERALL SCORES: Video 1 = {v1_score:.1f}, Video 2 = {v2_score:.1f}",
            f"WINNER: {winner.upper()}",
            "=" * 60,
        ])
        
        detailed = "\n".join(lines)
        
        return summary, detailed
    
    # =========================================================================
    # METRIC CALCULATION METHODS (Full Resolution)
    # =========================================================================
    
    def _match_resolution(self, frame1: np.ndarray, frame2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Both frames at the size of the one with more pixels, for the detail checks (order kept).

        The frame with fewer pixels is resized to it; the other one is never changed, because reducing it threw away
        the detail being measured. With frames of one shape that is an enlargement; with mixed shapes (1920x800 to
        1440x1080) one side of the resized frame can shrink. Frames of one size are returned untouched.
        """
        h1, w1 = frame1.shape[:2]
        h2, w2 = frame2.shape[:2]
        if (h1, w1) == (h2, w2):
            return frame1, frame2
        if (h1 * w1, h1) < (h2 * w2, h2):
            return cv2.resize(frame1, (w2, h2), interpolation=cv2.INTER_CUBIC), frame2
        return frame1, cv2.resize(frame2, (w1, h1), interpolation=cv2.INTER_CUBIC)
    
    BRIGHTNESS_GAIN = (0.5, 2.0)         # an HDR picture is never stretched or flattened by more than this

    def _match_brightness(self, gray1: np.ndarray, gray2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """HDR against SDR only: the HDR picture at the SDR one's brightness and contrast, for the detail checks.

        Shown on an SDR scale an HDR picture comes out darker and flatter, and every detail measure (variance most of
        all) reads that as less detail. Pairs of one kind are returned untouched.
        """
        side = (getattr(self, '_sdr_vs_hdr', False) and next((s for s in (1, 2) if (getattr(self, '_domain_map', None) or {}).get(s)), None))
        if not side:
            return gray1, gray2
        hdr, sdr = (gray1, gray2) if side == 1 else (gray2, gray1)
        spread = float(hdr.std())
        if spread < 1.0 or float(sdr.std()) < 1.0:       # a flat (black) frame has no contrast to match
            return gray1, gray2
        gain = float(np.clip(float(sdr.std()) / spread, *self.BRIGHTNESS_GAIN))
        shown = (hdr.astype(np.float32) - float(hdr.mean())) * gain + float(sdr.mean())
        shown = np.clip(np.rint(shown), 0, 255).astype(hdr.dtype)
        return (shown, gray2) if side == 1 else (gray1, shown)

    # NOTE: The following bonus methods are kept for backward compatibility
    # but now return 0. The scoring system no longer uses metadata-based bonuses.
    # Quality is determined purely by AXIS SCORING of measured metrics.
    #
    # Old behavior (REMOVED):
    # - _calc_resolution_quality_bonus: 4K got +15, 1080p got +5
    # - _calc_bitrate_quality_bonus: Higher bitrate/pixel got up to +10
    # - _calc_hdr_quality_bonus: DV got +10, HDR10 got +7.5
    #
    # Why removed:
    # - Resolution bonus: Same movie, resolution implicit. Let detail+artifacts decide.
    # - Bitrate bonus: Bitrate is not quality. High bitrate can encode garbage.
    # - HDR bonus: DV ≠ better encode. Fake DV exists. Bad HDR grading exists.
    #   HDR should EARN its score, not receive it.
    
    def _downscale_if_needed(
        self,
        frame: np.ndarray,
        max_height: int
    ) -> np.ndarray:
        """Only downscale if explicitly requested"""
        h, w = frame.shape[:2]
        if h > max_height:
            scale = max_height / h
            return cv2.resize(frame, (int(w * scale), max_height), interpolation=cv2.INTER_AREA)
        return frame
    
    def _calc_sharpness(self, gray: np.ndarray) -> float:
        """Calculate sharpness using Laplacian variance (GPU-accelerated if available)"""
        if self.use_gpu and cp is not None:
            try:
                gray_gpu = cp.asarray(gray)
                laplacian = cp_ndimage.laplace(gray_gpu.astype(cp.float64))
                variance = float(cp.var(laplacian).get())
                return variance
            except Exception:
                pass
        # CPU fallback
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        return float(laplacian.var())

    def _calc_acutance(self, gray: np.ndarray) -> float:
        """
        Calculate acutance from the upper-tail edge gradient distribution.

        Compared to simple mean edge density, this is more sensitive to subtle
        detail retention vs mild smoothing.
        """
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
        return float(np.percentile(magnitude, 90))
    
    def _calc_edge_density(self, gray: np.ndarray) -> float:
        """Calculate edge density using Sobel (GPU-accelerated if available)"""
        if self.use_gpu and cp is not None:
            try:
                gray_gpu = cp.asarray(gray.astype(np.float64))
                sobel_x = cp_ndimage.sobel(gray_gpu, axis=1)
                sobel_y = cp_ndimage.sobel(gray_gpu, axis=0)
                magnitude = cp.sqrt(sobel_x**2 + sobel_y**2)
                return float(cp.mean(magnitude).get())
            except Exception:
                pass
        # CPU fallback
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
        return float(np.mean(magnitude))
    
    def _calc_noise(self, gray: np.ndarray) -> float:
        """Calculate noise using MAD estimator (GPU-accelerated if available)"""
        if self.use_gpu and cp is not None:
            try:
                gray_gpu = cp.asarray(gray)
                laplacian = cp_ndimage.laplace(gray_gpu.astype(cp.float64))
                sigma = float(cp.median(cp.abs(laplacian)).get() * 1.4826)
                return sigma
            except Exception:
                pass
        # CPU fallback
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        sigma = np.median(np.abs(laplacian)) * 1.4826
        return float(sigma)
    
    def _calc_chroma_noise(self, frame: np.ndarray) -> float:
        """Calculate chroma noise in YCrCb space (GPU-accelerated if available)"""
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        cr = ycrcb[:, :, 1].astype(float)
        cb = ycrcb[:, :, 2].astype(float)
        
        if self.use_gpu and cp is not None:
            try:
                cr_gpu = cp.asarray(cr)
                cb_gpu = cp.asarray(cb)
                cr_noise = float(cp.std(cp.diff(cr_gpu, axis=0)).get() + cp.std(cp.diff(cr_gpu, axis=1)).get())
                cb_noise = float(cp.std(cp.diff(cb_gpu, axis=0)).get() + cp.std(cp.diff(cb_gpu, axis=1)).get())
                return (cr_noise + cb_noise) / 2
            except Exception:
                pass
        
        # CPU fallback - add epsilon to prevent RuntimeWarning
        cr_diff0 = np.diff(cr, axis=0)
        cr_diff1 = np.diff(cr, axis=1)
        cb_diff0 = np.diff(cb, axis=0)
        cb_diff1 = np.diff(cb, axis=1)
        
        cr_noise = np.std(cr_diff0) + np.std(cr_diff1) if cr_diff0.size > 0 else 0
        cb_noise = np.std(cb_diff0) + np.std(cb_diff1) if cb_diff0.size > 0 else 0
        
        return float((cr_noise + cb_noise) / 2)
    
    def _calc_blocking(self, gray: np.ndarray) -> float:
        """Calculate DCT blocking artifacts"""
        h, w = gray.shape
        block_size = 8
        
        h_crop = (h // block_size) * block_size
        w_crop = (w // block_size) * block_size
        
        if h_crop < block_size * 2 or w_crop < block_size * 2:
            return 0.0
        
        gray_crop = gray[:h_crop, :w_crop]
        
        # Vertical boundaries
        v_boundary = gray_crop[:, block_size::block_size].astype(float)
        v_before = gray_crop[:, block_size-1:w_crop-1:block_size].astype(float)
        min_cols = min(v_boundary.shape[1], v_before.shape[1])
        v_edges = np.abs(v_boundary[:, :min_cols] - v_before[:, :min_cols])
        
        # Horizontal boundaries
        h_boundary = gray_crop[block_size::block_size, :].astype(float)
        h_before = gray_crop[block_size-1:h_crop-1:block_size, :].astype(float)
        min_rows = min(h_boundary.shape[0], h_before.shape[0])
        h_edges = np.abs(h_boundary[:min_rows, :] - h_before[:min_rows, :])
        
        return float((np.mean(v_edges) + np.mean(h_edges)) / 2)
    
    def _calc_banding(self, gray: np.ndarray) -> float:
        """
        Calculate banding (posterisation) as a percentage of smooth-region area.

        Banding is wide FLAT plateaus separated by small steps in areas that should be
        a continuous gradient. Two things are therefore essential:

        1. Restrict the measurement to low-gradient regions. Measuring the whole frame
           just counts edges, and edge density rises with genuine detail and film grain.
        2. Look for flatness, not for large gradients. Grain dithers a gradient and
           *hides* banding, so a grainy frame must not score as more banded.

        The previous implementation counted pixels whose neighbour differed by more
        than 10 levels across the entire frame. That is an edge-density measure: on a
        synthetic test it rated a hard-posterised 16-step gradient (0.83) as *better*
        than the same gradient dithered with grain (1.35), and on real encodes it
        blamed the grainier source in 14 of 15 sampled segments - exactly inverted.
        """
        # Sample for speed on large frames.
        sample_step = max(1, gray.shape[0] // 720)
        sample = gray[::sample_step, ::sample_step].astype(np.float32)
        if sample.size < 256:
            return 0.0

        # Locate genuinely smooth areas (skies, walls, gradients): blur first so grain
        # does not register as structure, then take the least-structured portion.
        blurred = cv2.GaussianBlur(sample, (0, 0), 3.0)
        gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.sqrt(gx * gx + gy * gy)
        # '<=' matters: on synthetic or heavily denoised content more than a quarter of
        # the gradients are exactly zero, so the 25th percentile IS zero and a strict
        # '<' would select no pixels at all and silently report "no banding".
        smooth = grad <= np.percentile(grad, 25)
        if smooth.sum() < 64:
            return 0.0

        # Within smooth areas, a posterised pixel is one whose 3x3 neighbourhood is
        # perfectly flat: the quantiser has collapsed a gradient into a plateau.
        quant = np.round(sample)
        kernel = np.ones((3, 3), np.uint8)
        local_min = cv2.erode(quant, kernel)
        local_max = cv2.dilate(quant, kernel)
        flat = (local_max - local_min) == 0

        return float(flat[smooth].mean() * 100.0)
    
    @staticmethod
    def _calc_texture_retention(gray: np.ndarray) -> float:
        """
        High-frequency energy retained in FLAT regions (film grain and fine texture).

        This is the measurement that separates a denoised encode from a merely smaller
        one, and it is the gap the comparator previously had no way to see. Restricting
        to low-gradient regions is the whole point: measured over the whole frame,
        strong edges dominate and a denoised file looks unchanged.

        Interpretation caveat: for two encodes of the SAME source, more retained
        texture means closer to that source, so higher is better. Across genuinely
        different masters a grain difference may be authorial, which is why this is
        reported alongside edge strength rather than on its own.
        """
        g = gray.astype(np.float32)
        if g.size < 256:
            return 0.0
        blurred = cv2.GaussianBlur(g, (0, 0), 1.2)
        residual = g - blurred                       # high-frequency content

        gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.sqrt(gx * gx + gy * gy)
        # Flattest 40% of the frame: no real edges, so whatever is left is grain/texture.
        flat = grad <= np.percentile(grad, 40)
        if flat.sum() < 64:
            return 0.0
        return float(np.std(residual[flat]))

    @staticmethod
    def _calc_edge_strength(gray: np.ndarray) -> float:
        """
        Gradient magnitude at genuine edges only.

        Paired with texture retention: denoising drops flat-region texture while
        leaving this roughly intact, whereas blur or bitrate starvation drops both.
        """
        g = gray.astype(np.float32)
        if g.size < 256:
            return 0.0
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.sqrt(gx * gx + gy * gy)
        edges = grad >= np.percentile(grad, 90)      # strongest 10% = real structure
        if edges.sum() < 32:
            return 0.0
        return float(np.mean(grad[edges]))

    def _calc_dynamic_range(self, gray: np.ndarray) -> float:
        """Calculate dynamic range (P99 - P1)"""
        p1 = np.percentile(gray, 1)
        p99 = np.percentile(gray, 99)
        return float(p99 - p1)
    
    def _calc_shadow_detail(self, gray: np.ndarray) -> float:
        """Calculate variance in shadow regions"""
        dark_pixels = gray[gray < 30]
        if len(dark_pixels) < 100:
            return 0.0
        return float(np.var(dark_pixels))
    
    def _calc_highlight_detail(self, gray: np.ndarray) -> float:
        """Calculate variance in highlight regions"""
        bright_pixels = gray[gray > 225]
        if len(bright_pixels) < 100:
            return 0.0
        return float(np.var(bright_pixels))


# =============================================================================
# CONVENIENCE FUNCTION
# =============================================================================

def compare_videos_enhanced(
    video1_path: str,
    video2_path: str,
    num_samples: int = 30,
    use_full_resolution: bool = True,
    progress_callback: Optional[Callable[[float, str], None]] = None
) -> EnhancedComparisonResult:
    """
    Enhanced comparison between two videos.
    
    Args:
        video1_path: Path to first video
        video2_path: Path to second video
        num_samples: Number of frame pairs to compare (default 30)
        use_full_resolution: Analyze at native resolution (recommended True)
        progress_callback: Optional progress callback
        
    Returns:
        EnhancedComparisonResult with comprehensive analysis
    """
    comparator = EnhancedVideoComparator(
        video1_path,
        video2_path,
        num_samples=num_samples,
        use_full_resolution=use_full_resolution,
        progress_callback=progress_callback
    )
    return comparator.compare()


# =============================================================================
# CLI INTERFACE
# =============================================================================

if __name__ == '__main__':
    import sys
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    if len(sys.argv) < 3:
        print("Usage: python enhanced_comparator.py <video1> <video2> [num_samples]")
        print("\nEnhanced Video Comparator - Industry-Grade Analysis")
        print("Features:")
        print("  - Full resolution analysis (no downscaling)")
        print("  - Scene-aware smart sampling")
        print("  - NR-IQA (PIQE, BRISQUE)")
        print("  - HDR implementation quality")
        print("  - Film grain vs compression noise")
        print("  - Over-sharpening halo detection")
        print("  - Motion integrity analysis")
        sys.exit(1)
    
    video1 = sys.argv[1]
    video2 = sys.argv[2]
    num_samples = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    
    print("\n" + "=" * 60)
    print("ENHANCED VIDEO COMPARATOR")
    print("=" * 60 + "\n")
    
    result = compare_videos_enhanced(video1, video2, num_samples=num_samples)
    
    # Print results
    print(result.detailed_explanation)
    print(f"\n{result.summary}")
