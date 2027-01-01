#!/usr/bin/env python3
"""
4K Movie Video Comparator
No-reference quality comparison for movies
OPTIMIZED with parallel processing, logging, error handling, and caching
"""

import runtime_bootstrap  # noqa: F401  (MUST be first: loads torch before numpy/cv2/scipy)
import os
# IMPORTANT: Set OpenCV/FFmpeg log levels BEFORE importing cv2
os.environ['OPENCV_LOG_LEVEL'] = 'ERROR'
os.environ['OPENCV_FFMPEG_LOGLEVEL'] = '-8'  # AV_LOG_QUIET
os.environ['OPENCV_FFMPEG_READ_ATTEMPTS'] = '65536'  # Increase for multi-stream files
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')  # Avoid OpenMP runtime clashes (NumPy/Torch)

# torch is preloaded by runtime_bootstrap (above) to avoid Windows DLL load-order issues.

import cv2
try:
    if hasattr(cv2, "setLogLevel"):
        cv2.setLogLevel(4)  # 4 = ERROR only
except Exception:
    pass

import numpy as np
import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional, Callable, Tuple, List, TypedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
import sys
import argparse
import hashlib

# Import custom modules
from frame_cache import FrameCache, SmartFrameCache
from exceptions import (
    VideoValidationError,
    CorruptedVideoError,
    CodecNotSupportedError,
    MediaInfoNotFoundError,
    InsufficientDiskSpaceError
)
from color_analysis import ColorAnalyzer
from html_report_generator import (HTMLReportGenerator, _names, codec_label, display_even, even_axes_title,
                                   folder_name, measured_at_record, picture_leans, provenance_record,
                                   text_metric_lines, text_verdict_lines, text_video_lines)
from config import (
    VideoAnalysisConfig,
    DEFAULT_CONFIG,
    DARK_SCENE_THRESHOLD,
    BRIGHT_SCENE_THRESHOLD,
    SHADOW_PIXEL_THRESHOLD,
    HIGHLIGHT_PIXEL_THRESHOLD,
    BANDING_GRADIENT_THRESHOLD,
    BLACK_CRUSH_LOW_VARIANCE,
    BLACK_CRUSH_MEDIUM_VARIANCE,
    CLIPPING_HIGH_RATIO,
    CLIPPING_MEDIUM_RATIO,
    MOTION_HIGH_THRESHOLD,
    MOTION_MEDIUM_THRESHOLD,
    SHARPNESS_DIFFERENCE_THRESHOLD,
    SHARPNESS_DOWNSCALE_TRIGGER_HEIGHT,
    SHARPNESS_DOWNSCALE_TRIGGER_WIDTH,
    SHARPNESS_DOWNSCALE_TARGET_HEIGHT,
    SHARPNESS_DOWNSCALE_TARGET_WIDTH,
    SHARPNESS_DENOISE_KERNEL_SIZE,
    BITRATE_DIFFERENCE_THRESHOLD,
    HDR_FORMAT_SCORES,
    HDR_FORMAT_HIERARCHY,
    COLOR_SPACE_HIERARCHY,
    AUDIO_CODEC_SCORES,
)
from utils import (
    validate_video_file,
    check_disk_space,
    format_time,
    validate_mediainfo,
    safe_divide,
    clamp,
    ProgressTracker,
    # These three were used below but never imported, so every legacy per-video analysis
    # method (sharpness, banding, blocking, noise) died with NameError.
    downscale_for_analysis,
    eight_bit_scale,
    is_valid_frame,
)
from gpu_accelerator import GPUAccelerator, GPUVideoReader, GPUMemoryManager
from smart_sampler import SmartSampler, SmartSamplingConfig, VideoAlignment, FrameCategory
from nriqa_metrics import NRIQAMetrics
from grain_analyzer import GrainAnalyzer
from halo_detector import HaloDetector
from hdr_implementation import HDRImplementationAnalyzer
from motion_integrity import MotionIntegrityAnalyzer
from fast_comparator import FastVideoComparator, ComparisonResult

# Import enhanced comparator (industry-grade)
try:
    from enhanced_comparator import (
        EnhancedVideoComparator, compare_videos_enhanced, EnhancedComparisonResult,
        ComparisonCancelled,
    )
    ENHANCED_COMPARATOR_AVAILABLE = True
except ImportError:
    ENHANCED_COMPARATOR_AVAILABLE = False

    class ComparisonCancelled(Exception):  # type: ignore[no-redef]
        """Raised when a comparison is stopped through its cancel_event."""

# Optional Neural IQA tiebreaker
try:
    from neural_iqa import NeuralIQA, NeuralIQATiebreaker
    NEURAL_IQA_AVAILABLE = True
except ImportError:
    NEURAL_IQA_AVAILABLE = False

# Try to import MediaInfo
try:
    from pymediainfo import MediaInfo
except ImportError:
    raise MediaInfoNotFoundError()


# ==================== RESULT TYPE DEFINITIONS ====================

class ComparisonResultDict(TypedDict, total=False):
    """Typed shape for the 'comparison' sub-dict returned by compare_videos().
    
    Using total=False because the enhanced and fast paths populate different subsets.
    """
    winner: str
    confidence: float
    confidence_score: float
    video1_score: float
    video2_score: float
    video1_wins: int
    video2_wins: int
    ties: int
    frames_compared: int
    elapsed_seconds: float
    analysis_mode: str
    category_winners: Dict[str, str]
    category_scores: Dict[str, Any]
    metric_details: List[Any]
    summary: str
    detailed_explanation: str
    axis_results: List[Any]
    scene_analysis: Dict[str, Any]
    strengths_v1: List[str]
    strengths_v2: List[str]
    tradeoffs: List[str]
    hdr_warnings: List[str]
    decision_stage: str
    decision_reasons: List[str]
    hard_rule_applied: Optional[str]
    decision_confidence_reason: str
    alignment_confidence: float
    alignment_method: str
    classification: str
    is_equivalent: bool
    equivalence_reason: str


def _json_safe(value: Any) -> Any:
    """Recursively replace non-finite floats (NaN/inf) with None so the JSON is valid."""
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    return value


# ==================== PROGRESSIVE REPORTING ====================

class ProgressiveScoreTracker:
    """Track and report analysis progress in real-time"""
    
    def __init__(self, logger, total_analyses: int = 11):
        self.logger = logger
        self.total_analyses = total_analyses
        self.completed = []
        self.lock = Lock()
    
    def report_completed(self, analysis_name: str, primary_metric: float = 0.0):
        """Report completion of an analysis with optional primary metric"""
        with self.lock:
            self.completed.append((analysis_name, primary_metric))
            progress = len(self.completed)
            
            # Format metric display
            metric_str = f": {primary_metric:.1f}" if primary_metric > 0 else ""
            
            self.logger.info(
                f"  ✓ {analysis_name}{metric_str} ({progress}/{self.total_analyses} complete)"
            )
    
    def get_progress(self) -> Tuple[int, int]:
        """Get (completed, total) analysis count"""
        with self.lock:
            return len(self.completed), self.total_analyses


# Configure logging
def setup_logging(config: VideoAnalysisConfig) -> logging.Logger:
    """Setup logging configuration"""
    logger = logging.getLogger('VideoComparator')
    logger.setLevel(getattr(logging, config.log_level.upper()))
    
    # Remove existing handlers
    logger.handlers.clear()
    
    # Console handler
    if config.verbose:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        console_format = logging.Formatter('%(message)s')
        console_handler.setFormatter(console_format)
        logger.addHandler(console_handler)
    
    # File handler
    if config.log_to_file:
        file_handler = logging.FileHandler(config.log_file)
        file_handler.setLevel(logging.DEBUG)
        file_format = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(file_format)
        logger.addHandler(file_handler)
    
    return logger


class VideoFrameReader:
    """Context manager for safe video frame reading with resource cleanup"""
    
    def __init__(self, video_path: Path, logger: Optional[logging.Logger] = None):
        """
        Initialize video frame reader
        
        Args:
            video_path: Path to video file
            logger: Optional logger instance
        """
        self.video_path = video_path
        self.cap: Optional[cv2.VideoCapture] = None
        self.total_frames = 0
        self.frame_rate = 24.0
        self.logger = logger or logging.getLogger('VideoComparator')
    
    def __enter__(self) -> 'VideoFrameReader':
        """Open video file and validate"""
        try:
            # Try MSMF backend first on Windows (2x faster for 4K)
            # Fall back to default if MSMF fails
            import platform
            if platform.system() == 'Windows':
                self.cap = cv2.VideoCapture(str(self.video_path), cv2.CAP_MSMF)
                if not self.cap.isOpened():
                    # Fallback to default backend
                    self.cap = cv2.VideoCapture(str(self.video_path))
            else:
                self.cap = cv2.VideoCapture(str(self.video_path))
            
            if not self.cap.isOpened():
                raise CorruptedVideoError(str(self.video_path))
            
            self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.frame_rate = self.cap.get(cv2.CAP_PROP_FPS)
            
            if self.total_frames == 0:
                raise CorruptedVideoError(str(self.video_path))
            
            # Try to read first frame to verify
            ret, frame = self.cap.read()
            if not ret or frame is None:
                raise CorruptedVideoError(str(self.video_path))
            
            # Reset to beginning
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            
            return self
            
        except cv2.error as e:
            if self.cap:
                self.cap.release()
            raise VideoValidationError(str(self.video_path), f"OpenCV error: {str(e)}")
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Ensure video capture is released"""
        if self.cap:
            self.cap.release()
            self.cap = None
    
    def sample_frames(self, num_samples: int) -> np.ndarray:
        """
        Get evenly spaced frame indices for sampling (legacy method).
        
        For scene-aware sampling, use sample_frames_smart() instead.
        
        Args:
            num_samples: Number of frames to sample
            
        Returns:
            Array of frame indices
        """
        return np.linspace(
            0,
            self.total_frames - 1,
            min(num_samples, self.total_frames),
            dtype=int
        )
    
    def sample_frames_smart(
        self, 
        num_samples: int,
        skip_start_pct: float = 0.05,
        skip_end_pct: float = 0.05
    ) -> np.ndarray:
        """
        Get frame indices with intro/credits skipping.
        
        Skips the first and last portions of the video to avoid
        logos, intros, and credits that aren't representative
        of the main content quality.
        
        Args:
            num_samples: Number of frames to sample
            skip_start_pct: Percentage of video to skip at start (0.05 = 5%)
            skip_end_pct: Percentage of video to skip at end
            
        Returns:
            Array of frame indices from the main content
        """
        # Calculate skip margins
        start_frame = int(self.total_frames * skip_start_pct)
        end_frame = int(self.total_frames * (1 - skip_end_pct))
        
        # Ensure valid range
        start_frame = max(0, start_frame)
        end_frame = min(self.total_frames - 1, end_frame)
        
        if end_frame <= start_frame:
            # Fall back to full range
            return self.sample_frames(num_samples)
        
        return np.linspace(
            start_frame,
            end_frame,
            min(num_samples, end_frame - start_frame),
            dtype=int
        )
    
    def read_frame(self, frame_index: int) -> Optional[np.ndarray]:
        """
        Read a specific frame
        
        Args:
            frame_index: Index of frame to read
            
        Returns:
            Frame as numpy array or None if failed
        """
        if not self.cap:
            return None
        
        try:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ret, frame = self.cap.read()
            
            if ret and frame is not None:
                return frame
            return None
            
        except Exception as e:
            self.logger.warning(f"Failed to read frame {frame_index}: {e}")
            return None
    
    def read_frames_batch(self, frame_indices: np.ndarray) -> List[np.ndarray]:
        """
        Read multiple frames efficiently (batch operation)
        
        Args:
            frame_indices: Array of frame indices to read
            
        Returns:
            List of frames (may be shorter than indices if some fail)
        """
        frames = []
        if not self.cap:
            return frames
        
        # Sort indices for sequential reading (faster)
        sorted_indices = sorted(enumerate(frame_indices), key=lambda x: x[1])
        
        for orig_idx, frame_idx in sorted_indices:
            try:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
                ret, frame = self.cap.read()
                if ret and frame is not None:
                    frames.append((orig_idx, frame))
            except Exception:
                continue
        
        # Restore original order
        frames.sort(key=lambda x: x[0])
        return [f[1] for f in frames]


class MovieVideoComparator:
    """Main class for comparing video quality"""
    
    # String constants (avoid duplication across methods)
    DOLBY_VISION_FORMAT = 'Dolby Vision'
    VIDEO_1 = 'Video 1'
    VIDEO_2 = 'Video 2'

    # Category name constants
    CAT_HDR_FORMAT = 'HDR Format'
    CAT_COMPRESSION = 'Compression Quality'
    CAT_BIT_DEPTH = 'Bit Depth'
    CAT_COLOR_GAMUT = 'Color Gamut'
    CAT_DETAIL_SI = 'Detail Level (SI)'
    CAT_MOTION_TI = 'Motion Fidelity (TI)'
    CAT_GAMUT_USAGE = 'Gamut Usage'
    CAT_DYNAMIC_RANGE = 'Dynamic Range'
    
    def __init__(
        self,
        video1_path: str,
        video2_path: str,
        config: Optional[VideoAnalysisConfig] = None,
        progress_callback: Optional[Callable[[float, str], None]] = None,
        cancel_event: Optional[Any] = None
    ):
        """
        Initialize video comparator

        Args:
            video1_path: Path to first video
            video2_path: Path to second video
            config: Optional configuration object
            progress_callback: Optional callback for progress updates (percentage, message)
            cancel_event: Optional threading.Event; when set, compare_videos() aborts with
                ComparisonCancelled at its next progress checkpoint (GUI Stop button)
        """
        self.video1_path = Path(video1_path)
        self.video2_path = Path(video2_path)
        self.config = config or DEFAULT_CONFIG
        self.progress_callback = progress_callback
        self.cancel_event = cancel_event
        self.results: Dict[str, Any] = {}
        
        # Setup logging
        self.logger = setup_logging(self.config)

        # If enhanced comparator path is active, GPU compute is handled by CuPy/Torch.
        # Skip OpenCV GPU backend probe to avoid misleading CPU-fallback warnings.
        self._will_use_enhanced = bool(
            ENHANCED_COMPARATOR_AVAILABLE and getattr(self.config, 'enable_smart_sampling', True)
        )

        # Initialize OpenCV GPU accelerator only for legacy/fast comparator path
        self.gpu_accelerator = None
        if self.config.enable_gpu and not self._will_use_enhanced:
            self.gpu_accelerator = GPUAccelerator(logger=self.logger)
            gpu_available, _ = self.gpu_accelerator.check_gpu_available()
            if gpu_available:
                self.logger.info(f"🚀 GPU acceleration enabled: {self.gpu_accelerator.device_name}")
            else:
                self.logger.info(
                    "⚠️ OpenCV GPU backend not available; using CPU for this module "
                    "(CuPy/Torch GPU paths may still be active)."
                )
        elif self.config.enable_gpu and self._will_use_enhanced:
            self.logger.info("ℹ️ Enhanced mode active: using CuPy/Torch GPU path (skipping OpenCV GPU probe).")

        # Initialize NR-IQA metrics (PIQE/BRISQUE/NIQE)
        self.nriqa = NRIQAMetrics(logger=self.logger)
        if self.nriqa.brisque_available:
            self.logger.info("✓ PIQE/BRISQUE/NIQE perceptual quality metrics enabled")

        # Initialize grain analyzer (distinguishes film grain from compression noise)
        self.grain_analyzer = GrainAnalyzer(logger=self.logger)
        self.logger.info("✓ Grain vs noise analyzer enabled")

        # Initialize halo detector (detects artificial sharpening)
        self.halo_detector = HaloDetector()
        self.logger.info("✓ Halo detector enabled (detects over-sharpening)")

        # Initialize HDR implementation quality analyzer
        self.hdr_analyzer = HDRImplementationAnalyzer(logger=self.logger)
        self.logger.info("✓ HDR implementation quality analyzer enabled")

        # Initialize GPU memory manager (for RTX 3050 Ti and similar 4GB cards)
        self.gpu_memory_manager = GPUMemoryManager(
            vram_total_mb=getattr(self.config, 'gpu_vram_total_mb', 4096),
            usage_fraction=getattr(self.config, 'gpu_vram_usage_fraction', 0.6),
            logger=self.logger
        )

        # Initialize motion integrity analyzer (detects frame blending, duplicates, judder)
        self.motion_analyzer = MotionIntegrityAnalyzer(logger=self.logger)
        self.logger.info("✓ Motion integrity analyzer enabled")

        # Initialize Neural IQA tiebreaker (for edge cases)
        self.neural_iqa = None
        if NEURAL_IQA_AVAILABLE and getattr(self.config, 'enable_neural_iqa_tiebreaker', True):
            try:
                self.neural_iqa = NeuralIQATiebreaker(
                    threshold_pct=getattr(self.config, 'neural_iqa_threshold_pct', 5.0),
                    logger=self.logger
                )
                self.logger.info("✓ Neural IQA tiebreaker enabled (NIMA for edge cases)")
            except Exception as e:
                self.logger.warning(f"⚠️ Neural IQA not available: {e}")

        # Initialize color analyzer
        self.color_analyzer = ColorAnalyzer(logger=self.logger)
        
        # Initialize HTML generator
        self.html_generator = HTMLReportGenerator()
        
        # Initialize smart sampler for scene-aware sampling
        if self.config.enable_smart_sampling:
            smart_config = SmartSamplingConfig(
                skip_start_seconds=self.config.skip_intro_seconds,
                skip_end_seconds=self.config.skip_credits_seconds,
                enable_alignment=self.config.enable_video_alignment,
            )
            self.smart_sampler = SmartSampler(config=smart_config, logger=self.logger)
            self.logger.info("✓ Smart scene-aware sampling enabled")
            self.video_alignment: Optional[VideoAlignment] = None
        else:
            self.smart_sampler = None
            self.video_alignment = None
        
        # Frame cache for parallel analysis (eliminates redundant frame reads)
        self.frame_cache: Optional[FrameCache] = None
        
        # Validate MediaInfo is available
        validate_mediainfo()
        
        # Validate video files
        self.logger.info("Validating video files...")
        validate_video_file(self.video1_path, check_readable=True)
        validate_video_file(self.video2_path, check_readable=True)
        
        # Generate config hash (kept for potential future use)
        self.config_hash = self._generate_config_hash()
    
    def _generate_config_hash(self) -> str:
        """Generate hash of configuration for cache key"""
        config_str = json.dumps(self.config.to_dict(), sort_keys=True)
        return hashlib.md5(config_str.encode()).hexdigest()[:8]
    
    def _update_progress(self, percentage: float, message: str) -> None:
        """Update progress if callback is set (also a cancellation checkpoint)"""
        cancel_event = getattr(self, 'cancel_event', None)
        if cancel_event is not None and cancel_event.is_set():
            raise ComparisonCancelled("comparison cancelled by user")
        if self.progress_callback:
            self.progress_callback(percentage, message)
    
    def _analyze_video_with_progress(self, video_path: Path, video_id: str) -> Dict[str, Any]:
        """
        Wrapper for analyze_video that tracks progress for GUI updates.
        
        Args:
            video_path: Path to video file
            video_id: 'video1' or 'video2' for progress tracking
            
        Returns:
            Complete analysis results dictionary
        """
        # Track which video we're analyzing for progress updates
        self._current_video_id = video_id
        result = self.analyze_video(video_path)
        
        # Mark this video as complete
        if hasattr(self, '_analysis_progress'):
            self._analysis_progress[video_id] = 100
            # Update overall progress (each video is 40% of total, 10-90%)
            avg_progress = (self._analysis_progress.get('video1', 0) + 
                           self._analysis_progress.get('video2', 0)) / 2
            overall = 10 + (avg_progress * 0.8)  # 10% to 90%
            self._update_progress(overall, f"Analyzed {video_path.name}")
        
        return result
    
    def _update_analysis_progress(self, step: int, total_steps: int, step_name: str) -> None:
        """
        Update progress during video analysis.
        
        Args:
            step: Current step number (1-based)
            total_steps: Total number of steps
            step_name: Name of current analysis step
        """
        if not hasattr(self, '_analysis_progress'):
            return
        
        video_id = getattr(self, '_current_video_id', 'video1')
        video_progress = (step / total_steps) * 100
        self._analysis_progress[video_id] = video_progress
        
        # Calculate overall progress (10% to 90% is analysis phase)
        avg_progress = (self._analysis_progress.get('video1', 0) + 
                       self._analysis_progress.get('video2', 0)) / 2
        overall = 10 + (avg_progress * 0.8)
        
        self._update_progress(overall, f"{step_name}")
    
    def _downscale_for_analysis(
        self,
        image: np.ndarray,
        target_height: int = 720,
        target_width: int = 1280,
        bit_depth: int = 8
    ) -> np.ndarray:
        """Delegate to shared utility in utils.py."""
        return downscale_for_analysis(image, target_height, target_width, bit_depth)
    
    def _get_video_bit_depth(self, video_path: Path) -> int:
        """
        Get bit depth of video from cached metadata or extract it.
        
        Returns:
            Bit depth (8, 10, or 12)
        """
        # Check if we have cached metadata
        cache_key = f"bit_depth_{video_path}"
        if hasattr(self, '_bit_depth_cache'):
            if cache_key in self._bit_depth_cache:
                return self._bit_depth_cache[cache_key]
        else:
            self._bit_depth_cache = {}
        
        # Extract from MediaInfo
        try:
            media_info = MediaInfo.parse(str(video_path))
            for track in media_info.tracks:
                if track.track_type == 'Video':
                    bit_depth = track.bit_depth or 8
                    self._bit_depth_cache[cache_key] = int(bit_depth)
                    return int(bit_depth)
        except Exception:
            pass
        
        # Default to 8-bit if unknown
        self._bit_depth_cache[cache_key] = 8
        return 8

    # ==================== METADATA EXTRACTION ====================
    
    def extract_full_metadata(self, video_path: Path) -> Dict[str, Any]:
        """
        Extract comprehensive metadata using MediaInfo
        
        Args:
            video_path: Path to video file
            
        Returns:
            Dictionary containing video, audio, and file metadata
        """
        try:
            media_info = MediaInfo.parse(str(video_path))
        except Exception as e:
            self.logger.error(f"Failed to parse media info: {e}")
            raise VideoValidationError(str(video_path), f"MediaInfo parse error: {e}")
        
        video_data = {}
        audio_data = {}
        
        for track in media_info.tracks:
            if track.track_type == 'Video':
                video_data = {
                    'codec': track.format,
                    'codec_profile': track.format_profile,
                    'width': track.width,
                    'height': track.height,
                    'aspect_ratio': track.display_aspect_ratio,
                    'frame_rate': float(track.frame_rate) if track.frame_rate else 24.0,
                    'frame_count': track.frame_count,
                    'bitrate': track.bit_rate,
                    'duration': track.duration,
                    
                    # Color info
                    'bit_depth': track.bit_depth,
                    'color_space': track.color_space,
                    'chroma_subsampling': track.chroma_subsampling,
                    'color_range': track.color_range,
                    'color_primaries': track.color_primaries,
                    'transfer_characteristics': track.transfer_characteristics,
                    'matrix_coefficients': track.matrix_coefficients,
                    
                    # HDR info
                    'hdr_format': track.hdr_format,
                    'hdr_format_commercial': track.hdr_format_commercial,
                    'hdr_format_compatibility': track.hdr_format_compatibility,
                    
                    # HDR metadata
                    'max_content_light_level': track.maximum_content_light_level,
                    'max_frame_average_light_level': track.maximum_frameaverage_light_level,
                    'mastering_display_color_primaries': track.mastering_display_color_primaries,
                    'mastering_display_luminance': track.mastering_display_luminance,
                }
                
                # Validate HDR metadata if HDR format is claimed
                self._validate_hdr_metadata(video_data)
            
            elif track.track_type == 'Audio':
                audio_data = {
                    'codec': track.format,
                    'channels': track.channel_s,
                    'channel_layout': track.channel_layout,
                    'bitrate': track.bit_rate,
                    'sampling_rate': track.sampling_rate,
                }
        
        return {
            'video': video_data,
            'audio': audio_data,
            'file_size': video_path.stat().st_size
        }
    
    def _validate_hdr_metadata(self, video_data: Dict[str, Any]) -> None:
        """Validate HDR metadata is present when HDR format is claimed"""
        hdr_format = video_data.get('hdr_format_commercial')
        
        if hdr_format and hdr_format != 'SDR':
            bit_depth = video_data.get('bit_depth', 8)
            
            # HDR should be at least 10-bit
            if bit_depth < 10:
                self.logger.warning(
                    f"Video claims {hdr_format} but only has {bit_depth}-bit depth. "
                    "This may be fake HDR."
                )
            
            # Check for HDR metadata
            if not video_data.get('max_content_light_level'):
                self.logger.warning(
                    f"Video claims {hdr_format} but missing MaxCLL metadata"
                )
    
    # ==================== QUALITY METRICS ====================
    
    @staticmethod
    def _empty_sharpness_result() -> Dict[str, Any]:
        """Return a default empty sharpness result dictionary."""
        return {
            'mean': 0.0, 'median': 0.0, 'std': 0.0,
            'halo_score': 0.0, 'halo_severity': 'unknown',
            'is_over_sharpened': False, 'sharpness_penalty': 0.0,
            'adjusted_mean': 0.0
        }

    @staticmethod
    def _effective_analysis_size(width: int, height: int) -> Tuple[int, int]:
        """(w, h) a video of this size is analysed at: >1440p is scaled to the 1080p target."""
        if height > SHARPNESS_DOWNSCALE_TRIGGER_HEIGHT or width > SHARPNESS_DOWNSCALE_TRIGGER_WIDTH:
            scale = min(SHARPNESS_DOWNSCALE_TARGET_HEIGHT / height,
                        SHARPNESS_DOWNSCALE_TARGET_WIDTH / width)
            return max(1, int(round(width * scale))), max(1, int(round(height * scale)))
        return int(width), int(height)

    def _common_analysis_size(self) -> Optional[Tuple[int, int]]:
        """
        One analysis resolution for BOTH videos of the pair: the smaller of the two
        (each already capped by the 4K->1080p rule). Per-pixel Laplacian variance depends
        on pixel count, so measuring each video at its own native size (1440p vs 1080p
        was never downscaled) rewarded the lower-resolution file.
        """
        cached = getattr(self, '_common_size_cache', None)
        if cached is not None:
            return cached
        sizes = []
        for path in (getattr(self, 'video1_path', None), getattr(self, 'video2_path', None)):
            if path is None:
                continue
            cap = cv2.VideoCapture(str(path))
            try:
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            finally:
                cap.release()
            if w > 0 and h > 0:
                sizes.append(self._effective_analysis_size(w, h))
        if len(sizes) < 2:
            return None  # cannot establish a common size: fall back to per-frame rule
        self._common_size_cache = min(sizes, key=lambda wh: wh[0] * wh[1])
        return self._common_size_cache

    @staticmethod
    def _resize_to_common(frame: np.ndarray, size: Optional[Tuple[int, int]]) -> np.ndarray:
        """Shrink ``frame`` (keeping aspect) so it fits inside ``size``; never upscales."""
        if size is None:
            return frame
        h, w = frame.shape[:2]
        tw, th = size
        if w <= tw and h <= th:
            return frame
        scale = min(tw / w, th / h)
        return cv2.resize(frame, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                          interpolation=cv2.INTER_AREA)

    @staticmethod
    def _calc_cpu_sharpness_scores(frames: List[np.ndarray],
                                   target_size: Optional[Tuple[int, int]] = None) -> List[float]:
        """Calculate sharpness scores on CPU at a common resolution (default: 4K->1080p rule)."""
        scores = []
        for frame in frames:
            if not is_valid_frame(frame):
                continue
            frame = MovieVideoComparator._resize_to_common(frame, target_size)
            h, w = frame.shape[:2]
            if h > SHARPNESS_DOWNSCALE_TRIGGER_HEIGHT or w > SHARPNESS_DOWNSCALE_TRIGGER_WIDTH:
                scale = min(
                    SHARPNESS_DOWNSCALE_TARGET_HEIGHT / h,
                    SHARPNESS_DOWNSCALE_TARGET_WIDTH / w,
                )
                frame = cv2.resize(frame, None, fx=scale, fy=scale,
                                   interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray_denoised = cv2.GaussianBlur(gray, SHARPNESS_DENOISE_KERNEL_SIZE, 0)
            laplacian = cv2.Laplacian(gray_denoised, cv2.CV_16S)
            scores.append(float(np.var(laplacian.astype(np.float32))))
        return scores

    def calculate_sharpness(
        self,
        video_path: Path,
        num_samples: Optional[int] = None
    ) -> Dict[str, float]:
        """
        Calculate video sharpness using Laplacian variance
        Uses GPU batch processing for efficiency when available
        Also detects halos/over-sharpening and applies penalty
        
        Args:
            video_path: Path to video file
            num_samples: Number of frames to sample (uses config default if None)
            
        Returns:
            Dictionary with mean, median, std of sharpness scores, plus halo metrics
        """
        if num_samples is None:
            num_samples = self.config.sharpness_samples
        
        use_gpu_batch = (self.gpu_accelerator is not None and 
                         self.gpu_accelerator.gpu_available and
                         self.gpu_accelerator.backend.value == 'cuda')
        
        # Use cached frames if available (MASSIVE speedup!)
        if self.frame_cache:
            frames = self.frame_cache.get_frames()
        else:
            with VideoFrameReader(video_path, self.logger) as reader:
                if self.config.enable_smart_sampling:
                    frame_indices = reader.sample_frames_smart(num_samples)
                else:
                    frame_indices = reader.sample_frames(num_samples)
                frames = reader.read_frames_batch(frame_indices)
        
        if not frames:
            return self._empty_sharpness_result()

        # Both videos of the pair are measured at the same resolution (GPU and CPU paths)
        common_size = self._common_analysis_size()
        if common_size is not None:
            frames = [self._resize_to_common(f, common_size) if is_valid_frame(f) else f
                      for f in frames]
        
        # GPU batch processing - upload once, process all, download results
        if use_gpu_batch:
            try:
                batch_results = self.gpu_accelerator.process_frames_batch_optimized(
                    frames, operations=['sharpness']
                )
                sharpness_scores = [s / 100.0 for s in batch_results.get('sharpness', [])]
            except Exception as e:
                self.logger.warning(f"GPU batch failed, using CPU: {e}")
                use_gpu_batch = False
        
        if not use_gpu_batch:
            sharpness_scores = self._calc_cpu_sharpness_scores(frames, common_size)
        
        if not sharpness_scores:
            return self._empty_sharpness_result()
        
        raw_mean = float(np.mean(sharpness_scores))
        raw_median = float(np.median(sharpness_scores))
        raw_std = float(np.std(sharpness_scores))
        
        # Use subset of frames for halo analysis
        frames_for_halo = frames[:20] if len(frames) > 20 else frames
        
        # Get bit depth for HDR-aware halo analysis
        halo_bit_depth = self._get_video_bit_depth(video_path)
        
        # Analyze for halos (artificial sharpening artifacts)
        halo_metrics = self.halo_detector.analyze_video_sequence(
            frames_for_halo, bit_depth=halo_bit_depth
        )
        
        # Apply sharpness penalty based on halo detection
        # Over-sharpened videos get their sharpness score reduced
        penalty = halo_metrics.get('sharpness_penalty', 0.0)
        adjusted_mean = raw_mean * (1.0 - penalty)
        
        return {
            'mean': raw_mean,
            'median': raw_median,
            'std': raw_std,
            # Halo detection results
            'halo_score': halo_metrics.get('halo_score', 0.0),
            'halo_severity': halo_metrics.get('halo_severity', 'unknown'),
            'is_over_sharpened': halo_metrics.get('is_over_sharpened', False),
            'gradient_reversals': halo_metrics.get('gradient_reversals', 0.0),
            'ring_intensity': halo_metrics.get('ring_intensity', 0.0),
            'edge_symmetry': halo_metrics.get('edge_symmetry', 0.0),
            'sharpness_penalty': penalty,
            # Adjusted sharpness after halo penalty
            'adjusted_mean': adjusted_mean
        }
    
    def analyze_dynamic_range(
        self,
        video_path: Path,
        num_samples: Optional[int] = None
    ) -> Dict[str, float]:
        """
        Analyze dynamic range and contrast
        Optimized: downscales for speed, percentiles from sampling
        
        Args:
            video_path: Path to video file
            num_samples: Number of frames to sample
            
        Returns:
            Dictionary with contrast ratio and dynamic range metrics
        """
        if num_samples is None:
            num_samples = self.config.dynamic_range_samples
        
        # Get bit depth for HDR-aware processing
        bit_depth = self._get_video_bit_depth(video_path)
        
        with VideoFrameReader(video_path, self.logger) as reader:
            frame_indices = reader.sample_frames(num_samples)
            contrast_ratios = []
            dynamic_ranges = []
            
            for idx in frame_indices:
                frame = reader.read_frame(idx)
                if frame is None:
                    continue
                
                # HDR-aware downscaling
                frame = self._downscale_for_analysis(
                    frame,
                    target_height=720,
                    target_width=1280,
                    bit_depth=bit_depth
                )
                
                # Convert to YUV to get luminance
                yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)
                y_channel = yuv[:, :, 0].astype(np.float32)
                
                # Sample pixels for faster percentile calculation
                if y_channel.size > 100000:
                    sample = y_channel[::4, ::4].flatten()
                else:
                    sample = y_channel.flatten()
                
                # Calculate percentiles to avoid outliers
                min_lum = float(np.percentile(sample, 1))
                max_lum = float(np.percentile(sample, 99))
                
                # Normalize to 0-255 range for comparable scores
                if bit_depth > 8:
                    max_val = (2 ** bit_depth) - 1
                    scale = 255.0 / max_val
                    min_lum *= scale
                    max_lum *= scale
                
                dynamic_range = max_lum - min_lum
                contrast_ratio = safe_divide(max_lum, min_lum + 1, default=1.0)
                
                dynamic_ranges.append(dynamic_range)
                contrast_ratios.append(contrast_ratio)
            
            return {
                'contrast_ratio': float(np.mean(contrast_ratios)),
                'dynamic_range': float(np.mean(dynamic_ranges)),
                'contrast_std': float(np.std(contrast_ratios))
            }
    
    def detect_artifacts(
        self,
        video_path: Path,
        num_samples: Optional[int] = None
    ) -> Dict[str, float]:
        """
        Detect compression artifacts and perceptual quality
        Uses GPU batch processing for efficiency when available
        
        Args:
            video_path: Path to video file
            num_samples: Number of frames to sample
            
        Returns:
            Dictionary with blocking, banding, noise, and perceptual quality scores
        """
        if num_samples is None:
            num_samples = self.config.artifact_samples
        
        # Get bit depth for HDR-aware processing
        bit_depth = self._get_video_bit_depth(video_path)
        
        use_gpu_batch = (self.gpu_accelerator is not None and 
                         self.gpu_accelerator.gpu_available and
                         self.gpu_accelerator.backend.value == 'cuda')
        
        with VideoFrameReader(video_path, self.logger) as reader:
            frame_indices = reader.sample_frames(num_samples)
            
            # Read all frames at once for batch processing
            frames = reader.read_frames_batch(frame_indices)
            
            if not frames:
                return {
                    'blocking': 0.0, 'banding': 0.0, 'noise': 0.0,
                    'piqe': 50.0, 'brisque': 50.0, 'niqe': 5.0,
                    'perceptual_quality': 50.0, 'grain_score': 0.0,
                    'noise_penalty': 0.5, 'grain_classification': 'unknown',
                    'luma_noise': 0.0, 'chroma_noise': 0.0,
                    'luma_chroma_ratio': 1.0, 'temporal_consistency': 0.0
                }
            
            blocking_scores = []
            banding_scores = []
            noise_scores = []
            
            # GPU batch processing for noise estimation
            if use_gpu_batch:
                try:
                    batch_results = self.gpu_accelerator.process_frames_batch_optimized(
                        frames, operations=['noise']
                    )
                    noise_scores = batch_results.get('noise', [])
                except Exception as e:
                    self.logger.warning(f"GPU batch noise failed: {e}")
                    use_gpu_batch = False
            
            # Process each frame for blocking/banding (these need per-frame analysis)
            for frame in frames:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                
                # Blocking detection (8x8 DCT block artifacts)
                # Pass bit_depth for HDR-aware processing
                blocking = self._detect_blocking(gray, bit_depth=bit_depth)
                blocking_scores.append(blocking)
                
                # Banding detection (gradient smoothness)
                # For HDR, banding thresholds need adjustment
                banding = self._detect_banding(gray, bit_depth=bit_depth)
                banding_scores.append(banding)
                
                # CPU noise if GPU batch failed
                if not use_gpu_batch:
                    noise = self._estimate_noise(gray, bit_depth=bit_depth)
                    noise_scores.append(noise)
            
            # Use subset for NR-IQA (limit to 30 for speed)
            sampled_frames = frames[:30] if len(frames) > 30 else frames
            
            # Calculate NR-IQA metrics (PIQE primary, BRISQUE secondary, NIQE info)
            nriqa_result = self.nriqa.analyze_video_quality(
                sampled_frames, 
                downscale_4k=True,
                bit_depth=bit_depth
            )
            
            # Analyze grain vs compression noise
            # Use subset of frames for temporal analysis (need consecutive-ish frames)
            grain_frames = sampled_frames[:min(10, len(sampled_frames))]
            grain_result = self.grain_analyzer.analyze_grain_vs_noise(
                grain_frames,
                downscale_4k=True,
                bit_depth=bit_depth
            )
            
            return {
                'blocking': float(np.mean(blocking_scores)),
                'banding': float(np.mean(banding_scores)),
                'noise': float(np.mean(noise_scores)),
                # NR-IQA metrics (PIQE primary, BRISQUE secondary)
                'piqe': nriqa_result['piqe_mean'],
                'brisque': nriqa_result['brisque_mean'],
                'niqe': nriqa_result['niqe_mean'],
                'perceptual_quality': nriqa_result['perceptual_quality'],
                # Grain vs Noise analysis
                'grain_score': grain_result['grain_score'],           # 0-100, higher=more grain-like
                'noise_penalty': grain_result['noise_penalty'],       # 0-1, penalty for bad noise
                'grain_classification': grain_result['classification'],  # 'film_grain', 'compression_noise', 'mixed'
                'luma_noise': grain_result['luma_noise'],
                'chroma_noise': grain_result['chroma_noise'],
                'luma_chroma_ratio': grain_result['luma_chroma_ratio'],
                'temporal_consistency': grain_result['temporal_consistency']
            }
    
    def _detect_blocking(self, gray_image: np.ndarray, bit_depth: int = 8) -> float:
        """
        Detect DCT blocking artifacts (8x8 block boundaries)
        Optimized: uses vectorized operations and downscaling for speed
        HDR-aware: preserves bit depth for 10-bit/12-bit content
        
        Args:
            gray_image: Grayscale image
            bit_depth: Source bit depth (8, 10, or 12)
        """
        # HDR-aware downscaling - preserves precision for 10/12-bit content
        gray_image = self._downscale_for_analysis(
            gray_image, 
            target_height=720, 
            target_width=1280,
            bit_depth=bit_depth
        )
        
        # Try GPU acceleration first
        if self.gpu_accelerator:
            try:
                return self.gpu_accelerator.detect_blockiness_gpu(gray_image)
            except Exception:
                pass  # Fall back to CPU
        
        # CPU fallback - vectorized approach (much faster than loops)
        h, _ = gray_image.shape[:2]
        block_size = 4 if h <= 720 else 8  # Proportional to resolution
        
        # Calculate edge strength at block boundaries vs within blocks
        # Use float32 for HDR precision
        gray_float = gray_image.astype(np.float32)
        v_edges = np.abs(gray_float[:, block_size:] - gray_float[:, :-block_size])
        h_edges = np.abs(gray_float[block_size:, :] - gray_float[:-block_size, :])
        
        # Normalize based on bit depth (so 10-bit and 8-bit scores are comparable)
        max_val = (2 ** bit_depth) - 1 if bit_depth > 8 else 255
        scale_factor = 255.0 / max_val
        
        # Average edge strength (higher = more blocking visible)
        return float((v_edges.mean() + h_edges.mean()) / 2 * scale_factor)
    
    def _detect_banding(self, gray_image: np.ndarray, bit_depth: int = 8) -> float:
        """
        Detect color banding in gradients
        Optimized: uses sampling for faster histogram analysis
        HDR-aware: adjusts thresholds for 10-bit/12-bit content
        
        Args:
            gray_image: Grayscale image
            bit_depth: Source bit depth (8, 10, or 12)
        """
        # HDR-aware downscaling
        gray_image = self._downscale_for_analysis(
            gray_image,
            target_height=720,
            target_width=1280,
            bit_depth=bit_depth
        )
        
        # Work in 8-bit-equivalent units, decided by what the ARRAY actually holds, not by
        # the container's bit-depth label. OpenCV decodes 10-bit files as 8-bit, which
        # downscale_for_analysis then places in the 10-bit code range; such a frame still
        # contains at most 256 distinct levels, so comparing its unique-value count with
        # 200 * 2**(bit_depth-8) = 800 made EVERY 10-bit source score ~0.68 "banded".
        scale = eight_bit_scale(gray_image, bit_depth)
        if scale != 1.0:
            gray_image = np.clip(np.round(gray_image.astype(np.float32) * scale), 0, 255).astype(np.uint8)
        elif gray_image.dtype != np.uint8:
            gray_image = np.clip(gray_image, 0, 255).astype(np.uint8)
        bit_depth = 8

        # Try GPU acceleration first
        if self.gpu_accelerator:
            try:
                return self.gpu_accelerator.detect_banding_gpu(gray_image)
            except Exception:
                pass  # Fall back to CPU
        
        # CPU fallback - optimized using sampling
        # Sample every 4th pixel for speed (16x faster)
        sample = gray_image[::4, ::4].flatten()
        
        # Count unique values - banding has fewer unique values
        # For HDR, we expect MORE unique values (10-bit = 1024 vs 8-bit = 256)
        unique_values = len(np.unique(sample))
        
        # Adjust expected unique values based on bit depth
        # 8-bit: expect ~200 unique values in smooth gradients
        # 10-bit: expect ~800 unique values  
        # 12-bit: expect ~3200 unique values
        expected_unique = 200 * (2 ** (bit_depth - 8)) if bit_depth > 8 else 200
        
        # Also check gradient smoothness
        gray_float = gray_image.astype(np.float32)
        grad_y = np.abs(np.diff(gray_float, axis=0))
        grad_x = np.abs(np.diff(gray_float, axis=1))
        
        # Adjust banding threshold for bit depth
        # Higher bit depth = finer gradients expected, so use stricter threshold
        banding_threshold = BANDING_GRADIENT_THRESHOLD * (2 ** (bit_depth - 8)) if bit_depth > 8 else BANDING_GRADIENT_THRESHOLD
        
        # Count sudden jumps in gradients (banding)
        y_jumps = np.sum(grad_y > banding_threshold) / grad_y.size
        x_jumps = np.sum(grad_x > banding_threshold) / grad_x.size
        
        # Combine metrics: low unique values + high jumps = banding
        banding_from_unique = max(0.0, 1.0 - unique_values / expected_unique)
        banding_from_jumps = (y_jumps + x_jumps) / 2
        
        return float(banding_from_unique * 0.4 + banding_from_jumps * 0.6)
    
    def _estimate_noise(self, gray_image: np.ndarray, bit_depth: int = 8) -> float:
        """
        Estimate noise level using median absolute deviation
        Optimized: downscales for speed and samples for faster MAD calculation
        HDR-aware: preserves precision for 10-bit/12-bit content
        
        Args:
            gray_image: Grayscale image
            bit_depth: Source bit depth (8, 10, or 12)
        """
        # HDR-aware downscaling
        gray_image = self._downscale_for_analysis(
            gray_image,
            target_height=720,
            target_width=1280,
            bit_depth=bit_depth
        )
        
        # Try GPU acceleration first
        if self.gpu_accelerator:
            try:
                return self.gpu_accelerator.estimate_noise_gpu(gray_image)
            except Exception:
                pass  # Fall back to CPU
        
        # CPU fallback - use appropriate depth for Laplacian
        # For HDR (16-bit after downscale), use CV_32F for precision
        if bit_depth > 8:
            laplacian = cv2.Laplacian(gray_image.astype(np.float32), cv2.CV_32F)
        else:
            laplacian = cv2.Laplacian(gray_image, cv2.CV_16S)
        
        # Sample every 4th pixel for much faster MAD calculation
        sample = laplacian[::4, ::4].flatten().astype(np.float32)
        median_val = np.median(sample)
        mad = np.median(np.abs(sample - median_val))
        sigma = 1.4826 * mad  # Convert MAD to standard deviation
        
        # Normalize to 8-bit equivalent for comparable scores
        if bit_depth > 8:
            max_val = (2 ** bit_depth) - 1
            sigma = sigma * 255.0 / max_val
        
        return float(sigma)
    
    def analyze_color_quality(
        self,
        video_path: Path,
        num_samples: Optional[int] = None
    ) -> Dict[str, float]:
        """
        Analyze color saturation and quality
        HDR-aware: preserves wide color gamut precision
        
        Args:
            video_path: Path to video file
            num_samples: Number of frames to sample
            
        Returns:
            Dictionary with saturation and color variance metrics
        """
        if num_samples is None:
            num_samples = self.config.color_samples
        
        # Get bit depth for HDR-aware processing
        bit_depth = self._get_video_bit_depth(video_path)
        
        with VideoFrameReader(video_path, self.logger) as reader:
            frame_indices = reader.sample_frames(num_samples)
            saturation_scores = []
            color_variances = []
            
            for idx in frame_indices:
                frame = reader.read_frame(idx)
                if frame is None:
                    continue
                
                # HDR-aware downscaling
                frame = self._downscale_for_analysis(
                    frame,
                    target_height=720,
                    target_width=1280,
                    bit_depth=bit_depth
                )
                
                # Convert to HSV (works with both 8-bit and 16-bit)
                # For 16-bit, convert to float first for proper HSV conversion
                if frame.dtype == np.uint16:
                    frame_float = frame.astype(np.float32) / 65535.0
                    hsv = cv2.cvtColor(frame_float, cv2.COLOR_BGR2HSV)
                    saturation = hsv[:, :, 1] * 255  # Scale to 0-255 for comparison
                else:
                    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                    saturation = hsv[:, :, 1].astype(np.float32)
                
                # Sample for faster statistics on large images
                if saturation.size > 100000:
                    sat_sample = saturation[::4, ::4].flatten()
                else:
                    sat_sample = saturation.flatten()
                
                saturation_scores.append(float(np.mean(sat_sample)))
                color_variances.append(float(np.var(sat_sample)))
            
            return {
                'saturation': float(np.mean(saturation_scores)),
                'color_variance': float(np.mean(color_variances))
            }
    
    # ==================== SCENE-SPECIFIC ANALYSIS ====================
    
    def _collect_scene_frames(
        self,
        video_path: Path,
        num_samples: int,
        brightness_test: callable,
        cache_category: str
    ) -> List[np.ndarray]:
        """Collect frames matching a brightness criterion, using cache if available."""
        if self.frame_cache and isinstance(self.frame_cache, SmartFrameCache):
            return self.frame_cache.get_subset_by_category(cache_category)

        frames = []
        with VideoFrameReader(video_path, self.logger) as reader:
            if self.config.enable_smart_sampling:
                frame_indices = reader.sample_frames_smart(num_samples * 3)
            else:
                frame_indices = reader.sample_frames(num_samples * 3)

            for idx in frame_indices:
                frame = reader.read_frame(idx)
                if frame is None:
                    continue
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if brightness_test(np.mean(gray)):
                    frames.append(frame)
        return frames

    def analyze_dark_scenes(
        self,
        video_path: Path,
        num_samples: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Analyze performance in dark scenes
        
        Args:
            video_path: Path to video file
            num_samples: Number of frames to sample
            
        Returns:
            Dictionary with dark scene performance metrics
        """
        if num_samples is None:
            num_samples = self.config.dark_scene_samples
        
        frames = self._collect_scene_frames(
            video_path, num_samples,
            lambda b: b < DARK_SCENE_THRESHOLD,
            'dark'
        )
        
        dark_scenes = []
        for frame in frames:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            avg_brightness = np.mean(gray)
            
            # Check shadow detail
            shadow_pixels = gray[gray < SHADOW_PIXEL_THRESHOLD]
            if len(shadow_pixels) > 0:
                shadow_variance = np.var(shadow_pixels)
                dark_scenes.append({
                    'detail': shadow_variance,
                    'avg_brightness': avg_brightness
                })
        
        # Process results after loop completes
        if not dark_scenes:
            return {
                'dark_detail': 0.0,
                'black_crush_risk': 'low',
                'dark_scene_count': 0
            }
        
        avg_detail = np.mean([s['detail'] for s in dark_scenes])
        
        # Black crush detection: very low variance in shadows
        if avg_detail < BLACK_CRUSH_LOW_VARIANCE:
            black_crush_risk = 'high'
        elif avg_detail < BLACK_CRUSH_MEDIUM_VARIANCE:
            black_crush_risk = 'medium'
        else:
            black_crush_risk = 'low'
        
        return {
            'dark_detail': float(avg_detail),
            'black_crush_risk': black_crush_risk,
            'dark_scene_count': len(dark_scenes)
        }
    
    def analyze_bright_scenes(
        self,
        video_path: Path,
        num_samples: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Analyze performance in bright/HDR scenes
        
        Args:
            video_path: Path to video file
            num_samples: Number of frames to sample
            
        Returns:
            Dictionary with bright scene performance metrics
        """
        if num_samples is None:
            num_samples = self.config.bright_scene_samples
        
        frames = self._collect_scene_frames(
            video_path, num_samples,
            lambda b: b > BRIGHT_SCENE_THRESHOLD,
            'bright'
        )
        
        bright_scenes = []
        for frame in frames:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            avg_brightness = np.mean(gray)
            
            # Check highlight detail
            highlight_pixels = gray[gray > HIGHLIGHT_PIXEL_THRESHOLD]
            if len(highlight_pixels) > 0:
                highlight_variance = np.var(highlight_pixels)
                clipped_pixels = np.sum(gray >= 255) / gray.size
                
                bright_scenes.append({
                    'detail': highlight_variance,
                    'clipping_ratio': clipped_pixels,
                    'avg_brightness': avg_brightness
                })
        
        # Process results after loop completes
        if not bright_scenes:
            return {
                'highlight_detail': 0.0,
                'clipping_risk': 'low',
                'bright_scene_count': 0
            }
        
        avg_detail = np.mean([s['detail'] for s in bright_scenes])
        avg_clipping = np.mean([s['clipping_ratio'] for s in bright_scenes])
        
        if avg_clipping > CLIPPING_HIGH_RATIO:
            clipping_risk = 'high'
        elif avg_clipping > CLIPPING_MEDIUM_RATIO:
            clipping_risk = 'medium'
        else:
            clipping_risk = 'low'
        
        return {
            'highlight_detail': float(avg_detail),
            'clipping_risk': clipping_risk,
            'clipping_ratio': float(avg_clipping),
            'bright_scene_count': len(bright_scenes)
        }
    
    def analyze_hdr_implementation(
        self,
        video_path: Path,
        num_samples: int = 30
    ) -> Dict[str, Any]:
        """
        Analyze HDR implementation quality beyond format metadata.
        
        Evaluates shadow detail, midtones, and highlights to ensure
        a Dolby Vision file with bad implementation doesn't automatically
        beat a well-graded HDR10 or SDR master.
        
        Args:
            video_path: Path to video file
            num_samples: Number of frames to sample
            
        Returns:
            Dictionary with HDR implementation quality metrics
        """
        # Determine transfer function from metadata
        with VideoFrameReader(video_path, self.logger) as reader:
            frame_indices = reader.sample_frames(num_samples)
            frames = []
            
            for idx in frame_indices:
                frame = reader.read_frame(idx)
                if frame is not None:
                    frames.append(frame)
        
        if not frames:
            return self.hdr_analyzer._get_default_metrics()
        
        # Get HDR format info to determine transfer function
        metadata = self.extract_full_metadata(video_path)
        hdr_format = metadata.get('video', {}).get('hdr_format', '') or ''
        transfer_function = metadata.get('video', {}).get('transfer_characteristics', '')
        bit_depth = metadata.get('video', {}).get('bit_depth', 10)
        
        # Determine transfer function
        if 'PQ' in str(transfer_function) or 'SMPTE ST 2084' in str(transfer_function):
            tf = 'pq'
        elif 'HLG' in str(transfer_function):
            tf = 'hlg'
        elif self.DOLBY_VISION_FORMAT in hdr_format or 'HDR10' in hdr_format:
            tf = 'pq'  # DV and HDR10 use PQ
        else:
            tf = 'sdr'
        
        # Analyze HDR implementation
        hdr_metrics = self.hdr_analyzer.analyze_video(frames, tf, bit_depth)
        
        # Detect fake HDR (upconverted SDR in HDR container)
        if tf in ('pq', 'hlg') and hdr_format:
            fake_hdr_result = self.hdr_analyzer.detect_fake_hdr(frames, hdr_format)
            hdr_metrics['fake_hdr_detection'] = fake_hdr_result
            
            if fake_hdr_result.get('is_fake'):
                self.logger.warning(f"⚠️ {fake_hdr_result['reason']}")
                # Apply penalty for fake HDR
                hdr_metrics['hdr_implementation_quality'] = min(
                    hdr_metrics.get('hdr_implementation_quality', 0) - 15,
                    -15
                )
        
        # Add transfer function info
        hdr_metrics['transfer_function'] = tf
        hdr_metrics['hdr_format'] = hdr_format
        
        # Get human-readable grade description
        impl_score = hdr_metrics.get('implementation_score', 50)
        fake_result = hdr_metrics.get('fake_hdr_detection')
        hdr_metrics['grade_description'] = self.hdr_analyzer.get_grade_description(
            impl_score, fake_result
        )
        hdr_metrics['implementation_rating'] = self.hdr_analyzer.get_implementation_rating(
            hdr_metrics.get('hdr_implementation_quality', 0)
        )
        
        return hdr_metrics
    
    def analyze_motion_complexity(
        self,
        video_path: Path,
        num_samples: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Analyze motion and temporal complexity
        
        Args:
            video_path: Path to video file
            num_samples: Number of frames to sample
            
        Returns:
            Dictionary with motion complexity metrics
        """
        if num_samples is None:
            num_samples = self.config.motion_samples
        
        with VideoFrameReader(video_path, self.logger) as reader:
            frame_indices = reader.sample_frames(num_samples)
            prev_frame = None
            motion_scores = []
            temporal_info = []
            
            for idx in frame_indices:
                frame = reader.read_frame(idx)
                if frame is None:
                    continue
                
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                
                if prev_frame is not None:
                    # Simple frame difference (faster than optical flow)
                    flow_diff = cv2.absdiff(gray, prev_frame)
                    motion_score = np.mean(flow_diff)
                    motion_scores.append(motion_score)
                    
                    # Temporal Information (TI)
                    ti = np.std(flow_diff)
                    temporal_info.append(ti)
                
                prev_frame = gray
            
            if not motion_scores:
                return {
                    'avg_motion': 0.0,
                    'motion_complexity': 'unknown'
                }
            
            avg_motion = float(np.mean(motion_scores))
            
            if avg_motion > MOTION_HIGH_THRESHOLD:
                motion_complexity = 'high'
            elif avg_motion > MOTION_MEDIUM_THRESHOLD:
                motion_complexity = 'medium'
            else:
                motion_complexity = 'low'
            
            return {
                'avg_motion': avg_motion,
                'motion_variance': float(np.var(motion_scores)),
                'temporal_info': float(np.mean(temporal_info)) if temporal_info else 0.0,
                'motion_complexity': motion_complexity
            }
    
    def _calculate_si(self, gray: np.ndarray) -> float:
        """Calculate Spatial Information (SI) for a grayscale frame."""
        if self.gpu_accelerator:
            try:
                sobel_x = self.gpu_accelerator.apply_sobel_gpu(gray, dx=1, dy=0)
                sobel_y = self.gpu_accelerator.apply_sobel_gpu(gray, dx=0, dy=1)
                sobel = np.sqrt(sobel_x.astype(float)**2 + sobel_y.astype(float)**2)
                return float(np.std(sobel))
            except Exception:
                pass  # Fall through to CPU path
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        sobel = np.sqrt(sobel_x**2 + sobel_y**2)
        return float(np.std(sobel))

    def calculate_si_ti_metrics(
        self,
        video_path: Path,
        num_samples: Optional[int] = None
    ) -> Dict[str, float]:
        """
        Calculate SI/TI (Spatial/Temporal Information) metrics
        Industry-standard metrics for measuring spatial detail and motion
    
        Args:
            video_path: Path to video file
            num_samples: Number of frames to sample
        
        Returns:
            Dictionary with SI and TI scores
        """
        if num_samples is None:
            num_samples = min(30, self.config.sharpness_samples)
    
        with VideoFrameReader(video_path, self.logger) as reader:
            frame_indices = reader.sample_frames(num_samples)
        
            si_scores = []
            ti_scores = []
            prev_frame = None
        
            for idx in frame_indices:
                frame = reader.read_frame(idx)
                if frame is None:
                    continue
                
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                si_scores.append(self._calculate_si(gray))
                
                # Calculate Temporal Information (TI)
                if prev_frame is not None:
                    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
                    frame_diff = gray.astype(float) - prev_gray.astype(float)
                    ti = float(np.std(frame_diff))
                    ti_scores.append(ti)
                
                prev_frame = frame
        
        return {
            'si_mean': float(np.mean(si_scores)) if si_scores else 0.0,
            'si_std': float(np.std(si_scores)) if si_scores else 0.0,
            'ti_mean': float(np.mean(ti_scores)) if ti_scores else 0.0,
            'ti_std': float(np.std(ti_scores)) if ti_scores else 0.0
        }

    def calculate_color_metrics(
        self,
        video_path: Path,
        num_samples: Optional[int] = None
    ) -> Dict[str, Any]:
        """Calculate advanced color metrics"""
        if num_samples is None:
            num_samples = min(20, self.config.sharpness_samples)
    
        with VideoFrameReader(video_path, self.logger) as reader:
            frame_indices = reader.sample_frames(num_samples)
        
            gamut_coverages = []
            luminance_stats = []
        
            for idx in frame_indices:
                frame = reader.read_frame(idx)
                if frame is None:
                    continue
                
                # Gamut coverage
                gamut = self.color_analyzer.analyze_gamut_coverage(frame, 'DCI-P3')
                gamut_coverages.append(gamut)
                
                # Luminance distribution
                lum = self.color_analyzer.analyze_luminance_distribution(frame)
                luminance_stats.append(lum)
            
            return {
                'gamut_coverage': {
                    'mean_coverage': float(np.mean([g['coverage_percentage'] for g in gamut_coverages])) if gamut_coverages else 0.0,
                    'mean_saturation': float(np.mean([g['mean_saturation'] for g in gamut_coverages])) if gamut_coverages else 0.0
                },
                'luminance': {
                    'mean_luminance': float(np.mean([l['mean_luminance'] for l in luminance_stats])) if luminance_stats else 0.0,
                    'dynamic_range': float(np.mean([l['dynamic_range'] for l in luminance_stats])) if luminance_stats else 0.0,
                    'black_crush_detected': any(l['black_crush_detected'] for l in luminance_stats) if luminance_stats else False,
                    'highlight_clip_detected': any(l['highlight_clip_detected'] for l in luminance_stats) if luminance_stats else False
                }
            }
    
    def analyze_motion_integrity(
        self,
        video_path: Path,
        num_samples: int = 60
    ) -> Dict[str, Any]:
        """
        Analyze motion integrity for encoding quality issues.
        
        Detects:
        - Frame blending (bad motion interpolation)
        - Duplicate frames (stutter/dropped frames)
        - Judder/cadence errors (improper pulldown)
        
        Args:
            video_path: Path to video file
            num_samples: Number of consecutive frames to analyze
            
        Returns:
            Dictionary with motion integrity metrics
        """
        # Need consecutive frames for motion integrity analysis
        with VideoFrameReader(video_path, self.logger) as reader:
            # Get frames from middle of video for better representation
            total_frames = reader.total_frames
            start_frame = max(0, total_frames // 3)
            
            frames = []
            for i in range(num_samples):
                frame_idx = start_frame + i
                if frame_idx >= total_frames:
                    break
                frame = reader.read_frame(frame_idx)
                if frame is not None:
                    frames.append(frame)
        
        if len(frames) < 10:
            return self.motion_analyzer._get_default_metrics()
        
        # Analyze motion integrity
        return self.motion_analyzer.analyze_frame_sequence(frames)
    
    # ==================== SCORING SYSTEM ====================
    
    def _score_metadata(self, analysis: Dict[str, Any]) -> float:
        """Calculate metadata-based score component (max ~45 pts)."""
        score = 0.0
        
        # HDR Format (max 15 points)
        hdr_format = analysis['metadata']['video'].get('hdr_format') or ''
        hdr_format_commercial = analysis['metadata']['video'].get('hdr_format_commercial') or ''
        combined_hdr = f"{hdr_format} {hdr_format_commercial}"
        scaled_hdr_score = (self._get_hdr_format_score(combined_hdr) / 20) * 15
        
        hdr_impl = analysis.get('hdr_implementation', {})
        hdr_impl_adjustment = (hdr_impl.get('hdr_implementation_quality', 0) / 20) * 3
        score += clamp(scaled_hdr_score + hdr_impl_adjustment, 0, 15)
        
        # Bit Depth (max 8 points)
        bit_depth = analysis['metadata']['video'].get('bit_depth', 8)
        bd_map = {12: 8, 10: 7, 8: 5}
        score += next((v for k, v in bd_map.items() if bit_depth >= k), 5)
        
        # Color Space (max 8 points)
        color_space = str(analysis['metadata']['video'].get('color_primaries', ''))
        cs_rules = [('BT.2020', 8), ('2020', 8), ('P3', 6), ('BT.709', 4), ('709', 4)]
        cs_score = 2
        for substr, pts in cs_rules:
            if substr in color_space:
                cs_score = pts
                break
        score += cs_score
        
        # Bitrate Quality (max 12 points)
        bitrate = analysis['metadata']['video'].get('bitrate', 0)
        if bitrate:
            score += min(12, (bitrate / 1_000_000 / 50) * 12)
        
        return min(score, 45)

    @staticmethod
    def _get_hdr_format_score(hdr_format: str) -> float:
        """Look up HDR format score, handling combined/partial format strings."""
        if not hdr_format:
            return HDR_FORMAT_SCORES.get(None, 5)
        if hdr_format in HDR_FORMAT_SCORES:
            return HDR_FORMAT_SCORES[hdr_format]
        best = HDR_FORMAT_SCORES.get(None, 5)
        for fmt, fs in HDR_FORMAT_SCORES.items():
            if fmt and fmt in hdr_format:
                best = max(best, fs)
        return best

    def _score_perceptual(self, analysis: Dict[str, Any]) -> float:
        """Calculate perceptual score component (~55 pts)."""
        score = 0.0
        sharpness_data = analysis['sharpness']
        raw_sharpness = sharpness_data.get('adjusted_mean', sharpness_data.get('mean', 0))
        
        # Sharpness (max 10)
        effective = raw_sharpness
        if raw_sharpness > 150:
            effective = 120 - (raw_sharpness - 150) * 0.3
        score += clamp((effective / 100) * 10, 0, 10)
        
        # Artifact Quality (max 8)
        artifacts = analysis['artifacts']
        score += max(0, 4 - (artifacts.get('blocking', 10) / 3))
        score += max(0, 4 - (artifacts.get('banding', 0.1) * 80))
        
        # NR-IQA (max 10)
        pq = artifacts.get('perceptual_quality', 50)
        gc = artifacts.get('grain_classification', 'unknown')
        if gc == 'film_grain':
            score += (pq / 100) * 10
        else:
            npf = artifacts.get('noise_penalty', 0.5)
            score += (pq * (1.0 - npf * 0.25) / 100) * 10
        
        # Dynamic Range (max 8)
        dr = analysis['dynamic_range'].get('contrast_ratio', 1)
        score += clamp((dr / 150) * 8, 0, 8)
        
        # Color Quality (max 6)
        cm = analysis.get('color_metrics', {})
        sat = cm.get('saturation', {}).get('mean', 100)
        cv = cm.get('saturation', {}).get('std', 30)
        
        if 80 <= sat <= 140:
            sat_q = 4
        elif 60 <= sat <= 160:
            sat_q = 3
        else:
            sat_q = 1
        var_q = 2 if 20 <= cv <= 50 else 1
        score += sat_q + var_q
        
        # Dark Scene (max 5)
        dark = analysis['dark_scenes'].get('dark_detail', 0)
        dark_crush = analysis.get('hdr_implementation', {}).get('black_crush_penalty', 0)
        ds = clamp((dark / 20) * 5, 0, 5)
        if dark_crush > 5:
            ds *= 0.7
        score += ds
        
        # Bright Scene (max 5)
        bright = analysis['bright_scenes']
        risk_map = {'low': 5, 'medium': 3}
        bs = risk_map.get(bright.get('clipping_risk'), 1)
        if analysis.get('hdr_implementation', {}).get('clipping_penalty', 0) > 5:
            bs *= 0.7
        score += bs
        
        # Motion (max 5)
        mi = analysis.get('motion_integrity', {})
        score += (mi.get('motion_integrity_score', 100) / 100) * 5
        
        return score

    def _calc_penalties(self, analysis: Dict[str, Any]) -> Tuple[float, Dict[str, float]]:
        """Calculate quality penalties (up to -20 pts). Returns (total, details)."""
        penalties = {
            'over_sharp_penalty': 0.0, 'banding_penalty': 0.0, 'halo_penalty': 0.0,
            'oversaturation_penalty': 0.0, 'noise_penalty': 0.0, 'motion_penalty': 0.0,
            'black_crush_penalty': 0.0, 'clipping_penalty': 0.0
        }
        
        sharpness_data = analysis['sharpness']
        raw_sharpness = sharpness_data.get('adjusted_mean', sharpness_data.get('mean', 0))
        artifacts = analysis['artifacts']
        banding = artifacts.get('banding', 0.1)
        gc = artifacts.get('grain_classification', 'unknown')
        cm = analysis.get('color_metrics', {})
        saturation = cm.get('saturation', {}).get('mean', 100)
        mi = analysis.get('motion_integrity', {})
        hdr_impl = analysis.get('hdr_implementation', {})
        
        # Over-sharpening (0-3)
        sharp_thresholds = [(180, 3.0), (150, 2.0), (130, 1.0)]
        for thresh, pen in sharp_thresholds:
            if raw_sharpness > thresh:
                penalties['over_sharp_penalty'] = pen
                break
        
        # Banding (0-3)
        band_thresholds = [(0.15, 3.0), (0.10, 2.0), (0.05, 1.0)]
        for thresh, pen in band_thresholds:
            if banding > thresh:
                penalties['banding_penalty'] = pen
                break
        
        # Halo (0-4)
        halo_map = {'severe': 4.0, 'high': 3.0, 'moderate': 2.0, 'low': 0.5, 'minimal': 0.0}
        penalties['halo_penalty'] = halo_map.get(sharpness_data.get('halo_severity', 'minimal'), 0.0)
        
        # Oversaturation (0-2)
        if saturation > 180:
            penalties['oversaturation_penalty'] = 2.0
        elif saturation > 160:
            penalties['oversaturation_penalty'] = 1.0
        elif saturation < 50:
            penalties['oversaturation_penalty'] = 1.5
        
        # Noise (0-3)
        if gc != 'film_grain':
            nl = artifacts.get('noise_penalty', 0.5)
            noise_thresholds = [(0.8, 3.0), (0.6, 2.0), (0.4, 1.0)]
            for thresh, pen in noise_thresholds:
                if nl > thresh:
                    penalties['noise_penalty'] = pen
                    break
        
        # Motion (0-5)
        penalties['motion_penalty'] = min(5.0, mi.get('total_penalty', 0))
        
        # Black crush & clipping (0-2 each)
        penalties['black_crush_penalty'] = min(2.0, hdr_impl.get('black_crush_penalty', 0) / 5)
        penalties['clipping_penalty'] = min(2.0, hdr_impl.get('clipping_penalty', 0) / 5)
        
        total = min(sum(penalties.values()), 20)
        return total, penalties

    def calculate_quality_score(self, analysis: Dict[str, Any]) -> float:
        """Calculate overall quality score (0-100) with balanced scoring."""
        metadata_score = self._score_metadata(analysis)
        perceptual_score = self._score_perceptual(analysis)
        penalty_score, penalties = self._calc_penalties(analysis)

        # Store component scores in analysis for reporting
        analysis['score_breakdown'] = {
            'metadata_score': round(metadata_score, 2),
            'metadata_max': 45,
            'perceptual_score': round(perceptual_score, 2),
            'perceptual_max': 55,
            'penalty_score': round(penalty_score, 2),
            'penalties': {k: round(v, 2) for k, v in penalties.items() if v > 0},
            'formula': 'final = metadata + perceptual - penalties'
        }
        
        final_score = metadata_score + perceptual_score - penalty_score
        
        # Log significant penalties
        if penalty_score > 5:
            significant = {k: v for k, v in penalties.items() if v >= 1.0}
            self.logger.info(f"Quality penalties applied: {significant}")
        
        return clamp(final_score, 0.0, 100.0)
    
    def score_audio(self, audio_info: Dict[str, Any]) -> float:
        """
        Score audio quality (0-100)
        
        Args:
            audio_info: Audio metadata dictionary
            
        Returns:
            Audio quality score from 0-100
        """
        if not audio_info:
            return 0.0
        
        score = 0.0
        codec = str(audio_info.get('codec', ''))
        channels = audio_info.get('channels', 0)
        bitrate = audio_info.get('bitrate', 0)
        
        # Codec scoring (50 points)
        codec_score = 10  # Default
        for codec_name, codec_points in AUDIO_CODEC_SCORES.items():
            if codec_name in codec:
                codec_score = codec_points
                break
        score += codec_score
        
        # Channels (30 points)
        channel_thresholds = [(8, 30), (6, 25), (2, 15)]
        for min_ch, pts in channel_thresholds:
            if channels and channels >= min_ch:
                score += pts
                break
        
        # Bitrate (20 points)
        if bitrate:
            bitrate_kbps = bitrate / 1000
            bitrate_thresholds = [(1500, 20), (640, 15), (320, 10)]
            score += next((pts for threshold, pts in bitrate_thresholds if bitrate_kbps > threshold), 5)
        
        return clamp(score, 0.0, 100.0)
    
    # ==================== COMPARISON & REPORTING ====================
    
    def _calculate_adaptive_samples(self, video_path: Path, base_samples: int) -> int:
        """
        Calculate adaptive sample count based on video duration and comparison mode.
        Shorter videos need fewer samples, longer videos need more.
        Same-source mode uses fewer samples (content is identical).
        
        Args:
            video_path: Path to video file
            base_samples: Default sample count if adaptive disabled
            
        Returns:
            Optimal sample count for video duration
        """
        # Same-source mode uses fewer samples
        if getattr(self.config, 'same_source_mode', False):
            same_source_samples = getattr(self.config, 'same_source_samples', 40)
            self.logger.info(
                f"  📊 Same-source mode: using {same_source_samples} critical frames"
            )
            return same_source_samples
        
        if not self.config.enable_adaptive_sampling:
            return base_samples
        
        try:
            cap = cv2.VideoCapture(str(video_path))
            fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            
            duration_hours = (total_frames / fps) / 3600.0
            
            # Calculate adaptive count
            optimal = int(self.config.samples_per_hour * duration_hours)
            final_count = int(np.clip(optimal, self.config.min_samples, self.config.max_samples))
            
            self.logger.info(
                f"  📊 Adaptive sampling: {final_count} frames for {duration_hours:.1f}h video "
                f"(base: {base_samples})"
            )
            
            return final_count
        except Exception as e:
            self.logger.warning(f"  ⚠️ Adaptive sampling failed: {e}, using base: {base_samples}")
            return base_samples
    
    def _create_frame_cache(self, video_path: Path, num_samples: int) -> None:
        """Create shared frame cache for parallel analysis (smart or uniform sampling)."""
        self.logger.info("  📦 Creating shared frame cache...")
        try:
            if self.config.enable_smart_sampling and self.smart_sampler:
                from smart_sampler import SampledFrame
                sampled_frames = self.smart_sampler.get_smart_sample_indices(
                    video_path, num_samples=num_samples
                )
                sample_indices = np.array([f.frame_index for f in sampled_frames])
                categories = {f.frame_index: f.category.value for f in sampled_frames}
                self.frame_cache = SmartFrameCache(
                    video_path, sample_indices,
                    frame_categories=categories, logger=self.logger,
                    downscale_to=(1280, 720),
                    memory_limit_mb=self.config.cache_memory_limit_mb
                )
            else:
                with VideoFrameReader(video_path, self.logger) as reader:
                    sample_indices = reader.sample_frames(num_samples)
                self.frame_cache = FrameCache(
                    video_path, sample_indices, logger=self.logger,
                    downscale_to=(1280, 720),
                    memory_limit_mb=self.config.cache_memory_limit_mb
                )
        except Exception as e:
            self.logger.warning(f"Failed to create frame cache: {e}")
            self.frame_cache = None

    def _preload_frames(self) -> None:
        """Pre-load all cached frames sequentially (prevents thread contention on video file)."""
        if not self.frame_cache:
            return
        self.logger.info("  📖 Reading frames (this may take a moment for 4K video)...")
        import time
        start_time = time.time()
        self._update_progress(15, "Reading video frames...")

        frames_loaded = 0
        total = len(self.frame_cache.sample_indices)
        for i, idx in enumerate(self.frame_cache.sample_indices):
            frame = self.frame_cache.get_frame(idx)
            if frame is not None:
                frames_loaded += 1
            if i % 3 == 0:
                pct = 15 + int((i / total) * 35)
                self._update_progress(pct, f"Reading frame {i+1}/{total}...")

        elapsed = time.time() - start_time
        self.logger.info(f"  ✅ Loaded {frames_loaded} frames in {elapsed:.1f}s")
        self._update_progress(50, f"Loaded {frames_loaded} frames")

    @staticmethod
    def _extract_primary_metric(result: Dict[str, Any]) -> float:
        """Extract primary metric value from an analysis result for progress display."""
        for key in ('mean', 'contrast_ratio', 'perceptual_quality', 'implementation_score'):
            if key in result:
                return result[key]
        return 0.0

    def _run_parallel_analysis(self, video_path: Path, analysis: Dict[str, Any]) -> None:
        """Run all quality metrics in parallel using ThreadPoolExecutor."""
        self.logger.info(f"  ⚡ Running parallel analysis ({self.config.max_workers} metrics simultaneously)...")
        tracker = ProgressiveScoreTracker(self.logger) if self.config.enable_progressive_reporting else None
        completed_count = 0
        total_metrics = 11

        with ThreadPoolExecutor(max_workers=self.config.max_workers) as executor:
            futures = {
                executor.submit(self.calculate_sharpness, video_path): 'sharpness',
                executor.submit(self.analyze_dynamic_range, video_path): 'dynamic_range',
                executor.submit(self.detect_artifacts, video_path): 'artifacts',
                executor.submit(self.analyze_color_quality, video_path): 'color_quality',
                executor.submit(self.analyze_dark_scenes, video_path): 'dark_scenes',
                executor.submit(self.analyze_bright_scenes, video_path): 'bright_scenes',
                executor.submit(self.analyze_motion_complexity, video_path): 'motion_complexity',
                executor.submit(self.calculate_si_ti_metrics, video_path): 'si_ti_metrics',
                executor.submit(self.calculate_color_metrics, video_path): 'color_metrics',
                executor.submit(self.analyze_hdr_implementation, video_path): 'hdr_implementation',
                executor.submit(self.analyze_motion_integrity, video_path): 'motion_integrity',
            }
            for future in as_completed(futures):
                analysis_name = futures[future]
                result = future.result()
                analysis[analysis_name] = result
                completed_count += 1
                self._update_analysis_progress(completed_count, total_metrics,
                                               f"Analyzing {analysis_name.replace('_', ' ')}")
                if tracker:
                    tracker.report_completed(analysis_name, self._extract_primary_metric(result))

    def _run_sequential_analysis(self, video_path: Path, analysis: Dict[str, Any]) -> None:
        """Run all quality metrics sequentially with progress reporting."""
        self.logger.info("  🔄 Running sequential analysis...")
        tracker = ProgressiveScoreTracker(self.logger) if self.config.enable_progressive_reporting else None

        analyses = [
            ('sharpness', lambda: self.calculate_sharpness(video_path)),
            ('dynamic_range', lambda: self.analyze_dynamic_range(video_path)),
            ('artifacts', lambda: self.detect_artifacts(video_path)),
            ('color_quality', lambda: self.analyze_color_quality(video_path)),
            ('dark_scenes', lambda: self.analyze_dark_scenes(video_path)),
            ('bright_scenes', lambda: self.analyze_bright_scenes(video_path)),
            ('motion_complexity', lambda: self.analyze_motion_complexity(video_path)),
            ('si_ti_metrics', lambda: self.calculate_si_ti_metrics(video_path)),
            ('color_metrics', lambda: self.calculate_color_metrics(video_path)),
            ('hdr_implementation', lambda: self.analyze_hdr_implementation(video_path)),
            ('motion_integrity', lambda: self.analyze_motion_integrity(video_path)),
        ]
        for name, func in analyses:
            result = func()
            analysis[name] = result
            if tracker:
                tracker.report_completed(name, self._extract_primary_metric(result))

    def analyze_video(self, video_path: Path) -> Dict[str, Any]:
        """
        Run complete analysis on a video with parallel processing
        
        Args:
            video_path: Path to video file
            
        Returns:
            Complete analysis results dictionary
        """
        self.logger.info(f"\n🎬 Analyzing: {video_path.name}")
        self.logger.info("=" * 60)
        
        analysis = {'filename': video_path.name}
        
        self.logger.info("  📊 Extracting metadata...")
        analysis['metadata'] = self.extract_full_metadata(video_path)
        
        num_samples = self._calculate_adaptive_samples(video_path, self.config.sharpness_samples)
        
        if self.config.enable_parallel:
            if self.config.cache_enabled:
                self._create_frame_cache(video_path, num_samples)
                self._preload_frames()
            self._run_parallel_analysis(video_path, analysis)
        else:
            self._run_sequential_analysis(video_path, analysis)
        
        # Calculate overall scores
        analysis['video_quality_score'] = self.calculate_quality_score(analysis)
        analysis['audio_quality_score'] = self.score_audio(analysis['metadata']['audio'])
        analysis['total_score'] = (
            analysis['video_quality_score'] * 0.85 +
            analysis['audio_quality_score'] * 0.15
        )
        
        self.logger.info("\n✅ Analysis complete!")
        self.logger.info(f"   Video Quality Score: {analysis['video_quality_score']:.1f}/100")
        self.logger.info(f"   Audio Quality Score: {analysis['audio_quality_score']:.1f}/100")
        self.logger.info(f"   Total Score: {analysis['total_score']:.1f}/100")
        
        # Cache disabled for fast comparison mode
        
        # Clean up frame cache and store stats for GUI
        if self.frame_cache:
            stats = self.frame_cache.get_stats()
            self.logger.info(
                f"  💾 Frame cache stats: {stats.cache_hits} hits, "
                f"saved ~{stats.read_time_seconds * (stats.cache_hits - 1):.1f}s"
            )
            # Store stats for GUI access
            self._last_cache_stats = stats
            self.frame_cache.clear()
            self.frame_cache = None
        
        return analysis
    
    def _align_videos_if_needed(self) -> None:
        """
        Align videos before comparison if smart sampling is enabled.
        
        This detects if videos have different offsets (e.g., different intro
        lengths) and stores alignment info for matched frame sampling.
        """
        if not self.smart_sampler or not self.config.enable_video_alignment:
            return
        
        self.logger.info("\n🔗 Analyzing video alignment...")
        self.video_alignment = self.smart_sampler.align_videos(
            self.video1_path,
            self.video2_path
        )
        
        if self.video_alignment.confidence > 0.5:
            self.logger.info(
                f"   ✅ Videos aligned (confidence: {self.video_alignment.confidence:.0%})"
            )
            if self.video_alignment.video1_offset_frames > 0:
                self.logger.info(
                    f"   📍 Video 1 starts {self.video_alignment.video1_offset_frames} frames later"
                )
            if self.video_alignment.video2_offset_frames > 0:
                self.logger.info(
                    f"   📍 Video 2 starts {self.video_alignment.video2_offset_frames} frames later"
                )
        else:
            self.logger.info(
                f"   ⚠️ Low alignment confidence ({self.video_alignment.confidence:.0%}), "
                "using time-based matching"
            )

    
    def compare_videos(self) -> Dict[str, Any]:
        """
        Compare both videos using enhanced industry-grade comparison.
        
        Uses EnhancedVideoComparator which provides:
        - Full resolution analysis (no quality-degrading downscaling)
        - Scene-aware smart sampling with content fingerprinting
        - Industry-standard NR-IQA metrics (PIQE, BRISQUE)
        - HDR implementation quality analysis
        - Film grain vs compression noise detection
        - Over-sharpening halo detection
        - Motion integrity analysis
        - Weighted scoring based on industry standards
        
        Falls back to FastVideoComparator if enhanced not available.
        
        Returns:
            Complete comparison results dictionary
        """
        self._update_progress(0, "Initializing...")
        
        self.logger.info("\n" + "="*60)
        self.logger.info("🎥 4K MOVIE VIDEO COMPARATOR - INDUSTRY GRADE")
        self.logger.info("="*60)
        
        # Determine which comparator to use
        use_enhanced = ENHANCED_COMPARATOR_AVAILABLE and self.config.enable_smart_sampling
        
        if use_enhanced:
            self.logger.info("\n🏆 Using ENHANCED comparator (full resolution, all analyzers)")
            return self._compare_with_enhanced()
        else:
            self.logger.info("\n⚡ Using FAST comparator (12 metrics, 25 frame pairs)")
            return self._compare_with_fast()
    
    def _compare_with_enhanced(self) -> Dict[str, Any]:
        """Run comparison using EnhancedVideoComparator"""
        
        # Get number of samples from config or use default
        num_samples = getattr(self.config, 'sample_count', 30)
        
        enhanced = EnhancedVideoComparator(
            str(self.video1_path),
            str(self.video2_path),
            **build_enhanced_comparator_kwargs(self.config, num_samples=num_samples),
            progress_callback=self._update_progress,
            logger=self.logger,
            cancel_event=getattr(self, 'cancel_event', None),
        )

        result = enhanced.compare()
        
        # Convert EnhancedComparisonResult to expected dict format
        # NOTE: winner is now determined by AXIS SCORING, not metric voting!
        # Convert confidence score to label
        if result.confidence > 75:
            confidence_label = 'high'
        elif result.confidence > 50:
            confidence_label = 'medium'
        else:
            confidence_label = 'low'
        
        comparison = {
            'winner': result.winner,
            'confidence': confidence_label,
            'confidence_score': result.confidence,
            'video1_score': result.video1_score,
            'video2_score': result.video2_score,
            'video1_wins': result.video1_wins,  # Now AXIS wins, not metric wins
            'video2_wins': result.video2_wins,
            'ties': result.ties,
            'frames_compared': result.frames_compared,
            'elapsed_seconds': result.elapsed_seconds,
            'analysis_mode': result.analysis_mode,
            'category_winners': {},
            'category_scores': result.category_scores,
            'metric_details': [],
            'summary': result.summary,
            'detailed_explanation': result.detailed_explanation,
            
            # NEW: Axis-based scoring results
            'axis_results': [],
            'scene_analysis': [],
            'strengths_v1': result.strengths_v1,
            'strengths_v2': result.strengths_v2,
            'tradeoffs': result.trade_offs,  # Key trade-offs for HTML report
            
            # NEW: HDR quality warnings
            'hdr_warnings': result.hdr_warnings,
            'hdr_analysis_mode': getattr(result, 'hdr_analysis_mode', 'standard'),
            # Dolby Vision facts per file (status, full profile label such as 8.1 / 8.4,
            # level, base layer, RPU stats, quality) and the DV-versus-DV comparison.
            'dv_report': getattr(result, 'dv_report', None),
            'dv_comparison': getattr(result, 'dv_comparison', None),
            # HDR / Dolby Vision versus SDR: measured peak luminance, genuine / fake verdict and how the
            # dynamic-range question was settled (None for pairs that share a transfer curve).
            'hdr_assessment': getattr(result, 'hdr_assessment', None),
            
            # NEW: Decision engine results
            'decision_stage': result.decision_stage,
            'decision_reasons': result.decision_reasons,
            'hard_rule_applied': result.hard_rule_applied,
            'decision_confidence_reason': result.decision_confidence_reason,
            'alignment_confidence': result.alignment_confidence,
            'alignment_method': getattr(result, 'alignment_method', 'unknown'),
            'sample_adequacy': result.sample_adequacy,
            'confidence_notes': result.confidence_notes,
            # Denoise detection - which file had grain stripped, and which
            # "cleanliness" metric wins that accounts for.
            'denoise_finding': getattr(result, 'denoise_finding', {}) or {},
            
            # NEW: Result classification
            'classification': result.classification,  # equivalence, hard_win, soft_preference, tie
            'is_equivalent': result.is_equivalent,
            'equivalence_reason': result.equivalence_reason,
        }
        
        # Add per-axis results (the new scoring model)
        for axis in result.axis_results:
            comparison['axis_results'].append({
                'name': axis.axis_name,
                'display_name': axis.display_name,
                'description': axis.description,
                'evidence_v1': axis.evidence_v1,
                'evidence_v2': axis.evidence_v2,
                'penalty_v1': axis.penalty_v1,
                'penalty_v2': axis.penalty_v2,
                'score_v1': axis.score_v1,
                'score_v2': axis.score_v2,
                'winner': axis.winner.value,
                'margin': axis.margin,
                'confidence': axis.confidence,
                'stability': axis.stability,
                'stability_std': axis.stability_std,
                # An inactive axis (HDR fidelity when HDR meets SDR) carries a placeholder score and
                # counts nowhere; readers must not treat its row as a tie.
                'active': bool(getattr(axis, 'active', True)),
                'inactive_reason': getattr(axis, 'inactive_reason', '') or '',
            })

        # Axis-average scores for display/reporting: ACTIVE axes only. With no active axis the
        # average is None (not measured), never a placeholder 50 and never NaN.
        if comparison['axis_results']:
            active_rows = [a for a in comparison['axis_results'] if a['active']]
            if active_rows:
                comparison['axis_avg_score_v1'] = sum(a['score_v1'] for a in active_rows) / len(active_rows)
                comparison['axis_avg_score_v2'] = sum(a['score_v2'] for a in active_rows) / len(active_rows)
            else:
                comparison['axis_avg_score_v1'] = comparison['axis_avg_score_v2'] = None

        # How the scores were calculated (copied from the engine's own objects), and what the
        # exported confidence measures.
        comparison['score_calculation'] = getattr(result, 'score_calculation', None) or {}
        comparison['confidence_basis'] = getattr(result, 'confidence_basis', 'measured_picture')
        comparison['confidence_meaning'] = getattr(result, 'confidence_meaning', '')
        comparison['picture_leader'] = getattr(result, 'picture_leader', 'tie')
        comparison['picture_leader_confidence'] = getattr(result, 'picture_leader_confidence', None)
        
        # Add per-scene axis wins
        for scene in result.scene_analysis:
            scene_winners = {k: v.value for k, v in scene.axis_winners.items()}
            comparison['scene_analysis'].append({
                'scene_type': scene.scene_type,
                'axis_winners': scene_winners,
                'frame_count': scene.frame_count
            })
        
        # Add per-metric results
        for m in result.metrics:
            comparison['category_winners'][m.name] = {
                'winner': m.winner,
                'video1_value': m.video1_value,
                'video2_value': m.video2_value,
                'margin_percent': m.margin_percent,
                'weight': m.weight,
                'category': m.category,
                'higher_is_better': m.higher_is_better,
                # Surface whether this metric actually informed the verdict, so a
                # reader can tell a real dead heat from a metric that never ran.
                'counted_in_score': getattr(m, 'counted_in_score', True),
                'exclusion_reason': getattr(m, 'exclusion_reason', ''),
                # Equal at the precision the reports show: read as even (display only, the scores use the full values).
                'display_even': display_even(m.video1_value, m.video2_value, m.margin_percent),
            }
            comparison['metric_details'].append({
                'name': m.name,
                'display_name': m.display_name,
                'winner': m.winner,
                'video1': m.video1_value,
                'video2': m.video2_value,
                'margin': m.margin_percent,
                'weight': m.weight,
                'category': m.category,
                'counted_in_score': getattr(m, 'counted_in_score', True),
                'exclusion_reason': getattr(m, 'exclusion_reason', ''),
            })
        
        # The size the detail checks used (only when the two pictures differ in size), and what leaned to which file
        # when there is no overall picture lead (None otherwise). Both are for reading; they decide nothing.
        comparison['measured_at'] = getattr(result, 'measured_at', None)
        comparison['match_warning'] = getattr(result, 'match_warning', None)
        comparison['picture_facts'] = getattr(result, 'picture_facts', None) or {}
        comparison['picture_leans'] = picture_leans(comparison)

        # Build video analysis dicts with metadata
        v1_meta = result.video1_metadata
        v2_meta = result.video2_metadata
        
        # Create nested metadata structure for compatibility with text report
        v1_analysis = {
            'filename': v1_meta.filename,
            'folder': folder_name(v1_meta.path),   # the folder's name only, to tell two files with one name apart
            'metadata': {
                'video': {
                    'width': v1_meta.width,
                    'height': v1_meta.height,
                    'codec': v1_meta.codec,                 # the raw codec ID, as read
                    'codec_label': codec_label(v1_meta.codec),  # one plain label for people ('HEVC (H.265)')
                    # bps; an unknown rate (0) is missing, never a measured 0
                    'bitrate': v1_meta.bitrate_kbps * 1000 if v1_meta.bitrate_kbps > 0 else None,
                    'hdr_format_commercial': v1_meta.hdr_format,
                    'bit_depth': v1_meta.bit_depth,
                    'color_primaries': v1_meta.color_space,
                    'fps': v1_meta.fps,
                    'fps_mode': v1_meta.fps_mode,     # 'cfr', 'vfr' or None (not known)
                    'fps_min': v1_meta.fps_min,
                    'fps_max': v1_meta.fps_max,
                    'duration': v1_meta.duration_seconds,
                },
                'enhanced': v1_meta.to_dict(),  # Keep flat version too
            },
            'total_score': comparison.get('axis_avg_score_v1', result.video1_score),
            'video_quality_score': comparison.get('axis_avg_score_v1', result.video1_score),
            # No audio score is measured on this path (audio is compared track by track elsewhere): missing, not 0.
            'audio_quality_score': None,
        }
        
        v2_analysis = {
            'filename': v2_meta.filename,
            'folder': folder_name(v2_meta.path),   # the folder's name only, to tell two files with one name apart
            'metadata': {
                'video': {
                    'width': v2_meta.width,
                    'height': v2_meta.height,
                    'codec': v2_meta.codec,                 # the raw codec ID, as read
                    'codec_label': codec_label(v2_meta.codec),  # one plain label for people ('HEVC (H.265)')
                    # bps; an unknown rate (0) is missing, never a measured 0
                    'bitrate': v2_meta.bitrate_kbps * 1000 if v2_meta.bitrate_kbps > 0 else None,
                    'hdr_format_commercial': v2_meta.hdr_format,
                    'bit_depth': v2_meta.bit_depth,
                    'color_primaries': v2_meta.color_space,
                    'fps': v2_meta.fps,
                    'fps_mode': v2_meta.fps_mode,     # 'cfr', 'vfr' or None (not known)
                    'fps_min': v2_meta.fps_min,
                    'fps_max': v2_meta.fps_max,
                    'duration': v2_meta.duration_seconds,
                },
                'enhanced': v2_meta.to_dict(),  # Keep flat version too
            },
            'total_score': comparison.get('axis_avg_score_v2', result.video2_score),
            'video_quality_score': comparison.get('axis_avg_score_v2', result.video2_score),
            # No audio score is measured on this path (audio is compared track by track elsewhere): missing, not 0.
            'audio_quality_score': None,
        }
        
        # Save results
        self.results = {
            'video1': v1_analysis,
            'video2': v2_analysis,
            'comparison': comparison,
            'enhanced_comparison': True,
            'fast_comparison': False
        }
        
        # Log summary
        self.logger.info("\n" + result.detailed_explanation)
        
        self._update_progress(100, "Complete!")
        return self.results
    
    def _compare_with_fast(self) -> Dict[str, Any]:
        """Run comparison using FastVideoComparator (fallback)"""
        
        self.logger.info("\n🚀 Running fast matched-frame comparison...")
        
        fast_comparator = FastVideoComparator(
            str(self.video1_path),
            str(self.video2_path),
            num_pairs=25,
            progress_callback=self._update_progress,
            logger=self.logger,
            skip_seconds=getattr(self.config, 'skip_intro_seconds', 120.0),
        )

        fast_result = fast_comparator.compare()
        
        # Also extract metadata for both videos (fast operation)
        self._update_progress(95, "Extracting metadata...")
        v1_metadata = self.extract_full_metadata(self.video1_path)
        v2_metadata = self.extract_full_metadata(self.video2_path)
        
        # Build results in expected format
        self._update_progress(98, "Building report...")
        
        # Convert fast comparison results to expected format
        comparison = {
            'winner': fast_result.winner,
            # A dead heat is not "medium" confidence in anything - report it as low.
            'confidence': (
                'low' if fast_result.winner == 'tie'
                else 'high' if abs(fast_result.video1_wins - fast_result.video2_wins) >= 3
                else 'medium'
            ),
            'video1_wins': fast_result.video1_wins,
            'video2_wins': fast_result.video2_wins,
            'ties': fast_result.ties,
            'frames_compared': fast_result.frames_compared,
            'elapsed_seconds': fast_result.elapsed_seconds,
            'measured_at': measured_at_record(getattr(fast_comparator, 'detail_size', None),
                                              getattr(fast_comparator, 'detail_resized_from', None), reduced=True),
            'category_winners': {},
            'metric_details': []
        }
        
        # Add per-metric results
        for m in fast_result.metrics:
            comparison['category_winners'][m.name] = {
                'winner': m.winner,
                'video1_value': m.video1_value,
                'video2_value': m.video2_value,
                'margin_percent': m.margin_percent,
                'display_even': display_even(m.video1_value, m.video2_value, m.margin_percent),
            }
            comparison['metric_details'].append({
                'name': m.name,
                'winner': m.winner,
                'video1': m.video1_value,
                'video2': m.video2_value,
                'margin': m.margin_percent
            })
        
        # Build video analysis dicts
        v1_analysis = {
            'filename': self.video1_path.name,
            'folder': folder_name(self.video1_path),
            'metadata': v1_metadata,
            'total_score': fast_result.video1_wins * 100 / 12,  # Approximate score
            'video_quality_score': fast_result.video1_wins * 100 / 12,
            'audio_quality_score': None,  # not compared in fast mode: missing, never a measured 0
        }
        
        v2_analysis = {
            'filename': self.video2_path.name,
            'folder': folder_name(self.video2_path),
            'metadata': v2_metadata,
            'total_score': fast_result.video2_wins * 100 / 12,
            'video_quality_score': fast_result.video2_wins * 100 / 12,
            'audio_quality_score': None,
        }
        
        # Save results
        self.results = {
            'video1': v1_analysis,
            'video2': v2_analysis,
            'comparison': comparison,
            'fast_comparison': True
        }
        
        self._update_progress(100, "Complete!")
        return self.results
    
    @staticmethod
    def _add_category_winner(comparison: Dict, category: str, winner: str,
                              v1_val: float, v2_val: float, explanation: str,
                              metric_name: str = None, higher_is_better: bool = True) -> None:
        """Track per-category winner with percentage difference."""
        if v1_val == 0 and v2_val == 0 or winner == 'tie':
            pct_diff = 0
        else:
            loser_val = v2_val if winner == 'video1' else v1_val
            pct_diff = (abs(v1_val - v2_val) / abs(loser_val) * 100) if loser_val != 0 else 100
        comparison['category_winners'][category] = {
            'winner': winner, 'video1_value': v1_val, 'video2_value': v2_val,
            'percentage_diff': abs(pct_diff), 'explanation': explanation,
            'metric_name': metric_name or category
        }

    @staticmethod
    def _get_hdr_score(hdr_format: str) -> int:
        """Get HDR score, handling combined formats like 'Dolby Vision / HDR10'."""
        if not hdr_format:
            return 0
        if hdr_format in HDR_FORMAT_HIERARCHY:
            return HDR_FORMAT_HIERARCHY[hdr_format]
        best = 0
        for fmt, score in HDR_FORMAT_HIERARCHY.items():
            if fmt and fmt in hdr_format:
                best = max(best, score)
        return best

    @staticmethod
    def _get_hdr_display_name(hdr_raw: str, hdr_commercial: str) -> str:
        """Determine HDR display name, preferring Dolby Vision."""
        dv = 'Dolby Vision'
        if dv in hdr_raw:
            return dv + (f' / {hdr_commercial}' if hdr_commercial and 'Dolby' not in hdr_commercial else '')
        if hdr_commercial:
            return hdr_commercial
        if hdr_raw:
            return hdr_raw
        return 'SDR'

    def _compare_hdr_formats(self, v1: Dict, v2: Dict, comparison: Dict, reasons: list) -> None:
        """Compare HDR formats between two videos."""
        v1_vid = v1['metadata']['video']
        v2_vid = v2['metadata']['video']
        v1_hdr_combined = f"{v1_vid.get('hdr_format') or ''} {v1_vid.get('hdr_format_commercial') or ''}".strip()
        v2_hdr_combined = f"{v2_vid.get('hdr_format') or ''} {v2_vid.get('hdr_format_commercial') or ''}".strip()
        v1_display = self._get_hdr_display_name(v1_vid.get('hdr_format') or '', v1_vid.get('hdr_format_commercial') or '')
        v2_display = self._get_hdr_display_name(v2_vid.get('hdr_format') or '', v2_vid.get('hdr_format_commercial') or '')

        self.logger.info("\n🎨 HDR Format:")
        self.logger.info(f"   Video 1: {v1_display}")
        self.logger.info(f"   Video 2: {v2_display}")

        v1_score = self._get_hdr_score(v1_hdr_combined)
        v2_score = self._get_hdr_score(v2_hdr_combined)
        acw = self._add_category_winner

        if v1_score > v2_score:
            reasons.append(f"✓ Video 1 has superior HDR format: {v1_display} vs {v2_display}")
            self.logger.info(f"   🏆 Winner: Video 1 ({v1_display})")
            acw(comparison, self.CAT_HDR_FORMAT, 'video1', v1_score, v2_score,
                f"{v1_display} (superior dynamic range & color volume)", 'HDR')
        elif v2_score > v1_score:
            reasons.append(f"✓ Video 2 has superior HDR format: {v2_display} vs {v1_display}")
            self.logger.info(f"   🏆 Winner: Video 2 ({v2_display})")
            acw(comparison, self.CAT_HDR_FORMAT, 'video2', v1_score, v2_score,
                f"{v2_display} (superior dynamic range & color volume)", 'HDR')
        else:
            self.logger.info(f"   ⚖️  Tie: Both use {v1_display}")
            acw(comparison, self.CAT_HDR_FORMAT, 'tie', v1_score, v2_score,
                f"Both use {v1_display}", 'HDR')

        if v1_score > v2_score:
            hdr_winner = 'video1'
        elif v2_score > v1_score:
            hdr_winner = 'video2'
        else:
            hdr_winner = 'tie'
        comparison['differences']['hdr_format'] = {
            'video1': v1_display, 'video2': v2_display, 'winner': hdr_winner
        }

    def _compare_sharpness(self, v1: Dict, v2: Dict, comparison: Dict, reasons: list) -> None:
        """Compare resolution & sharpness between two videos."""
        v1_vid, v2_vid = v1['metadata']['video'], v2['metadata']['video']
        v1_sharp, v2_sharp = v1['sharpness']['mean'], v2['sharpness']['mean']
        acw = self._add_category_winner

        self.logger.info("\n📐 Resolution & Sharpness:")
        self.logger.info(f"   Video 1: {v1_vid.get('width', 0)}x{v1_vid.get('height', 0)}, Sharpness: {v1_sharp:.2f}")
        self.logger.info(f"   Video 2: {v2_vid.get('width', 0)}x{v2_vid.get('height', 0)}, Sharpness: {v2_sharp:.2f}")

        if v1_sharp > v2_sharp * SHARPNESS_DIFFERENCE_THRESHOLD:
            reasons.append(f"✓ Video 1 is noticeably sharper ({v1_sharp:.1f} vs {v2_sharp:.1f})")
            self.logger.info("   🏆 Winner: Video 1 (sharper)")
            acw(comparison, 'Sharpness', 'video1', v1_sharp, v2_sharp, "More defined edges and finer detail")
            sharp_winner = 'video1'
        elif v2_sharp > v1_sharp * SHARPNESS_DIFFERENCE_THRESHOLD:
            reasons.append(f"✓ Video 2 is noticeably sharper ({v2_sharp:.1f} vs {v1_sharp:.1f})")
            self.logger.info("   🏆 Winner: Video 2 (sharper)")
            acw(comparison, 'Sharpness', 'video2', v1_sharp, v2_sharp, "More defined edges and finer detail")
            sharp_winner = 'video2'
        else:
            self.logger.info("   ⚖️  Similar sharpness")
            acw(comparison, 'Sharpness', 'tie', v1_sharp, v2_sharp, "No significant difference")
            sharp_winner = 'tie'

        comparison['differences']['sharpness'] = {
            'video1': v1_sharp, 'video2': v2_sharp, 'winner': sharp_winner
        }

    def _compare_compression(self, v1: Dict, v2: Dict, comparison: Dict, reasons: list) -> None:
        """Compare bitrate & compression quality between two videos."""
        v1_vid, v2_vid = v1['metadata']['video'], v2['metadata']['video']
        v1_bitrate = safe_divide(v1_vid.get('bitrate', 0), 1_000_000, 0)
        v2_bitrate = safe_divide(v2_vid.get('bitrate', 0), 1_000_000, 0)
        v1_codec = v1_vid.get('codec', 'Unknown')
        v2_codec = v2_vid.get('codec', 'Unknown')
        acw = self._add_category_winner

        self.logger.info("\n💾 Bitrate & Codec:")
        self.logger.info(f"   Video 1: {v1_bitrate:.1f} Mbps, Codec: {v1_codec}")
        self.logger.info(f"   Video 2: {v2_bitrate:.1f} Mbps, Codec: {v2_codec}")

        v1_w, v1_h = v1_vid.get('width', 0), v1_vid.get('height', 0)
        v2_w, v2_h = v2_vid.get('width', 0), v2_vid.get('height', 0)
        v1_fps = v1_vid.get('frame_rate', v1_vid.get('fps', 24))
        v2_fps = v2_vid.get('frame_rate', v2_vid.get('fps', 24))
        v1_bpp = safe_divide(v1_bitrate * 1_000_000, (v1_w * v1_h * v1_fps) or 1, 0)
        v2_bpp = safe_divide(v2_bitrate * 1_000_000, (v2_w * v2_h * v2_fps) or 1, 0)

        self.logger.info(f"   Video 1: {v1_bpp:.4f} bits/pixel")
        self.logger.info(f"   Video 2: {v2_bpp:.4f} bits/pixel")

        if v1_bpp > v2_bpp * BITRATE_DIFFERENCE_THRESHOLD:
            reasons.append(f"✓ Video 1 has better compression quality ({v1_bpp:.4f} vs {v2_bpp:.4f} bpp)")
            self.logger.info("   🏆 Winner: Video 1 (better compression efficiency)")
            acw(comparison, self.CAT_COMPRESSION, 'video1', v1_bpp, v2_bpp,
                f"Higher bits/pixel ({v1_bitrate:.1f} Mbps, {v1_codec})", 'Bitrate')
            bpp_winner = 'video1'
        elif v2_bpp > v1_bpp * BITRATE_DIFFERENCE_THRESHOLD:
            reasons.append(f"✓ Video 2 has better compression quality ({v2_bpp:.4f} vs {v1_bpp:.4f} bpp)")
            self.logger.info("   🏆 Winner: Video 2 (better compression efficiency)")
            acw(comparison, self.CAT_COMPRESSION, 'video2', v1_bpp, v2_bpp,
                f"Higher bits/pixel ({v2_bitrate:.1f} Mbps, {v2_codec})", 'Bitrate')
            bpp_winner = 'video2'
        else:
            self.logger.info("   ⚖️  Similar compression quality")
            acw(comparison, self.CAT_COMPRESSION, 'tie', v1_bpp, v2_bpp,
                "Similar compression efficiency", 'Bitrate')
            bpp_winner = 'tie'

        comparison['differences']['bitrate'] = {
            'video1': {'mbps': v1_bitrate, 'bpp': v1_bpp, 'codec': v1_codec},
            'video2': {'mbps': v2_bitrate, 'bpp': v2_bpp, 'codec': v2_codec},
            'winner': bpp_winner
        }

    def _compare_color_depth(self, v1: Dict, v2: Dict, comparison: Dict, reasons: list) -> None:
        """Compare color space & bit depth between two videos."""
        v1_vid, v2_vid = v1['metadata']['video'], v2['metadata']['video']
        v1_bd = v1_vid.get('bit_depth', 8)
        v2_bd = v2_vid.get('bit_depth', 8)
        v1_cs = v1_vid.get('color_primaries', 'Unknown')
        v2_cs = v2_vid.get('color_primaries', 'Unknown')
        acw = self._add_category_winner

        self.logger.info("\n🌈 Color Space & Bit Depth:")
        self.logger.info(f"   Video 1: {v1_cs}, {v1_bd}-bit")
        self.logger.info(f"   Video 2: {v2_cs}, {v2_bd}-bit")

        v1_cs_score = max((s for name, s in COLOR_SPACE_HIERARCHY.items() if name in str(v1_cs)), default=0)
        v2_cs_score = max((s for name, s in COLOR_SPACE_HIERARCHY.items() if name in str(v2_cs)), default=0)

        bd_winner = 'tie'
        if v1_bd > v2_bd:
            reasons.append(f"✓ Video 1 has higher bit depth: {v1_bd}-bit vs {v2_bd}-bit")
            self.logger.info("   🏆 Winner: Video 1 (higher bit depth)")
            bd_winner = 'video1'
        elif v2_bd > v1_bd:
            reasons.append(f"✓ Video 2 has higher bit depth: {v2_bd}-bit vs {v1_bd}-bit")
            self.logger.info("   🏆 Winner: Video 2 (higher bit depth)")
            bd_winner = 'video2'
        acw(comparison, self.CAT_BIT_DEPTH, bd_winner, v1_bd, v2_bd,
            f"{max(v1_bd, v2_bd)}-bit allows smoother gradients and less banding")

        gamut_winner = 'tie'
        if bd_winner == 'tie':
            if v1_cs_score > v2_cs_score:
                reasons.append(f"✓ Video 1 has wider color gamut: {v1_cs}")
                self.logger.info("   🏆 Winner: Video 1 (wider color gamut)")
                gamut_winner = 'video1'
            elif v2_cs_score > v1_cs_score:
                reasons.append(f"✓ Video 2 has wider color gamut: {v2_cs}")
                self.logger.info("   🏆 Winner: Video 2 (wider color gamut)")
                gamut_winner = 'video2'
            else:
                self.logger.info("   ⚖️  Same color properties")

        if gamut_winner == 'video1':
            gamut_desc = v1_cs
        elif gamut_winner == 'video2':
            gamut_desc = v2_cs
        else:
            gamut_desc = 'Same color space'
        acw(comparison, self.CAT_COLOR_GAMUT, gamut_winner, v1_cs_score, v2_cs_score, gamut_desc)
        comparison['differences']['color'] = {
            'video1': {'bit_depth': v1_bd, 'color_space': v1_cs},
            'video2': {'bit_depth': v2_bd, 'color_space': v2_cs}
        }

    def _compare_si_ti_metrics(self, v1: Dict, v2: Dict, comparison: Dict) -> None:
        """Compare SI/TI (Spatial/Temporal Information) metrics."""
        v1_si_ti = v1.get('si_ti_metrics', {})
        v2_si_ti = v2.get('si_ti_metrics', {})
        if not (v1_si_ti and v2_si_ti):
            return

        v1_si, v2_si = v1_si_ti.get('si_mean', 0), v2_si_ti.get('si_mean', 0)
        v1_ti, v2_ti = v1_si_ti.get('ti_mean', 0), v2_si_ti.get('ti_mean', 0)
        acw = self._add_category_winner

        self.logger.info("\n📊 SI/TI Metrics (Spatial/Temporal Information):")
        self.logger.info(f"   Spatial: V1={v1_si:.2f}, V2={v2_si:.2f}")
        self.logger.info(f"   Temporal: V1={v1_ti:.2f}, V2={v2_ti:.2f}")

        comparison['differences']['si_ti'] = {
            'video1': {'si': v1_si, 'ti': v1_ti}, 'video2': {'si': v2_si, 'ti': v2_ti}
        }

        for label, cat, val1, val2, desc in [
            ('SI', self.CAT_DETAIL_SI, v1_si, v2_si, "Higher spatial information indicates more scene detail"),
            ('TI', self.CAT_MOTION_TI, v1_ti, v2_ti, "Higher temporal information indicates better motion rendering"),
        ]:
            if val1 > val2 * 1.05:
                winner = 'video1'
            elif val2 > val1 * 1.05:
                winner = 'video2'
            else:
                winner = 'tie'
            acw(comparison, cat, winner, val1, val2, desc)

    def _compare_gamut(self, v1_color: Dict, v2_color: Dict, comparison: Dict) -> None:
        """Compare gamut coverage between videos."""
        acw = self._add_category_winner
        v1_gamut = v1_color.get('gamut_coverage', {})
        v2_gamut = v2_color.get('gamut_coverage', {})
        if not (v1_gamut and v2_gamut):
            return
        v1_cov = v1_gamut.get('mean_coverage', 0)
        v2_cov = v2_gamut.get('mean_coverage', 0)
        self.logger.info(f"   Gamut Coverage: V1={v1_cov:.1f}%, V2={v2_cov:.1f}%")
        if v1_cov > v2_cov * 1.1:
            acw(comparison, self.CAT_GAMUT_USAGE, 'video1', v1_cov, v2_cov, "More vibrant colors across a wider range")
        elif v2_cov > v1_cov * 1.1:
            acw(comparison, self.CAT_GAMUT_USAGE, 'video2', v1_cov, v2_cov, "More vibrant colors across a wider range")
        else:
            acw(comparison, self.CAT_GAMUT_USAGE, 'tie', v1_cov, v2_cov, "Similar color gamut usage")

    def _detect_luminance_issues(self, v1_lum: Dict, v2_lum: Dict) -> tuple:
        """Detect black crush / highlight clipping issues in luminance data."""
        issue_checks = [('black_crush_detected', 'black crush'), ('highlight_clip_detected', 'highlight clipping')]
        v1_issues, v2_issues = [], []
        for key, label in issue_checks:
            if v1_lum.get(key):
                self.logger.info(f"     ⚠️  Video 1: {label.title()} detected")
                v1_issues.append(label)
            if v2_lum.get(key):
                self.logger.info(f"     ⚠️  Video 2: {label.title()} detected")
                v2_issues.append(label)
        return v1_issues, v2_issues

    def _compare_luminance(self, v1_color: Dict, v2_color: Dict, comparison: Dict) -> None:
        """Compare luminance distribution and detect quality issues."""
        acw = self._add_category_winner
        v1_lum = v1_color.get('luminance', {})
        v2_lum = v2_color.get('luminance', {})
        if not (v1_lum and v2_lum):
            return
        v1_dr, v2_dr = v1_lum.get('dynamic_range', 0), v2_lum.get('dynamic_range', 0)
        self.logger.info(f"   Luminance: V1 DR={v1_dr:.1f}, V2 DR={v2_dr:.1f}")

        v1_issues, v2_issues = self._detect_luminance_issues(v1_lum, v2_lum)

        dr_winner, dr_explanation = 'tie', "Similar dynamic range"
        if v1_dr > v2_dr * 1.1:
            dr_winner, dr_explanation = 'video1', "Better shadow-to-highlight contrast"
        elif v2_dr > v1_dr * 1.1:
            dr_winner, dr_explanation = 'video2', "Better shadow-to-highlight contrast"

        if len(v1_issues) > len(v2_issues) and dr_winner != 'video2':
            dr_winner, dr_explanation = 'video2', f"Video 1 has issues: {', '.join(v1_issues)}"
        elif len(v2_issues) > len(v1_issues) and dr_winner != 'video1':
            dr_winner, dr_explanation = 'video1', f"Video 2 has issues: {', '.join(v2_issues)}"

        acw(comparison, self.CAT_DYNAMIC_RANGE, dr_winner, v1_dr, v2_dr, dr_explanation)

        if v1_issues and not v2_issues:
            comparison['tradeoffs'].append(f"Video 1 shows {', '.join(v1_issues)}, Video 2 preserves these details better")
        elif v2_issues and not v1_issues:
            comparison['tradeoffs'].append(f"Video 2 shows {', '.join(v2_issues)}, Video 1 preserves these details better")

    def _compare_advanced_color(self, v1: Dict, v2: Dict, comparison: Dict) -> None:
        """Compare advanced color metrics (gamut coverage, luminance distribution)."""
        v1_color = v1.get('color_metrics', {})
        v2_color = v2.get('color_metrics', {})
        if not (v1_color and v2_color):
            return
        self.logger.info("\n🎨 Advanced Color Analysis:")
        self._compare_gamut(v1_color, v2_color, comparison)
        self._compare_luminance(v1_color, v2_color, comparison)

    def _try_neural_tiebreaker(self, v1: Dict, v2: Dict, comparison: Dict, pct_diff: float) -> None:
        """Run Neural IQA tiebreaker if scores are close enough."""
        if not self.neural_iqa:
            return
        threshold = getattr(self.config, 'neural_iqa_threshold_pct', 5.0)
        if pct_diff >= threshold:
            return
        self.logger.info(f"\n🧠 Scores within {pct_diff:.1f}% - Running Neural IQA tiebreaker...")
        try:
            result = self.neural_iqa.resolve_tiebreaker(
                self.video1_path, self.video2_path, v1, v2, self.frame_cache
            )
            if result:
                comparison['neural_iqa'] = result
                self.logger.info(f"   NIMA: V1={result['video1_score']:.2f}, V2={result['video2_score']:.2f}")
                if result.get('winner'):
                    self.logger.info(f"   🧠 Neural IQA suggests: {result['winner']}")
        except Exception as e:
            self.logger.warning(f"   ⚠️ Neural IQA failed: {e}")

    def _determine_final_verdict(self, v1: Dict, v2: Dict, comparison: Dict, reasons: list) -> None:
        """Determine winner, confidence level, and log final verdict."""
        self.logger.info("\n" + "=" * 60)
        self.logger.info("🏁 FINAL VERDICT")
        self.logger.info("=" * 60)
        self.logger.info(f"\n📊 Overall Scores: V1={v1['total_score']:.2f}, V2={v2['total_score']:.2f}")

        score_diff = abs(v1['total_score'] - v2['total_score'])
        pct_diff = (score_diff / max(v1['total_score'], v2['total_score'], 1)) * 100

        self._try_neural_tiebreaker(v1, v2, comparison, pct_diff)

        if v1['total_score'] > v2['total_score']:
            comparison['winner'] = 'video1'
            self.logger.info(f"\n🏆 WINNER: Video 1 ({self.video1_path.name})")
        elif v2['total_score'] > v1['total_score']:
            comparison['winner'] = 'video2'
            self.logger.info(f"\n🏆 WINNER: Video 2 ({self.video2_path.name})")
        else:
            comparison['winner'] = 'tie'
            self.logger.info("\n⚖️  RESULT: Perfect Tie!")

        confidence_levels = [(20, "Very High"), (10, "High"), (5, "Moderate")]
        confidence = "Low - Videos are very similar"
        for threshold, label in confidence_levels:
            if score_diff >= threshold:
                confidence = label
                break
        self.logger.info(f"   Confidence: {confidence} ({score_diff:.1f} point difference)")

        comparison['confidence'] = confidence
        comparison['score_difference'] = score_diff
        comparison['reasons'] = reasons

        self.logger.info("\n📋 Key Reasons:")
        for reason in (reasons or ["Videos are nearly identical in quality"]):
            self.logger.info(f"   {reason}")

    def generate_detailed_comparison(
        self,
        v1: Dict[str, Any],
        v2: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Generate detailed comparison with explanations."""
        self.logger.info("\n" + "=" * 60)
        self.logger.info("📊 COMPARISON RESULTS")
        self.logger.info("=" * 60)

        comparison = {
            'winner': None, 'confidence': None,
            'scores': {'video1': v1['total_score'], 'video2': v2['total_score']},
            'differences': {}, 'reasons': [], 'category_winners': {}, 'tradeoffs': []
        }
        reasons = []

        self._compare_hdr_formats(v1, v2, comparison, reasons)
        self._compare_sharpness(v1, v2, comparison, reasons)
        self._compare_compression(v1, v2, comparison, reasons)
        self._compare_color_depth(v1, v2, comparison, reasons)
        self._compare_si_ti_metrics(v1, v2, comparison)
        self._compare_advanced_color(v1, v2, comparison)
        self._generate_tradeoff_summary(comparison, v1, v2)
        self._determine_final_verdict(v1, v2, comparison, reasons)

        return comparison
    
    @staticmethod
    def _classify_category_wins(category_winners: Dict[str, Any]) -> tuple:
        """Classify category winners into v1 and v2 notable wins (>= 3% diff)."""
        v1_wins, v2_wins = [], []
        for category, data in category_winners.items():
            winner = data.get('winner', 'tie')
            pct = data.get('percentage_diff', 0)
            explanation = data.get('explanation', '')
            if display_even(data.get('video1_value'), data.get('video2_value'), pct):
                continue
            if winner == 'video1' and pct >= 3:
                v1_wins.append((category, pct, explanation))
            elif winner == 'video2' and pct >= 3:
                v2_wins.append((category, pct, explanation))
        return v1_wins, v2_wins

    def _build_quality_tech_tradeoffs(self, v1_wins: list, v2_wins: list,
                                       comparison: Dict[str, Any],
                                       v1: Dict[str, Any], v2: Dict[str, Any]) -> list:
        """Build trade-off narratives when both videos have notable wins."""
        tech_cats = {self.CAT_HDR_FORMAT, self.CAT_BIT_DEPTH, self.CAT_COMPRESSION, self.CAT_COLOR_GAMUT}
        quality_cats = {'Sharpness', self.CAT_DETAIL_SI, self.CAT_MOTION_TI, self.CAT_DYNAMIC_RANGE}
        tradeoffs = []

        v1_tech = [w for w in v1_wins if w[0] in tech_cats]
        v1_qual = [w for w in v1_wins if w[0] in quality_cats]
        v2_tech = [w for w in v2_wins if w[0] in tech_cats]
        v2_qual = [w for w in v2_wins if w[0] in quality_cats]

        # Quality-vs-technical trade-off (either direction)
        if v1_qual and v2_tech:
            qual_tech_pair = (v1_qual, v2_tech)
        elif v2_qual and v1_tech:
            qual_tech_pair = (v2_qual, v1_tech)
        else:
            qual_tech_pair = None
        if qual_tech_pair:
            q_wins, t_wins = qual_tech_pair
            q_label = "1" if q_wins is v1_qual else "2"
            t_label = "2" if q_label == "1" else "1"
            tradeoffs.append(
                f"Video {q_label} excels in perceptual quality ({', '.join(w[0].lower() for w in q_wins[:2])}), "
                f"while Video {t_label} has better technical specs ({', '.join(w[0].lower() for w in t_wins[:2])})"
            )

        tradeoffs.extend(self._check_sharpness_noise_tradeoff(comparison, v1, v2))
        tradeoffs.extend(self._check_hdr_sdr_tradeoff(comparison))
        return tradeoffs

    def _check_sharpness_noise_tradeoff(self, comparison: Dict, v1: Dict, v2: Dict) -> list:
        """Return sharpness-vs-denoising trade-off if present."""
        diffs = comparison.get('differences', {})
        v1_sharp = diffs.get('sharpness', {}).get('video1', 0)
        v2_sharp = diffs.get('sharpness', {}).get('video2', 0)
        v1_noise = v1.get('quality_metrics', {}).get('noise_level', 0)
        v2_noise = v2.get('quality_metrics', {}).get('noise_level', 0)
        if v1_sharp > v2_sharp and v1_noise < v2_noise:
            return ["Video 1 is sharper but may have more aggressive denoising (cleaner but potentially less film grain/texture)"]
        if v2_sharp > v1_sharp and v2_noise < v1_noise:
            return ["Video 2 is sharper but may have more aggressive denoising (cleaner but potentially less film grain/texture)"]
        return []

    def _check_hdr_sdr_tradeoff(self, comparison: Dict) -> list:
        """Return HDR-vs-SDR compatibility trade-off if applicable."""
        diffs = comparison.get('differences', {})
        v1_hdr = str(diffs.get('hdr_format', {}).get('video1', 'SDR'))
        v2_hdr = str(diffs.get('hdr_format', {}).get('video2', 'SDR'))
        v1_is_sdr = 'SDR' in v1_hdr
        v2_is_sdr = 'SDR' in v2_hdr
        if v1_is_sdr == v2_is_sdr:
            return []
        hdr_video = self.VIDEO_2 if v1_is_sdr else self.VIDEO_1
        sdr_video = self.VIDEO_1 if v1_is_sdr else self.VIDEO_2
        return [f"{hdr_video} offers HDR for better displays, while {sdr_video} (SDR) has broader compatibility"]

    def _build_viewing_recommendation(self, v1_wins: list, v2_wins: list) -> Optional[str]:
        """Build viewing recommendation if HDR and sharpness have different winners."""
        best_hdr = None
        best_sharp = None
        for source, label in [(v1_wins, 'video1'), (v2_wins, 'video2')]:
            for cat, _pct, _ in source:
                if 'HDR' in cat:
                    best_hdr = label
                if 'Sharp' in cat or 'Detail' in cat:
                    best_sharp = label
        if not (best_hdr and best_sharp and best_hdr != best_sharp):
            return None
        hdr_vid = self.VIDEO_1 if best_hdr == 'video1' else self.VIDEO_2
        sharp_vid = self.VIDEO_1 if best_sharp == 'video1' else self.VIDEO_2
        return (
            f"💡 Recommendation: Use {hdr_vid} on HDR displays, "
            f"{sharp_vid} for detail-critical viewing on SDR displays"
        )

    def _generate_tradeoff_summary(
        self, 
        comparison: Dict[str, Any], 
        v1: Dict[str, Any], 
        v2: Dict[str, Any]
    ) -> None:
        """Generate qualitative trade-off summaries based on category winners."""
        v1_wins, v2_wins = self._classify_category_wins(comparison.get('category_winners', {}))
        tradeoffs = comparison.get('tradeoffs', [])

        if v1_wins and v2_wins:
            tradeoffs.extend(self._build_quality_tech_tradeoffs(v1_wins, v2_wins, comparison, v1, v2))
        elif v1_wins:
            tradeoffs.append(f"Video 1 leads across most metrics ({', '.join(w[0] for w in v1_wins[:3])})")
        elif v2_wins:
            tradeoffs.append(f"Video 2 leads across most metrics ({', '.join(w[0] for w in v2_wins[:3])})")

        if v1_wins or v2_wins:
            rec = self._build_viewing_recommendation(v1_wins, v2_wins)
            if rec:
                tradeoffs.append(rec)

        comparison['tradeoffs'] = tradeoffs
    
    def generate_remux_plan(self, preferred_languages: Optional[List[str]] = None,
                            print_report: bool = True) -> Optional[Dict[str, Any]]:
        """
        Plan the best-of-breed output for the files just compared.

        The video comparison picks the better picture; audio is then decided by
        measuring the actual signal (see audio_analyzer) rather than by trusting codec
        names, because a "better" codec on paper is routinely an upmix or a
        lossy-to-lossy transcode. If the best video and best audio live in different
        files, this emits the exact lossless stream-copy command to combine them, but
        only after verifying the sources are frame-compatible.

        The plan is attached to self.results['remux_plan'] so it lands in the JSON
        report alongside the verdict.
        """
        try:
            import remux_planner
        except ImportError as exc:
            self.logger.warning(f"remux planner unavailable: {exc}")
            return None

        comparison = self.results.get('comparison') or {}
        winner = str(comparison.get('winner') or '').lower()
        # A tie still has a best-of-breed answer, so fall back to the higher score
        # rather than declining to plan.
        if winner == 'video1':
            winner_idx = 0
        elif winner == 'video2':
            winner_idx = 1
        else:
            s1 = float(comparison.get('video1_score') or comparison.get('axis_avg_score_v1') or 0)
            s2 = float(comparison.get('video2_score') or comparison.get('axis_avg_score_v2') or 0)
            winner_idx = 0 if s1 >= s2 else 1
            self.logger.info(
                "  no decisive video winner; using the higher-scoring file "
                f"(V1={s1:.1f} vs V2={s2:.1f}) as the video source"
            )

        files = [str(self.video1_path), str(self.video2_path)]
        labels = [Path(files[0]).name, Path(files[1]).name]
        if preferred_languages is None:
            preferred_languages = list(
                getattr(self.config, 'preferred_audio_languages', None) or ['eng'])

        self.logger.info("🔧 Planning best-of-breed remux (measuring audio signal)...")
        try:
            plan = remux_planner.plan_best_of_breed(
                files=files, video_winner_index=winner_idx,
                preferred_languages=preferred_languages, labels=labels,
            )
        except Exception as exc:
            self.logger.warning(f"remux planning failed: {exc}")
            return None

        plan_dict = plan.to_dict()
        audio_summary = plan_dict.pop('audio_comparison', None) or None
        self.results['remux_plan'] = plan_dict
        if audio_summary:
            self.results['audio_comparison'] = audio_summary
        if print_report:
            try:
                from audio_analyzer import audio_comparison_lines
                lines = audio_comparison_lines(audio_summary)
            except Exception:
                lines = []
            if lines:
                print()
                print("AUDIO COMPARISON (measured from the decoded signal)")
                print("-" * 70)
                print("\n".join(lines))
            print()
            print(remux_planner.format_plan_report(plan))
        return self.results['remux_plan']

    def save_report(self, output_path: Optional[str] = None) -> None:
        """
        Save detailed report to JSON file

        Args:
            output_path: Optional custom output path (uses config default if None)
        """
        explicit_path = output_path is not None
        if output_path is None:
            output_path = self.config.output_json
        
        output_file = Path(output_path)

        # Check disk space
        check_disk_space(output_file, required_mb=10.0)

        try:
            # A fresh install has no reports/ dir yet - create it rather than
            # assuming it exists (this crashed the very first real run after
            # installing: FileNotFoundError on the open() below).
            output_file.parent.mkdir(parents=True, exist_ok=True)
            # Which engine measured this result, and when: a report rendered later repeats it instead of
            # passing the renderer off as the producer.
            if isinstance(self.results, dict):
                self.results.setdefault('provenance', provenance_record())
            with open(output_file, 'w', encoding='utf-8') as f:
                # NaN = "metric unavailable". json.dump would emit the bare token NaN,
                # which is not valid JSON (browsers / strict parsers reject the report),
                # so write null instead.
                json.dump(_json_safe(self.results), f, indent=2, default=str)

            self.logger.info(f"\n💾 Report saved to: {output_file}")
            
            if self.config.generate_html_report:
                # Generate HTML report
                try:
                    html_path = self.config.output_html
                    if explicit_path:
                        # save_report(custom_path): keep the HTML beside that report
                        html_path = str(Path(output_path).with_suffix('.html'))
                    Path(html_path).parent.mkdir(parents=True, exist_ok=True)
                    self.html_generator.generate_report(
                        self.results,
                        output_path=html_path,
                        video1_path=str(self.video1_path),
                        video2_path=str(self.video2_path)
                    )
                except Exception as e:
                    self.logger.error(f"Failed to generate HTML report: {e}")
                
        except Exception as e:
            self.logger.error(f"Failed to save JSON report: {e}")
            raise
    
    @staticmethod
    def _write_video_summary(f, video_data: Dict[str, Any], label: str, score_override: Optional[float] = None,
                             comparison: Optional[Dict[str, Any]] = None, name: Optional[str] = None) -> None:
        """Write a single video's summary block to the text report (shared wording with the HTML report).

        MediaInfo frequently has no per-stream bitrate (MKV without BPS tags); that prints "not
        recorded in the file", and a missing score prints "not measured" instead of crashing on None or inventing a value.
        """
        score = score_override if score_override is not None else video_data.get('total_score')
        f.write("\n".join(text_video_lines(video_data, label, score, comparison, name=name)) + "\n")

    @staticmethod
    def _write_category_table(f, results: Dict[str, Any]) -> None:
        """Write the measured metrics: values, direction, result, difference (margin_percent), counted or not."""
        f.write("\n".join(text_metric_lines(results)) + "\n")

    @staticmethod
    def _write_hdr_assessment_section(f, assessment: Optional[Dict[str, Any]]) -> None:
        """Measured HDR delivery (real peak nits, genuine versus fake) and how HDR vs SDR was settled."""
        try:
            from hdr_tonemap import hdr_assessment_lines
            lines = hdr_assessment_lines(assessment)
        except Exception:
            lines = []
        if not lines:
            return
        f.write("HDR ASSESSMENT (measured, not from labels):\n")
        f.write("-" * 70 + "\n")
        for line in lines:
            f.write(line + "\n")
        f.write("\n")

    @staticmethod
    def _write_dv_section(f, dv_report: Optional[Dict[str, Any]]) -> None:
        """Dolby Vision facts for both files and the comparison, when either claims DV."""
        try:
            from dolby_vision_analyzer import dv_report_lines
            lines = dv_report_lines(dv_report)
        except Exception:
            lines = []
        if not lines:
            return
        f.write("DOLBY VISION:\n")
        f.write("-" * 70 + "\n")
        for line in lines:
            f.write(line + "\n")
        f.write("\n")

    @staticmethod
    def _write_denoise_section(f, denoise_finding: Optional[Dict[str, Any]]) -> None:
        """
        Write the denoise-detection finding to the saved report.

        This is the caveat most likely to change how the winner should be read: several
        'cleanliness' metrics (noise_level, blocking, compression_noise, piqe, brisque)
        score removed grain as an improvement, so their wins for the denoised file are
        not independent evidence of higher quality.
        """
        if not denoise_finding or not denoise_finding.get('detected'):
            return
        suspect = str(denoise_finding.get('suspect_file', '')).upper()
        f.write("⚠️  DENOISE DETECTION:\n")
        f.write("-" * 70 + "\n")
        f.write(
            f"{suspect} shows the signature of denoising/grain removal: "
            f"{abs(denoise_finding.get('texture_delta_pct', 0)):.1f}% less flat-region "
            f"texture while edge strength differs by only "
            f"{abs(denoise_finding.get('edge_delta_pct', 0)):.1f}%.\n"
        )
        wins = denoise_finding.get('suspect_metric_wins') or []
        if wins:
            f.write(f"\n{suspect} wins these metrics, but they reward an absence of "
                    "detail rather than its presence, so treat the wins as EXPLAINED by "
                    "the denoising, not independent evidence of quality:\n")
            for m in wins:
                f.write(f"  - {m}\n")
        f.write("\n")

    @staticmethod
    def _write_audio_section(f, audio_summary: Optional[Dict[str, Any]]) -> None:
        """Per-track audio comparison (measured from the decoded signal, not from codec names)."""
        try:
            from audio_analyzer import audio_comparison_lines
            lines = audio_comparison_lines(audio_summary)
        except Exception:
            lines = []
        if not lines:
            return
        f.write("AUDIO COMPARISON (measured from the decoded signal):\n")
        f.write("-" * 70 + "\n")
        for line in lines:
            f.write(line + "\n")
        f.write("\n")

    @staticmethod
    def _write_remux_section(f, remux_plan: Optional[Dict[str, Any]]) -> None:
        """Write the best-of-breed remux plan to the saved report."""
        if not remux_plan:
            return
        f.write("=" * 70 + "\n")
        f.write("BEST-OF-BREED REMUX PLAN\n")
        f.write("=" * 70 + "\n\n")
        if not remux_plan.get('needed'):
            f.write(f"{remux_plan.get('skip_reason', 'No remux needed.')}\n\n")
            return
        for line in remux_plan.get('explanation') or []:
            f.write(f"  {line}\n")
        safe = remux_plan.get('safe')
        f.write(f"\nStatus: {'SAFE - verified frame-compatible' if safe else 'UNSAFE - do not run'}\n")
        for warning in remux_plan.get('warnings') or []:
            f.write(f"  ! {warning}\n")
        if safe and remux_plan.get('ffmpeg_command'):
            f.write("\nCommand (lossless stream copy) - PowerShell:\n")
            f.write(f"  {remux_plan['ffmpeg_command']}\n")
            cmd_form = remux_plan.get('ffmpeg_command_cmd')
            if cmd_form and cmd_form != remux_plan['ffmpeg_command']:
                f.write("\nSame command for cmd.exe:\n")
                f.write(f"  {cmd_form}\n")
            if remux_plan.get('command_note'):
                f.write(f"  ({remux_plan['command_note']})\n")
            f.write("\nVerify afterwards:\n")
            f.write(f"  {remux_plan.get('verify_command', '')}\n")
        f.write("\n")

    @staticmethod
    def _write_wrapped_list(f, title: str, items: list, bullet: str = "•") -> None:
        """Write a list with word-wrapping for long items."""
        f.write(f"{title}\n")
        f.write("-" * 70 + "\n")
        for item in items:
            if len(item) > 68:
                words = item.split()
                line = f"{bullet} "
                for word in words:
                    if len(line) + len(word) > 68:
                        f.write(f"{line}\n")
                        line = "  " + word + " "
                    else:
                        line += word + " "
                if line.strip():
                    f.write(f"{line.strip()}\n")
            else:
                f.write(f"{bullet} {item}\n")
        f.write("\n")

    def generate_text_report(self, output_path: Optional[str] = None) -> None:
        """
        Generate human-readable text report
        
        Args:
            output_path: Optional custom output path (uses config default if None)
        """
        if output_path is None:
            output_path = self.config.output_text
        
        output_file = Path(output_path)
        check_disk_space(output_file, required_mb=1.0)

        try:
            output_file.parent.mkdir(parents=True, exist_ok=True)
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write("=" * 70 + "\n")
                f.write("4K VIDEO COMPARATOR REPORT\n")
                f.write("=" * 70 + "\n\n")

                comparison = self.results['comparison']
                v1 = self.results['video1']
                v2 = self.results['video2']
                names = _names(self.results)
                self._write_video_summary(f, v1, "VIDEO 1", score_override=comparison.get('axis_avg_score_v1'),
                                          comparison=comparison, name=names['video1'])
                self._write_video_summary(f, v2, "VIDEO 2", score_override=comparison.get('axis_avg_score_v2'),
                                          comparison=comparison, name=names['video2'])

                # The result's own decision (winner, stage, rule, axis counts, confidence), never recounted.
                f.write("\n".join(text_verdict_lines(self.results)) + "\n")

                self._write_category_table(f, self.results)
                
                hdr_warnings = self.results['comparison'].get('hdr_warnings', [])
                if hdr_warnings:
                    self._write_wrapped_list(f, "⚠️  HDR QUALITY WARNINGS:", hdr_warnings)

                tradeoffs = self.results['comparison'].get('tradeoffs', [])
                if tradeoffs:
                    self._write_wrapped_list(f, f"{even_axes_title(self.results['comparison']).upper()}:", tradeoffs)

                if 'reasons' in self.results['comparison']:
                    f.write("KEY DIFFERENCES:\n")
                    f.write("-" * 70 + "\n")
                    for reason in self.results['comparison']['reasons']:
                        f.write(f"{reason}\n")

                self._write_dv_section(f, self.results['comparison'].get('dv_report'))
                self._write_hdr_assessment_section(f, self.results['comparison'].get('hdr_assessment'))
                self._write_denoise_section(f, self.results['comparison'].get('denoise_finding'))
                self._write_audio_section(f, self.results.get('audio_comparison'))
                self._write_remux_section(f, self.results.get('remux_plan'))

            self.logger.info(f"📄 Text report saved to: {output_file}")
        except Exception as e:
            self.logger.error(f"Failed to save text report: {e}")
            raise


# ==================== MAIN EXECUTION ====================

# Frame-pair counts behind --fast / --accurate for the enhanced comparator. The presets in
# config.py only tune the legacy per-metric sample counts, which the enhanced path never
# reads, so before this the two flags changed nothing about how much was actually sampled.
FAST_SAMPLE_COUNT = 15
ACCURATE_SAMPLE_COUNT = 60


def build_enhanced_comparator_kwargs(config, num_samples: Optional[int] = None) -> Dict[str, Any]:
    """
    Every verdict-affecting EnhancedVideoComparator argument, derived from a config.

    Single source of truth shared by the pairwise path (_compare_with_enhanced) and the
    N-way / round-robin GUI, so the same pair judged with the same settings cannot get a
    different verdict depending on which mode ran it. (Round-robin used to hard-code
    require_alignment_for_hard_rules=False, force precision_mode, and substitute its own
    per-pair seed and sampler margins.)

    Only run plumbing (progress_callback, cancel_event, logger) is left to the caller.
    """
    def g(name, default):
        return getattr(config, name, default)

    return dict(
        num_samples=num_samples if num_samples is not None else g('sample_count', 30),
        use_full_resolution=True,  # Critical: no downscaling
        use_streaming=bool(g('enable_streaming', False) or not g('cache_enabled', True)),
        precision_mode=g('precision_mode', False),
        random_seed=g('random_seed', None),
        min_alignment_confidence=g('min_alignment_confidence', 0.75),
        require_alignment_for_hard_rules=g('require_alignment_for_hard_rules', True),
        confidence_calibration=g('confidence_calibration', True),
        precision_bias_strength=g('precision_bias_strength', 0.6),
        enable_audio_tiebreaker=g('enable_audio_tiebreaker', True),
        audio_tiebreak_min_gap=g('audio_tiebreak_min_gap', 12.0),
        samples_per_hour=g('samples_per_hour', 25),
        enable_video_alignment=g('enable_video_alignment', True),
        auto_adjust_samples=g('auto_adjust_samples', True),
        min_sample_adequacy=g('min_sample_adequacy', 0.8),
        min_samples=g('min_samples', 15),
        max_samples=g('max_samples', 100),
        enable_gpu=g('enable_gpu', True),
        # --skip-intro / --skip-credits used to be applied only to the legacy
        # sampler built in __init__; the enhanced comparator never saw them.
        skip_start_seconds=g('skip_intro_seconds', None),
        skip_end_seconds=g('skip_credits_seconds', None),
    )


def resolve_html_report_path(output_json: str, output_text: str,
                             output_html: Optional[str] = None) -> str:
    """Where the HTML report goes.

    An explicit --output-html wins. Otherwise the HTML report sits beside the JSON report
    (same directory, same stem, .html), so --output-json/--output-text never leave a stray
    HTML file in a different, hard-coded location.
    """
    if output_html:
        return str(output_html)
    base = Path(output_json or output_text or "comparison_report.json")
    return str(base.with_suffix(".html"))


def build_config_from_args(args) -> VideoAnalysisConfig:
    """Translate parsed CLI arguments into a VideoAnalysisConfig (never mutates DEFAULT_CONFIG)."""
    import copy
    if args.fast:
        from config import get_fast_config
        config = get_fast_config()
        config.sample_count = FAST_SAMPLE_COUNT
        # Precision mode otherwise bumps the sample count straight back up to the
        # duration-derived target, silently undoing --fast.
        config.auto_adjust_samples = False
    elif args.accurate:
        from config import get_accurate_config
        config = get_accurate_config()
        config.sample_count = ACCURATE_SAMPLE_COUNT
    else:
        config = copy.deepcopy(DEFAULT_CONFIG)

    # Apply command line overrides
    config.output_json = args.output_json
    config.output_text = args.output_text
    config.output_html = resolve_html_report_path(
        args.output_json, args.output_text, getattr(args, 'output_html', None))
    config.cache_enabled = not args.no_cache
    config.verbose = not args.quiet
    config.enable_smart_sampling = not args.no_smart_sampling
    config.enable_video_alignment = not args.no_alignment
    config.skip_intro_seconds = args.skip_intro
    config.skip_credits_seconds = args.skip_credits
    return config


def _make_console_safe() -> None:
    """Never let a status symbol (the check mark, emoji) kill the run on a legacy Windows code page.

    Run directly (without the launchers, which set PYTHONUTF8) and redirected to a file or pipe, stdout is
    cp1252 and printing the final "Comparison complete" line raised UnicodeEncodeError after all the work
    was done (exit code 1). Unencodable characters are now replaced instead.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")      # type: ignore[union-attr]
        except Exception:
            pass


def main():
    """Main function to run the comparison"""
    _make_console_safe()
    parser = argparse.ArgumentParser(
        description='Compare two 4K movie video files',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python video_comparator.py video1.mkv video2.mkv
  python video_comparator.py movie1.mp4 movie2.mp4 --output-json results.json
  python video_comparator.py video1.mkv video2.mkv --fast
        """
    )
    parser.add_argument('video1', help='Path to first video file')
    parser.add_argument('video2', help='Path to second video file')
    parser.add_argument('--output-json', default='comparison_report.json',
                       help='Output JSON report path (default: comparison_report.json)')
    parser.add_argument('--output-text', default='comparison_report.txt',
                       help='Output text report path (default: comparison_report.txt)')
    parser.add_argument('--output-html', default=None,
                       help='Output HTML report path (default: next to --output-json, '
                            'same name with .html)')
    parser.add_argument('--fast', action='store_true',
                       help='Use fast mode with reduced sampling')
    parser.add_argument('--accurate', action='store_true',
                       help='Use accurate mode with increased sampling')
    parser.add_argument('--no-cache', action='store_true',
                       help='Disable caching')
    parser.add_argument('--verbose', action='store_true', default=True,
                       help='Enable verbose output (default: True)')
    parser.add_argument('--quiet', action='store_true',
                       help='Minimal output')
    parser.add_argument('--no-smart-sampling', action='store_true',
                       help='Disable scene-aware sampling (use uniform sampling)')
    parser.add_argument('--no-alignment', action='store_true',
                       help='Disable video alignment detection')
    parser.add_argument('--skip-intro', type=float, default=120.0,
                       help='Seconds to skip at start (default: 120)')
    parser.add_argument('--skip-credits', type=float, default=120.0,
                       help='Seconds to skip at end (default: 120)')
    parser.add_argument('--no-remux-plan', action='store_true',
                       help='Skip best-of-breed remux planning (which decodes audio to '
                            'measure it, adding ~1-2 min)')
    parser.add_argument('--audio-languages', default='eng',
                       help='Comma-separated audio languages to carry into the remux '
                            'plan, best first (default: eng)')
    
    args = parser.parse_args()

    # Tell the user once, up front, about degraded-but-working setups (OpenCV is CPU-only,
    # torch failed to load, ...) so they do not have to dig through the log to learn why
    # the GPU path or neural metrics are missing.
    try:
        runtime_bootstrap.warn_if_degraded(logging.getLogger('VideoComparator'))
    except Exception:
        pass

    try:
        config = build_config_from_args(args)

        # Create comparator
        comparator = MovieVideoComparator(args.video1, args.video2, config=config)
        
        # Run comparison
        comparator.compare_videos()

        # Plan the best-of-breed output before saving, so the plan is in the reports
        if not args.no_remux_plan:
            langs = [l.strip() for l in args.audio_languages.split(',') if l.strip()]
            comparator.generate_remux_plan(preferred_languages=langs)

        # Save reports
        comparator.save_report()
        comparator.generate_text_report()

        print("\n✅ Comparison complete!")
        print("\nTo view results:")
        print(f"   JSON: {args.output_json}")
        print(f"   Text: {args.output_text}")
        
        sys.exit(0)
    
    except (VideoValidationError, CorruptedVideoError, CodecNotSupportedError, 
            MediaInfoNotFoundError, InsufficientDiskSpaceError) as e:
        print(f"❌ Error: {e}")
        sys.exit(1)
    except FileNotFoundError as e:
        print(f"❌ File not found: {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n⏹ Interrupted by user")
        sys.exit(130)
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
