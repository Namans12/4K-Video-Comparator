#!/usr/bin/env python3
"""
Smart Sampler - Scene-Aware and Aligned Video Frame Sampling

This module provides intelligent frame sampling for video comparison:

1. Scene-Aware Sampling:
   - Detects scene changes using histogram analysis
   - Samples diverse frame types (dark, bright, midtone, high-motion)
   - Avoids bias from uniform sampling

2. Video Alignment:
   - Skips intro logos and credits
   - Uses content fingerprinting to match equivalent frames
   - Handles videos with different frame counts or offsets

3. Content-Based Frame Selection:
   - Selects frames with skin tones (important for quality)
   - Includes dark scenes (shadow detail)
   - Includes bright/highlight scenes (highlight detail)
   - Includes high-motion frames (motion handling)
"""

import sys
import os
from contextlib import contextmanager
import math

# IMPORTANT: Set OpenCV/FFmpeg log levels BEFORE importing cv2
os.environ['OPENCV_LOG_LEVEL'] = 'ERROR'
os.environ['OPENCV_FFMPEG_LOGLEVEL'] = '-8'  # AV_LOG_QUIET
os.environ['OPENCV_FFMPEG_READ_ATTEMPTS'] = '65536'
os.environ['OPENCV_OPENCL_LOGGING'] = '0'    # Suppress OpenCL initialization messages
os.environ['OPENCV_OPENCL_DEBUG'] = '0'      # Suppress OpenCL debug messages
os.environ['OPENCV_VIDEOIO_DEBUG'] = '0'     # Suppress video I/O debug messages

import cv2
try:
    if hasattr(cv2, "setLogLevel"):
        cv2.setLogLevel(0)  # 0 = SILENT (most aggressive suppression)
except Exception:
    pass

import numpy as np
from pathlib import Path
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum

import brightness_bands as _bb
import letterbox
import logging
import re
import subprocess

from bounded_subprocess import run_bounded
from ffmpeg_locator import find_ffmpeg, find_ffprobe


class Av1Reader:
    """Reads an AV1 file through ffmpeg's dav1d decoder, with the few cv2.VideoCapture calls that lining up uses.

    OpenCV's own AV1 decoder needs seconds for every jump. Only for finding the start difference: the measured frames
    are still read as before. Falls back to OpenCV for good when ffmpeg cannot deliver.
    """

    SKIP_AHEAD = 48                      # a jump this short forward is read through instead of started again
    area: Optional[letterbox.Rect] = None

    def __init__(self, path: str, cap: cv2.VideoCapture, ffmpeg: str):
        self._path, self._cap, self._ffmpeg = path, cap, ffmpeg
        self._wide, self._high = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        self._next, self._proc, self._late, self._broken = 0, None, self._video_starts_late(), False

    def _video_starts_late(self) -> float:
        """Seconds between the start of the file and its first picture (ffmpeg seeks from the former)."""
        ffprobe = find_ffprobe(self._ffmpeg)
        if not ffprobe:
            return 0.0
        done = run_bounded([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "format=start_time:stream=start_time",
                            "-of", "csv=p=0", self._path], capture_output=True, timeout=60,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            stream, whole = (float(v) for v in done.stdout.decode("ascii", "replace").split()[:2])
            return stream - whole
        except ValueError:
            return 0.0

    def isOpened(self) -> bool:
        return self._cap.isOpened()

    def get(self, what: int) -> float:
        return float(self._next) if what == cv2.CAP_PROP_POS_FRAMES and not self._broken else self._cap.get(what)

    def set(self, what: int, value: float) -> bool:
        if self._broken or what != cv2.CAP_PROP_POS_FRAMES:
            return self._cap.set(what, value)
        n = max(0, int(value))
        if self._proc is not None and 0 <= n - self._next <= self.SKIP_AHEAD:
            while self._next < n and self.read()[0]:
                pass
        if self._next != n:
            self._stop()
            self._next = n
        return True

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self._broken:
            return self._cap.read()
        fresh = self._proc is None
        if fresh:
            jump = ["-ss", f"{max(0.0, (self._next - 0.5) / self._fps + self._late):.6f}"] if self._next else []
            self._proc = subprocess.Popen(
                [self._ffmpeg, "-v", "error", "-nostdin", "-c:v", "libdav1d", *jump, "-i", self._path, "-map", "0:v:0", "-an", "-sn",
                 "-fps_mode", "passthrough", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        size = self._wide * self._high * 3
        data = self._proc.stdout.read(size)
        if len(data) == size:
            self._next += 1
            return True, np.frombuffer(data, np.uint8).reshape(self._high, self._wide, 3).copy()
        self._stop()
        if fresh:                                            # not even one picture: this ffmpeg cannot do it
            self._broken = True
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, self._next)
            return self._cap.read()
        return False, None

    def _stop(self) -> None:
        if self._proc is not None:
            self._proc.kill()
            self._proc.stdout.close()
            self._proc.wait()
            self._proc = None

    def release(self) -> None:
        self._stop()
        self._cap.release()


class PictureReader:
    """A cv2.VideoCapture that also knows the picture area of its film (``letterbox.Rect``; None: the whole frame).

    A wrapper on purpose: a subclass of cv2.VideoCapture crashes Python when it is thrown away.
    """

    def __init__(self, cap: cv2.VideoCapture, area: Optional[letterbox.Rect]):
        self._cap, self.area = cap, area

    def __getattr__(self, name: str):
        return getattr(self._cap, name)


def open_for_lining_up(path: Path, area: Optional[letterbox.Rect] = None):
    """The file opened for finding the start difference: AV1 through ffmpeg (about 7 times faster), all else as usual."""
    cap = cv2.VideoCapture(str(path))
    if cap.isOpened() and int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little", signed=False).lower() == b"av01":
        ffmpeg = find_ffmpeg(prefer_cuda=False, prefer_libvmaf=False)
        if ffmpeg:
            reader = Av1Reader(str(path), cap, ffmpeg)
            reader.area = area
            return reader
    return PictureReader(cap, area)


@contextmanager
def suppress_stderr():
    """
    Context manager to suppress stderr at OS level (for FFmpeg/OpenCV C library warnings).
    This suppresses messages like:
    - [matroska,webm @ ...] Unsupported encoding type
    - [hevc @ ...] First slice in a frame missing
    """
    # Save the original stderr file descriptor
    stderr_fd = sys.stderr.fileno()
    saved_stderr_fd = os.dup(stderr_fd)
    
    try:
        # Open devnull and redirect stderr to it
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, stderr_fd)
        os.close(devnull)
        yield
    finally:
        # Restore original stderr
        os.dup2(saved_stderr_fd, stderr_fd)
        os.close(saved_stderr_fd)


class FrameCategory(Enum):
    """Categories for sampled frames"""
    VERY_DARK = "very_dark"          # Very low brightness (<25) - critical for HDR shadows
    DARK = "dark"                    # Low brightness (25-50) - shadow detail
    BRIGHT = "bright"                # High brightness (178-230) - highlight detail
    VERY_BRIGHT = "very_bright"      # Very high brightness (>230) - critical for HDR highlights
    MIDTONE = "midtone"              # Medium brightness (skin tones)
    HIGH_MOTION = "high_motion"      # High motion (motion handling)
    HIGH_DETAIL = "high_detail"      # High edge complexity
    GRADIENT = "gradient"            # Smooth gradients (banding risk)
    SKIN_TONE = "skin_tone"          # Contains skin tones


@dataclass
class SampledFrame:
    """Information about a sampled frame"""
    frame_index: int
    timestamp: float
    category: FrameCategory
    brightness: float
    motion_score: float
    detail_score: float
    has_skin_tones: bool
    fingerprint: str  # Content hash for alignment


@dataclass
class VideoAlignment:
    """Alignment information between two videos"""
    video1_offset_frames: int = 0
    video2_offset_frames: int = 0
    video1_start_frame: int = 0
    video1_end_frame: int = 0
    video2_start_frame: int = 0
    video2_end_frame: int = 0
    confidence: float = 1.0
    method: str = "default"
    # Piecewise time mapping anchors: (video1_time_sec, video2_time_sec)
    # Used to handle non-linear drift/trims beyond a single global offset.
    timewarp_anchors: List[Tuple[float, float]] = field(default_factory=list)


@dataclass
class SmartSamplingConfig:
    """Configuration for smart sampling"""
    # Sampling counts per category
    very_dark_samples: int = 3       # Critical for HDR shadow testing
    dark_samples: int = 3
    bright_samples: int = 3
    very_bright_samples: int = 3     # Critical for HDR highlight testing
    midtone_samples: int = 4
    high_motion_samples: int = 2
    high_detail_samples: int = 3
    skin_tone_samples: int = 2
    gradient_samples: int = 2        # Critical for banding detection
    
    # Skip margins (avoid logos/credits). Honoured for every clip length; 0 means 0. When
    # start + end would consume the clip, the sampler uses the central 80% instead.
    skip_start_seconds: float = 120.0  # Skip first 2 minutes
    skip_end_seconds: float = 120.0    # Skip last 2 minutes
    # Deprecated and no longer read (kept so older callers constructing the config with
    # these keywords keep working). They used to replace the margins above for clips
    # under 10 minutes.
    min_skip_start_seconds: float = 30.0
    min_skip_end_seconds: float = 30.0
    
    # Thresholds. Derived from brightness_bands so the sampler's categories match the
    # bands the scorer reports; these three modules used to disagree (dark was < 50
    # here, 30-60 in axis_scoring, < 50 with a 3-band scheme in enhanced_comparator).
    very_dark_threshold: float = _bb.VERY_DARK_MAX   # < this is very dark
    dark_threshold: float = _bb.DARK_MAX             # < this is dark
    bright_threshold: float = _bb.MIDTONE_MAX        # > this is bright
    very_bright_threshold: float = _bb.BRIGHT_MAX    # > this is very bright
    high_motion_threshold: float = 15.0
    high_detail_threshold: float = 0.1
    gradient_variance_threshold: float = 5.0  # Low local variance = smooth gradient
    
    # Alignment
    enable_alignment: bool = True
    alignment_samples: int = 10        # Frames to use for alignment
    alignment_tolerance_frames: int = 5  # Max frames offset to consider
    alignment_max_offset_seconds: float = 12.0  # Search window for fallback content alignment
    alignment_search_step_seconds: float = 1.5  # Time step for fallback search
    alignment_fallback_samples: int = 3  # How many anchor timestamps to test
    
    # Performance - optimized for 4K
    max_scene_detection_samples: int = 50  # Reduced from 100 for faster 4K analysis
    fingerprint_size: Tuple[int, int] = (16, 16)  # For perceptual hashing
    analysis_resolution: Tuple[int, int] = (640, 360)  # Downscale 4K for analysis speed
    
    @property
    def total_target_samples(self) -> int:
        """Total number of samples to collect"""
        return (
            self.very_dark_samples +
            self.dark_samples + 
            self.bright_samples +
            self.very_bright_samples +
            self.midtone_samples + 
            self.high_motion_samples + 
            self.high_detail_samples + 
            self.skin_tone_samples +
            self.gradient_samples
        )


class SmartSampler:
    """
    Intelligent frame sampler for video comparison.
    
    Provides scene-aware sampling that ensures diverse, representative
    frames are selected for quality analysis.
    """
    
    def __init__(
        self,
        config: Optional[SmartSamplingConfig] = None,
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize smart sampler.
        
        Args:
            config: Sampling configuration
            logger: Optional logger instance
        """
        self.config = config or SmartSamplingConfig()
        self.logger = logger or logging.getLogger(__name__)
        # For each pair of the last pairing call: video2 time minus video1 time of the same picture (seconds),
        # or None when the pair is matched by frame number (same frames at a different speed) or was clamped.
        # The frame reader uses it to fetch video2's picture by the presentation time of video1's picture.
        self.last_pair_time_offsets: Dict[Tuple[int, int], Optional[float]] = {}
        # Set by the caller: True once the comparison is being stopped, so a long check can end early.
        self.cancelled: Callable[[], bool] = lambda: False
        # Set by the caller: file -> picture area of its whole film (letterbox.Rect), for files with black bars.
        self.picture_areas: Dict[str, letterbox.Rect] = {}

    def get_smart_sample_indices(
        self,
        video_path: Path,
        num_samples: Optional[int] = None
    ) -> List[SampledFrame]:
        """
        Get intelligently selected frame indices.
        
        Args:
            video_path: Path to video file
            num_samples: Override total samples (optional)
            
        Returns:
            List of SampledFrame with diverse categories
        """
        self.logger.info(f"🎯 Smart sampling: {video_path.name}")
        
        with suppress_stderr():
            cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            self.logger.error(f"Cannot open video: {video_path}")
            return []
        
        try:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
            duration = total_frames / fps
            
            # Calculate sampling range (skip intro/credits)
            start_frame, end_frame = self._get_sampling_range(
                total_frames, fps, duration
            )
            
            self.logger.info(
                f"  📊 Sampling range: frames {start_frame}-{end_frame} "
                f"({(end_frame-start_frame)/fps:.1f}s of {duration:.1f}s total)"
            )
            
            # Analyze candidate frames
            candidates = self._analyze_candidate_frames(
                cap, start_frame, end_frame, fps
            )
            
            # Select diverse samples
            samples = self._select_diverse_samples(candidates, num_samples)
            
            self.logger.info(f"  ✅ Selected {len(samples)} diverse samples")
            return samples
            
        finally:
            cap.release()
    
    def _get_sampling_range(
        self,
        total_frames: int,
        fps: float,
        duration: float
    ) -> Tuple[int, int]:
        """
        Calculate frame range to sample from (skipping intro/credits).
        
        Args:
            total_frames: Total frame count
            fps: Video frame rate
            duration: Total duration in seconds
            
        Returns:
            Tuple of (start_frame, end_frame)
        """
        total_frames = int(total_frames or 0)
        if total_frames <= 0:
            return 0, 0
        if not fps or fps <= 0:
            fps = 24.0
        if not duration or duration <= 0:
            duration = total_frames / fps

        # The configured margins are honoured for EVERY duration, and an explicit 0 means
        # 0. (Previously clips under 10 min used only the *minimum* margins, clips of
        # 10-30 min a hard-coded 60 s cap, and only >30 min clips the configured values -
        # so --skip-intro/--skip-credits were silently ignored for most inputs.)
        skip_start = self._configured_skip(self.config.skip_start_seconds, 120.0)
        skip_end = self._configured_skip(self.config.skip_end_seconds, 120.0)

        remaining = duration - skip_start - skip_end
        min_window = min(self.MIN_SAMPLING_WINDOW_SECONDS, duration * 0.5)
        if remaining < min_window:
            # The requested margins would eat the whole clip (or leave a sliver). Fall
            # back to the central 80%, i.e. a 10% margin each side.
            fallback = duration * 0.1
            self.logger.info(
                f"  ↔ skip margins {skip_start:.1f}s + {skip_end:.1f}s leave "
                f"{max(remaining, 0.0):.1f}s of a {duration:.1f}s clip - sampling the central "
                f"window ({fallback:.1f}s - {duration - fallback:.1f}s) instead"
            )
            skip_start = skip_end = fallback

        start_frame = int(round(skip_start * fps))
        end_frame = total_frames - int(round(skip_end * fps))

        # `end_frame` is an EXCLUSIVE bound, so it may never exceed total_frames (the old
        # `max(start + 100, ...)` pushed it past the end of any clip under ~100 frames,
        # which is what produced the duplicate (last, last) pairs downstream), and the
        # highest usable index is total_frames - 1.
        start_frame = max(0, min(start_frame, total_frames - 1))
        end_frame = max(start_frame + 1, min(end_frame, total_frames))

        return start_frame, end_frame

    # Smallest sampling window (seconds) worth keeping before falling back to the
    # central window.
    MIN_SAMPLING_WINDOW_SECONDS = 2.0

    @staticmethod
    def _configured_skip(value: Optional[float], default: float) -> float:
        """A configured margin in seconds: None/NaN -> default, 0 stays 0, negatives clamp to 0."""
        if value is None:
            return default
        try:
            v = float(value)
        except (TypeError, ValueError):
            return default
        if math.isnan(v):
            return default
        return max(0.0, v)
    
    def _analyze_candidate_frames(
        self,
        cap: cv2.VideoCapture,
        start_frame: int,
        end_frame: int,
        fps: float
    ) -> List[SampledFrame]:
        """
        Analyze candidate frames for sampling.
        
        Args:
            cap: OpenCV VideoCapture
            start_frame: First frame to consider
            end_frame: Last frame to consider
            fps: Frame rate
            
        Returns:
            List of analyzed candidate frames
        """
        candidates = []
        range_size = end_frame - start_frame
        
        # Determine sample interval - limit candidates for speed
        # For 4K video, we don't need many candidates
        num_candidates = min(self.config.max_scene_detection_samples, range_size // 100)
        num_candidates = max(20, num_candidates)  # At least 20 candidates
        sample_interval = max(1, range_size // num_candidates)
        
        self.logger.info(
            f"  🔍 Analyzing {num_candidates} candidate frames "
            f"(every {sample_interval} frames)"
        )
        
        prev_frame = None
        target_size = getattr(self.config, 'analysis_resolution', (640, 360))
        
        for i, frame_idx in enumerate(range(start_frame, end_frame, sample_interval)):
            # Use time-based seeking (faster than frame seeking for 4K)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            
            if not ret or frame is None:
                continue
            
            # IMMEDIATELY downscale 4K frame for fast analysis
            h, w = frame.shape[:2]
            if w > target_size[0] or h > target_size[1]:
                frame = cv2.resize(frame, target_size, interpolation=cv2.INTER_AREA)
            
            # Analyze frame characteristics (on downscaled frame)
            brightness = self._calculate_brightness(frame)
            detail_score = self._calculate_detail_score(frame)
            has_skin = self._detect_skin_tones(frame)
            fingerprint = self._calculate_fingerprint(frame)
            gradient_score = self._calculate_gradient_score(frame)
            
            # Calculate motion (if we have previous frame)
            motion_score = 0.0
            if prev_frame is not None:
                motion_score = self._calculate_motion(prev_frame, frame)
            
            # Categorize frame (with gradient score for better detection)
            category = self._categorize_frame(
                brightness, motion_score, detail_score, has_skin, gradient_score
            )
            
            candidates.append(SampledFrame(
                frame_index=frame_idx,
                timestamp=frame_idx / fps,
                category=category,
                brightness=brightness,
                motion_score=motion_score,
                detail_score=detail_score,
                has_skin_tones=has_skin,
                fingerprint=fingerprint
            ))
            
            prev_frame = frame
        
        return candidates
    
    def _calculate_brightness(self, frame: np.ndarray) -> float:
        """Calculate average brightness of frame."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return float(gray.mean())
    
    def _calculate_detail_score(self, frame: np.ndarray) -> float:
        """Calculate edge/detail complexity."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Downscale for speed
        small = cv2.resize(gray, (640, 360))
        edges = cv2.Canny(small, 50, 150)
        return float(edges.sum()) / (small.shape[0] * small.shape[1])
    
    def _calculate_gradient_score(self, frame: np.ndarray) -> float:
        """
        Calculate gradient smoothness score for banding detection.
        
        Low score = smooth gradients (potential banding areas)
        High score = textured/detailed areas
        
        Returns local variance in smooth regions (0 = perfectly smooth).
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Downscale for speed
        small = cv2.resize(gray, (320, 180))
        
        # Calculate local variance using 8x8 blocks
        h, w = small.shape
        block_size = 8
        local_variances = []
        
        for y in range(0, h - block_size, block_size):
            for x in range(0, w - block_size, block_size):
                block = small[y:y+block_size, x:x+block_size].astype(float)
                local_var = np.var(block)
                local_variances.append(local_var)
        
        if not local_variances:
            return 100.0  # High = not a gradient
        
        # Look at the smoothest 20% of blocks
        sorted_vars = sorted(local_variances)
        smooth_region_count = max(1, len(sorted_vars) // 5)
        smoothest_regions = sorted_vars[:smooth_region_count]
        
        # Return average variance of smoothest regions
        return float(np.mean(smoothest_regions))
    
    def _calculate_motion(self, frame1: np.ndarray, frame2: np.ndarray) -> float:
        """Calculate motion between two frames."""
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        # Downscale for speed
        small1 = cv2.resize(gray1, (320, 180))
        small2 = cv2.resize(gray2, (320, 180))
        diff = cv2.absdiff(small1, small2)
        return float(diff.mean())
    
    def _detect_skin_tones(self, frame: np.ndarray) -> bool:
        """Detect if frame contains skin tones."""
        # Convert to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Skin tone ranges in HSV (covers various skin colors)
        lower_skin1 = np.array([0, 20, 70], dtype=np.uint8)
        upper_skin1 = np.array([20, 255, 255], dtype=np.uint8)
        lower_skin2 = np.array([170, 20, 70], dtype=np.uint8)
        upper_skin2 = np.array([180, 255, 255], dtype=np.uint8)
        
        mask1 = cv2.inRange(hsv, lower_skin1, upper_skin1)
        mask2 = cv2.inRange(hsv, lower_skin2, upper_skin2)
        mask = np.bitwise_or(mask1, mask2)
        
        # If more than 5% of frame is skin-colored
        skin_ratio = mask.sum() / (mask.shape[0] * mask.shape[1] * 255)
        return skin_ratio > 0.05
    
    def _calculate_fingerprint(self, frame: np.ndarray, robust: bool = True) -> str:
        """
        Calculate perceptual hash for frame alignment.
        
        For HDR/Dolby Vision content, we use a more robust approach that's
        less sensitive to color grading differences between sources.
        
        Args:
            frame: Input frame (BGR)
            robust: If True, use HDR-tolerant fingerprinting
            
        Returns:
            Hex string fingerprint
        """
        def bits_to_hex(bits: np.ndarray) -> str:
            # Keep a real perceptual bit-hash so Hamming distance remains meaningful.
            bits = bits.astype(np.uint8).flatten()
            if bits.size == 0:
                return "0" * 16
            value = 0
            for bit in bits:
                value = (value << 1) | int(bit)
            width = max(16, math.ceil(bits.size / 4))
            return f"{value:0{width}x}"[-16:]

        # compare the picture, not the bars (a letterboxed remux against a cropped encode)
        frame = letterbox.strip_black_borders(frame)
        if robust:
            # HDR-tolerant edge hash (64 bits): robust to tone-mapping/color shifts.
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, (64, 36), interpolation=cv2.INTER_AREA)
            gray = cv2.equalizeHist(gray)
            gray = cv2.GaussianBlur(gray, (3, 3), 0)
            edges = cv2.Canny(gray, 40, 120)
            edges_small = cv2.resize(edges, (8, 8), interpolation=cv2.INTER_AREA)
            threshold = np.median(edges_small)
            bits = edges_small > threshold
            if not np.any(bits):
                # Degenerate flat frame: fall back to luminance structure bits.
                lum_small = cv2.resize(gray, (8, 8), interpolation=cv2.INTER_AREA)
                bits = lum_small > np.median(lum_small)
            return bits_to_hex(bits)

        # dHash style 64-bit fingerprint for SDR-style exactness.
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
        diff = small[:, 1:] > small[:, :-1]
        return bits_to_hex(diff)
    
    def _categorize_frame(
        self,
        brightness: float,
        motion: float,
        detail: float,
        has_skin: bool,
        gradient_score: float = 0.0
    ) -> FrameCategory:
        """Categorize frame based on characteristics."""
        if has_skin and 80 < brightness < 180:
            return FrameCategory.SKIN_TONE
        elif brightness < self.config.very_dark_threshold:
            return FrameCategory.VERY_DARK  # Critical for HDR shadow testing
        elif brightness < self.config.dark_threshold:
            return FrameCategory.DARK
        elif brightness > self.config.very_bright_threshold:
            return FrameCategory.VERY_BRIGHT  # Critical for HDR highlight testing
        elif brightness > self.config.bright_threshold:
            return FrameCategory.BRIGHT
        elif motion > self.config.high_motion_threshold:
            return FrameCategory.HIGH_MOTION
        elif gradient_score > 0 and gradient_score < self.config.gradient_variance_threshold:
            return FrameCategory.GRADIENT  # Smooth area - banding risk
        elif detail > self.config.high_detail_threshold:
            return FrameCategory.HIGH_DETAIL
        elif detail < 0.02:
            return FrameCategory.GRADIENT
        else:
            return FrameCategory.MIDTONE
    
    def _select_diverse_samples(
        self,
        candidates: List[SampledFrame],
        num_samples: Optional[int] = None
    ) -> List[SampledFrame]:
        """
        Select diverse samples from candidates.
        
        Ensures good coverage of different frame types.
        
        Args:
            candidates: All analyzed candidate frames
            num_samples: Override total samples
            
        Returns:
            Selected diverse samples
        """
        if not candidates:
            return []
        
        # Group by category
        by_category: Dict[FrameCategory, List[SampledFrame]] = {}
        for candidate in candidates:
            if candidate.category not in by_category:
                by_category[candidate.category] = []
            by_category[candidate.category].append(candidate)
        
        selected = []
        
        # Define target counts per category (enhanced for HDR analysis)
        target_counts = {
            FrameCategory.VERY_DARK: self.config.very_dark_samples,  # Critical for HDR
            FrameCategory.DARK: self.config.dark_samples,
            FrameCategory.BRIGHT: self.config.bright_samples,
            FrameCategory.VERY_BRIGHT: self.config.very_bright_samples,  # Critical for HDR
            FrameCategory.MIDTONE: self.config.midtone_samples,
            FrameCategory.HIGH_MOTION: self.config.high_motion_samples,
            FrameCategory.HIGH_DETAIL: self.config.high_detail_samples,
            FrameCategory.SKIN_TONE: self.config.skin_tone_samples,
            FrameCategory.GRADIENT: self.config.gradient_samples,  # Critical for banding
        }
        
        # Select from each category
        for category, target_count in target_counts.items():
            category_frames = by_category.get(category, [])
            
            if not category_frames:
                continue
            
            # Sort by timestamp to spread across video
            category_frames.sort(key=lambda f: f.frame_index)
            
            # Select evenly spaced frames from this category
            if len(category_frames) <= target_count:
                selected.extend(category_frames)
            else:
                indices = np.linspace(
                    0, len(category_frames) - 1, 
                    target_count, dtype=int
                )
                for idx in indices:
                    selected.append(category_frames[idx])
        
        # If we need more samples, add from most common category
        if num_samples and len(selected) < num_samples:
            remaining = num_samples - len(selected)
            all_remaining = [c for c in candidates if c not in selected]
            all_remaining.sort(key=lambda f: f.frame_index)
            
            if all_remaining:
                additional_indices = np.linspace(
                    0, len(all_remaining) - 1,
                    min(remaining, len(all_remaining)),
                    dtype=int
                )
                for idx in additional_indices:
                    selected.append(all_remaining[idx])
        
        # Sort by frame index for efficient reading
        selected.sort(key=lambda f: f.frame_index)
        
        # Log distribution
        dist = {}
        for s in selected:
            dist[s.category.value] = dist.get(s.category.value, 0) + 1
        self.logger.info(f"  📈 Sample distribution: {dist}")
        
        return selected
    
    def align_videos(
        self,
        video1_path: Path,
        video2_path: Path
    ) -> VideoAlignment:
        """
        Find alignment between two videos of the same content.
        
        Uses content fingerprinting to find matching frames and
        determine if videos have different offsets.
        
        Args:
            video1_path: Path to first video
            video2_path: Path to second video
            
        Returns:
            VideoAlignment with offset information
        """
        # Alignment *search* disabled (fast/GUI presets): frames are matched by timestamp.
        # That is not evidence of misalignment, so don't report a flat "unknown" 0.5 -
        # that fell below the 0.75 trust threshold and made every N-way pair look
        # unaligned (a 3-2 axis win was rewritten to a tie). Check, for free, whether the
        # two timelines are consistent; only then is timestamp matching trustworthy.
        if not self.config.enable_alignment:
            self.logger.info("🔗 Video alignment search disabled (using time-based matching)")
            consistent, why = self._timelines_consistent(video1_path, video2_path)
            if consistent:
                self.logger.info(f"  ✅ Timelines match ({why}) - time-based matching is reliable")
                return self._get_default_alignment(
                    video1_path, video2_path,
                    confidence=self.DISABLED_ALIGNMENT_MATCHING_TIMELINE_CONFIDENCE,
                    method="alignment_disabled_matching_timelines"
                )
            self.logger.info(f"  ⚠️ Timelines not verified ({why}) - alignment confidence stays low")
            return self._get_default_alignment(
                video1_path, video2_path,
                confidence=0.5,  # Unknown - alignment wasn't attempted and timelines differ
                method="alignment_disabled"
            )
        
        self.logger.info("🔗 Checking video alignment...")
        
        try:
            # FAST CHECK: See if videos are already aligned (same source)
            quick_check = self._quick_alignment_check(video1_path, video2_path)
            
            if quick_check['already_aligned']:
                hash_confidence = quick_check['confidence']
                if hash_confidence >= 0.67:
                    # At least 2/3 frame hashes matched - high confidence
                    self.logger.info(
                        f"  ✅ Videos aligned - {hash_confidence:.0%} frame hashes match"
                    )
                    return self._get_default_alignment(
                        video1_path, video2_path,
                        confidence=hash_confidence,
                        method="frame_hash_match"
                    )
                # Weak agreement: do not assume alignment yet.
                self.logger.info(
                    f"  🔍 Frame counts similar but weak hash agreement "
                    f"({hash_confidence:.0%}) - running full alignment"
                )
            
            # SLOW PATH: Videos differ, need full alignment
            self.logger.info("  🔍 Videos differ, performing full alignment...")
            
            # Get fingerprints from both videos
            fp1 = self._get_alignment_fingerprints(video1_path)
            fp2 = self._get_alignment_fingerprints(video2_path)
            
            if not fp1 or not fp2:
                self.logger.warning("  ⚠️ Could not get fingerprints, using default alignment")
                return self._get_default_alignment(
                    video1_path, video2_path,
                    confidence=0.3,  # Low confidence - couldn't verify
                    method="fingerprint_failed"
                )
            
            # Find best alignment
            alignment = self._find_best_alignment(fp1, fp2)

            # Fallback content-window refinement for weak/uncertain fingerprint results.
            if alignment.confidence < 0.55 or alignment.method in ("assumed_aligned", "fingerprint_failed"):
                refined = self._refine_alignment_with_content_search(video1_path, video2_path, alignment)
                if refined and refined.confidence > alignment.confidence:
                    alignment = refined

            # The fingerprint vote can lock onto a wrong offset, and "no offset" is never one of its candidates.
            alignment = self._verify_against_identity(video1_path, video2_path, alignment)
            # The vote also under-reports a right offset (looping content spreads it over several offsets).
            alignment = self._verify_chosen_offset(video1_path, video2_path, alignment)
            # Ten far-apart frames per file cannot find a start difference exactly: settle it on the pictures themselves.
            alignment = self._settle_offset(video1_path, video2_path, alignment)

            self.logger.info(
                f"  ✅ Alignment: Video1 offset={alignment.video1_offset_frames}, "
                f"Video2 offset={alignment.video2_offset_frames}, "
                f"confidence={alignment.confidence:.2f}"
            )
            
            return alignment
            
        except Exception as e:
            self.logger.warning(f"  ⚠️ Alignment failed: {e}, using default")
            return self._get_default_alignment(
                video1_path, video2_path,
                confidence=0.3,  # Low confidence - alignment error
                method="alignment_exception"
            )
    
    # Two copies of one film at slightly different speeds (24.000 vs 23.976 fps, 25 fps PAL) hold the SAME frames, so
    # frame N of one is frame N of the other. Mapping by TIME instead drifts by (fps ratio - 1) x film length: 11.8 s
    # (284 frames) over a 3.3 h film, i.e. a different shot at the end, and every full-reference measurement compared
    # different pictures.
    SAME_FRAMES_COUNT_TOLERANCE = 0.005
    SAME_FRAMES_FPS_DIFFERENCE = (1e-4, 0.10)     # relative: ignore equal rates, and rates too far apart to be a speed change

    @classmethod
    def frames_correspond_by_index(cls, total1: int, total2: int, fps1: float, fps2: float) -> bool:
        """True when the two files hold (nearly) the same number of frames at slightly different frame rates."""
        if total1 <= 0 or total2 <= 0 or fps1 <= 0 or fps2 <= 0:
            return False
        rel = abs(fps1 - fps2) / max(fps1, fps2)
        lo, hi = cls.SAME_FRAMES_FPS_DIFFERENCE
        if not (lo < rel < hi):
            return False
        return abs(total1 - total2) <= max(5, int(cls.SAME_FRAMES_COUNT_TOLERANCE * max(total1, total2)))

    IDENTITY_PROBES = 8                  # spread positions compared
    IDENTITY_STRONG_MATCH = 0.90         # signature correlation of frames that show the same picture
    IDENTITY_TIE_MARGIN = 0.02           # identity is preferred unless the found offset matches this much better
    IDENTITY_CLEAR_WIN = 0.15            # ... and wins outright when it matches this much better

    def _verify_against_identity(self, video1_path: Path, video2_path: Path,
                                 alignment: VideoAlignment) -> VideoAlignment:
        """Check the found alignment against "the files are frame-for-frame the same" and keep the better one.

        Found on real files: BYNDR and SUPPLY (two web releases of one film, both frame-for-frame equal to a third
        release at offset 0) were aligned at +261 frames by the fingerprint vote, so every compared frame pair
        showed different shots and the verdict compared noise. The two timelines are compared directly at a handful
        of spread positions; when no offset matches as well as none does (or clearly better), no offset is used.
        """
        try:
            with suppress_stderr():
                cap1 = self._open(video1_path)
                cap2 = self._open(video2_path)
            if not cap1.isOpened() or not cap2.isOpened():
                cap1.release()
                cap2.release()
                return alignment
            try:
                total1 = int(cap1.get(cv2.CAP_PROP_FRAME_COUNT))
                total2 = int(cap2.get(cv2.CAP_PROP_FRAME_COUNT))
                fps1 = cap1.get(cv2.CAP_PROP_FPS) or 24.0
                fps2 = cap2.get(cv2.CAP_PROP_FPS) or 24.0
                if total1 <= 0 or total2 <= 0 or (abs(fps1 - fps2) / max(fps1, fps2) > 0.005
                                                  and not self.frames_correspond_by_index(total1, total2, fps1, fps2)):
                    return alignment                      # different frame rates: not a frame-for-frame question
                common = min(total1 / fps1, total2 / fps2)
                if common < 20:
                    return alignment
                times = [common * f for f in np.linspace(0.2, 0.8, int(self.IDENTITY_PROBES))]
                corresponds = self.frames_correspond_by_index(total1, total2, fps1, fps2)
                if alignment.timewarp_anchors:
                    # the search's own mapping (time-warp anchors) is what the comparison would use
                    found = [self._map_video1_time_to_video2(t, alignment, fps1, fps2) for t in times]
                elif corresponds:
                    shift = alignment.video2_offset_frames - alignment.video1_offset_frames
                    found = [(t * fps1 + shift) / fps2 for t in times]
                    if shift == 0:
                        return alignment
                else:
                    found = [self._map_video1_time_to_video2(t, alignment, fps1, fps2) for t in times]
                    if all(abs(f - t) < 0.05 for f, t in zip(found, times)):
                        return alignment                  # already "no offset"
                # 'no offset': frame N <-> frame N when both files hold the same frames (any speed), else same time
                ident = [t * fps1 / fps2 for t in times] if corresponds else list(times)
                sims_found, sims_identity = [], []
                for t, tf, ti in zip(times, found, ident):
                    s1 = self._read_signature_at_time(cap1, t, fps1, total1)
                    if s1 is None:
                        continue
                    sf = self._read_signature_at_time(cap2, max(0.0, tf), fps2, total2)
                    si = self._read_signature_at_time(cap2, ti, fps2, total2)
                    if sf is not None and si is not None:
                        sims_found.append(self._signature_similarity(s1, sf))
                        sims_identity.append(self._signature_similarity(s1, si))
                        self.logger.debug(f"alignment probe t1={t:.1f}s -> found t2={tf:.1f}s sim {sims_found[-1]:.2f} | "
                                          f"identity t2={ti:.1f}s sim {sims_identity[-1]:.2f}")
                if len(sims_identity) < 4:
                    return alignment
                # median, not mean: a probe that lands on a shot boundary (two releases differing by a frame or two
                # there) scores about -0.3 for the right mapping and used to outvote seven perfect matches
                m_found, m_identity = float(np.median(sims_found)), float(np.median(sims_identity))
            finally:
                cap1.release()
                cap2.release()
        except Exception as exc:
            self.logger.debug(f"alignment verification failed: {exc}")
            return alignment

        identity_wins = (m_identity >= self.IDENTITY_STRONG_MATCH and m_identity >= m_found - self.IDENTITY_TIE_MARGIN) \
            or m_identity > m_found + self.IDENTITY_CLEAR_WIN
        self.logger.info(f"  Alignment check: found offset matches the picture at {m_found:.2f}, no offset at {m_identity:.2f} "
                         f"({len(sims_identity)} probes)")
        if not identity_wins:
            return alignment
        self.logger.info(
            f"  🔧 Alignment corrected: the fingerprint search chose video 2 offset "
            f"{alignment.video2_offset_frames - alignment.video1_offset_frames:+d} frames "
            f"(frame similarity {m_found:.2f}), but the files match frame for frame with no offset "
            f"(similarity {m_identity:.2f})")
        fixed = self._get_default_alignment(video1_path, video2_path,
                                            confidence=float(min(0.95, max(m_identity, alignment.confidence))),
                                            method="identity_verified")
        return fixed

    CHOSEN_SHIFT_S = 2.0                 # the chosen offset is compared with the same places this much earlier and later
    CHOSEN_CONTRAST = 0.15               # ... and one of them must match this much worse: proof that the picture moves
    CHOSEN_MAX_CONFIDENCE = 0.95
    NEARBY_FRAMES = 13                   # frames read either side of each probe; the outermost one is never chosen
    NEARBY_TOLERANCE = 1                 # frames a probe may be off the common offset
    NEARBY_SAME = 0.005                  # matches this close are the same match (a slow shot looks alike for a few frames)
    NEARBY_MIN_PROBES = 7                # of IDENTITY_PROBES
    CORRECT_BELOW_CONFIDENCE = 0.75      # an offset with this much trust is never moved

    def _verify_chosen_offset(self, video1_path: Path, video2_path: Path,
                              alignment: VideoAlignment) -> VideoAlignment:
        """Check the chosen offset frame by frame around the spread probe positions; raise its trust, or correct it.

        Trust goes up only when the chosen offset is the best one nearby (within one frame) and nearly every probe
        matches there on its own. When nearly every probe agrees on another nearby offset, an offset with low trust is
        replaced by it (method "fingerprint_corrected"); one with enough trust stays as it is. A still, black or
        unrelated pair changes nothing: the match must also be better than 2 seconds earlier and later, and clearly
        worse at one of those.
        """
        if (alignment.method != "fingerprint_matching" or alignment.timewarp_anchors
                or alignment.confidence >= self.CHOSEN_MAX_CONFIDENCE):
            return alignment
        near = self.NEARBY_FRAMES
        shifts = np.arange(-near, near + 1)
        curves, earlier, later = [], [], []                 # per probe: the match at every nearby shift, and 2 s away
        try:
            with suppress_stderr():
                cap1 = self._open(video1_path)
                cap2 = self._open(video2_path)
            try:
                if not cap1.isOpened() or not cap2.isOpened():
                    return alignment
                total1 = int(cap1.get(cv2.CAP_PROP_FRAME_COUNT))
                total2 = int(cap2.get(cv2.CAP_PROP_FRAME_COUNT))
                fps1 = cap1.get(cv2.CAP_PROP_FPS) or 24.0
                fps2 = cap2.get(cv2.CAP_PROP_FPS) or 24.0
                if total1 <= 0 or total2 <= 0 or abs(fps1 - fps2) / max(fps1, fps2) > 0.005:
                    return alignment
                start1, start2 = alignment.video1_offset_frames / fps1, alignment.video2_offset_frames / fps2
                common = min(total1 / fps1 - start1, total2 / fps2 - start2) - self.CHOSEN_SHIFT_S - 0.5
                if common < 20:
                    return alignment
                by_index = self.frames_correspond_by_index(total1, total2, fps1, fps2)
                away = int(round(self.CHOSEN_SHIFT_S * fps2))
                for t in (common * f for f in np.linspace(0.2, 0.8, int(self.IDENTITY_PROBES))):
                    if self.cancelled():
                        return alignment                    # the caller stops the comparison at its next step
                    frame1 = int(round((start1 + t) * fps1))
                    # the frame of video 2 that the comparison itself would pair with it
                    frame2 = (frame1 - alignment.video1_offset_frames + alignment.video2_offset_frames if by_index else
                              int(round(self._map_video1_time_to_video2(frame1 / fps1, alignment, fps1, fps2) * fps2)))
                    s1 = self._read_signatures(cap1, frame1, 1, total1)
                    around = self._read_signatures(cap2, frame2 - near, len(shifts), total2)
                    before = self._read_signatures(cap2, frame2 - away, 1, total2)
                    after = self._read_signatures(cap2, frame2 + away, 1, total2)
                    if s1 and around and before and after:
                        curves.append([self._signature_similarity(s1[0], s) for s in around])
                        earlier.append(self._signature_similarity(s1[0], before[0]))
                        later.append(self._signature_similarity(s1[0], after[0]))
            finally:
                cap1.release()
                cap2.release()
        except Exception as exc:
            self.logger.debug(f"alignment check of the chosen offset failed: {exc}")
            return alignment
        if len(curves) < self.NEARBY_MIN_PROBES:
            return alignment

        sims = np.array(curves)
        tops = sims.max(axis=1)
        middle = np.median(sims, axis=0)
        best = min(np.flatnonzero(middle >= middle.max() - 1e-9), key=lambda i: abs(shifts[i]))
        best_shift = int(shifts[best])
        away_from = lambda match: (max(np.median(earlier), np.median(later)) < match                      # noqa: E731
                                   and min(np.median(earlier), np.median(later)) <= match - self.CHOSEN_CONTRAST)

        def agreeing(shift: int) -> int:
            """Probes that match at ``shift`` on their own, and nowhere nearby clearly better (within one frame)."""
            at = near + shift
            here = sims[:, at - self.NEARBY_TOLERANCE:at + self.NEARBY_TOLERANCE + 1].max(axis=1)
            # a probe that matches best at the outermost frame has its real place outside what was read: it proves nothing
            inside = np.maximum(sims[:, 0], sims[:, -1]) < tops
            return int(np.sum(inside & (here >= tops - self.NEARBY_SAME) & (sims[:, at] >= self.IDENTITY_STRONG_MATCH)))

        chosen = float(middle[near])
        self.logger.info(f"  Alignment check: the chosen offset matches the picture at {chosen:.2f}, the best offset nearby is "
                         f"{best_shift:+d} frames away at {float(middle[best]):.2f} ({len(curves)} probes)")
        if (abs(best_shift) <= self.NEARBY_TOLERANCE and agreeing(0) >= self.NEARBY_MIN_PROBES
                and chosen > alignment.confidence and away_from(chosen)):
            self._move_offset(alignment, best_shift)         # the frame that matches best, not the one next to it
            alignment.confidence = float(min(self.CHOSEN_MAX_CONFIDENCE, float(middle[best])))
            alignment.method = "fingerprint_verified"
        elif (alignment.confidence < self.CORRECT_BELOW_CONFIDENCE and self.NEARBY_TOLERANCE < abs(best_shift) < near
                and middle[best] > chosen + self.NEARBY_SAME and agreeing(best_shift) >= self.NEARBY_MIN_PROBES
                and away_from(float(middle[best]))):
            shift = self._move_offset(alignment, best_shift)
            self.logger.info(f"  🔧 Alignment corrected by {best_shift:+d} frames: video 2 offset is now {shift:+d} frames")
            alignment.confidence = float(min(self.CHOSEN_MAX_CONFIDENCE, middle[best]))
            alignment.method = "fingerprint_corrected"
        return alignment

    @staticmethod
    def _frame_step(fps1: float, fps2: float) -> float:
        """Frames of video 2 per frame of video 1: 1.0 unless the frame rates really differ (24 against 25)."""
        return fps2 / fps1 if abs(fps1 - fps2) / max(fps1, fps2) > 0.005 else 1.0

    @staticmethod
    def _set_shift(alignment: VideoAlignment, shift: int, rate: float = 1.0) -> None:
        """Write a start difference in frames of video 2; the part cut off video 1 is counted in its own frames."""
        alignment.video1_offset_frames, alignment.video2_offset_frames = max(0, int(round(-shift / rate))), max(0, shift)

    @staticmethod
    def _move_offset(alignment: VideoAlignment, by: int, rate: float = 1.0) -> int:
        """Move the start difference by a few frames; returns the new one (video 2 minus video 1)."""
        shift = int(round(alignment.video2_offset_frames - alignment.video1_offset_frames * rate)) + by
        if by:
            SmartSampler._set_shift(alignment, shift, rate)
        return shift

    SETTLED_METHODS = ("fingerprint_verified", "fingerprint_corrected")
    NO_SHARED_PICTURE = "no_shared_picture"
    SEARCH_WINDOW_S = 180.0              # part of video 1 whose key pictures are looked for in video 2
    SEARCH_DENSE_S = 60.0                # and, when that finds nothing, a shorter part with two pictures a second
    SEARCH_MAX_OFFSET_S = 300.0          # largest start difference looked for (more when the lengths differ by more)
    SEARCH_LIMIT_S = 900.0
    SEARCH_CANDIDATES = 4                # start differences with the most votes that are checked on single frames
    SEARCH_NEAR_S = 2.5                  # a vote is this close to the exact place
    PARTLY_MIN_PROBES = 4                # of IDENTITY_PROBES: the files agree in part of the film only
    PARTLY_CONFIDENCE = 0.70             # below the 0.75 trust limit, so the result is given as a hint
    LIKELY_CONFIDENCE = 0.60             # the pictures look alike at one start difference only, but never the same (zoomed)
    UNRELATED_BELOW = 0.60               # no place matches better than this: not the same pictures
    SEEN_IN_BOTH = 0.20                  # this share of key pictures found anywhere in the other file: not another film
    WHOLE_PICTURES = ((1.0, 1.0), (1.0, 1.0))   # per file: the middle part (width, height) of the picture that is looked at

    def _settle_offset(self, video1_path: Path, video2_path: Path, alignment: VideoAlignment) -> VideoAlignment:
        """Find the exact start difference of two files, or say that they share no picture.

        The offset found so far is checked frame by frame at spread places. When it does not hold, the key pictures of a
        part of video 1 are looked for in video 2, the start differences with the most votes are checked in the same
        way, and the one that holds nearly everywhere is used ("frame_search"). When one holds in part of the film only,
        trust stays under the limit. When none matches at all, trust is 0 ("no_shared_picture").
        """
        if alignment.method in self.SETTLED_METHODS:
            return alignment
        with suppress_stderr():
            cap1, cap2 = self._open(video1_path), self._open(video2_path)
        try:
            if not cap1.isOpened() or not cap2.isOpened():
                return alignment
            total1, total2 = (int(c.get(cv2.CAP_PROP_FRAME_COUNT)) for c in (cap1, cap2))
            fps1, fps2 = (c.get(cv2.CAP_PROP_FPS) or 24.0 for c in (cap1, cap2))
            if total1 <= 0 or total2 <= 0 or min(total1 / fps1, total2 / fps2) < 20:
                return alignment
            caps = (cap1, cap2, total1, total2, fps1, fps2)
            rate = self._frame_step(fps1, fps2)
            if rate != 1.0 and self.frames_correspond_by_index(total1, total2, fps1, fps2):
                return alignment                            # the same frames played faster (25 fps PAL): paired by number
            now = int(round((alignment.video2_offset_frames / fps2 - alignment.video1_offset_frames / fps1) * fps2))
            first = self._check_places(caps, now, self.NEARBY_FRAMES, self.IDENTITY_PROBES)
            if first is None:
                return alignment
            beside = first["shift"] - now if first["agree"] >= self.NEARBY_MIN_PROBES and first["match"] > first["here"] else 0
            if first["exact"] and abs(first["shift"] - now) <= self.NEARBY_TOLERANCE and not alignment.timewarp_anchors:
                self._move_offset(alignment, beside, rate)  # right already, or one frame beside the exact place
                if rate != 1.0:                             # no earlier check looks at files with different frame rates
                    alignment.confidence = float(min(self.CHOSEN_MAX_CONFIDENCE, max(alignment.confidence, first["match"])))
                return alignment
            tried = [first]
            if not first["exact"]:
                self.logger.info("  🔍 The start difference does not hold on single frames: searching the pictures...")
                self._pictures_read: Dict[Tuple, Tuple[np.ndarray, np.ndarray]] = {}
                self._seen_in_both = 0.0
                tried += self._search_places(video1_path, video2_path, caps, self.WHOLE_PICTURES)
            best = max(tried, key=lambda c: (c["exact"], c["agree"], c["match"]))
            if self.cancelled():
                return alignment
            if best["agree"] < self.PARTLY_MIN_PROBES and first["fits"] < self.NEARBY_MIN_PROBES:
                for keep in self._shared_parts(caps):       # one file may show more of the picture than the other
                    cut = self._check_places(caps, now, self.NEARBY_FRAMES, self.IDENTITY_PROBES, keep)
                    cut = [cut] if cut and cut["exact"] else self._search_places(video1_path, video2_path, caps, keep)
                    tried += [dict(c, exact=False) for c in cut]        # the right place, but never full trust
                best = max(tried, key=lambda c: (c["exact"], c["agree"], c["match"]))
            self.logger.info(f"  Alignment check: best start difference {best['shift']:+d} frames, {best['agree']} of "
                             f"{best['places']} places agree, match {best['match']:.2f}")
            shift = best["shift"]
            if best["exact"]:
                alignment = VideoAlignment(confidence=float(min(self.CHOSEN_MAX_CONFIDENCE, best["match"])), method="frame_search")
            elif first["fits"] >= self.NEARBY_MIN_PROBES:
                if abs(beside) <= self.NEARBY_TOLERANCE and not alignment.timewarp_anchors:
                    self._move_offset(alignment, beside, rate)
                return alignment                            # matches everywhere, but the picture hardly moves: same trust
            elif best["agree"] < self.PARTLY_MIN_PROBES and best["match"] >= max(0.70, first["match"] + 0.20):
                alignment = VideoAlignment(confidence=self.LIKELY_CONFIDENCE, method="frame_search_partly")
            elif max(c["match"] for c in tried) < self.UNRELATED_BELOW and best["agree"] < self.PARTLY_MIN_PROBES:
                if rate != 1.0 and self._seen_in_both >= self.SEEN_IN_BOTH:
                    # the same film at another speed and with another length: no start difference holds, but it is no other film
                    alignment.confidence = min(alignment.confidence, self.LIKELY_CONFIDENCE)
                    return alignment
                self.logger.warning("  ⚠️ No place was found where the two files show the same picture")
                return self._get_default_alignment(video1_path, video2_path, confidence=0.0, method=self.NO_SHARED_PICTURE)
            elif best["agree"] >= self.PARTLY_MIN_PROBES and abs(shift - now) > self.NEARBY_TOLERANCE:
                alignment = VideoAlignment(confidence=self.PARTLY_CONFIDENCE, method="frame_search_partly")
            else:
                alignment.confidence = min(alignment.confidence, self.PARTLY_CONFIDENCE)
                return alignment
            self._set_shift(alignment, shift, rate)
            return alignment
        except Exception as exc:
            self.logger.debug(f"search for the start difference failed: {exc}")
            return alignment
        finally:
            cap1.release()
            cap2.release()

    def _search_places(self, video1_path: Path, video2_path: Path, caps: Tuple, keep: Tuple) -> List[Dict[str, Any]]:
        """The likely start differences, each checked on single frames; stops at the first that holds nearly everywhere."""
        checked: Dict[int, Dict[str, Any]] = {}
        for dense in (False, True):
            for shift in self._search_shifts(video1_path, video2_path, caps, keep, dense):
                rough = self._check_places(caps, shift, int(round(self.SEARCH_NEAR_S * caps[5])), 3, keep)
                if not rough or rough["shift"] in checked:
                    continue
                found = self._check_places(caps, rough["shift"], self.NEARBY_FRAMES, self.IDENTITY_PROBES, keep)
                if found:
                    checked[rough["shift"]] = found
                    if found["exact"]:
                        return list(checked.values())
            if self.cancelled() or any(c["agree"] >= self.PARTLY_MIN_PROBES for c in checked.values()):
                break
        return list(checked.values())

    def _shared_parts(self, caps: Tuple) -> List[Tuple]:
        """For files with another picture shape: the parts both could show (sides cut off, or top and bottom)."""
        shapes = []
        for cap, total in ((caps[0], caps[2]), (caps[1], caps[3])):
            found = []
            for f in np.linspace(0.2, 0.8, 7):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * f))
                ok, frame = cap.read()
                if ok and frame is not None and float(frame.std()) >= 4.0:
                    area = getattr(cap, "area", None)
                    high, wide = (letterbox.crop_to_rect(frame, area) if area else letterbox.strip_black_borders(frame)).shape[:2]
                    found.append(wide / high)
            if not found:
                return []
            shapes.append(float(np.median(found)))
        ratio = min(shapes) / max(shapes)
        if ratio > 0.97:
            return []
        wider = 0 if shapes[0] > shapes[1] else 1
        parts = []
        for which, part in ((wider, (ratio, 1.0)), (1 - wider, (1.0, ratio))):
            parts.append(tuple(part if i == which else (1.0, 1.0) for i in (0, 1)))
        return parts

    def _check_places(self, caps: Tuple, shift: int, near: int, places: int,
                      keep: Tuple = WHOLE_PICTURES) -> Optional[Dict[str, Any]]:
        """How well "frame N of video 1 is frame N + shift of video 2" holds at spread places, ``near`` frames either side.
        With different frame rates, frame N of video 1 is first taken to the frame of video 2 at the same time.

        ``shift`` of the answer is the best common one; ``agree`` counts the places that match there on their own and
        nowhere nearby better; ``fits`` those that match at the asked shift; ``exact`` needs nearly all places and proof
        that the picture moves. None when too few places could be read.
        """
        cap1, cap2, total1, total2, fps1, fps2 = caps
        rate = self._frame_step(fps1, fps2)
        away = int(round(self.CHOSEN_SHIFT_S * fps2))
        low = max(0, int(np.ceil((max(near, away) - shift) / rate)))
        high = min(total1, int((total2 - shift - max(near, away)) / rate)) - 1
        if high - low < 10 * fps1:
            return None
        curves, earlier, later = [], [], []
        for f in np.linspace(0.1, 0.9, places):
            if self.cancelled():
                return None
            n, one = self._moving_frame(cap1, int(low + f * (high - low)), high, fps1, keep[0])
            if one is None:
                continue
            there = int(round(n * rate)) + shift
            around = self._read_signatures(cap2, there - near, 2 * near + 1, total2, keep[1])
            before = self._read_signatures(cap2, there - away, 1, total2, keep[1])
            after = self._read_signatures(cap2, there + away, 1, total2, keep[1])
            if around and before and after:
                curves.append([self._signature_similarity(one, s) for s in around])
                earlier.append(self._signature_similarity(one, before[0]))
                later.append(self._signature_similarity(one, after[0]))
        if len(curves) < places - 1:
            return None
        sims = np.array(curves)
        tops = sims.max(axis=1)
        inside = np.maximum(sims[:, 0], sims[:, -1]) < tops
        good = (sims >= tops[:, None] - self.NEARBY_SAME) & (sims >= self.IDENTITY_STRONG_MATCH) & inside[:, None]
        votes, middle = good.sum(axis=0), np.median(sims, axis=0)
        at = max(range(sims.shape[1]), key=lambda i: (votes[i], middle[i]))
        tolerance = slice(max(0, at - self.NEARBY_TOLERANCE), at + self.NEARBY_TOLERANCE + 1)
        agree, match = int(good[:, tolerance].any(axis=1).sum()), float(middle[at])
        moves = min(np.median(earlier), np.median(later)) <= match - self.CHOSEN_CONTRAST
        return {"shift": shift + at - near, "agree": agree, "places": len(curves), "match": match, "here": float(middle[near]),
                "fits": int((sims[:, near] >= self.IDENTITY_STRONG_MATCH).sum()),
                "exact": bool(moves and agree >= len(curves) - 1 and places >= self.IDENTITY_PROBES)}

    def _moving_frame(self, cap: cv2.VideoCapture, n: int, last: int, fps: float,
                      keep: Tuple[float, float]) -> Tuple[int, Optional[np.ndarray]]:
        """The first frame from ``n`` on (2.5 s steps) that is not black or still: only such a frame proves a place."""
        for at in range(n, min(last, n + int(10 * fps)) + 1, int(2.5 * fps)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, at)
            ok, frame = cap.read()
            if not ok or frame is None or float(frame.std()) < 4.0:
                continue
            area = getattr(cap, "area", None)
            one = self._frame_signature(frame, keep, area)
            for _ in range(self.NEARBY_FRAMES):
                ok, frame = cap.read()
            if ok and frame is not None and self._signature_similarity(one, self._frame_signature(frame, keep, area)) < 0.985:
                return at, one
        return n, None

    def _search_shifts(self, video1_path: Path, video2_path: Path, caps: Tuple, keep: Tuple, dense: bool) -> List[int]:
        """Likely start differences in frames, best first: where the key pictures of a part of video 1 are in video 2."""
        _, _, total1, total2, fps1, fps2 = caps
        long1, long2 = total1 / fps1, total2 / fps2
        reach = min(self.SEARCH_LIMIT_S, max(self.SEARCH_MAX_OFFSET_S, abs(long1 - long2) + 60.0))
        start = max(0.0, min(long1, long2) * 0.45 - self.SEARCH_WINDOW_S / 2)
        length = self.SEARCH_DENSE_S if dense else self.SEARCH_WINDOW_S
        times1, found1 = self._key_pictures(video1_path, start, min(length, long1 - start), keep[0], dense)
        begin = max(0.0, start - reach)
        times2, found2 = self._key_pictures(video2_path, begin, min(long2, start + self.SEARCH_WINDOW_S + reach) - begin, keep[1])
        if len(times1) < 3 or len(times2) < 3:
            return []
        same = np.max(found1 @ found2.transpose(0, 2, 1), axis=0)          # the better of the two views
        self._seen_in_both = max(self._seen_in_both, float((same.max(axis=1) >= self.IDENTITY_STRONG_MATCH).mean()))
        votes: Dict[int, float] = {}
        for i, row in enumerate(same):
            hits = np.flatnonzero(row >= max(self.UNRELATED_BELOW, row.max() - 0.05))
            for j in hits:                                  # a picture seen in many places says little about each
                second = int(round(times2[j] - times1[i]))
                votes[second] = votes.get(second, 0.0) + float(row[j]) / len(hits)
        wide = {s: sum(votes.get(s + d, 0.0) for d in (-2, -1, 0, 1, 2)) for s in votes}
        picked: List[int] = []
        for second in sorted(wide, key=lambda s: (-wide[s], -votes[s], abs(s))):
            if all(abs(second - p) > 2 for p in picked):
                picked.append(second)
            if len(picked) == self.SEARCH_CANDIDATES:
                break
        return [int(round(s * fps2)) for s in picked]

    def _key_pictures(self, path: Path, start: float, length: float, keep: Tuple[float, float],
                      dense: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """Times (seconds) and normalised signatures of the key pictures in a part of a file; decodes nothing else.

        ``dense`` reads two pictures a second instead: for files whose key pictures are far apart."""
        asked = (str(path), start, length, keep, dense)
        if asked in self._pictures_read:
            return self._pictures_read[asked]
        ffmpeg = find_ffmpeg(prefer_cuda=False, prefer_libvmaf=False)
        empty = np.zeros(0), np.zeros((2, 0, 96 * 54))
        if not ffmpeg or length <= 0:
            return empty
        wide, high = 320, 180
        done = run_bounded(
            [ffmpeg, "-hide_banner", "-nostdin", *([] if dense else ["-skip_frame", "nokey"]), "-ss", f"{start:.3f}", "-t", f"{length:.3f}", "-i", str(path),
             "-map", "0:v:0", "-an", "-sn", "-vf", f"{'fps=2,' if dense else ''}scale={wide}:{high}:flags=area,format=bgr24,showinfo", "-fps_mode", "passthrough",
             "-f", "rawvideo", "-"],
            capture_output=True, timeout=300, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        times = [start + float(t) for t in re.findall(rb"pts_time:\s*(-?[\d.]+)", done.stderr)]
        size = wide * high * 3
        kept, found = [], []
        for t, at in zip(times, range(0, len(done.stdout) - size + 1, size)):
            frame = np.frombuffer(done.stdout, np.uint8, size, at).reshape(high, wide, 3)
            if float(frame.std()) < 4.0:
                continue                                    # black or empty: it looks like every other empty picture
            views = self._frame_signature(frame, keep, self.picture_areas.get(str(path))).reshape(2, -1)
            views = views - views.mean(axis=1, keepdims=True)
            kept.append(t)
            found.append(views / np.maximum(1e-6, np.linalg.norm(views, axis=1, keepdims=True)))
        self._pictures_read[asked] = (np.array(kept), np.stack(found, axis=1)) if kept else empty
        return self._pictures_read[asked]

    @staticmethod
    def _read_signatures(cap: cv2.VideoCapture, first: int, count: int, total_frames: int,
                         keep: Tuple[float, float] = (1.0, 1.0)) -> List[np.ndarray]:
        """Signatures of ``count`` frames in a row (one seek), or [] when any of them cannot be read."""
        if first < 0 or first + count > total_frames:
            return []
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        found = []
        for _ in range(count):
            ok, frame = cap.read()
            if not ok or frame is None:
                return []
            found.append(SmartSampler._frame_signature(frame, keep, getattr(cap, "area", None)))
        return found

    # Confidence reported when the alignment search is disabled but both files have the
    # same frame count and frame rate. Deliberately above the 0.75 trust threshold used
    # by the comparators, and below what a verified content match would give.
    DISABLED_ALIGNMENT_MATCHING_TIMELINE_CONFIDENCE = 0.85

    def _timelines_consistent(self, video1_path: Path, video2_path: Path) -> Tuple[bool, str]:
        """Metadata-only check: same frame rate and (nearly) the same frame count.

        No frames are decoded, so this costs milliseconds. Frame counts of containers like
        MKV are estimates, so allow a small absolute and relative tolerance.
        """
        with suppress_stderr():
            cap1 = self._open(video1_path)
            cap2 = self._open(video2_path)
        try:
            if not cap1.isOpened() or not cap2.isOpened():
                return False, "could not open both videos"
            n1 = int(cap1.get(cv2.CAP_PROP_FRAME_COUNT))
            n2 = int(cap2.get(cv2.CAP_PROP_FRAME_COUNT))
            f1 = float(cap1.get(cv2.CAP_PROP_FPS) or 0.0)
            f2 = float(cap2.get(cv2.CAP_PROP_FPS) or 0.0)
        finally:
            cap1.release()
            cap2.release()
        if n1 <= 0 or n2 <= 0 or f1 <= 0 or f2 <= 0:
            return False, "frame count or fps unavailable"
        if abs(f1 - f2) / max(f1, f2) > 0.005:
            return False, f"frame rates differ ({f1:.3f} vs {f2:.3f} fps)"
        tolerance = max(5, int(0.001 * max(n1, n2)))
        if abs(n1 - n2) > tolerance:
            return False, f"frame counts differ ({n1} vs {n2})"
        return True, f"{n1} vs {n2} frames at {f1:.3f} fps"

    def _quick_alignment_check(
        self,
        video1_path: Path,
        video2_path: Path
    ) -> Dict[str, Any]:
        """
        Quick check if videos are already aligned (same source).
        
        Checks:
        1. Frame counts match exactly
        2. First frame matches (same intro)
        3. Middle frame matches (same content)
        4. Last frame matches (same outro)
        
        Returns:
            Dict with 'already_aligned' (bool) and 'confidence' (float)
        """
        with suppress_stderr():
            cap1 = cv2.VideoCapture(str(video1_path))
            cap2 = cv2.VideoCapture(str(video2_path))
        
        if not cap1.isOpened() or not cap2.isOpened():
            cap1.release()
            cap2.release()
            return {'already_aligned': False, 'confidence': 0.0}
        
        try:
            # Check frame counts
            count1 = int(cap1.get(cv2.CAP_PROP_FRAME_COUNT))
            count2 = int(cap2.get(cv2.CAP_PROP_FRAME_COUNT))
            
            # If frame counts differ by more than 5 frames, not aligned
            if abs(count1 - count2) > 5:
                self.logger.info(
                    f"  📊 Frame counts differ: {count1} vs {count2} - need alignment"
                )
                return {'already_aligned': False, 'confidence': 0.0}
            
            # Sample 3 positions: start, middle, end (skip first 30s and last 30s)
            # Positions come from the SHORTER video and the LOWER frame rate so that the
            # check is identical whichever file is passed first.
            fps1 = min(cap1.get(cv2.CAP_PROP_FPS) or 24.0, cap2.get(cv2.CAP_PROP_FPS) or 24.0)
            count_ref = min(count1, count2)
            skip_start = int(30 * fps1)  # Skip first 30 seconds
            skip_end = int(30 * fps1)    # Skip last 30 seconds

            if count_ref > skip_start + skip_end + 2:
                positions = [
                    skip_start,                         # After initial logos
                    count_ref // 2,                     # Middle
                    max(skip_start, count_ref - skip_end)  # Before credits
                ]
            else:
                # Clip too short for 30 s margins (the old positions fell past the end of
                # the clip, so nothing could ever match): use fractions of the clip.
                last = max(0, count_ref - 1)
                positions = [int(0.1 * last), int(0.5 * last), int(0.9 * last)]
            
            matches = 0
            for pos in positions:
                # Read from video 1
                cap1.set(cv2.CAP_PROP_POS_FRAMES, pos)
                ret1, frame1 = cap1.read()
                
                # Read from video 2
                cap2.set(cv2.CAP_PROP_POS_FRAMES, pos)
                ret2, frame2 = cap2.read()
                
                if ret1 and ret2 and frame1 is not None and frame2 is not None:
                    if min(float(frame1.std()), float(frame2.std())) < 4.0:
                        continue                            # black or empty: every film looks like this, it proves nothing
                    # Compare fingerprints
                    fp1 = self._calculate_fingerprint(frame1)
                    fp2 = self._calculate_fingerprint(frame2)
                    
                    # For HDR vs SDR comparison, fingerprints may differ
                    # but if frame counts match exactly, assume aligned
                    if fp1 == fp2:
                        matches += 1
            
            # If frame counts match exactly, be lenient on fingerprint matching
            # but be EXPLICIT about what we found
            if abs(count1 - count2) == 0:
                # Same frame count = likely same source
                if matches >= 2:
                    # Most hashes match - high confidence
                    confidence = matches / len(positions)
                    already_aligned = True
                elif matches == 1:
                    # Only one hash matched - moderate confidence (HDR vs SDR could explain mismatch)
                    confidence = 0.5
                    already_aligned = True
                else:
                    # No hashes match but frame counts identical - assume aligned but low confidence
                    # This happens with HDR vs SDR encodes of same source
                    confidence = 0.4  # Not 0.5 - we really don't know
                    already_aligned = True
            else:
                confidence = matches / len(positions)
                already_aligned = confidence >= 0.67  # At least 2/3 frames match
            
            return {
                'already_aligned': already_aligned,
                'confidence': confidence,
                'frame_counts_match': abs(count1 - count2) <= 5,
                'hash_matches': matches,
                'total_checked': len(positions)
            }
            
        finally:
            cap1.release()
            cap2.release()
    
    def _get_alignment_fingerprints(
        self,
        video_path: Path
    ) -> List[Tuple[int, str]]:
        """Get fingerprints from video for alignment."""
        with suppress_stderr():
            cap = self._open(video_path)
        if not cap.isOpened():
            return []
        
        try:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
            
            # Sample from middle portion of video
            start = int(total_frames * 0.2)
            end = int(total_frames * 0.8)
            
            fingerprints = []
            sample_interval = max(1, (end - start) // self.config.alignment_samples)
            
            for frame_idx in range(start, end, sample_interval):
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                if ret and frame is not None:
                    fp = self._calculate_fingerprint(frame)
                    fingerprints.append((frame_idx, fp))
            
            return fingerprints
            
        finally:
            cap.release()
    
    def _find_best_alignment(
        self,
        fp1: List[Tuple[int, str]],
        fp2: List[Tuple[int, str]]
    ) -> VideoAlignment:
        """
        Find best alignment between two sets of fingerprints.
        
        Uses both exact matching and Hamming distance for HDR tolerance.
        """
        def hamming_distance(h1: str, h2: str) -> int:
            """Calculate Hamming distance between two hex fingerprints."""
            # Convert hex to binary
            b1 = bin(int(h1, 16))[2:].zfill(len(h1) * 4)
            b2 = bin(int(h2, 16))[2:].zfill(len(h2) * 4)
            return sum(c1 != c2 for c1, c2 in zip(b1, b2))
        
        # Robust fuzzy matching (works for HDR variants when hash is perceptual bit-hash).
        hamming_threshold = 20  # 64-bit hash: allow moderate grading/tone-map deltas

        # Matching is done in BOTH directions and merged. A one-directional search (each
        # frame of video 1 picks its best frame in video 2) pairs different frames when the
        # videos are swapped, which changed the alignment confidence (0.795 vs 0.913 for
        # the same pair) and could flip rules gated at 0.90. Ties are broken by
        # (distance, |offset|), which is symmetric.
        def directed(a, b, flip):
            out: Dict[Tuple[int, int], int] = {}
            for ia, ha in a:
                best = None
                for ib, hb in b:
                    dist = hamming_distance(ha, hb)
                    if dist <= hamming_threshold:
                        key = (dist, abs(ib - ia), ib)
                        if best is None or key < best[0]:
                            best = (key, ib, dist)
                if best is not None:
                    pair = (best[1], ia) if flip else (ia, best[1])
                    out[pair] = best[2]
            return out

        merged = directed(fp1, fp2, False)
        merged.update(directed(fp2, fp1, True))
        matches: List[Tuple[int, int, int, int]] = [
            (i1, i2, i2 - i1, dist) for (i1, i2), dist in sorted(merged.items())
        ]

        if not matches:
            # No matches found - assume videos are aligned at start
            # (common case for same movie from different sources)
            self.logger.debug("  No fingerprint matches - assuming default alignment")
            return VideoAlignment(
                video1_offset_frames=0,
                video2_offset_frames=0,
                confidence=0.3,  # Low confidence but not zero
                method="assumed_aligned"
            )

        # Bucket offsets to absorb tiny seeking differences.
        tol = max(1, int(self.config.alignment_tolerance_frames))
        from collections import defaultdict
        offset_buckets: Dict[int, List[Tuple[int, int, int, int]]] = defaultdict(list)
        for match in matches:
            bucket = int(round(match[2] / tol) * tol)
            offset_buckets[bucket].append(match)

        # Choose bucket with most robust support (count, then lower avg distance).
        best_bucket = None
        best_score = (-1, -1.0, 0)
        for bucket, bucket_matches in offset_buckets.items():
            count = len(bucket_matches)
            avg_dist = float(np.mean([m[3] for m in bucket_matches])) if bucket_matches else 999.0
            score = (count, -avg_dist, -abs(bucket))   # symmetric tie-break: prefer the smaller offset
            if score > best_score:
                best_score = score
                best_bucket = bucket

        selected = offset_buckets.get(best_bucket, matches)
        best_offset = int(round(np.median([m[2] for m in selected])))
        consensus = len(selected) / max(1, len(matches))
        quality = 1.0 - (float(np.mean([m[3] for m in selected])) / max(1.0, hamming_threshold))
        confidence = float(np.clip(0.35 + 0.45 * consensus + 0.20 * quality, 0.30, 0.95))

        # Determine which video is offset
        if best_offset > 0:
            # Video 2 starts later
            return VideoAlignment(
                video1_offset_frames=0,
                video2_offset_frames=best_offset,
                confidence=confidence,
                method="fingerprint_matching"
            )
        elif best_offset < 0:
            # Video 1 starts later
            return VideoAlignment(
                video1_offset_frames=-best_offset,
                video2_offset_frames=0,
                confidence=confidence,
                method="fingerprint_matching"
            )
        else:
            return VideoAlignment(confidence=confidence, method="fingerprint_matching")

    def _open(self, path: Path):
        """The file opened for finding the start difference, with the bars of its whole film when they are known."""
        return open_for_lining_up(path, self.picture_areas.get(str(path)))

    @staticmethod
    def _frame_signature(frame: np.ndarray, keep: Tuple[float, float] = (1.0, 1.0),
                         area: Optional[letterbox.Rect] = None) -> np.ndarray:
        """Two compact luminance pictures of a frame for cross-source alignment (of the middle ``keep`` part, width and height).

        The first shows the picture area of the whole film (``area``), the second is cut at the bars of this one frame.
        The bars of one frame alone are not enough: the dark side of a dark scene looks like a bar and was cut off in the
        darker of two copies, so the same picture did not match (Troy: 5 of 8 places).
        """
        views = []
        for picture in (letterbox.crop_to_rect(frame, area), letterbox.strip_black_borders(frame)):
            if keep != (1.0, 1.0):
                high, wide = picture.shape[:2]
                x, y = int(wide * (1 - keep[0]) / 2), int(high * (1 - keep[1]) / 2)
                picture = picture[y:high - y, x:wide - x]
            if views and picture.shape == frame.shape and area is None:
                views.append(views[0])                      # nothing was cut: the same picture twice
                break
            gray = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, (96, 54), interpolation=cv2.INTER_AREA)
            views.append(cv2.equalizeHist(gray).astype(np.float32))
        return np.stack(views)

    @staticmethod
    def _signature_similarity(sig1: np.ndarray, sig2: np.ndarray) -> float:
        """Normalized correlation in [-1, 1] of two frame signatures: the better of their two views."""
        return max(SmartSampler._view_similarity(a, b) for a, b in zip(sig1, sig2))

    @staticmethod
    def _view_similarity(sig1: np.ndarray, sig2: np.ndarray) -> float:
        a = sig1 - float(sig1.mean())
        b = sig2 - float(sig2.mean())
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom <= 1e-8:
            return 0.0
        return float(np.clip(np.sum(a * b) / denom, -1.0, 1.0))

    @staticmethod
    def _read_signature_at_time(
        cap: cv2.VideoCapture,
        timestamp: float,
        fps: float,
        total_frames: int
    ) -> Optional[np.ndarray]:
        """Seek by timestamp and return a compact frame signature."""
        frame_idx = int(round(max(0.0, timestamp) * max(fps, 1e-6)))
        frame_idx = max(0, min(frame_idx, max(0, total_frames - 1)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            return None
        return SmartSampler._frame_signature(frame, area=getattr(cap, "area", None))

    @staticmethod
    def _build_monotonic_anchors(anchors: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """Clamp anchors to monotonic t1->t2 mapping for stable interpolation."""
        if not anchors:
            return []
        anchors = sorted(anchors, key=lambda x: x[0])
        out: List[Tuple[float, float]] = []
        prev_t2 = -1e9
        for t1, t2 in anchors:
            t2_mono = max(float(t2), prev_t2 + 0.01)
            out.append((float(t1), t2_mono))
            prev_t2 = t2_mono
        return out

    @staticmethod
    def _interpolate_timewarp(
        t1: float,
        anchors: List[Tuple[float, float]]
    ) -> Optional[float]:
        """Piecewise-linear map from video1 time to video2 time."""
        if not anchors:
            return None
        if len(anchors) == 1:
            a1, b1 = anchors[0]
            return t1 + (b1 - a1)

        pts = sorted(anchors, key=lambda x: x[0])
        x = float(t1)
        if x <= pts[0][0]:
            (x1, y1), (x2, y2) = pts[0], pts[1]
        elif x >= pts[-1][0]:
            (x1, y1), (x2, y2) = pts[-2], pts[-1]
        else:
            for i in range(len(pts) - 1):
                x1, y1 = pts[i]
                x2, y2 = pts[i + 1]
                if x1 <= x <= x2:
                    break
        denom = max(1e-6, (x2 - x1))
        alpha = (x - x1) / denom
        return float(y1 + alpha * (y2 - y1))

    def _map_video1_time_to_video2(
        self,
        t1: float,
        alignment: VideoAlignment,
        fps1: float,
        fps2: float
    ) -> float:
        """Map a video1 timestamp to video2 using time-warp anchors when available."""
        if alignment.timewarp_anchors:
            mapped = self._interpolate_timewarp(t1, alignment.timewarp_anchors)
            if mapped is not None:
                return mapped
        return (
            t1
            - (alignment.video1_offset_frames / max(fps1, 1e-6))
            + (alignment.video2_offset_frames / max(fps2, 1e-6))
        )

    def _refine_alignment_with_content_search(
        self,
        video1_path: Path,
        video2_path: Path,
        current_alignment: Optional[VideoAlignment] = None
    ) -> Optional[VideoAlignment]:
        """
        Fallback alignment via windowed timestamp search and content correlation.

        This path handles near-identical encodes with slight trims/padding where
        strict hash matching can fail.
        """
        with suppress_stderr():
            cap1 = self._open(video1_path)
            cap2 = self._open(video2_path)
        if not cap1.isOpened() or not cap2.isOpened():
            cap1.release()
            cap2.release()
            return None

        try:
            total1 = int(cap1.get(cv2.CAP_PROP_FRAME_COUNT))
            total2 = int(cap2.get(cv2.CAP_PROP_FRAME_COUNT))
            fps1 = cap1.get(cv2.CAP_PROP_FPS) or 24.0
            fps2 = cap2.get(cv2.CAP_PROP_FPS) or 24.0
            dur1 = total1 / fps1 if fps1 > 0 else 0.0
            dur2 = total2 / fps2 if fps2 > 0 else 0.0
            common_dur = min(dur1, dur2)
            if common_dur <= 60:
                return None

            n_samples = max(3, int(self.config.alignment_fallback_samples))
            anchor_times = np.linspace(common_dur * 0.3, common_dur * 0.7, n_samples)
            sig1_cache: Dict[float, np.ndarray] = {}
            for t in anchor_times:
                sig = self._read_signature_at_time(cap1, float(t), fps1, total1)
                if sig is not None:
                    sig1_cache[float(t)] = sig
            if len(sig1_cache) < 3:
                return None

            base_offset_sec = 0.0
            if current_alignment:
                base_offset_sec = (
                    (current_alignment.video2_offset_frames / max(fps2, 1e-6)) -
                    (current_alignment.video1_offset_frames / max(fps1, 1e-6))
                )
            # Keep fallback bounded; very wide random seeks are too expensive on long sources.
            duration_delta = abs(dur1 - dur2)
            max_off = min(float(self.config.alignment_max_offset_seconds), max(4.0, duration_delta + 6.0))
            step = max(1.0, float(self.config.alignment_search_step_seconds))
            offsets = np.arange(base_offset_sec - max_off, base_offset_sec + max_off + 1e-6, step)

            sig2_cache: Dict[float, Optional[np.ndarray]] = {}
            best_offset = None
            best_score = -1.0
            second_best = -1.0
            best_valid = 0

            for off in offsets:
                sims = []
                for t, sig1 in sig1_cache.items():
                    t2 = t + float(off)
                    if t2 < 0 or t2 > dur2:
                        continue
                    key = round(t2, 3)
                    if key not in sig2_cache:
                        sig2_cache[key] = self._read_signature_at_time(cap2, t2, fps2, total2)
                    sig2 = sig2_cache[key]
                    if sig2 is None:
                        continue
                    sims.append(self._signature_similarity(sig1, sig2))
                if len(sims) < 3:
                    continue
                score = float(np.mean(sims))
                if score > best_score:
                    second_best = best_score
                    best_score = score
                    best_offset = float(off)
                    best_valid = len(sims)
                elif score > second_best:
                    second_best = score

            if best_offset is None or best_valid < 3:
                return None

            # Require at least moderate visual correlation.
            if best_score < 0.25:
                return None

            separation = max(0.0, best_score - max(-1.0, second_best))
            confidence = float(np.clip(
                0.45 + 0.35 * best_score + 0.20 * min(1.0, separation / 0.10),
                0.35, 0.92
            ))

            # Convert offset seconds to frame offsets in each stream.
            offset2_frames = int(round(max(0.0, best_offset) * fps2))
            offset1_frames = int(round(max(0.0, -best_offset) * fps1))

            # Build local anchors to support non-linear mapping (trim/padding/drift cases).
            # We search around the best global offset for each anchor time.
            anchor_candidates: List[Tuple[float, float, float]] = []
            local_window = min(6.0, max_off)
            local_step = max(0.5, step / 2.0)
            warp_times = np.linspace(common_dur * 0.1, common_dur * 0.9, 7)
            for t1 in warp_times:
                sig1 = sig1_cache.get(float(t1))
                if sig1 is None:
                    sig1 = self._read_signature_at_time(cap1, float(t1), fps1, total1)
                    if sig1 is None:
                        continue
                best_local_sim = -1.0
                best_t2 = None
                for off in np.arange(best_offset - local_window, best_offset + local_window + 1e-6, local_step):
                    t2 = float(t1 + off)
                    if t2 < 0 or t2 > dur2:
                        continue
                    key = round(t2, 3)
                    if key not in sig2_cache:
                        sig2_cache[key] = self._read_signature_at_time(cap2, t2, fps2, total2)
                    sig2 = sig2_cache[key]
                    if sig2 is None:
                        continue
                    sim = self._signature_similarity(sig1, sig2)
                    if sim > best_local_sim:
                        best_local_sim = sim
                        best_t2 = t2
                if best_t2 is not None and best_local_sim >= 0.22:
                    anchor_candidates.append((float(t1), float(best_t2), float(best_local_sim)))

            anchors: List[Tuple[float, float]] = []
            if len(anchor_candidates) >= 4:
                anchors = self._build_monotonic_anchors([(a[0], a[1]) for a in anchor_candidates])
            if anchors:
                # Include boundaries for stable extrapolation.
                first_off = anchors[0][1] - anchors[0][0]
                last_off = anchors[-1][1] - anchors[-1][0]
                anchors = self._build_monotonic_anchors(
                    [(0.0, max(0.0, 0.0 + first_off))] + anchors + [(common_dur, max(0.0, common_dur + last_off))]
                )
                offset_variation = float(np.std([t2 - t1 for t1, t2 in anchors]))
                if offset_variation > 0.35 and confidence < 0.92:
                    confidence = min(0.92, confidence + 0.05)
                method = "content_timewarp_search" if offset_variation > 0.35 else "content_window_search"
            else:
                method = "content_window_search"
            return VideoAlignment(
                video1_offset_frames=offset1_frames,
                video2_offset_frames=offset2_frames,
                confidence=confidence,
                method=method,
                timewarp_anchors=anchors
            )
        finally:
            cap1.release()
            cap2.release()
    
    def _get_default_alignment(
        self,
        video1_path: Path,
        video2_path: Path,
        confidence: float = 1.0,
        method: str = "default_skip"
    ) -> VideoAlignment:
        """
        Get default alignment (skip intro/credits).
        
        Args:
            video1_path: Path to first video
            video2_path: Path to second video  
            confidence: How confident we are in this alignment (0.0-1.0)
            method: Description of alignment method used
            
        Returns:
            VideoAlignment with skip ranges and confidence
        """
        with suppress_stderr():
            cap1 = cv2.VideoCapture(str(video1_path))
            cap2 = cv2.VideoCapture(str(video2_path))
        
        try:
            total1 = int(cap1.get(cv2.CAP_PROP_FRAME_COUNT))
            total2 = int(cap2.get(cv2.CAP_PROP_FRAME_COUNT))
            fps1 = cap1.get(cv2.CAP_PROP_FPS) or 24.0
            fps2 = cap2.get(cv2.CAP_PROP_FPS) or 24.0
            
            # Use skip margins
            start1, end1 = self._get_sampling_range(total1, fps1, total1/fps1)
            start2, end2 = self._get_sampling_range(total2, fps2, total2/fps2)
            
            return VideoAlignment(
                video1_start_frame=start1,
                video1_end_frame=end1,
                video2_start_frame=start2,
                video2_end_frame=end2,
                confidence=confidence,
                method=method
            )
            
        finally:
            cap1.release()
            cap2.release()
    
    def get_matched_frame_pairs(
        self,
        video1_path: Path,
        video2_path: Path,
        num_pairs: int,
        alignment: Optional[VideoAlignment] = None
    ) -> List[Tuple[int, int]]:
        """
        Get matched frame pairs for comparison.
        
        Ensures frames from both videos represent the same scene.
        
        Args:
            video1_path: Path to first video
            video2_path: Path to second video
            num_pairs: Number of frame pairs to return
            alignment: Pre-computed alignment (optional)
            
        Returns:
            List of (video1_frame_idx, video2_frame_idx) pairs
        """
        if alignment is None:
            alignment = self.align_videos(video1_path, video2_path)
        self.last_pair_time_offsets = {}

        # Get video info
        with suppress_stderr():
            cap1 = cv2.VideoCapture(str(video1_path))
            cap2 = cv2.VideoCapture(str(video2_path))
        
        try:
            total1 = int(cap1.get(cv2.CAP_PROP_FRAME_COUNT))
            total2 = int(cap2.get(cv2.CAP_PROP_FRAME_COUNT))
            fps1 = cap1.get(cv2.CAP_PROP_FPS) or 24.0
            fps2 = cap2.get(cv2.CAP_PROP_FPS) or 24.0
            duration1 = total1 / fps1
            duration2 = total2 / fps2
            
            # Get sampling ranges (skip intro/credits)
            start1, end1 = self._get_sampling_range(total1, fps1, duration1)
            start2, end2 = self._get_sampling_range(total2, fps2, duration2)
            
            # Apply alignment offsets (never before the first frame)
            start1 = max(0, start1 + alignment.video1_offset_frames)
            start2 = max(0, start2 + alignment.video2_offset_frames)

            # Use the shorter effective duration
            effective_duration1 = (end1 - start1) / fps1
            effective_duration2 = (end2 - start2) / fps2
            effective_duration = min(effective_duration1, effective_duration2)
            # An offset larger than the window would otherwise give a negative duration
            # (pairs spread backwards, then clamped onto frame 0).
            effective_duration = max(effective_duration, 1.0 / max(min(fps1, fps2), 1e-6))

            # Never ask for more pairs than the window has distinct frames: surplus
            # pairs can only collide on the same frame index.
            window_frames = max(1, int(effective_duration * fps1))
            if num_pairs > window_frames:
                self.logger.info(
                    f"  Sampling window holds only {window_frames} frame(s); "
                    f"reducing pairs {num_pairs} -> {window_frames}"
                )
                num_pairs = window_frames

            # Generate matched pairs based on time (or by frame index when both files hold the same frames)
            by_index = (not alignment.timewarp_anchors
                        and self.frames_correspond_by_index(total1, total2, fps1, fps2))
            if by_index:
                self.logger.info(
                    f"  Frame rates differ ({fps1:.3f} vs {fps2:.3f} fps) but both files hold {total1} / {total2} frames: "
                    "frames are paired by index, not by time")
            pairs = []
            offsets: Dict[Tuple[int, int], Optional[float]] = {}
            for i in range(num_pairs):
                # Calculate timestamp (spread across effective duration)
                t = (i + 0.5) / num_pairs * effective_duration

                # Convert to frame indices
                frame1 = int(start1 + t * fps1)
                # Map video1 sampling timeline into video2 timeline.
                offset: Optional[float] = None
                if by_index:
                    # same frames at a different speed: frame N is frame N (offsets are frame counts)
                    frame2 = frame1 - alignment.video1_offset_frames + alignment.video2_offset_frames
                else:
                    t1_abs = frame1 / max(fps1, 1e-6)
                    t2_abs = self._map_video1_time_to_video2(t1_abs, alignment, fps1, fps2)
                    frame2 = int(round(t2_abs * fps2))
                    offset = t2_abs - t1_abs

                # Clamp to valid ranges
                clamped1 = max(0, min(frame1, total1 - 1))
                clamped2 = max(0, min(frame2, total2 - 1))
                if (clamped1, clamped2) != (frame1, frame2):
                    offset = None
                frame1, frame2 = clamped1, clamped2

                pairs.append((frame1, frame2))
                offsets[(frame1, frame2)] = offset

            self.last_pair_time_offsets = offsets
            return pairs
            
        finally:
            cap1.release()
            cap2.release()
    
    def get_smart_matched_pairs(
        self,
        video1_path: Path,
        video2_path: Path,
        num_pairs: Optional[int] = None
    ) -> Tuple[List[SampledFrame], List[Tuple[int, int]]]:
        """
        Get smart samples with matched frame pairs.
        
        Combines scene-aware sampling with video alignment.
        
        Args:
            video1_path: Path to first video
            video2_path: Path to second video  
            num_pairs: Number of pairs (optional)
            
        Returns:
            Tuple of (sampled_frames_info, matched_pairs)
        """
        self.logger.info("🎬 Smart matched sampling...")
        
        # Get alignment
        alignment = self.align_videos(video1_path, video2_path)
        
        # Get smart samples from video 1
        samples = self.get_smart_sample_indices(video1_path, num_pairs)
        
        # Get video info for matching
        with suppress_stderr():
            cap1_temp = cv2.VideoCapture(str(video1_path))
            cap2 = cv2.VideoCapture(str(video2_path))
        try:
            total1 = int(cap1_temp.get(cv2.CAP_PROP_FRAME_COUNT))
            total2 = int(cap2.get(cv2.CAP_PROP_FRAME_COUNT))
            fps1 = cap1_temp.get(cv2.CAP_PROP_FPS) or 24.0
            fps2 = cap2.get(cv2.CAP_PROP_FPS) or 24.0
        finally:
            cap1_temp.release()
            cap2.release()
        by_index = (not alignment.timewarp_anchors
                    and self.frames_correspond_by_index(total1, total2, fps1, fps2))

        # Create matched pairs
        pairs = []
        for sample in samples:
            if by_index:                       # same frames at a different speed: frame N is frame N
                f2 = sample.frame_index - alignment.video1_offset_frames + alignment.video2_offset_frames
                pairs.append((sample.frame_index, max(0, min(int(f2), total2 - 1))))
                continue
            # Convert video1 frame to timestamp
            t = sample.timestamp
            
            # Apply piecewise time mapping when available.
            t_adjusted = self._map_video1_time_to_video2(t, alignment, fps1, fps2)
            
            # Convert to video2 frame. Must round, not truncate: sample.timestamp is
            # frame_index / fps, and (idx / fps) * fps lands just *below* idx for ~7% of
            # indices at 23.976 fps (e.g. 999.9999999 -> 999), pairing with the wrong frame.
            frame2 = int(round(t_adjusted * fps2))
            frame2 = max(0, min(frame2, total2 - 1))
            
            pairs.append((sample.frame_index, frame2))
        
        return samples, pairs


# Convenience function for easy integration
def get_smart_sampler(
    config: Optional[SmartSamplingConfig] = None,
    logger: Optional[logging.Logger] = None
) -> SmartSampler:
    """Get a SmartSampler instance."""
    return SmartSampler(config, logger)
