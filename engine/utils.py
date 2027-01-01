#!/usr/bin/env python3
"""
Utility Functions for Video Comparator
Provides helper functions for validation, formatting, and common operations
"""

import os
import shutil
import time
import functools
import signal
import subprocess
from bounded_subprocess import run_bounded
from ffmpeg_locator import find_ffprobe, find_tool, packaged_run
from pathlib import Path
from typing import Optional, Callable, Any, List

import numpy as np

# IMPORTANT: Set OpenCV/FFmpeg log levels BEFORE importing cv2
os.environ['OPENCV_LOG_LEVEL'] = 'ERROR'
os.environ['OPENCV_FFMPEG_LOGLEVEL'] = '-8'  # AV_LOG_QUIET
os.environ['OPENCV_FFMPEG_READ_ATTEMPTS'] = '65536'  # Increase for multi-stream files

import cv2
try:
    if hasattr(cv2, "setLogLevel"):
        cv2.setLogLevel(4)  # 4 = ERROR only
except Exception:
    pass

from exceptions import (
    VideoValidationError,
    CodecNotSupportedError,
    InsufficientDiskSpaceError,
    CorruptedVideoError,
    MediaInfoNotFoundError
)
from config import SUPPORTED_VIDEO_EXTENSIONS

# Keep helper console tools (ffprobe/mediainfo) from flashing a console window when the
# GUI runs without a console.
_NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0


def downscale_for_analysis(
    frame: np.ndarray,
    target_height: int = 720,
    target_width: int = 1280,
    bit_depth: int = 8
) -> np.ndarray:
    """
    HDR-aware downscaling that preserves bit depth precision.
    
    Shared utility used by all analyzers to avoid code duplication.
    Skips downscaling if the frame is already at or below target dimensions.
    
    Args:
        frame: Input image as numpy array (uint8 or uint16).
        target_height: Maximum height for analysis.
        target_width: Maximum width for analysis.
        bit_depth: Source bit depth (>8 triggers 16-bit processing).
    
    Returns:
        Downscaled image preserving appropriate bit depth. For ``bit_depth > 8`` the
        result is uint16 in the *native* range (0..2**bit_depth-1); use
        ``eight_bit_scale`` to get the multiplier back to a 0..255 scale.
    """
    h, w = frame.shape[:2]

    # Decoders (OpenCV) hand back 8-bit data even for 10/12-bit sources, while every
    # analyzer normalises ">8-bit" frames by (2**bit_depth - 1). Move such frames into
    # the source's native code range - *whether or not* they are resized. Previously
    # they were multiplied by 257 (16-bit full scale) only when a resize happened, so
    # the same pixels reached the analyzers on a 64x different scale depending on frame
    # size, and 10-bit videos were scored differently from identical 8-bit ones.
    if bit_depth > 8 and frame.dtype == np.uint8:
        native_max = float((1 << min(int(bit_depth), 16)) - 1)
        lut = np.round(np.arange(256, dtype=np.float64) * (native_max / 255.0)).astype(np.uint16)
        frame = lut[frame]

    if h <= target_height and w <= target_width:
        return frame

    scale = min(target_height / h, target_width / w)
    new_size = (int(w * scale), int(h * scale))

    if bit_depth > 8:
        if frame.dtype != np.uint16:
            frame = frame.astype(np.uint16)
        return cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)

    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    return cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)


def eight_bit_scale(frame: np.ndarray, bit_depth: int = 8) -> float:
    """
    Multiplier that maps ``frame``'s code values onto a 0..255 scale.

    The scale is decided by the array's dtype, never by ``bit_depth`` alone: an
    8-bit array stays 1.0 even when the *source* is 10-bit (OpenCV returns 8-bit
    frames for 10-bit files), and only uint16 data in the native range
    (0..2**bit_depth-1, as produced by ``downscale_for_analysis``) is scaled down.
    """
    if bit_depth > 8 and getattr(frame, "dtype", None) == np.uint16:
        return 255.0 / float((1 << min(int(bit_depth), 16)) - 1)
    return 1.0


def is_valid_frame(frame: Any) -> bool:
    """
    Check whether a frame is a valid, non-empty numpy array suitable for analysis.
    
    Use this guard at the entry point of any analysis function that receives
    frames from external sources (video decoders, caches, etc.).
    
    Returns:
        True if the frame is a non-empty numpy ndarray with at least 2 dimensions.
    """
    return (
        isinstance(frame, np.ndarray)
        and frame.ndim >= 2
        and frame.size > 0
    )


def _find_ffprobe() -> Optional[str]:
    """Find FFprobe executable"""
    if packaged_run():
        return find_ffprobe()
    # Check common locations
    ffprobe_locations = [
        "ffprobe",
        "C:\\ffmpeg-master-latest-win64-gpl-shared\\bin\\ffprobe.exe",
        "C:\\ffmpeg\\bin\\ffprobe.exe",
        "/usr/bin/ffprobe",
        "/usr/local/bin/ffprobe"
    ]
    
    for ffprobe in ffprobe_locations:
        try:
            result = run_bounded(
                [ffprobe, "-version"],
                capture_output=True,
                timeout=5,
                creationflags=_NO_WINDOW
            )
            if result.returncode == 0:
                return ffprobe
        except (FileNotFoundError, subprocess.TimeoutExpired):
            continue
    return None


def _validate_with_ffprobe(filepath: Path) -> bool:
    """
    Validate video file using FFprobe (more reliable for multi-stream files).
    
    Returns True if validation passed, False if FFprobe not available.
    Raises CorruptedVideoError if file is actually corrupted.
    """
    ffprobe = _find_ffprobe()
    if not ffprobe:
        return False  # FFprobe not available, fall back to OpenCV
    
    try:
        # Use FFprobe to check if video stream exists and is readable
        result = run_bounded(
            [
                ffprobe, "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=codec_name,width,height,nb_frames",
                "-of", "csv=p=0",
                str(filepath)
            ],
            capture_output=True,
            text=True,
            timeout=30,
            creationflags=_NO_WINDOW
        )
        
        if result.returncode == 0 and result.stdout.strip():
            # Video stream found and readable
            return True
        else:
            # FFprobe couldn't read the video - might be corrupted
            raise CorruptedVideoError(str(filepath))
            
    except subprocess.TimeoutExpired:
        # Timeout - file might be on slow storage, let OpenCV try
        return False
    except CorruptedVideoError:
        raise
    except Exception:
        # FFprobe failed for other reasons, fall back to OpenCV
        return False


def _check_file_exists_and_extension(filepath: Path) -> None:
    """Validate file existence, non-empty, and supported extension."""
    if not filepath.exists():
        raise VideoValidationError(str(filepath), "File does not exist")
    if filepath.stat().st_size == 0:
        raise VideoValidationError(str(filepath), "File is empty")
    if filepath.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
        raise VideoValidationError(
            str(filepath),
            f"Unsupported file extension '{filepath.suffix}'. "
            f"Supported: {', '.join(SUPPORTED_VIDEO_EXTENSIONS)}"
        )


def _validate_with_opencv(filepath: Path) -> None:
    """Validate video readability using OpenCV as fallback."""
    cap = None
    try:
        cap = cv2.VideoCapture(str(filepath))
        if not cap.isOpened():
            raise CorruptedVideoError(str(filepath))

        ret, frame = cap.read()
        if not ret or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 100)
            ret, frame = cap.read()
            if not ret or frame is None:
                raise CorruptedVideoError(str(filepath))

        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count == 0:
            raise CorruptedVideoError(str(filepath))

        # Some formats don't report fourcc — that's okay
        int(cap.get(cv2.CAP_PROP_FOURCC))

    except (cv2.error, Exception) as e:
        if isinstance(e, (VideoValidationError, CorruptedVideoError)):
            raise
        raise VideoValidationError(str(filepath), f"OpenCV error: {str(e)}")
    finally:
        if cap is not None:
            cap.release()


def validate_video_file(filepath: Path, check_readable: bool = True) -> None:
    """
    Validate that a file is a valid video file
    
    Args:
        filepath: Path to video file
        check_readable: If True, attempt to open and read first frame
        
    Raises:
        VideoValidationError: If file is invalid
        CorruptedVideoError: If file appears corrupted
        CodecNotSupportedError: If codec is not supported
    """
    _check_file_exists_and_extension(filepath)
    
    if check_readable:
        if _validate_with_ffprobe(filepath):
            return
        _validate_with_opencv(filepath)


def check_disk_space(output_path: Path, required_mb: float = 10.0) -> None:
    """
    Check if there's sufficient disk space for output
    
    Args:
        output_path: Path where output will be written
        required_mb: Required space in megabytes
        
    Raises:
        InsufficientDiskSpaceError: If not enough space available
    """
    # Get disk usage statistics
    stat = shutil.disk_usage(output_path.parent if output_path.parent.exists() else Path.cwd())
    
    available_mb = stat.free / (1024 * 1024)
    
    if available_mb < required_mb:
        raise InsufficientDiskSpaceError(required_mb, available_mb)


def format_time(seconds: float) -> str:
    """
    Format seconds into human-readable time string
    
    Args:
        seconds: Time in seconds
        
    Returns:
        Formatted string like "2m 30s" or "45s"
    """
    if seconds < 60:
        return f"{seconds:.0f}s"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{minutes}m {secs}s"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        return f"{hours}h {minutes}m"


def format_bytes(bytes_size: int) -> str:
    """
    Format bytes into human-readable size string
    
    Args:
        bytes_size: Size in bytes
        
    Returns:
        Formatted string like "1.5 GB" or "500 MB"
    """
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if bytes_size < 1024.0:
            return f"{bytes_size:.1f} {unit}"
        bytes_size /= 1024.0
    return f"{bytes_size:.1f} PB"


def get_supported_codecs() -> List[str]:
    """
    Get list of video codecs supported by current OpenCV build
    
    Returns:
        List of supported codec names
    """
    # Common codecs to test
    test_codecs = [
        'H264', 'H265', 'HEVC', 'VP8', 'VP9', 'AV1',
        'MJPEG', 'MPEG4', 'XVID', 'WMV'
    ]
    
    supported = []
    
    # This is a simplified check - actual codec support depends on
    # the video file and OpenCV build
    build_info = cv2.getBuildInformation()
    
    for codec in test_codecs:
        if codec.lower() in build_info.lower():
            supported.append(codec)
    
    return supported if supported else ['Unknown - check OpenCV build']


def timeout(seconds: int = 300):
    """
    Decorator to add timeout to function execution
    
    Args:
        seconds: Timeout in seconds
        
    Raises:
        AnalysisTimeoutError: If function exceeds timeout
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            # Note: signal.alarm only works on Unix systems
            # For Windows, we'll use a different approach in the actual implementation
            
            if os.name == 'posix':
                # Unix-based timeout using signals
                def timeout_handler(signum, frame):
                    raise AnalysisTimeoutError(func.__name__, seconds)
                
                old_handler = signal.signal(signal.SIGALRM, timeout_handler)
                signal.alarm(seconds)
                
                try:
                    result = func(*args, **kwargs)
                finally:
                    signal.alarm(0)
                    signal.signal(signal.SIGALRM, old_handler)
                
                return result
            else:
                # Windows - just run normally (timeout handled at higher level)
                return func(*args, **kwargs)
        
        return wrapper
    return decorator


def check_mediainfo_available() -> bool:
    """
    Check if MediaInfo library is available
    
    Returns:
        True if MediaInfo is available, False otherwise
    """
    try:
        from pymediainfo import MediaInfo
        # Try to get version to ensure it's working
        MediaInfo.can_parse()
        return True
    except Exception:
        return False


def validate_mediainfo() -> None:
    """
    Validate MediaInfo is available and raise error if not
    
    Raises:
        MediaInfoNotFoundError: If MediaInfo is not available
    """
    if not check_mediainfo_available():
        raise MediaInfoNotFoundError()


def _parse_bit_depth_value(raw_value) -> int:
    """Parse a raw bit depth value to int. Returns 0 on failure."""
    if raw_value is None:
        return 0
    try:
        depth = int(str(raw_value).strip())
        return depth if depth > 0 else 0
    except Exception:
        return 0


def _bit_depth_from_pymediainfo(video_path: str) -> int:
    """Try to detect bit depth via pymediainfo library. Returns 0 on failure."""
    try:
        from pymediainfo import MediaInfo
        data = MediaInfo.parse(video_path).to_data()
        for track in data.get('tracks', []):
            if str(track.get('track_type', '')).lower() == 'video':
                depth = _parse_bit_depth_value(track.get('bit_depth') or track.get('BitDepth'))
                if depth > 0:
                    return depth
    except Exception:
        pass
    return 0


def _bit_depth_from_mediainfo_cli(video_path: str) -> int:
    """Try to detect bit depth via mediainfo CLI. Returns 0 on failure."""
    try:
        mediainfo_exe = find_tool('mediainfo')
        if not mediainfo_exe:
            return 0
        import subprocess
        import json
        result = run_bounded(
            [mediainfo_exe, '--Output=JSON', video_path],
            capture_output=True, text=True, encoding='utf-8', errors='replace',
            timeout=10, creationflags=_NO_WINDOW
        )
        if result.returncode == 0 and result.stdout:
            parsed = json.loads(result.stdout)
            for track in parsed.get('media', {}).get('track', []):
                if track.get('@type') == 'Video':
                    depth = _parse_bit_depth_value(track.get('BitDepth', '8'))
                    return depth if depth > 0 else 0
    except Exception:
        pass
    return 0


def get_video_bit_depth(video_path: str) -> int:
    """Best-effort bit depth detection (8/10/12), with safe fallback.

    Preference order:
    1) `pymediainfo` (library) if available
    2) `mediainfo` CLI (if installed)
    3) default to 8
    """
    depth = _bit_depth_from_pymediainfo(video_path)
    if depth > 0:
        return depth
    depth = _bit_depth_from_mediainfo_cli(video_path)
    if depth > 0:
        return depth
    return 8


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """
    Safely divide two numbers, returning default if denominator is zero
    
    Args:
        numerator: Numerator value
        denominator: Denominator value
        default: Default value to return if denominator is zero
        
    Returns:
        Result of division or default value
    """
    if denominator == 0 or denominator is None:
        return default
    return numerator / denominator


def clamp(value: float, min_value: float, max_value: float) -> float:
    """
    Clamp a value between min and max
    
    Args:
        value: Value to clamp
        min_value: Minimum value
        max_value: Maximum value
        
    Returns:
        Clamped value
    """
    return max(min_value, min(max_value, value))


def get_file_hash(filepath: Path) -> str:
    """
    Calculate hash of file for cache key generation
    
    Args:
        filepath: Path to file
        
    Returns:
        Hash string
    """
    import hashlib
    
    hasher = hashlib.sha256()
    
    # Include file size and modification time for quick check
    stat = filepath.stat()
    hasher.update(str(stat.st_size).encode())
    hasher.update(str(stat.st_mtime).encode())
    
    return hasher.hexdigest()[:16]  # Use first 16 chars


class ProgressTracker:
    """Helper class for tracking and reporting progress"""
    
    def __init__(self, total_steps: int, callback: Optional[Callable[[float, str], None]] = None):
        """
        Initialize progress tracker
        
        Args:
            total_steps: Total number of steps
            callback: Optional callback function(percentage, message)
        """
        self.total_steps = total_steps
        self.current_step = 0
        self.callback = callback
        self.start_time = time.time()
    
    def update(self, step_increment: int = 1, message: str = "") -> None:
        """
        Update progress
        
        Args:
            step_increment: Number of steps to increment
            message: Progress message
        """
        self.current_step += step_increment
        percentage = (self.current_step / self.total_steps) * 100
        
        if self.callback:
            self.callback(percentage, message)
    
    def get_elapsed_time(self) -> float:
        """Get elapsed time in seconds"""
        return time.time() - self.start_time
    
    def get_eta(self) -> float:
        """Get estimated time remaining in seconds"""
        if self.current_step == 0:
            return 0
        
        elapsed = self.get_elapsed_time()
        rate = self.current_step / elapsed
        remaining_steps = self.total_steps - self.current_step
        
        return remaining_steps / rate if rate > 0 else 0
