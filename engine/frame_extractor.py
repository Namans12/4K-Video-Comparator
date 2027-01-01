#!/usr/bin/env python3
"""
Frame Extractor
Extract and save video frame thumbnails for HTML reports
OPTIMIZED: Uses FFmpeg for lightning-fast 4K thumbnail extraction
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional
import base64
import logging
import subprocess
from bounded_subprocess import run_bounded
import shutil
import tempfile
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from ffmpeg_locator import find_ffmpeg, find_ffprobe


def _say(message: str) -> None:
    """print() that cannot take report generation down.

    Progress lines contain emoji; when stdout is redirected on Windows (pipe/file, no
    UTF-8 mode) it is cp1252 and print() raises UnicodeEncodeError - which propagated out
    of extract_thumbnails() and aborted the HTML report.
    """
    try:
        print(message)
    except UnicodeEncodeError:
        print(message.encode("ascii", "replace").decode("ascii"))


class FrameExtractor:
    """Extract video frames as thumbnails - OPTIMIZED for 4K"""
    
    # Class-level lock to prevent concurrent video access
    _extraction_lock = threading.Lock()
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        """
        Initialize frame extractor
        
        Args:
            logger: Optional logger instance
        """
        self.logger = logger or logging.getLogger(__name__)
        self._ffmpeg_path = self._find_ffmpeg()
    
    def _find_ffmpeg(self) -> Optional[str]:
        """Find FFmpeg executable"""
        return find_ffmpeg(prefer_cuda=True, prefer_libvmaf=False)
    
    def extract_thumbnails(
        self,
        video_path: Path,
        num_thumbnails: int = 3,
        size: Tuple[int, int] = (320, 180),
        timeout: float = 10.0
    ) -> List[str]:
        """
        Extract thumbnails from video as base64 strings
        OPTIMIZED: Uses FFmpeg for fast keyframe-based extraction
        
        Args:
            video_path: Path to video file
            num_thumbnails: Number of thumbnails to extract (default: 3 for speed)
            size: Thumbnail size (width, height) - smaller for faster processing
            timeout: Max seconds per thumbnail extraction
            
        Returns:
            List of base64-encoded JPEG thumbnails
        """
        _say(f"  🖼 Extracting thumbnails from: {video_path.name}")
        
        # Try FFmpeg first (much faster for 4K)
        if self._ffmpeg_path:
            _say(f"  📦 Using FFmpeg: {self._ffmpeg_path}")
            thumbnails = self._extract_with_ffmpeg(video_path, num_thumbnails, size, timeout)
            if thumbnails:
                _say(f"  ✅ FFmpeg extracted {len(thumbnails)} thumbnails")
                return thumbnails
            else:
                _say(f"  ⚠ FFmpeg failed, trying OpenCV...")
        else:
            _say(f"  ⚠ FFmpeg not found, using OpenCV...")
        
        # Fall back to OpenCV with timeout
        thumbnails = self._extract_with_opencv_fast(video_path, num_thumbnails, size, timeout)
        _say(f"  {'✅' if thumbnails else '❌'} OpenCV extracted {len(thumbnails)} thumbnails")
        return thumbnails
    
    def _extract_with_ffmpeg(
        self,
        video_path: Path,
        num_thumbnails: int,
        size: Tuple[int, int],
        timeout: float
    ) -> List[str]:
        """Extract thumbnails using FFmpeg (FAST - uses keyframe seeking)"""
        thumbnails = []
        
        try:
            # Get video duration using ffprobe
            duration = self._get_duration_ffprobe(video_path)
            if not duration or duration <= 0:
                duration = 7200  # Assume 2 hours if can't get duration
            
            # Calculate timestamps (skip first 5% and last 5%)
            start_time = duration * 0.05
            end_time = duration * 0.95
            
            if num_thumbnails == 1:
                timestamps = [start_time]
            else:
                timestamps = np.linspace(start_time, end_time, num_thumbnails)
            
            with tempfile.TemporaryDirectory() as temp_dir:
                for i, ts in enumerate(timestamps):
                    try:
                        output_path = os.path.join(temp_dir, f"thumb_{i}.jpg")
                        
                        # FFmpeg command - seek BEFORE input for speed
                        cmd = [
                            self._ffmpeg_path,
                            '-ss', str(ts),  # Seek position (before -i for fast seeking)
                            '-i', str(video_path),
                            '-vframes', '1',  # Extract 1 frame
                            '-vf', f'scale={size[0]}:{size[1]}:force_original_aspect_ratio=decrease,pad={size[0]}:{size[1]}:(ow-iw)/2:(oh-ih)/2',
                            '-q:v', '5',  # JPEG quality (2-31, lower is better)
                            '-y',  # Overwrite output
                            output_path
                        ]
                        
                        # Run with timeout
                        result = run_bounded(
                            cmd,
                            capture_output=True,
                            timeout=timeout,
                            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
                        )
                        
                        if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
                            with open(output_path, 'rb') as f:
                                img_data = f.read()
                            base64_str = base64.b64encode(img_data).decode('utf-8')
                            thumbnails.append(f"data:image/jpeg;base64,{base64_str}")
                            
                    except subprocess.TimeoutExpired:
                        _say(f"  ⚠ FFmpeg timeout for thumbnail {i+1}")
                        continue
                    except Exception as e:
                        _say(f"  ⚠ FFmpeg error for thumbnail {i+1}: {e}")
                        continue
                        
        except Exception as e:
            _say(f"FFmpeg extraction failed: {e}")
            return []
        
        return thumbnails
    
    def _get_duration_ffprobe(self, video_path: Path) -> Optional[float]:
        """Get video duration using ffprobe"""
        try:
            ffprobe = find_ffprobe(self._ffmpeg_path)
            
            if not ffprobe:
                return None
            
            cmd = [
                ffprobe,
                '-v', 'error',
                '-show_entries', 'format=duration',
                '-of', 'default=noprint_wrappers=1:nokey=1',
                str(video_path)
            ]
            
            result = run_bounded(
                cmd,
                capture_output=True,
                text=True,
                timeout=5,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
            )
            
            if result.returncode == 0 and result.stdout.strip():
                return float(result.stdout.strip())

        except (subprocess.TimeoutExpired, subprocess.SubprocessError, ValueError, OSError) as e:
            self.logger.debug(f"ffprobe duration lookup failed for {video_path}: {e}")
        return None
    
    def _extract_with_opencv_fast(
        self,
        video_path: Path,
        num_thumbnails: int,
        size: Tuple[int, int],
        timeout: float
    ) -> List[str]:
        """Extract thumbnails using OpenCV with timeout (fallback)"""
        thumbnails = []
        
        try:
            cap = cv2.VideoCapture(str(video_path))
            
            if not cap.isOpened():
                return []
            
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS) or 24
            
            if total_frames <= 0:
                cap.release()
                return []
            
            # Extract first frame only (fastest - no seeking required)
            # For GUI preview, one frame is usually enough
            ret, frame = cap.read()
            if ret and frame is not None:
                thumbnail = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                _, buffer = cv2.imencode('.jpg', thumbnail, [cv2.IMWRITE_JPEG_QUALITY, 80])
                base64_str = base64.b64encode(buffer).decode('utf-8')
                thumbnails.append(f"data:image/jpeg;base64,{base64_str}")
            
            # For additional thumbnails, use time-based seeking (faster than frame seeking)
            if num_thumbnails > 1 and len(thumbnails) > 0:
                duration_ms = (total_frames / fps) * 1000
                
                for i in range(1, min(num_thumbnails, 3)):  # Max 2 more thumbnails
                    try:
                        # Seek to 33% and 66% of duration
                        seek_ms = duration_ms * (i + 1) / (num_thumbnails + 1)
                        cap.set(cv2.CAP_PROP_POS_MSEC, seek_ms)
                        
                        ret, frame = cap.read()
                        if ret and frame is not None:
                            thumbnail = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                            _, buffer = cv2.imencode('.jpg', thumbnail, [cv2.IMWRITE_JPEG_QUALITY, 80])
                            base64_str = base64.b64encode(buffer).decode('utf-8')
                            thumbnails.append(f"data:image/jpeg;base64,{base64_str}")
                    except (cv2.error, ValueError, OSError) as e:
                        self.logger.debug(f"Thumbnail {i} extraction skipped for {video_path}: {e}")
                        continue
            
            cap.release()
            
        except Exception as e:
            self.logger.warning(f"OpenCV extraction error for {video_path}: {e}")

        return thumbnails
    
    def extract_frame_at_timestamp(
        self,
        video_path: Path,
        timestamp: float,
        size: Optional[Tuple[int, int]] = None
    ) -> Optional[str]:
        """
        Extract single frame at specific timestamp
        
        Args:
            video_path: Path to video file
            timestamp: Timestamp in seconds
            size: Optional resize dimensions
            
        Returns:
            Base64-encoded JPEG or None
        """
        try:
            cap = cv2.VideoCapture(str(video_path))
            
            if not cap.isOpened():
                return None
            
            # Seek to timestamp
            cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
            ret, frame = cap.read()
            
            cap.release()
            
            if not ret or frame is None:
                return None
            
            # Resize if requested
            if size:
                frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            
            # Encode as JPEG
            _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            
            # Convert to base64
            base64_str = base64.b64encode(buffer).decode('utf-8')
            return f"data:image/jpeg;base64,{base64_str}"
            
        except Exception as e:
            self.logger.warning(f"Error extracting frame at {timestamp}s: {e}")
            return None
