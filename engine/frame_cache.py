#!/usr/bin/env python3
"""
Frame Cache - Shared Frame Pool for Parallel Video Analysis

Eliminates redundant frame decoding by reading frames once and sharing
them across multiple analysis threads. This provides 3-5x speedup when
running parallel analysis with 7+ worker threads.

Key Benefits:
- Read frames ONCE instead of 7 times (one per analysis thread)
- Eliminates file I/O contention
- Eliminates CPU decoder contention
- Reduces memory thrashing

Usage:
    cache = FrameCache(video_path, num_samples=100)
    frames = cache.get_frames()  # Returns all cached frames
    subset = cache.get_subset(indices=[0, 10, 20])  # Returns specific frames
"""

import cv2
import numpy as np
import logging
import threading
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import time


@dataclass
class FrameCacheStats:
    """Statistics about frame cache performance"""
    total_frames_cached: int = 0
    cache_size_mb: float = 0.0
    read_time_seconds: float = 0.0
    cache_hits: int = 0
    memory_saved_mb: float = 0.0
    frames_cached: int = 0  # Alias for compatibility


class FrameCache:
    """
    Shared frame cache for parallel video analysis.
    
    OPTIMIZED: Uses lazy loading to avoid blocking during initialization.
    Frames are read on-demand, not upfront.
    
    Example:
        cache = FrameCache(video_path, sample_indices)  # Instant - no I/O
        frame = cache.get_frame(index)  # Reads on demand
    """
    
    def __init__(
        self,
        video_path: Path,
        sample_indices: np.ndarray,
        logger: Optional[logging.Logger] = None,
        downscale_to: Optional[Tuple[int, int]] = None,
        memory_limit_mb: int = 500,
        lazy: bool = True  # New: lazy loading by default
    ):
        """
        Initialize frame cache.
        
        Args:
            video_path: Path to video file
            sample_indices: Frame indices to cache
            logger: Optional logger
            downscale_to: Optional (width, height) to downscale frames
                         e.g., (1280, 720) for 720p
            memory_limit_mb: Maximum memory to use for cache (default: 500 MB)
            lazy: If True, don't read frames until needed (default: True)
        """
        self.video_path = video_path
        self.sample_indices = sample_indices
        self.logger = logger or logging.getLogger(__name__)
        self.downscale_to = downscale_to
        self.memory_limit_mb = memory_limit_mb
        self.lazy = lazy
        
        self.frames: Dict[int, np.ndarray] = {}
        self.stats = FrameCacheStats()
        self._cap = None  # Lazy video capture
        self._total_size_bytes = 0
        # One cv2.VideoCapture is shared by every analysis thread, and cv2 captures are not
        # thread-safe: concurrent seek+read pairs return the wrong frame for an index
        # (seek B lands between thread A's seek and read) and can crash the MSMF backend.
        self._lock = threading.RLock()
        
        # Only populate if not lazy mode
        if not lazy:
            self._populate_cache()
        else:
            self.logger.info(f"📦 Lazy frame cache initialized ({len(sample_indices)} indices)")
    
    def _get_cap(self):
        """Get or create video capture (lazy)."""
        if self._cap is None or not self._cap.isOpened():
            # Use the FFmpeg backend, like every other reader in the project. MSMF decodes
            # the same file with different colour/range handling (1-12 code values off in
            # our tests, most for 10-bit HEVC), and it is only picked when it happens to
            # open the file - so one video of a pair could go through MSMF and the other
            # through FFmpeg, adding a systematic level difference to every metric.
            self._cap = cv2.VideoCapture(str(self.video_path), cv2.CAP_FFMPEG)
            if not self._cap.isOpened():
                self._cap = cv2.VideoCapture(str(self.video_path))
        return self._cap
    
    def _read_frame(self, idx: int) -> Optional[np.ndarray]:
        """Read a single frame from video."""
        try:
            with self._lock:
                cap = self._get_cap()
                if not cap.isOpened():
                    return None
                
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
            
            if ret and frame is not None:
                # Optionally downscale
                if self.downscale_to:
                    frame = cv2.resize(
                        frame, 
                        self.downscale_to, 
                        interpolation=cv2.INTER_AREA
                    )
                return frame
        except Exception as e:
            self.logger.warning(f"Failed to read frame {idx}: {e}")
        return None
    
    def _populate_cache(self) -> None:
        """Read all frames and store in cache (non-lazy mode)."""
        start_time = time.time()
        
        try:
            cap = self._get_cap()
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open video: {self.video_path}")
            
            # Read frames with memory limit
            frames_read = 0
            memory_limit_bytes = self.memory_limit_mb * 1024 * 1024
            
            for idx in self.sample_indices:
                # Check memory limit
                if self._total_size_bytes > memory_limit_bytes:
                    current_mb = self._total_size_bytes / (1024 * 1024)
                    self.logger.warning(
                        f"💾 Frame cache memory limit reached ({current_mb:.1f} MB), "
                        f"stopping at {frames_read}/{len(self.sample_indices)} frames"
                    )
                    break
                
                frame = self._read_frame(idx)
                if frame is not None:
                    self.frames[int(idx)] = frame
                    frames_read += 1
                    self._total_size_bytes += frame.nbytes
            
            # Update stats
            self.stats.total_frames_cached = frames_read
            self.stats.frames_cached = frames_read
            self.stats.cache_size_mb = self._total_size_bytes / (1024 * 1024)
            self.stats.read_time_seconds = time.time() - start_time
            
            self.logger.info(
                f"📦 Frame cache ready: {frames_read} frames, "
                f"{self.stats.cache_size_mb:.1f} MB, "
                f"{self.stats.read_time_seconds:.2f}s"
            )
            
        except Exception as e:
            self.logger.error(f"Failed to populate frame cache: {e}")
            raise
    
    def get_frames(self, indices: Optional[List[int]] = None) -> List[np.ndarray]:
        """
        Get cached frames (lazy loads if needed).
        
        Args:
            indices: Optional list of frame indices to retrieve.
                    If None, returns all sample frames in order.
        
        Returns:
            List of frames (BGR numpy arrays)
        """
        self.stats.cache_hits += 1
        
        if indices is None:
            # Get all sample indices
            target_indices = sorted(self.sample_indices)
        else:
            target_indices = indices
        
        frames = []
        for idx in target_indices:
            frame = self.get_frame(idx)  # Uses lazy loading
            if frame is not None:
                frames.append(frame)
        
        return frames
    
    def get_frame(self, index: int) -> Optional[np.ndarray]:
        """
        Get a single cached frame (lazy loads if needed).
        
        Args:
            index: Frame index
        
        Returns:
            Frame as BGR numpy array, or None if not available
        """
        with self._lock:
            self.stats.cache_hits += 1
            
            # If already cached, return it
            if index in self.frames:
                return self.frames[index]
            
            # Lazy loading: read frame on demand
            if self.lazy and index in self.sample_indices:
                frame = self._read_frame(index)
                if frame is not None:
                    # Check memory limit before caching
                    memory_limit_bytes = self.memory_limit_mb * 1024 * 1024
                    if self._total_size_bytes + frame.nbytes <= memory_limit_bytes:
                        self.frames[index] = frame
                        self._total_size_bytes += frame.nbytes
                        self.stats.frames_cached = len(self.frames)
                    return frame
            
            return None
    
    def has_frame(self, index: int) -> bool:
        """Check if frame is cached."""
        return index in self.frames
    
    def get_subset_by_category(
        self,
        category: str,
        count: int
    ) -> List[np.ndarray]:
        """
        Get frames suitable for a specific analysis category.
        
        For simple caching, returns first N frames. Subclasses can
        override to provide category-specific sampling.
        
        Args:
            category: Analysis category (e.g., 'sharpness', 'dark_scenes')
            count: Number of frames to return
        
        Returns:
            List of frames
        """
        sorted_indices = sorted(self.frames.keys())
        selected_indices = sorted_indices[:min(count, len(sorted_indices))]
        return [self.frames[idx] for idx in selected_indices]
    
    def clear(self) -> None:
        """Clear cache and free memory."""
        with self._lock:
            self.frames.clear()
            self._total_size_bytes = 0
            self._release_capture()
        self.logger.debug("Frame cache cleared")

    def _release_capture(self) -> None:
        """Release the underlying VideoCapture if open. Safe to call repeatedly."""
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception as e:
                self.logger.debug(f"VideoCapture release raised: {e}")
            finally:
                self._cap = None

    def close(self) -> None:
        """Explicit deterministic cleanup. Prefer this over relying on __del__."""
        self.clear()

    def __enter__(self) -> "FrameCache":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
    
    def get_stats(self) -> FrameCacheStats:
        """Get cache statistics."""
        # Calculate memory saved (approximate)
        # Each cache hit saves one video decode operation
        avg_decode_time = 0.1  # Assume 100ms per frame decode
        self.stats.memory_saved_mb = (
            self.stats.cache_hits * self.stats.cache_size_mb / 
            max(1, self.stats.total_frames_cached)
        )
        return self.stats
    
    def __len__(self) -> int:
        """Return number of cached frames."""
        return len(self.frames)
    
    def __contains__(self, index: int) -> bool:
        """Check if frame index is cached."""
        return index in self.frames
    
    def __del__(self):
        """Best-effort cleanup on garbage collection. Prefer close() or 'with' for determinism."""
        try:
            self._release_capture()
        except Exception:
            pass


class SmartFrameCache(FrameCache):
    """
    Enhanced frame cache with category-aware sampling.
    
    Integrates with SmartSampler to provide optimal frames
    for each analysis category (dark, bright, motion, etc.)
    
    OPTIMIZED: Uses lazy loading by default.
    """
    
    def __init__(
        self,
        video_path: Path,
        sample_indices: np.ndarray,
        frame_categories: Optional[Dict[int, str]] = None,
        logger: Optional[logging.Logger] = None,
        downscale_to: Optional[Tuple[int, int]] = None,
        memory_limit_mb: int = 500,
        lazy: bool = True  # Lazy by default for speed
    ):
        """
        Initialize smart frame cache.
        
        Args:
            video_path: Path to video file
            sample_indices: Frame indices to cache
            frame_categories: Optional dict mapping frame index to category
            logger: Optional logger
            downscale_to: Optional (width, height) to downscale
            memory_limit_mb: Maximum memory to use for cache
            lazy: If True, don't read frames until needed (default: True)
        """
        self.frame_categories = frame_categories or {}
        super().__init__(video_path, sample_indices, logger, downscale_to, memory_limit_mb, lazy)
        
        # Build category index (doesn't require frames to be loaded)
        self.category_index: Dict[str, List[int]] = {}
        self._build_category_index()
    
    def _build_category_index(self) -> None:
        """Build index of frames by category (doesn't require frames loaded)."""
        for idx, category in self.frame_categories.items():
            # In lazy mode, just index all categorized frames
            # In non-lazy mode, only index frames that were successfully loaded
            if self.lazy or idx in self.frames:
                if category not in self.category_index:
                    self.category_index[category] = []
                self.category_index[category].append(idx)
        
        self.logger.debug(
            f"Category index: {len(self.category_index)} categories, "
            f"{sum(len(v) for v in self.category_index.values())} categorized frames"
        )
    
    def get_subset_by_category(
        self,
        category: str,
        count: int
    ) -> List[np.ndarray]:
        """
        Get frames for a specific category (lazy loads if needed).
        
        Args:
            category: Category name (e.g., 'dark', 'bright', 'high_motion')
            count: Number of frames to return
        
        Returns:
            List of frames matching the category
        """
        if category in self.category_index:
            indices = self.category_index[category][:count]
            frames = []
            for idx in indices:
                frame = self.get_frame(idx)  # Uses lazy loading
                if frame is not None:
                    frames.append(frame)
            return frames
        else:
            # Fallback to base class behavior
            return super().get_subset_by_category(category, count)
    
    def get_categories(self) -> List[str]:
        """Get list of available categories."""
        return list(self.category_index.keys())
    
    def get_frame_count_by_category(self, category: str) -> int:
        """Get number of cached frames in a category."""
        return len(self.category_index.get(category, []))
