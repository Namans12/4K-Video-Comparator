"""
Streaming Frame Processor for Video Comparator
===============================================
Memory-efficient frame processing with:
- On-demand frame extraction (no bulk loading)
- Batch processing with prefetching
- Progress tracking with time estimation
- Progressive results at checkpoints
"""

import cv2
import os
import numpy as np
import threading
import queue
import time
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Callable, Generator, Tuple
from pathlib import Path
from collections import defaultdict
import gc

from logging_config import get_logger, timed_operation, TimingStats, ProgressTracker
from error_handler import (
    VideoComparatorError, ErrorCode, ErrorContext,
    VideoDecodeError, handle_errors, get_error_handler
)

logger = get_logger('streaming_processor')

# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class FrameInfo:
    """Information about a frame"""
    index: int
    timestamp: float
    frame: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    pts: Optional[float] = None     # presentation time of the decoded picture (s from stream start), if known


def frames_to_target(pts_s: float, target_s: float, fps: float) -> int:
    """Whole frames from a picture shown at ``pts_s`` to the picture nearest ``target_s`` (negative: go back)."""
    return int(round((float(target_s) - float(pts_s)) * float(fps if fps and fps > 0 else 24.0)))


@dataclass
class BatchResult:
    """Result from processing a batch of frames"""
    batch_index: int
    frames_processed: int
    metrics: Dict[str, Any] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)


@dataclass
class ProgressiveResult:
    """Progressive result at a checkpoint"""
    checkpoint_percent: int
    frames_analyzed: int
    total_frames: int
    current_leader: Optional[str] = None
    confidence: float = 0.0
    axis_scores: Dict[str, Dict[str, float]] = field(default_factory=dict)
    message: str = ""


@dataclass
class StreamingConfig:
    """Configuration for streaming processor"""
    batch_size: int = 10
    prefetch_batches: int = 2
    max_memory_mb: int = 1000
    enable_progressive: bool = True
    checkpoints: List[int] = field(default_factory=lambda: [25, 50, 75, 100])
    early_winner_threshold: float = 70.0
    min_frames_for_early: int = 10


# =============================================================================
# FRAME GENERATOR
# =============================================================================

class VideoFrameGenerator:
    """
    Generator that yields frames on-demand without loading entire video.
    """
    
    def __init__(
        self,
        video_path: str,
        frame_indices: List[int] = None,
        read_retries: Optional[int] = None,
        read_retry_delay_s: Optional[float] = None,
    ):
        """
        Initialize frame generator.
        
        Args:
            video_path: Path to video file
            frame_indices: Specific frame indices to extract (None = all frames)
        """
        self.video_path = video_path
        self.frame_indices = frame_indices
        self._cap = None
        self._total_frames = 0
        self._fps = 0
        self._current_index = 0
        
        # Retry behavior (use env vars if not explicitly provided)
        env_retries = os.getenv("VIDEO_STREAM_READ_RETRIES")
        env_delay = os.getenv("VIDEO_STREAM_READ_DELAY_S")
        self._read_retries = read_retries if read_retries is not None else int(env_retries) if env_retries else 0
        self._read_retry_delay_s = (
            read_retry_delay_s if read_retry_delay_s is not None else float(env_delay) if env_delay else 0.25
        )

        self._init_video()
    
    def _init_video(self):
        """Initialize video capture"""
        self._cap = cv2.VideoCapture(self.video_path)
        
        if not self._cap.isOpened():
            raise VideoDecodeError(
                ErrorCode.INVALID_VIDEO,
                self.video_path,
                message=f"Cannot open video: {self.video_path}"
            )
        
        self._total_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._fps = self._cap.get(cv2.CAP_PROP_FPS) or 24.0
        
        logger.debug(f"Initialized video: {self._total_frames} frames, {self._fps:.2f} fps")
    
    @property
    def total_frames(self) -> int:
        return len(self.frame_indices) if self.frame_indices else self._total_frames
    
    @property
    def fps(self) -> float:
        return self._fps
    
    def __iter__(self):
        return self
    
    def __next__(self) -> FrameInfo:
        indices = self.frame_indices or range(self._total_frames)
        
        if self._current_index >= len(indices):
            raise StopIteration
        
        frame_idx = indices[self._current_index]
        self._current_index += 1
        return self.read_nearest(frame_idx)

    # A seek that lands more than this many frames short of the target picture is redone instead of read forward.
    MAX_FORWARD_READS = 3
    MAX_CORRECTIONS = 4

    def _seek_read(self, frame_idx: int) -> Tuple[Optional[np.ndarray], Optional[float]]:
        """Seek to ``frame_idx`` and decode one picture (retry if needed; useful for streaming files)."""
        frame = None
        ret = False
        attempts = max(1, self._read_retries + 1)
        for attempt in range(attempts):
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = self._cap.read()
            if ret and frame is not None:
                break
            if attempt < attempts - 1:
                time.sleep(self._read_retry_delay_s)
                # Reopen capture in case the file grew or backend got stuck
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = cv2.VideoCapture(self.video_path)
        if not ret or frame is None:
            return None, None
        return frame, self._decoded_pts(frame_idx)

    def _decoded_pts(self, frame_idx: int) -> Optional[float]:
        """Presentation time (s from the stream start) of the picture just decoded; None when the file has none."""
        try:
            ms = float(self._cap.get(cv2.CAP_PROP_POS_MSEC))
        except Exception:
            return None
        if ms != ms or ms < 0 or (ms == 0 and frame_idx > 0):   # NaN, or OpenCV's "no timestamp" 0
            return None
        return ms / 1000.0

    def read_nearest(self, frame_idx: int, target_s: Optional[float] = None) -> FrameInfo:
        """
        Read frame ``frame_idx``; with ``target_s``, read the picture whose presentation time is nearest it.

        OpenCV turns a frame index into a picture with the file's AVERAGE frame rate and counts from the keyframe
        its seek lands on. When a container states a slightly wrong average rate (an .mp4 whose duration is a few
        ms short), the same index then gives the neighbouring picture in some places and not in others, so two
        files holding the same pictures at the same times were compared one picture apart. ``frame_idx`` is used
        as the seek hint; the decoded picture's own timestamp decides, and the reader steps to the picture shown
        nearest ``target_s`` (reading forward a few frames, or seeking again further back).
        """
        frame, pts = self._seek_read(frame_idx)
        index = int(frame_idx)
        if target_s is not None and frame is not None and pts is not None:
            for _ in range(self.MAX_CORRECTIONS):
                steps = frames_to_target(pts, target_s, self._fps)
                if steps == 0:
                    break
                if 0 < steps <= self.MAX_FORWARD_READS:
                    ok, nxt = True, None
                    for _ in range(steps):
                        ok, nxt = self._cap.read()
                        if not ok or nxt is None:
                            break
                    new_pts = self._decoded_pts(index + steps) if ok and nxt is not None else None
                    if new_pts is None:
                        break
                    frame, pts, index = nxt, new_pts, index + steps
                else:
                    if index + steps < 0:
                        break
                    new_frame, new_pts = self._seek_read(index + steps)
                    if new_frame is None or new_pts is None:
                        break
                    frame, pts, index = new_frame, new_pts, index + steps

        if frame is None:
            logger.warning(f"Failed to read frame {frame_idx}")
            return FrameInfo(
                index=index,
                timestamp=index / self._fps,
                frame=None,
                metadata={'error': 'read_failed'}
            )

        return FrameInfo(
            index=index,
            timestamp=index / self._fps,
            frame=frame,
            metadata={'shape': frame.shape},
            pts=pts,
        )

    def read_around(self, frame_idx: int, target_s: Optional[float], reach: int) -> List[FrameInfo]:
        """The picture ``read_nearest`` gives with ``reach`` pictures either side, in order; [] when any is unreadable."""
        if frame_idx < reach:
            return []
        first = self.read_nearest(frame_idx - reach, None if target_s is None else target_s - reach / self._fps)
        found = [first]
        while first.frame is not None and len(found) <= 2 * reach:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                break
            index = first.index + len(found)
            found.append(FrameInfo(index=index, timestamp=index / self._fps, frame=frame, metadata={'shape': frame.shape},
                                   pts=self._decoded_pts(index)))
        return found if len(found) == 2 * reach + 1 and all(f.pts is not None for f in found) else []

    def get_frame(self, index: int) -> Optional[np.ndarray]:
        """Get a specific frame by index"""
        frame = None
        ret = False
        attempts = max(1, self._read_retries + 1)
        for attempt in range(attempts):
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ret, frame = self._cap.read()
            if ret and frame is not None:
                break
            if attempt < attempts - 1:
                time.sleep(self._read_retry_delay_s)
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = cv2.VideoCapture(self.video_path)
        return frame if ret else None
    
    def reset(self):
        """Reset generator to beginning"""
        self._current_index = 0
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    
    def close(self):
        """Release video capture"""
        if self._cap:
            self._cap.release()
            self._cap = None
    
    def __del__(self):
        self.close()


# =============================================================================
# BATCH PROCESSOR
# =============================================================================

class BatchProcessor:
    """
    Processes frames in batches with prefetching for better performance.
    """
    
    def __init__(
        self,
        process_func: Callable[[List[FrameInfo]], BatchResult],
        config: StreamingConfig = None
    ):
        """
        Initialize batch processor.
        
        Args:
            process_func: Function to process a batch of frames
            config: Streaming configuration
        """
        self.process_func = process_func
        self.config = config or StreamingConfig()
        
        self._prefetch_queue: queue.Queue = queue.Queue(maxsize=self.config.prefetch_batches)
        self._prefetch_thread: Optional[threading.Thread] = None
        self._stop_prefetch = threading.Event()
    
    def _prefetch_worker(self, frame_generator: VideoFrameGenerator):
        """Worker thread for prefetching batches"""
        batch = []
        
        try:
            for frame_info in frame_generator:
                if self._stop_prefetch.is_set():
                    break
                
                batch.append(frame_info)
                
                if len(batch) >= self.config.batch_size:
                    self._prefetch_queue.put(batch, timeout=30)
                    batch = []
            
            # Put remaining frames
            if batch:
                self._prefetch_queue.put(batch, timeout=30)
            
            # Signal end
            self._prefetch_queue.put(None)
            
        except Exception as e:
            logger.error(f"Prefetch error: {e}")
            self._prefetch_queue.put(None)
    
    def process_video(
        self,
        video_path: str,
        frame_indices: List[int] = None,
        progress_callback: Callable[[int, int, float, str], None] = None
    ) -> Generator[BatchResult, None, None]:
        """
        Process video frames in batches with prefetching.
        
        Args:
            video_path: Path to video file
            frame_indices: Specific frame indices to process
            progress_callback: Callback for progress updates
        
        Yields:
            BatchResult for each processed batch
        """
        generator = VideoFrameGenerator(video_path, frame_indices)
        total_frames = generator.total_frames
        
        # Start prefetch thread
        self._stop_prefetch.clear()
        self._prefetch_thread = threading.Thread(
            target=self._prefetch_worker,
            args=(generator,),
            daemon=True
        )
        self._prefetch_thread.start()
        
        # Progress tracking
        progress = ProgressTracker(total_frames, "Processing frames", logger)
        if progress_callback:
            progress.add_callback(progress_callback)
        
        batch_index = 0
        
        try:
            while True:
                # Get next batch from prefetch queue
                batch = self._prefetch_queue.get(timeout=60)
                
                if batch is None:
                    break
                
                # Process batch
                with timed_operation(f"batch_{batch_index}", logger):
                    result = self.process_func(batch)
                    result.batch_index = batch_index
                
                progress.update(len(batch))
                
                # Clear batch frames to free memory
                for frame_info in batch:
                    frame_info.frame = None
                
                batch_index += 1
                yield result
                
                # Periodic garbage collection
                if batch_index % 10 == 0:
                    gc.collect()
        
        finally:
            self._stop_prefetch.set()
            generator.close()
            progress.finish()


# =============================================================================
# STREAMING COMPARATOR
# =============================================================================

class StreamingComparator:
    """
    Memory-efficient video comparator using streaming frame processing.
    """
    
    def __init__(self, config: StreamingConfig = None):
        """
        Initialize streaming comparator.
        
        Args:
            config: Streaming configuration
        """
        self.config = config or StreamingConfig()
        self._progressive_results: List[ProgressiveResult] = []
        self._callbacks: List[Callable[[ProgressiveResult], None]] = []
        
        # Accumulated metrics for each video
        self._v1_metrics: Dict[str, List[float]] = defaultdict(list)
        self._v2_metrics: Dict[str, List[float]] = defaultdict(list)
    
    def add_progressive_callback(self, callback: Callable[[ProgressiveResult], None]):
        """Add callback for progressive results"""
        self._callbacks.append(callback)
    
    def _notify_progressive(self, result: ProgressiveResult):
        """Notify callbacks of progressive result"""
        for callback in self._callbacks:
            try:
                callback(result)
            except Exception as e:
                logger.error(f"Progressive callback error: {e}")
    
    def _calculate_frame_metrics(self, frame: np.ndarray) -> Dict[str, float]:
        """Calculate metrics for a single frame"""
        metrics = {}
        
        try:
            # Convert to grayscale for some metrics
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Blur (Laplacian variance)
            laplacian = cv2.Laplacian(gray, cv2.CV_64F)
            metrics['blur'] = float(laplacian.var())
            
            # Noise estimation (high-frequency content)
            # Use Sobel for edge detection
            sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            metrics['edge_strength'] = float(np.sqrt(sobelx**2 + sobely**2).mean())
            
            # Brightness
            metrics['brightness'] = float(gray.mean())
            
            # Contrast
            metrics['contrast'] = float(gray.std())
            
            # Color saturation (in HSV)
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            metrics['saturation'] = float(hsv[:, :, 1].mean())
            
            # Detail/texture (local standard deviation)
            local_std = cv2.blur(gray.astype(np.float32), (5, 5))
            metrics['detail'] = float(local_std.std())
            
        except Exception as e:
            logger.error(f"Metric calculation error: {e}")
        
        return metrics
    
    def _process_frame_pair(
        self,
        frame1: FrameInfo,
        frame2: FrameInfo
    ) -> Dict[str, Any]:
        """Process a pair of frames and compare metrics"""
        result = {
            'frame_index': frame1.index,
            'v1_metrics': {},
            'v2_metrics': {},
            'differences': {}
        }
        
        if frame1.frame is not None:
            result['v1_metrics'] = self._calculate_frame_metrics(frame1.frame)
        
        if frame2.frame is not None:
            result['v2_metrics'] = self._calculate_frame_metrics(frame2.frame)
        
        # Calculate differences
        for key in result['v1_metrics']:
            if key in result['v2_metrics']:
                diff = result['v1_metrics'][key] - result['v2_metrics'][key]
                result['differences'][key] = diff
        
        return result
    
    def _check_checkpoint(
        self,
        frames_processed: int,
        total_frames: int
    ) -> Optional[ProgressiveResult]:
        """Check if we've reached a checkpoint and generate progressive result"""
        if not self.config.enable_progressive:
            return None
        
        percent = (frames_processed / total_frames) * 100
        
        for checkpoint in self.config.checkpoints:
            if percent >= checkpoint:
                # Check if we've already reported this checkpoint
                if any(r.checkpoint_percent == checkpoint for r in self._progressive_results):
                    continue
                
                # Generate progressive result
                result = self._generate_progressive_result(
                    checkpoint, frames_processed, total_frames
                )
                self._progressive_results.append(result)
                return result
        
        return None
    
    def _score_progressive_metrics(self) -> Tuple[Dict, int, int]:
        """Score current metrics and return axis_scores, v1_wins, v2_wins."""
        v1_wins = 0
        v2_wins = 0
        axis_scores = {}
        metrics_to_check = ['blur', 'detail', 'contrast', 'saturation']

        for metric in metrics_to_check:
            v1_values = self._v1_metrics.get(metric, [])
            v2_values = self._v2_metrics.get(metric, [])
            if not v1_values or not v2_values:
                continue
            v1_avg = np.mean(v1_values)
            v2_avg = np.mean(v2_values)
            winner = 'v1' if v1_avg > v2_avg else 'v2'
            axis_scores[metric] = {
                'v1': v1_avg, 'v2': v2_avg,
                'winner': winner, 'margin': abs(v1_avg - v2_avg)
            }
            if winner == 'v1':
                v1_wins += 1
            else:
                v2_wins += 1
        return axis_scores, v1_wins, v2_wins

    def _generate_progressive_result(
        self,
        checkpoint: int,
        frames_processed: int,
        total_frames: int
    ) -> ProgressiveResult:
        """Generate a progressive result at a checkpoint"""
        axis_scores, v1_total, v2_total = self._score_progressive_metrics()
        
        # Determine leader
        leader, confidence = self._determine_winner(v1_total, v2_total)
        if leader == 'video1':
            leader = "Video 1"
        elif leader == 'video2':
            leader = "Video 2"
        else:
            leader = "Tie"
        
        # Generate message
        if checkpoint < 100:
            if confidence >= self.config.early_winner_threshold and frames_processed >= self.config.min_frames_for_early:
                message = f"🏆 Early indication: {leader} leading with {confidence:.0f}% confidence"
            else:
                message = f"📊 {checkpoint}% complete: {leader} currently ahead ({confidence:.0f}%)"
        else:
            message = f"✅ Analysis complete: {leader} wins with {confidence:.0f}% confidence"
        
        return ProgressiveResult(
            checkpoint_percent=checkpoint,
            frames_analyzed=frames_processed,
            total_frames=total_frames,
            current_leader=leader,
            confidence=confidence,
            axis_scores=axis_scores,
            message=message
        )
    
    def compare_streaming(
        self,
        video1_path: str,
        video2_path: str,
        frame_indices: List[int] = None,
        progress_callback: Callable[[int, int, float, str], None] = None
    ) -> Dict[str, Any]:
        """
        Compare two videos using streaming frame processing.
        
        Args:
            video1_path: Path to first video
            video2_path: Path to second video
            frame_indices: Specific frame indices to analyze
            progress_callback: Progress callback function
        
        Returns:
            Comparison results dictionary
        """
        logger.info("Starting streaming comparison")
        logger.info(f"  Video 1: {Path(video1_path).name}")
        logger.info(f"  Video 2: {Path(video2_path).name}")
        
        # Reset state
        self._progressive_results.clear()
        self._v1_metrics.clear()
        self._v2_metrics.clear()
        
        # Initialize frame generators
        gen1 = VideoFrameGenerator(video1_path, frame_indices)
        gen2 = VideoFrameGenerator(video2_path, frame_indices)
        
        total_frames = min(gen1.total_frames, gen2.total_frames)
        
        # Progress tracking
        progress = ProgressTracker(total_frames, "Comparing videos", logger)
        if progress_callback:
            progress.add_callback(progress_callback)
        
        frame_results = []
        frames_processed = 0
        
        try:
            gen1.reset()
            gen2.reset()
            
            for frame1, frame2 in zip(gen1, gen2):
                # Process frame pair
                with timed_operation("frame_comparison"):
                    result = self._process_frame_pair(frame1, frame2)
                    frame_results.append(result)
                
                # Accumulate metrics
                for key, value in result['v1_metrics'].items():
                    self._v1_metrics[key].append(value)
                
                for key, value in result['v2_metrics'].items():
                    self._v2_metrics[key].append(value)
                
                frames_processed += 1
                progress.update(1)
                
                # Check for checkpoint
                checkpoint_result = self._check_checkpoint(frames_processed, total_frames)
                if checkpoint_result:
                    self._notify_progressive(checkpoint_result)
                    logger.info(checkpoint_result.message)
                
                # Clear frame data to free memory
                frame1.frame = None
                frame2.frame = None
                
                # Periodic GC
                if frames_processed % 20 == 0:
                    gc.collect()
        
        finally:
            gen1.close()
            gen2.close()
            progress.finish()
        
        # Generate final result
        final_result = self._generate_final_result(frame_results)
        final_result['progressive_results'] = [
            {
                'checkpoint': r.checkpoint_percent,
                'leader': r.current_leader,
                'confidence': r.confidence,
                'message': r.message
            }
            for r in self._progressive_results
        ]
        
        return final_result
    
    @staticmethod
    def _summarize_metrics(metrics: Dict[str, List[float]]) -> Dict[str, Dict[str, float]]:
        """Compute mean/std/min/max for each metric."""
        return {
            key: {
                'mean': float(np.mean(values)),
                'std': float(np.std(values)),
                'min': float(np.min(values)),
                'max': float(np.max(values))
            }
            for key, values in metrics.items()
        }

    @staticmethod
    def _determine_winner(v1_wins: int, v2_wins: int) -> Tuple[str, float]:
        """Determine winner and confidence from win counts."""
        total = v1_wins + v2_wins
        if v1_wins > v2_wins:
            confidence = (v1_wins / total) * 100 if total > 0 else 50
            return 'video1', confidence
        if v2_wins > v1_wins:
            confidence = (v2_wins / total) * 100 if total > 0 else 50
            return 'video2', confidence
        return 'tie', 50.0

    def _generate_final_result(self, frame_results: List[Dict]) -> Dict[str, Any]:
        """Generate final comparison result"""
        v1_summary = self._summarize_metrics(self._v1_metrics)
        v2_summary = self._summarize_metrics(self._v2_metrics)
        
        # Determine winner
        v1_wins = 0
        v2_wins = 0
        comparisons = {}
        
        for key in v1_summary:
            if key in v2_summary:
                v1_val = v1_summary[key]['mean']
                v2_val = v2_summary[key]['mean']
                
                # Higher is better for all metrics
                winner = 'v1' if v1_val > v2_val else 'v2'
                
                comparisons[key] = {
                    'v1': v1_val,
                    'v2': v2_val,
                    'winner': winner,
                    'difference': abs(v1_val - v2_val)
                }
                
                if winner == 'v1':
                    v1_wins += 1
                else:
                    v2_wins += 1
        
        final_winner, confidence = self._determine_winner(v1_wins, v2_wins)
        
        return {
            'winner': final_winner,
            'confidence': confidence,
            'frames_analyzed': len(frame_results),
            'video1_metrics': v1_summary,
            'video2_metrics': v2_summary,
            'metric_comparisons': comparisons,
            'timing': TimingStats().get_stats()
        }


# =============================================================================
# BATCH COMPARISON
# =============================================================================

class BatchVideoComparator:
    """
    Compare multiple videos in batch mode.
    """
    
    def __init__(self, config: StreamingConfig = None):
        self.config = config or StreamingConfig()
        self.comparator = StreamingComparator(config)
        self._results: Dict[str, Dict[str, Any]] = {}
    
    def compare_all(
        self,
        video_paths: List[str],
        reference_path: str = None,
        progress_callback: Callable[[str, int, int], None] = None
    ) -> Dict[str, Any]:
        """
        Compare all videos against each other or a reference.
        
        Args:
            video_paths: List of video file paths
            reference_path: Optional reference video (compare all against this)
            progress_callback: Callback(current_comparison, total_comparisons, pair_name)
        
        Returns:
            Dictionary with all comparison results
        """
        if reference_path:
            # Compare all against reference
            pairs = [(reference_path, path) for path in video_paths if path != reference_path]
        else:
            # All-vs-all comparison
            pairs = []
            for i, v1 in enumerate(video_paths):
                for v2 in video_paths[i+1:]:
                    pairs.append((v1, v2))
        
        total_pairs = len(pairs)
        results = {}
        rankings = {}
        
        logger.info(f"Starting batch comparison of {len(video_paths)} videos ({total_pairs} pairs)")
        
        for idx, (v1, v2) in enumerate(pairs):
            pair_name = f"{Path(v1).stem} vs {Path(v2).stem}"
            logger.info(f"Comparing {idx+1}/{total_pairs}: {pair_name}")
            
            if progress_callback:
                progress_callback(pair_name, idx + 1, total_pairs)
            
            try:
                result = self.comparator.compare_streaming(v1, v2)
                results[pair_name] = result
                
                # Update rankings
                winner = result['winner']
                if winner == 'video1':
                    rankings[v1] = rankings.get(v1, 0) + 1
                elif winner == 'video2':
                    rankings[v2] = rankings.get(v2, 0) + 1
                
            except Exception as e:
                logger.error(f"Failed to compare {pair_name}: {e}")
                results[pair_name] = {'error': str(e)}
        
        # Sort rankings
        sorted_rankings = sorted(rankings.items(), key=lambda x: x[1], reverse=True)
        
        return {
            'comparisons': results,
            'rankings': [
                {'video': Path(v).name, 'wins': w}
                for v, w in sorted_rankings
            ],
            'total_comparisons': total_pairs,
            'summary': self._generate_batch_summary(results, sorted_rankings)
        }
    
    def _generate_batch_summary(
        self,
        results: Dict[str, Dict],
        rankings: List[Tuple[str, int]]
    ) -> Dict[str, Any]:
        """Generate summary of batch comparison"""
        successful = sum(1 for r in results.values() if 'error' not in r)
        failed = len(results) - successful
        
        summary = {
            'successful_comparisons': successful,
            'failed_comparisons': failed,
            'best_video': Path(rankings[0][0]).name if rankings else None,
            'worst_video': Path(rankings[-1][0]).name if rankings else None,
        }
        
        return summary


# =============================================================================
# TEST
# =============================================================================

if __name__ == '__main__':
    from logging_config import setup_logging
    
    setup_logging(console_level=10)  # DEBUG
    
    print("Streaming Frame Processor Module")
    print("=" * 50)
    print("Features:")
    print("  - On-demand frame extraction")
    print("  - Batch processing with prefetching")
    print("  - Progress tracking with ETA")
    print("  - Progressive results at checkpoints")
    print("  - Batch comparison mode")
    print("\nClasses:")
    print("  - VideoFrameGenerator: Yield frames on demand")
    print("  - BatchProcessor: Process frames in batches")
    print("  - StreamingComparator: Memory-efficient comparison")
    print("  - BatchVideoComparator: Compare multiple videos")
