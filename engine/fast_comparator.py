#!/usr/bin/env python3
"""
Fast Matched-Frame Video Comparator

GPU-optimized direct frame comparison between aligned videos.
Compares 25 matched frame pairs on 12 quality metrics.

Usage:
    comparator = FastVideoComparator(video1_path, video2_path)
    results = comparator.compare()
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional, Callable
from dataclasses import dataclass
import logging
import time

# Try to import GPU acceleration
try:
    import cupy as cp
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False
    cp = None


@dataclass
class MetricResult:
    """Result of a single metric comparison"""
    name: str
    video1_value: float
    video2_value: float
    winner: str  # 'video1', 'video2', or 'tie'
    margin_percent: float  # How much better the winner is


@dataclass
class ComparisonResult:
    """Complete comparison results"""
    winner: str  # 'video1', 'video2', or 'tie'
    video1_wins: int
    video2_wins: int
    ties: int
    metrics: List[MetricResult]
    per_frame_results: List[Dict[str, MetricResult]]
    elapsed_seconds: float
    frames_compared: int


class FastVideoComparator:
    """
    Fast GPU-optimized video quality comparator.
    
    Aligns videos, extracts matched frame pairs, and compares
    quality metrics directly between corresponding frames.
    """
    
    def __init__(
        self,
        video1_path: str,
        video2_path: str,
        num_pairs: int = 25,
        progress_callback: Optional[Callable[[float, str], None]] = None,
        logger: Optional[logging.Logger] = None,
        skip_seconds: float = 120.0,
    ):
        """
        Initialize comparator.

        Args:
            video1_path: Path to first video
            video2_path: Path to second video
            num_pairs: Number of frame pairs to compare (default 25)
            progress_callback: Optional callback(percent, message)
            logger: Optional logger
            skip_seconds: intro/credits margin skipped at each end (CLI --skip-intro)
        """
        self.video1_path = Path(video1_path)
        self.video2_path = Path(video2_path)
        self.num_pairs = num_pairs
        self.skip_seconds = max(0.0, float(skip_seconds))
        self.progress_callback = progress_callback
        self.logger = logger or logging.getLogger(__name__)
        
        # GPU acceleration
        self.use_gpu = GPU_AVAILABLE
        if self.use_gpu:
            self.logger.info("🚀 GPU acceleration enabled (CuPy)")
        else:
            self.logger.info("⚙️ Using CPU (CuPy not available)")
    
    def _update_progress(self, percent: float, message: str):
        """Update progress if callback is set"""
        if self.progress_callback:
            self.progress_callback(percent, message)
    
    def compare(self) -> ComparisonResult:
        """
        Run full comparison between videos.
        
        Returns:
            ComparisonResult with winner and per-metric breakdown
        """
        start_time = time.time()
        self._update_progress(0, "Starting comparison...")
        
        # Step 1: Get video info and align
        self._update_progress(5, "Aligning videos...")
        alignment = self._align_videos()
        
        # Step 2: Extract matched frame pairs
        self._update_progress(15, "Extracting matched frames...")
        frame_pairs = self._extract_frame_pairs(alignment)
        
        if not frame_pairs:
            raise ValueError("Could not extract any matched frame pairs")
        
        self.logger.info(f"📊 Comparing {len(frame_pairs)} matched frame pairs")
        
        # Step 3: Compare each pair
        per_frame_results = []
        aggregated = {}  # metric_name -> {'v1': [], 'v2': []}
        
        for i, (frame1, frame2) in enumerate(frame_pairs):
            pct = 20 + int((i / len(frame_pairs)) * 70)
            self._update_progress(pct, f"Comparing frame {i+1}/{len(frame_pairs)}...")
            
            metrics = self._compare_frame_pair(frame1, frame2)
            per_frame_results.append(metrics)
            
            # Aggregate
            for name, result in metrics.items():
                if name not in aggregated:
                    aggregated[name] = {'v1': [], 'v2': []}
                aggregated[name]['v1'].append(result.video1_value)
                aggregated[name]['v2'].append(result.video2_value)
        
        # Step 4: Determine winners per metric
        self._update_progress(92, "Calculating results...")
        final_metrics = []
        v1_wins = 0
        v2_wins = 0
        ties = 0
        
        for name, values in aggregated.items():
            # Drop per-frame NaN/inf samples (metric not computable on that frame)
            v1_vals = [v for v in values['v1'] if np.isfinite(v)]
            v2_vals = [v for v in values['v2'] if np.isfinite(v)]
            if not v1_vals or not v2_vals:
                self.logger.warning(f"Metric '{name}' unavailable (no finite values) - excluded from the vote")
                continue
            v1_mean = np.mean(v1_vals)
            v2_mean = np.mean(v2_vals)

            # Determine winner based on metric type
            winner, margin = self._determine_metric_winner(name, v1_mean, v2_mean)
            
            if winner == 'video1':
                v1_wins += 1
            elif winner == 'video2':
                v2_wins += 1
            else:
                ties += 1
            
            final_metrics.append(MetricResult(
                name=name,
                video1_value=v1_mean,
                video2_value=v2_mean,
                winner=winner,
                margin_percent=margin
            ))
        
        # Overall winner
        if v1_wins > v2_wins:
            overall_winner = 'video1'
        elif v2_wins > v1_wins:
            overall_winner = 'video2'
        else:
            overall_winner = 'tie'
        
        elapsed = time.time() - start_time
        self._update_progress(100, f"Complete in {elapsed:.1f}s")
        
        self.logger.info(f"✅ Comparison complete: {overall_winner} wins ({v1_wins} vs {v2_wins})")
        
        return ComparisonResult(
            winner=overall_winner,
            video1_wins=v1_wins,
            video2_wins=v2_wins,
            ties=ties,
            metrics=final_metrics,
            per_frame_results=per_frame_results,
            elapsed_seconds=elapsed,
            frames_compared=len(frame_pairs)
        )
    
    def _align_videos(self) -> Dict[str, Any]:
        """
        Align videos by finding matching content positions.
        
        Returns:
            Alignment info with start/end frames for each video
        """
        cap1 = cv2.VideoCapture(str(self.video1_path))
        cap2 = cv2.VideoCapture(str(self.video2_path))
        
        try:
            total1 = int(cap1.get(cv2.CAP_PROP_FRAME_COUNT))
            total2 = int(cap2.get(cv2.CAP_PROP_FRAME_COUNT))
            fps1 = cap1.get(cv2.CAP_PROP_FPS) or 24.0
            fps2 = cap2.get(cv2.CAP_PROP_FPS) or 24.0
            
            # Skip intro/credits margins (default 2 minutes each)
            skip_seconds = self.skip_seconds
            skip_frames1 = int(skip_seconds * fps1)
            skip_frames2 = int(skip_seconds * fps2)
            
            # Handle short videos
            if total1 < skip_frames1 * 3:
                skip_frames1 = total1 // 10
            if total2 < skip_frames2 * 3:
                skip_frames2 = total2 // 10
            
            return {
                'video1_start': skip_frames1,
                'video1_end': total1 - skip_frames1,
                'video2_start': skip_frames2,
                'video2_end': total2 - skip_frames2,
                'fps1': fps1,
                'fps2': fps2,
                'total1': total1,
                'total2': total2
            }
        finally:
            cap1.release()
            cap2.release()
    
    def _extract_frame_pairs(
        self,
        alignment: Dict[str, Any]
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Extract matched frame pairs from both videos.
        
        Uses time-based matching to select frames from same timestamp.
        """
        cap1 = cv2.VideoCapture(str(self.video1_path))
        cap2 = cv2.VideoCapture(str(self.video2_path))
        
        try:
            # Calculate sample positions (as percentages through usable range)
            range1 = alignment['video1_end'] - alignment['video1_start']
            range2 = alignment['video2_end'] - alignment['video2_start']
            
            frame_pairs = []
            
            for i in range(self.num_pairs):
                # Get position as fraction (evenly spaced)
                frac = i / (self.num_pairs - 1) if self.num_pairs > 1 else 0.5
                
                # Calculate frame indices
                idx1 = int(alignment['video1_start'] + frac * range1)
                idx2 = int(alignment['video2_start'] + frac * range2)
                
                # Read frames
                cap1.set(cv2.CAP_PROP_POS_FRAMES, idx1)
                ret1, frame1 = cap1.read()
                
                cap2.set(cv2.CAP_PROP_POS_FRAMES, idx2)
                ret2, frame2 = cap2.read()
                
                if ret1 and ret2 and frame1 is not None and frame2 is not None:
                    # Downscale 4K to 1080p for faster analysis
                    different = frame1.shape != frame2.shape
                    frame1 = self._downscale_if_needed(frame1)
                    frame2 = self._downscale_if_needed(frame2)
                    if different and frame1.shape == frame2.shape:      # the reduction made them equal: the report says so
                        self.detail_size = self.detail_resized_from = (frame1.shape[1], frame1.shape[0])
                    frame_pairs.append((frame1, frame2))
            
            return frame_pairs
            
        finally:
            cap1.release()
            cap2.release()
    
    def _downscale_if_needed(
        self,
        frame: np.ndarray,
        max_height: int = 1080
    ) -> np.ndarray:
        """Downscale frame if larger than max height"""
        h, w = frame.shape[:2]
        if h > max_height:
            scale = max_height / h
            new_size = (int(w * scale), max_height)
            return cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)
        return frame
    
    def _compare_frame_pair(
        self,
        frame1: np.ndarray,
        frame2: np.ndarray
    ) -> Dict[str, MetricResult]:
        """
        Compare all metrics between a frame pair.
        
        Returns dict of metric_name -> MetricResult
        """
        results = {}
        
        # Convert to grayscale and other color spaces once
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        hsv1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2HSV)
        hsv2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2HSV)
        
        # Detail metrics (sharpness, edge density) depend directly on pixel count: the
        # same picture rendered at 720p vs 1080p scores very differently, and the
        # lower-resolution file would "win" or "lose" for resolution alone. Compare them
        # at the larger picture's size, as the enhanced comparator does. Noise,
        # blocking, banding etc. stay native: they describe each file's own codec grid.
        gray1_m, gray2_m = self._match_resolution(gray1, gray2)
        if gray1.shape != gray2.shape:
            self.detail_size = (gray1_m.shape[1], gray1_m.shape[0])
            resized = gray2 if gray1_m is gray1 else gray1
            self.detail_resized_from = (resized.shape[1], resized.shape[0])

        # 1. Sharpness (Laplacian variance) - Higher is better
        sharp1 = self._calc_sharpness(gray1_m)
        sharp2 = self._calc_sharpness(gray2_m)
        results['sharpness'] = self._make_result('sharpness', sharp1, sharp2, higher_better=True)
        
        # 2. Noise Level - Lower is better
        noise1 = self._calc_noise(gray1)
        noise2 = self._calc_noise(gray2)
        results['noise'] = self._make_result('noise', noise1, noise2, higher_better=False)
        
        # 3. Dynamic Range - Higher is better
        dr1 = self._calc_dynamic_range(gray1)
        dr2 = self._calc_dynamic_range(gray2)
        results['dynamic_range'] = self._make_result('dynamic_range', dr1, dr2, higher_better=True)
        
        # 4. Color Saturation - Higher is generally better (for HDR)
        sat1 = float(np.mean(hsv1[:, :, 1]))
        sat2 = float(np.mean(hsv2[:, :, 1]))
        results['saturation'] = self._make_result('saturation', sat1, sat2, higher_better=True)
        
        # 5. Shadow Detail (variance in dark pixels) - Higher is better
        shadow1 = self._calc_shadow_detail(gray1)
        shadow2 = self._calc_shadow_detail(gray2)
        results['shadow_detail'] = self._make_result('shadow_detail', shadow1, shadow2, higher_better=True)
        
        # 6. Highlight Detail (variance in bright pixels) - Higher is better
        highlight1 = self._calc_highlight_detail(gray1)
        highlight2 = self._calc_highlight_detail(gray2)
        results['highlight_detail'] = self._make_result('highlight_detail', highlight1, highlight2, higher_better=True)
        
        # 7. Banding (gradient uniformity) - Lower is better (less banding)
        banding1 = self._calc_banding(gray1)
        banding2 = self._calc_banding(gray2)
        results['banding'] = self._make_result('banding', banding1, banding2, higher_better=False)
        
        # 8. Blocking Artifacts - Lower is better
        blocking1 = self._calc_blocking(gray1)
        blocking2 = self._calc_blocking(gray2)
        results['blocking'] = self._make_result('blocking', blocking1, blocking2, higher_better=False)
        
        # 9. Edge Preservation (Sobel edge density) - Higher is better
        edge1 = self._calc_edge_density(gray1_m)
        edge2 = self._calc_edge_density(gray2_m)
        results['edge_preservation'] = self._make_result('edge_preservation', edge1, edge2, higher_better=True)
        
        # 10. Chroma Noise (in Cb/Cr channels) - Lower is better
        chroma1 = self._calc_chroma_noise(frame1)
        chroma2 = self._calc_chroma_noise(frame2)
        results['chroma_noise'] = self._make_result('chroma_noise', chroma1, chroma2, higher_better=False)
        
        # 11. Black Level (darker blacks = better for HDR) - Lower is better
        black1 = float(np.percentile(gray1, 1))
        black2 = float(np.percentile(gray2, 1))
        results['black_level'] = self._make_result('black_level', black1, black2, higher_better=False)
        
        # 12. White Clipping (less clipping = better) - Lower is better
        clip1 = float(np.sum(gray1 >= 254) / gray1.size * 100)
        clip2 = float(np.sum(gray2 >= 254) / gray2.size * 100)
        results['white_clipping'] = self._make_result('white_clipping', clip1, clip2, higher_better=False)
        
        return results
    
    @staticmethod
    def _match_resolution(
        gray1: np.ndarray,
        gray2: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Enlarge whichever frame has fewer pixels to the other's size (order preserved, equal sizes untouched)."""
        h1, w1 = gray1.shape[:2]
        h2, w2 = gray2.shape[:2]
        if (h1, w1) == (h2, w2):
            return gray1, gray2
        if h1 * w1 < h2 * w2:
            return cv2.resize(gray1, (w2, h2), interpolation=cv2.INTER_CUBIC), gray2
        return gray1, cv2.resize(gray2, (w1, h1), interpolation=cv2.INTER_CUBIC)

    def _make_result(
        self,
        name: str,
        v1: float,
        v2: float,
        higher_better: bool
    ) -> MetricResult:
        """Create MetricResult with winner determination"""
        if not (np.isfinite(v1) and np.isfinite(v2)):
            # NaN/inf = metric unavailable. Comparisons against NaN are all False, so it
            # used to fall through to an else branch and hand video 2 a win.
            return MetricResult(name=name, video1_value=v1, video2_value=v2,
                                winner='unavailable', margin_percent=0.0)
        if abs(v1 - v2) < 0.001:  # Essentially equal
            winner = 'tie'
            margin = 0.0
        elif higher_better:
            if v1 > v2:
                winner = 'video1'
                margin = ((v1 - v2) / max(v2, 0.001)) * 100
            else:
                winner = 'video2'
                margin = ((v2 - v1) / max(v1, 0.001)) * 100
        else:  # Lower is better
            if v1 < v2:
                winner = 'video1'
                margin = ((v2 - v1) / max(v1, 0.001)) * 100
            else:
                winner = 'video2'
                margin = ((v1 - v2) / max(v2, 0.001)) * 100
        
        return MetricResult(
            name=name,
            video1_value=v1,
            video2_value=v2,
            winner=winner,
            margin_percent=margin
        )
    
    def _determine_metric_winner(
        self,
        name: str,
        v1_mean: float,
        v2_mean: float
    ) -> Tuple[str, float]:
        """Determine winner for a metric (used in aggregation)"""
        # Metrics where HIGHER is better
        higher_better = {
            'sharpness', 'dynamic_range', 'saturation', 
            'shadow_detail', 'highlight_detail', 'edge_preservation'
        }
        
        # Metrics where LOWER is better
        lower_better = {
            'noise', 'banding', 'blocking', 'chroma_noise',
            'black_level', 'white_clipping'
        }
        
        if abs(v1_mean - v2_mean) < 0.001:
            return 'tie', 0.0
        
        if name in higher_better:
            if v1_mean > v2_mean:
                return 'video1', ((v1_mean - v2_mean) / max(v2_mean, 0.001)) * 100
            else:
                return 'video2', ((v2_mean - v1_mean) / max(v1_mean, 0.001)) * 100
        else:
            if v1_mean < v2_mean:
                return 'video1', ((v2_mean - v1_mean) / max(v1_mean, 0.001)) * 100
            else:
                return 'video2', ((v1_mean - v2_mean) / max(v2_mean, 0.001)) * 100
    
    # ==================== METRIC CALCULATION METHODS ====================
    
    def _calc_sharpness(self, gray: np.ndarray) -> float:
        """Calculate sharpness using Laplacian variance"""
        if self.use_gpu:
            try:
                gray_gpu = cp.asarray(gray)
                laplacian = cp.abs(cp.diff(gray_gpu, axis=0, n=2)).mean() + \
                           cp.abs(cp.diff(gray_gpu, axis=1, n=2)).mean()
                return float(laplacian.get())
            except Exception:
                pass
        
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        return float(np.var(laplacian))
    
    def _calc_noise(self, gray: np.ndarray) -> float:
        """Calculate noise using Median Absolute Deviation"""
        if self.use_gpu:
            try:
                gray_gpu = cp.asarray(gray.astype(np.float32))
                # High-pass filter approximation
                blurred = cp.ndarray(gray_gpu.shape, dtype=cp.float32)
                # Simple box blur
                kernel_size = 5
                for i in range(kernel_size):
                    for j in range(kernel_size):
                        if i == 0 and j == 0:
                            blurred = gray_gpu.copy()
                        else:
                            blurred += cp.roll(cp.roll(gray_gpu, i-2, axis=0), j-2, axis=1)
                blurred /= (kernel_size * kernel_size)
                noise = cp.abs(gray_gpu - blurred)
                return float(cp.median(noise).get())
            except Exception:
                pass
        
        # CPU: Use Laplacian for noise estimation
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        sigma = np.median(np.abs(laplacian)) * 1.4826
        return float(sigma)
    
    def _calc_dynamic_range(self, gray: np.ndarray) -> float:
        """Calculate dynamic range (P99 - P1)"""
        p1 = np.percentile(gray, 1)
        p99 = np.percentile(gray, 99)
        return float(p99 - p1)
    
    def _calc_shadow_detail(self, gray: np.ndarray) -> float:
        """Calculate variance in dark pixels (< 30)"""
        dark_pixels = gray[gray < 30]
        if len(dark_pixels) < 100:
            return 0.0
        return float(np.var(dark_pixels))
    
    def _calc_highlight_detail(self, gray: np.ndarray) -> float:
        """Calculate variance in bright pixels (> 225)"""
        bright_pixels = gray[gray > 225]
        if len(bright_pixels) < 100:
            return 0.0
        return float(np.var(bright_pixels))
    
    def _calc_banding(self, gray: np.ndarray) -> float:
        """Calculate banding score (gradient uniformity issues)"""
        # Sample for speed
        sample = gray[::4, ::4]
        grad_x = np.abs(np.diff(sample.astype(float), axis=1))
        grad_y = np.abs(np.diff(sample.astype(float), axis=0))
        
        # Banding shows as sudden gradient jumps
        threshold = 10
        banding_x = np.sum(grad_x > threshold) / grad_x.size
        banding_y = np.sum(grad_y > threshold) / grad_y.size
        
        return float((banding_x + banding_y) / 2 * 100)
    
    def _calc_blocking(self, gray: np.ndarray) -> float:
        """Calculate DCT blocking artifacts"""
        h, w = gray.shape
        block_size = 8
        
        # Ensure dimensions are compatible with block size
        # Crop to nearest multiple of block_size
        h_crop = (h // block_size) * block_size
        w_crop = (w // block_size) * block_size
        
        if h_crop < block_size * 2 or w_crop < block_size * 2:
            return 0.0  # Frame too small
        
        gray_crop = gray[:h_crop, :w_crop]
        
        # Sample vertical block boundaries (columns at 8, 16, 24, ...)
        # Compare pixel at block boundary vs pixel just before
        v_boundary = gray_crop[:, block_size::block_size].astype(float)
        v_before = gray_crop[:, block_size-1:w_crop-1:block_size].astype(float)
        
        # Ensure same shape
        min_cols = min(v_boundary.shape[1], v_before.shape[1])
        v_edges = np.abs(v_boundary[:, :min_cols] - v_before[:, :min_cols])
        
        # Sample horizontal block boundaries (rows at 8, 16, 24, ...)
        h_boundary = gray_crop[block_size::block_size, :].astype(float)
        h_before = gray_crop[block_size-1:h_crop-1:block_size, :].astype(float)
        
        # Ensure same shape
        min_rows = min(h_boundary.shape[0], h_before.shape[0])
        h_edges = np.abs(h_boundary[:min_rows, :] - h_before[:min_rows, :])
        
        return float((np.mean(v_edges) + np.mean(h_edges)) / 2)
    
    def _calc_edge_density(self, gray: np.ndarray) -> float:
        """Calculate edge density using Sobel"""
        if self.use_gpu:
            try:
                gray_gpu = cp.asarray(gray.astype(np.float32))
                # Simple Sobel approximation
                sobel_x = cp.abs(cp.diff(gray_gpu, axis=1))
                sobel_y = cp.abs(cp.diff(gray_gpu, axis=0))
                return float((cp.mean(sobel_x) + cp.mean(sobel_y)).get())
            except Exception:
                pass
        
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
        return float(np.mean(magnitude))
    
    def _calc_chroma_noise(self, frame: np.ndarray) -> float:
        """Calculate noise in chroma channels (Cb/Cr)"""
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        cr = ycrcb[:, :, 1].astype(float)
        cb = ycrcb[:, :, 2].astype(float)
        
        # High-frequency content in chroma = noise
        cr_noise = np.std(np.diff(cr, axis=0)) + np.std(np.diff(cr, axis=1))
        cb_noise = np.std(np.diff(cb, axis=0)) + np.std(np.diff(cb, axis=1))
        
        return float((cr_noise + cb_noise) / 2)


# ==================== CONVENIENCE FUNCTION ====================

def compare_videos_fast(
    video1_path: str,
    video2_path: str,
    num_pairs: int = 25,
    progress_callback: Optional[Callable[[float, str], None]] = None
) -> ComparisonResult:
    """
    Quick comparison between two videos.
    
    Args:
        video1_path: Path to first video
        video2_path: Path to second video
        num_pairs: Number of frame pairs to compare
        progress_callback: Optional progress callback
        
    Returns:
        ComparisonResult with winner and metrics
    """
    comparator = FastVideoComparator(
        video1_path, video2_path, 
        num_pairs=num_pairs,
        progress_callback=progress_callback
    )
    return comparator.compare()


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) < 3:
        print("Usage: python fast_comparator.py <video1> <video2>")
        sys.exit(1)
    
    logging.basicConfig(level=logging.INFO)
    
    result = compare_videos_fast(sys.argv[1], sys.argv[2])
    
    print(f"\n{'='*60}")
    print(f"WINNER: {result.winner.upper()}")
    print(f"Video 1 wins: {result.video1_wins} | Video 2 wins: {result.video2_wins} | Ties: {result.ties}")
    print(f"Time: {result.elapsed_seconds:.1f}s | Frames compared: {result.frames_compared}")
    print(f"{'='*60}")
    
    print("\nPer-Metric Results:")
    for m in result.metrics:
        winner_str = "🏆" if m.winner != 'tie' else "="
        print(f"  {m.name:20s}: V1={m.video1_value:.2f}, V2={m.video2_value:.2f} → {m.winner} {winner_str}")
