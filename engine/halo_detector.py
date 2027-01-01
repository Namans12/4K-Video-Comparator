"""
Halo Detection Module for Video Quality Analysis

Detects artificial sharpening halos (bright/dark rings around edges) that indicate
over-sharpened TV/web encodes vs cleaner, more faithful encodes.

A halo is overshoot: beside a strong edge the picture goes brighter than the bright plateau and darker
than the dark plateau before settling. It is measured directly: for a few thousand strong edges the
intensity profile across the edge is taken, the two plateaus 7-9 px away give the step height, and the
largest excursion beyond each plateau 2-6 px from the edge is expressed as a fraction of that step. The
MEDIAN over edges is the evidence (robust to grain and to the odd texture), so a clean encode reads near
0 and an unsharp-masked one rises with the amount of sharpening. Edges whose plateaus are not flat
(texture, not a step) are ignored.

(The earlier score counted Laplacian sign changes near edges and edge-profile symmetry; it read about
58/100 on every real video, higher on a blurred copy than on an over-sharpened one, so the axis it fed
could not discriminate anything.)

High halo scores should penalize the sharpness score.
"""

import cv2
import numpy as np
import logging
import warnings
from typing import Dict, List, Tuple, Optional, Any

# Suppress expected numpy warnings for correlation with zero stddev (uniform regions)
warnings.filterwarnings('ignore', message='invalid value encountered in divide')

from utils import get_video_bit_depth, downscale_for_analysis, is_valid_frame, eight_bit_scale


class HaloDetector:
    """Detects artificial sharpening halos in video frames with optional GPU acceleration."""
    
    def __init__(self, 
                 edge_threshold: float = 50.0,
                 halo_search_radius: int = 5,
                 gradient_reversal_threshold: float = 15.0,
                 use_gpu: bool = False):
        """
        Initialize halo detector.
        
        Args:
            edge_threshold: Minimum edge strength to consider
            halo_search_radius: Pixels to search around edges for halos
            gradient_reversal_threshold: Minimum intensity difference for halo detection
            use_gpu: Whether to use GPU acceleration (default False - CPU is faster at 720p)
        """
        self.edge_threshold = edge_threshold
        self.halo_search_radius = halo_search_radius
        self.gradient_reversal_threshold = gradient_reversal_threshold
        self.logger = logging.getLogger(__name__)
        self._bit_depth_cache = {}
        # NOTE: deliberately no shared random generator. A generator that advances across
        # calls makes a frame's halo score depend on how many frames were analysed before
        # it (A,B vs B,A differed by 0.2%, and the comparator calls this from a thread
        # pool). Edge sub-sampling is a pure function of the frame instead - see
        # _evenly_spaced_indices.
        
        # GPU acceleration setup
        self.use_gpu = use_gpu
        self.gpu_available = False
        self.gpu_scharr_x = None
        self.gpu_scharr_y = None
        self.gpu_laplacian = None
        self._init_gpu()
    
    def _init_gpu(self) -> None:
        """Initialize GPU filters for edge detection."""
        if not self.use_gpu:
            return
        
        try:
            if hasattr(cv2, 'cuda') and cv2.cuda.getCudaEnabledDeviceCount() > 0:
                # Create GPU Scharr filters for edge detection
                # Scharr is more accurate than Sobel for gradient calculation
                self.gpu_scharr_x = cv2.cuda.createSobelFilter(
                    cv2.CV_32F, cv2.CV_32F, 1, 0, ksize=-1
                )
                self.gpu_scharr_y = cv2.cuda.createSobelFilter(
                    cv2.CV_32F, cv2.CV_32F, 0, 1, ksize=-1
                )
                # Laplacian for gradient reversal detection
                # Note: CUDA Laplacian only supports ksize=1 or 3
                self.gpu_laplacian = cv2.cuda.createLaplacianFilter(
                    cv2.CV_32F, cv2.CV_32F, ksize=3
                )
                
                self.gpu_available = True
                self.logger.info("🚀 GPU halo detection: CUDA filters enabled")
        except Exception as e:
            self.logger.debug(f"GPU halo detection not available: {e}")
    
    @staticmethod
    def _evenly_spaced_indices(n: int, k: int) -> np.ndarray:
        """
        Deterministically pick ``k`` of ``n`` positions, evenly spread over 0..n-1.

        Edge positions come from np.nonzero, i.e. row-major order, so a constant stride
        samples the whole frame uniformly, needs no random state and returns the same
        indices for the same input every time (order- and thread-independent).
        """
        if k >= n:
            return np.arange(n, dtype=np.int64)
        if k <= 0:
            return np.arange(0, dtype=np.int64)
        return np.floor(np.arange(k, dtype=np.float64) * (n / float(k))).astype(np.int64)

    def _get_video_bit_depth(self, video_path: str) -> int:
        """
        Get bit depth of video using MediaInfo.
        Returns 8, 10, or 12.
        """
        if video_path in self._bit_depth_cache:
            return self._bit_depth_cache[video_path]
        
        depth = get_video_bit_depth(video_path)
        self._bit_depth_cache[video_path] = depth
        return depth
    
    def _downscale_for_analysis(self, frame: np.ndarray, target_h: int = 720,
                                 target_w: int = 1280, bit_depth: int = 8) -> np.ndarray:
        """Delegate to shared utility in utils.py."""
        return downscale_for_analysis(frame, target_h, target_w, bit_depth)
    
    def analyze_single_frame(self, frame: np.ndarray, bit_depth: int = 8) -> Dict[str, float]:
        """
        Analyze a single frame for sharpening halos.
        
        Args:
            frame: BGR or grayscale frame
            bit_depth: Video bit depth (8, 10, or 12) for HDR-aware processing
            
        Returns:
            Dictionary with halo metrics
        """
        if not is_valid_frame(frame):
            return {'halo_score': 0.0, 'gradient_reversals': 0.0, 'ring_intensity': 0.0,
                    'edge_symmetry': 1.0, 'is_over_sharpened': False, 'sharpness_penalty': 0.0}
        # Normalization factor for HDR content. Decided by dtype: the 2-D branch used to
        # scale *any* frame by 255/(2**bit_depth-1) when bit_depth > 8, so an 8-bit
        # grayscale frame from a 10-bit source was 4x too dark and edges fell under
        # the absolute Scharr threshold (halo_score collapsed to 0).
        scale_factor = eight_bit_scale(frame, bit_depth)

        # Convert to grayscale if needed
        if len(frame.shape) == 3:
            # HDR: Convert 16-bit BGR to grayscale and normalize
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
            gray = gray * scale_factor
        else:
            gray = frame.astype(np.float32) * scale_factor
        
        # Downscale large frames for speed (halos are visible at 720p)
        h, w = gray.shape[:2]
        if h > 720 or w > 1280:
            scale = min(720 / h, 1280 / w)
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        
        # 1. Detect edges using Scharr (more accurate than Sobel)
        edge_metrics = self._detect_edges(gray)
        
        # 2. Measure the overshoot beside those edges (the halo itself)
        overshoot = self._edge_overshoot(gray, edge_metrics)
        halo_score = self._overshoot_to_score(overshoot, edge_metrics['strong_edge_count'])

        return {
            'halo_score': halo_score,  # 0-100, higher = more halos
            'halo_severity': self._classify_halo_severity(halo_score),
            # (legacy key names, new meaning) median overshoot as a fraction of the edge step,
            # share of edges with > 8 % overshoot, share with overshoot on both sides of the edge
            'gradient_reversals': overshoot['median_overshoot'],
            'ring_intensity': overshoot['halo_edge_ratio'],
            'edge_symmetry': overshoot['both_sides_ratio'],
            'strong_edge_count': edge_metrics['strong_edge_count'],
            'is_over_sharpened': halo_score > 40,
            'sharpness_penalty': self._calculate_sharpness_penalty(halo_score)
        }
    
    def _detect_edges(self, gray: np.ndarray) -> Dict[str, Any]:
        """
        Detect edges using Scharr operator - GPU accelerated if available.
        
        Returns edge map, mask of strong edges, and edge positions.
        """
        # Try GPU edge detection first
        if self.gpu_available and self.gpu_scharr_x is not None:
            try:
                return self._detect_edges_gpu(gray)
            except Exception as e:
                self.logger.debug(f"GPU edge detection failed, using CPU: {e}")
        
        return self._detect_edges_cpu(gray)
    
    def _detect_edges_gpu(self, gray: np.ndarray) -> Dict[str, Any]:
        """
        GPU-accelerated edge detection using Scharr filters.
        """
        # Upload to GPU
        gray_32f = gray.astype(np.float32)
        gpu_gray = cv2.cuda_GpuMat()
        gpu_gray.upload(gray_32f)
        
        # Calculate Scharr gradients on GPU
        gpu_grad_x = self.gpu_scharr_x.apply(gpu_gray)
        gpu_grad_y = self.gpu_scharr_y.apply(gpu_gray)
        
        # Download gradients
        grad_x = gpu_grad_x.download()
        grad_y = gpu_grad_y.download()
        
        # Calculate magnitude (done on CPU as it's simple arithmetic)
        edge_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        
        # Normalize for display
        edge_magnitude_norm = cv2.normalize(edge_magnitude, None, 0, 255, cv2.NORM_MINMAX)
        
        # Threshold for strong edges
        absolute_edge_threshold = 500.0
        edge_mask = (edge_magnitude > absolute_edge_threshold).astype(np.uint8)
        
        if np.max(edge_magnitude) > 0:
            relative_threshold = max(absolute_edge_threshold, np.max(edge_magnitude) * 0.2)
            edge_mask_relative = (edge_magnitude > relative_threshold).astype(np.uint8)
            edge_mask = edge_mask & edge_mask_relative
        
        # Dilate slightly
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        edge_mask_dilated = cv2.dilate(edge_mask, kernel, iterations=1)
        
        # Get edge positions (subsample for efficiency)
        edge_positions = np.nonzero(edge_mask > 0)
        if len(edge_positions[0]) > 5000:
            indices = self._evenly_spaced_indices(len(edge_positions[0]), 5000)
            edge_positions = (edge_positions[0][indices], edge_positions[1][indices])
        
        return {
            'edge_magnitude': edge_magnitude,
            'edge_magnitude_norm': edge_magnitude_norm,
            'edge_mask': edge_mask,
            'edge_mask_dilated': edge_mask_dilated,
            'grad_x': grad_x,
            'grad_y': grad_y,
            'strong_edge_count': int(np.sum(edge_mask > 0)),
            'max_edge_magnitude': float(np.max(edge_magnitude)),
            'edge_positions': edge_positions,
            'gpu_accelerated': True
        }
    
    def _detect_edges_cpu(self, gray: np.ndarray) -> Dict[str, Any]:
        """
        Detect edges using Scharr operator for better accuracy.
        
        Returns edge map, mask of strong edges, and edge positions.
        """
        # Scharr gradients (more accurate than Sobel)
        grad_x = cv2.Scharr(gray, cv2.CV_32F, 1, 0)
        grad_y = cv2.Scharr(gray, cv2.CV_32F, 0, 1)
        
        # Edge magnitude (absolute values, not normalized)
        edge_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        
        # For normalized display
        edge_magnitude_norm = cv2.normalize(edge_magnitude, None, 0, 255, cv2.NORM_MINMAX)
        
        # Use absolute threshold for strong edges
        # Scharr gives ~16x Sobel values, so threshold ~800+ for real edges
        # (a true edge 0->255 gives Scharr magnitude ~4000)
        absolute_edge_threshold = 500.0  # Minimum edge magnitude for "real" edge
        edge_mask = (edge_magnitude > absolute_edge_threshold).astype(np.uint8)
        
        # Also require the normalized value to be above threshold
        # This catches edges even in low-contrast images
        if np.max(edge_magnitude) > 0:
            relative_threshold = max(absolute_edge_threshold, np.max(edge_magnitude) * 0.2)
            edge_mask_relative = (edge_magnitude > relative_threshold).astype(np.uint8)
            # Use the more restrictive mask
            edge_mask = edge_mask & edge_mask_relative
        
        # Dilate slightly to get edge regions
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        edge_mask_dilated = cv2.dilate(edge_mask, kernel, iterations=1)
        
        # Get edge positions (subsample for efficiency)
        edge_positions = np.nonzero(edge_mask > 0)
        # Subsample to max 5000 points
        if len(edge_positions[0]) > 5000:
            indices = self._evenly_spaced_indices(len(edge_positions[0]), 5000)
            edge_positions = (edge_positions[0][indices], edge_positions[1][indices])
        
        return {
            'edge_magnitude': edge_magnitude,
            'edge_magnitude_norm': edge_magnitude_norm,
            'edge_mask': edge_mask,
            'edge_mask_dilated': edge_mask_dilated,
            'grad_x': grad_x,
            'grad_y': grad_y,
            'strong_edge_count': int(np.sum(edge_mask > 0)),
            'max_edge_magnitude': float(np.max(edge_magnitude)),
            'edge_positions': edge_positions,
            'gpu_accelerated': False
        }
    
    # --- overshoot measurement -------------------------------------------------------------
    PROFILE_RADIUS = 10          # px each side of an edge that are sampled
    NEAR_ZONE = (2, 6)           # px from the edge where ringing is looked for
    FAR_ZONE = (7, 9)            # px from the edge that define the plateau on each side
    MIN_STEP = 25.0              # edge height (0-255) below which an edge is too weak to judge
    PLATEAU_FLATNESS = 0.30      # plateau samples may differ by at most this fraction of the step
    MAX_PROFILES = 2000          # edges profiled per frame (evenly spread, deterministic)
    MIN_PROFILES = 30            # fewer usable edges than this: nothing to judge
    HALO_EDGE_FRACTION = 0.08    # an edge "has a halo" when its overshoot exceeds this fraction of its step
    SCORE_PER_OVERSHOOT = 500.0  # median overshoot 0.20 (heavy unsharp masking) -> score 100

    @staticmethod
    def _empty_overshoot() -> Dict[str, float]:
        return {'median_overshoot': 0.0, 'halo_edge_ratio': 0.0, 'both_sides_ratio': 0.0, 'profiles': 0}

    def _edge_overshoot(self, gray: np.ndarray, edge_metrics: Dict[str, Any]) -> Dict[str, float]:
        """Overshoot beside strong edges as a fraction of the edge height (median over edges)."""
        ys, xs = edge_metrics['edge_positions']
        n = len(ys)
        if n == 0:
            return self._empty_overshoot()
        sel = self._evenly_spaced_indices(n, min(n, self.MAX_PROFILES))
        ys, xs = ys[sel], xs[sel]
        grad_x, grad_y = edge_metrics['grad_x'], edge_metrics['grad_y']
        gx, gy = grad_x[ys, xs], grad_y[ys, xs]
        horizontal = np.abs(gx) >= np.abs(gy)
        direction = np.where(horizontal, np.sign(gx), np.sign(gy))

        h, w = gray.shape[:2]
        r = self.PROFILE_RADIUS
        offs = np.arange(-r, r + 1)
        px = np.clip(xs[:, None] + offs[None, :] * horizontal[:, None], 0, w - 1)
        py = np.clip(ys[:, None] + offs[None, :] * (~horizontal)[:, None], 0, h - 1)
        prof = gray[py, px].astype(np.float32)
        prof = np.where((direction < 0)[:, None], prof[:, ::-1], prof)          # always low -> high

        f0, f1 = self.FAR_ZONE
        n0, n1 = self.NEAR_ZONE
        hi_far, lo_far = prof[:, r + f0:r + f1 + 1], prof[:, r - f1:r - f0 + 1]
        hi_plateau, lo_plateau = hi_far.mean(1), lo_far.mean(1)
        step = hi_plateau - lo_plateau
        flat = ((hi_far.max(1) - hi_far.min(1)) <= self.PLATEAU_FLATNESS * step) & \
               ((lo_far.max(1) - lo_far.min(1)) <= self.PLATEAU_FLATNESS * step)
        usable = (step >= self.MIN_STEP) & flat
        if int(usable.sum()) < self.MIN_PROFILES:
            return self._empty_overshoot()

        over = (prof[:, r + n0:r + n1 + 1].max(1) - hi_plateau)[usable] / step[usable]
        under = (lo_plateau - prof[:, r - n1:r - n0 + 1].min(1))[usable] / step[usable]
        per_edge = (over + under) / 2.0
        return {
            'median_overshoot': float(max(np.median(per_edge), 0.0)),
            'halo_edge_ratio': float(np.mean(per_edge > self.HALO_EDGE_FRACTION)),
            'both_sides_ratio': float(np.mean((over > self.HALO_EDGE_FRACTION / 2) & (under > self.HALO_EDGE_FRACTION / 2))),
            'profiles': int(usable.sum()),
        }

    def _overshoot_to_score(self, overshoot: Dict[str, float], edge_count: int = 0) -> float:
        """Map the median overshoot to 0-100 (higher = more halos)."""
        if edge_count < 100 or overshoot.get('profiles', 0) < self.MIN_PROFILES:
            return 0.0                      # no strong edges, no halos possible
        return float(min(max(overshoot['median_overshoot'] * self.SCORE_PER_OVERSHOOT, 0.0), 100.0))

    def _classify_halo_severity(self, halo_score: float) -> str:
        """Classify halo severity into categories."""
        if halo_score < 15:
            return 'minimal'      # Clean, no artificial sharpening
        elif halo_score < 30:
            return 'low'          # Minor halos, acceptable
        elif halo_score < 50:
            return 'moderate'     # Noticeable halos
        elif halo_score < 70:
            return 'high'         # Significant over-sharpening
        else:
            return 'severe'       # Heavily over-sharpened
    
    def _calculate_sharpness_penalty(self, halo_score: float) -> float:
        """
        Calculate penalty to apply to sharpness score.
        
        Returns a multiplier (0.0 to 1.0) to reduce sharpness score.
        High halo score = larger penalty.
        """
        if halo_score < 15:
            return 0.0  # No penalty for clean edges
        elif halo_score < 30:
            return 0.05  # 5% penalty
        elif halo_score < 50:
            return 0.15  # 15% penalty
        elif halo_score < 70:
            return 0.25  # 25% penalty
        else:
            return 0.35  # 35% penalty for severe halos
    
    def analyze_video_sequence(self, frames: List[np.ndarray], 
                                video_path: Optional[str] = None,
                                bit_depth: Optional[int] = None) -> Dict[str, float]:
        """
        Analyze a sequence of frames for halos.
        
        Args:
            frames: List of BGR frames
            video_path: Path to video for HDR detection (optional)
            bit_depth: Override bit depth (8, 10, or 12). If None, auto-detect
            
        Returns:
            Aggregated halo metrics
        """
        if not frames:
            return self._get_default_metrics()
        
        # Determine bit depth for HDR-aware processing
        if bit_depth is None:
            if video_path:
                bit_depth = self._get_video_bit_depth(video_path)
            else:
                bit_depth = 8
        
        all_metrics = []
        for frame in frames:
            try:
                # HDR-aware downscaling
                frame = self._downscale_for_analysis(frame, 720, 1280, bit_depth)
                metrics = self.analyze_single_frame(frame, bit_depth)
                all_metrics.append(metrics)
            except Exception as e:
                self.logger.warning(f"Error analyzing frame for halos: {e}")
                continue
        
        if not all_metrics:
            return self._get_default_metrics()
        
        # Aggregate metrics
        avg_halo_score = np.mean([m['halo_score'] for m in all_metrics])
        max_halo_score = np.max([m['halo_score'] for m in all_metrics])
        avg_reversals = np.mean([m['gradient_reversals'] for m in all_metrics])
        avg_ring_intensity = np.mean([m['ring_intensity'] for m in all_metrics])
        avg_symmetry = np.mean([m['edge_symmetry'] for m in all_metrics])
        
        # Count frames with significant halos
        over_sharpened_frames = sum(1 for m in all_metrics if m['is_over_sharpened'])
        over_sharpened_ratio = over_sharpened_frames / len(all_metrics)
        
        # Final classification based on average and consistency
        final_halo_score = avg_halo_score * 0.7 + max_halo_score * 0.3
        
        return {
            'halo_score': float(final_halo_score),
            'halo_severity': self._classify_halo_severity(final_halo_score),
            'gradient_reversals': float(avg_reversals),
            'ring_intensity': float(avg_ring_intensity),
            'edge_symmetry': float(avg_symmetry),
            'is_over_sharpened': final_halo_score > 40,
            'over_sharpened_ratio': float(over_sharpened_ratio),
            'sharpness_penalty': self._calculate_sharpness_penalty(final_halo_score),
            'frames_analyzed': len(all_metrics),
            'bit_depth': bit_depth
        }
    
    def _get_default_metrics(self) -> Dict[str, float]:
        """Return default metrics when analysis fails."""
        return {
            'halo_score': 0.0,
            'halo_severity': 'unknown',
            'gradient_reversals': 0.0,
            'ring_intensity': 0.0,
            'edge_symmetry': 0.0,
            'is_over_sharpened': False,
            'over_sharpened_ratio': 0.0,
            'sharpness_penalty': 0.0,
            'frames_analyzed': 0
        }


def test_halo_detector():
    """Test halo detector with synthetic images."""
    print("Testing HaloDetector...")
    
    detector = HaloDetector()
    
    # Test 1: Clean sharp edge (no halo)
    clean_edge = np.zeros((200, 200), dtype=np.uint8)
    clean_edge[:, 100:] = 200  # Sharp transition
    clean_result = detector.analyze_single_frame(clean_edge)
    print("\nClean sharp edge:")
    print(f"  Edge count: {clean_result['strong_edge_count']}")
    print(f"  Halo score: {clean_result['halo_score']:.1f}")
    print(f"  Severity: {clean_result['halo_severity']}")
    print(f"  Sharpness penalty: {clean_result['sharpness_penalty']:.2f}")
    
    # Test 2: Edge with artificial halo (overshoot/undershoot)
    halo_edge = np.zeros((200, 200), dtype=np.uint8)
    halo_edge[:, 100:] = 200
    # Add bright halo (overshoot) on dark side before edge
    halo_edge[:, 92:100] = 40  # Dark undershoot
    # Add dark halo (undershoot) on bright side after edge  
    halo_edge[:, 100:108] = 255  # Bright overshoot
    halo_result = detector.analyze_single_frame(halo_edge)
    print("\nEdge with artificial halo (overshoot/undershoot):")
    print(f"  Edge count: {halo_result['strong_edge_count']}")
    print(f"  Halo score: {halo_result['halo_score']:.1f}")
    print(f"  Severity: {halo_result['halo_severity']}")
    print(f"  Median edge overshoot: {halo_result['gradient_reversals']:.3f}")
    print(f"  Sharpness penalty: {halo_result['sharpness_penalty']:.2f}")
    
    # Test 3: Smooth gradient (no edges, no halos)
    gradient = np.zeros((200, 200), dtype=np.uint8)
    for i in range(200):
        gradient[:, i] = int(i * 1.275)  # Smooth gradient 0-255
    gradient_result = detector.analyze_single_frame(gradient)
    print("\nSmooth gradient (no strong edges):")
    print(f"  Edge count: {gradient_result['strong_edge_count']}")
    print(f"  Halo score: {gradient_result['halo_score']:.1f}")
    print(f"  Severity: {gradient_result['halo_severity']}")
    
    # Test 4: Uniform image (no content)
    uniform = np.ones((200, 200), dtype=np.uint8) * 128
    uniform_result = detector.analyze_single_frame(uniform)
    print("\nUniform image (no edges):")
    print(f"  Edge count: {uniform_result['strong_edge_count']}")
    print(f"  Halo score: {uniform_result['halo_score']:.1f}")
    print(f"  Severity: {uniform_result['halo_severity']}")
    
    # Verify expected behavior
    assert uniform_result['halo_score'] < 1e-9, "Uniform image should have 0 halo score"
    assert halo_result['halo_score'] > clean_result['halo_score'], "Halos should score higher than clean"
    
    print("\n✅ HaloDetector tests complete!")
    return True


if __name__ == "__main__":
    test_halo_detector()
