#!/usr/bin/env python3
"""
No-Reference Image Quality Assessment (NR-IQA) Metrics
Implements PIQE (primary), BRISQUE (secondary), and NIQE (informational)

Scoring Strategy:
- PIQE: Primary metric - stable across HDR content, block-based analysis
- BRISQUE: Secondary sanity check - natural scene statistics
- NIQE: Informational only - too unstable for cinematic content ranking

Final Score = 0.6 * PIQE_quality + 0.4 * BRISQUE_quality
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any
import logging
from scipy.ndimage import gaussian_filter
from scipy.special import gamma
import subprocess
import json
import urllib.error
import urllib.request

from utils import get_video_bit_depth, downscale_for_analysis, is_valid_frame, eight_bit_scale


class NRIQAMetrics:
    """
    No-Reference Image Quality Assessment
    
    Primary: PIQE (Perception-based Image Quality Evaluator)
    - More stable for HDR content
    - Block-based local quality analysis
    - Handles high dynamic range better
    
    Secondary: BRISQUE (Blind/Referenceless Image Spatial Quality Evaluator)
    - Natural scene statistics based
    - Good for detecting unnatural artifacts
    
    Informational: NIQE (Natural Image Quality Evaluator)  
    - Shown but not used for ranking (unstable for cinematic content)
    """
    
    # BRISQUE model URLs from OpenCV contrib
    BRISQUE_MODEL_URL = "https://raw.githubusercontent.com/opencv/opencv_contrib/master/modules/quality/samples/brisque_model_live.yml"
    BRISQUE_RANGE_URL = "https://raw.githubusercontent.com/opencv/opencv_contrib/master/modules/quality/samples/brisque_range_live.yml"
    
    def __init__(self, logger: Optional[logging.Logger] = None, model_dir: Optional[Path] = None,
                 use_gpu: bool = False):
        """
        Initialize NR-IQA metrics
        
        Args:
            logger: Optional logger instance
            model_dir: Directory to store model files
            use_gpu: Whether to use GPU acceleration (default False - CPU is faster at 720p)
        """
        self.logger = logger or logging.getLogger(__name__)
        self.model_dir = model_dir or Path(__file__).parent / "models"
        self.model_dir.mkdir(exist_ok=True)
        
        self.brisque_model_path = self.model_dir / "brisque_model_live.yml"
        self.brisque_range_path = self.model_dir / "brisque_range_live.yml"
        
        self.brisque_available = False
        self._initialize_brisque()
        
        # Cache for video bit depths
        self._bit_depth_cache = {}
        
        # GPU acceleration setup
        self.use_gpu = use_gpu
        self.gpu_available = False
        self.gpu_sobel_x = None
        self.gpu_sobel_y = None
        self.gpu_gaussian = None
        self._init_gpu()
    
    def _init_gpu(self) -> None:
        """Initialize GPU filters for NR-IQA calculations."""
        if not self.use_gpu:
            return
        
        try:
            if hasattr(cv2, 'cuda') and cv2.cuda.getCudaEnabledDeviceCount() > 0:
                # Create GPU Sobel filters for PIQE spatial activity
                # Note: CUDA only supports CV_8U/CV_16U/CV_32F, using CV_32F
                self.gpu_sobel_x = cv2.cuda.createSobelFilter(
                    cv2.CV_32F, cv2.CV_32F, 1, 0, ksize=3
                )
                self.gpu_sobel_y = cv2.cuda.createSobelFilter(
                    cv2.CV_32F, cv2.CV_32F, 0, 1, ksize=3
                )
                
                # Create GPU Gaussian filter for BRISQUE
                self.gpu_gaussian = cv2.cuda.createGaussianFilter(
                    cv2.CV_32F, cv2.CV_32F, (7, 7), 1.16666
                )
                
                self.gpu_available = True
                self.logger.info("🚀 GPU NR-IQA: CUDA Sobel/Gaussian")
        except Exception as e:
            self.logger.debug(f"GPU NR-IQA not available: {e}")
            self.gpu_available = False
    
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
    
    def _download_file(self, url: str, dest: Path) -> bool:
        """Download a file from URL with timeout"""
        try:
            self.logger.info(f"Downloading {dest.name}...")
            # urlretrieve doesn't reliably enforce timeouts; use urlopen instead.
            req = urllib.request.Request(url, headers={'User-Agent': 'VideoComparator/1.0'})
            with urllib.request.urlopen(req, timeout=20) as resp:
                if resp.status and int(resp.status) >= 400:
                    raise urllib.error.URLError(f"HTTP {resp.status}")
                with open(dest, 'wb') as f:
                    f.write(resp.read())
            return True
        except urllib.error.URLError as e:
            self.logger.warning(f"Network error downloading {url}: {e}")
            return False
        except Exception as e:
            self.logger.warning(f"Failed to download {url}: {e}")
            # Clean up partial download if exists
            if dest.exists():
                try:
                    dest.unlink()
                except Exception:
                    pass
            return False
    
    def _initialize_brisque(self) -> None:
        """Initialize BRISQUE with model files"""
        try:
            # Download model files if not present
            if not self.brisque_model_path.exists():
                if not self._download_file(self.BRISQUE_MODEL_URL, self.brisque_model_path):
                    return
            
            if not self.brisque_range_path.exists():
                if not self._download_file(self.BRISQUE_RANGE_URL, self.brisque_range_path):
                    return
            
            self.brisque_available = True
            self.logger.info("✓ PIQE/BRISQUE/NIQE metrics initialized")
            
        except Exception as e:
            self.logger.warning(f"BRISQUE initialization failed: {e}")
            self.brisque_available = False

    # =========================================================================
    # PIQE - PRIMARY METRIC (Stable for HDR)
    # =========================================================================
    
    @staticmethod
    def _piqe_prepare_grayscale(frame: np.ndarray, bit_depth: int) -> np.ndarray:
        """Convert frame to grayscale float64, normalizing HDR if needed."""
        # Scale by the array's dtype, not by the bit_depth label: an 8-bit array coming
        # from a 10-bit source is already on the 0-255 scale (scaling it by 255/1023
        # made every pixel 4x too dark and drove PIQE to its ceiling).
        scale_factor = eight_bit_scale(frame, bit_depth)

        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float64) * scale_factor
        else:
            gray = frame.astype(np.float64) * scale_factor
        return gray

    @staticmethod
    def _piqe_downscale_if_needed(gray: np.ndarray) -> np.ndarray:
        """Downscale to 720p for speed while maintaining quality assessment accuracy."""
        h, w = gray.shape[:2]
        if h > 720 or w > 1280:
            scale = min(720 / h, 1280 / w)
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return gray

    def _piqe_analyze_blocks(self, gray: np.ndarray, gradient_magnitude: np.ndarray,
                              block_size: int, n_blocks_h: int, n_blocks_w: int):
        """Analyze blocks for variance, spatial activity, and boundary distortion."""
        block_variances = []
        block_activities = []
        distortion_scores = []

        for i in range(n_blocks_h):
            for j in range(n_blocks_w):
                y1, y2 = i * block_size, (i + 1) * block_size
                x1, x2 = j * block_size, (j + 1) * block_size
                block = gray[y1:y2, x1:x2]

                variance = np.var(block)
                block_variances.append(variance)
                block_activities.append(np.mean(gradient_magnitude[y1:y2, x1:x2]))

                if variance > 10:
                    if i > 0:
                        top_block = gray[(i - 1) * block_size:i * block_size, x1:x2]
                        distortion_scores.append(np.abs(block[0, :] - top_block[-1, :]).mean())
                    if j > 0:
                        left_block = gray[y1:y2, (j - 1) * block_size:j * block_size]
                        distortion_scores.append(np.abs(block[:, 0] - left_block[:, -1]).mean())

        return np.array(block_variances), np.array(block_activities), distortion_scores

    @staticmethod
    def _piqe_compute_score(variances: np.ndarray, activities: np.ndarray,
                             distortion_scores: list) -> float:
        """Compute PIQE score from block statistics."""
        high_activity_threshold = np.percentile(activities, 75)
        low_activity_threshold = np.percentile(activities, 25)
        high_activity_blocks = activities > high_activity_threshold
        low_activity_blocks = activities < low_activity_threshold

        # Variance consistency in high-activity regions
        if np.sum(high_activity_blocks) > 0:
            high_var = variances[high_activity_blocks]
            var_consistency = np.std(high_var) / (np.mean(high_var) + 1e-10)
        else:
            var_consistency = 0.5

        blockiness = np.mean(distortion_scores) if distortion_scores else 0

        mean_activity = np.mean(activities)
        activity_score = abs(mean_activity - 30) / 30

        if np.sum(low_activity_blocks) > 0:
            noise_estimate = np.mean(variances[low_activity_blocks])
        else:
            noise_estimate = 5

        piqe_score = (
            20 * min(var_consistency, 2.0) +
            15 * min(blockiness / 10, 4.0) +
            15 * min(activity_score, 2.0) +
            10 * min(noise_estimate / 50, 4.0)
        )
        return float(np.clip(piqe_score, 0, 100))

    def calculate_piqe(self, frame: np.ndarray, bit_depth: int = 8) -> float:
        """
        Calculate PIQE (Perception-based Image Quality Evaluator) score
        
        PIQE is the PRIMARY metric - more stable for HDR/cinematic content
        Uses block-based analysis of local variance and distortion
        
        PIQE scores range from 0-100:
        - 0-20: Excellent quality
        - 20-40: Good quality  
        - 40-60: Fair quality
        - 60-80: Poor quality
        - 80-100: Bad quality
        
        Args:
            frame: BGR or grayscale image
            bit_depth: Video bit depth (8, 10, or 12) for HDR-aware processing
            
        Returns:
            PIQE score (lower is better)
        """
        try:
            if not is_valid_frame(frame):
                return 100.0

            gray = self._piqe_prepare_grayscale(frame, bit_depth)
            gray = self._piqe_downscale_if_needed(gray)

            h, w = gray.shape
            block_size = 16
            n_blocks_h = h // block_size
            n_blocks_w = w // block_size

            if n_blocks_h < 2 or n_blocks_w < 2:
                return 50.0

            gx_full, gy_full = self._compute_sobel_gradients(gray)
            gradient_magnitude = np.sqrt(gx_full**2 + gy_full**2)

            variances, activities, distortion_scores = self._piqe_analyze_blocks(
                gray, gradient_magnitude, block_size, n_blocks_h, n_blocks_w
            )

            return self._piqe_compute_score(variances, activities, distortion_scores)

        except Exception as e:
            self.logger.debug(f"PIQE calculation failed: {e}")
            return 50.0

    def _compute_sobel_gradients(self, gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute Sobel gradients on full image (GPU-accelerated if available)."""
        if self.gpu_available and self.gpu_sobel_x is not None:
            return self._compute_sobel_gradients_gpu(gray)
        return self._compute_sobel_gradients_cpu(gray)
    
    def _compute_sobel_gradients_gpu(self, gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """GPU-accelerated Sobel gradient computation."""
        try:
            # Upload to GPU (convert to float32 for CUDA)
            gpu_gray = cv2.cuda_GpuMat()
            gpu_gray.upload(gray.astype(np.float32))
            
            # Compute gradients on GPU
            gpu_gx = cv2.cuda_GpuMat()
            gpu_gy = cv2.cuda_GpuMat()
            self.gpu_sobel_x.apply(gpu_gray, gpu_gx)
            self.gpu_sobel_y.apply(gpu_gray, gpu_gy)
            
            # Download results (convert back to float64 for consistency)
            gx = gpu_gx.download().astype(np.float64)
            gy = gpu_gy.download().astype(np.float64)
            
            return gx, gy
        except Exception:
            return self._compute_sobel_gradients_cpu(gray)
    
    def _compute_sobel_gradients_cpu(self, gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """CPU Sobel gradient computation."""
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        return gx, gy

    # =========================================================================
    # BRISQUE - SECONDARY METRIC (Sanity Check)
    # =========================================================================
    
    def calculate_brisque(self, frame: np.ndarray, bit_depth: int = 8) -> float:
        """
        Calculate BRISQUE score for a frame (SECONDARY metric)
        
        BRISQUE uses natural scene statistics - good for detecting
        unnatural artifacts but can be sensitive to HDR content
        
        BRISQUE scores typically range from 0-100:
        - 0-20: Excellent quality
        - 20-40: Good quality
        - 40-60: Fair quality
        - 60-80: Poor quality
        - 80-100: Bad quality
        
        Args:
            frame: BGR image
            bit_depth: Video bit depth (8, 10, or 12) for HDR-aware processing
            
        Returns:
            BRISQUE score (lower is better)
        """
        try:
            # Ensure we have a color image (BRISQUE works on color)
            if len(frame.shape) == 2:
                img = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            else:
                img = frame.copy()
            
            # For HDR content, normalize to 8-bit for BRISQUE (it expects 8-bit)
            if bit_depth > 8 and img.dtype == np.uint16:
                # Native-range uint16 (0..2**bit_depth-1) -> 0..255. This used to divide
                # by 257 (16-bit full scale), which crushed 10-bit data to 0..4.
                img = np.clip(np.round(img * eight_bit_scale(img, bit_depth)), 0, 255).astype(np.uint8)
            
            # Downscale to 720p for speed
            h, w = img.shape[:2]
            if h > 720 or w > 1280:
                scale = min(720/h, 1280/w)
                img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            
            # Use OpenCV BRISQUE if available
            if self.brisque_model_path.exists() and self.brisque_range_path.exists():
                try:
                    score = cv2.quality.QualityBRISQUE_compute(
                        img,
                        str(self.brisque_model_path),
                        str(self.brisque_range_path)
                    )
                    return float(score[0]) if isinstance(score, (tuple, list, np.ndarray)) else float(score)
                except Exception:
                    pass
            
            # Fallback to custom implementation
            return self._calculate_brisque_fallback(frame, bit_depth)
            
        except Exception as e:
            self.logger.debug(f"BRISQUE compute failed: {e}")
            return self._calculate_brisque_fallback(frame, bit_depth)
    
    def _calculate_brisque_fallback(self, frame: np.ndarray, bit_depth: int = 8) -> float:
        """Fallback BRISQUE using natural scene statistics"""
        try:
            # Bit depth scaling for HDR normalization (by dtype, see _piqe_prepare_grayscale)
            scale_factor = eight_bit_scale(frame, bit_depth)

            if len(frame.shape) == 3:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float64)
            else:
                gray = frame.astype(np.float64)

            # Normalize HDR to 8-bit equivalent range
            gray = gray * scale_factor
            
            h, w = gray.shape[:2]
            if h > 720 or w > 1280:
                scale = min(720/h, 1280/w)
                gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            
            # Compute MSCN coefficients
            mscn = self._compute_mscn(gray)
            
            # Estimate GGD parameters
            alpha, sigma_sq = self._estimate_ggd_params(mscn.flatten())
            
            # Natural images have alpha ≈ 0.2-0.5
            alpha_deviation = abs(alpha - 0.35) / 0.35
            
            quality_score = 30 + alpha_deviation * 40 + (1 - min(sigma_sq, 1)) * 30
            
            return float(np.clip(quality_score, 0, 100))
            
        except Exception:
            return 50.0

    # =========================================================================
    # NIQE - INFORMATIONAL ONLY (Not used for ranking)
    # =========================================================================
    
    def calculate_niqe(self, frame: np.ndarray, bit_depth: int = 8) -> float:
        """
        Calculate NIQE score (INFORMATIONAL ONLY - not used for ranking)
        
        NIQE is unstable for cinematic/HDR content - shown for reference only
        
        Args:
            frame: BGR image
            bit_depth: Video bit depth (8, 10, or 12) for HDR-aware processing
            
        Returns:
            NIQE score (lower is better, 0-15 range)
        """
        try:
            # Full-scale code value for normalisation. uint8 frames are always 0-255,
            # whatever the source's bit depth (dividing them by 1023 made 10-bit
            # sources look 4x too dark and silently skipped most patches).
            max_val = 255.0 if frame.dtype == np.uint8 else (2 ** bit_depth) - 1

            if len(frame.shape) == 3:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float64)
            else:
                gray = frame.astype(np.float64)
            
            h, w = gray.shape[:2]
            if h > 720 or w > 1280:
                scale = min(720/h, 1280/w)
                gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            
            # Normalize to 0-1 range based on bit depth
            gray = gray / max_val
            
            patch_size = 96
            stride = 48
            
            all_features = []
            h, w = gray.shape
            
            for i in range(0, h - patch_size + 1, stride):
                for j in range(0, w - patch_size + 1, stride):
                    patch = gray[i:i+patch_size, j:j+patch_size]
                    
                    if np.var(patch) < 0.001:
                        continue
                    
                    mscn = self._compute_mscn(patch * 255, kernel_size=7)
                    alpha, sigma_sq = self._estimate_ggd_params(mscn.flatten())
                    all_features.append([alpha, sigma_sq])
            
            if len(all_features) < 5:
                return 5.0
            
            features = np.array(all_features)
            mean_alpha = np.mean(features[:, 0])
            
            ref_alpha = 0.35
            if mean_alpha > 1.0:
                alpha_dev = min(np.log(mean_alpha / ref_alpha + 1), 3.0)
            else:
                alpha_dev = abs(mean_alpha - ref_alpha) / ref_alpha
            
            niqe_score = 2.0 + alpha_dev * 4
            
            return float(np.clip(niqe_score, 0, 15))
            
        except Exception:
            return 5.0

    # =========================================================================
    # Helper Methods
    # =========================================================================
    
    def _compute_mscn(self, gray: np.ndarray, kernel_size: int = 7) -> np.ndarray:
        """Compute Mean Subtracted Contrast Normalized coefficients"""
        C = 1.0
        mu = gaussian_filter(gray, sigma=kernel_size/6)
        mu_sq = gaussian_filter(gray**2, sigma=kernel_size/6)
        sigma = np.sqrt(np.abs(mu_sq - mu**2)) + C
        return (gray - mu) / sigma
    
    def _estimate_ggd_params(self, x: np.ndarray) -> Tuple[float, float]:
        """Estimate Generalized Gaussian Distribution parameters"""
        x = x[np.isfinite(x)]
        x = x[x != 0]
        
        if len(x) < 10:
            return 0.5, 1.0
        
        sigma_sq = np.var(x)
        mean_abs = np.mean(np.abs(x))
        
        if mean_abs < 1e-10:
            return 0.5, float(sigma_sq)
        
        rho = sigma_sq / (mean_abs ** 2)
        
        gamma_vals = np.arange(0.03, 10, 0.001)
        r_vals = (gamma(1/gamma_vals) * gamma(3/gamma_vals)) / (gamma(2/gamma_vals) ** 2)
        
        idx = np.argmin(np.abs(r_vals - rho))
        alpha = gamma_vals[idx]
        
        return float(alpha), float(sigma_sq)

    # =========================================================================
    # Combined Quality Assessment
    # =========================================================================
    
    def calculate_perceptual_quality(self, frame: np.ndarray, bit_depth: int = 8) -> Dict[str, float]:
        """
        Calculate comprehensive perceptual quality metrics
        
        Uses weighted combination:
        final_score = 0.6 * PIQE_quality + 0.4 * BRISQUE_quality
        
        NIQE is calculated but NOT used for ranking (informational only)
        
        Args:
            frame: BGR image
            bit_depth: Video bit depth (8, 10, or 12) for HDR-aware processing
            
        Returns:
            Dictionary with all quality metrics
        """
        # Calculate all three metrics with HDR-awareness
        piqe = self.calculate_piqe(frame, bit_depth)
        brisque = self.calculate_brisque(frame, bit_depth)
        niqe = self.calculate_niqe(frame, bit_depth)  # Informational only
        
        # Convert to quality scores (0-100, higher = better)
        piqe_quality = max(0, 100 - piqe)
        brisque_quality = max(0, 100 - brisque)
        
        # Weighted combination: 60% PIQE, 40% BRISQUE
        # NIQE is NOT included in the final score
        perceptual_quality = 0.6 * piqe_quality + 0.4 * brisque_quality
        
        return {
            'piqe': piqe,                              # Primary (lower=better)
            'brisque': brisque,                        # Secondary (lower=better)
            'niqe': niqe,                              # Informational only (lower=better)
            'piqe_quality': piqe_quality,              # 0-100 (higher=better)
            'brisque_quality': brisque_quality,        # 0-100 (higher=better)
            'perceptual_quality': perceptual_quality   # Final weighted score (higher=better)
        }
    
    def analyze_video_quality(
        self,
        frames: List[np.ndarray],
        downscale_4k: bool = True,
        video_path: Optional[str] = None,
        bit_depth: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Analyze perceptual quality across multiple frames
        
        Args:
            frames: List of BGR frames
            downscale_4k: Whether to downscale 4K frames for speed
            video_path: Path to video for HDR detection (optional)
            bit_depth: Override bit depth (8, 10, or 12). If None, auto-detect from video_path
            
        Returns:
            Dictionary with averaged quality metrics
        """
        if not frames:
            return {
                'piqe_mean': 50.0,
                'piqe_std': 0.0,
                'brisque_mean': 50.0,
                'brisque_std': 0.0,
                'niqe_mean': 5.0,
                'niqe_std': 0.0,
                'perceptual_quality': 50.0,
                'sample_count': 0,
                'bit_depth': 8
            }
        
        # Determine bit depth
        if bit_depth is None:
            if video_path:
                bit_depth = self._get_video_bit_depth(video_path)
            else:
                bit_depth = 8
        
        piqe_scores = []
        brisque_scores = []
        niqe_scores = []
        
        for frame in frames:
            # HDR-aware downscaling to 720p for speed
            if downscale_4k:
                frame = self._downscale_for_analysis(frame, 720, 1280, bit_depth)
            
            metrics = self.calculate_perceptual_quality(frame, bit_depth)
            piqe_scores.append(metrics['piqe'])
            brisque_scores.append(metrics['brisque'])
            niqe_scores.append(metrics['niqe'])
        
        piqe_mean = np.mean(piqe_scores)
        brisque_mean = np.mean(brisque_scores)
        niqe_mean = np.mean(niqe_scores)
        
        # Final quality: 60% PIQE + 40% BRISQUE (NIQE excluded)
        piqe_quality = max(0, 100 - piqe_mean)
        brisque_quality = max(0, 100 - brisque_mean)
        perceptual_quality = 0.6 * piqe_quality + 0.4 * brisque_quality
        
        return {
            'piqe_mean': float(piqe_mean),
            'piqe_std': float(np.std(piqe_scores)),
            'brisque_mean': float(brisque_mean),
            'brisque_std': float(np.std(brisque_scores)),
            'niqe_mean': float(niqe_mean),           # Informational only
            'niqe_std': float(np.std(niqe_scores)),  # Informational only
            'perceptual_quality': float(perceptual_quality),
            'sample_count': len(frames),
            'bit_depth': bit_depth  # Report detected bit depth
        }


def test_nriqa():
    """Test NR-IQA metrics with PIQE as primary"""
    import time
    rng = np.random.default_rng(42)
    
    print("="*70)
    print("NR-IQA METRICS TEST (PIQE Primary, BRISQUE Secondary, NIQE Info)")
    print("="*70)
    print("\nScoring: final = 0.6 × PIQE_quality + 0.4 × BRISQUE_quality")
    print("         (NIQE shown but NOT used for ranking)\n")
    
    # Initialize
    nriqa = NRIQAMetrics()
    print(f"BRISQUE model available: {nriqa.brisque_model_path.exists()}")
    
    # Create test images
    print("\nTesting with synthetic images:\n")
    
    h, w = 480, 640
    
    # Good quality - natural patterns
    good_img = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            good_img[y, x] = [
                int(128 + 50 * np.sin(x/50) * np.cos(y/50)),
                int(128 + 50 * np.cos(x/40)),
                int(128 + 50 * np.sin(y/40))
            ]
    good_img = cv2.GaussianBlur(good_img, (3, 3), 0.5)
    
    # Medium quality - noisy
    med_img = good_img.copy()
    noise = rng.integers(-25, 25, med_img.shape, dtype=np.int16)
    med_img = np.clip(med_img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    # Blocky - compression artifacts
    blocky_img = good_img.copy()
    block_size = 16
    for y in range(0, h, block_size):
        for x in range(0, w, block_size):
            block = blocky_img[y:y+block_size, x:x+block_size]
            mean_color = block.mean(axis=(0, 1)).astype(np.uint8)
            blocky_img[y:y+block_size, x:x+block_size] = mean_color
    
    # Bad quality - random noise
    bad_img = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    
    test_cases = [
        ("Good (natural)", good_img),
        ("Medium (noisy)", med_img),
        ("Blocky (compressed)", blocky_img),
        ("Bad (random)", bad_img)
    ]
    
    print(f"{'Image':<20} {'PIQE':<12} {'BRISQUE':<12} {'NIQE':<12} {'Final Score':<12} {'Time':<10}")
    print("-" * 78)
    
    for name, img in test_cases:
        start = time.perf_counter()
        metrics = nriqa.calculate_perceptual_quality(img)
        elapsed = (time.perf_counter() - start) * 1000
        
        print(f"{name:<20} {metrics['piqe']:<12.1f} {metrics['brisque']:<12.1f} "
              f"{metrics['niqe']:<12.2f} {metrics['perceptual_quality']:<12.1f} {elapsed:<10.0f}ms")
    
    print("\n" + "="*70)
    print("Note: Lower PIQE/BRISQUE/NIQE = better quality")
    print("      Higher Final Score (0-100) = better quality")
    print("="*70)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    test_nriqa()
