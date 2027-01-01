#!/usr/bin/env python3
"""
Film Grain vs Compression Noise Analyzer

Distinguishes between:
- Intentional film grain (fine, temporally consistent, luma-dominant)
- Compression/encoding noise (random, chroma-heavy, inconsistent)

Key principles:
1. Luma vs Chroma: Intentional grain is mostly in luma channel
2. Temporal consistency: Film grain patterns are consistent frame-to-frame
3. Frequency characteristics: Film grain has specific spectral properties
4. Spatial uniformity: Film grain is uniformly distributed

Scoring:
- High luma noise + low chroma noise = likely intentional grain (good)
- High chroma noise = likely compression artifacts (bad)
- Temporally consistent = grain; wildly changing = compression noise
"""

import cv2
import numpy as np
from typing import Dict, Any, List, Optional, Sequence
import logging
from pathlib import Path

from utils import get_video_bit_depth, downscale_for_analysis, is_valid_frame, eight_bit_scale


# Normalisation divisors that turn raw sub-metrics into the 0..1 score
# components fed into the weighted grain-vs-noise classifier. Each value is
# the empirical "fully grain-like" ceiling for that sub-metric — anything
# beyond it gets clamped to 1.0. Tuned against a hand-labelled set of
# grainy film transfers vs. heavily compressed streams.
GRAIN_LUMA_RATIO_CEILING = 4.0      # luma:chroma noise ratio for pure grain
GRAIN_TEMPORAL_OFFSET = 0.2          # add to consistency before normalising
GRAIN_TEMPORAL_DIVISOR = 0.7         # divisor for temporal-stability score
GRAIN_HIGH_FREQ_CEILING = 0.25       # high-freq energy fraction at full grain
GRAIN_CHROMA_NOISE_CEILING = 5.0     # chroma noise level at full penalty

# Weighted combination of grain-likelihood sub-scores. Must sum to 1.0.
GRAIN_WEIGHT_LUMA = 0.35
GRAIN_WEIGHT_TEMPORAL = 0.30
GRAIN_WEIGHT_FREQ = 0.20
GRAIN_WEIGHT_UNIFORMITY = 0.15


class GrainAnalyzer:
    """
    Analyzes video frames to distinguish film grain from compression noise.
    
    Film grain characteristics:
    - Predominantly in luminance (Y) channel
    - Temporally stable (similar patterns across frames)
    - Fine, uniform distribution
    - High-frequency content
    
    Compression noise characteristics:
    - Present in both luma and chroma
    - Temporally inconsistent (random changes)
    - Often blocky or structured
    - May cluster around edges or flat areas
    """
    
    def __init__(self, logger: Optional[logging.Logger] = None, use_gpu: bool = False):
        """
        Initialize grain analyzer.
        
        Args:
            logger: Optional logger instance
            use_gpu: Whether to use GPU acceleration (default False - CPU is faster at 720p)
        """
        self.logger = logger or logging.getLogger(__name__)
        self._bit_depth_cache = {}
        
        # GPU acceleration setup
        self.use_gpu = use_gpu
        self.gpu_available = False
        self.gpu_laplacian = None
        self.gpu_gaussian = None
        self._init_gpu()
    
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
    
    def _init_gpu(self) -> None:
        """Initialize GPU filters for grain analysis."""
        if not self.use_gpu:
            return
        
        try:
            if hasattr(cv2, 'cuda') and cv2.cuda.getCudaEnabledDeviceCount() > 0:
                # Create GPU Laplacian filter for noise estimation
                # Note: CUDA only supports CV_8U/CV_16U/CV_32F, using CV_32F
                self.gpu_laplacian = cv2.cuda.createLaplacianFilter(
                    cv2.CV_32F, cv2.CV_32F, ksize=3
                )
                
                # Create GPU Gaussian filter for temporal consistency
                self.gpu_gaussian = cv2.cuda.createGaussianFilter(
                    cv2.CV_32F, cv2.CV_32F, (5, 5), 1.5
                )
                
                self.gpu_available = True
                self.logger.info("🚀 GPU grain analysis: CUDA Laplacian/Gaussian")
        except Exception as e:
            self.logger.debug(f"GPU grain analysis not available: {e}")
            self.gpu_available = False
    
    def _downscale_for_analysis(self, frame: np.ndarray, target_h: int = 720,
                                 target_w: int = 1280, bit_depth: int = 8) -> np.ndarray:
        """Delegate to shared utility in utils.py."""
        return downscale_for_analysis(frame, target_h, target_w, bit_depth)
    
    def analyze_grain_vs_noise(
        self,
        frames: List[np.ndarray],
        downscale_4k: bool = True,
        video_path: Optional[str] = None,
        bit_depth: Optional[int] = None,
        temporal_bursts: Optional[Sequence[Sequence[np.ndarray]]] = None
    ) -> Dict[str, Any]:
        """
        Analyze multiple frames to distinguish grain from noise.

        Args:
            frames: List of BGR frames. With ``temporal_bursts`` omitted they are assumed
                to be consecutive (legacy behaviour); with it supplied they may be
                arbitrary samples from anywhere in the film - the luma/chroma, spectrum
                and uniformity components are per-frame statistics.
            downscale_4k: Whether to downscale 4K for speed
            video_path: Path to video for HDR detection (optional)
            bit_depth: Override bit depth (8, 10, or 12). If None, auto-detect
            temporal_bursts: Optional list of short runs of genuinely consecutive
                frames. When given, temporal consistency (is the noise pattern stable from
                frame N to N+1 - the grain signature) is computed ONLY inside each run
                and never across the sampled ``frames``, which sit minutes apart. An empty
                list means "no consecutive frames available": the temporal component is
                then dropped and the remaining weights are renormalised, rather than
                feeding it correlations between unrelated scenes.

        Returns:
            Dictionary with grain/noise analysis results
        """
        frames = [f for f in frames if is_valid_frame(f)]
        if len(frames) < 2:
            return self._default_result()
        
        # Determine bit depth for HDR-aware processing
        if bit_depth is None:
            if video_path:
                bit_depth = self._get_video_bit_depth(video_path)
            else:
                bit_depth = 8
        
        # Prepare frames with HDR-aware downscaling to 720p
        processed_frames = []
        for frame in frames:
            if downscale_4k:
                frame = self._downscale_for_analysis(frame, 720, 1280, bit_depth)
            processed_frames.append(frame)
        
        # 1. Analyze luma vs chroma noise ratio
        luma_chroma_result = self._analyze_luma_chroma_noise(processed_frames, bit_depth)
        
        # 2. Analyze temporal consistency (consecutive frames only)
        if temporal_bursts is None:
            temporal_result = self._analyze_temporal_consistency(processed_frames)
        else:
            temporal_result = self._analyze_temporal_bursts(temporal_bursts, bit_depth, downscale_4k)
        
        # 3. Analyze frequency characteristics
        frequency_result = self._analyze_frequency_characteristics(processed_frames)
        
        # 4. Analyze spatial uniformity
        uniformity_result = self._analyze_spatial_uniformity(processed_frames)
        
        # Combine results into final classification
        result = self._classify_grain_vs_noise(
            luma_chroma_result,
            temporal_result,
            frequency_result,
            uniformity_result
        )
        result['bit_depth'] = bit_depth
        return result
    
    def _analyze_luma_chroma_noise(self, frames: List[np.ndarray], _bit_depth: int = 8) -> Dict[str, float]:
        """
        Analyze noise levels in luma vs chroma channels.
        
        Intentional film grain: High luma noise, low chroma noise
        Compression noise: Significant chroma noise present
        
        Args:
            frames: List of frames to analyze
            _bit_depth: Video bit depth for HDR normalization of uint16 frames
        """
        luma_noises = []
        chroma_cb_noises = []
        chroma_cr_noises = []
        
        for frame in frames:
            # Handle 16-bit HDR frames
            if frame.dtype == np.uint16:
                # Convert to 8-bit for YCrCb conversion. Frames arrive in the native
                # range (0..2**bit_depth-1) from downscale_for_analysis; dividing by 257
                # (16-bit full scale) crushed 10-bit data to 0..4 and made the
                # luma/chroma noise estimates collapse.
                scale = eight_bit_scale(frame, _bit_depth) if _bit_depth > 8 else 1.0 / 257.0
                frame_8bit = np.clip(np.round(frame * scale), 0, 255).astype(np.uint8)
                ycrcb = cv2.cvtColor(frame_8bit, cv2.COLOR_BGR2YCrCb)
            else:
                ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
            
            y_channel = ycrcb[:, :, 0].astype(np.float64)
            cr_channel = ycrcb[:, :, 1].astype(np.float64)
            cb_channel = ycrcb[:, :, 2].astype(np.float64)
            
            # Estimate noise in each channel using Laplacian method
            luma_noise = self._estimate_channel_noise(y_channel)
            cr_noise = self._estimate_channel_noise(cr_channel)
            cb_noise = self._estimate_channel_noise(cb_channel)
            
            luma_noises.append(luma_noise)
            chroma_cr_noises.append(cr_noise)
            chroma_cb_noises.append(cb_noise)
        
        luma_noise_mean = np.mean(luma_noises)
        chroma_noise_mean = (np.mean(chroma_cr_noises) + np.mean(chroma_cb_noises)) / 2
        
        # Ratio of luma to chroma noise
        # High ratio = grain-like (luma dominant)
        # Low ratio = compression noise (chroma present)
        if chroma_noise_mean > 0.1:
            luma_chroma_ratio = luma_noise_mean / chroma_noise_mean
        else:
            luma_chroma_ratio = 10.0  # Very low chroma = likely grain
        
        return {
            'luma_noise': float(luma_noise_mean),
            'chroma_noise': float(chroma_noise_mean),
            'chroma_cr_noise': float(np.mean(chroma_cr_noises)),
            'chroma_cb_noise': float(np.mean(chroma_cb_noises)),
            'luma_chroma_ratio': float(luma_chroma_ratio),
            'is_luma_dominant': luma_chroma_ratio > 2.0  # Grain-like if luma >> chroma
        }
    
    def _estimate_channel_noise(self, channel: np.ndarray) -> float:
        """Estimate noise in a single channel using Laplacian MAD method."""
        if self.gpu_available and self.gpu_laplacian is not None:
            return self._estimate_channel_noise_gpu(channel)
        return self._estimate_channel_noise_cpu(channel)
    
    def _estimate_channel_noise_gpu(self, channel: np.ndarray) -> float:
        """GPU-accelerated noise estimation using CUDA Laplacian."""
        try:
            # Upload to GPU (convert to float32 for CUDA)
            gpu_channel = cv2.cuda_GpuMat()
            gpu_channel.upload(channel.astype(np.float32))
            
            # Apply Laplacian on GPU
            gpu_laplacian = cv2.cuda_GpuMat()
            self.gpu_laplacian.apply(gpu_channel, gpu_laplacian)
            
            # Download result
            laplacian = gpu_laplacian.download()
            
            # Compute MAD on CPU (small operation)
            mad = np.median(np.abs(laplacian - np.median(laplacian)))
            sigma = 1.4826 * mad
            return float(sigma)
        except Exception:
            return self._estimate_channel_noise_cpu(channel)
    
    def _estimate_channel_noise_cpu(self, channel: np.ndarray) -> float:
        """CPU noise estimation using Laplacian MAD method."""
        laplacian = cv2.Laplacian(channel, cv2.CV_64F)
        mad = np.median(np.abs(laplacian - np.median(laplacian)))
        sigma = 1.4826 * mad
        return float(sigma)
    
    def _analyze_temporal_consistency(self, frames: List[np.ndarray]) -> Dict[str, float]:
        """
        Analyze temporal consistency of noise patterns.
        
        Film grain: Consistent noise patterns frame-to-frame
        Compression noise: Random, wildly changing patterns
        """
        if len(frames) < 2:
            return {'temporal_consistency': 0.5, 'is_temporally_stable': True}

        correlations = self._noise_correlations(frames)
        return self._summarize_correlations(correlations)

    def _noise_correlations(self, frames: List[np.ndarray]) -> List[float]:
        """Noise-pattern correlation between each frame and the NEXT one in the list."""
        # Extract high-frequency (noise) component from each frame
        noise_patterns = []
        for frame in frames:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float64)
            noise = self._extract_noise_pattern(gray)
            noise_patterns.append(noise)

        # Compare consecutive frame noise patterns
        correlations = []
        for i in range(len(noise_patterns) - 1):
            # Compute normalized cross-correlation
            n1 = noise_patterns[i].flatten()
            n2 = noise_patterns[i + 1].flatten()

            # Normalize
            n1_norm = (n1 - np.mean(n1)) / (np.std(n1) + 1e-10)
            n2_norm = (n2 - np.mean(n2)) / (np.std(n2) + 1e-10)

            # Correlation coefficient
            corr = np.mean(n1_norm * n2_norm)
            correlations.append(float(corr))
        return correlations

    @staticmethod
    def _summarize_correlations(correlations: List[float]) -> Dict[str, Any]:
        mean_correlation = np.mean(correlations)
        std_correlation = np.std(correlations)

        # High correlation = temporally stable = likely grain
        # Low/negative correlation = random = likely compression noise

        return {
            'temporal_consistency': float(mean_correlation),
            'temporal_stability_std': float(std_correlation),
            'is_temporally_stable': bool(mean_correlation > 0.3)  # Threshold for grain
        }

    def _analyze_temporal_bursts(self, bursts: Sequence[Sequence[np.ndarray]],
                                 bit_depth: int = 8, downscale_4k: bool = True) -> Dict[str, Any]:
        """
        Temporal noise consistency measured strictly WITHIN runs of consecutive frames.

        Correlations are pooled over every adjacent pair of every burst; nothing is ever
        correlated across a burst boundary. No usable pair -> ``available=False``.
        """
        correlations: List[float] = []
        for burst in bursts:
            frames = [f for f in burst if is_valid_frame(f)]
            if len(frames) < 2:
                continue
            if downscale_4k:
                frames = [self._downscale_for_analysis(f, 720, 1280, bit_depth) for f in frames]
            correlations.extend(self._noise_correlations(frames))
        if not correlations:
            return {'temporal_consistency': None, 'temporal_stability_std': None,
                    'is_temporally_stable': False, 'available': False}
        result = self._summarize_correlations(correlations)
        result['available'] = True
        result['pairs_used'] = len(correlations)
        return result
    
    def _extract_noise_pattern(self, gray: np.ndarray) -> np.ndarray:
        """Extract noise pattern by subtracting smoothed version."""
        if self.gpu_available and self.gpu_gaussian is not None:
            return self._extract_noise_pattern_gpu(gray)
        return self._extract_noise_pattern_cpu(gray)
    
    def _extract_noise_pattern_gpu(self, gray: np.ndarray) -> np.ndarray:
        """GPU-accelerated noise pattern extraction."""
        try:
            gpu_gray = cv2.cuda_GpuMat()
            gpu_gray.upload(gray.astype(np.float32))
            
            gpu_smoothed = cv2.cuda_GpuMat()
            self.gpu_gaussian.apply(gpu_gray, gpu_smoothed)
            
            smoothed = gpu_smoothed.download()
            return gray.astype(np.float32) - smoothed
        except Exception:
            return self._extract_noise_pattern_cpu(gray)
    
    def _extract_noise_pattern_cpu(self, gray: np.ndarray) -> np.ndarray:
        """CPU noise pattern extraction."""
        smoothed = cv2.GaussianBlur(gray, (5, 5), 1.5)
        return gray - smoothed
    
    def _analyze_frequency_characteristics(self, frames: List[np.ndarray]) -> Dict[str, float]:
        """
        Analyze frequency content of noise.
        
        Film grain: More uniform high-frequency content
        Compression noise: Structured patterns, block-based artifacts
        """
        high_freq_energies = []
        mid_freq_energies = []
        low_freq_energies = []
        
        for frame in frames:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float64)
            
            # Compute FFT
            f_transform = np.fft.fft2(gray)
            f_shift = np.fft.fftshift(f_transform)
            magnitude = np.abs(f_shift)
            
            # Create frequency masks
            h, w = gray.shape
            center_y, center_x = h // 2, w // 2
            
            # Create distance matrix from center
            y_coords, x_coords = np.ogrid[:h, :w]
            dist = np.sqrt((y_coords - center_y)**2 + (x_coords - center_x)**2)
            max_dist = np.sqrt(center_y**2 + center_x**2)
            
            # Define frequency bands
            low_mask = dist < max_dist * 0.1
            mid_mask = (dist >= max_dist * 0.1) & (dist < max_dist * 0.5)
            high_mask = dist >= max_dist * 0.5
            
            # Calculate energy in each band
            low_energy = np.sum(magnitude[low_mask])
            mid_energy = np.sum(magnitude[mid_mask])
            high_energy = np.sum(magnitude[high_mask])
            
            total = low_energy + mid_energy + high_energy + 1e-10
            
            low_freq_energies.append(low_energy / total)
            mid_freq_energies.append(mid_energy / total)
            high_freq_energies.append(high_energy / total)
        
        high_freq_ratio = np.mean(high_freq_energies)
        
        return {
            'low_freq_ratio': float(np.mean(low_freq_energies)),
            'mid_freq_ratio': float(np.mean(mid_freq_energies)),
            'high_freq_ratio': float(high_freq_ratio),
            'has_grain_spectrum': high_freq_ratio > 0.15  # Grain has more high-freq
        }
    
    def _analyze_spatial_uniformity(self, frames: List[np.ndarray]) -> Dict[str, float]:
        """
        Analyze spatial uniformity of noise distribution.
        
        Film grain: Uniformly distributed across frame
        Compression noise: May cluster in certain regions (edges, flat areas)
        """
        uniformity_scores = []
        
        for frame in frames:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float64)
            
            # Extract noise component
            smoothed = cv2.GaussianBlur(gray, (5, 5), 1.5)
            noise = np.abs(gray - smoothed)
            
            # Divide into blocks and measure noise variance
            block_size = 64
            h, w = gray.shape
            block_noises = []
            
            for i in range(0, h - block_size + 1, block_size):
                for j in range(0, w - block_size + 1, block_size):
                    block = noise[i:i+block_size, j:j+block_size]
                    block_noises.append(np.mean(block))
            
            if len(block_noises) > 4:
                # Coefficient of variation (lower = more uniform)
                cv = np.std(block_noises) / (np.mean(block_noises) + 1e-10)
                uniformity_scores.append(1.0 / (1.0 + cv))  # Convert to uniformity score
        
        mean_uniformity = np.mean(uniformity_scores) if uniformity_scores else 0.5
        
        return {
            'spatial_uniformity': float(mean_uniformity),
            'is_uniformly_distributed': mean_uniformity > 0.6  # Grain is uniform
        }
    
    def _classify_grain_vs_noise(
        self,
        luma_chroma: Dict,
        temporal: Dict,
        frequency: Dict,
        uniformity: Dict
    ) -> Dict[str, Any]:
        """
        Combine all analyses to classify noise as grain or compression artifacts.
        
        Returns comprehensive analysis with:
        - grain_score: 0-100 (higher = more grain-like, lower = more noise-like)
        - noise_penalty: How much to penalize this noise (0 = no penalty for grain)
        - classification: 'grain', 'noise', or 'mixed'
        """
        # Score components (each 0-1, higher = more grain-like).
        # Use .get() with safe defaults so a partial sub-analysis (e.g. one
        # stage failed and returned {}) degrades gracefully instead of raising.

        # 1. Luma dominance (grain is luma-dominant)
        luma_score = max(0.0, min(1.0, luma_chroma.get('luma_chroma_ratio', 0.0) / GRAIN_LUMA_RATIO_CEILING))

        # 2. Temporal stability (grain is stable). Without consecutive frames the
        # component is unmeasurable: drop it and renormalise the other weights rather
        # than score correlations between unrelated scenes.
        temporal_available = bool(temporal.get('available', True))
        if temporal_available:
            temporal_score = max(0.0, min(1.0,
                (temporal.get('temporal_consistency', 0.0) + GRAIN_TEMPORAL_OFFSET) / GRAIN_TEMPORAL_DIVISOR
            ))
        else:
            temporal_score = 0.0

        # 3. Frequency characteristics (grain has high-freq content)
        freq_score = max(0.0, min(1.0, frequency.get('high_freq_ratio', 0.0) / GRAIN_HIGH_FREQ_CEILING))

        # 4. Spatial uniformity (grain is uniform)
        uniformity_score = max(0.0, min(1.0, float(uniformity.get('spatial_uniformity', 0.0))))
        
        # Weighted combination
        # Luma/chroma ratio is most important for film grain detection
        grain_score = (
            GRAIN_WEIGHT_LUMA * luma_score +
            GRAIN_WEIGHT_TEMPORAL * temporal_score +
            GRAIN_WEIGHT_FREQ * freq_score +
            GRAIN_WEIGHT_UNIFORMITY * uniformity_score
        )
        if not temporal_available:
            grain_score /= (1.0 - GRAIN_WEIGHT_TEMPORAL)
        grain_score *= 100

        # Calculate chroma noise penalty
        # High chroma noise is always bad (compression artifact)
        chroma_penalty = max(0.0, min(1.0, luma_chroma.get('chroma_noise', 0.0) / GRAIN_CHROMA_NOISE_CEILING))

        # Combined noise penalty (0 = no penalty, 1 = full penalty)
        # If it's grain-like, reduce penalty; if noise-like, increase penalty
        if temporal_available:
            # Calculate temporal inconsistency penalty
            temporal_penalty = max(0.0, 0.5 - temporal.get('temporal_consistency', 0.0)) * 2
            noise_penalty = (
                0.5 * chroma_penalty +
                0.3 * temporal_penalty +
                0.2 * (1.0 - uniformity_score)
            )
        else:
            noise_penalty = (0.5 * chroma_penalty + 0.2 * (1.0 - uniformity_score)) / 0.7
        
        # Reduce penalty if grain score is high (intentional grain shouldn't be penalized)
        if grain_score > 60:
            noise_penalty *= 0.3  # Heavily reduce penalty for grain
        elif grain_score > 40:
            noise_penalty *= 0.6  # Moderately reduce penalty
        
        # Classification
        if grain_score >= 60:
            classification = 'film_grain'
        elif grain_score <= 30:
            classification = 'compression_noise'
        else:
            classification = 'mixed'
        
        return {
            # Main scores
            'grain_score': float(grain_score),
            'noise_penalty': float(noise_penalty),
            'classification': classification,
            
            # Component analysis
            'luma_noise': luma_chroma['luma_noise'],
            'chroma_noise': luma_chroma['chroma_noise'],
            'luma_chroma_ratio': luma_chroma['luma_chroma_ratio'],
            'temporal_consistency': temporal['temporal_consistency'],
            'temporal_available': temporal_available,
            'high_freq_ratio': frequency['high_freq_ratio'],
            'spatial_uniformity': uniformity['spatial_uniformity'],
            
            # Flags
            'is_luma_dominant': luma_chroma['is_luma_dominant'],
            'is_temporally_stable': temporal['is_temporally_stable'],
            'has_grain_spectrum': frequency['has_grain_spectrum'],
            'is_uniformly_distributed': uniformity['is_uniformly_distributed']
        }
    
    def _default_result(self) -> Dict[str, Any]:
        """Return default result when analysis cannot be performed."""
        return {
            'grain_score': 50.0,
            'noise_penalty': 0.5,
            'classification': 'unknown',
            'luma_noise': 0.0,
            'chroma_noise': 0.0,
            'luma_chroma_ratio': 1.0,
            'temporal_consistency': 0.5,
            'high_freq_ratio': 0.0,
            'spatial_uniformity': 0.5,
            'is_luma_dominant': True,
            'is_temporally_stable': True,
            'has_grain_spectrum': False,
            'is_uniformly_distributed': True
        }
    
    def analyze_single_frame(self, frame: np.ndarray) -> Dict[str, float]:
        """
        Quick single-frame analysis (less accurate than multi-frame).
        
        Args:
            frame: BGR frame
            
        Returns:
            Basic grain/noise metrics
        """
        if not is_valid_frame(frame):
            return {'grain_intensity': 0.0, 'noise_level': 0.0, 'grain_noise_ratio': 0.0}
        # Convert to YCrCb
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        y_channel = ycrcb[:, :, 0].astype(np.float64)
        cr_channel = ycrcb[:, :, 1].astype(np.float64)
        cb_channel = ycrcb[:, :, 2].astype(np.float64)
        
        # Estimate noise in each channel
        luma_noise = self._estimate_channel_noise(y_channel)
        chroma_noise = (self._estimate_channel_noise(cr_channel) + 
                       self._estimate_channel_noise(cb_channel)) / 2
        
        # Quick ratio calculation
        if chroma_noise > 0.1:
            luma_chroma_ratio = luma_noise / chroma_noise
        else:
            luma_chroma_ratio = 10.0
        
        # Simple grain score based on luma dominance
        grain_score = min(100, luma_chroma_ratio * 25)
        
        # Noise penalty based on chroma noise
        noise_penalty = min(1.0, chroma_noise / 5.0)
        if grain_score > 50:
            noise_penalty *= 0.5
        
        return {
            'luma_noise': float(luma_noise),
            'chroma_noise': float(chroma_noise),
            'luma_chroma_ratio': float(luma_chroma_ratio),
            'grain_score': float(grain_score),
            'noise_penalty': float(noise_penalty)
        }


def test_grain_analyzer():
    """Test the grain analyzer with synthetic images."""
    import time
    rng = np.random.default_rng(42)
    
    print("="*70)
    print("GRAIN VS NOISE ANALYZER TEST")
    print("="*70)
    
    analyzer = GrainAnalyzer()
    h, w = 480, 640
    
    # Create test cases
    
    # 1. Clean image (no grain, no noise)
    clean_base = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            clean_base[y, x] = [
                int(128 + 50 * np.sin(x/50) * np.cos(y/50)),
                int(128 + 50 * np.cos(x/40)),
                int(128 + 50 * np.sin(y/40))
            ]
    clean_base = cv2.GaussianBlur(clean_base, (3, 3), 0.5)
    
    # 2. Film grain (luma-only noise, uniform)
    grain_frames = []
    for _ in range(5):
        grain_img = clean_base.copy()
        ycrcb = cv2.cvtColor(grain_img, cv2.COLOR_BGR2YCrCb)
        # Add noise only to Y channel (luma)
        luma_noise = rng.normal(0, 8, ycrcb[:, :, 0].shape).astype(np.int16)
        ycrcb[:, :, 0] = np.clip(ycrcb[:, :, 0].astype(np.int16) + luma_noise, 0, 255).astype(np.uint8)
        grain_frames.append(cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR))
    
    # 3. Compression noise (chroma-heavy, random)
    compression_frames = []
    for _ in range(5):
        noise_img = clean_base.copy().astype(np.int16)
        # Add noise to all channels including chroma
        noise_img += rng.integers(-20, 20, noise_img.shape, dtype=np.int16)
        compression_frames.append(np.clip(noise_img, 0, 255).astype(np.uint8))
    
    # 4. Mixed (some grain, some compression artifacts)
    mixed_frames = []
    for _ in range(5):
        mixed_img = clean_base.copy()
        ycrcb = cv2.cvtColor(mixed_img, cv2.COLOR_BGR2YCrCb).astype(np.int16)
        # Luma grain
        ycrcb[:, :, 0] += rng.normal(0, 6, ycrcb[:, :, 0].shape).astype(np.int16)
        # Some chroma noise
        ycrcb[:, :, 1] += rng.normal(0, 3, ycrcb[:, :, 1].shape).astype(np.int16)
        ycrcb[:, :, 2] += rng.normal(0, 3, ycrcb[:, :, 2].shape).astype(np.int16)
        mixed_frames.append(cv2.cvtColor(np.clip(ycrcb, 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2BGR))
    
    test_cases = [
        ("Film Grain (luma)", grain_frames),
        ("Compression Noise", compression_frames),
        ("Mixed", mixed_frames),
    ]
    
    print(f"\n{'Test Case':<25} {'Grain Score':<12} {'Noise Penalty':<14} {'Classification':<18} {'L/C Ratio':<10}")
    print("-" * 80)
    
    for name, frames in test_cases:
        result = analyzer.analyze_grain_vs_noise(frames)
        
        print(f"{name:<25} {result['grain_score']:<12.1f} {result['noise_penalty']:<14.3f} "
              f"{result['classification']:<18} {result['luma_chroma_ratio']:<10.2f}")
    
    print("\n" + "="*70)
    print("Interpretation:")
    print("  - Grain Score 60+: Intentional film grain (don't penalize)")
    print("  - Grain Score 30-60: Mixed content")
    print("  - Grain Score <30: Compression noise (penalize)")
    print("  - Noise Penalty: 0=good, 1=bad (used in quality scoring)")
    print("="*70)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    test_grain_analyzer()
