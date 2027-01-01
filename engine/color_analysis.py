#!/usr/bin/env python3
"""
Advanced Color Analysis Module
Provides professional-grade color metrics for video comparison
"""

import cv2
import numpy as np
from typing import Dict, Any, Optional
import logging

from skimage.color import rgb2lab, deltaE_ciede2000

# Kept for backwards compatibility: callers/tests used to gate on the old optional
# colormath dependency. CIEDE2000 is now implemented with scikit-image (a core dependency).
COLORMATH_AVAILABLE = True


def _bgr_to_rgb_float(frame: np.ndarray) -> np.ndarray:
    """
    Convert an OpenCV BGR frame (uint8, or uint16 full-range) to RGB float64 in [0, 1].
    Float input is assumed to already be in [0, 1] (values are clipped to that range).
    """
    arr = np.asarray(frame)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    elif arr.shape[-1] == 4:
        arr = arr[..., :3]
    if arr.dtype == np.uint8:
        scaled = arr.astype(np.float64) / 255.0
    elif arr.dtype == np.uint16:
        scaled = arr.astype(np.float64) / 65535.0
    else:
        scaled = arr.astype(np.float64)
    return np.clip(scaled[..., ::-1], 0.0, 1.0)  # BGR -> RGB


def ciede2000_bgr(pixels1: np.ndarray, pixels2: np.ndarray) -> np.ndarray:
    """
    Vectorised CIEDE2000 between two equally-shaped arrays of BGR pixels
    (sRGB, D65 -> CIELAB via scikit-image). Returns an array of shape pixels.shape[:-1].
    """
    lab1 = rgb2lab(_bgr_to_rgb_float(pixels1))
    lab2 = rgb2lab(_bgr_to_rgb_float(pixels2))
    return deltaE_ciede2000(lab1, lab2)


class ColorAnalyzer:
    """Advanced color analysis for video quality assessment"""
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        """Initialize color analyzer"""
        self.logger = logger or logging.getLogger(__name__)
        
        # Color gamut boundaries (in xy chromaticity coordinates)
        self.GAMUTS = {
            'Rec.709': {
                'red': (0.64, 0.33),
                'green': (0.30, 0.60),
                'blue': (0.15, 0.06),
                'white': (0.3127, 0.3290)
            },
            'DCI-P3': {
                'red': (0.680, 0.320),
                'green': (0.265, 0.690),
                'blue': (0.150, 0.060),
                'white': (0.314, 0.351)
            },
            'Rec.2020': {
                'red': (0.708, 0.292),
                'green': (0.170, 0.797),
                'blue': (0.131, 0.046),
                'white': (0.3127, 0.3290)
            }
        }
    
    def calculate_delta_e(
        self,
        frame1: np.ndarray,
        frame2: np.ndarray,
        sample_points: int = 100
    ) -> Dict[str, float]:
        """
        Calculate Delta E (ΔE) color difference between two frames
        
        Args:
            frame1: First frame (BGR)
            frame2: Second frame (BGR)
            sample_points: Number of random points to sample
            
        Returns:
            Dictionary with delta_e statistics
        """
        # Same size: the larger frame is reduced to the smaller one, whichever comes first (so swapping the files
        # gives the same number)
        if frame1.shape != frame2.shape:
            size = lambda f: (f.shape[0] * f.shape[1], f.shape[0])                                     # noqa: E731
            if size(frame1) > size(frame2):
                frame1 = cv2.resize(frame1, (frame2.shape[1], frame2.shape[0]), interpolation=cv2.INTER_AREA)
            else:
                frame2 = cv2.resize(frame2, (frame1.shape[1], frame1.shape[0]), interpolation=cv2.INTER_AREA)

        # Sample random points (fixed seed -> reproducible scores for the same frame pair).
        h, w = frame1.shape[:2]
        n = max(1, int(sample_points))
        rng = np.random.default_rng(0)
        ys = rng.integers(0, h, size=n)
        xs = rng.integers(0, w, size=n)

        # Vectorised over all sampled pixels: (N, 3) BGR -> CIELAB -> CIEDE2000
        pix1 = frame1[ys, xs].reshape(n, 1, -1)
        pix2 = frame2[ys, xs].reshape(n, 1, -1)
        delta_e_values = ciede2000_bgr(pix1, pix2).ravel()

        return {
            'mean': float(np.mean(delta_e_values)),
            'max': float(np.max(delta_e_values)),
            'std': float(np.std(delta_e_values)),
            'min': float(np.min(delta_e_values))
        }

    def calculate_delta_e_full(
        self,
        frame1: np.ndarray,
        frame2: np.ndarray
    ) -> Dict[str, float]:
        """Dense CIEDE2000 statistics over every pixel (slower, deterministic, no sampling)."""
        if frame1.shape != frame2.shape:
            frame2 = cv2.resize(frame2, (frame1.shape[1], frame1.shape[0]))
        de = ciede2000_bgr(frame1, frame2)
        return {
            'mean': float(de.mean()),
            'max': float(de.max()),
            'std': float(de.std()),
            'min': float(de.min()),
            'p95': float(np.percentile(de, 95)),
        }
    
    def analyze_gamut_coverage(
        self,
        frame: np.ndarray,
        target_gamut: str = 'Rec.709',
        sample_size: int = 10000
    ) -> Dict[str, Any]:
        """
        Analyze color gamut coverage
        
        Args:
            frame: Video frame (BGR)
            target_gamut: Target color gamut ('Rec.709', 'DCI-P3', 'Rec.2020')
            sample_size: Number of pixels to sample
            
        Returns:
            Dictionary with gamut coverage statistics
        """
        # Convert to RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(float) / 255.0
        
        # Flatten and sample
        h, w = frame.shape[:2]
        total_pixels = h * w
        
        if total_pixels > sample_size:
            # Random sampling
            indices = np.random.choice(total_pixels, sample_size, replace=False)
            rgb_flat = rgb.reshape(-1, 3)[indices]
        else:
            rgb_flat = rgb.reshape(-1, 3)
        
        # Calculate color statistics
        unique_colors = len(np.unique(rgb_flat, axis=0))
        
        # Estimate gamut coverage (simplified)
        # Calculate color volume in RGB space
        r_range = np.ptp(rgb_flat[:, 0])
        g_range = np.ptp(rgb_flat[:, 1])
        b_range = np.ptp(rgb_flat[:, 2])
        
        color_volume = r_range * g_range * b_range
        
        # Estimate coverage percentage (simplified metric)
        # Full gamut would be 1.0 (entire RGB cube)
        coverage_pct = color_volume * 100
        
        # Calculate saturation statistics
        hsv = cv2.cvtColor((rgb * 255).astype(np.uint8).reshape(h, w, 3), cv2.COLOR_RGB2HSV)
        saturation = hsv[:, :, 1].flatten()
        
        return {
            'target_gamut': target_gamut,
            'coverage_percentage': float(coverage_pct),
            'unique_colors': int(unique_colors),
            'color_volume': float(color_volume),
            'mean_saturation': float(np.mean(saturation)),
            'saturation_std': float(np.std(saturation))
        }
    
    def analyze_luminance_distribution(
        self,
        frame: np.ndarray,
        bit_depth: int = 8
    ) -> Dict[str, Any]:
        """
        Analyze luminance distribution for HDR quality assessment
        
        Args:
            frame: Video frame (BGR)
            bit_depth: Bit depth of the video (8 or 10)
            
        Returns:
            Dictionary with luminance statistics
        """
        # Convert to YUV to get luminance
        yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)
        y_channel = yuv[:, :, 0].astype(float)
        
        # Normalize based on bit depth
        max_value = (2 ** bit_depth) - 1
        y_normalized = y_channel / max_value
        
        # Calculate histogram
        hist, bins = np.histogram(y_channel, bins=256, range=(0, 256))
        
        # Calculate statistics
        mean_lum = np.mean(y_channel)
        median_lum = np.median(y_channel)
        
        # Calculate percentiles
        p1 = np.percentile(y_channel, 1)
        p99 = np.percentile(y_channel, 99)
        
        # Detect potential issues
        clipping_high = np.sum(y_channel >= 235) / y_channel.size  # Limited range
        clipping_low = np.sum(y_channel <= 16) / y_channel.size
        
        # Calculate dynamic range
        dynamic_range = p99 - p1
        
        # Detect black crush (too many dark pixels)
        black_crush = clipping_low > 0.05  # More than 5% at black level
        
        # Detect highlight clipping
        highlight_clip = clipping_high > 0.01  # More than 1% at white level
        
        return {
            'mean_luminance': float(mean_lum),
            'median_luminance': float(median_lum),
            'p1_luminance': float(p1),
            'p99_luminance': float(p99),
            'dynamic_range': float(dynamic_range),
            'clipping_high_pct': float(clipping_high * 100),
            'clipping_low_pct': float(clipping_low * 100),
            'black_crush_detected': bool(black_crush),
            'highlight_clip_detected': bool(highlight_clip),
            'histogram': hist.tolist()
        }
    
    def calculate_average_delta_e(
        self,
        frames1: list,
        frames2: list
    ) -> Dict[str, float]:
        """
        Calculate average Delta E across multiple frame pairs
        
        Args:
            frames1: List of frames from video 1
            frames2: List of frames from video 2
            
        Returns:
            Aggregated Delta E statistics
        """
        all_delta_e = []
        
        for f1, f2 in zip(frames1, frames2):
            result = self.calculate_delta_e(f1, f2)
            if 'error' not in result:
                all_delta_e.append(result['mean'])
        
        if not all_delta_e:
            return {
                'mean': 0.0,
                'max': 0.0,
                'std': 0.0,
                'error': 'No valid Delta E calculations'
            }
        
        return {
            'mean': float(np.mean(all_delta_e)),
            'max': float(np.max(all_delta_e)),
            'std': float(np.std(all_delta_e)),
            'min': float(np.min(all_delta_e))
        }
    
    def analyze_wcg_utilization(
        self,
        frame: np.ndarray
    ) -> Dict[str, Any]:
        """
        Analyze Wide Color Gamut (WCG) utilization.
        
        Checks if the frame actually uses colors beyond sRGB/Rec.709.
        Important for detecting "fake HDR" that doesn't utilize WCG.
        
        Thresholds:
        - Excellent: >10% highly saturated pixels (WCG actively used)
        - Good: 5-10% (moderate WCG usage)
        - Fair: 2-5% (limited WCG usage)
        - Poor: <2% (SDR-like, minimal WCG)
        
        Args:
            frame: Video frame (BGR)
            
        Returns:
            Dictionary with WCG utilization metrics
        """
        # Convert to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        saturation = hsv[:, :, 1]
        
        total_pixels = saturation.size
        
        # Count pixels at different saturation levels
        very_high_sat = np.sum(saturation > 200)  # Near-maximum saturation
        high_sat = np.sum(saturation > 180)       # High saturation (WCG indicator)
        medium_sat = np.sum(saturation > 128)     # Medium saturation
        low_sat = np.sum(saturation <= 128)       # Low saturation
        
        # Calculate percentages
        very_high_pct = (very_high_sat / total_pixels) * 100
        high_pct = (high_sat / total_pixels) * 100
        medium_pct = (medium_sat / total_pixels) * 100
        low_pct = (low_sat / total_pixels) * 100
        
        # Determine WCG utilization quality
        if high_pct > 10:
            quality = "excellent"
            description = "Wide color gamut actively utilized"
            score = 90
        elif high_pct > 5:
            quality = "good"
            description = "Moderate WCG usage"
            score = 75
        elif high_pct > 2:
            quality = "fair"
            description = "Limited WCG usage"
            score = 55
        else:
            quality = "poor"
            description = "Minimal WCG usage (SDR-like)"
            score = 35
        
        return {
            'wcg_quality': quality,
            'wcg_score': score,
            'description': description,
            'very_high_saturation_pct': float(very_high_pct),
            'high_saturation_pct': float(high_pct),
            'medium_saturation_pct': float(medium_pct),
            'low_saturation_pct': float(low_pct),
            'mean_saturation': float(np.mean(saturation)),
            'max_saturation': float(np.max(saturation))
        }
    
    def analyze_wcg_video(
        self,
        frames: list
    ) -> Dict[str, Any]:
        """
        Analyze WCG utilization across multiple frames.
        
        Args:
            frames: List of video frames
            
        Returns:
            Aggregated WCG utilization metrics
        """
        if not frames:
            return {
                'wcg_quality': 'unknown',
                'wcg_score': 50,
                'description': 'No frames to analyze',
                'high_saturation_pct': 0.0
            }
        
        high_sat_pcts = []
        scores = []
        
        for frame in frames:
            result = self.analyze_wcg_utilization(frame)
            high_sat_pcts.append(result['high_saturation_pct'])
            scores.append(result['wcg_score'])
        
        avg_high_sat = np.mean(high_sat_pcts)
        avg_score = np.mean(scores)
        
        # Determine overall quality
        if avg_high_sat > 10:
            quality = "excellent"
            description = "Wide color gamut consistently utilized"
        elif avg_high_sat > 5:
            quality = "good"
            description = "Good overall WCG usage"
        elif avg_high_sat > 2:
            quality = "fair"
            description = "Limited WCG usage throughout video"
        else:
            quality = "poor"
            description = "Minimal WCG usage - likely SDR content in HDR container"
        
        return {
            'wcg_quality': quality,
            'wcg_score': float(avg_score),
            'description': description,
            'avg_high_saturation_pct': float(avg_high_sat),
            'max_high_saturation_pct': float(np.max(high_sat_pcts)),
            'min_high_saturation_pct': float(np.min(high_sat_pcts)),
            'frames_analyzed': len(frames)
        }
