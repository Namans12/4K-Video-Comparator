#!/usr/bin/env python3
"""
Texture Preservation Analyzer (Fix C)
=====================================
Measures texture preservation quality to detect over-smoothing (DNR damage).

Key metrics:
1. High-Frequency Energy: Amount of fine texture detail retained
2. Edge Micro-Contrast: Local contrast at edge boundaries
3. Texture Variance: Spatial variance in textured regions
4. Smoothing Level (penalty): Degree of artificial smoothing detected

Use cases:
- Detecting excessive DNR (Digital Noise Reduction)
- Comparing encodes that may have different denoising
- Identifying "waxy skin" or "plastic look" artifacts
"""

import cv2
import numpy as np
from typing import Dict, Any, List, Optional
import logging


class TextureAnalyzer:
    """
    Analyzes texture preservation in video frames.
    
    Detects:
    - Loss of fine surface texture (skin, fabric, foliage)
    - Over-smoothing from aggressive DNR
    - Artificial "plastic" look from heavy denoising
    """
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        """
        Initialize texture analyzer.
        
        Args:
            logger: Optional logger instance
        """
        self.logger = logger or logging.getLogger(__name__)
    
    def analyze_texture_preservation(
        self,
        frames: List[np.ndarray],
        downscale_4k: bool = True
    ) -> Dict[str, Any]:
        """
        Analyze texture preservation across multiple frames.
        
        Args:
            frames: List of BGR frames to analyze
            downscale_4k: Whether to downscale 4K for speed
            
        Returns:
            Dictionary with texture metrics:
            - high_freq_energy: 0-100 (higher = more texture retained)
            - edge_microcontrast: 0-100 (higher = better edge definition)
            - texture_variance: Raw variance in textured regions
            - smoothing_level: 0-100 penalty (higher = more over-smoothing)
        """
        if not frames:
            return self._default_result()
        
        # Prepare frames
        processed_frames = []
        for frame in frames:
            if downscale_4k:
                frame = self._downscale_if_needed(frame, max_dim=720)
            processed_frames.append(frame)
        
        # Analyze each frame
        high_freq_energies = []
        microcontrast_scores = []
        texture_variances = []
        smoothing_scores = []
        
        for frame in processed_frames:
            # Convert to grayscale
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float64)
            
            # 1. High-frequency energy
            hf_energy = self._measure_high_freq_energy(gray)
            high_freq_energies.append(hf_energy)
            
            # 2. Edge micro-contrast
            micro_contrast = self._measure_edge_microcontrast(gray)
            microcontrast_scores.append(micro_contrast)
            
            # 3. Texture variance in textured regions
            tex_var = self._measure_texture_variance(gray)
            texture_variances.append(tex_var)
            
            # 4. Smoothing level (penalty)
            smooth_score = self._detect_oversmoothing(gray)
            smoothing_scores.append(smooth_score)
        
        # Aggregate results
        result = {
            'high_freq_energy': float(np.mean(high_freq_energies)),
            'edge_microcontrast': float(np.mean(microcontrast_scores)),
            'texture_variance': float(np.mean(texture_variances)),
            'smoothing_level': float(np.mean(smoothing_scores)),
            
            # Additional diagnostics
            'high_freq_std': float(np.std(high_freq_energies)),
            'smoothing_consistency': float(np.std(smoothing_scores)),
            'frames_analyzed': len(processed_frames),
            
            # Classification
            'texture_quality': self._classify_texture_quality(
                float(np.mean(high_freq_energies)),
                float(np.mean(microcontrast_scores)),
                float(np.mean(smoothing_scores))
            ),
        }
        
        return result
    
    def _downscale_if_needed(self, frame: np.ndarray, max_dim: int = 720) -> np.ndarray:
        """Downscale frame if larger than max dimension."""
        h, w = frame.shape[:2]
        
        if h <= max_dim and w <= max_dim:
            return frame
        
        scale = max_dim / max(h, w)
        return cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    
    def _measure_high_freq_energy(self, gray: np.ndarray) -> float:
        """
        Measure high-frequency energy in the image.
        
        Uses Laplacian to extract high-frequency content.
        More energy = more fine texture detail preserved.
        
        Returns: 0-100 score (higher = more texture)
        """
        # Apply Laplacian to extract high-frequency content
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        
        # Calculate energy (sum of squared high-freq coefficients)
        energy = np.mean(laplacian ** 2)
        
        # Normalize to 0-100 scale
        # Typical energy range: 10-500 for video content
        normalized = min(100, (energy / 5.0))  # Scale factor based on typical values
        
        return float(normalized)
    
    def _measure_edge_microcontrast(self, gray: np.ndarray) -> float:
        """
        Measure micro-contrast at edge boundaries.
        
        Over-smoothed images have soft, low-contrast edges.
        Good texture preservation shows crisp edge transitions.
        
        Returns: 0-100 score (higher = better micro-contrast)
        """
        # Detect edges using Canny
        edges = cv2.Canny(gray.astype(np.uint8), 50, 150)
        
        # Dilate edges slightly to create edge region mask
        kernel = np.ones((3, 3), np.uint8)
        edge_region = cv2.dilate(edges, kernel, iterations=1)
        
        # Calculate local contrast in edge regions
        # Using Sobel gradient magnitude
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_mag = np.sqrt(sobel_x**2 + sobel_y**2)
        
        # Mean gradient in edge regions
        edge_mask = edge_region > 0
        if np.sum(edge_mask) > 100:
            edge_contrast = np.mean(gradient_mag[edge_mask])
        else:
            edge_contrast = np.mean(gradient_mag)
        
        # Normalize to 0-100
        # Typical range: 5-80 for edge gradients
        normalized = min(100, (edge_contrast / 0.8))
        
        return float(normalized)
    
    def _measure_texture_variance(self, gray: np.ndarray) -> float:
        """
        Measure variance in textured regions.
        
        Identifies textured areas (not flat, not edges) and measures variance.
        Over-smoothing reduces this variance significantly.
        
        Returns: Raw variance value (higher = more texture)
        """
        # Use local variance to identify textured regions
        # (not flat areas like sky, not edge areas like boundaries)
        
        # Calculate local variance using box filter
        mean_local = cv2.blur(gray, (11, 11))
        mean_sq_local = cv2.blur(gray**2, (11, 11))
        local_var = mean_sq_local - mean_local**2
        
        # Identify "textured" regions: moderate variance (not flat, not edge)
        texture_mask = (local_var > 20) & (local_var < 2000)
        
        if np.sum(texture_mask) > 1000:
            # Variance in textured regions only
            texture_var = np.mean(local_var[texture_mask])
        else:
            # Fall back to global variance
            texture_var = np.var(gray)
        
        return float(texture_var)
    
    def _detect_oversmoothing(self, gray: np.ndarray) -> float:
        """
        Detect over-smoothing (DNR damage).
        
        Signs of over-smoothing:
        1. Loss of high-frequency detail
        2. Unnaturally smooth gradients
        3. "Waxy" appearance in skin tones
        
        Returns: 0-100 penalty (higher = more over-smoothed)
        """
        # Method 1: High-frequency loss ratio
        # Compare high-freq energy to mid-freq energy
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        gaussian = cv2.GaussianBlur(gray, (7, 7), 2.0)
        mid_freq = gray - gaussian
        
        high_freq_energy = np.mean(np.abs(laplacian))
        mid_freq_energy = np.mean(np.abs(mid_freq)) + 1e-10
        
        # Low ratio = over-smoothed (high freq lost relative to mid freq)
        freq_ratio = high_freq_energy / mid_freq_energy
        
        # Method 2: Gradient histogram analysis
        # Over-smoothed images have narrow gradient distribution
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_mag = np.sqrt(sobel_x**2 + sobel_y**2)
        
        # Coefficient of variation of gradients
        # Over-smoothed = many similar (low) gradients = low std
        gradient_cv = np.std(gradient_mag) / (np.mean(gradient_mag) + 1e-10)
        
        # Method 3: Edge crispness
        edges = cv2.Canny(gray.astype(np.uint8), 50, 150)
        edge_density = np.sum(edges > 0) / edges.size
        
        # Combine indicators
        # Low freq_ratio = over-smoothed
        smoothing_from_freq = max(0, 100 - freq_ratio * 50)
        
        # Low gradient_cv = over-smoothed
        smoothing_from_gradient = max(0, 100 - gradient_cv * 80)
        
        # Low edge_density = over-smoothed
        smoothing_from_edges = max(0, 100 - edge_density * 2000)
        
        # Weighted combination
        smoothing_score = (
            0.4 * smoothing_from_freq +
            0.35 * smoothing_from_gradient +
            0.25 * smoothing_from_edges
        )
        
        return float(min(100, max(0, smoothing_score)))
    
    def _classify_texture_quality(
        self,
        high_freq: float,
        microcontrast: float,
        smoothing: float
    ) -> str:
        """Classify overall texture quality."""
        # Good texture: high freq + high contrast + low smoothing
        texture_score = (high_freq + microcontrast) / 2 - smoothing * 0.5
        
        if texture_score >= 60:
            return 'excellent'
        elif texture_score >= 40:
            return 'good'
        elif texture_score >= 20:
            return 'moderate'
        else:
            return 'over_smoothed'
    
    def _default_result(self) -> Dict[str, Any]:
        """Return default result when analysis cannot be performed."""
        return {
            'high_freq_energy': 50.0,
            'edge_microcontrast': 50.0,
            'texture_variance': 500.0,
            'smoothing_level': 25.0,
            'high_freq_std': 0.0,
            'smoothing_consistency': 0.0,
            'frames_analyzed': 0,
            'texture_quality': 'unknown',
        }


# =============================================================================
# STANDALONE USAGE
# =============================================================================

if __name__ == '__main__':
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python texture_analyzer.py <video_path>")
        sys.exit(1)
    
    video_path = sys.argv[1]
    
    # Extract some frames
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Cannot open video: {video_path}")
        sys.exit(1)
    
    frames = []
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Sample 10 frames evenly
    for i in range(10):
        frame_idx = int(i * frame_count / 10)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if ret and frame is not None:
            frames.append(frame)
    
    cap.release()
    
    # Analyze
    analyzer = TextureAnalyzer()
    result = analyzer.analyze_texture_preservation(frames)
    
    print("\n📊 Texture Preservation Analysis:")
    print(f"   High-Freq Energy: {result['high_freq_energy']:.1f}/100")
    print(f"   Edge Micro-Contrast: {result['edge_microcontrast']:.1f}/100")
    print(f"   Texture Variance: {result['texture_variance']:.1f}")
    print(f"   Smoothing Level (penalty): {result['smoothing_level']:.1f}/100")
    print(f"   Quality: {result['texture_quality']}")
