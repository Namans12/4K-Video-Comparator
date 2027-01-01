"""
HDR Implementation Quality Module

Evaluates the actual quality of HDR grading beyond just format detection.
A poorly implemented Dolby Vision file shouldn't automatically beat a 
well-graded HDR10 or SDR master.

Analyzes:
- Shadow detail (0.1-5% region): entropy & variance
- Midtones (20-60% range): contrast & local variance  
- Highlights (95-99.9% band): clipping ratio & detail

Uses PQ/HLG transfer functions to map code values to approximate nits.
"""

import cv2
import numpy as np
import logging
from typing import Dict, List, Tuple, Optional, Any
from scipy import ndimage
from scipy.stats import entropy as scipy_entropy


# =============================================================================
# PQ (SMPTE ST 2084) / HLG helpers - code value <-> absolute nits
# =============================================================================
_PQ_M1 = 0.1593017578125
_PQ_M2 = 78.84375
_PQ_C1 = 0.8359375
_PQ_C2 = 18.8515625
_PQ_C3 = 18.6875

# "Fake HDR" = SDR placed in a PQ container: highlights never leave SDR-ish levels.
# SDR reference white is 100 nits (HDR reference white 203 nits), so a genuine HDR
# grade essentially always carries specular highlights well beyond ~250 nits.
FAKE_HDR_SUSTAINED_PEAK_NITS = 250.0   # sustained (high-percentile-of-frames) peak ceiling
FAKE_HDR_HEADROOM_NITS = 400.0         # any frame with brighter extreme highlights = real HDR


def pq_nits_to_signal(nits):
    """PQ inverse EOTF: absolute luminance (cd/m2, 0-10000) -> non-linear signal (0-1)."""
    y = np.power(np.clip(np.asarray(nits, dtype=np.float64), 0.0, 10000.0) / 10000.0, _PQ_M1)
    return np.power((_PQ_C1 + _PQ_C2 * y) / (1.0 + _PQ_C3 * y), _PQ_M2)


def pq_signal_to_nits(signal):
    """PQ EOTF: non-linear signal (0-1) -> absolute luminance (cd/m2, 0-10000)."""
    e = np.power(np.clip(np.asarray(signal, dtype=np.float64), 0.0, 1.0), 1.0 / _PQ_M2)
    num = np.maximum(e - _PQ_C1, 0.0)
    den = _PQ_C2 - _PQ_C3 * e
    return 10000.0 * np.power(num / np.where(den == 0, 1e-12, den), 1.0 / _PQ_M1)


def code_to_signal(code, bit_depth: int = 8, limited_range: bool = False):
    """
    Integer code value -> normalised 0-1 signal.

    limited_range=True uses video levels (16-235 at 8-bit, scaled by 2**(bd-8));
    False uses full range (0..2**bd-1).
    """
    code = np.asarray(code, dtype=np.float64)
    if limited_range:
        shift = float(2 ** (int(bit_depth) - 8))
        return np.clip((code - 16.0 * shift) / (219.0 * shift), 0.0, 1.0)
    return np.clip(code / float((2 ** int(bit_depth)) - 1), 0.0, 1.0)


def hlg_signal_to_nits(signal, peak_nits: float = 1000.0):
    """HLG signal (0-1) -> display nits on a ``peak_nits`` display (system gamma 1.2)."""
    e = np.clip(np.asarray(signal, dtype=np.float64), 0.0, 1.0)
    a, b, c = 0.17883277, 0.28466892, 0.55991073
    scene = np.where(e <= 0.5, (e ** 2) / 3.0, (np.exp((e - c) / a) + b) / 12.0)
    return peak_nits * np.power(scene, 1.2)


class HDRImplementationAnalyzer:
    """Analyzes HDR implementation quality beyond format metadata."""
    
    # PQ (SMPTE ST 2084) constants
    PQ_M1 = 0.1593017578125
    PQ_M2 = 78.84375
    PQ_C1 = 0.8359375
    PQ_C2 = 18.8515625
    PQ_C3 = 18.6875
    
    # Reference nits values
    SDR_PEAK_NITS = 100.0
    HDR_PEAK_NITS = 10000.0
    
    # Luminance region thresholds (normalized 0-1)
    SHADOW_MIN = 0.001       # 0.1% - absolute black threshold
    SHADOW_MAX = 0.05        # 5% - shadow region upper bound
    MIDTONE_MIN = 0.20       # 20% - midtone region lower bound
    MIDTONE_MAX = 0.60       # 60% - midtone region upper bound
    HIGHLIGHT_MIN = 0.95     # 95% - highlight region lower bound
    HIGHLIGHT_MAX = 0.999    # 99.9% - clipping threshold
    
    # Quality thresholds
    BLACK_CRUSH_SEVERE = 0.10    # >10% crushed = severe
    BLACK_CRUSH_HIGH = 0.05     # >5% = high
    BLACK_CRUSH_MEDIUM = 0.02   # >2% = medium
    BLACK_CRUSH_LOW = 0.01      # >1% = low
    
    CLIPPING_SEVERE = 0.05      # >5% clipped = severe
    CLIPPING_HIGH = 0.02        # >2% = high
    CLIPPING_MEDIUM = 0.01      # >1% = medium
    CLIPPING_LOW = 0.005        # >0.5% = low
    
    RAISED_BLACKS_SEVERE = 0.08  # Min percentile >8% = severe
    RAISED_BLACKS_HIGH = 0.05   # >5% = high
    RAISED_BLACKS_MEDIUM = 0.03 # >3% = medium
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        """Initialize HDR implementation analyzer."""
        self.logger = logger or logging.getLogger(__name__)
    
    def pq_eotf(self, code_value: np.ndarray) -> np.ndarray:
        """
        PQ (Perceptual Quantizer) EOTF - converts code values to linear light.
        
        Args:
            code_value: Normalized code values (0-1)
            
        Returns:
            Linear light values (0-1, where 1 = 10000 nits)
        """
        # Clamp to valid range
        E = np.clip(code_value, 0, 1)
        
        # Avoid division by zero
        E_m2 = np.power(E, 1.0 / self.PQ_M2)
        
        numerator = np.maximum(E_m2 - self.PQ_C1, 0)
        denominator = self.PQ_C2 - self.PQ_C3 * E_m2
        
        # Avoid division by zero
        denominator = np.where(denominator == 0, 1e-10, denominator)
        
        Y = np.power(numerator / denominator, 1.0 / self.PQ_M1)
        
        return Y
    
    def hlg_oetf_inverse(self, code_value: np.ndarray) -> np.ndarray:
        """
        HLG (Hybrid Log-Gamma) inverse OETF - converts code values to linear.
        
        Args:
            code_value: Normalized code values (0-1)
            
        Returns:
            Linear light values (0-1)
        """
        a = 0.17883277
        b = 0.28466892
        c = 0.55991073
        
        E = np.clip(code_value, 0, 1)
        
        # HLG has two regions
        linear = np.where(
            E <= 0.5,
            (E ** 2) / 3.0,
            (np.exp((E - c) / a) + b) / 12.0
        )
        
        return linear
    
    def code_to_nits(self, code_value: np.ndarray, transfer_function: str = 'pq',
                     bit_depth: int = 10) -> np.ndarray:
        """
        Convert code values to approximate nits.
        
        Args:
            code_value: Raw code values (0-1023 for 10-bit)
            transfer_function: 'pq', 'hlg', or 'sdr'
            bit_depth: Bit depth of the video
            
        Returns:
            Approximate nits values
        """
        # Normalize to 0-1
        max_code = (2 ** bit_depth) - 1
        normalized = code_value / max_code
        
        if transfer_function == 'pq':
            linear = self.pq_eotf(normalized)
            nits = linear * self.HDR_PEAK_NITS
        elif transfer_function == 'hlg':
            linear = self.hlg_oetf_inverse(normalized)
            # HLG nominal peak is ~1000 nits
            nits = linear * 1000.0
        else:  # SDR
            # Gamma 2.4
            linear = np.power(normalized, 2.4)
            nits = linear * self.SDR_PEAK_NITS
        
        return nits
    
    def analyze_frame(self, frame: np.ndarray, 
                      transfer_function: str = 'pq',
                      bit_depth: int = 10) -> Dict[str, float]:
        """
        Analyze HDR implementation quality of a single frame.
        
        Args:
            frame: BGR frame
            transfer_function: 'pq', 'hlg', or 'sdr'
            bit_depth: Bit depth of the video
            
        Returns:
            Dictionary with implementation quality metrics
        """
        # Convert to YUV to get luminance
        if len(frame.shape) == 3:
            yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)
            y_channel = yuv[:, :, 0].astype(np.float32)
        else:
            y_channel = frame.astype(np.float32)
        
        # Fixed analysis resolution. Every region metric below is a per-pixel gradient or
        # block statistic, so running it at native resolution made a 4K frame and a 1080p
        # frame of the same content score differently (~50% on midtone_detail). Frames
        # already at or below 1280x720 (or the comparator's 1080-wide analysis frames) are
        # left untouched.
        h, w = y_channel.shape[:2]
        if h > 720 or w > 1280:
            s = min(720.0 / h, 1280.0 / w)
            y_channel = cv2.resize(
                y_channel, (max(1, int(w * s)), max(1, int(h * s))),
                interpolation=cv2.INTER_AREA
            )

        # Normalise by the array's real full-scale code value. OpenCV hands back uint8
        # frames even for 10-bit sources, so uint8 is divided by 255 whatever bit_depth
        # says. The old "if max <= 255: multiply by 4, divide by 2**bit_depth-1" heuristic
        # topped out at 0.997, so pure-white pixels never reached HIGHLIGHT_MAX and the
        # clipping ratio/penalty was always 0; with bit_depth=8 it made frames 4x too bright.
        if frame.dtype == np.uint8:
            max_val = 255.0
        else:
            if frame.dtype != np.uint16 and np.max(y_channel) <= 255:
                y_channel = y_channel * 4  # legacy float input: 8-bit scale -> 10-bit range
            max_val = float((2 ** bit_depth) - 1)
        normalized = y_channel / max_val
        
        # Analyze different luminance regions
        shadow_metrics = self._analyze_shadows(normalized)
        midtone_metrics = self._analyze_midtones(normalized)
        highlight_metrics = self._analyze_highlights(normalized)
        
        # Overall distribution analysis
        distribution_metrics = self._analyze_distribution(normalized)
        
        # Calculate implementation scores
        shadow_score = self._calculate_shadow_score(shadow_metrics)
        midtone_score = self._calculate_midtone_score(midtone_metrics)
        highlight_score = self._calculate_highlight_score(highlight_metrics)
        
        # Calculate penalties
        black_crush_penalty = self._calculate_black_crush_penalty(shadow_metrics)
        clipping_penalty = self._calculate_clipping_penalty(highlight_metrics)
        raised_blacks_penalty = self._calculate_raised_blacks_penalty(shadow_metrics)
        
        # Overall implementation quality (0-100)
        implementation_score = (
            shadow_score * 0.3 +
            midtone_score * 0.4 +
            highlight_score * 0.3
        )
        
        return {
            # Shadow analysis (0.1-5% region)
            'shadow_entropy': shadow_metrics['entropy'],
            'shadow_variance': shadow_metrics['variance'],
            'shadow_detail': shadow_metrics['detail'],
            'shadow_min_percentile': shadow_metrics['min_percentile'],
            'shadow_score': shadow_score,
            
            # Midtone analysis (20-60% region)
            'midtone_contrast': midtone_metrics['contrast'],
            'midtone_variance': midtone_metrics['local_variance'],
            'midtone_detail': midtone_metrics['detail'],
            'midtone_score': midtone_score,
            
            # Highlight analysis (95-99.9% region)
            'highlight_clipping_ratio': highlight_metrics['clipping_ratio'],
            'highlight_detail': highlight_metrics['detail'],
            'highlight_headroom': highlight_metrics['headroom'],
            'highlight_score': highlight_score,
            
            # Distribution metrics
            'luminance_mean': distribution_metrics['mean'],
            'luminance_std': distribution_metrics['std'],
            'dynamic_range_used': distribution_metrics['range_used'],
            
            # Penalties
            'black_crush_penalty': black_crush_penalty,
            'clipping_penalty': clipping_penalty,
            'raised_blacks_penalty': raised_blacks_penalty,
            
            # Overall scores
            'implementation_score': implementation_score,
            'total_penalty': black_crush_penalty + clipping_penalty + raised_blacks_penalty
        }
    
    def _analyze_shadows(self, normalized: np.ndarray) -> Dict[str, float]:
        """
        Analyze shadow region (0.1-5% luminance range).
        Good HDR should have detail in shadows, not crushed blacks.
        """
        # Get shadow region mask using class constants
        shadow_mask = (normalized >= self.SHADOW_MIN) & (normalized <= self.SHADOW_MAX)
        shadow_pixels = normalized[shadow_mask]
        
        if len(shadow_pixels) < 100:
            # Not enough shadow pixels
            return {
                'entropy': 0.0,
                'variance': 0.0,
                'detail': 0.0,
                'min_percentile': float(np.percentile(normalized, 0.1)),
                'pixel_count': len(shadow_pixels),
                'crushed_ratio': 0.0
            }
        
        # Calculate entropy (information content in shadows)
        hist, _ = np.histogram(shadow_pixels, bins=50, range=(0, self.SHADOW_MAX))
        hist = hist / hist.sum() + 1e-10  # Normalize and avoid log(0)
        shadow_entropy = scipy_entropy(hist)
        
        # Calculate variance in shadow region
        shadow_variance = float(np.var(shadow_pixels))
        
        # Calculate local detail using gradient
        shadow_region = normalized.copy()
        shadow_region[~shadow_mask] = 0
        gradient = ndimage.sobel(shadow_region)
        shadow_detail = float(np.mean(np.abs(gradient[shadow_mask]))) if np.any(shadow_mask) else 0
        
        # Check for crushed blacks (too many pixels at exactly 0)
        crushed_ratio = float(np.sum(normalized < self.SHADOW_MIN) / normalized.size)
        
        return {
            'entropy': float(shadow_entropy),
            'variance': shadow_variance,
            'detail': shadow_detail,
            'min_percentile': float(np.percentile(normalized, 0.1)),
            'pixel_count': len(shadow_pixels),
            'crushed_ratio': crushed_ratio
        }
    
    def _analyze_midtones(self, normalized: np.ndarray) -> Dict[str, float]:
        """
        Analyze midtone region (20-60% luminance range).
        This is where skin tones and most image detail lives.
        """
        # Get midtone region mask using class constants
        midtone_mask = (normalized >= self.MIDTONE_MIN) & (normalized <= self.MIDTONE_MAX)
        midtone_pixels = normalized[midtone_mask]
        
        if len(midtone_pixels) < 100:
            return {
                'contrast': 0.0,
                'local_variance': 0.0,
                'detail': 0.0,
                'pixel_count': len(midtone_pixels)
            }
        
        # Calculate contrast (range within midtones)
        midtone_contrast = float(np.percentile(midtone_pixels, 95) - np.percentile(midtone_pixels, 5))
        
        # Calculate local variance using block-based analysis
        h, w = normalized.shape
        block_size = 32
        local_variances = []
        
        for y in range(0, h - block_size, block_size):
            for x in range(0, w - block_size, block_size):
                block = normalized[y:y+block_size, x:x+block_size]
                block_mask = (block >= self.MIDTONE_MIN) & (block <= self.MIDTONE_MAX)
                if np.sum(block_mask) > 50:
                    local_variances.append(np.var(block[block_mask]))
        
        local_variance = float(np.mean(local_variances)) if local_variances else 0.0
        
        # Calculate detail in midtones
        midtone_region = normalized.copy()
        midtone_region[~midtone_mask] = 0.4  # Neutral value
        gradient = ndimage.sobel(midtone_region)
        midtone_detail = float(np.mean(np.abs(gradient[midtone_mask]))) if np.any(midtone_mask) else 0
        
        return {
            'contrast': midtone_contrast,
            'local_variance': local_variance,
            'detail': midtone_detail,
            'pixel_count': len(midtone_pixels)
        }
    
    def _analyze_highlights(self, normalized: np.ndarray) -> Dict[str, float]:
        """
        Analyze highlight region (95-99.9% luminance range).
        Good HDR should preserve detail in highlights, not clip them.
        """
        # Get highlight region mask using class constants
        highlight_mask = (normalized >= self.HIGHLIGHT_MIN) & (normalized <= self.HIGHLIGHT_MAX)
        highlight_pixels = normalized[highlight_mask]
        
        # Check for hard clipping (pixels at max value)
        clipped_mask = normalized >= self.HIGHLIGHT_MAX
        clipping_ratio = float(np.sum(clipped_mask) / normalized.size)
        
        if len(highlight_pixels) < 50:
            return {
                'clipping_ratio': clipping_ratio,
                'detail': 0.0,
                'headroom': float(1.0 - np.percentile(normalized, 99.9)),
                'pixel_count': len(highlight_pixels)
            }
        
        # Calculate detail in highlights
        highlight_region = normalized.copy()
        highlight_region[~highlight_mask] = 0.97
        gradient = ndimage.sobel(highlight_region)
        highlight_detail = float(np.mean(np.abs(gradient[highlight_mask]))) if np.any(highlight_mask) else 0
        
        # Calculate headroom (how much space below clipping)
        headroom = float(1.0 - np.percentile(normalized, 99.9))
        
        return {
            'clipping_ratio': clipping_ratio,
            'detail': highlight_detail,
            'headroom': headroom,
            'pixel_count': len(highlight_pixels)
        }
    
    def _analyze_distribution(self, normalized: np.ndarray) -> Dict[str, float]:
        """Analyze overall luminance distribution."""
        return {
            'mean': float(np.mean(normalized)),
            'std': float(np.std(normalized)),
            'range_used': float(np.percentile(normalized, 99) - np.percentile(normalized, 1)),
            'min': float(np.min(normalized)),
            'max': float(np.max(normalized))
        }
    
    def _calculate_shadow_score(self, shadow_metrics: Dict[str, float]) -> float:
        """Calculate shadow quality score (0-100)."""
        # High entropy = good detail differentiation in shadows
        entropy_score = min(shadow_metrics['entropy'] / 3.0, 1.0) * 40
        
        # Some variance is good (not flat)
        variance_score = min(shadow_metrics['variance'] * 1000, 1.0) * 30
        
        # Detail preservation
        detail_score = min(shadow_metrics['detail'] * 100, 1.0) * 30
        
        return float(entropy_score + variance_score + detail_score)
    
    def _calculate_midtone_score(self, midtone_metrics: Dict[str, float]) -> float:
        """Calculate midtone quality score (0-100)."""
        # Good contrast in midtones
        contrast_score = min(midtone_metrics['contrast'] / 0.3, 1.0) * 40
        
        # Local variance indicates texture
        variance_score = min(midtone_metrics['local_variance'] * 500, 1.0) * 30
        
        # Detail preservation
        detail_score = min(midtone_metrics['detail'] * 50, 1.0) * 30
        
        return float(contrast_score + variance_score + detail_score)
    
    def _calculate_highlight_score(self, highlight_metrics: Dict[str, float]) -> float:
        """Calculate highlight quality score (0-100)."""
        # Low clipping is good
        clipping_penalty = highlight_metrics['clipping_ratio'] * 100
        clipping_score = max(0, 40 - clipping_penalty * 40)
        
        # Detail in highlights
        detail_score = min(highlight_metrics['detail'] * 100, 1.0) * 30
        
        # Some headroom is good
        headroom_score = min(highlight_metrics['headroom'] * 100, 1.0) * 30
        
        return float(clipping_score + detail_score + headroom_score)
    
    def _calculate_black_crush_penalty(self, shadow_metrics: Dict[str, float]) -> float:
        """Calculate penalty for crushed blacks (0-20 points)."""
        crushed_ratio = shadow_metrics.get('crushed_ratio', 0)
        
        # Use class constants for thresholds
        if crushed_ratio > self.BLACK_CRUSH_SEVERE:
            return 20.0
        elif crushed_ratio > self.BLACK_CRUSH_HIGH:
            return 15.0
        elif crushed_ratio > self.BLACK_CRUSH_MEDIUM:
            return 10.0
        elif crushed_ratio > self.BLACK_CRUSH_LOW:
            return 5.0
        return 0.0
    
    def _calculate_clipping_penalty(self, highlight_metrics: Dict[str, float]) -> float:
        """Calculate penalty for highlight clipping (0-20 points)."""
        clipping_ratio = highlight_metrics.get('clipping_ratio', 0)
        
        # Use class constants for thresholds
        if clipping_ratio > self.CLIPPING_SEVERE:
            return 20.0
        elif clipping_ratio > self.CLIPPING_HIGH:
            return 15.0
        elif clipping_ratio > self.CLIPPING_MEDIUM:
            return 10.0
        elif clipping_ratio > self.CLIPPING_LOW:
            return 5.0
        return 0.0
    
    def _calculate_raised_blacks_penalty(self, shadow_metrics: Dict[str, float]) -> float:
        """Calculate penalty for raised/washed-out blacks (0-15 points)."""
        min_percentile = shadow_metrics.get('min_percentile', 0)
        
        # Use class constants for thresholds
        if min_percentile > self.RAISED_BLACKS_SEVERE:
            return 15.0  # Severely washed out
        elif min_percentile > self.RAISED_BLACKS_HIGH:
            return 10.0
        elif min_percentile > self.RAISED_BLACKS_MEDIUM:
            return 5.0
        return 0.0
    
    def detect_fake_hdr(
        self,
        frames: List[np.ndarray],
        hdr_format: Optional[str] = None,
        limited_range: bool = False,
        bit_depth: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Detect if HDR content is actually upconverted SDR ("Fake HDR").

        "Fake" means SDR content placed in a PQ (or HLG) container: highlights never
        exceed SDR-ish levels. Peak code values are converted to ABSOLUTE NITS with the
        PQ inverse EOTF (an 8-bit code threshold is wrong: 1000-nit genuine HDR10 is
        only ~192/255 full range, ~181 limited), and the decision is taken over the
        whole frame set, because individual dark scenes legitimately peak low:

          * sustained peak = 90th percentile over frames of each frame's 99.9th-pct luma (nits)
          * headroom       = brightest 99.99th-pct luma over all frames (nits)
          * fake           = sustained peak <= 250 nits AND headroom <= 400 nits

        Histogram clustering and low colour volume are reported and raise ``confidence``
        but cannot flag a stream on their own.

        Args:
            frames: BGR frames as delivered by OpenCV (uint8, already range-expanded to
                full range by the decoder) or uint16 native-range frames.
            hdr_format: Expected HDR format; if it names HLG the HLG curve is used,
                otherwise PQ.
            limited_range: True if the code values are still video range (16-235).
                OpenCV/swscale BGR output is full range, hence the default False.
            bit_depth: Bit depth of uint16 frames (inferred from the data if omitted).

        Returns:
            Dict with is_fake, confidence (0-1), reason, indicators.
        """
        if not frames:
            return {
                'is_fake': False,
                'confidence': 0.0,
                'reason': 'No frames to analyze',
                'indicators': {}
            }

        is_hlg = 'hlg' in str(hdr_format or '').lower()
        indicators = {
            'midtone_clustering': 0.0,
            'low_peak_brightness': 0.0,
            'low_color_volume': 0.0
        }

        midtone_pcts = []
        frame_peak_nits = []
        frame_headroom_nits = []
        peak_codes = []
        wcg_percentages = []

        for frame in frames[:15]:  # Analyze up to 15 frames
            if frame.dtype == np.uint8:
                bd = 8
                frame8 = frame
            else:
                bd = int(bit_depth) if bit_depth else (
                    10 if frame.max() <= 1023 else 12 if frame.max() <= 4095 else 16)
                frame8 = np.clip(frame.astype(np.float64) * (255.0 / ((1 << bd) - 1)),
                                 0, 255).astype(np.uint8)

            color = frame8.ndim == 3 and frame8.shape[2] >= 3
            gray = cv2.cvtColor(frame8, cv2.COLOR_BGR2GRAY) if color else frame8
            hsv = cv2.cvtColor(frame8, cv2.COLOR_BGR2HSV) if color else None

            # Check 1: Histogram clustering (informational)
            midtones = np.sum((gray >= 64) & (gray < 192))  # 25-75%
            midtone_pcts.append((midtones / gray.size) * 100)

            # Check 2: Peak luminance in nits. Y' with BT.2020 weights on the
            # non-linear signal (BGR order), at the frame's real code scale.
            if color:
                f = frame.astype(np.float32)
                luma_code = 0.0593 * f[:, :, 0] + 0.6780 * f[:, :, 1] + 0.2627 * f[:, :, 2]
            else:
                luma_code = frame.astype(np.float32)
            signal = code_to_signal(luma_code, bd, limited_range)
            nits = hlg_signal_to_nits(signal) if is_hlg else pq_signal_to_nits(signal)
            p999, p9999 = np.percentile(nits, [99.9, 99.99])
            frame_peak_nits.append(float(p999))
            frame_headroom_nits.append(float(p9999))
            peak_codes.append(float(np.percentile(luma_code, 99.9)))

            # Check 3: Color volume (WCG usage)
            if hsv is not None:
                wcg_percentages.append((np.sum(hsv[:, :, 1] > 180) / hsv[:, :, 1].size) * 100)
            else:
                wcg_percentages.append(0.0)

        avg_midtone_pct = float(np.mean(midtone_pcts))
        avg_wcg_pct = float(np.mean(wcg_percentages))
        sustained_peak_nits = float(np.percentile(frame_peak_nits, 90))
        headroom_nits = float(np.max(frame_headroom_nits))
        avg_peak_code = float(np.mean(peak_codes))

        if avg_midtone_pct > 80:
            indicators['midtone_clustering'] = min((avg_midtone_pct - 80) / 15, 1.0)
        if sustained_peak_nits < FAKE_HDR_SUSTAINED_PEAK_NITS:
            indicators['low_peak_brightness'] = min(
                (FAKE_HDR_SUSTAINED_PEAK_NITS - sustained_peak_nits) / 100.0, 1.0)
        if avg_wcg_pct < 2:
            indicators['low_color_volume'] = min((2 - avg_wcg_pct) / 2, 1.0)

        # The verdict is gated on absolute luminance: no highlight headroom beyond SDR.
        is_fake = (sustained_peak_nits <= FAKE_HDR_SUSTAINED_PEAK_NITS
                   and headroom_nits <= FAKE_HDR_HEADROOM_NITS)

        corroboration = (indicators['midtone_clustering'] * 0.5
                         + indicators['low_color_volume'] * 0.5)
        if is_fake:
            fake_score = 0.6 + 0.2 * indicators['low_peak_brightness'] + 0.2 * corroboration
        else:
            fake_score = min(0.45, 0.35 * indicators['low_peak_brightness'] + 0.1 * corroboration)

        reasons = []
        if sustained_peak_nits <= FAKE_HDR_SUSTAINED_PEAK_NITS:
            reasons.append(
                f"sustained peak only {sustained_peak_nits:.0f} nits "
                f"(brightest highlights {headroom_nits:.0f} nits, SDR range)")
        if indicators['midtone_clustering'] > 0.3:
            reasons.append(f"histogram clustered in midtones ({avg_midtone_pct:.1f}%)")
        if indicators['low_color_volume'] > 0.3:
            reasons.append(f"minimal wide color gamut usage ({avg_wcg_pct:.1f}%)")

        if is_fake:
            reason = f"Fake HDR detected: {', '.join(reasons)}"
        elif reasons:
            reason = f"Possible fake HDR indicators: {', '.join(reasons)}"
        else:
            reason = "HDR content appears genuine"

        return {
            'is_fake': bool(is_fake),
            'confidence': float(fake_score),
            'reason': reason,
            'indicators': {
                'midtone_clustering_pct': avg_midtone_pct,
                'peak_brightness': avg_peak_code,
                'peak_nits': sustained_peak_nits,
                'headroom_nits': headroom_nits,
                'wcg_usage_pct': avg_wcg_pct,
                'scores': indicators
            }
        }

    def get_grade_description(
        self,
        implementation_score: float,
        fake_hdr_result: Optional[Dict] = None
    ) -> str:
        """
        Get human-readable description of HDR implementation quality.
        
        Args:
            implementation_score: Score from analyze_video (0-100)
            fake_hdr_result: Optional result from detect_fake_hdr
            
        Returns:
            Human-readable quality grade
        """
        if fake_hdr_result and fake_hdr_result.get('is_fake'):
            return "Poor (Fake HDR - upconverted SDR)"
        
        if implementation_score >= 85:
            return "Excellent (Reference quality HDR)"
        elif implementation_score >= 70:
            return "Good (Well-graded HDR)"
        elif implementation_score >= 55:
            return "Fair (Adequate HDR)"
        elif implementation_score >= 40:
            return "Below Average (Weak HDR implementation)"
        else:
            return "Poor (Poorly graded HDR)"
    
    def analyze_video(self, frames: List[np.ndarray],
                      transfer_function: str = 'pq',
                      bit_depth: int = 10) -> Dict[str, float]:
        """
        Analyze HDR implementation quality across multiple frames.
        
        Args:
            frames: List of BGR frames
            transfer_function: 'pq', 'hlg', or 'sdr'
            bit_depth: Bit depth of the video
            
        Returns:
            Aggregated implementation quality metrics
        """
        if not frames:
            return self._get_default_metrics()
        
        all_metrics = []
        for frame in frames:
            try:
                metrics = self.analyze_frame(frame, transfer_function, bit_depth)
                all_metrics.append(metrics)
            except Exception as e:
                self.logger.warning(f"Error analyzing frame for HDR implementation: {e}")
                continue
        
        if not all_metrics:
            return self._get_default_metrics()
        
        # Aggregate metrics
        aggregated = {}
        keys = all_metrics[0].keys()
        
        for key in keys:
            values = [m[key] for m in all_metrics]
            aggregated[key] = float(np.mean(values))
        
        # Add worst-case metrics (important for detecting issues)
        aggregated['worst_shadow_score'] = float(min(m['shadow_score'] for m in all_metrics))
        aggregated['worst_highlight_score'] = float(min(m['highlight_score'] for m in all_metrics))
        aggregated['max_clipping_ratio'] = float(max(m['highlight_clipping_ratio'] for m in all_metrics))
        aggregated['max_black_crush'] = float(max(m['black_crush_penalty'] for m in all_metrics))
        
        # Calculate final HDR implementation score
        aggregated['hdr_implementation_quality'] = self._calculate_final_score(aggregated)
        
        return aggregated
    
    def _calculate_final_score(self, metrics: Dict[str, float]) -> float:
        """
        Calculate final HDR implementation quality score.
        
        Returns a score that can be used to adjust the base HDR format score.
        Range: -20 to +20 (bonus or penalty to base HDR format score)
        """
        implementation_score = metrics.get('implementation_score', 50)
        total_penalty = metrics.get('total_penalty', 0)
        
        # Convert to bonus/penalty
        # Score of 70+ = bonus, score below 50 = penalty
        if implementation_score >= 70:
            bonus = min((implementation_score - 70) / 30 * 10, 10)  # Max +10
        elif implementation_score >= 50:
            bonus = 0
        else:
            bonus = -min((50 - implementation_score) / 50 * 10, 10)  # Max -10
        
        # Subtract penalties
        final_adjustment = bonus - (total_penalty / 5)  # Scale penalties
        
        return float(np.clip(final_adjustment, -20, 20))
    
    def _get_default_metrics(self) -> Dict[str, float]:
        """Return default metrics when analysis fails."""
        return {
            'shadow_entropy': 0.0,
            'shadow_variance': 0.0,
            'shadow_detail': 0.0,
            'shadow_min_percentile': 0.0,
            'shadow_score': 50.0,
            'midtone_contrast': 0.0,
            'midtone_variance': 0.0,
            'midtone_detail': 0.0,
            'midtone_score': 50.0,
            'highlight_clipping_ratio': 0.0,
            'highlight_detail': 0.0,
            'highlight_headroom': 0.0,
            'highlight_score': 50.0,
            'luminance_mean': 0.5,
            'luminance_std': 0.0,
            'dynamic_range_used': 0.0,
            'black_crush_penalty': 0.0,
            'clipping_penalty': 0.0,
            'raised_blacks_penalty': 0.0,
            'implementation_score': 50.0,
            'total_penalty': 0.0,
            'hdr_implementation_quality': 0.0,
            'worst_shadow_score': 50.0,
            'worst_highlight_score': 50.0,
            'max_clipping_ratio': 0.0,
            'max_black_crush': 0.0
        }
    
    def get_implementation_rating(self, score: float) -> str:
        """Get human-readable rating for implementation quality."""
        adjustment = score
        if adjustment >= 10:
            return 'excellent'
        elif adjustment >= 5:
            return 'good'
        elif adjustment >= 0:
            return 'acceptable'
        elif adjustment >= -5:
            return 'poor'
        else:
            return 'bad'


def test_hdr_implementation():
    """Test HDR implementation analyzer."""
    print("Testing HDR Implementation Analyzer...")
    
    analyzer = HDRImplementationAnalyzer()
    
    # Test 1: Good HDR frame (well distributed luminance)
    good_hdr = np.zeros((200, 200), dtype=np.uint8)
    # Create a frame with good distribution
    for i in range(200):
        good_hdr[i, :] = int(i * 1.275)  # Full range 0-255
    # Add some variation
    noise = np.random.randint(-20, 20, (200, 200))
    good_hdr = np.clip(good_hdr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    good_hdr = cv2.cvtColor(good_hdr, cv2.COLOR_GRAY2BGR)
    
    good_result = analyzer.analyze_frame(good_hdr)
    print(f"\nGood HDR frame (full range distribution):")
    print(f"  Shadow score: {good_result['shadow_score']:.1f}")
    print(f"  Midtone score: {good_result['midtone_score']:.1f}")
    print(f"  Highlight score: {good_result['highlight_score']:.1f}")
    print(f"  Implementation score: {good_result['implementation_score']:.1f}")
    print(f"  Total penalty: {good_result['total_penalty']:.1f}")
    
    # Test 2: Crushed blacks
    crushed = np.zeros((200, 200), dtype=np.uint8)
    crushed[:, :] = 30  # Everything starts at low value
    crushed[50:150, 50:150] = 128  # Some midtones
    crushed = cv2.cvtColor(crushed, cv2.COLOR_GRAY2BGR)
    
    crushed_result = analyzer.analyze_frame(crushed)
    print(f"\nCrushed blacks frame:")
    print(f"  Shadow score: {crushed_result['shadow_score']:.1f}")
    print(f"  Black crush penalty: {crushed_result['black_crush_penalty']:.1f}")
    print(f"  Raised blacks penalty: {crushed_result['raised_blacks_penalty']:.1f}")
    print(f"  Implementation score: {crushed_result['implementation_score']:.1f}")
    
    # Test 3: Clipped highlights
    clipped = np.ones((200, 200), dtype=np.uint8) * 128
    clipped[50:150, 50:150] = 255  # Large clipped region
    clipped = cv2.cvtColor(clipped, cv2.COLOR_GRAY2BGR)
    
    clipped_result = analyzer.analyze_frame(clipped)
    print(f"\nClipped highlights frame:")
    print(f"  Highlight score: {clipped_result['highlight_score']:.1f}")
    print(f"  Clipping ratio: {clipped_result['highlight_clipping_ratio']:.4f}")
    print(f"  Clipping penalty: {clipped_result['clipping_penalty']:.1f}")
    print(f"  Implementation score: {clipped_result['implementation_score']:.1f}")
    
    # Test 4: Washed out (raised blacks)
    washed = np.ones((200, 200), dtype=np.uint8) * 50  # No true blacks
    washed[50:150, 50:150] = 180
    washed = cv2.cvtColor(washed, cv2.COLOR_GRAY2BGR)
    
    washed_result = analyzer.analyze_frame(washed)
    print(f"\nWashed out frame (raised blacks):")
    print(f"  Shadow min percentile: {washed_result['shadow_min_percentile']:.4f}")
    print(f"  Raised blacks penalty: {washed_result['raised_blacks_penalty']:.1f}")
    print(f"  Implementation score: {washed_result['implementation_score']:.1f}")
    
    print("\n✅ HDR Implementation Analyzer tests complete!")
    return True


if __name__ == "__main__":
    test_hdr_implementation()
