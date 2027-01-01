#!/usr/bin/env python3
"""
Axis-Based Degradation Scoring System

This module implements the correct mental model for same-movie video comparison:
"Given two distorted versions of the same content, which one preserves the original intent better?"

Instead of treating 26 metrics as independent votes, we organize them into
9 degradation axes with internal evidence and penalties.

Key principles:
1. Metrics are EVIDENCE, not votes
2. Correlated signals don't count multiple times
3. Each axis has a winner (or tie)
4. Final winner = who wins more axes consistently
5. Confidence = consistency of axis wins across scenes
"""

import re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
from enum import Enum
import numpy as np

import brightness_bands as _brightness_bands


NOT_MEASURED = "Not measured: the check gave no result for both files"


class AxisWinner(Enum):
    VIDEO1 = "video1"
    VIDEO2 = "video2"
    TIE = "tie"


# =============================================================================
# SHARED RELEASE-NAME CLASSIFICATION
# =============================================================================
# Used by AxisScorer (pipeline trust) and decision_engine (hard source-class rule)
# so both modules always agree on what a filename is.

_CONTAINER_EXTENSIONS = (
    '.mkv', '.mk3d', '.mka', '.mp4', '.m4v', '.mov', '.avi', '.m2ts', '.mts', '.ts',
    '.webm', '.wmv', '.mpg', '.mpeg', '.vob', '.flv', '.ogv', '.iso',
)
_ENCODE_SIGNATURES = ('x264', 'x265', 'h264', 'h265', 'h.264', 'h.265', 'hevc')
# Release-group tags. Short tags must match as whole tokens (e.g. "yts" must not match
# "Pyts"); long, distinctive tags only need a token start ("GalaxyRG265" is real).
_RELEASE_GROUPS = (
    'sparks', 'yts', 'rarbg', 'galaxyrg', 'tigole', 'qxr', 'cm8', 'cmrg', 'hqmux',
    'epsilon', 'ntb', 'sphd', 'ctrlhd', 'r00t', 'framestor', 'playuhd', 'pter',
    'tepes', 'ncmt',
)
_NOT_ALNUM_BEFORE = r'(?<![a-z0-9])'
_NOT_ALNUM_AFTER = r'(?![a-z0-9])'
_RE_ENCODE_SIG = re.compile(
    _NOT_ALNUM_BEFORE + '(?:' + '|'.join(re.escape(t) for t in _ENCODE_SIGNATURES) + ')')
_RE_RELEASE_GROUP = re.compile(
    _NOT_ALNUM_BEFORE + '(?:'
    + '|'.join(re.escape(t) + (_NOT_ALNUM_AFTER if len(t) <= 4 else '') for t in _RELEASE_GROUPS)
    + ')')
# Whole-token only: a bare substring test for "cam" classified titles such as
# "American.Sniper" or "Camp.Rock" as cam rips.
_RE_CAM = re.compile(
    _NOT_ALNUM_BEFORE
    + r'(?:cam|hdcam|camrip|telesync|hdts|ts|hdtc|tc|telecine)' + _NOT_ALNUM_AFTER)
_RE_BARE_WEB = re.compile(r'(?<![a-z0-9])web(?![a-z0-9])')


def _release_name_stem(filename: str) -> str:
    """Lower-cased base name with a known container extension removed."""
    name = str(filename or '').replace(chr(92), '/').rsplit('/', 1)[-1].strip().lower()
    for ext in _CONTAINER_EXTENSIONS:
        if name.endswith(ext) and len(name) > len(ext):
            return name[:-len(ext)]
    return name


def classify_release_name(filename: str) -> str:
    """
    Classify a release name into one of:
    'remux', 'web-dl', 'webrip', 'hdtv', 'cam', 'encode', 'bluray', 'dvdrip', 'unknown'.

    The container extension (.mkv/.mp4/.m2ts/.ts/...) is stripped first and never
    contributes: ``Movie.WEB-DL.x265.mkv`` and ``Movie.WEB-DL.x265.mp4`` are identical.
    Explicit source tags (REMUX, WEB-DL, WEBRip, HDTV, CAM/TS/TC) take precedence over
    generic x264/x265 tags; an encode signature plus a known release-group tag
    classifies as 'encode'; a bare BluRay/BDRip tag is 'bluray'.
    """
    name = _release_name_stem(filename)

    if 'remux' in name:
        return 'remux'
    if 'webrip' in name or 'web-rip' in name:
        return 'webrip'
    if 'web-dl' in name or 'webdl' in name or _RE_BARE_WEB.search(name):
        return 'web-dl'
    if 'hdtv' in name:
        return 'hdtv'
    if _RE_CAM.search(name):
        return 'cam'
    if _RE_ENCODE_SIG.search(name) and _RE_RELEASE_GROUP.search(name):
        return 'encode'
    if 'bluray' in name or 'blu-ray' in name or 'bdrip' in name or 'brrip' in name:
        return 'bluray'
    if 'dvdrip' in name or 'dvd-rip' in name:
        return 'dvdrip'
    return 'unknown'


@dataclass
class AxisEvidence:
    """Evidence for a single degradation axis"""
    name: str
    value_v1: float
    value_v2: float
    weight: float = 1.0  # Weight within axis
    higher_is_better: bool = True


@dataclass
class AxisResult:
    """Result for a single degradation axis"""
    axis_name: str
    display_name: str
    description: str
    
    # Evidence scores (positive signals)
    evidence_v1: float
    evidence_v2: float
    
    # Penalty scores (negative signals)  
    penalty_v1: float
    penalty_v2: float
    
    # Final axis scores
    score_v1: float  # evidence_v1 - penalty_v1
    score_v2: float  # evidence_v2 - penalty_v2
    
    # Winner determination (LEGACY - use delta instead)
    winner: AxisWinner
    margin: float  # Absolute difference
    confidence: float  # 0-1, how decisive this axis is
    
    # Contributing metrics (for transparency)
    evidence_metrics: List[str]
    penalty_metrics: List[str]
    
    # NEW: Continuous delta scoring (preserves micro-differences)
    delta: float = 0.0  # -100 to +100: negative=V2 wins, positive=V1 wins, ~0=tie
    significance: float = 0.0  # 0-1: statistical significance of delta (replaces binary win/lose)

    # NEW: Stability (frame-to-frame consistency)
    stability: float = 1.0  # 0-1, higher = more stable across frames
    stability_std: float = 0.0  # Std dev of per-frame delta (raw score units)
    
    # NEW: Active flag - False if axis should be excluded from scoring
    active: bool = True
    inactive_reason: str = ""


@dataclass
class SceneAxisWins:
    """Track axis wins per scene type"""
    scene_type: str  # 'dark', 'bright', 'midtone', 'high_motion', 'high_detail'
    axis_winners: Dict[str, AxisWinner]  # axis_name -> winner
    frame_count: int


@dataclass
class AxisScoringResult:
    """Complete axis-based scoring result"""
    # Overall winner
    winner: AxisWinner
    confidence: float  # 0-100, based on axis win consistency
    
    # Axis-level results
    axis_results: List[AxisResult]
    axis_wins_v1: int
    axis_wins_v2: int
    axis_ties: int
    
    # Scene-level breakdown
    scene_analysis: List[SceneAxisWins]
    
    # Interpretable summary
    strengths_v1: List[str]
    strengths_v2: List[str]
    trade_offs: List[str]

    # Confidence calibration notes (precision mode)
    confidence_notes: List[str] = field(default_factory=list)


# =============================================================================
# DEGRADATION AXIS DEFINITIONS
# =============================================================================

class DegradationAxes:
    """
    The 9 degradation axes for same-movie comparison.
    
    Each axis answers a specific question about which encode preserves
    the original content better in that dimension.
    """
    
    # Axis 1: Detail Preservation
    # Question: "Which encode preserves fine detail without introducing artifacts?"
    DETAIL_PRESERVATION = {
        'name': 'detail_preservation',
        'display_name': 'Detail Preservation',
        'description': 'Preserves fine detail without over-sharpening artifacts',
        'evidence_metrics': ['sharpness', 'acutance', 'edge_preservation', 'detail_variance', 'high_freq_energy'],
        'penalty_metrics': ['halo_score'],  # Over-sharpening penalty
        'evidence_weights': {
            'sharpness': 0.28,
            'acutance': 0.24,
            'edge_preservation': 0.20,
            'detail_variance': 0.16,
            'high_freq_energy': 0.12
        },
        'penalty_weights': {'halo_score': 1.0},
    }
    
    # Axis 2: Noise Handling
    # Question: "Which encode keeps film grain but removes compression noise?"
    NOISE_HANDLING = {
        'name': 'noise_handling', 
        'display_name': 'Noise Handling',
        'description': 'Preserves film grain while minimizing compression noise',
        'evidence_metrics': ['grain_quality'],
        'penalty_metrics': ['chroma_noise', 'compression_noise'],
        'evidence_weights': {'grain_quality': 1.0},
        'penalty_weights': {'chroma_noise': 0.5, 'compression_noise': 0.5},
    }
    
    # Axis 3: Compression Damage
    # Question: "Which encode has fewer encoder scars?"
    COMPRESSION_DAMAGE = {
        'name': 'compression_damage',
        'display_name': 'Compression Damage', 
        'description': 'Fewer visible encoding artifacts (banding, blocking)',
        'evidence_metrics': [],  # No positive evidence, only penalties
        'penalty_metrics': ['banding', 'blocking', 'noise_level'],
        'evidence_weights': {},
        'penalty_weights': {'banding': 0.4, 'blocking': 0.4, 'noise_level': 0.2},
    }
    
    # Axis 4: Motion Integrity
    # Question: "Which encode has correct cadence without blending?"
    MOTION_INTEGRITY = {
        'name': 'motion_integrity',
        'display_name': 'Motion Integrity',
        'description': 'Correct frame cadence without blending or judder',
        'evidence_metrics': ['motion_integrity', 'temporal_consistency'],
        'penalty_metrics': ['frame_blending'],
        'evidence_weights': {'motion_integrity': 0.6, 'temporal_consistency': 0.4},
        'penalty_weights': {'frame_blending': 1.0},
    }
    
    # Axis 5: HDR / Tonemap Fidelity
    # Question: "Which encode has better highlight/shadow/midtone balance?"
    HDR_FIDELITY = {
        'name': 'hdr_fidelity',
        'display_name': 'HDR/Tonemap Fidelity',
        'description': 'Perceptually balanced highlights, shadows, and midtones',
        'evidence_metrics': ['hdr_highlight_score', 'hdr_shadow_score', 'hdr_midtone_score', 
                            'dynamic_range', 'shadow_detail', 'highlight_detail'],
        'penalty_metrics': [],  # Clipping would go here if we had it
        'evidence_weights': {
            'hdr_highlight_score': 0.2, 'hdr_shadow_score': 0.2, 'hdr_midtone_score': 0.2,
            'dynamic_range': 0.15, 'shadow_detail': 0.125, 'highlight_detail': 0.125
        },
        'penalty_weights': {},
    }
    
    # Axis 6: Color Stability
    # Question: "Which encode has fewer unnatural color shifts?"
    COLOR_STABILITY = {
        'name': 'color_stability',
        'display_name': 'Color Stability',
        'description': 'Natural colors without drift or gamut clipping',
        'evidence_metrics': ['color_accuracy', 'saturation'],
        'penalty_metrics': [],  # Delta-E drift would be penalty if comparing to reference
        'evidence_weights': {'color_accuracy': 0.7, 'saturation': 0.3},
        'penalty_weights': {},
    }
    
    # Axis 7: Global Perceptual Quality (Weak Axis)
    # Question: "Does either have obvious aesthetic degradation?"
    # Note: This axis has LOW weight - it's a sanity check, not a primary signal
    PERCEPTUAL_QUALITY = {
        'name': 'perceptual_quality',
        'display_name': 'Perceptual Quality',
        'description': 'Overall aesthetic quality (neural network assessment)',
        'evidence_metrics': ['neural_iqa'],
        'penalty_metrics': ['piqe', 'brisque'],  # These are "lower is better", so they're penalties
        'evidence_weights': {'neural_iqa': 1.0},
        'penalty_weights': {'piqe': 0.5, 'brisque': 0.5},
        'is_weak_axis': True,  # Flag for reduced influence
        'needs_evidence': True,  # Without the neural score there is nothing to compare: the penalties only adjust it
    }
    
    # Axis 8: Texture Preservation (Micro-Axis) - Fix C
    # Question: "Does the encode preserve surface texture without over-smoothing?"
    # Detects DNR (Digital Noise Reduction) damage and texture loss
    TEXTURE_PRESERVATION = {
        'name': 'texture_preservation',
        'display_name': 'Texture Preservation',
        'description': 'Preserves surface textures without over-smoothing (DNR detection)',
        # 'texture_retention' is the only one of these the comparator actually produces.
        # The other three were never emitted, so this axis silently defaulted to 100/100
        # for both files and could never detect the DNR damage it exists to catch.
        'evidence_metrics': ['texture_retention', 'high_freq_energy',
                             'edge_microcontrast', 'texture_variance'],
        'penalty_metrics': ['smoothing_level'],  # Over-smoothing penalty
        'evidence_weights': {'texture_retention': 0.5, 'high_freq_energy': 0.2,
                             'edge_microcontrast': 0.18, 'texture_variance': 0.12},
        'penalty_weights': {'smoothing_level': 1.0},
        'is_micro_axis': True,  # Flag for reduced weight (<=0.2)
        'axis_weight': 0.2,     # Maximum contribution to final score
    }
    
    # Axis 9: Information Preservation (Resolution-Aware)
    # Question: "Does the encode retain spatial and tonal information?"
    # Prevents lower resolution from winning by "looking cleaner"
    # This axis favors the encode that preserved more original information
    INFORMATION_PRESERVATION = {
        'name': 'information_preservation',
        'display_name': 'Information preservation (from file labels)',
        'description': 'From the file labels: size, bit depth and colour sampling; not measured from the pictures',
        'evidence_metrics': ['spatial_information', 'bit_depth_score', 'chroma_subsampling_score'],
        'penalty_metrics': [],  # No penalties, pure evidence-based
        'evidence_weights': {'spatial_information': 0.5, 'bit_depth_score': 0.3, 'chroma_subsampling_score': 0.2},
        'penalty_weights': {},
        'is_weak_axis': True,   # Doesn't decide alone, prevents bad winners
        'axis_weight': 0.5,     # Moderate influence
    }
    
    @classmethod
    def get_all_axes(cls) -> List[Dict]:
        """Return all axis definitions"""
        return [
            cls.DETAIL_PRESERVATION,
            cls.NOISE_HANDLING,
            cls.COMPRESSION_DAMAGE,
            cls.MOTION_INTEGRITY,
            cls.HDR_FIDELITY,
            cls.COLOR_STABILITY,
            cls.PERCEPTUAL_QUALITY,
            cls.TEXTURE_PRESERVATION,  # Micro-axis (Fix C)
            cls.INFORMATION_PRESERVATION,  # Resolution-aware axis (NEW)
        ]


# =============================================================================
# AXIS SCORER
# =============================================================================

class AxisScorer:
    """
    Calculates degradation axis scores from raw metrics.
    
    Key insight: Metrics are EVIDENCE, not votes.
    
    NEW MATH (v3.2.2):
    - axis_score = evidence * exp(-penalty / k)  (exponential decay, not subtraction)
    - Per-axis k values (motion harsh, perceptual forgiving)
    - Both evidence and penalty normalized to 0-100 FIRST
    - Soft ties with margin-based confidence
    - Scene-weighted motion axis
    
    v3.2.3 ADDITIONS:
    - Film grain detection: high_luma_variance + low_chroma_noise = reduce noise penalty
    - Episodic content detection: softer motion k for TV content
    - Texture preservation micro-axis
    """
    
    # Per-axis penalty decay constants (CRITICAL - do not guess)
    # Lower k = harsher penalties, Higher k = more forgiving
    AXIS_K_VALUES = {
        'detail_preservation': 30,   # Penalize halos hard, but keep signal
        'noise_handling': 35,        # Grain ≠ failure, be moderate
        'compression_damage': 25,    # Banding/blocking must hurt
        'motion_integrity': 20,      # Motion defects are FATAL (default for movies)
        'motion_integrity_episodic': 25,  # Softer for TV/episodic content (Fix B)
        'hdr_fidelity': 30,          # Allow stylistic variance
        'color_stability': 40,       # Humans tolerate color drift
        'perceptual_quality': 50,    # Weak tiebreaker only, very forgiving
        'texture_preservation': 35,  # New micro-axis (Fix C)
        'information_preservation': 50,  # No penalties, pure evidence
    }
    
    # Film grain detection thresholds (Fix A)
    GRAIN_LUMA_VARIANCE_THRESHOLD = 8.0   # High luma noise indicates potential grain
    GRAIN_CHROMA_NOISE_THRESHOLD = 3.0    # Low chroma noise indicates grain (not compression)
    GRAIN_LUMA_CHROMA_RATIO_MIN = 2.5     # Luma should dominate for true grain
    GRAIN_PENALTY_REDUCTION = 0.4         # Reduce noise penalty by 60% when grain detected
    
    # Soft tie thresholds (margin-based, not percent-based)
    STRONG_TIE_MARGIN = 3.0   # < 3 points = strong tie
    WEAK_TIE_MARGIN = 8.0     # < 8 points = weak tie (still counts as tie but low confidence)
    STRONG_TIE_REL_PCT = 4.0  # Also require low relative margin for strong tie
    WEAK_TIE_REL_PCT = 10.0   # Relative weak-tie threshold (prevents over-tying low-score axes)
    
    # Weak axis weight multiplier (perceptual quality is a sanity check, not primary signal)
    WEAK_AXIS_MULTIPLIER = 0.5
    
    # Axis reliability coefficients (Refinement 1)
    # Higher = more reliable signal, margins weighted more heavily
    # Lower = less reliable, margins dampened for confidence calculation
    AXIS_RELIABILITY = {
        'motion_integrity': 1.0,        # Most reliable - motion defects are obvious
        'noise_handling': 0.9,          # High reliability - grain vs noise is measurable
        'compression_damage': 0.85,     # Good reliability - blocking/banding detectable
        'hdr_fidelity': 0.8,            # Moderate - stylistic variance exists
        'information_preservation': 0.75,  # Resolution-based, fairly objective
        'detail_preservation': 0.7,     # Lower - hard to separate from sharpening
        'texture_preservation': 0.7,    # Lower - subtle differences
        'color_stability': 0.6,         # Lowest - humans tolerate color shifts
        'perceptual_quality': 0.5,      # Neural net tiebreaker only
    }
    
    # Texture axis activation threshold (Refinement 3)
    # When one video has significantly better texture, it gets a weak win.
    # Was 10.0, calibrated while this axis had no real evidence metrics and always
    # returned 100/100. Now that it scores measured flat-region texture, a real DNR
    # case (12.4% texture loss with edges intact) lands around 6 points, so a 10-point
    # gate suppressed exactly the finding the axis exists to report.
    TEXTURE_ACTIVATION_THRESHOLD = 5.0   # Score difference to activate
    TEXTURE_ACTIVATION_WEIGHT = 0.25     # Weight as fraction of normal axis
    
    # Blur-clean detection: a much lower-resolution file that looks "cleaner" only because it shows clearly less
    # detail than the other file has lost information, it is not better. With as much detail it can win (a sharp 720p
    # copy against a poor 1080p one). Motion has no such rule: a smaller picture can move just as well.
    RESOLUTION_RATIO_THRESHOLD = 0.75    # "much lower" = fewer than 75% of the other file's pixels
    BLUR_CLEAN_TEXTURE_SHARE = 0.85      # "clearly less detail" = under this share of the other file's texture evidence
    BLUR_CLEAN_WEIGHT = 0.12             # what is left of the confidence of such a win
    
    # Source Pipeline Trust Factor (WEB-DL > WEBRip > HDTV > CAM)
    # A WEBRip should not beat a WEB-DL on noise/motion/information axes
    # because those axes measure pipeline purity, not encode quality.
    # A name that says "re-encoded from disc", or nothing about the source, costs nothing: what the encode lost is
    # measured in the picture, and a good encode (Avatar r00t) was marked down by 20 % for its name alone.
    SOURCE_TRUST = {
        'remux': 1.0,       # Untouched source
        'web-dl': 1.0,      # Direct download from streaming service
        'encode': 1.0,      # Scene group encodes (x264/x265)
        'bluray': 1.0,      # Re-encoded from disc
        'webrip': 0.80,     # Screen capture - inherently lossy
        'hdtv': 0.75,       # Broadcast capture
        'dvdrip': 0.70,     # DVD source
        'cam': 0.40,        # Camera recording
        'unknown': 1.0,     # The name says nothing
    }
    
    # Axes affected by source pipeline trust
    # These measure pipeline purity, not just encode quality
    PIPELINE_DEPENDENT_AXES = {'noise_handling', 'motion_integrity', 'information_preservation'}
    
    # Scene-weighted axes (these should downweight if few relevant scenes)
    SCENE_WEIGHTED_AXES = {'motion_integrity'}
    
    def __init__(
        self,
        is_episodic_content: bool = False,
        precision_mode: bool = False,
        precision_bias_strength: float = 0.6,
        min_alignment_confidence: float = 0.75,
        confidence_calibration: bool = True
    ):
        """
        Initialize axis scorer.
        
        Args:
            is_episodic_content: If True, use softer motion k (25 instead of 20)
                                 for TV episodes, web series, etc.
        """
        self.axes = DegradationAxes.get_all_axes()
        self.motion_scene_ratio = 1.0  # Will be set externally for motion weighting
        self.is_episodic_content = is_episodic_content
        
        # Film grain detection state (set externally from grain analyzer)
        self._grain_analysis_v1 = None
        self._grain_analysis_v2 = None
        
        # Resolution-aware gating state
        self._resolution_ratio = 1.0  # V2 pixels / V1 pixels
        self._lower_res_video = None  # 'v1', 'v2', or None
        
        # Texture metrics for blur-clean detection
        self._texture_evidence_v1 = 100.0
        self._texture_evidence_v2 = 100.0
        
        # Source pipeline trust (set externally from filename parsing)
        self._source_trust_v1 = 1.0
        self._source_trust_v2 = 1.0
        self._source_type_v1 = 'unknown'
        self._source_type_v2 = 'unknown'
    
    def set_resolution_info(self, v1_resolution: Tuple[int, int], v2_resolution: Tuple[int, int]):
        """
        Set resolution information for axis gating.
        
        When resolutions differ significantly, the lower-resolution video wins the noise axis only when it also
        shows (nearly) as much detail: otherwise "cleaner" is an artifact of information loss, not quality.
        
        Args:
            v1_resolution: (width, height) for video 1
            v2_resolution: (width, height) for video 2
        """
        v1_pixels = v1_resolution[0] * v1_resolution[1]
        v2_pixels = v2_resolution[0] * v2_resolution[1]
        
        if v1_pixels > 0 and v2_pixels > 0:
            if v2_pixels < v1_pixels:
                self._resolution_ratio = v2_pixels / v1_pixels
                self._lower_res_video = 'v2'
            elif v1_pixels < v2_pixels:
                self._resolution_ratio = v1_pixels / v2_pixels
                self._lower_res_video = 'v1'
            else:
                self._resolution_ratio = 1.0
                self._lower_res_video = None
            # "Lower resolution" only means something below the gating threshold. The blur-clean check reads
            # _lower_res_video without looking at the ratio, so a 0.3 % pixel difference must not count.
            if self._resolution_ratio >= self.RESOLUTION_RATIO_THRESHOLD:
                self._lower_res_video = None

    def set_grain_analysis(self, grain_v1: Dict, grain_v2: Dict):
        """
        Set grain analysis results for film grain detection (Fix A).
        
        Args:
            grain_v1: GrainAnalyzer results for video 1
            grain_v2: GrainAnalyzer results for video 2
        """
        self._grain_analysis_v1 = grain_v1
        self._grain_analysis_v2 = grain_v2
    
    def set_source_pipeline_info(self, filename_v1: str, filename_v2: str):
        """
        Set source pipeline trust based on filename parsing.
        
        A WEBRip should not beat a WEB-DL on pipeline-dependent axes because
        those axes measure source fidelity, not encode quality.
        
        Args:
            filename_v1: Filename of video 1
            filename_v2: Filename of video 2
        """
        self._source_type_v1 = self._detect_source_type(filename_v1)
        self._source_type_v2 = self._detect_source_type(filename_v2)
        self._source_trust_v1 = self.SOURCE_TRUST.get(self._source_type_v1, 1.0)
        self._source_trust_v2 = self.SOURCE_TRUST.get(self._source_type_v2, 1.0)
    
    def _detect_source_type(self, filename: str) -> str:
        """
        Detect source type from filename (delegates to :func:`classify_release_name`).

        The container extension never influences the result: the same release name
        classifies identically as .mkv / .mp4 / .m2ts / .ts.
        """
        return classify_release_name(filename)
    
    def _is_film_grain(self, grain_analysis: Dict) -> bool:
        """
        Determine if noise is actually film grain (Fix A).
        
        Logic: if high_luma_variance AND low_chroma_noise → film_grain
        """
        if grain_analysis is None:
            return False
        
        luma_noise = grain_analysis.get('luma_noise', 0)
        chroma_noise = grain_analysis.get('chroma_noise', 10)
        luma_chroma_ratio = grain_analysis.get('luma_chroma_ratio', 1.0)
        
        # High luma variance + low chroma noise = film grain
        is_grain = (
            luma_noise >= self.GRAIN_LUMA_VARIANCE_THRESHOLD and
            chroma_noise <= self.GRAIN_CHROMA_NOISE_THRESHOLD and
            luma_chroma_ratio >= self.GRAIN_LUMA_CHROMA_RATIO_MIN
        )
        
        return is_grain
    
    def _get_grain_penalty_multiplier(self, grain_analysis: Dict) -> float:
        """
        Get penalty reduction multiplier based on grain classification (Fix A).
        
        Returns:
            1.0 = full penalty (compression noise)
            0.4 = reduced penalty (film grain detected)
        """
        if self._is_film_grain(grain_analysis):
            return self.GRAIN_PENALTY_REDUCTION
        return 1.0
    
    def set_motion_scene_ratio(self, ratio: float):
        """Set the ratio of motion scenes to total scenes (0-1)"""
        self.motion_scene_ratio = max(0.1, min(1.0, ratio))  # Clamp to 0.1-1.0
    
    def score_axes(
        self,
        metrics_v1: Dict[str, float],
        metrics_v2: Dict[str, float]
    ) -> List[AxisResult]:
        """
        Calculate scores for all degradation axes.
        
        Args:
            metrics_v1: Dict of metric_name -> value for video 1
            metrics_v2: Dict of metric_name -> value for video 2
            
        Returns:
            List of AxisResult for each degradation axis
        """
        results = []
        
        # Pre-compute texture evidence for blur-clean detection
        # We need to know texture quality BEFORE scoring noise/motion axes
        self._compute_texture_evidence(metrics_v1, metrics_v2)
        
        for axis_def in self.axes:
            result = self._score_single_axis(axis_def, metrics_v1, metrics_v2)
            results.append(result)
        
        return results
    
    def _compute_texture_evidence(self, metrics_v1: Dict, metrics_v2: Dict):
        """
        Pre-compute texture evidence for blur-clean detection.
        
        Low texture + low noise = blur-clean (information loss, not quality)
        """
        # texture_retention leads because it is the one metric the comparator emits;
        # the rest are kept for forward compatibility if they are ever produced.
        texture_metrics = ['texture_retention', 'high_freq_energy',
                           'edge_microcontrast', 'texture_variance']
        texture_weights = [0.5, 0.2, 0.18, 0.12]
        
        self._texture_evidence_v1 = 0.0
        self._texture_evidence_v2 = 0.0
        weight_sum = 0.0
        
        for metric, weight in zip(texture_metrics, texture_weights):
            if metric in metrics_v1 and metric in metrics_v2 and                     self._both_usable(metrics_v1[metric], metrics_v2[metric]):
                v1_norm = self._normalize_metric(metrics_v1[metric], metric)
                v2_norm = self._normalize_metric(metrics_v2[metric], metric)
                self._texture_evidence_v1 += v1_norm * weight
                self._texture_evidence_v2 += v2_norm * weight
                weight_sum += weight
        
        if weight_sum > 0:
            self._texture_evidence_v1 /= weight_sum
            self._texture_evidence_v2 /= weight_sum
        else:
            # Default to 100 if no texture metrics available
            self._texture_evidence_v1 = 100.0
            self._texture_evidence_v2 = 100.0
    
    @staticmethod
    def _both_usable(value_v1, value_v2) -> bool:
        """
        True when both values can be scored (finite numbers, or non-empty finite arrays).

        A NaN/inf metric (e.g. np.mean of an empty list) used to be clipped to the
        top of the scale by ``max(0, min(100, nan))`` -> 100, i.e. a broken evidence
        metric scored as *perfect* (and a broken penalty as maximally bad) for that
        video only, which can flip an axis. Such metrics are now treated as missing
        for both videos.
        """
        for value in (value_v1, value_v2):
            try:
                arr = np.asarray(value, dtype=float)
            except (TypeError, ValueError):
                return False
            if arr.size and not bool(np.all(np.isfinite(arr))):
                return False
        return True

    def _was_measured(self, axis_def: Dict, metrics_v1: Dict[str, float], metrics_v2: Dict[str, float]) -> bool:
        """True when the axis has a usable value for both files (its evidence, or for most axes also a penalty)."""
        names = list(axis_def['evidence_metrics'])
        if not axis_def.get('needs_evidence', False):
            names += axis_def['penalty_metrics']
        return any(m in metrics_v1 and m in metrics_v2 and self._both_usable(metrics_v1[m], metrics_v2[m]) for m in names)

    def _calc_evidence_scores(self, axis_def: Dict,
                              metrics_v1: Dict[str, float],
                              metrics_v2: Dict[str, float]) -> Tuple[float, float]:
        """Calculate weighted evidence scores for an axis."""
        ev1, ev2, w_sum = 0.0, 0.0, 0.0
        for metric in axis_def['evidence_metrics']:
            if metric in metrics_v1 and metric in metrics_v2 and                     self._both_usable(metrics_v1[metric], metrics_v2[metric]):
                weight = axis_def['evidence_weights'].get(metric, 1.0)
                ev1 += self._normalize_metric(metrics_v1[metric], metric) * weight
                ev2 += self._normalize_metric(metrics_v2[metric], metric) * weight
                w_sum += weight
        if w_sum > 0:
            return ev1 / w_sum, ev2 / w_sum
        return 100.0, 100.0  # No evidence = assume perfect

    def _calc_penalty_scores(self, axis_def: Dict,
                              metrics_v1: Dict[str, float],
                              metrics_v2: Dict[str, float]) -> Tuple[float, float]:
        """Calculate weighted penalty scores for an axis."""
        p1, p2, w_sum = 0.0, 0.0, 0.0
        for metric in axis_def['penalty_metrics']:
            if metric in metrics_v1 and metric in metrics_v2 and                     self._both_usable(metrics_v1[metric], metrics_v2[metric]):
                weight = axis_def['penalty_weights'].get(metric, 1.0)
                p1 += self._normalize_penalty(metrics_v1[metric], metric) * weight
                p2 += self._normalize_penalty(metrics_v2[metric], metric) * weight
                w_sum += weight
        if w_sum > 0:
            return p1 / w_sum, p2 / w_sum
        return 0.0, 0.0

    def _apply_blur_clean_detection(self, axis_name: str, winner: 'AxisWinner',
                                     confidence: float) -> Tuple['AxisWinner', float]:
        """Detect blur-clean artifacts on noise_handling axis."""
        if axis_name != 'noise_handling':
            return winner, confidence
        for vid, tex_ev, other_ev, ax_winner in [
            ('v2', self._texture_evidence_v2, self._texture_evidence_v1, AxisWinner.VIDEO2),
            ('v1', self._texture_evidence_v1, self._texture_evidence_v2, AxisWinner.VIDEO1),
        ]:
            if self._lower_res_video == vid and winner == ax_winner and tex_ev < self.BLUR_CLEAN_TEXTURE_SHARE * other_ev:
                return AxisWinner.TIE, confidence * self.BLUR_CLEAN_WEIGHT
        return winner, confidence

    def _apply_score_modifiers(self, axis_name: str, score_v1: float, score_v2: float) -> Tuple[float, float]:
        """Apply pipeline trust to raw scores."""
        if axis_name in self.PIPELINE_DEPENDENT_AXES:
            score_v1 *= self._source_trust_v1
            score_v2 *= self._source_trust_v2
        return score_v1, score_v2

    def _apply_confidence_modifiers(self, axis_name: str, winner: 'AxisWinner',
                                     confidence: float, axis_def: Dict,
                                     margin: float, axis_weight: float) -> Tuple['AxisWinner', float]:
        """Apply all confidence adjustments after winner determination."""
        if axis_def.get('is_weak_axis', False):
            confidence *= self.WEAK_AXIS_MULTIPLIER

        # Pipeline trust gating
        if axis_name in self.PIPELINE_DEPENDENT_AXES:
            if self._source_trust_v1 < self._source_trust_v2 and winner == AxisWinner.VIDEO1:
                confidence *= self._source_trust_v1 / self._source_trust_v2
            elif self._source_trust_v2 < self._source_trust_v1 and winner == AxisWinner.VIDEO2:
                confidence *= self._source_trust_v2 / self._source_trust_v1

        # A cleaner look that is only lost detail
        winner, confidence = self._apply_blur_clean_detection(axis_name, winner, confidence)

        # Texture micro-axis activation
        if axis_def.get('is_micro_axis', False):
            if margin >= self.TEXTURE_ACTIVATION_THRESHOLD:
                confidence *= self.TEXTURE_ACTIVATION_WEIGHT
            else:
                winner, confidence = AxisWinner.TIE, 0.0

        confidence *= axis_weight
        return winner, max(0.0, min(1.0, confidence))

    def _score_single_axis(
        self,
        axis_def: Dict,
        metrics_v1: Dict[str, float],
        metrics_v2: Dict[str, float]
    ) -> AxisResult:
        """Score a single degradation axis using exponential penalty decay"""
        axis_name = axis_def['name']
        
        evidence_v1, evidence_v2 = self._calc_evidence_scores(axis_def, metrics_v1, metrics_v2)
        penalty_v1, penalty_v2 = self._calc_penalty_scores(axis_def, metrics_v1, metrics_v2)
        
        # Film Grain Detection - reduce noise penalty when grain detected
        if axis_name == 'noise_handling':
            penalty_v1 *= self._get_grain_penalty_multiplier(self._grain_analysis_v1)
            penalty_v2 *= self._get_grain_penalty_multiplier(self._grain_analysis_v2)
        
        # Get per-axis k value
        axis_k = self.AXIS_K_VALUES.get(axis_name, 30)
        if axis_name == 'motion_integrity' and self.is_episodic_content:
            axis_k = self.AXIS_K_VALUES.get('motion_integrity_episodic', 25)
        
        # Exponential decay with per-axis k
        score_v1 = evidence_v1 * np.exp(-penalty_v1 / axis_k)
        score_v2 = evidence_v2 * np.exp(-penalty_v2 / axis_k)
        
        axis_weight = self.motion_scene_ratio if axis_name in self.SCENE_WEIGHTED_AXES else 1.0
        score_v1, score_v2 = self._apply_score_modifiers(axis_name, score_v1, score_v2)
        
        winner, margin, confidence, delta, significance = self._determine_axis_winner_soft(score_v1, score_v2)
        
        # Apply all confidence/winner modifications
        winner, confidence = self._apply_confidence_modifiers(
            axis_name, winner, confidence, axis_def, margin, axis_weight)
        
        # Auto-disable if nothing was measured, or no meaningful signal
        min_evidence_by_axis = {
            'detail_preservation': 2.0,
            'texture_preservation': 2.0,
        }
        MIN_EVIDENCE_THRESHOLD = min_evidence_by_axis.get(axis_name, 5.0)
        is_active = True
        inactive_reason = ""
        if evidence_v1 < MIN_EVIDENCE_THRESHOLD and evidence_v2 < MIN_EVIDENCE_THRESHOLD:
            is_active = False
            inactive_reason = "No meaningful signal (evidence near zero for both videos)"
            winner, confidence = AxisWinner.TIE, 0.0
        elif not self._was_measured(axis_def, metrics_v1, metrics_v2):
            # the check failed (or was never run) for at least one file: it is left out for both, never "perfect"
            is_active = False
            inactive_reason = NOT_MEASURED
            winner, confidence = AxisWinner.TIE, 0.0
        
        return AxisResult(
            axis_name=axis_def['name'],
            display_name=axis_def['display_name'],
            description=axis_def['description'],
            evidence_v1=evidence_v1,
            evidence_v2=evidence_v2,
            penalty_v1=penalty_v1,
            penalty_v2=penalty_v2,
            score_v1=score_v1,
            score_v2=score_v2,
            winner=winner,
            margin=margin,
            confidence=confidence,
            delta=delta,
            significance=significance,
            evidence_metrics=axis_def['evidence_metrics'],
            penalty_metrics=axis_def['penalty_metrics'],
            active=is_active,
            inactive_reason=inactive_reason
        )
    
    def _normalize_metric(self, value: float, metric_name: str) -> float:
        """
        Normalize metric to 0-100 scale (higher = better).
        
        Uses data-driven ranges based on real-world video analysis.
        """
        if isinstance(value, (list, tuple, np.ndarray)):
            if len(value) == 0:
                return 0.0
            value = float(np.mean(value))

        # Realistic ranges based on actual video metrics
        ranges = {
            # Detail metrics - Laplacian variance typically 50-2000 for good video
            'sharpness': (8, 900),
            'acutance': (6, 120),
            'edge_preservation': (1, 60),
            'detail_variance': (120, 2600),
            
            # Grain/noise - already 0-100 in most cases
            'grain_quality': (0, 100),
            # Flat-region texture sigma on an 8-bit scale. Measured on real 1080p film
            # encodes: ~1.0-1.15 for a grain-preserving encode, ~0.85-1.0 once denoised,
            # and 0.2-0.4 for aggressive DNR. The upper bound stays near the top of the
            # observed range so real differences use the scale instead of compressing
            # into a couple of points.
            'texture_retention': (0.1, 1.8),
            
            # Motion - already 0-100
            'motion_integrity': (0, 100),
            'temporal_consistency': (0, 100),
            
            # HDR scores - already 0-100
            'hdr_highlight_score': (0, 100),
            'hdr_shadow_score': (0, 100),
            'hdr_midtone_score': (0, 100),
            
            # Dynamic range typically 100-230 for good video
            'dynamic_range': (80, 230),
            
            # Shadow/highlight detail - variance in dark/bright regions
            'shadow_detail': (10, 300),
            'highlight_detail': (10, 300),
            
            # Color metrics
            'color_accuracy': (0, 100),
            'saturation': (30, 180),  # Typical saturation range
            
            # Neural IQA - NIMA scaled to 0-100
            'neural_iqa': (30, 80),  # Typical NIMA*10 scores
            
            # Texture Preservation metrics (Fix C)
            'high_freq_energy': (0, 100),      # Normalized high-frequency energy
            'edge_microcontrast': (0, 100),    # Micro-edge contrast score
            'texture_variance': (50, 2000),    # Similar to detail variance
            
            # Information Preservation metrics (NEW - resolution-aware)
            'spatial_information': (0, 100),       # Spatial detail retention
            'bit_depth_score': (0, 100),           # Tonal precision (8-bit=60, 10-bit=100)
            'chroma_subsampling_score': (0, 100),  # 4:2:0=60, 4:2:2=80, 4:4:4=100
        }
        
        if metric_name in ranges:
            min_val, max_val = ranges[metric_name]
            # Avoid division by zero
            if max_val == min_val:
                return 50.0
            normalized = (value - min_val) / (max_val - min_val) * 100
            return max(0, min(100, normalized))
        
        # Default: assume 0-100 already
        return max(0, min(100, value))
    
    def _normalize_penalty(self, value: float, metric_name: str) -> float:
        """
        Normalize penalty metric to 0-100 (higher = worse).
        
        Uses data-driven ranges - penalties should be on same scale as evidence!
        """
        if isinstance(value, (list, tuple, np.ndarray)):
            if len(value) == 0:
                return 0.0
            value = float(np.mean(value))

        # Realistic penalty ranges
        ranges = {
            # Halo score (median overshoot beside edges, 0-100): ordinary encodes read 5-30, visibly
            # over-sharpened 40+, heavy unsharp masking 60+. Full penalty from 60 ("penalize halos hard").
            # (Widening this to 0-100 turned the over-sharpened control into a tie.)
            'halo_score': (0, 60),
            
            # Noise metrics - typically 0-30 for good encodes
            'chroma_noise': (0, 30),
            'compression_noise': (0, 50),
            'noise_level': (0, 30),
            
            # Banding/blocking - typically 0-25
            'banding': (0, 30),
            'blocking': (0, 30),
            
            # Frame blending - 0-100
            'frame_blending': (0, 50),
            
            # NR-IQA penalties - PIQE/BRISQUE lower is better
            # Good video: PIQE 15-40, BRISQUE 15-40
            'piqe': (15, 70),
            'brisque': (15, 70),
            
            # Texture over-smoothing penalty (Fix C)
            'smoothing_level': (0, 50),  # DNR aggressiveness indicator
        }
        
        if metric_name in ranges:
            min_val, max_val = ranges[metric_name]
            if max_val == min_val:
                return 0.0
            normalized = (value - min_val) / (max_val - min_val) * 100
            return max(0, min(100, normalized))
        
        return max(0, min(100, value))
    
    def _determine_axis_winner_soft(
        self,
        score_v1: float,
        score_v2: float
    ) -> Tuple[AxisWinner, float, float, float, float]:
        """
        Determine winner with SOFT TIES (margin-based, not percent-based).
        
        Returns: (winner, margin, confidence, delta, significance)
        
        Soft tie logic:
        - margin < STRONG_TIE_MARGIN (3): Strong tie, confidence = 0
        - margin < WEAK_TIE_MARGIN (8): Weak tie, very low confidence
        - margin >= WEAK_TIE_MARGIN: Clear winner, confidence scales with margin
        
        NEW: Also calculates continuous delta (-100 to +100) and significance (0-1)
        """
        margin = abs(score_v1 - score_v2)
        hi = max(abs(score_v1), abs(score_v2), 1e-6)
        margin_rel_pct = (margin / hi) * 100.0
        
        # Calculate continuous delta (preserves magnitude and direction)
        delta = score_v1 - score_v2  # Positive = V1 better, Negative = V2 better
        
        # Calculate significance (0-1 based on margin)
        # margin < 3: significance ~0 (noise)
        # margin 3-8: significance 0-0.3 (weak signal)
        # margin > 8: significance 0.3-1.0 (strong signal)
        if margin < self.STRONG_TIE_MARGIN and margin_rel_pct < self.STRONG_TIE_REL_PCT:
            significance = 0.0
        elif margin < self.WEAK_TIE_MARGIN and margin_rel_pct < self.WEAK_TIE_REL_PCT:
            significance = (margin - self.STRONG_TIE_MARGIN) / (self.WEAK_TIE_MARGIN - self.STRONG_TIE_MARGIN) * 0.3
        else:
            significance = 0.3 + min(0.7, max(0.0, (margin - self.WEAK_TIE_MARGIN) / 25.0 * 0.7))
        
        # Strong tie: essentially identical
        if margin < self.STRONG_TIE_MARGIN and margin_rel_pct < self.STRONG_TIE_REL_PCT:
            return AxisWinner.TIE, margin, 0.0, delta, significance
        
        # Determine winner (LEGACY - use delta instead)
        if score_v1 > score_v2:
            winner = AxisWinner.VIDEO1
        else:
            winner = AxisWinner.VIDEO2
        
        # Weak tie: slight difference but not confident
        if margin < self.WEAK_TIE_MARGIN and margin_rel_pct < self.WEAK_TIE_REL_PCT:
            # Return winner but with very low confidence
            confidence = (margin - self.STRONG_TIE_MARGIN) / (self.WEAK_TIE_MARGIN - self.STRONG_TIE_MARGIN) * 0.3
            return winner, margin, confidence, delta, significance
        
        # Clear winner: confidence scales from 0.3 to 1.0 based on margin
        # margin=8 -> 0.3 confidence, margin=30+ -> 1.0 confidence
        confidence = 0.3 + min(0.7, (margin - self.WEAK_TIE_MARGIN) / 25.0 * 0.7)
        
        return winner, margin, confidence, delta, significance


# =============================================================================
# SCENE-LEVEL ANALYSIS
# =============================================================================

class SceneAxisAnalyzer:
    """
    Analyzes axis wins at the scene level.
    
    Key insight: Same movie, different encodes often behave like:
    - Version A wins dark scenes
    - Version B wins bright scenes
    
    This exposes trade-offs users care about.
    """
    
    # Scene type definitions based on brightness.
    # Sourced from brightness_bands so the sampler, the scorer and the comparator
    # cannot disagree about what "dark" means (they previously did).
    SCENE_TYPES = dict(_brightness_bands.BANDS)
    
    def __init__(self):
        self.axis_scorer = AxisScorer()
    
    @staticmethod
    def _aggregate_frame_metrics(
        frame_metrics: List[Dict[str, Tuple[float, float]]],
        frame_indices: List[int]
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        """Aggregate frame metrics for a subset of frame indices, returning (avg_v1, avg_v2)."""
        metrics_v1: Dict[str, List[float]] = {}
        metrics_v2: Dict[str, List[float]] = {}

        for idx in frame_indices:
            if idx >= len(frame_metrics):
                continue
            for metric_name, (v1, v2) in frame_metrics[idx].items():
                if metric_name not in metrics_v1:
                    metrics_v1[metric_name] = []
                    metrics_v2[metric_name] = []
                metrics_v1[metric_name].append(v1)
                metrics_v2[metric_name].append(v2)

        avg_v1 = {k: np.mean(v) for k, v in metrics_v1.items()}
        avg_v2 = {k: np.mean(v) for k, v in metrics_v2.items()}
        return avg_v1, avg_v2

    def analyze_by_scene(
        self,
        frame_metrics: List[Dict[str, Tuple[float, float]]],
        frame_brightnesses: List[float]
    ) -> List[SceneAxisWins]:
        """
        Analyze axis wins grouped by scene type.
        
        Args:
            frame_metrics: List of per-frame metrics {metric_name: (v1_value, v2_value)}
            frame_brightnesses: List of mean brightness for each frame
            
        Returns:
            List of SceneAxisWins for each scene type
        """
        # Group frames by scene type
        scene_frames = {scene: [] for scene in self.SCENE_TYPES}
        
        for i, brightness in enumerate(frame_brightnesses):
            for scene_name, (low, high) in self.SCENE_TYPES.items():
                if low <= brightness < high:
                    scene_frames[scene_name].append(i)
                    break
        
        results = []
        
        for scene_type, frame_indices in scene_frames.items():
            if not frame_indices:
                continue
            
            avg_v1, avg_v2 = self._aggregate_frame_metrics(frame_metrics, frame_indices)
            
            # Score axes for this scene
            axis_results = self.axis_scorer.score_axes(avg_v1, avg_v2)
            
            # Extract winners
            axis_winners = {r.axis_name: r.winner for r in axis_results}
            
            results.append(SceneAxisWins(
                scene_type=scene_type,
                axis_winners=axis_winners,
                frame_count=len(frame_indices)
            ))
        
        return results


# =============================================================================
# CONFIDENCE CALCULATOR
# =============================================================================

class ConfidenceCalculator:
    """
    Calculates confidence based on margin-weighted axis wins.
    
    NEW FORMULA (v3.2.4):
    confidence = sum(winner_margins * reliability) / sum(all_margins * reliability) * 100
    
    This naturally:
    - Penalizes ties (they don't contribute to winner)
    - Rewards decisive wins (large margins count more)
    - Weights more reliable axes higher (motion > color)
    - Produces stable, interpretable confidence
    
    ABSOLUTE RULES:
    - Never output >80% confidence unless ≥5 axes agree
    - Never output >70% confidence unless ≥4 axes agree
    - Never output >65% confidence unless ≥3 axes agree
    - Prefer ties over fake certainty
    - Resolution mismatch dampens confidence by 15%
    - Inactive axes are excluded from scoring
    """
    
    # Minimum axis wins for high confidence (tiered system)
    MIN_AXES_FOR_HIGH_CONFIDENCE = 5
    MAX_CONFIDENCE_WITHOUT_CONSENSUS = 80.0
    
    # Confidence cap for 3-4 axis wins
    MIN_AXES_FOR_GOOD_CONFIDENCE = 4
    MAX_CONFIDENCE_MODERATE_WINS = 70.0
    
    # Confidence cap for ≤2 axis wins
    MIN_AXES_FOR_MODERATE_CONFIDENCE = 3
    MAX_CONFIDENCE_FEW_WINS = 65.0
    MAX_CONFIDENCE_MIN_WINS = 60.0
    
    # Axis reliability coefficients for confidence weighting (Refinement 1)
    AXIS_RELIABILITY = {
        'motion_integrity': 1.0,
        'noise_handling': 0.9,
        'compression_damage': 0.85,
        'hdr_fidelity': 0.8,
        'information_preservation': 0.75,
        'detail_preservation': 0.7,
        'texture_preservation': 0.7,
        'color_stability': 0.6,
        'perceptual_quality': 0.5,
    }
    
    # Resolution dampening factor
    RESOLUTION_DAMPEN_FACTOR = 0.85
    CONFIDENCE_FLOOR = 50.0  # Never dampen below this

    @staticmethod
    def _weighted_margin_component(r: AxisResult, reliability_map: Dict[str, float]) -> float:
        """Weighted margin contribution used by confidence aggregation."""
        reliability = reliability_map.get(r.axis_name, 0.7)
        stability = getattr(r, 'stability', 1.0)
        significance = max(0.0, min(1.0, getattr(r, 'significance', 0.5)))
        significance_weight = 0.4 + 0.6 * significance
        return r.margin * reliability * stability * significance_weight
    
    def calculate(
        self,
        axis_results: List[AxisResult],
        scene_wins: List[SceneAxisWins],
        resolution_mismatch: bool = False
    ) -> Tuple[float, str]:
        """
        Calculate overall confidence using margin-weighted formula.
        
        Args:
            axis_results: List of axis results
            scene_wins: Scene-level analysis
            resolution_mismatch: True if videos have different resolutions (4K vs 1080p)
        
        Returns: (confidence_0_to_100, explanation)
        """
        # FILTER: Only count ACTIVE axes
        active_results = [r for r in axis_results if r.active]
        inactive_count = len(axis_results) - len(active_results)
        
        # Count axis wins (only from active axes)
        v1_wins = sum(1 for r in active_results if r.winner == AxisWinner.VIDEO1)
        v2_wins = sum(1 for r in active_results if r.winner == AxisWinner.VIDEO2)
        ties = sum(1 for r in active_results if r.winner == AxisWinner.TIE)
        
        # Determine overall winner
        # BUG FIX: Even if v1_wins == v2_wins (e.g., 2-1-4), we must pick a side for margin calculation
        # Otherwise winner_margin_sum = 0 (no axis matches AxisWinner.TIE)
        if v1_wins > v2_wins:
            overall_winner = AxisWinner.VIDEO1
        elif v2_wins > v1_wins:
            overall_winner = AxisWinner.VIDEO2
        else:
            # Equal axis wins: Use whichever side has larger total margin (secondary tie-break)
            v1_margin_total = sum(self._weighted_margin_component(r, self.AXIS_RELIABILITY)
                                  for r in active_results if r.winner == AxisWinner.VIDEO1)
            v2_margin_total = sum(self._weighted_margin_component(r, self.AXIS_RELIABILITY)
                                  for r in active_results if r.winner == AxisWinner.VIDEO2)
            overall_winner = AxisWinner.VIDEO1 if v1_margin_total >= v2_margin_total else AxisWinner.VIDEO2
        
        # MARGIN-BASED CONFIDENCE FORMULA with reliability weighting (v3.2.3)
        # confidence = sum(winner_margins * reliability) / sum(all_margins * reliability) * 100
        winner_margin_sum = sum(
            self._weighted_margin_component(r, self.AXIS_RELIABILITY)
            for r in active_results 
            if r.winner == overall_winner
        )
        total_margin_sum = sum(
            self._weighted_margin_component(r, self.AXIS_RELIABILITY)
            for r in active_results
        )
        
        if total_margin_sum > 0:
            raw_confidence = (winner_margin_sum / total_margin_sum) * 100
        else:
            raw_confidence = 50.0  # Complete tie
        
        # TIERED CONFIDENCE CAPS (v3.2.4)
        # The confidence caps are now more aggressive for few-axis wins
        max_wins = max(v1_wins, v2_wins)
        
        # Tier 1: 5+ axis wins → up to 100% confidence
        if max_wins >= self.MIN_AXES_FOR_HIGH_CONFIDENCE:
            tier_cap = 100.0
        # Tier 2: 4 axis wins → cap at 70%
        elif max_wins >= self.MIN_AXES_FOR_GOOD_CONFIDENCE:
            tier_cap = self.MAX_CONFIDENCE_MODERATE_WINS
        # Tier 3: 3 axis wins → cap at 65%
        elif max_wins >= self.MIN_AXES_FOR_MODERATE_CONFIDENCE:
            tier_cap = self.MAX_CONFIDENCE_FEW_WINS
        # Tier 4: ≤2 axis wins → cap at 60%
        else:
            tier_cap = self.MAX_CONFIDENCE_MIN_WINS
        confidence = min(raw_confidence, tier_cap)
        
        # Scene consistency adjustment (±10%). The caps are documented as absolute
        # ("never output >65% unless >=3 axes agree"), so they are re-applied after this
        # multiplier - it used to lift a capped 60% to 66% and a capped 70% to 77%.
        scene_consistency = self._calculate_scene_consistency(scene_wins)
        confidence = min(confidence * (0.9 + 0.2 * scene_consistency), tier_cap)
        
        # RESOLUTION MISMATCH DAMPENING
        # When comparing different resolutions (4K vs 1080p), humans are cautious
        if resolution_mismatch:
            confidence = max(confidence * self.RESOLUTION_DAMPEN_FACTOR, self.CONFIDENCE_FLOOR)
        
        # Clamp to valid range
        confidence = max(0, min(100, confidence))
        
        # Generate explanation with winner strength label
        explanation = self._generate_explanation(
            v1_wins, v2_wins, ties, raw_confidence, scene_consistency,
            resolution_mismatch, inactive_count
        )
        
        return confidence, explanation
    
    def _calculate_scene_consistency(self, scene_wins: List[SceneAxisWins]) -> float:
        """Calculate how consistently one version wins across scene types"""
        if not scene_wins:
            return 0.5  # Neutral if no scene data
        
        # For each axis, check if same version wins across all scene types
        axis_names = list(scene_wins[0].axis_winners.keys()) if scene_wins else []
        
        consistent_axes = 0
        for axis_name in axis_names:
            winners_across_scenes = [
                sw.axis_winners.get(axis_name, AxisWinner.TIE)
                for sw in scene_wins
            ]
            # Filter out ties
            decisive_winners = [w for w in winners_across_scenes if w != AxisWinner.TIE]
            if decisive_winners:
                # Check if all non-tie winners are the same
                if len(set(decisive_winners)) == 1:
                    consistent_axes += 1
        
        return consistent_axes / len(axis_names) if axis_names else 0.5
    
    def _generate_explanation(
        self,
        v1_wins: int,
        v2_wins: int,
        ties: int,
        raw_confidence: float,
        scene_consistency: float,
        resolution_mismatch: bool = False,
        inactive_axes: int = 0
    ) -> str:
        """Generate human-readable confidence explanation with tiered winner labels"""
        total = v1_wins + v2_wins + ties
        max_wins = max(v1_wins, v2_wins)
        
        # TIERED WINNER LABELS (not "Clear winner" unless justified)
        if max_wins >= 5:
            dominance = f"Clear winner ({max_wins}/{total} axes)"
        elif max_wins >= 3:
            dominance = f"Moderate winner ({max_wins}/{total} axes)"
        elif max_wins >= 1:
            dominance = f"Marginal winner ({max_wins}/{total} axes)"
        else:
            dominance = f"True tie ({ties} tied axes)"
        
        # Confidence qualifier
        if raw_confidence >= 75:
            conf_text = "high certainty"
        elif raw_confidence >= 55:
            conf_text = "moderate certainty"
        else:
            conf_text = "low certainty"
        
        # Scene consistency
        if scene_consistency > 0.7:
            scene_text = "consistent across scenes"
        elif scene_consistency > 0.4:
            scene_text = "some scene variation"
        else:
            scene_text = "scene-dependent results"
        
        # Additional notes
        notes = []
        if resolution_mismatch:
            notes.append("resolution-adjusted")
        if inactive_axes > 0:
            notes.append(f"{inactive_axes} axis disabled")
        
        result = f"{dominance}, {conf_text}, {scene_text}"
        if notes:
            result += f" ({', '.join(notes)})"
        
        return result


# =============================================================================
# MAIN AXIS SCORING ENGINE
# =============================================================================

class AxisScoringEngine:
    """
    Main engine that orchestrates axis-based scoring.
    
    Usage:
        engine = AxisScoringEngine()
        result = engine.score(aggregated_metrics_v1, aggregated_metrics_v2, 
                             frame_metrics, frame_brightnesses)
    
    v3.2.3: Now accepts grain_analysis for film grain detection (Fix A)
            and is_episodic_content for softer motion k (Fix B)
    """
    STAT_MIN_FRAMES = 12
    STAT_BOOTSTRAP_SAMPLES = 250
    STAT_TIE_MARGIN = 10.0
    STAT_SIGN_AGREEMENT_MIN = 0.58

    HDR_ANALYSIS_MODES = {"standard", "dv_aware", "fallback_partial", "mixed_formats", "sdr_vs_hdr"}
    LOW_ALIGNMENT_CONFIDENCE_CAP = 55.0
    VERY_LOW_ALIGNMENT_CONFIDENCE_CAP = 50.0
    NEAR_TIE_CONFIDENCE_CAP = 55.0
    TRUE_TIE_CONFIDENCE_CAP = 50.0
    
    def __init__(
        self,
        is_episodic_content: bool = False,
        precision_mode: bool = False,
        precision_bias_strength: float = 0.6,
        min_alignment_confidence: float = 0.75,
        confidence_calibration: bool = True
    ):
        """
        Initialize axis scoring engine.
        
        Args:
            is_episodic_content: If True, use softer motion k (25 instead of 20)
                                 for TV episodes, web series, etc. (Fix B)
        """
        self.axis_scorer = AxisScorer(is_episodic_content=is_episodic_content)
        self.scene_analyzer = SceneAxisAnalyzer()
        self.confidence_calc = ConfidenceCalculator()
        self.precision_mode = precision_mode
        self.precision_bias_strength = max(0.0, min(1.0, precision_bias_strength))
        self.min_alignment_confidence = max(0.0, min(1.0, min_alignment_confidence))
        self.confidence_calibration = confidence_calibration
        self.alignment_confidence = 1.0
        self.sample_adequacy = 1.0
        self.hdr_analysis_mode = "standard"
        self._axis_defs = {a["name"]: a for a in DegradationAxes.get_all_axes()}
    
    def set_grain_analysis(self, grain_v1: Dict, grain_v2: Dict):
        """
        Set grain analysis results for film grain detection (Fix A).
        
        Args:
            grain_v1: GrainAnalyzer results for video 1
            grain_v2: GrainAnalyzer results for video 2
        """
        self.axis_scorer.set_grain_analysis(grain_v1, grain_v2)

    def set_alignment_confidence(self, confidence: float):
        """Set alignment confidence (0-1) for precision calibration."""
        if confidence is None:
            return
        self.alignment_confidence = max(0.0, min(1.0, float(confidence)))

    def set_sample_adequacy(self, adequacy: float):
        """Set sample adequacy ratio (0-1) for precision calibration."""
        if adequacy is None:
            return
        self.sample_adequacy = max(0.0, min(1.0, float(adequacy)))

    def set_hdr_analysis_mode(self, mode: str):
        """Set HDR analysis mode for confidence/scoring calibration."""
        mode_norm = str(mode or "standard").strip().lower()
        if mode_norm not in self.HDR_ANALYSIS_MODES:
            mode_norm = "standard"
        self.hdr_analysis_mode = mode_norm

    def _compute_axis_stability(
        self,
        frame_metrics: List[Dict[str, Tuple[float, float]]]
    ) -> Dict[str, Tuple[float, float]]:
        """
        Compute per-axis stability from per-frame metrics.

        Returns:
            Dict[axis_name] -> (stability_score, std_delta)
        """
        if not frame_metrics:
            return {}

        stability: Dict[str, Tuple[float, float]] = {}
        axes = DegradationAxes.get_all_axes()
        # Pre-build per-frame dicts for speed
        per_frame = []
        for fm in frame_metrics:
            metrics_v1 = {k: v[0] for k, v in fm.items()}
            metrics_v2 = {k: v[1] for k, v in fm.items()}
            per_frame.append((metrics_v1, metrics_v2))

        for axis_def in axes:
            deltas = []
            for metrics_v1, metrics_v2 in per_frame:
                result = self.axis_scorer._score_single_axis(axis_def, metrics_v1, metrics_v2)
                deltas.append(result.score_v1 - result.score_v2)
            if deltas:
                std_delta = float(np.std(deltas))
                # Stability score: 1.0 = very stable, 0.0 = highly unstable
                stability_score = max(0.0, 1.0 - min(1.0, std_delta / 25.0))
            else:
                std_delta = 0.0
                stability_score = 1.0
            stability[axis_def['name']] = (stability_score, std_delta)

        return stability

    def _compute_axis_frame_deltas(
        self,
        frame_metrics: List[Dict[str, Tuple[float, float]]]
    ) -> Dict[str, np.ndarray]:
        """Compute per-axis frame-level delta arrays for significance checks."""
        if not frame_metrics:
            return {}

        deltas: Dict[str, List[float]] = {name: [] for name in self._axis_defs}
        for fm in frame_metrics:
            metrics_v1 = {k: v[0] for k, v in fm.items()}
            metrics_v2 = {k: v[1] for k, v in fm.items()}
            for axis_name, axis_def in self._axis_defs.items():
                axis_res = self.axis_scorer._score_single_axis(axis_def, metrics_v1, metrics_v2)
                deltas[axis_name].append(float(axis_res.delta))

        return {k: np.asarray(v, dtype=float) for k, v in deltas.items() if v}

    def _bootstrap_axis_significance(
        self,
        deltas: np.ndarray
    ) -> Tuple[float, bool, float]:
        """
        Estimate frame-level significance via bootstrap CI.

        Returns:
            (statistical_significance_0_to_1, ci_excludes_zero, sign_agreement_0_to_1)
        """
        n = len(deltas)
        if n < self.STAT_MIN_FRAMES:
            return 0.5, False, 0.5

        rng = np.random.default_rng(42)
        idx = rng.integers(0, n, size=(self.STAT_BOOTSTRAP_SAMPLES, n))
        means = deltas[idx].mean(axis=1)
        ci_low, ci_high = np.percentile(means, [2.5, 97.5])
        ci_excludes_zero = bool(ci_low > 0.0 or ci_high < 0.0)

        pos = float(np.mean(deltas > 0))
        neg = float(np.mean(deltas < 0))
        sign_agreement = max(pos, neg)
        effect = abs(float(np.mean(deltas)))
        effect_factor = min(1.0, effect / 12.0)

        if ci_excludes_zero:
            significance = (0.35 + 0.65 * sign_agreement) * effect_factor
        else:
            significance = 0.20 * effect_factor

        return max(0.0, min(1.0, significance)), ci_excludes_zero, sign_agreement

    def _apply_statistical_significance(
        self,
        axis_results: List[AxisResult],
        frame_metrics: Optional[List[Dict[str, Tuple[float, float]]]]
    ) -> List[str]:
        """Apply frame-level statistical checks to axis confidence/tie outcomes."""
        if not frame_metrics:
            return []

        notes: List[str] = []
        delta_map = self._compute_axis_frame_deltas(frame_metrics)
        for axis in axis_results:
            deltas = delta_map.get(axis.axis_name)
            if deltas is None or len(deltas) < self.STAT_MIN_FRAMES:
                continue

            stat_sig, ci_excludes_zero, sign_agreement = self._bootstrap_axis_significance(deltas)
            axis.significance = max(0.0, min(1.0, 0.5 * axis.significance + 0.5 * stat_sig))

            if not ci_excludes_zero:
                if axis.margin < self.STAT_TIE_MARGIN or sign_agreement < self.STAT_SIGN_AGREEMENT_MIN:
                    if axis.winner != AxisWinner.TIE:
                        notes.append(f"{axis.display_name}: frame-level significance too weak, treated as tie")
                    axis.winner = AxisWinner.TIE
                    axis.confidence = 0.0
                else:
                    axis.confidence *= 0.6
            else:
                axis.confidence *= (0.65 + 0.35 * stat_sig)

            axis.confidence = max(0.0, min(1.0, axis.confidence))

        return notes

    def _apply_hdr_mode_to_axes(self, axis_results: List[AxisResult]) -> List[str]:
        """Dampen or gate HDR axis when DV metadata path is partial/mixed."""
        hdr_axis = next((r for r in axis_results if r.axis_name == "hdr_fidelity"), None)
        if hdr_axis is None:
            return []

        notes: List[str] = []
        if self.hdr_analysis_mode == "fallback_partial":
            hdr_axis.confidence *= 0.6
            hdr_axis.significance *= 0.75
            if hdr_axis.margin < 10.0:
                hdr_axis.winner = AxisWinner.TIE
                hdr_axis.confidence = 0.0
            notes.append("HDR axis confidence reduced: Dolby Vision fallback-layer analysis")
        elif self.hdr_analysis_mode == "mixed_formats":
            hdr_axis.confidence *= 0.75
            hdr_axis.significance *= 0.85
            notes.append("HDR axis confidence reduced: mixed HDR/DV formats")
        elif self.hdr_analysis_mode == "sdr_vs_hdr":
            # An SDR picture has no HDR implementation to grade, so this axis cannot be compared
            # across the pair. HDR delivery (real highlight range, no fake HDR) is measured
            # separately from the decoded frames and reported as its own assessment.
            hdr_axis.active = False
            hdr_axis.inactive_reason = "HDR versus SDR: HDR delivery is assessed separately (see HDR assessment)"
            hdr_axis.winner = AxisWinner.TIE
            hdr_axis.confidence = 0.0
            hdr_axis.margin = 0.0
            hdr_axis.score_v1 = hdr_axis.score_v2 = 50.0
            notes.append("HDR axis not compared: one file is SDR (HDR delivery assessed separately)")

        hdr_axis.confidence = max(0.0, min(1.0, hdr_axis.confidence))
        hdr_axis.significance = max(0.0, min(1.0, hdr_axis.significance))
        return notes

    def _calibrate_confidence(self, confidence: float, axis_results: List[AxisResult]) -> Tuple[float, List[str]]:
        """
        Apply precision-first calibration based on alignment, sampling, and signal strength.
        """
        if not self.confidence_calibration:
            return confidence, []

        notes = []
        calibrated = confidence

        # Alignment confidence gate
        if self.alignment_confidence < self.min_alignment_confidence:
            gap = (self.min_alignment_confidence - self.alignment_confidence) / max(self.min_alignment_confidence, 1e-6)
            align_factor = max(0.65, 1.0 - 0.35 * gap)
            calibrated *= align_factor
            notes.append(
                f"Alignment confidence {self.alignment_confidence:.2f} < {self.min_alignment_confidence:.2f} (×{align_factor:.2f})"
            )
            align_cap = (
                self.VERY_LOW_ALIGNMENT_CONFIDENCE_CAP
                if self.alignment_confidence < max(0.0, self.min_alignment_confidence - 0.10)
                else self.LOW_ALIGNMENT_CONFIDENCE_CAP
            )
            if calibrated > align_cap:
                calibrated = align_cap
                notes.append(f"Low alignment confidence cap applied ({align_cap:.0f}%)")

        # Sample adequacy gate
        if self.sample_adequacy < 1.0:
            sample_factor = max(0.75, 1.0 - 0.25 * (1.0 - self.sample_adequacy))
            calibrated *= sample_factor
            notes.append(f"Sample adequacy {self.sample_adequacy:.2f} (×{sample_factor:.2f})")

        # Near-tie confidence cap to avoid over-certainty on low-separation outcomes
        active_results = [r for r in axis_results if r.active]
        v1_wins = sum(1 for r in active_results if r.winner == AxisWinner.VIDEO1)
        v2_wins = sum(1 for r in active_results if r.winner == AxisWinner.VIDEO2)
        net_advantage = abs(v1_wins - v2_wins)
        leading_winner = (
            AxisWinner.VIDEO1 if v1_wins > v2_wins
            else AxisWinner.VIDEO2 if v2_wins > v1_wins
            else AxisWinner.TIE
        )
        decisive_winner_axes = [
            r for r in active_results
            if r.winner == leading_winner
            and r.margin >= 10.0
            and getattr(r, "significance", 0.5) >= 0.50
        ]
        decisive_mean_margin = float(np.mean([r.margin for r in decisive_winner_axes])) if decisive_winner_axes else 0.0
        tie_cap = self.TRUE_TIE_CONFIDENCE_CAP if net_advantage == 0 else self.NEAR_TIE_CONFIDENCE_CAP
        if net_advantage <= 1 and calibrated > tie_cap:
            calibrated = tie_cap
            notes.append(f"Near-tie outcome confidence cap applied ({tie_cap:.0f}%)")

        # Perceptual axis inactive → reduce confidence slightly
        perceptual = next((r for r in axis_results if r.axis_name == 'perceptual_quality'), None)
        if perceptual and not perceptual.active:
            calibrated *= 0.9
            notes.append("Perceptual IQA signal absent (×0.90)")

        if self.hdr_analysis_mode == "fallback_partial":
            calibrated *= 0.9
            notes.append("HDR analysis used DV fallback layer only (×0.90)")
        elif self.hdr_analysis_mode in ("mixed_formats", "sdr_vs_hdr"):
            calibrated *= 0.95
            notes.append("HDR analysis compared mixed formats (×0.95)")

        # Bounded uplift for clear visual wins under strong alignment/sampling.
        # Keeps fallback/mixed HDR conservative while reducing under-confidence
        # for stable, decisive outcomes that are currently penalized too much.
        if (
            leading_winner != AxisWinner.TIE
            and self.alignment_confidence >= 0.90
            and self.sample_adequacy >= 0.85
            and self.hdr_analysis_mode in {"standard", "dv_aware"}
        ):
            floor = None
            if net_advantage >= 2 and len(decisive_winner_axes) >= 2:
                floor = 52.0 if net_advantage == 2 else 55.0
            elif net_advantage == 1 and len(decisive_winner_axes) >= 2 and decisive_mean_margin >= 14.0:
                floor = 50.0
            if floor is not None and calibrated < floor:
                calibrated = floor
                notes.append(f"Decisive visual support floor applied ({floor:.0f}%)")

        calibrated = max(0.0, min(100.0, calibrated))
        return calibrated, notes
    
    @staticmethod
    def _check_resolution_mismatch(
        v1_resolution: Optional[Tuple[int, int]],
        v2_resolution: Optional[Tuple[int, int]]
    ) -> bool:
        """Check if resolutions differ by more than 10% in any dimension."""
        if not v1_resolution or not v2_resolution:
            return False
        v1_w, v1_h = v1_resolution
        v2_w, v2_h = v2_resolution
        width_diff = abs(v1_w - v2_w) / max(v1_w, v2_w)
        height_diff = abs(v1_h - v2_h) / max(v1_h, v2_h)
        return width_diff > 0.10 or height_diff > 0.10
    
    def score(
        self,
        metrics_v1: Dict[str, float],
        metrics_v2: Dict[str, float],
        frame_metrics: Optional[List[Dict[str, Tuple[float, float]]]] = None,
        frame_brightnesses: Optional[List[float]] = None,
        motion_scene_count: Optional[int] = None,
        total_scene_count: Optional[int] = None,
        v1_resolution: Optional[Tuple[int, int]] = None,
        v2_resolution: Optional[Tuple[int, int]] = None
    ) -> AxisScoringResult:
        """
        Run complete axis-based scoring.
        
        Args:
            metrics_v1: Aggregated metrics for video 1
            metrics_v2: Aggregated metrics for video 2
            frame_metrics: Optional per-frame metrics for scene analysis
            frame_brightnesses: Optional per-frame brightness values
            motion_scene_count: Optional count of high-motion scenes
            total_scene_count: Optional total scene count
            v1_resolution: Optional (width, height) for video 1
            v2_resolution: Optional (width, height) for video 2
            
        Returns:
            AxisScoringResult with complete analysis
        """
        # Set motion scene ratio for proper weighting
        if motion_scene_count is not None and total_scene_count and total_scene_count > 0:
            self.axis_scorer.motion_scene_ratio = motion_scene_count / total_scene_count
        else:
            # Estimate from frame metrics if available
            self.axis_scorer.motion_scene_ratio = self._estimate_motion_ratio(
                metrics_v1, metrics_v2
            )
        
        # Set resolution info for axis gating (CRITICAL: must be before score_axes)
        # This prevents lower-res videos from winning noise/motion by "looking cleaner"
        if v1_resolution and v2_resolution:
            self.axis_scorer.set_resolution_info(v1_resolution, v2_resolution)
            
            # Inject Information Preservation metrics based on resolution
            self._inject_information_preservation_metrics(
                metrics_v1, metrics_v2, v1_resolution, v2_resolution
            )
        
        # Score all axes
        axis_results = self.axis_scorer.score_axes(metrics_v1, metrics_v2)
        significance_notes = self._apply_statistical_significance(axis_results, frame_metrics)
        hdr_mode_notes = self._apply_hdr_mode_to_axes(axis_results)

        # Stability analysis (precision-first)
        if frame_metrics:
            stability_map = self._compute_axis_stability(frame_metrics)
            for r in axis_results:
                if r.axis_name in stability_map:
                    stability_score, std_delta = stability_map[r.axis_name]
                    r.stability = stability_score
                    r.stability_std = std_delta
                    if self.precision_mode:
                        r.confidence *= (1.0 - self.precision_bias_strength + self.precision_bias_strength * stability_score)
        
        # Count axis wins (ONLY from ACTIVE axes)
        active_results = [r for r in axis_results if r.active]
        v1_wins = sum(1 for r in active_results if r.winner == AxisWinner.VIDEO1)
        v2_wins = sum(1 for r in active_results if r.winner == AxisWinner.VIDEO2)
        ties = sum(1 for r in active_results if r.winner == AxisWinner.TIE)
        
        # Scene-level analysis (if data available)
        scene_analysis = []
        if frame_metrics and frame_brightnesses:
            scene_analysis = self.scene_analyzer.analyze_by_scene(
                frame_metrics, frame_brightnesses
            )
            # An axis that is inactive for the pair (HDR fidelity when HDR meets SDR) is inactive in
            # every scene too: re-scoring the raw frames per scene gave it real winners, which counted
            # in the scene report and in the scene-consistency factor of the confidence.
            inactive_axes = {r.axis_name for r in axis_results if not r.active}
            for scene in scene_analysis:
                scene.axis_winners = {name: w for name, w in scene.axis_winners.items()
                                      if name not in inactive_axes}

        # Detect resolution mismatch (different dimensions = significant)
        resolution_mismatch = self._check_resolution_mismatch(v1_resolution, v2_resolution)
        
        # Calculate confidence (with resolution dampening if needed)
        confidence, _conf_explanation = self.confidence_calc.calculate(
            axis_results, scene_analysis, resolution_mismatch
        )

        confidence, calibration_notes = self._calibrate_confidence(confidence, axis_results)
        calibration_notes = [*significance_notes, *hdr_mode_notes, *calibration_notes]
        
        # Determine overall winner (based on active axes only)
        if v1_wins > v2_wins:
            winner = AxisWinner.VIDEO1
        elif v2_wins > v1_wins:
            winner = AxisWinner.VIDEO2
        else:
            winner = AxisWinner.TIE
        
        # Generate strength/trade-off summaries (only from active axes)
        strengths_v1 = [
            r.display_name for r in active_results 
            if r.winner == AxisWinner.VIDEO1 and r.confidence > 0.3
        ]
        strengths_v2 = [
            r.display_name for r in active_results 
            if r.winner == AxisWinner.VIDEO2 and r.confidence > 0.3
        ]
        trade_offs = [
            f"{r.display_name}: V1={r.score_v1:.1f}, V2={r.score_v2:.1f}"
            for r in active_results if r.winner == AxisWinner.TIE
        ]
        
        # Note inactive axes in trade_offs
        inactive_axes = [r for r in axis_results if not r.active]
        for r in inactive_axes:
            trade_offs.append(f"{r.display_name}: not compared ({r.inactive_reason})")
        
        return AxisScoringResult(
            winner=winner,
            confidence=confidence,
            axis_results=axis_results,
            axis_wins_v1=v1_wins,
            axis_wins_v2=v2_wins,
            axis_ties=ties,
            scene_analysis=scene_analysis,
            strengths_v1=strengths_v1,
            strengths_v2=strengths_v2,
            trade_offs=trade_offs,
            confidence_notes=calibration_notes
        )
    
    def _inject_information_preservation_metrics(
        self,
        metrics_v1: Dict[str, float],
        metrics_v2: Dict[str, float],
        v1_resolution: Tuple[int, int],
        v2_resolution: Tuple[int, int]
    ):
        """
        Inject Information Preservation axis metrics based on video properties.
        
        This creates synthetic metrics for the Information Preservation axis:
        - spatial_information: Based on resolution (higher = more spatial info)
        - bit_depth_score: From bit depth metadata
        - chroma_subsampling_score: From chroma subsampling info
        
        The higher-resolution video gets higher spatial_information score,
        preventing lower-res from winning just by "looking cleaner".
        
        CROPPED RESOLUTION PENALTY (v3.2.4):
        Videos with letterboxing/pillarboxing (e.g., 1920x804 vs 1920x1080)
        have less information per frame. The penalty is proportional to
        the pixel ratio relative to standard aspect ratios.
        """
        # Calculate spatial information based on resolution
        # Use pixel count normalized to 100 (4K = 100, 1080p = ~25, 720p = ~11)
        REF_PIXELS = 3840 * 2160  # 4K as reference
        
        v1_pixels = v1_resolution[0] * v1_resolution[1]
        v2_pixels = v2_resolution[0] * v2_resolution[1]
        
        # Non-linear scaling: sqrt to prevent 4K from completely dominating
        # But still clearly separate 720p from 1080p from 4K
        v1_spatial = min(100, (v1_pixels / REF_PIXELS) ** 0.5 * 100)
        v2_spatial = min(100, (v2_pixels / REF_PIXELS) ** 0.5 * 100)
        
        # CROPPED RESOLUTION PENALTY
        # If one video has same width but less height (letterboxed), penalize it
        # This catches cases like 1920x804 (2.39:1 crop) vs 1920x1080 (16:9)
        # The penalty scales with how much information is missing
        
        # Calculate expected pixels for the width (assuming 16:9 or wider)
        v1_expected_height = v1_resolution[0] * 9 // 16  # 16:9 height for this width
        v2_expected_height = v2_resolution[0] * 9 // 16
        
        # If actual height is significantly less than expected, apply penalty
        v1_height_ratio = min(1.0, v1_resolution[1] / v1_expected_height) if v1_expected_height > 0 else 1.0
        v2_height_ratio = min(1.0, v2_resolution[1] / v2_expected_height) if v2_expected_height > 0 else 1.0
        
        # Apply crop penalty (square root for softer effect, but still meaningful)
        # e.g., 804/1080 = 0.744, sqrt = 0.86, penalty multiplier
        v1_spatial *= v1_height_ratio ** 0.5
        v2_spatial *= v2_height_ratio ** 0.5
        
        metrics_v1['spatial_information'] = v1_spatial
        metrics_v2['spatial_information'] = v2_spatial
        
        # Bit depth score (if not already present)
        # Get from existing metadata or default based on codec hints
        if 'bit_depth_score' not in metrics_v1:
            bit_depth_v1 = metrics_v1.get('bit_depth', 8)
            if bit_depth_v1 >= 10:
                metrics_v1['bit_depth_score'] = 100
            elif bit_depth_v1 >= 8:
                metrics_v1['bit_depth_score'] = 60
            else:
                metrics_v1['bit_depth_score'] = 40
                
        if 'bit_depth_score' not in metrics_v2:
            bit_depth_v2 = metrics_v2.get('bit_depth', 8)
            if bit_depth_v2 >= 10:
                metrics_v2['bit_depth_score'] = 100
            elif bit_depth_v2 >= 8:
                metrics_v2['bit_depth_score'] = 60
            else:
                metrics_v2['bit_depth_score'] = 40
        
        # Chroma subsampling score (if not already present)
        # Default to 60 (4:2:0) if not specified
        if 'chroma_subsampling_score' not in metrics_v1:
            metrics_v1['chroma_subsampling_score'] = 60  # Assume 4:2:0
        if 'chroma_subsampling_score' not in metrics_v2:
            metrics_v2['chroma_subsampling_score'] = 60
    
    def _estimate_motion_ratio(
        self,
        metrics_v1: Dict[str, float],
        metrics_v2: Dict[str, float]
    ) -> float:
        """
        Estimate how much of the video contains motion from available metrics.
        
        Heuristic:
        - High temporal_consistency_std suggests lots of motion changes
        - High motion_flow values suggest motion content
        - If no motion metrics available, assume 0.3 (30% motion) as conservative default
        
        Returns:
            Estimated ratio of motion scenes (0.0 to 1.0)
        """
        motion_indicators = []
        
        # Check temporal consistency variability
        temporal_std_v1 = metrics_v1.get('temporal_consistency_std', 0)
        temporal_std_v2 = metrics_v2.get('temporal_consistency_std', 0)
        avg_temporal_std = (temporal_std_v1 + temporal_std_v2) / 2
        
        if avg_temporal_std > 0:
            # High temporal std = more motion/scene changes
            # std of 0.1 = ~30% motion, std of 0.3 = ~70% motion
            motion_from_temporal = min(avg_temporal_std * 2.0, 1.0)
            motion_indicators.append(motion_from_temporal)
        
        # Check motion-related metrics directly
        motion_v1 = metrics_v1.get('motion_score', 0)
        motion_v2 = metrics_v2.get('motion_score', 0)
        
        if motion_v1 > 0 or motion_v2 > 0:
            avg_motion = (motion_v1 + motion_v2) / 2
            # Normalize motion score (assume 50 is high motion)
            motion_from_score = min(avg_motion / 50, 1.0)
            motion_indicators.append(motion_from_score)
        
        # If we have indicators, average them
        if motion_indicators:
            ratio = np.mean(motion_indicators)
            # Clamp to reasonable range
            return max(0.1, min(0.9, ratio))
        
        # Conservative default: assume 30% motion
        return 0.3


# =============================================================================
# HDR/DV QUALITY ANALYZER
# =============================================================================

class HDRQualityAnalyzer:
    """
    Detects when HDR/DV versions have quality issues that should make them LOSE.
    
    DV is NOT automatically superior. This analyzer detects:
    1. Highlight clipping (aggressive tone mapping)
    2. Raised blacks (bad DV conversion)
    3. Fake DV (single-layer MEL abuse, SDR-grade luminance)
    4. Motion damage from HDR pipeline
    
    RULE: If DV version has these issues AND loses key axes, it CANNOT win.
    """
    
    # Thresholds for detecting HDR issues
    HIGHLIGHT_CLIPPING_THRESHOLD = 0.85   # High histogram concentration at max
    RAISED_BLACK_THRESHOLD = 0.05         # Shadow floor above this = raised blacks
    FAKE_HDR_PEAK_THRESHOLD = 200         # Peak < 200 nits = probably fake HDR
    LOW_SHADOW_ENTROPY_THRESHOLD = 2.0    # Low entropy in shadows = crushed
    
    def analyze(
        self,
        metrics_v1: Dict[str, float],
        metrics_v2: Dict[str, float],
        v1_is_hdr: bool = False,
        v2_is_hdr: bool = False,
        v1_is_dv: bool = False,
        v2_is_dv: bool = False
    ) -> List[str]:
        """
        Analyze HDR/DV quality issues and return warnings.
        
        Returns:
            List of warning strings for detected issues
        """
        warnings = []
        
        # Check V1 HDR issues
        if v1_is_hdr or v1_is_dv:
            v1_warnings = self._check_hdr_issues(metrics_v1, "Video 1", v1_is_dv)
            warnings.extend(v1_warnings)
        
        # Check V2 HDR issues
        if v2_is_hdr or v2_is_dv:
            v2_warnings = self._check_hdr_issues(metrics_v2, "Video 2", v2_is_dv)
            warnings.extend(v2_warnings)
        
        return warnings
    
    def _check_hdr_issues(
        self, 
        metrics: Dict[str, float], 
        video_name: str,
        is_dv: bool
    ) -> List[str]:
        """Check a single video for HDR quality issues"""
        issues = []
        
        # 1. Highlight clipping
        highlight_clip = metrics.get('highlight_clipping', 0)
        if highlight_clip > self.HIGHLIGHT_CLIPPING_THRESHOLD:
            issues.append(f"{video_name}: Highlight clipping detected (aggressive tone mapping)")
        
        # 2. Raised blacks
        black_level = metrics.get('hdr_black_level', 0)
        if black_level > self.RAISED_BLACK_THRESHOLD:
            issues.append(f"{video_name}: Raised black floor (crushed shadows)")
        
        # 3. Low shadow detail / entropy
        shadow_detail = metrics.get('shadow_detail', 100)
        if shadow_detail < 50:  # Low shadow variance
            issues.append(f"{video_name}: Low shadow detail (possible black crush)")
        
        # 4. Fake HDR (low peak brightness)
        peak_brightness = metrics.get('hdr_peak_brightness', 500)
        if is_dv and peak_brightness < self.FAKE_HDR_PEAK_THRESHOLD:
            issues.append(f"{video_name}: Suspected fake DV (peak brightness too low)")
        
        # 5. HDR evidence lower than SDR baseline
        hdr_score = metrics.get('hdr_implementation', 50)
        if is_dv and hdr_score < 40:
            issues.append(f"{video_name}: DV implementation score below SDR baseline")
        
        return issues
    
    def should_hdr_lose(
        self,
        axis_results: List['AxisResult'],
        hdr_warnings: List[str],
        hdr_video: str  # "video1" or "video2"
    ) -> Tuple[bool, str]:
        """
        Determine if HDR/DV version should be forced to lose.
        
        RULE: If HDR version has quality issues AND loses motion OR hdr axis,
        it cannot win overall even if it wins other axes.
        
        Returns:
            (should_lose, reason)
        """
        if not hdr_warnings:
            return False, ""
        
        # Check if HDR loses critical axes
        hdr_winner = AxisWinner.VIDEO1 if hdr_video == "video1" else AxisWinner.VIDEO2
        
        motion_result = next((r for r in axis_results if r.axis_name == 'motion_integrity'), None)
        hdr_result = next((r for r in axis_results if r.axis_name == 'hdr_fidelity'), None)
        
        # Critical axis losses
        motion_lost = motion_result and motion_result.winner != hdr_winner and motion_result.winner != AxisWinner.TIE
        hdr_lost = hdr_result and hdr_result.winner != hdr_winner and hdr_result.winner != AxisWinner.TIE
        
        # If HDR has issues AND loses either motion or HDR axis, it should lose
        if motion_lost or hdr_lost:
            lost_axes = []
            if motion_lost:
                lost_axes.append("motion integrity")
            if hdr_lost:
                lost_axes.append("HDR fidelity")
            
            reason = f"HDR/DV version has quality issues ({len(hdr_warnings)} detected) and lost {', '.join(lost_axes)}"
            return True, reason
        
        return False, ""


# =============================================================================
# GUARANTEE STATEMENT
# =============================================================================

TOOL_GUARANTEE = """
┌─────────────────────────────────────────────────────────────────────────────┐
│                          WHAT THIS TOOL GUARANTEES                          │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Given two distorted versions of the SAME CONTENT, this tool identifies     │
│  which encode better preserves the original intent across up to 9           │
│  independent degradation axes:                                              │
│                                                                             │
│    1. Detail Preservation  - Fine detail without over-sharpening            │
│    2. Noise Handling       - Film grain kept, compression noise removed     │
│    3. Compression Damage   - Fewer banding/blocking artifacts               │
│    4. Motion Integrity     - Correct cadence without blending               │
│    5. HDR/Tonemap Fidelity - Balanced highlights/shadows/midtones           │
│    6. Color Stability      - Natural colors without drift                   │
│    7. Perceptual Quality   - No obvious aesthetic degradation               │
│    8. Texture Preservation - Surface texture kept, no over-smoothing        │
│    9. Information Preservation - From the file labels (size, bit depth,     │
│       colour sampling), not measured from the pictures                      │
│                                                                             │
│  Axes 1 to 8 measure the pictures. The recommendation follows the weighted  │
│  axis scores unless a format rule (for example Dolby Vision over SDR)       │
│  decides first; the report then names that rule. An axis that cannot be     │
│  compared for a pair (HDR fidelity when one file is SDR) counts nowhere.    │
│  Confidence reflects how clearly the measured pictures differ.              │
│                                                                             │
│  This tool does NOT:                                                        │
│      - Measure absolute quality (only relative comparison)                  │
│      - Add points to the scores for bitrate, file size or HDR labels        │
│        (format rules are separate and always named)                         │
│      - Count correlated metrics as independent votes                        │
│                                                                             │
│  Use this tool when:                                                        │
│      - Comparing different encodes of the SAME movie                        │
│      - Deciding between releases (web-dl vs remux vs encode)                │
│      - Understanding trade-offs (what each version does better)             │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
"""


def print_guarantee():
    """Print the tool guarantee statement"""
    print(TOOL_GUARANTEE)


_DEFAULT_AXIS_SCORING_OVERRIDES = {
    "strong_tie_margin": AxisScorer.STRONG_TIE_MARGIN,
    "weak_tie_margin": AxisScorer.WEAK_TIE_MARGIN,
    "max_confidence_few_wins": ConfidenceCalculator.MAX_CONFIDENCE_FEW_WINS,
    "max_confidence_moderate_wins": ConfidenceCalculator.MAX_CONFIDENCE_MODERATE_WINS,
    "max_confidence_min_wins": ConfidenceCalculator.MAX_CONFIDENCE_MIN_WINS,
    "low_alignment_confidence_cap": AxisScoringEngine.LOW_ALIGNMENT_CONFIDENCE_CAP,
    "very_low_alignment_confidence_cap": AxisScoringEngine.VERY_LOW_ALIGNMENT_CONFIDENCE_CAP,
    "near_tie_confidence_cap": AxisScoringEngine.NEAR_TIE_CONFIDENCE_CAP,
    "true_tie_confidence_cap": AxisScoringEngine.TRUE_TIE_CONFIDENCE_CAP,
}


def apply_axis_scoring_overrides(overrides: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """
    Apply runtime overrides for axis-scoring tie/confidence calibration.

    Unknown keys are ignored.
    """
    if not overrides:
        return {
            "strong_tie_margin": AxisScorer.STRONG_TIE_MARGIN,
            "weak_tie_margin": AxisScorer.WEAK_TIE_MARGIN,
            "max_confidence_few_wins": ConfidenceCalculator.MAX_CONFIDENCE_FEW_WINS,
            "max_confidence_moderate_wins": ConfidenceCalculator.MAX_CONFIDENCE_MODERATE_WINS,
            "max_confidence_min_wins": ConfidenceCalculator.MAX_CONFIDENCE_MIN_WINS,
            "low_alignment_confidence_cap": AxisScoringEngine.LOW_ALIGNMENT_CONFIDENCE_CAP,
            "very_low_alignment_confidence_cap": AxisScoringEngine.VERY_LOW_ALIGNMENT_CONFIDENCE_CAP,
            "near_tie_confidence_cap": AxisScoringEngine.NEAR_TIE_CONFIDENCE_CAP,
            "true_tie_confidence_cap": AxisScoringEngine.TRUE_TIE_CONFIDENCE_CAP,
        }

    def _as_float(name: str, minimum: float = 0.0, maximum: float = 100.0) -> Optional[float]:
        if name not in overrides:
            return None
        try:
            value = float(overrides[name])
        except (TypeError, ValueError):
            return None
        return max(minimum, min(maximum, value))

    strong_tie = _as_float("strong_tie_margin", 0.0, 100.0)
    weak_tie = _as_float("weak_tie_margin", 0.0, 100.0)
    if strong_tie is not None:
        AxisScorer.STRONG_TIE_MARGIN = strong_tie
    if weak_tie is not None:
        AxisScorer.WEAK_TIE_MARGIN = weak_tie
    if AxisScorer.WEAK_TIE_MARGIN < AxisScorer.STRONG_TIE_MARGIN:
        AxisScorer.WEAK_TIE_MARGIN = AxisScorer.STRONG_TIE_MARGIN

    few_wins = _as_float("max_confidence_few_wins", 0.0, 100.0)
    moderate_wins = _as_float("max_confidence_moderate_wins", 0.0, 100.0)
    min_wins = _as_float("max_confidence_min_wins", 0.0, 100.0)
    if few_wins is not None:
        ConfidenceCalculator.MAX_CONFIDENCE_FEW_WINS = few_wins
    if moderate_wins is not None:
        ConfidenceCalculator.MAX_CONFIDENCE_MODERATE_WINS = moderate_wins
    if min_wins is not None:
        ConfidenceCalculator.MAX_CONFIDENCE_MIN_WINS = min_wins

    low_align = _as_float("low_alignment_confidence_cap", 0.0, 100.0)
    very_low_align = _as_float("very_low_alignment_confidence_cap", 0.0, 100.0)
    near_tie_cap = _as_float("near_tie_confidence_cap", 0.0, 100.0)
    true_tie_cap = _as_float("true_tie_confidence_cap", 0.0, 100.0)
    if low_align is not None:
        AxisScoringEngine.LOW_ALIGNMENT_CONFIDENCE_CAP = low_align
    if very_low_align is not None:
        AxisScoringEngine.VERY_LOW_ALIGNMENT_CONFIDENCE_CAP = very_low_align
    if near_tie_cap is not None:
        AxisScoringEngine.NEAR_TIE_CONFIDENCE_CAP = near_tie_cap
    if true_tie_cap is not None:
        AxisScoringEngine.TRUE_TIE_CONFIDENCE_CAP = true_tie_cap

    return apply_axis_scoring_overrides({})


def reset_axis_scoring_overrides() -> Dict[str, float]:
    """Reset runtime axis-scoring overrides back to repository defaults."""
    return apply_axis_scoring_overrides(_DEFAULT_AXIS_SCORING_OVERRIDES.copy())


# =============================================================================
# CLI TEST
# =============================================================================

if __name__ == '__main__':
    print_guarantee()
    
    # Example test with mock data
    print("\n" + "="*60)
    print("AXIS SCORING SYSTEM TEST")
    print("="*60 + "\n")
    
    # Mock aggregated metrics
    metrics_v1 = {
        'sharpness': 800,
        'edge_preservation': 45,
        'detail_variance': 2500,
        'halo_score': 15,  # Some halos (penalty)
        'grain_quality': 70,
        'chroma_noise': 8,
        'compression_noise': 20,
        'banding': 12,
        'blocking': 8,
        'noise_level': 15,
        'motion_integrity': 85,
        'temporal_consistency': 90,
        'frame_blending': 5,
        'hdr_highlight_score': 75,
        'hdr_shadow_score': 70,
        'hdr_midtone_score': 80,
        'dynamic_range': 200,
        'shadow_detail': 150,
        'highlight_detail': 120,
        'color_accuracy': 85,
        'saturation': 110,
        'neural_iqa': 65,
        'piqe': 25,
        'brisque': 30,
    }
    
    metrics_v2 = {
        'sharpness': 750,
        'edge_preservation': 42,
        'detail_variance': 2200,
        'halo_score': 5,  # Fewer halos
        'grain_quality': 60,
        'chroma_noise': 12,
        'compression_noise': 35,
        'banding': 18,
        'blocking': 15,
        'noise_level': 20,
        'motion_integrity': 90,
        'temporal_consistency': 88,
        'frame_blending': 3,
        'hdr_highlight_score': 80,
        'hdr_shadow_score': 65,
        'hdr_midtone_score': 78,
        'dynamic_range': 210,
        'shadow_detail': 130,
        'highlight_detail': 140,
        'color_accuracy': 80,
        'saturation': 105,
        'neural_iqa': 60,
        'piqe': 30,
        'brisque': 35,
    }
    
    engine = AxisScoringEngine()
    result = engine.score(metrics_v1, metrics_v2)
    
    print(f"WINNER: {result.winner.value.upper()}")
    print(f"CONFIDENCE: {result.confidence:.1f}%")
    print(f"\nAxis Wins: V1={result.axis_wins_v1}, V2={result.axis_wins_v2}, Ties={result.axis_ties}")
    
    print("\n" + "-"*60)
    print("AXIS RESULTS:")
    print("-"*60)
    
    for axis in result.axis_results:
        winner_icon = "🏆" if axis.winner != AxisWinner.TIE else "="
        print(f"\n{axis.display_name}:")
        print(f"  Evidence: V1={axis.evidence_v1:.1f}, V2={axis.evidence_v2:.1f}")
        print(f"  Penalty:  V1={axis.penalty_v1:.1f}, V2={axis.penalty_v2:.1f}")
        print(f"  Score:    V1={axis.score_v1:.1f}, V2={axis.score_v2:.1f}")
        print(f"  Winner:   {axis.winner.value} {winner_icon} (margin: {axis.margin:.1f}, conf: {axis.confidence:.2f})")
    
    print("\n" + "-"*60)
    print("SUMMARY:")
    print("-"*60)
    if result.strengths_v1:
        print(f"  Video 1 strengths: {', '.join(result.strengths_v1)}")
    if result.strengths_v2:
        print(f"  Video 2 strengths: {', '.join(result.strengths_v2)}")
    if result.trade_offs:
        print(f"  Trade-offs: {', '.join(result.trade_offs)}")
