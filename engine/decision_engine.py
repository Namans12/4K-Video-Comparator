#!/usr/bin/env python3
"""
Hierarchical Video Quality Decision Engine

Implements the Video Quality Decision Matrix:
1. Hard priority rules (source class, dynamic range, bit depth, etc.)
2. Weighted axis scoring with reliability-based weights
3. Tie-break rules for edge cases

Philosophy: "Hierarchical override > weighted perceptual scoring > rule-based tie resolution"

Key principles:
- Higher priority factors ALWAYS override lower ones
- Axes explain HOW degradation happens - rules decide WHETHER it matters
- Bitrate/resolution/codec interactions are modeled explicitly
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Any
from enum import Enum
from pathlib import Path
from axis_scoring import AxisWinner, classify_release_name

# Shorthand constants for winner string values (avoid typos)
_V1 = AxisWinner.VIDEO1.value  # 'video1'
_V2 = AxisWinner.VIDEO2.value  # 'video2'
_TIE = AxisWinner.TIE.value    # 'tie'


# =============================================================================
# ENUMS AND CONSTANTS
# =============================================================================

class SourceClass(Enum):
    """Video source classification hierarchy (P0)"""
    REMUX = 0       # Highest quality - direct disc rip
    WEBDL = 1       # Web download - high quality stream
    ENCODE = 2      # Scene group encodes (x264/x265 + release group)
    WEBRIP = 3      # Screen capture/re-encode
    HDTV = 4        # TV broadcast capture
    CAM = 5         # Camera / telesync / telecine recording
    UNKNOWN = 99


# classify_release_name() label -> SourceClass ('dvdrip' has no class: stays UNKNOWN)
_SOURCE_TYPE_TO_CLASS = {
    'remux': SourceClass.REMUX,
    'web-dl': SourceClass.WEBDL,
    'encode': SourceClass.ENCODE,
    'bluray': SourceClass.ENCODE,   # BluRay without encode signature: high-quality encode
    'webrip': SourceClass.WEBRIP,
    'hdtv': SourceClass.HDTV,
    'cam': SourceClass.CAM,
}


class DynamicRange(Enum):
    """Dynamic range hierarchy (P1)"""
    DOLBY_VISION = 0    # Best HDR
    HDR10_PLUS = 1      # Dynamic HDR
    HDR10 = 2           # Static HDR
    HLG = 3             # Broadcast HDR
    SDR = 4             # Standard
    UNKNOWN = 99


class ReleaseType(Enum):
    """Release type hierarchy (P4)"""
    HYBRID = 0          # Best of multiple sources
    PROPER = 1          # Fixed release
    SINGLE_SOURCE = 2   # Single source encode
    UNKNOWN = 99


class DecisionReason(Enum):
    """Reasons for winner selection - useful for learning"""
    SOURCE_CLASS = "SOURCE_CLASS"
    DYNAMIC_RANGE = "DYNAMIC_RANGE"
    BIT_DEPTH = "BIT_DEPTH"
    CONTAINER = "CONTAINER"
    RELEASE_TYPE = "RELEASE_TYPE"
    CODEC_PREFERENCE = "CODEC_PREFERENCE"
    BITRATE_STARVATION = "BITRATE_STARVATION"
    AXIS_SCORE = "AXIS_SCORE"
    INFORMATION_PRESERVATION = "INFORMATION_PRESERVATION"
    NOISE_HANDLING = "NOISE_HANDLING"
    MOTION_INTEGRITY = "MOTION_INTEGRITY"
    HDR_FIDELITY = "HDR_FIDELITY"
    COMPRESSION_DAMAGE = "COMPRESSION_DAMAGE"
    HYBRID_MUX = "HYBRID_MUX"
    TIE_BREAK = "TIE_BREAK"


# Axis weights based on reliability matrix
AXIS_WEIGHTS = {
    'information_preservation': 0.30,  # ⭐⭐⭐⭐⭐ Best hidden indicator
    'noise_handling': 0.25,            # ⭐⭐⭐⭐☆ Strong bitrate starvation indicator
    'motion_integrity': 0.20,          # ⭐⭐⭐⭐☆ First to break in low bitrate
    'texture_preservation': 0.18,      # ⭐⭐⭐⭐☆ Detects DNR / grain stripping
    'hdr_fidelity': 0.15,              # ⭐⭐⭐⭐☆ Meaningful only for HDR vs HDR
    'compression_damage': 0.10,        # ⭐⭐⭐☆☆ Often ties
}
DEFAULT_AXIS_WEIGHTS = AXIS_WEIGHTS.copy()

# The scorer (axis_scoring.py) names the HDR axis 'hdr_fidelity'. This table once used
# 'hdr_tonemap_fidelity', which never matched, so the HDR axis got the default weight and
# the both-HDR exclusion never fired. The old name is still accepted as an alias.
AXIS_NAME_ALIASES = {'hdr_tonemap_fidelity': 'hdr_fidelity'}


def _canonical_axis_scores(axis_scores):
    """Return axis_scores with any aliased axis names replaced by the scorer's names."""
    return {AXIS_NAME_ALIASES.get(k, k): v for k, v in (axis_scores or {}).items()}

# Ignored axes (too unreliable)
IGNORED_AXES = {
    'perceptual_quality',    # ⭐☆☆☆☆ Mostly noise/disabled
    # 'texture_preservation' was ignored here as "almost always ties" - but it tied
    # because its evidence metrics (high_freq_energy, edge_microcontrast,
    # texture_variance) were never produced, so it silently defaulted to 100/100 for
    # both files. It now scores from measured flat-region texture retention and is the
    # axis that catches DNR / grain stripping, so it participates in the decision.
    'detail_preservation',   # ⭐⭐☆☆☆ Easily misleading (NEVER decide on this alone)
    'color_stability',       # ⭐⭐☆☆☆ Useful only for SDR vs HDR mismatches
}

# Codec/resolution/bitrate thresholds
CODEC_RESOLUTION_RULES = {
    '720p': {
        'x264_preferred': True,
        'x265_min_bitrate_kbps': 1300,
        'x264_min_bitrate_kbps': 1000,
    },
    '1080p': {
        'x264_preferred': False,
        'x265_min_bitrate_kbps': 1800,
        'x264_min_bitrate_kbps': 2500,
    },
    '2160p': {
        'x264_preferred': False,
        'x265_min_bitrate_kbps': 10000,
        'min_acceptable_bit_depth': 10,
        'webrip_max_bitrate': 10000,
        'webdl_min_bitrate': 20000,
        'remux_typical_bitrate': 45000,
    }
}


def apply_decision_engine_overrides(overrides: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """
    Apply runtime axis-weight overrides for the decision engine.

    Unknown keys are ignored. Weights are clamped to >=0 and normalized if sum > 0.
    """
    if not overrides:
        return AXIS_WEIGHTS.copy()

    for axis_name, value in overrides.items():
        axis_name = AXIS_NAME_ALIASES.get(axis_name, axis_name)
        if axis_name not in AXIS_WEIGHTS:
            continue
        try:
            AXIS_WEIGHTS[axis_name] = max(0.0, float(value))
        except (TypeError, ValueError):
            continue

    total = sum(AXIS_WEIGHTS.values())
    if total > 0:
        for axis_name in list(AXIS_WEIGHTS.keys()):
            AXIS_WEIGHTS[axis_name] = AXIS_WEIGHTS[axis_name] / total

    return AXIS_WEIGHTS.copy()


def reset_decision_engine_overrides() -> Dict[str, float]:
    """Reset decision-engine axis weights to repository defaults."""
    AXIS_WEIGHTS.update(DEFAULT_AXIS_WEIGHTS)
    return AXIS_WEIGHTS.copy()


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class VideoAttributes:
    """Parsed video attributes for decision making"""
    filename: str
    resolution: str               # '720p', '1080p', '2160p'
    width: int
    height: int
    codec: str                    # 'x264', 'x265', 'av1', etc.
    codec_family: str             # 'H.264/AVC', 'H.265/HEVC', etc.
    bitrate_kbps: int
    bit_depth: int                # 8, 10, 12
    dynamic_range: DynamicRange
    source_class: SourceClass
    release_type: ReleaseType
    container: str                # 'mkv', 'mp4'
    is_hybrid: bool
    
    @classmethod
    def from_metadata(cls, metadata: Any, filename: Optional[str] = None) -> 'VideoAttributes':
        """Create from VideoMetadata object or dict"""
        if hasattr(metadata, 'filename'):
            # VideoMetadata object
            fname = filename or metadata.filename
            return cls(
                filename=fname,
                resolution=metadata.resolution_label,
                width=metadata.width,
                height=metadata.height,
                codec=cls._parse_codec(metadata.codec_family),
                codec_family=metadata.codec_family,
                bitrate_kbps=metadata.bitrate_kbps,
                bit_depth=metadata.bit_depth,
                dynamic_range=cls._parse_dynamic_range(metadata.hdr_format),
                source_class=cls._parse_source_class(fname),
                release_type=cls._parse_release_type(fname),
                container=cls._parse_container(fname),
                is_hybrid=cls._is_hybrid(fname)
            )
        else:
            # Dict-like
            fname = filename or metadata.get('filename', '')
            return cls(
                filename=fname,
                resolution=metadata.get('resolution_label', '1080p'),
                width=metadata.get('width', 1920),
                height=metadata.get('height', 1080),
                codec=cls._parse_codec(metadata.get('codec_family', '')),
                codec_family=metadata.get('codec_family', ''),
                bitrate_kbps=metadata.get('bitrate_kbps', 0),
                bit_depth=metadata.get('bit_depth', 8),
                dynamic_range=cls._parse_dynamic_range(metadata.get('hdr_format', 'SDR')),
                source_class=cls._parse_source_class(fname),
                release_type=cls._parse_release_type(fname),
                container=cls._parse_container(fname),
                is_hybrid=cls._is_hybrid(fname)
            )
    
    @staticmethod
    def _parse_codec(codec_family: str) -> str:
        """Parse codec family to simple name"""
        codec_lower = codec_family.lower() if codec_family else ''
        if 'h.264' in codec_lower or 'avc' in codec_lower or 'x264' in codec_lower:
            return 'x264'
        elif 'h.265' in codec_lower or 'hevc' in codec_lower or 'x265' in codec_lower:
            return 'x265'
        elif 'av1' in codec_lower:
            return 'av1'
        elif 'vp9' in codec_lower:
            return 'vp9'
        return 'unknown'
    
    @staticmethod
    def _parse_dynamic_range(hdr_format: str) -> DynamicRange:
        """Parse HDR format to enum"""
        if not hdr_format:
            return DynamicRange.SDR
        hdr_lower = hdr_format.lower()
        if 'dolby vision' in hdr_lower or 'dv' in hdr_lower:
            return DynamicRange.DOLBY_VISION
        elif 'hdr10+' in hdr_lower or 'hdr10plus' in hdr_lower:
            return DynamicRange.HDR10_PLUS
        elif 'hdr10' in hdr_lower or 'hdr' in hdr_lower:
            return DynamicRange.HDR10
        elif 'hlg' in hdr_lower:
            return DynamicRange.HLG
        return DynamicRange.SDR
    
    @staticmethod
    def _parse_source_class(filename: str) -> SourceClass:
        """Parse source class from filename.

        Delegates to axis_scoring.classify_release_name so the hard source-class rule
        and the axis pipeline-trust factor can never disagree about a filename, and the
        container extension never changes the class.
        """
        return _SOURCE_TYPE_TO_CLASS.get(classify_release_name(filename), SourceClass.UNKNOWN)
    
    @staticmethod
    def _parse_release_type(filename: str) -> ReleaseType:
        """Parse release type from filename"""
        fname_lower = filename.lower()
        if 'hybrid' in fname_lower:
            return ReleaseType.HYBRID
        elif 'proper' in fname_lower:
            return ReleaseType.PROPER
        return ReleaseType.SINGLE_SOURCE
    
    @staticmethod
    def _parse_container(filename: str) -> str:
        """Parse container format"""
        ext = Path(filename).suffix.lower()
        if ext in ['.mkv', '.mk3d', '.mka']:
            return 'mkv'
        elif ext in ['.mp4', '.m4v']:
            return 'mp4'
        elif ext in ['.avi']:
            return 'avi'
        return 'unknown'
    
    @staticmethod
    def _is_hybrid(filename: str) -> bool:
        """Check if hybrid release"""
        return 'hybrid' in filename.lower()


@dataclass
class DecisionResult:
    """Complete decision result with reasoning"""
    winner: str                      # 'video1', 'video2', 'tie'
    confidence: float                # 0-100 (LEGACY: use analytical_confidence + policy_preference instead)
    reasons: List[DecisionReason]    # Why this winner was chosen
    
    # Scores
    weighted_score_v1: float
    weighted_score_v2: float
    
    # Stage where decision was made
    decision_stage: str              # 'hard_rules', 'weighted_scoring', 'tie_break', 'equivalence'
    
    # Hard rule that triggered (if any)
    hard_rule_triggered: Optional[str] = None
    
    # Axis-level breakdown
    axis_contributions: Dict[str, Dict] = field(default_factory=dict)
    
    # Additional info
    warnings: List[str] = field(default_factory=list)
    confidence_reason: str = ""  # Human-readable reason for confidence level
    
    # NEW: Separate analytical confidence from policy preference
    analytical_confidence: float = 0.0  # 0-100: How confident that quality difference exists (evidence-based)
    policy_preference: Optional[str] = None  # 'video1', 'video2', None: Tie-break rule applied (compatibility)
    policy_reason: str = ""  # Why policy preference was applied (e.g., "HYBRID format preferred for compatibility")
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'winner': self.winner,
            'confidence': self.confidence,
            'analytical_confidence': self.analytical_confidence,
            'policy_preference': self.policy_preference,
            'policy_reason': self.policy_reason,
            'reasons': [r.value for r in self.reasons],
            'weighted_score_v1': self.weighted_score_v1,
            'weighted_score_v2': self.weighted_score_v2,
            'decision_stage': self.decision_stage,
            'hard_rule_triggered': self.hard_rule_triggered,
            'axis_contributions': self.axis_contributions,
            'warnings': self.warnings,
            'confidence_reason': self.confidence_reason,
        }


# =============================================================================
# DECISION ENGINE
# =============================================================================

class HierarchicalDecisionEngine:
    """
    Implements hierarchical video quality decision making.
    
    Stage 1: Hard Rules (non-negotiable overrides)
    Stage 2: Weighted Axis Scoring
    Stage 3: Tie-Break Rules
    """
    
    HIGH_RES_VALUES = ('1080p', '2160p', '4K UHD', '4K')
    UHD_RES_VALUES = ('2160p', '4K UHD', '4K')
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or logging.getLogger(__name__)
        self.epsilon = 5.0  # Score difference threshold for tie detection
        self.dv_comparison = None  # Optional DV comparison results
    
    # Map axis names to their corresponding DecisionReason
    _AXIS_REASON_MAP = {
        'information_preservation': DecisionReason.INFORMATION_PRESERVATION,
        'noise_handling': DecisionReason.NOISE_HANDLING,
        'motion_integrity': DecisionReason.MOTION_INTEGRITY,
        'hdr_fidelity': DecisionReason.HDR_FIDELITY,
        'compression_damage': DecisionReason.COMPRESSION_DAMAGE,
    }

    @staticmethod
    def _collect_axis_reasons(axis_scores: Dict[str, Tuple[float, float]]) -> List[DecisionReason]:
        """Collect reasons from axes where either video wins by >5 points."""
        reasons = []
        for axis_name, (v1, v2) in axis_scores.items():
            if axis_name in IGNORED_AXES:
                continue
            reason = HierarchicalDecisionEngine._AXIS_REASON_MAP.get(axis_name)
            if reason and (abs(v1 - v2) > 5):
                reasons.append(reason)
        return reasons

    @staticmethod
    def _count_axis_wins(axis_scores: Dict[str, Tuple[float, float]],
                         margin: float = 3.0) -> Tuple[int, int]:
        """Count axis wins for v1 and v2 with the given margin threshold."""
        v1_wins = v2_wins = 0
        for axis_name, (v1, v2) in axis_scores.items():
            if axis_name in IGNORED_AXES:
                continue
            if v1 > v2 + margin:
                v1_wins += 1
            elif v2 > v1 + margin:
                v2_wins += 1
        return v1_wins, v2_wins

    def decide(
        self,
        video1_attrs: VideoAttributes,
        video2_attrs: VideoAttributes,
        axis_scores: Dict[str, Tuple[float, float]],
        skip_hard_rule_families: Optional[set] = None,
        skip_tie_break_families: Optional[set] = None,
    ) -> DecisionResult:
        """
        Make hierarchical decision between two videos.

        ``skip_tie_break_families``: families whose label-based TIE-BREAK must not be used
        either (e.g. DYNAMIC_RANGE for a file whose HDR was measured to be fake).
        """
        skip_tb = {str(r).upper() for r in (skip_tie_break_families or set())}
        warnings: List[str] = []
        axis_scores = _canonical_axis_scores(axis_scores)
        
        # STAGE 0: Calculate weighted scores
        weighted_v1, weighted_v2, axis_contribs = self._calculate_weighted_scores(
            axis_scores, video1_attrs, video2_attrs
        )
        
        # STAGE 1: Hard Priority Rules
        hard_decision = self._apply_hard_rules(
            video1_attrs, video2_attrs, [], warnings,
            weighted_v1, weighted_v2, axis_contribs,
            skip_hard_rule_families=skip_hard_rule_families
        )
        if hard_decision:
            return hard_decision
        
        # STAGE 2: Weighted Axis Scoring
        reasons = self._collect_axis_reasons(axis_scores)
        v1_axis_wins, v2_axis_wins = self._count_axis_wins(axis_scores)
        score_diff = weighted_v1 - weighted_v2
        axis_win_diff = v1_axis_wins - v2_axis_wins
        
        # Conflicting evidence: the axis majority and the weighted score point at
        # different videos. Each is a legitimate measure (the count ignores axis
        # importance; the weighted score ignores how many independent aspects agree), so a
        # confident named winner is not justified unless one side is clearly decisive.
        if axis_win_diff != 0 and score_diff != 0 and (axis_win_diff > 0) != (score_diff > 0):
            conflict = (f"Axis wins V1={v1_axis_wins}/V2={v2_axis_wins} point at "
                        f"{'V1' if axis_win_diff > 0 else 'V2'} but weighted scores "
                        f"({weighted_v1:.1f} vs {weighted_v2:.1f}) point at "
                        f"{'V1' if score_diff > 0 else 'V2'}")
            if abs(score_diff) >= self.epsilon:
                # A clear weighted-score gap outweighs a thin axis count.
                winner = _V1 if score_diff > 0 else _V2
                analytical_conf = min(60.0, 45 + abs(score_diff))
                warnings.append(conflict + " - decided by the weighted score (clear gap)")
                reasons.append(DecisionReason.AXIS_SCORE)
                return DecisionResult(
                    winner=winner, confidence=analytical_conf,
                    analytical_confidence=analytical_conf,
                    policy_preference=None, policy_reason="",
                    reasons=list(set(reasons)),
                    weighted_score_v1=weighted_v1, weighted_score_v2=weighted_v2,
                    decision_stage='weighted_scoring',
                    axis_contributions=axis_contribs, warnings=warnings,
                    confidence_reason=conflict,
                )
            if abs(axis_win_diff) >= 2:
                # Two or more independent axes agree and the weighted gap is small:
                # keep the axis majority, but flag the disagreement and cap confidence.
                winner = _V1 if axis_win_diff > 0 else _V2
                analytical_conf = min(55.0, 40 + abs(axis_win_diff) * 5)
                warnings.append(conflict + " - decided by the axis majority; confidence capped")
                reasons.append(DecisionReason.AXIS_SCORE)
                return DecisionResult(
                    winner=winner, confidence=analytical_conf,
                    analytical_confidence=analytical_conf,
                    policy_preference=None, policy_reason="",
                    reasons=list(set(reasons)),
                    weighted_score_v1=weighted_v1, weighted_score_v2=weighted_v2,
                    decision_stage='weighted_scoring',
                    axis_contributions=axis_contribs, warnings=warnings,
                    confidence_reason=conflict,
                )
            # One axis against a small weighted gap: too thin to call analytically.
            # Fall through to the objective stream-level tie-breaks (bit depth, bitrate),
            # which carry confidence 0 and are reported as a policy preference.
            warnings.append(conflict + " - evidence too thin; tie-break rules applied")
            return self._apply_tie_breaks(
                video1_attrs, video2_attrs, weighted_v1, weighted_v2, axis_contribs, warnings,
                skip_families=skip_tb
            )

        # Axis majority takes precedence
        if axis_win_diff != 0:
            winner = _V1 if axis_win_diff > 0 else _V2
            margin_bonus = min(20, abs(score_diff) * 2)
            axis_bonus = min(30, abs(axis_win_diff) * 15)
            analytical_conf = min(95, 50 + margin_bonus + axis_bonus)
            reasons.append(DecisionReason.AXIS_SCORE)
            return DecisionResult(
                winner=winner, confidence=analytical_conf,
                analytical_confidence=analytical_conf,
                policy_preference=None, policy_reason="",
                reasons=list(set(reasons)),
                weighted_score_v1=weighted_v1, weighted_score_v2=weighted_v2,
                decision_stage='weighted_scoring',
                axis_contributions=axis_contribs, warnings=warnings,
                confidence_reason=f"Axis wins: V1={v1_axis_wins}, V2={v2_axis_wins} | Score diff: {abs(score_diff):.1f}",
            )
        
        # No axis majority - fall back to score difference
        if abs(score_diff) >= self.epsilon:
            winner = _V1 if score_diff > 0 else _V2
            analytical_conf = min(95, 60 + abs(score_diff) * 1.5)
            reasons.append(DecisionReason.AXIS_SCORE)
            return DecisionResult(
                winner=winner, confidence=analytical_conf,
                analytical_confidence=analytical_conf,
                policy_preference=None, policy_reason="",
                reasons=list(set(reasons)),
                weighted_score_v1=weighted_v1, weighted_score_v2=weighted_v2,
                decision_stage='weighted_scoring',
                axis_contributions=axis_contribs, warnings=warnings,
                confidence_reason=f"Weighted axis score difference: {abs(score_diff):.1f} points",
            )
        
        # STAGE 3: Tie-Break Rules
        return self._apply_tie_breaks(
            video1_attrs, video2_attrs, weighted_v1, weighted_v2, axis_contribs, warnings,
            skip_families=skip_tb
        )
    
    @staticmethod
    def _make_hard_result(winner: str, confidence: float, reason: DecisionReason,
                          rule_str: str, conf_reason: str,
                          weighted_v1: float, weighted_v2: float,
                          axis_contribs: Dict, warnings: List[str]) -> DecisionResult:
        # Report the MEASURED weighted scores. Forcing the rule's winner to 100 made a
        # visibly worse file show "100.0 vs 56.4"; the rule is flagged separately
        # (hard_rule_triggered / decision_stage), not by rewriting the numbers.
        s1 = max(1.0, weighted_v1)
        s2 = max(1.0, weighted_v2)
        return DecisionResult(
            winner=winner, confidence=confidence, analytical_confidence=confidence,
            policy_preference=None, policy_reason='',
            reasons=[reason],
            weighted_score_v1=s1, weighted_score_v2=s2,
            decision_stage='hard_rules', hard_rule_triggered=rule_str,
            axis_contributions=axis_contribs, warnings=warnings,
            confidence_reason=conf_reason,
        )

    def _apply_hard_rules(
        self,
        v1: VideoAttributes,
        v2: VideoAttributes,
        reasons: List[DecisionReason],
        warnings: List[str],
        weighted_v1: float,
        weighted_v2: float,
        axis_contribs: Dict,
        skip_hard_rule_families: Optional[set] = None
    ) -> Optional[DecisionResult]:
        """Apply hard priority rules (P0-P6)."""
        skip = {str(r).upper() for r in (skip_hard_rule_families or set())}
        hr = lambda w, c, r, rs, cr: self._make_hard_result(
            w, c, r, rs, cr, weighted_v1, weighted_v2, axis_contribs, warnings)

        if "SOURCE_CLASS" not in skip:
            result = self._check_source_class_rule(v1, v2, hr)
            if result:
                return result
        if "DYNAMIC_RANGE" not in skip:
            result = self._check_dynamic_range_rule(v1, v2, hr)
            if result:
                return result
        if "DV_QUALITY" not in skip:
            result = self._check_dv_quality_rule(v1, v2, axis_contribs, warnings)
            if result:
                return result
        if "BIT_DEPTH" not in skip:
            result = self._check_bit_depth_rule(v1, v2, hr)
            if result:
                return result
        return self._apply_codec_rules(v1, v2, reasons, warnings, weighted_v1, weighted_v2, axis_contribs)

    def _check_source_class_rule(self, v1, v2, hr):
        """P0: Source Class - REMUX > WEB-DL > ENCODE > WEBRip > HDTV."""
        # Unknown source tags are ambiguous and should not drive hard overrides.
        if v1.source_class == SourceClass.UNKNOWN or v2.source_class == SourceClass.UNKNOWN:
            return None
        if abs(v1.source_class.value - v2.source_class.value) < 2:
            return None
        for winner, better, worse in [(_V1, v1, v2), (_V2, v2, v1)]:
            if better.source_class.value < worse.source_class.value and better.source_class != SourceClass.UNKNOWN:
                self.logger.info(f"🏆 Hard rule P0: {better.source_class.name} beats {worse.source_class.name}")
                return hr(winner, 95.0, DecisionReason.SOURCE_CLASS,
                          f"SOURCE_CLASS: {better.source_class.name} > {worse.source_class.name}",
                          f"Hard rule: {better.source_class.name} always superior to {worse.source_class.name}")
        return None

    def _check_dynamic_range_rule(self, v1, v2, hr):
        """P1: Dynamic Range - DV > HDR10+/HDR10 > SDR."""
        for winner, better, worse in [(_V1, v1, v2), (_V2, v2, v1)]:
            if (better.dynamic_range.value < worse.dynamic_range.value
                    and better.dynamic_range != DynamicRange.UNKNOWN
                    and worse.dynamic_range != DynamicRange.UNKNOWN):
                self.logger.info(f"🏆 Hard rule P1: {better.dynamic_range.name} beats {worse.dynamic_range.name}")
                return hr(winner, 90.0, DecisionReason.DYNAMIC_RANGE,
                          f"DYNAMIC_RANGE: {better.dynamic_range.name} > {worse.dynamic_range.name}",
                          f"Hard rule: {better.dynamic_range.name} has superior dynamic range")
        return None

    def _check_bit_depth_rule(self, v1, v2, hr):
        """P2: Bit Depth - 10-bit > 8-bit for >=1080p content."""
        if v1.resolution not in self.HIGH_RES_VALUES and v2.resolution not in self.HIGH_RES_VALUES:
            return None
        for winner, better, worse in [(_V1, v1, v2), (_V2, v2, v1)]:
            if better.bit_depth > worse.bit_depth and better.bit_depth >= 10:
                self.logger.info(f"🏆 Hard rule P2: {better.bit_depth}-bit beats {worse.bit_depth}-bit")
                return hr(winner, 85.0, DecisionReason.BIT_DEPTH,
                          f"BIT_DEPTH: {better.bit_depth}-bit > {worse.bit_depth}-bit",
                          f"Hard rule: {better.bit_depth}-bit encoding provides better gradients")
        return None

    def _check_dv_quality_rule(
        self,
        v1: VideoAttributes,
        v2: VideoAttributes,
        axis_contribs: Dict,
        warnings: List[str]
    ) -> Optional[DecisionResult]:
        """P1.5: If both videos are DV, compare implementation quality."""
        if not self.dv_comparison:
            return None
        if v1.dynamic_range != DynamicRange.DOLBY_VISION or v2.dynamic_range != DynamicRange.DOLBY_VISION:
            return None
        if self.dv_comparison.get('confidence', 0) < 70:
            return None
        dv_winner = self.dv_comparison.get('winner')
        if dv_winner not in (_V1, _V2):
            return None
        v1_quality = self.dv_comparison.get('v1_quality', 50)
        v2_quality = self.dv_comparison.get('v2_quality', 50)
        quality_diff = abs(v1_quality - v2_quality)
        if quality_diff <= 20:
            return None
        self.logger.info(f"🏆 Hard rule P1.5: DV quality difference ({quality_diff:.1f} points)")
        dv_confidence = min(95.0, 70 + quality_diff * 0.5)
        return DecisionResult(
            winner=dv_winner,
            confidence=dv_confidence,
            # Every other hard rule sets analytical_confidence = confidence; leaving the
            # default here reported 0% analytical confidence (and, after the comparator
            # clamps it with min(), 0%) for a decision that was made with confidence.
            analytical_confidence=dv_confidence,
            reasons=[DecisionReason.HDR_FIDELITY],
            weighted_score_v1=v1_quality,
            weighted_score_v2=v2_quality,
            decision_stage='hard_rules',
            hard_rule_triggered=f"DV_QUALITY: {v1_quality:.0f}/100 vs {v2_quality:.0f}/100 ({self.dv_comparison['verdict']})",
            axis_contributions=axis_contribs,
            warnings=warnings,
            confidence_reason=f"Hard rule: DV quality difference of {quality_diff:.1f} points",
        )

    def _apply_codec_rules(
        self,
        v1: VideoAttributes,
        v2: VideoAttributes,
        reasons: List[DecisionReason],
        warnings: List[str],
        weighted_v1: float = 0.0,
        weighted_v2: float = 0.0,
        axis_contribs: Dict = None
    ) -> Optional[DecisionResult]:
        """Apply codec preference rules based on resolution and bitrate (the order of the files never matters)."""
        
        keys = (self._detect_resolution_key(v1), self._detect_resolution_key(v2))
        
        # P5: At ≤720p, x264 > x265 (unless x265 has sufficient bitrate). Only when BOTH files are that size: the rule
        # used to look at the first file alone, so renaming a file could turn it on or off.
        if keys == ('720p', '720p'):
            rules = CODEC_RESOLUTION_RULES['720p']
            result = self._check_720p_codec_rule(v1, v2, rules, reasons, warnings,
                                                  weighted_v1, weighted_v2, axis_contribs)
            if result:
                return result
        
        # Check for bitrate starvation, each file against the minimum of its own resolution
        for label, v, key in [("Video 1", v1, keys[0]), ("Video 2", v2, keys[1])]:
            if key in ('1080p', '2160p') and key in CODEC_RESOLUTION_RULES:
                x265_min = CODEC_RESOLUTION_RULES[key]['x265_min_bitrate_kbps']
                if v.codec == 'x265' and 0 < v.bitrate_kbps < x265_min * 0.85:
                    warnings.append(f"{label} x265 bitrate ({v.bitrate_kbps}) below recommended ({x265_min})")
        
        return None

    @staticmethod
    def _detect_resolution_key(v: VideoAttributes) -> Optional[str]:
        """Map video attributes to a resolution key for codec rules."""
        if v.height <= 720 or v.resolution in ('720p', 'HD'):
            return '720p'
        if v.height <= 1080 or v.resolution in ('1080p', 'FHD'):
            return '1080p'
        if v.height > 1080 or v.resolution in HierarchicalDecisionEngine.UHD_RES_VALUES:
            return '2160p'
        return None

    def _check_720p_codec_rule(
        self, v1, v2, rules, reasons, warnings,
        weighted_v1, weighted_v2, axis_contribs
    ) -> Optional[DecisionResult]:
        """At 720p, x264 > x265 if x265 is bitrate-starved."""
        x265_min = rules['x265_min_bitrate_kbps']
        # Check both orderings: v1=x264/v2=x265 and v2=x264/v1=x265
        for winner, x264_v, x265_v in [(_V1, v1, v2), (_V2, v2, v1)]:
            if x264_v.codec == 'x264' and x265_v.codec == 'x265':
                if 0 < x265_v.bitrate_kbps < x265_min:
                    self.logger.info(f"🏆 Hard rule P5: x264 beats x265 at 720p (x265 bitrate {x265_v.bitrate_kbps} < {x265_min})")
                    reasons.append(DecisionReason.BITRATE_STARVATION)
                    s1 = max(1.0, weighted_v1)
                    s2 = max(1.0, weighted_v2)
                    return DecisionResult(
                        winner=winner, confidence=80.0, analytical_confidence=80.0,
                        policy_preference=None, policy_reason='',
                        reasons=[DecisionReason.CODEC_PREFERENCE, DecisionReason.BITRATE_STARVATION],
                        weighted_score_v1=s1, weighted_score_v2=s2,
                        decision_stage='hard_rules',
                        hard_rule_triggered=f"CODEC: x264 > x265@{x265_v.bitrate_kbps}kbps (min {x265_min})",
                        axis_contributions=axis_contribs, warnings=warnings,
                        confidence_reason=f"x265 bitrate starved at {x265_v.bitrate_kbps}kbps (needs {x265_min}+)",
                    )
        return None
    
    def _calculate_weighted_scores(
        self,
        axis_scores: Dict[str, Tuple[float, float]],
        v1: VideoAttributes,
        v2: VideoAttributes,
    ) -> Tuple[float, float, Dict]:
        """
        Calculate weighted axis scores.
        
        Returns:
            (weighted_v1, weighted_v2, axis_contributions)
        """
        weighted_v1 = 0.0
        weighted_v2 = 0.0
        total_weight = 0.0
        axis_contribs = {}
        
        # Check if both videos are HDR (affects HDR axis weight)
        both_hdr = (v1.dynamic_range in (DynamicRange.DOLBY_VISION, DynamicRange.HDR10_PLUS, DynamicRange.HDR10) and
                    v2.dynamic_range in (DynamicRange.DOLBY_VISION, DynamicRange.HDR10_PLUS, DynamicRange.HDR10))
        
        for axis_name, (score_v1, score_v2) in axis_scores.items():
            # Skip ignored axes
            if axis_name in IGNORED_AXES:
                axis_contribs[axis_name] = {
                    'v1_score': score_v1,
                    'v2_score': score_v2,
                    'weight': 0.0,
                    'status': 'ignored',
                }
                continue
            
            # Get weight (or use small default for unknown axes)
            base_weight = AXIS_WEIGHTS.get(axis_name, 0.05)
            
            # Adjust HDR axis weight if not comparing HDR vs HDR
            if axis_name == 'hdr_fidelity' and not both_hdr:
                base_weight *= 0.5  # Reduce weight
            
            weighted_v1 += score_v1 * base_weight
            weighted_v2 += score_v2 * base_weight
            total_weight += base_weight
            
            axis_contribs[axis_name] = {
                'v1_score': score_v1,
                'v2_score': score_v2,
                'weight': base_weight,
                'contribution_v1': score_v1 * base_weight,
                'contribution_v2': score_v2 * base_weight,
                'status': 'active',
            }
        
        # Normalize
        if total_weight > 0:
            weighted_v1 /= total_weight
            weighted_v2 /= total_weight
        
        return weighted_v1, weighted_v2, axis_contribs
    
    def _make_tie_break_result(
        self,
        winner: str,
        reason: DecisionReason,
        policy_reason: str,
        hard_rule: str,
        confidence_reason: str,
        base_reasons: List,
        weighted_v1: float,
        weighted_v2: float,
        axis_contribs: Dict,
        warnings: List[str],
    ) -> DecisionResult:
        """Create a tie-break DecisionResult."""
        reasons = list(base_reasons) + [reason]
        return DecisionResult(
            winner=winner,
            confidence=0.0,
            analytical_confidence=0.0,
            policy_preference=winner,
            policy_reason=policy_reason,
            reasons=reasons,
            weighted_score_v1=weighted_v1,
            weighted_score_v2=weighted_v2,
            decision_stage='tie_break',
            hard_rule_triggered=hard_rule,
            axis_contributions=axis_contribs,
            warnings=warnings,
            confidence_reason=confidence_reason,
        )

    def _check_bitrate_tiebreak(self, v1, v2, tb_args):
        """Tie-break: prefer higher bitrate when all else is equal."""
        if v1.bitrate_kbps <= 0 or v2.bitrate_kbps <= 0:
            return None
        for winner, w_br, l_br in [(_V1, v1.bitrate_kbps, v2.bitrate_kbps),
                                    (_V2, v2.bitrate_kbps, v1.bitrate_kbps)]:
            if w_br > l_br * 1.1:
                return self._make_tie_break_result(
                    winner, DecisionReason.TIE_BREAK,
                    f'Higher bitrate preferred ({w_br}kbps vs {l_br}kbps)',
                    f'BITRATE: {w_br} > {l_br}',
                    f"Higher bitrate: {w_br}kbps vs {l_br}kbps", **tb_args)
        return None

    def _apply_tie_breaks(
        self,
        v1: VideoAttributes,
        v2: VideoAttributes,
        weighted_v1: float,
        weighted_v2: float,
        axis_contribs: Dict,
        warnings: List[str],
        skip_families: Optional[set] = None,
    ) -> DecisionResult:
        """Apply tie-break rules when weighted scores are too close."""
        skip_families = skip_families or set()
        
        base_reasons = [DecisionReason.TIE_BREAK]
        tb_args = {'base_reasons': base_reasons, 'weighted_v1': weighted_v1, 'weighted_v2': weighted_v2,
                    'axis_contribs': axis_contribs, 'warnings': warnings}
        
        # Order matters: properties of the video STREAM (bit depth, then bitrate) break
        # a measured tie before packaging preferences (hybrid mux, container), which say
        # nothing about picture quality. Every tie-break carries confidence 0 and is
        # reported as a policy preference, not a quality win.
        # Dynamic-range hierarchy (Dolby Vision > HDR10+ > HDR10 > HLG > SDR) as the FIRST
        # tie-break. It is reached only when the measured pixels are tied: the hard-rule
        # version of this hierarchy is demoted whenever the pixels do not support it (and
        # whenever they contradict it), so a format label can never outrank the picture.
        # The caller is responsible for passing the EFFECTIVE format: a file that claims
        # Dolby Vision but contains no RPU arrives here as the HDR10 it really is.
        dr1, dr2 = v1.dynamic_range, v2.dynamic_range
        dr_comparable = (DynamicRange.UNKNOWN not in (dr1, dr2) and dr1 != dr2
                         and 'DYNAMIC_RANGE' not in skip_families)
        dr_hi, dr_lo = (dr1, dr2) if dr1.value < dr2.value else (dr2, dr1)
        stream_rules = [
            (dr_comparable and dr1.value < dr2.value,
             dr_comparable and dr2.value < dr1.value,
             DecisionReason.DYNAMIC_RANGE,
             f'{dr_hi.name.replace("_", " ").title()} preferred over {dr_lo.name.replace("_", " ").title()} '
             '(pixel evidence is tied, so the dynamic-range hierarchy decides)',
             f'DYNAMIC_RANGE: {dr_hi.name} > {dr_lo.name}',
             "Pixels tie - dynamic-range hierarchy applied as a tie-break"),
            (v1.bit_depth == 10 and v2.bit_depth == 8,
             v2.bit_depth == 10 and v1.bit_depth == 8,
             DecisionReason.BIT_DEPTH,
             '10-bit encoding preferred (smoother gradients, less banding)',
             'BIT_DEPTH: 10-bit > 8-bit',
             "No quality difference detected - encoding preference applied"),
        ]
        packaging_rules = [
            (v1.is_hybrid and not v2.is_hybrid,
             v2.is_hybrid and not v1.is_hybrid,
             DecisionReason.HYBRID_MUX,
             'HYBRID format preferred (combines multiple sources for better compatibility)',
             'HYBRID > SINGLE_SOURCE',
             "No quality difference detected - compatibility preference applied"),
            (v1.container == 'mkv' and v2.container == 'mp4',
             v2.container == 'mkv' and v1.container == 'mp4',
             DecisionReason.CONTAINER,
             'MKV container preferred (better codec support and features)',
             'CONTAINER: MKV > MP4',
             "No quality difference detected - container preference applied"),
        ]

        def _first_match(rules):
            for v1_wins, v2_wins, reason, desc, rule_str, explanation in rules:
                if v1_wins:
                    return self._make_tie_break_result(
                        _V1, reason, desc, rule_str, explanation, **tb_args)
                if v2_wins:
                    return self._make_tie_break_result(
                        _V2, reason, desc, rule_str, explanation, **tb_args)
            return None

        result = (_first_match(stream_rules)
                  or self._check_bitrate_tiebreak(v1, v2, tb_args)
                  or _first_match(packaging_rules))
        if result:
            return result
        
        # True tie - cannot decide
        self.logger.info("⚖️ True tie - videos are effectively equal")
        return DecisionResult(
            winner=_TIE,
            confidence=0.0,
            analytical_confidence=0.0,
            policy_preference=None,
            policy_reason='',
            reasons=base_reasons,
            weighted_score_v1=weighted_v1,
            weighted_score_v2=weighted_v2,
            decision_stage='tie_break',
            hard_rule_triggered=None,
            axis_contributions=axis_contribs,
            warnings=warnings,
            confidence_reason="Videos are effectively equal - no differentiating factors",
        )


# =============================================================================
# CONVENIENCE FUNCTION
# =============================================================================

def make_decision(
    metadata1: Any,
    metadata2: Any,
    axis_scores: Dict[str, Tuple[float, float]],
    dv_comparison: Optional[Dict[str, Any]] = None,
    logger: Optional[logging.Logger] = None,
    skip_hard_rule_families: Optional[List[str]] = None,
    skip_tie_break_families: Optional[List[str]] = None,
) -> DecisionResult:
    """
    Convenience function to make a decision between two videos.
    
    Args:
        metadata1: VideoMetadata or dict for video 1
        metadata2: VideoMetadata or dict for video 2
        axis_scores: Dict of axis_name -> (v1_score, v2_score)
        dv_comparison: Optional DV comparison results from DolbyVisionAnalyzer
        logger: Optional logger
        
    Returns:
        DecisionResult
    """
    v1_attrs = VideoAttributes.from_metadata(metadata1)
    v2_attrs = VideoAttributes.from_metadata(metadata2)
    
    engine = HierarchicalDecisionEngine(logger=logger)
    
    # Pass DV comparison to decision engine
    if dv_comparison:
        engine.dv_comparison = dv_comparison
    
    skip = {str(r).upper() for r in (skip_hard_rule_families or [])}
    skip_tb = {str(r).upper() for r in (skip_tie_break_families or [])}
    return engine.decide(v1_attrs, v2_attrs, axis_scores, skip_hard_rule_families=skip,
                         skip_tie_break_families=skip_tb)


# =============================================================================
# TEST / DEMO
# =============================================================================

if __name__ == '__main__':
    # Test case from rules.json
    logging.basicConfig(level=logging.INFO)
    
    metadata_a = {
        'filename': 'Movie.2024.Hybrid.2160p.WEB-DL.DV.x265.mkv',
        'resolution_label': '2160p',
        'width': 3840,
        'height': 2160,
        'codec_family': 'H.265/HEVC',
        'bitrate_kbps': 24628,
        'bit_depth': 10,
        'hdr_format': 'Dolby Vision',
    }
    
    metadata_b = {
        'filename': 'Movie.2024.2160p.WEB-DL.DV.x265.mkv',
        'resolution_label': '2160p',
        'width': 3840,
        'height': 2160,
        'codec_family': 'H.265/HEVC',
        'bitrate_kbps': 20169,
        'bit_depth': 10,
        'hdr_format': 'Dolby Vision',
    }
    
    axis_scores = {
        'information_preservation': (79.1, 71.2),
        'noise_handling': (41.9, 38.6),
        'motion_integrity': (28.5, 20.3),
        'hdr_fidelity': (40.9, 40.0),
        'compression_damage': (84.7, 84.8),
    }
    
    result = make_decision(metadata_a, metadata_b, axis_scores)
    
    print("\n" + "="*60)
    print("DECISION RESULT")
    print("="*60)
    print(f"Winner: {result.winner}")
    print(f"Confidence: {result.confidence:.1f}%")
    print(f"Reasons: {[r.value for r in result.reasons]}")
    print(f"Stage: {result.decision_stage}")
    if result.hard_rule_triggered:
        print(f"Hard Rule: {result.hard_rule_triggered}")
    print(f"Weighted Scores: V1={result.weighted_score_v1:.1f}, V2={result.weighted_score_v2:.1f}")
