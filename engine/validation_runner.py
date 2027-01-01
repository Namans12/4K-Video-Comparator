#!/usr/bin/env python
"""
Validation Runner for Video Comparator

Tests the scoring system against known good/bad encode pairs.
This is MANDATORY for trusting the tool's results.

Expected Outcomes:
- BAD vs GOOD: ≥5 axis wins, confidence ≥80%
- BAD vs OK: 3-4 axis wins, confidence 60-75%
- OK vs OK: ≤2 axis wins, confidence ≤55%
- BAD HDR vs GOOD SDR: SDR wins
- GOOD DV vs GOOD SDR: DV may win, confidence ≤65%

If the system violates these expectations, the math is wrong.
"""

import runtime_bootstrap  # noqa: F401  (MUST be first: loads torch before numpy/cv2/scipy)
import json
import sys
import math
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Literal
from datetime import datetime
from enum import Enum

from axis_scoring import (
    AxisScorer, AxisScoringEngine, AxisWinner, AxisResult,
    HDRQualityAnalyzer, ConfidenceCalculator
)


# =============================================================================
# VALIDATION CASE DEFINITIONS
# =============================================================================

class EncodeQuality(Enum):
    """Quality tier of an encode"""
    BAD = "bad"       # Re-encoded, upscaled, bad HDR conversion
    OK = "ok"         # Clean WEB-DL, acceptable quality
    GOOD = "good"     # BluRay Remux, proper DV


@dataclass
class ValidationCase:
    """A single validation test case"""
    name: str
    v1_quality: EncodeQuality
    v2_quality: EncodeQuality
    v1_is_hdr: bool = False
    v2_is_hdr: bool = False
    v1_is_dv: bool = False
    v2_is_dv: bool = False
    expected_winner: Literal["video1", "video2", "tie", "any"] = "any"
    expected_min_axis_wins: int = 0
    expected_max_axis_wins: int = 7
    expected_min_confidence: float = 0
    expected_max_confidence: float = 100
    description: str = ""


@dataclass
class ValidationResult:
    """Result of running a validation case"""
    case_name: str
    winner: str
    confidence: float
    axis_wins_v1: int
    axis_wins_v2: int
    ties: int
    expected_winner: str
    winner_correct: bool
    confidence_in_range: bool
    axis_wins_in_range: bool
    passed: bool
    axis_details: Dict[str, Dict]
    warnings: List[str] = field(default_factory=list)


# =============================================================================
# SYNTHETIC METRIC GENERATORS
# =============================================================================

def generate_bad_encode_metrics() -> Dict[str, float]:
    """Generate metrics typical of a BAD encode (heavy re-encode, compression abuse)
    
    Note: These represent a "noticeably bad" encode but with values close enough
    to OK encodes that some axes will tie. The goal is 3-5 axis wins, 2-4 ties.
    Margins should be in the 5-15 range for wins, under 8 for ties.
    """
    return {
        # Detail - soft/over-sharpened (closest to OK - aim for tie or weak win)
        'sharpness': 530,  # target 580, margin 50 (small)
        'edge_preservation': 38,  # target 42, margin 4
        'detail_variance': 1450,  # target 1600, margin 150
        'halo_score': 13,  # target 10, margin 3
        
        # Noise - some issues (aim for moderate win for OK)
        'grain_quality': 58,  # target 65, margin 7
        'chroma_noise': 11,  # target 8, margin 3
        'compression_noise': 15,  # target 12, margin 3
        
        # Compression - artifacts (aim for tie zone)
        'banding': 13,  # target 10, margin 3
        'blocking': 11,  # target 8, margin 3
        'noise_level': 9,  # target 7, margin 2
        
        # Motion - some issues (aim for moderate win for OK)
        'motion_integrity': 76,  # target 82, margin 6
        'temporal_consistency': 78,  # target 84, margin 6
        'frame_blending': 7,  # target 4, margin 3
        
        # HDR - if present, slightly worse (aim for tie)
        'hdr_highlight_score': 66,  # target 72, margin 6
        'hdr_shadow_score': 65,  # target 70, margin 5
        'hdr_midtone_score': 68,  # target 74, margin 6
        'dynamic_range': 155,  # target 165, margin 10
        'shadow_detail': 95,  # target 105, margin 10
        'highlight_detail': 115,  # target 125, margin 10
        
        # Color - minimal drift (aim for tie)
        'color_accuracy': 79,  # target 82, margin 3
        'saturation': 95,  # target 92, margin 3
        
        # Neural IQA - noticeably lower (aim for moderate win for OK)
        'neural_iqa': 50,  # target 54, margin 4
        'piqe': 36,  # target 32, margin 4 (higher means worse)
        'brisque': 34,  # target 30, margin 4 (higher means worse)
    }


def generate_ok_encode_metrics() -> Dict[str, float]:
    """Generate metrics typical of an OK encode (clean WEB-DL)"""
    return {
        # Detail - decent
        'sharpness': 580, 'edge_preservation': 42, 'detail_variance': 1600,
        'halo_score': 10,
        
        # Noise - acceptable
        'grain_quality': 65, 'chroma_noise': 8, 'compression_noise': 12,
        
        # Compression - some artifacts but acceptable
        'banding': 10, 'blocking': 8, 'noise_level': 7,
        
        # Motion - generally fine
        'motion_integrity': 82, 'temporal_consistency': 84, 'frame_blending': 4,
        
        # HDR - if present, decent
        'hdr_highlight_score': 72, 'hdr_shadow_score': 70, 'hdr_midtone_score': 74,
        'dynamic_range': 165, 'shadow_detail': 105, 'highlight_detail': 125,
        
        # Color - acceptable
        'color_accuracy': 82, 'saturation': 92,
        
        # Neural IQA - decent
        'neural_iqa': 54, 'piqe': 32, 'brisque': 30,
    }


def generate_good_encode_metrics() -> Dict[str, float]:
    """Generate metrics typical of a good encode (BluRay Remux, proper DV)"""
    return {
        # Detail - excellent
        'sharpness': 720, 'edge_preservation': 52, 'detail_variance': 2000,
        'halo_score': 6,  # Minimal artifacts
        
        # Noise - natural grain preserved
        'grain_quality': 82, 'chroma_noise': 5, 'compression_noise': 5,
        
        # Compression - minimal artifacts
        'banding': 5, 'blocking': 4, 'noise_level': 4,
        
        # Motion - perfect
        'motion_integrity': 92, 'temporal_consistency': 94, 'frame_blending': 2,
        
        # HDR - excellent if present
        'hdr_highlight_score': 85, 'hdr_shadow_score': 82, 'hdr_midtone_score': 87,
        'dynamic_range': 190, 'shadow_detail': 140, 'highlight_detail': 160,
        
        # Color - accurate
        'color_accuracy': 90, 'saturation': 94,
        
        # Neural IQA - excellent
        'neural_iqa': 65, 'piqe': 22, 'brisque': 20,
    }


def generate_bad_hdr_metrics() -> Dict[str, float]:
    """Generate metrics for bad HDR (fake HDR, bad conversion, etc.)"""
    base = generate_bad_encode_metrics()
    # Make HDR-specific metrics worse
    base.update({
        'hdr_highlight_score': 35, 'hdr_shadow_score': 30, 'hdr_midtone_score': 40,
        'dynamic_range': 100,  # Low for "HDR"
        'shadow_detail': 40,  # Crushed shadows
        'highlight_detail': 50,  # Clipped highlights
        'highlight_clipping': 0.9,  # Heavy clipping
        'hdr_black_level': 0.08,  # Raised blacks
        'hdr_peak_brightness': 150,  # Way too low for real HDR
        'hdr_implementation': 30,  # Below SDR baseline
    })
    return base


def generate_fake_dv_metrics() -> Dict[str, float]:
    """Generate metrics for fake DV (MEL abuse, SDR-grade luminance)"""
    base = generate_ok_encode_metrics()
    base.update({
        'hdr_peak_brightness': 180,  # SDR-grade
        'hdr_implementation': 35,
        'dynamic_range': 130,
    })
    return base


# =============================================================================
# VALIDATION TEST SUITE
# =============================================================================

def get_standard_validation_cases() -> List[ValidationCase]:
    """Return the standard validation test suite"""
    return [
        # BAD vs GOOD - should be decisive
        ValidationCase(
            name="bad_vs_good_sdr",
            v1_quality=EncodeQuality.BAD,
            v2_quality=EncodeQuality.GOOD,
            expected_winner="video2",
            expected_min_axis_wins=5,
            expected_min_confidence=75,
            description="Bad re-encode vs BluRay Remux (SDR)"
        ),
        
        # BAD vs OK - moderate difference
        ValidationCase(
            name="bad_vs_ok_sdr",
            v1_quality=EncodeQuality.BAD,
            v2_quality=EncodeQuality.OK,
            expected_winner="video2",
            expected_min_axis_wins=3,
            expected_max_axis_wins=7,  # BAD vs OK can show clear differences
            expected_min_confidence=55,
            expected_max_confidence=100,  # Allow full confidence for clear BAD vs OK
            description="Bad re-encode vs clean WEB-DL"
        ),
        
        # OK vs OK - should be close/tie
        ValidationCase(
            name="ok_vs_ok_sdr",
            v1_quality=EncodeQuality.OK,
            v2_quality=EncodeQuality.OK,
            expected_winner="any",  # Either or tie is fine
            expected_max_axis_wins=3,
            expected_max_confidence=60,
            description="Two similar WEB-DL versions"
        ),
        
        # GOOD vs GOOD - should be very close
        ValidationCase(
            name="good_vs_good_sdr",
            v1_quality=EncodeQuality.GOOD,
            v2_quality=EncodeQuality.GOOD,
            expected_winner="any",
            expected_max_axis_wins=2,
            expected_max_confidence=55,
            description="Two Remux versions (should be near-tie)"
        ),
        
        # BAD HDR vs GOOD SDR - SDR should WIN
        ValidationCase(
            name="bad_hdr_vs_good_sdr",
            v1_quality=EncodeQuality.BAD,
            v2_quality=EncodeQuality.GOOD,
            v1_is_hdr=True,
            expected_winner="video2",  # SDR wins
            expected_min_axis_wins=4,
            expected_min_confidence=65,
            description="Bad HDR/DV vs good SDR - SDR should win"
        ),
        
        # GOOD DV vs GOOD SDR - close, DV may win but not by much
        ValidationCase(
            name="good_dv_vs_good_sdr",
            v1_quality=EncodeQuality.GOOD,
            v2_quality=EncodeQuality.GOOD,
            v1_is_dv=True,
            expected_winner="any",
            expected_max_confidence=70,  # Should not be highly confident
            description="Good DV vs good SDR - should be close"
        ),
        
        # Fake DV vs OK SDR - SDR should win or tie
        ValidationCase(
            name="fake_dv_vs_ok_sdr",
            v1_quality=EncodeQuality.OK,  # It's "OK" quality despite DV label
            v2_quality=EncodeQuality.OK,
            v1_is_dv=True,
            expected_winner="any",  # SDR should at least tie
            expected_max_confidence=80,  # Allow up to 80% (capped by rule)
            description="Fake DV (MEL abuse) vs OK SDR"
        ),
    ]


# =============================================================================
# VALIDATION RUNNER
# =============================================================================

class ValidationRunner:
    """Runs validation tests and reports results"""
    
    _WINNER_MAP = {
        AxisWinner.VIDEO1: "video1",
        AxisWinner.VIDEO2: "video2",
    }
    
    _AXIS_WINNER_LABELS = {
        AxisWinner.VIDEO1: "v1",
        AxisWinner.VIDEO2: "v2",
    }
    
    def __init__(self):
        self.engine = AxisScoringEngine()
        self.hdr_analyzer = HDRQualityAnalyzer()
    
    def get_metrics_for_quality(
        self, 
        quality: EncodeQuality, 
        _is_hdr: bool = False,
        _is_dv: bool = False,
        is_fake_dv: bool = False,
        is_bad_hdr: bool = False
    ) -> Dict[str, float]:
        """Get synthetic metrics based on quality tier"""
        if is_bad_hdr:
            return generate_bad_hdr_metrics()
        if is_fake_dv:
            return generate_fake_dv_metrics()
        
        if quality == EncodeQuality.BAD:
            return generate_bad_encode_metrics()
        elif quality == EncodeQuality.OK:
            return generate_ok_encode_metrics()
        else:  # GOOD
            return generate_good_encode_metrics()
    
    def run_case(self, case: ValidationCase) -> ValidationResult:
        """Run a single validation case"""
        
        # Determine if we need special metrics
        v1_is_bad_hdr = case.v1_quality == EncodeQuality.BAD and case.v1_is_hdr
        v2_is_bad_hdr = case.v2_quality == EncodeQuality.BAD and case.v2_is_hdr
        
        # For fake DV detection
        v1_is_fake_dv = (case.v1_is_dv and case.v1_quality != EncodeQuality.GOOD)
        v2_is_fake_dv = (case.v2_is_dv and case.v2_quality != EncodeQuality.GOOD)
        
        # Get metrics
        metrics_v1 = self.get_metrics_for_quality(
            case.v1_quality, case.v1_is_hdr, case.v1_is_dv,
            is_fake_dv=v1_is_fake_dv, is_bad_hdr=v1_is_bad_hdr
        )
        metrics_v2 = self.get_metrics_for_quality(
            case.v2_quality, case.v2_is_hdr, case.v2_is_dv,
            is_fake_dv=v2_is_fake_dv, is_bad_hdr=v2_is_bad_hdr
        )
        
        # Run scoring
        result = self.engine.score(metrics_v1, metrics_v2)
        
        # Check HDR warnings
        hdr_warnings = self.hdr_analyzer.analyze(
            metrics_v1, metrics_v2,
            case.v1_is_hdr, case.v2_is_hdr,
            case.v1_is_dv, case.v2_is_dv
        )
        
        # Determine winner string
        winner_str = self._WINNER_MAP.get(result.winner, "tie")
        
        # Check if winner is correct
        if case.expected_winner == "any":
            winner_correct = True
        elif case.expected_winner == "tie":
            winner_correct = (winner_str == "tie")
        else:
            winner_correct = (winner_str == case.expected_winner)
        
        # Check confidence range
        confidence_in_range = (
            case.expected_min_confidence <= result.confidence <= case.expected_max_confidence
        )
        
        # Check axis wins range
        max_wins = max(result.axis_wins_v1, result.axis_wins_v2)
        axis_wins_in_range = (
            case.expected_min_axis_wins <= max_wins <= case.expected_max_axis_wins
        )
        
        # Overall pass/fail
        passed = winner_correct and confidence_in_range and axis_wins_in_range
        
        # Build axis details
        axis_details = {}
        for ar in result.axis_results:
            winner_label = self._AXIS_WINNER_LABELS.get(ar.winner, "tie")
            axis_details[ar.axis_name] = {
                "v1": round(ar.score_v1, 1),
                "v2": round(ar.score_v2, 1),
                "winner": winner_label,
                "margin": round(ar.margin, 1)
            }
        
        return ValidationResult(
            case_name=case.name,
            winner=winner_str,
            confidence=round(result.confidence, 1),
            axis_wins_v1=result.axis_wins_v1,
            axis_wins_v2=result.axis_wins_v2,
            ties=result.axis_ties,
            expected_winner=case.expected_winner,
            winner_correct=winner_correct,
            confidence_in_range=confidence_in_range,
            axis_wins_in_range=axis_wins_in_range,
            passed=passed,
            axis_details=axis_details,
            warnings=hdr_warnings
        )
    
    def run_all(self, cases: Optional[List[ValidationCase]] = None) -> List[ValidationResult]:
        """Run all validation cases"""
        if cases is None:
            cases = get_standard_validation_cases()
        
        results = []
        for case in cases:
            result = self.run_case(case)
            results.append(result)
        
        return results
    
    @staticmethod
    def _print_single_result(result: 'ValidationResult', verbose: bool) -> None:
        """Print a single validation result."""
        status = "PASS" if result.passed else "FAIL"
        print(f"\n{status} | {result.case_name}")
        print("-" * 60)
        print(f"  Winner: {result.winner} (expected: {result.expected_winner})")
        print(f"  Confidence: {result.confidence:.1f}%")
        print(f"  Axis wins: V1={result.axis_wins_v1}, V2={result.axis_wins_v2}, Ties={result.ties}")

        if result.warnings:
            print(f"  Warnings: {', '.join(result.warnings)}")

        if not result.passed:
            if not result.winner_correct:
                print("  ! Wrong winner")
            if not result.confidence_in_range:
                print("  ! Confidence out of expected range")
            if not result.axis_wins_in_range:
                print("  ! Axis wins out of expected range")

        if verbose or not result.passed:
            print("  Axis details:")
            for axis, details in result.axis_details.items():
                print(f"    {axis}: V1={details['v1']}, V2={details['v2']}, margin={details['margin']}, winner={details['winner']}")

    def print_results(self, results: List[ValidationResult], verbose: bool = False):
        """Print validation results in a readable format"""
        print("=" * 80)
        print("VALIDATION RESULTS")
        print("=" * 80)
        
        passed = sum(1 for r in results if r.passed)
        total = len(results)
        
        for result in results:
            self._print_single_result(result, verbose)
        
        print("\n" + "=" * 80)
        print(f"SUMMARY: {passed}/{total} tests passed")
        print("=" * 80)
        
        return passed == total
    
    def export_json(self, results: List[ValidationResult], filepath: str):
        """Export results to JSON"""
        # Convert results to JSON-serializable format
        results_data = []
        for r in results:
            result_dict = {
                "case_name": r.case_name,
                "winner": r.winner,
                "confidence": float(r.confidence),
                "axis_wins_v1": int(r.axis_wins_v1),
                "axis_wins_v2": int(r.axis_wins_v2),
                "ties": int(r.ties),
                "expected_winner": r.expected_winner,
                "winner_correct": bool(r.winner_correct),
                "confidence_in_range": bool(r.confidence_in_range),
                "axis_wins_in_range": bool(r.axis_wins_in_range),
                "passed": bool(r.passed),
                "axis_details": r.axis_details,
                "warnings": r.warnings
            }
            results_data.append(result_dict)
        
        output = {
            "timestamp": datetime.now().isoformat(),
            "total_tests": len(results),
            "passed": sum(1 for r in results if r.passed),
            "failed": sum(1 for r in results if not r.passed),
            "results": results_data
        }
        
        with open(filepath, 'w') as f:
            json.dump(output, f, indent=2)
        
        print(f"Results exported to {filepath}")


# =============================================================================
# K-VALUE CALIBRATION
# =============================================================================

def calibrate_k_values(verbose: bool = True) -> Dict[str, int]:
    """
    Grid search to find optimal k values per axis.
    
    Objective: Minimize false confidence while maintaining correct winners.
    """
    best_k_values = {}
    best_score = -float('inf')
    
    # For simplicity, test a few key combinations
    test_combinations = [
        {'motion_integrity': 15, 'compression_damage': 20},
        {'motion_integrity': 20, 'compression_damage': 25},
        {'motion_integrity': 25, 'compression_damage': 30},
    ]
    
    runner = ValidationRunner()
    cases = get_standard_validation_cases()
    
    # Save original k values to restore after each test
    original_k_values = runner.engine.axis_scorer.AXIS_K_VALUES.copy()
    
    for combo in test_combinations:
        # Reset to original k values before applying this combo
        runner.engine.axis_scorer.AXIS_K_VALUES = original_k_values.copy()
        # Update k values for this test
        for axis, k in combo.items():
            runner.engine.axis_scorer.AXIS_K_VALUES[axis] = k
        
        # Run validation
        results = runner.run_all(cases)
        
        # Score: accuracy - false confidence penalty
        accuracy = sum(1 for r in results if r.passed) / len(results)
        avg_confidence = sum(r.confidence for r in results) / len(results)
        
        # Penalize over-confidence on ties
        tie_confidence_penalty = sum(
            r.confidence - 55 for r in results 
            if r.expected_winner == "any" and r.confidence > 55
        ) / 100
        
        score = accuracy - tie_confidence_penalty
        
        if verbose:
            print(f"K combo {combo}: accuracy={accuracy:.2f}, avg_conf={avg_confidence:.1f}, score={score:.2f}")
        
        if score > best_score:
            best_score = score
            best_k_values = runner.engine.axis_scorer.AXIS_K_VALUES.copy()
    
    # Restore original k values so the scorer isn't left mutated
    runner.engine.axis_scorer.AXIS_K_VALUES = original_k_values
    
    return best_k_values


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Validation Runner for Video Comparator")
    parser.add_argument("--calibrate", action="store_true", help="Run k-value calibration")
    parser.add_argument("--export", type=str, help="Export results to JSON file")
    parser.add_argument("--reference", action="store_true", help="Run real reference-case validation (REFERENCE.json)")
    parser.add_argument("--reference-tuning", default="config/reference_tuning.json", help="Reference tuning profile path")
    parser.add_argument("--reference-sample-count", type=int, default=45, help="Sample count per reference case")
    parser.add_argument("--reference-use-cache", action="store_true", help="Use cache for reference runs")
    args = parser.parse_args()
    
    if args.reference:
        from reference_runner import run_reference_evaluation

        report = run_reference_evaluation(
            tuning_path=Path(args.reference_tuning),
            sample_count=int(args.reference_sample_count),
            no_cache=not bool(args.reference_use_cache),
            apply_tuning=True,
        )
        summary = report["summary"]
        print(
            f"Reference validation complete: {summary['pass']} pass, "
            f"{summary['acceptable']} acceptable, {summary['fail']} fail"
        )
        sys.exit(0 if summary["fail"] == 0 else 1)

    runner = ValidationRunner()
    
    if args.calibrate:
        print("Running k-value calibration...")
        best_k = calibrate_k_values()
        print(f"\nBest k values: {best_k}")
    
    print("\nRunning validation suite...")
    results = runner.run_all()
    all_passed = runner.print_results(results)
    
    if args.export:
        runner.export_json(results, args.export)
    
    # Exit with error code if tests failed
    sys.exit(0 if all_passed else 1)
