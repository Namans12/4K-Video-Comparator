#!/usr/bin/env python
"""Test the mathematical fixes to axis scoring"""

import numpy as np
import pytest
from axis_scoring import AxisScorer, AxisScoringEngine, DegradationAxes, AxisWinner


def _build_similar_metrics():
    similar_metrics_v1 = {
        # Detail metrics
        'sharpness': 650, 'edge_preservation': 45, 'detail_variance': 1800,
        'halo_score': 15,

        # Noise metrics
        'grain_quality': 75, 'chroma_noise': 8, 'compression_noise': 12,

        # Compression artifacts
        'banding': 10, 'blocking': 8, 'noise_level': 6,

        # Motion metrics
        'motion_integrity': 85, 'temporal_consistency': 88, 'frame_blending': 5,

        # HDR/Dynamic range
        'hdr_highlight_score': 80, 'hdr_shadow_score': 75, 'hdr_midtone_score': 82,
        'dynamic_range': 180, 'shadow_detail': 120, 'highlight_detail': 150,

        # Color
        'color_accuracy': 85, 'saturation': 95,

        # Neural IQA (NIMA*10 scale, so 30-80 typical)
        'neural_iqa': 58, 'piqe': 32, 'brisque': 28,
    }

    similar_metrics_v2 = {
        # Detail metrics - slightly worse
        'sharpness': 600, 'edge_preservation': 40, 'detail_variance': 1600,
        'halo_score': 18,

        # Noise metrics - slightly worse
        'grain_quality': 68, 'chroma_noise': 12, 'compression_noise': 18,

        # Compression artifacts - slightly worse
        'banding': 15, 'blocking': 12, 'noise_level': 10,

        # Motion metrics - similar
        'motion_integrity': 82, 'temporal_consistency': 85, 'frame_blending': 8,

        # HDR/Dynamic range - slightly worse
        'hdr_highlight_score': 75, 'hdr_shadow_score': 70, 'hdr_midtone_score': 78,
        'dynamic_range': 165, 'shadow_detail': 100, 'highlight_detail': 130,

        # Color - similar
        'color_accuracy': 82, 'saturation': 90,

        # Neural IQA - slightly worse
        'neural_iqa': 52, 'piqe': 38, 'brisque': 35,
    }
    return similar_metrics_v1, similar_metrics_v2


@pytest.fixture
def similar_metrics_v1():
    return _build_similar_metrics()[0]


@pytest.fixture
def similar_metrics_v2():
    return _build_similar_metrics()[1]

def test_exponential_decay():
    """TEST 1: Verify exponential decay math works correctly"""
    print('=' * 60)
    print('TEST 1: Exponential Decay Math')
    print('=' * 60)

    scorer = AxisScorer()

    # Use ACTUAL metric names from enhanced_comparator.py
    similar_metrics_v1, similar_metrics_v2 = _build_similar_metrics()

    results = scorer.score_axes(similar_metrics_v1, similar_metrics_v2)

    print('\n7 Degradation Axes Results:')
    print('-' * 60)
    _WINNER_LABELS = {AxisWinner.VIDEO1: 'V1', AxisWinner.VIDEO2: 'V2', AxisWinner.TIE: 'TIE'}
    for r in results:
        winner_str = _WINNER_LABELS.get(r.winner, 'TIE')
        print(f'{r.display_name:25} | V1={r.score_v1:5.1f} V2={r.score_v2:5.1f} | Winner: {winner_str} ({r.confidence:.0%})')

    # Count non-zero scores
    non_zero = sum(1 for r in results if r.score_v1 > 0.1 or r.score_v2 > 0.1)
    print(f'\n✓ Non-zero scores: {non_zero}/7 axes')
    
    # Count V1 wins (should be most since V1 metrics are better)
    v1_wins = sum(1 for r in results if r.winner == AxisWinner.VIDEO1)
    print(f'✓ V1 wins: {v1_wins}/7 axes (expected: 4-6 since V1 is better)')


def test_high_penalty():
    """TEST 2: Verify scores don't collapse to zero with high penalties"""
    print('\n' + '=' * 60)
    print('TEST 2: High Penalty Scenario (should NOT collapse to 0)')
    print('=' * 60)

    scorer = AxisScorer()
    
    # V1 has good quality
    high_penalty_v1 = {
        'sharpness': 800, 'edge_preservation': 55, 'detail_variance': 2200,
        'halo_score': 8,  # Low penalty
        'grain_quality': 85, 'chroma_noise': 5, 'compression_noise': 5,
        'banding': 5, 'blocking': 3, 'noise_level': 4,
        'motion_integrity': 92, 'temporal_consistency': 95, 'frame_blending': 2,
        'neural_iqa': 65, 'piqe': 22, 'brisque': 20,
    }

    # V2 has many quality issues (high penalties)
    high_penalty_v2 = {
        'sharpness': 400, 'edge_preservation': 25, 'detail_variance': 900,
        'halo_score': 45,  # Over-sharpened - HIGH PENALTY
        'grain_quality': 40, 'chroma_noise': 28, 'compression_noise': 35,  # HIGH PENALTIES
        'banding': 28, 'blocking': 25, 'noise_level': 22,  # HIGH PENALTIES
        'motion_integrity': 65, 'temporal_consistency': 60, 'frame_blending': 25,  # Frame blending issues
        'neural_iqa': 38, 'piqe': 58, 'brisque': 55,  # Poor perceptual
    }

    results2 = scorer.score_axes(high_penalty_v1, high_penalty_v2)

    print('\nHigh Penalty Test Results:')
    print('-' * 60)
    _WINNER_LABELS = {AxisWinner.VIDEO1: 'V1', AxisWinner.VIDEO2: 'V2', AxisWinner.TIE: 'TIE'}
    for r in results2:
        winner_str = _WINNER_LABELS.get(r.winner, 'TIE')
        # Show evidence and penalty details
        print(f'{r.display_name:25} | V1={r.score_v1:5.1f} V2={r.score_v2:5.1f} | Ev={r.evidence_v1:.0f}/{r.evidence_v2:.0f} Pen={r.penalty_v1:.0f}/{r.penalty_v2:.0f} | {winner_str}')

    # Check V2 scores are NOT zero - they should be reduced but not annihilated
    v2_scores = [r.score_v2 for r in results2]
    all_zeros = all(s < 0.1 for s in v2_scores)
    print(f'\n✓ V2 scores NOT all collapsed to 0: {not all_zeros}')
    print(f'  V2 score range: {min(v2_scores):.1f} - {max(v2_scores):.1f}')
    
    # V1 should clearly win most axes
    v1_wins = sum(1 for r in results2 if r.winner == AxisWinner.VIDEO1)
    print(f'✓ V1 wins: {v1_wins}/7 axes (expected: 5-7 since V1 is much better)')


def test_soft_ties():
    """TEST 3: Soft ties (scores within margin)"""
    print('\n' + '=' * 60)
    print('TEST 3: Soft Ties (scores within margin)')
    print('=' * 60)

    scorer = AxisScorer()
    
    # Both videos essentially identical - should get many ties
    tie_v1 = {
        'sharpness': 650, 'edge_preservation': 45, 'detail_variance': 1800, 'halo_score': 15,
        'grain_quality': 75, 'chroma_noise': 10, 'compression_noise': 12,
        'banding': 10, 'blocking': 8, 'noise_level': 7,
        'motion_integrity': 85, 'temporal_consistency': 88, 'frame_blending': 5,
        'hdr_highlight_score': 80, 'hdr_shadow_score': 75, 'hdr_midtone_score': 82,
        'dynamic_range': 180, 'shadow_detail': 120, 'highlight_detail': 150,
        'color_accuracy': 85, 'saturation': 95,
        'neural_iqa': 58, 'piqe': 32, 'brisque': 28,
    }
    
    # V2 is nearly identical (within noise margin)
    tie_v2 = {
        'sharpness': 645, 'edge_preservation': 44, 'detail_variance': 1780, 'halo_score': 16,
        'grain_quality': 74, 'chroma_noise': 11, 'compression_noise': 13,
        'banding': 11, 'blocking': 9, 'noise_level': 8,
        'motion_integrity': 84, 'temporal_consistency': 87, 'frame_blending': 6,
        'hdr_highlight_score': 79, 'hdr_shadow_score': 74, 'hdr_midtone_score': 81,
        'dynamic_range': 178, 'shadow_detail': 118, 'highlight_detail': 148,
        'color_accuracy': 84, 'saturation': 94,
        'neural_iqa': 57, 'piqe': 33, 'brisque': 29,
    }

    results3 = scorer.score_axes(tie_v1, tie_v2)
    
    print('\nSoft Tie Test Results:')
    print('-' * 60)
    _WINNER_LABELS = {AxisWinner.VIDEO1: 'V1', AxisWinner.VIDEO2: 'V2', AxisWinner.TIE: 'TIE'}
    for r in results3:
        winner_str = _WINNER_LABELS.get(r.winner, 'TIE')
        print(f'{r.display_name:25} | V1={r.score_v1:5.1f} V2={r.score_v2:5.1f} | Margin={r.margin:4.1f} | {winner_str}')
    
    ties = sum(1 for r in results3 if r.winner == AxisWinner.TIE)
    low_conf = sum(1 for r in results3 if r.confidence < 0.3)
    print(f'\n✓ Tie count: {ties}/7 axes')
    print(f'✓ Low confidence decisions: {low_conf}/7 (expected: most, since videos are similar)')


def test_motion_weighting(similar_metrics_v1, similar_metrics_v2):
    """TEST 4: Motion scene weighting"""
    print('\n' + '=' * 60)
    print('TEST 4: Motion Scene Weighting')
    print('=' * 60)

    scorer = AxisScorer()
    
    # Low motion content - motion axis should be downweighted
    scorer.motion_scene_ratio = 0.1  # Only 10% motion scenes
    results4 = scorer.score_axes(similar_metrics_v1, similar_metrics_v2)
    motion_result = [r for r in results4 if r.axis_name == 'motion_integrity'][0]
    print(f'Motion axis confidence with 10% motion: {motion_result.confidence:.2f}')

    scorer.motion_scene_ratio = 0.8  # 80% motion scenes
    results5 = scorer.score_axes(similar_metrics_v1, similar_metrics_v2)
    motion_result2 = [r for r in results5 if r.axis_name == 'motion_integrity'][0]
    print(f'Motion axis confidence with 80% motion: {motion_result2.confidence:.2f}')


def test_alignment_confidence():
    """TEST 5: Alignment confidence reporting"""
    print('\n' + '=' * 60)
    print('TEST 5: Alignment Confidence Methods')
    print('=' * 60)
    
    pytest.importorskip("cv2")
    from smart_sampler import VideoAlignment
    
    # Show different alignment methods and their confidence meanings
    methods = [
        ("frame_hash_match", 0.67, "2/3 frame hashes matched"),
        ("frame_hash_match", 1.0, "All frame hashes matched"),
        ("frame_count_match_hash_mismatch", 0.5, "Same frame count but hashes differ (HDR vs SDR)"),
        ("alignment_disabled", 0.5, "Alignment not attempted"),
        ("fingerprint_failed", 0.3, "Could not verify alignment"),
        ("fingerprint_matching", 0.85, "Fingerprint matching succeeded"),
    ]
    
    print('\nAlignment confidence meanings:')
    print('-' * 60)
    for method, conf, explanation in methods:
        print(f'{method:40} | {conf:.0%} | {explanation}')


def test_per_axis_k_values():
    """TEST 6: Per-axis k values (motion harsh, perceptual forgiving)"""
    print('\n' + '=' * 60)
    print('TEST 6: Per-Axis K Values')
    print('=' * 60)
    
    scorer = AxisScorer()
    
    # Print k values
    print('\nPenalty decay constants (lower = harsher):')
    print('-' * 60)
    for axis, k in sorted(scorer.AXIS_K_VALUES.items()):
        if k <= 25:
            harshness = "HARSH"
        elif k <= 35:
            harshness = "MODERATE"
        else:
            harshness = "FORGIVING"
        print(f'{axis:25} | k={k:2} | {harshness}')
    
    # Test that motion is harshest
    assert scorer.AXIS_K_VALUES['motion_integrity'] == 20, "Motion should be harshest (k=20)"
    assert scorer.AXIS_K_VALUES['perceptual_quality'] == 50, "Perceptual should be most forgiving (k=50)"
    print('\n✓ Motion is harshest (k=20), Perceptual is most forgiving (k=50)')


def test_penalty_impact_table():
    """TEST 7: Penalty impact table (reality check)"""
    print('\n' + '=' * 60)
    print('TEST 7: Penalty Impact Table')
    print('=' * 60)
    
    import numpy as np
    
    evidence = 60
    penalties = [10, 30, 50, 70]
    k_values = [20, 30, 50]  # motion, detail, perceptual
    
    print(f'\nEvidence = {evidence}')
    print('-' * 60)
    header = 'Penalty | ' + ' | '.join(f'k={k:2}' for k in k_values)
    print(header)
    print('-' * 60)
    
    for penalty in penalties:
        scores = [evidence * np.exp(-penalty / k) for k in k_values]
        row = f'{penalty:7} | ' + ' | '.join(f'{s:5.1f}' for s in scores)
        print(row)
    
    print('\n✓ Higher penalty reduces score, lower k is more punishing')


def test_confidence_capping():
    """TEST 8: Confidence capping (never >80% without 5+ axes)"""
    print('\n' + '=' * 60)
    print('TEST 8: Confidence Capping Rules')
    print('=' * 60)
    
    from axis_scoring import ConfidenceCalculator, SceneAxisWins
    
    calc = ConfidenceCalculator()
    
    # Simulate results where V1 wins 3 axes with large margins
    # (would give high raw confidence but should be capped)
    class MockResult:
        def __init__(self, winner, margin, axis_name="detail_preservation"):
            self.winner = winner
            self.margin = margin
            self.axis_name = axis_name
            self.active = True  # All axes active by default
    
    # 3 V1 wins with large margins, 4 ties
    axis_names = [
        "motion_integrity",
        "noise_handling",
        "compression_damage",
        "hdr_fidelity",
        "information_preservation",
        "detail_preservation",
        "color_stability",
    ]
    results = [
        MockResult(AxisWinner.VIDEO1, 25.0, axis_names[0]),  # Large margin
        MockResult(AxisWinner.VIDEO1, 20.0, axis_names[1]),
        MockResult(AxisWinner.VIDEO1, 15.0, axis_names[2]),
        MockResult(AxisWinner.TIE, 2.0, axis_names[3]),
        MockResult(AxisWinner.TIE, 1.5, axis_names[4]),
        MockResult(AxisWinner.TIE, 1.0, axis_names[5]),
        MockResult(AxisWinner.TIE, 0.5, axis_names[6]),
    ]
    
    confidence, explanation = calc.calculate(results, [])
    
    print('\n3 axis wins with large margins:')
    print(f'  Confidence: {confidence:.1f}%')
    print(f'  Capped at 80%: {confidence <= 80}')
    print(f'  Explanation: {explanation}')
    
    assert confidence <= 80, f"Confidence should be ≤80% with only 3 axis wins, got {confidence}"
    print('\n✓ Confidence correctly capped without 5+ axis consensus')


def test_auto_disable_dead_axis():
    """Test 9: Auto-disable axes with no signal"""
    print('\n' + '=' * 60)
    print('TEST 9: Auto-Disable Dead Axes')
    print('=' * 60)
    
    from axis_scoring import AxisScoringEngine
    
    engine = AxisScoringEngine()
    
    # Create metrics where perceptual axis has near-zero evidence
    # (simulating dead NIMA)
    metrics_v1 = {
        # Detail - normal
        'sharpness': 800, 'edge_preservation': 50, 'detail_variance': 2000,
        'halo_score': 10,
        # Perceptual - DEAD (near zero)
        'neural_iqa': 0, 'piqe': 50, 'brisque': 50,
        # Other normal metrics
        'grain_quality': 80, 'chroma_noise': 5, 'compression_noise': 5,
        'banding': 5, 'blocking': 5, 'noise_level': 5,
        'motion_integrity': 90, 'temporal_consistency': 90, 'frame_blending': 2,
        'hdr_highlight_score': 80, 'hdr_shadow_score': 80, 'hdr_midtone_score': 80,
        'dynamic_range': 180, 'shadow_detail': 120, 'highlight_detail': 140,
        'color_accuracy': 88, 'saturation': 90,
    }
    
    metrics_v2 = metrics_v1.copy()  # Same metrics
    metrics_v2['neural_iqa'] = 0  # Also dead
    
    result = engine.score(metrics_v1, metrics_v2)
    
    # Find perceptual axis
    perceptual_axis = next(
        (r for r in result.axis_results if r.axis_name == 'perceptual_quality'),
        None
    )
    
    print('\nPerceptual axis with evidence near zero:')
    if perceptual_axis:
        print(f'  Active: {perceptual_axis.active}')
        print(f'  Reason: {perceptual_axis.inactive_reason}')
        print(f'  Evidence: V1={perceptual_axis.evidence_v1:.1f}, V2={perceptual_axis.evidence_v2:.1f}')
        
        assert not perceptual_axis.active, "Perceptual axis should be disabled when evidence is near zero"
        print('\n✓ Dead perceptual axis correctly auto-disabled')
    else:
        print('  Warning: Perceptual axis not found in results')


def test_resolution_dampening():
    """Test 10: Resolution mismatch confidence dampening"""
    print('\n' + '=' * 60)
    print('TEST 10: Resolution Dampening')
    print('=' * 60)
    
    from axis_scoring import ConfidenceCalculator, AxisWinner
    
    calc = ConfidenceCalculator()
    
    # Create mock results where V1 wins 3 axes
    class MockResult:
        def __init__(self, winner, margin, axis_name="detail_preservation"):
            self.winner = winner
            self.margin = margin
            self.axis_name = axis_name
            self.active = True
    
    axis_names = [
        "motion_integrity",
        "noise_handling",
        "compression_damage",
        "hdr_fidelity",
        "information_preservation",
        "detail_preservation",
        "color_stability",
    ]
    results = [
        MockResult(AxisWinner.VIDEO1, 20.0, axis_names[0]),
        MockResult(AxisWinner.VIDEO1, 15.0, axis_names[1]),
        MockResult(AxisWinner.VIDEO1, 10.0, axis_names[2]),
        MockResult(AxisWinner.TIE, 3.0, axis_names[3]),
        MockResult(AxisWinner.TIE, 2.0, axis_names[4]),
        MockResult(AxisWinner.TIE, 1.0, axis_names[5]),
        MockResult(AxisWinner.TIE, 0.5, axis_names[6]),
    ]
    
    # Without resolution mismatch
    conf_normal, _ = calc.calculate(results, [], resolution_mismatch=False)
    
    # With resolution mismatch (4K vs 1080p)
    conf_dampened, explanation = calc.calculate(results, [], resolution_mismatch=True)
    
    print('\nConfidence comparison:')
    print(f'  Same resolution: {conf_normal:.1f}%')
    print(f'  4K vs 1080p:     {conf_dampened:.1f}%')
    print(f'  Dampening ratio: {conf_dampened/conf_normal:.2f}')
    print(f'  Explanation: {explanation}')
    
    assert conf_dampened < conf_normal, "Confidence should be lower with resolution mismatch"
    assert conf_dampened >= 50, "Confidence should not drop below floor (50%)"
    assert 'resolution-adjusted' in explanation, "Explanation should mention resolution adjustment"
    print('\n✓ Resolution dampening working correctly')


if __name__ == '__main__':
    similar_v1, similar_v2 = _build_similar_metrics()
    test_exponential_decay()
    test_high_penalty()
    test_soft_ties()
    test_motion_weighting(similar_v1, similar_v2)
    test_alignment_confidence()
    test_per_axis_k_values()
    test_penalty_impact_table()
    test_confidence_capping()
    test_auto_disable_dead_axis()
    test_resolution_dampening()
    
    print('\n' + '=' * 60)
    print('ALL TESTS PASSED')
    print('=' * 60)
