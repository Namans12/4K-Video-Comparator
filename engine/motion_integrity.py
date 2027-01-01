"""
Motion Integrity Analysis Module

Detects motion quality issues that indicate bad encoding/source handling:
- Frame blending (bad motion interpolation)
- Duplicate/dropped frames (stutter)
- Judder/cadence errors (improper pulldown)

Movies come from different sources (disc, WEBRip, WEB-DL) and can be 
re-encoded badly with frame duplication, blending, or improper cadence.
"""

import cv2
import numpy as np
import logging
import warnings
from typing import Dict, List, Sequence, Tuple, Optional, Any
from scipy import ndimage
from utils import is_valid_frame

# Suppress expected numpy warnings for correlation with zero stddev
warnings.filterwarnings('ignore', message='invalid value encountered in divide')


class MotionIntegrityAnalyzer:
    """Analyzes motion quality and detects encoding artifacts."""
    
    def __init__(self, 
                 blend_threshold: float = 0.85,
                 duplicate_threshold: float = 0.995,
                 logger: Optional[logging.Logger] = None,
                 use_gpu: bool = False):
        """
        Initialize motion integrity analyzer.
        
        Args:
            blend_threshold: Correlation threshold to detect blended frames (0-1)
            duplicate_threshold: Similarity threshold to detect duplicate frames (0-1)
            logger: Optional logger instance
            use_gpu: Whether to use GPU acceleration (default False - CPU is faster at 720p)
        """
        self.blend_threshold = blend_threshold
        self.duplicate_threshold = duplicate_threshold
        self.logger = logger or logging.getLogger(__name__)
        
        # GPU acceleration setup
        self.use_gpu = use_gpu
        self.gpu_available = False
        self.gpu_optical_flow = None
        self._init_gpu()
    
    def _init_gpu(self) -> None:
        """Initialize GPU acceleration for optical flow."""
        if not self.use_gpu:
            return
        
        try:
            if hasattr(cv2, 'cuda') and cv2.cuda.getCudaEnabledDeviceCount() > 0:
                # Try NVIDIA hardware optical flow first (fastest)
                try:
                    self.gpu_optical_flow = cv2.cuda.NvidiaOpticalFlow_2_0_create(
                        (1920, 1080),  # Will be resized per frame
                        cv2.cuda.NvidiaOpticalFlow_2_0_NV_OF_PERF_LEVEL_FAST
                    )
                    self.gpu_available = True
                    self.gpu_flow_type = 'nvidia_hw'
                    self.logger.info("🚀 GPU motion analysis: NVIDIA Hardware Optical Flow")
                    return
                except Exception:
                    pass
                
                # Try CUDA Farneback (good quality, GPU accelerated)
                try:
                    self.gpu_optical_flow = cv2.cuda.FarnebackOpticalFlow_create(
                        numLevels=3,
                        pyrScale=0.5,
                        winSize=15,
                        numIters=3,
                        polyN=5,
                        polySigma=1.2,
                        flags=0
                    )
                    self.gpu_available = True
                    self.gpu_flow_type = 'farneback'
                    self.logger.info("🚀 GPU motion analysis: CUDA Farneback Optical Flow")
                    return
                except Exception:
                    pass
                
                # Try DensePyrLK (faster, less accurate)
                try:
                    self.gpu_optical_flow = cv2.cuda.DensePyrLKOpticalFlow_create(
                        winSize=(15, 15),
                        maxLevel=3
                    )
                    self.gpu_available = True
                    self.gpu_flow_type = 'dense_lk'
                    self.logger.info("🚀 GPU motion analysis: CUDA Dense PyrLK Optical Flow")
                    return
                except Exception:
                    pass
                
                self.logger.info("GPU available but optical flow init failed, using CPU")
        except Exception as e:
            self.logger.debug(f"GPU motion analysis not available: {e}")
    
    # A consecutive-frame pair whose mean absolute luma difference is below this (8-bit
    # levels) shows no movement at all (static shot, or a repeated frame).
    STATIC_DIFF_FLOOR = 0.25
    # A burst is only informative about cadence if at least this many of its frame pairs
    # actually moved - an entirely static burst cannot show dropped/duplicated frames.
    MIN_ACTIVE_PAIRS_PER_BURST = 2

    # A REPEATED frame is a pair that is (all but) bit-identical while the pairs around it show motion.
    # The earlier "correlation > 0.995" test fired on any slow shot (about half of all pairs of an
    # ordinary film), so the duplicate ratio measured scene content, not repeated frames.
    DUP_ABS = 0.05              # mean |difference| (8-bit levels) of a repeated pair
    DUP_NEIGHBOUR_MIN = 0.15    # the neighbouring pairs must move at least this much ...
    DUP_REL = 0.15              # ... and the repeat must be under this fraction of their motion
    # A scene cut is a step far above the burst's normal motion; nothing is judged across it.
    CUT_ABS = 12.0              # mean |difference| of a cut step is at least this ...
    CUT_REL = 4.0               # ... and at least this many times the burst's median moving step

    def analyze_frame_sequence(self, frames: List[np.ndarray]) -> Dict[str, Any]:
        """
        Analyze a sequence of frames for motion integrity issues.

        The frames MUST be genuinely consecutive decoded frames of one continuous shot
        (frame N followed by N+1): every metric here compares each frame with its
        neighbours. Frames sampled minutes apart are different scenes, so their
        "motion" is a scene change and the result is noise - use analyze_bursts() for
        sampled material.

        Args:
            frames: List of BGR frames in temporal order

        Returns:
            Dictionary with motion integrity metrics
        """
        frames = [f for f in frames if is_valid_frame(f)]
        if len(frames) < 3:
            return self._get_default_metrics()
        
        # Convert all frames to grayscale for analysis
        gray_frames = []
        for frame in frames:
            if len(frame.shape) == 3:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
            else:
                gray = frame.astype(np.float32)
            gray_frames.append(gray)
        
        # Detect various motion issues
        blend_metrics = self._detect_frame_blending(gray_frames)
        duplicate_metrics = self._detect_duplicate_frames(gray_frames)
        cadence_metrics = self._analyze_cadence(gray_frames)
        motion_flow_metrics = self._analyze_motion_flow(gray_frames)
        
        # Calculate overall motion integrity score
        integrity_score = self._calculate_integrity_score(
            blend_metrics, duplicate_metrics, cadence_metrics, motion_flow_metrics
        )

        pair_diffs = [
            float(np.mean(np.abs(gray_frames[i] - gray_frames[i - 1])))
            for i in range(1, len(gray_frames))
        ]

        return {
            # Raw counts so that several short runs can be pooled (see analyze_bursts)
            'blend_triplets': blend_metrics.get('total_triplets', 0),
            'duplicate_pairs': len(gray_frames) - 1,
            'pair_count': len(pair_diffs),
            'active_pair_count': int(sum(1 for d in pair_diffs if d >= self.STATIC_DIFF_FLOOR)),

            # Frame blending detection
            'blend_ratio': blend_metrics['blend_ratio'],
            'blended_frame_count': blend_metrics['blended_count'],
            'blend_severity': blend_metrics['severity'],
            'has_frame_blending': blend_metrics['blend_ratio'] > 0.05,
            
            # Duplicate frame detection
            'duplicate_ratio': duplicate_metrics['duplicate_ratio'],
            'duplicate_frame_count': duplicate_metrics['duplicate_count'],
            'duplicate_severity': duplicate_metrics['severity'],
            'has_duplicate_frames': duplicate_metrics['duplicate_ratio'] > 0.02,
            
            # Cadence/judder analysis
            'cadence_regularity': cadence_metrics['regularity'],
            'judder_score': cadence_metrics['judder_score'],
            'cadence_pattern': cadence_metrics['detected_pattern'],
            'has_judder': cadence_metrics['judder_score'] > 30,
            
            # Motion flow quality
            'motion_smoothness': motion_flow_metrics['smoothness'],
            'motion_consistency': motion_flow_metrics['consistency'],
            
            # Overall score
            'motion_integrity_score': integrity_score,
            'motion_quality_rating': self._get_quality_rating(integrity_score),
            'frames_analyzed': len(frames),
            
            # Penalties for scoring
            'blend_penalty': blend_metrics['penalty'],
            'duplicate_penalty': duplicate_metrics['penalty'],
            'judder_penalty': cadence_metrics['penalty'],
            'total_penalty': blend_metrics['penalty'] + duplicate_metrics['penalty'] + cadence_metrics['penalty']
        }
    
    def analyze_bursts(self, bursts: Sequence[Sequence[np.ndarray]]) -> Dict[str, Any]:
        """
        Motion integrity from several SHORT runs of genuinely consecutive frames.

        Each burst is analysed on its own (nothing is ever compared across bursts, which
        sit minutes apart) and the evidence is pooled: blend / duplicate ratios are
        pooled by their raw counts, judder, smoothness and consistency are averaged.
        Bursts in which nothing moves (a locked-off shot) cannot show a dropped or
        repeated frame, so they are left out of the pool. If no burst is informative the
        result carries ``available=False`` and the caller should not score motion.

        Returns the same keys as analyze_frame_sequence plus:
            available:     whether any motion evidence was gathered
            bursts_used:   number of informative bursts that were pooled
            bursts_total:  number of bursts supplied
        """
        usable = []
        total = 0
        for frames in bursts:
            total += 1
            frames = [f for f in frames if is_valid_frame(f)]
            if len(frames) < 5:  # cadence needs >= 5 frames (4 consecutive differences)
                continue
            # one continuous shot at a time: nothing is judged across a hard scene cut
            for run in self.split_at_scene_cuts(frames):
                r = self.analyze_frame_sequence(run)
                if r.get('active_pair_count', 0) < self.MIN_ACTIVE_PAIRS_PER_BURST:
                    continue
                usable.append(r)

        if not usable:
            result = self._get_default_metrics()
            result.update({'available': False, 'bursts_used': 0, 'bursts_total': total,
                           'motion_quality_rating': 'unknown'})
            return result

        triplets = sum(r['blend_triplets'] for r in usable)
        blended = sum(r['blended_frame_count'] for r in usable)
        blend_ratio = (blended / triplets) if triplets else 0.0
        blend_severity, blend_penalty = self._blend_severity(blend_ratio)

        pairs = sum(r['duplicate_pairs'] for r in usable)
        dups = sum(r['duplicate_frame_count'] for r in usable)
        duplicate_ratio = (dups / pairs) if pairs else 0.0
        duplicate_severity, duplicate_penalty = self._duplicate_severity(duplicate_ratio)

        judder = float(np.mean([r['judder_score'] for r in usable]))
        regularity = float(np.mean([r['cadence_regularity'] for r in usable]))
        judder_penalty = self._judder_penalty(judder)
        smoothness = float(np.mean([r['motion_smoothness'] for r in usable]))
        consistency = float(np.mean([r['motion_consistency'] for r in usable]))

        integrity = self._calculate_integrity_score(
            {'penalty': blend_penalty}, {'penalty': duplicate_penalty},
            {'penalty': judder_penalty},
            {'smoothness': smoothness, 'consistency': consistency},
        )
        return {
            'available': True,
            'bursts_used': len(usable),
            'bursts_total': total,
            'blend_ratio': float(blend_ratio),
            'blended_frame_count': int(blended),
            'blend_severity': blend_severity,
            'has_frame_blending': blend_ratio > 0.05,
            'duplicate_ratio': float(duplicate_ratio),
            'duplicate_frame_count': int(dups),
            'duplicate_severity': duplicate_severity,
            'has_duplicate_frames': duplicate_ratio > 0.02,
            'cadence_regularity': regularity,
            'judder_score': judder,
            # Period detection needs >= 10 consecutive differences; a burst has ~5.
            'cadence_pattern': 'unknown',
            'has_judder': judder > 30,
            'motion_smoothness': smoothness,
            'motion_consistency': consistency,
            'motion_integrity_score': integrity,
            'motion_quality_rating': self._get_quality_rating(integrity),
            'frames_analyzed': int(sum(r['frames_analyzed'] for r in usable)),
            'blend_penalty': blend_penalty,
            'duplicate_penalty': duplicate_penalty,
            'judder_penalty': judder_penalty,
            'total_penalty': blend_penalty + duplicate_penalty + judder_penalty,
        }

    def _detect_frame_blending(self, gray_frames: List[np.ndarray]) -> Dict[str, Any]:
        """
        Detect frame blending / bad motion interpolation.
        
        A blended frame F(t) will be approximately the average of F(t-1) and F(t+1).
        This is a telltale sign of bad motion interpolation or telecine errors.
        """
        blended_count = 0
        blend_scores = []
        total_triplets = 0
        
        for i in range(1, len(gray_frames) - 1):
            prev_frame = gray_frames[i - 1]
            curr_frame = gray_frames[i]
            next_frame = gray_frames[i + 1]
            
            # Check if current frame is significantly different from neighbors
            # (if neighbors are identical, skip - not a blending scenario)
            neighbor_diff = np.mean(np.abs(next_frame - prev_frame))
            if neighbor_diff < 5:  # Neighbors are too similar
                continue
            
            total_triplets += 1
            
            # Calculate expected blended frame (average of neighbors)
            expected_blend = (prev_frame + next_frame) / 2.0
            
            # Calculate how similar current frame is to the expected blend
            blend_diff = np.mean(np.abs(curr_frame - expected_blend))
            actual_diff = np.mean(np.abs(curr_frame - prev_frame))
            
            # Normalize: if blend_diff << actual_diff, it's likely blended
            if actual_diff > 0:
                blend_ratio = 1.0 - (blend_diff / actual_diff)
                blend_scores.append(blend_ratio)
                
                # High ratio means current frame is close to average of neighbors
                if blend_ratio > self.blend_threshold:
                    blended_count += 1
        
        if total_triplets == 0:
            return {
                'blend_ratio': 0.0,
                'blended_count': 0,
                'total_triplets': 0,
                'severity': 'none',
                'penalty': 0.0,
                'avg_blend_score': 0.0
            }

        blend_ratio = blended_count / total_triplets
        avg_blend_score = np.mean(blend_scores) if blend_scores else 0.0
        severity, penalty = self._blend_severity(blend_ratio)

        return {
            'blend_ratio': float(blend_ratio),
            'blended_count': blended_count,
            'total_triplets': total_triplets,
            'severity': severity,
            'penalty': penalty,
            'avg_blend_score': float(avg_blend_score)
        }

    @staticmethod
    def _blend_severity(blend_ratio: float) -> Tuple[str, float]:
        """(severity, penalty) for a blended-frame ratio."""
        if blend_ratio > 0.20:
            return 'severe', 15.0
        if blend_ratio > 0.10:
            return 'high', 10.0
        if blend_ratio > 0.05:
            return 'moderate', 5.0
        if blend_ratio > 0.02:
            return 'low', 2.0
        return 'none', 0.0

    @staticmethod
    def _duplicate_severity(duplicate_ratio: float) -> Tuple[str, float]:
        """(severity, penalty) for a duplicate-frame ratio."""
        # Some duplicates are expected for slow scenes, but >5% is suspicious
        if duplicate_ratio > 0.15:
            return 'severe', 15.0
        if duplicate_ratio > 0.08:
            return 'high', 10.0
        if duplicate_ratio > 0.05:
            return 'moderate', 5.0
        if duplicate_ratio > 0.02:
            return 'low', 2.0
        return 'none', 0.0

    @staticmethod
    def _judder_penalty(judder_score: float) -> float:
        """Penalty for a judder score."""
        if judder_score > 50:
            return 10.0
        if judder_score > 30:
            return 5.0
        if judder_score > 15:
            return 2.0
        return 0.0
    
    @staticmethod
    def _step_sizes(gray_frames: List[np.ndarray]) -> List[float]:
        """Mean absolute luma difference of every consecutive pair."""
        return [float(np.mean(np.abs(gray_frames[i] - gray_frames[i - 1]))) for i in range(1, len(gray_frames))]

    def _repeated_pairs(self, steps: List[float]) -> List[bool]:
        """Which pairs are a REPEATED frame: ~identical while the pairs around them move."""
        flags = []
        for i, d in enumerate(steps):
            around = [steps[j] for j in (i - 1, i + 1) if 0 <= j < len(steps)]
            moving = float(np.mean(around)) if around else 0.0
            flags.append(d < self.DUP_ABS and moving >= self.DUP_NEIGHBOUR_MIN and d <= self.DUP_REL * moving)
        return flags

    def _detect_duplicate_frames(self, gray_frames: List[np.ndarray]) -> Dict[str, Any]:
        """
        Detect repeated (duplicate / dropped-and-held) frames.

        A pair counts as a repeat only when it is (all but) identical while its neighbours show
        motion - a static shot or a slow scene is not a repeat. Many repeats in a moving shot
        indicate dropped frames, a frame-rate conversion or a stutter.
        """
        if len(gray_frames) <= 1:
            return {
                'duplicate_ratio': 0.0,
                'duplicate_count': 0,
                'severity': 'none',
                'penalty': 0.0,
                'avg_similarity': 0.0
            }
        steps = self._step_sizes(gray_frames)
        duplicate_count = int(sum(self._repeated_pairs(steps)))

        # similarity is reported for information only
        frame_diffs = []
        for i in range(1, len(gray_frames)):
            prev_frame, curr_frame = gray_frames[i - 1], gray_frames[i]
            prev_std, curr_std = np.std(prev_frame), np.std(curr_frame)
            if prev_std > 0 and curr_std > 0:
                frame_diffs.append(float(np.mean((prev_frame - np.mean(prev_frame)) * (curr_frame - np.mean(curr_frame)))
                                         / (prev_std * curr_std)))
            else:
                frame_diffs.append(1.0)

        duplicate_ratio = duplicate_count / (len(gray_frames) - 1)
        avg_similarity = np.mean(frame_diffs) if frame_diffs else 0.0
        severity, penalty = self._duplicate_severity(duplicate_ratio)

        return {
            'duplicate_ratio': float(duplicate_ratio),
            'duplicate_count': duplicate_count,
            'severity': severity,
            'penalty': penalty,
            'avg_similarity': float(avg_similarity)
        }

    def split_at_scene_cuts(self, frames: Sequence[np.ndarray]) -> List[List[np.ndarray]]:
        """Split a burst into continuous runs at hard scene cuts.

        Judder, cadence, blending and motion flow only mean something inside one shot: across a cut
        the "motion" is two different pictures. A one-frame hold directly beside a cut cannot be seen,
        so that held frame is dropped from its run instead of being counted as a repeat. Runs of fewer
        than 5 frames are not informative and are discarded.
        """
        frames = list(frames)
        if len(frames) < 2:
            return [frames] if len(frames) >= 5 else []
        gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) if f.ndim == 3 else f.astype(np.float32) for f in frames]
        steps = self._step_sizes(gray)
        moving = [d for d in steps if d > self.DUP_ABS]      # repeats (step ~0) must not drag the 'normal' motion down
        floor = max(self.CUT_ABS, self.CUT_REL * max(float(np.median(moving)) if moving else 0.0, 0.05))
        cut_after = [i for i, d in enumerate(steps) if d > floor]        # cut between frame i and i + 1
        if not cut_after:
            return [frames]
        runs, start = [], 0
        for ci in cut_after:
            runs.append((start, ci))
            start = ci + 1
        runs.append((start, len(frames) - 1))
        out = []
        for a, b in runs:
            if b - a + 1 < 5:
                continue
            lo, hi = a, b
            if a > 0 and steps[a] < self.DUP_ABS:                      # hold right after a cut
                lo += 1
            if b < len(frames) - 1 and steps[b - 1] < self.DUP_ABS:    # hold right before a cut
                hi -= 1
            if hi - lo + 1 >= 5:
                out.append(frames[lo:hi + 1])
        return out

    def _analyze_cadence(self, gray_frames: List[np.ndarray]) -> Dict[str, Any]:
        """
        Analyze frame cadence for judder/pulldown errors.
        
        Proper cadence should have consistent inter-frame motion.
        Irregular patterns indicate telecine errors or improper frame rate conversion.
        """
        if len(gray_frames) < 5:
            return {
                'regularity': 1.0,
                'judder_score': 0.0,
                'detected_pattern': 'unknown',
                'penalty': 0.0
            }
        
        # Calculate inter-frame differences
        diffs = []
        for i in range(1, len(gray_frames)):
            diff = np.mean(np.abs(gray_frames[i] - gray_frames[i-1]))
            diffs.append(diff)
        
        diffs = np.array(diffs)
        
        if len(diffs) < 2:
            return {
                'regularity': 1.0,
                'judder_score': 0.0,
                'detected_pattern': 'unknown',
                'penalty': 0.0
            }
        
        # Calculate regularity (coefficient of variation)
        mean_diff = np.mean(diffs)
        std_diff = np.std(diffs)
        
        # Safe division for coefficient of variation
        if mean_diff > 0:
            cv = std_diff / mean_diff  # Coefficient of variation
            regularity = max(0, 1.0 - cv)  # Higher = more regular
        else:
            cv = 0.0  # No motion = perfectly regular
            regularity = 1.0
        
        # Detect common cadence patterns
        pattern = self._detect_cadence_pattern(diffs)
        
        # Calculate judder score (0-100, higher = worse)
        # Judder is characterized by alternating high/low differences
        judder_score = self._calculate_judder_score(diffs)
        
        penalty = self._judder_penalty(judder_score)

        return {
            'regularity': float(regularity),
            'judder_score': float(judder_score),
            'detected_pattern': pattern,
            'penalty': penalty
        }
    
    def _detect_cadence_pattern(self, diffs: np.ndarray) -> str:
        """
        Detect common cadence patterns.
        
        Common patterns:
        - 2:3 pulldown (film to 60i): pattern of 2-3-2-3
        - 2:2 pulldown (film to 50i): pattern of 2-2-2-2
        - Native: consistent frame intervals
        """
        if len(diffs) < 10:
            return 'unknown'
        
        # Normalize differences
        diffs_norm = diffs / (np.mean(diffs) + 1e-6)
        
        # Check for 2:3 pulldown pattern (telecine)
        # This creates a repeating pattern with period 5
        pattern_5_corr = self._check_periodic_pattern(diffs_norm, 5)
        pattern_4_corr = self._check_periodic_pattern(diffs_norm, 4)
        pattern_2_corr = self._check_periodic_pattern(diffs_norm, 2)
        
        if pattern_5_corr > 0.7:
            return '2:3_pulldown'
        elif pattern_4_corr > 0.7:
            return '2:2_pulldown'
        elif pattern_2_corr > 0.7:
            return 'alternating'
        elif np.std(diffs_norm) < 0.3:
            return 'native'
        else:
            return 'irregular'
    
    def _check_periodic_pattern(self, diffs: np.ndarray, period: int) -> float:
        """Check if differences follow a periodic pattern."""
        if len(diffs) < period * 2:
            return 0.0
        
        # Average over periods
        n_periods = len(diffs) // period
        if n_periods < 2:
            return 0.0
        
        truncated = diffs[:n_periods * period].reshape(n_periods, period)
        
        # Calculate consistency across periods
        period_means = np.mean(truncated, axis=0)
        
        # Check how well individual periods match the mean pattern
        correlations = []
        for i in range(n_periods):
            corr = np.corrcoef(truncated[i], period_means)[0, 1]
            if not np.isnan(corr):
                correlations.append(corr)
        
        return float(np.mean(correlations)) if correlations else 0.0
    
    def _calculate_judder_score(self, diffs: np.ndarray) -> float:
        """
        Calculate judder score based on frame-to-frame motion irregularity.
        
        Judder manifests as alternating fast/slow motion perception.
        """
        if len(diffs) < 3:
            return 0.0
        
        # Calculate second derivative of motion (acceleration)
        accel = np.diff(diffs)
        
        # Count sign changes in acceleration (motion reversals)
        sign_changes = np.sum(np.diff(np.sign(accel)) != 0)
        sign_change_ratio = sign_changes / len(accel)
        
        # High sign change ratio indicates judder
        # Also consider magnitude of changes
        accel_magnitude = np.mean(np.abs(accel))
        normalized_accel = accel_magnitude / (np.mean(diffs) + 1e-6)
        
        # Combine factors
        judder_score = (sign_change_ratio * 50) + (normalized_accel * 50)
        
        return float(min(judder_score, 100))
    
    def _analyze_motion_flow(self, gray_frames: List[np.ndarray]) -> Dict[str, float]:
        """
        Analyze motion flow smoothness and consistency.
        
        Uses GPU-accelerated optical flow if available.
        """
        if len(gray_frames) < 3:
            return {'smoothness': 100.0, 'consistency': 100.0, 'gpu_accelerated': False}
        
        flow_magnitudes = []
        flow_directions = []
        gpu_used = False
        
        # Try GPU optical flow first
        if self.gpu_available and self.gpu_optical_flow is not None:
            try:
                gpu_used = self._analyze_motion_flow_gpu(gray_frames, flow_magnitudes, flow_directions)
            except Exception as e:
                self.logger.debug(f"GPU optical flow failed, falling back to CPU: {e}")
                gpu_used = False
        
        # CPU fallback
        if not gpu_used:
            self._analyze_motion_flow_cpu(gray_frames, flow_magnitudes, flow_directions)
        
        if len(flow_magnitudes) < 2:
            return {'smoothness': 100.0, 'consistency': 100.0, 'gpu_accelerated': gpu_used}
        
        # Calculate smoothness (consistency of motion magnitude)
        mag_std = np.std(flow_magnitudes)
        mag_mean = np.mean(flow_magnitudes)
        
        if mag_mean > 0:
            smoothness = max(0, 100 * (1 - mag_std / mag_mean))
        else:
            smoothness = 100.0
        
        # Calculate direction consistency
        dir_std = np.std(np.unwrap(flow_directions))
        consistency = max(0, 100 * (1 - min(dir_std / np.pi, 1)))
        
        return {
            'smoothness': float(smoothness),
            'consistency': float(consistency),
            'gpu_accelerated': gpu_used
        }
    
    def _compute_gpu_flow(self, gpu_prev: 'cv2.cuda_GpuMat', gpu_curr: 'cv2.cuda_GpuMat',
                          gpu_flow: 'cv2.cuda_GpuMat') -> np.ndarray:
        """Compute optical flow on GPU and download result."""
        if self.gpu_flow_type == 'nvidia_hw':
            self.gpu_optical_flow.calc(gpu_prev, gpu_curr, gpu_flow)
            return gpu_flow.download()
        # Farneback or DensePyrLK
        gpu_flow = self.gpu_optical_flow.calc(gpu_prev, gpu_curr, gpu_flow)
        return gpu_flow.download()

    @staticmethod
    def _extract_flow_components(flow: np.ndarray):
        """Extract magnitude and angle from a flow array, or None if unsupported format."""
        if flow.ndim == 3 and flow.shape[2] == 2:
            return cv2.cartToPolar(flow[:, :, 0], flow[:, :, 1])
        if flow.ndim == 2:
            h, w = flow.shape
            flow_x = flow[:, :w // 2] if w > h else flow
            flow_y = flow[:, w // 2:] if w > h else np.zeros_like(flow)
            return cv2.cartToPolar(flow_x.astype(np.float32), flow_y.astype(np.float32))
        return None

    def _analyze_motion_flow_gpu(self, gray_frames: List[np.ndarray],
                                  flow_magnitudes: List[float],
                                  flow_directions: List[float]) -> bool:
        """
        GPU-accelerated optical flow analysis.
        
        Returns True if successful, False if fallback to CPU needed.
        """
        try:
            gpu_prev = cv2.cuda_GpuMat()
            gpu_curr = cv2.cuda_GpuMat()
            gpu_flow = cv2.cuda_GpuMat()
            
            for i in range(1, min(len(gray_frames), 20)):
                gpu_prev.upload(gray_frames[i - 1].astype(np.uint8))
                gpu_curr.upload(gray_frames[i].astype(np.uint8))
                
                flow = self._compute_gpu_flow(gpu_prev, gpu_curr, gpu_flow)
                result = self._extract_flow_components(flow)
                if result is None:
                    continue
                mag, ang = result
                
                flow_magnitudes.append(np.mean(mag))
                flow_directions.append(np.arctan2(np.mean(np.sin(ang)), np.mean(np.cos(ang))))
            
            return len(flow_magnitudes) > 0
            
        except Exception as e:
            self.logger.debug(f"GPU optical flow error: {e}")
            return False
    
    def _analyze_motion_flow_cpu(self, gray_frames: List[np.ndarray],
                                  flow_magnitudes: List[float],
                                  flow_directions: List[float]) -> None:
        """
        CPU optical flow analysis (fallback).
        """
        for i in range(1, min(len(gray_frames), 20)):
            prev_frame = gray_frames[i - 1].astype(np.uint8)
            curr_frame = gray_frames[i].astype(np.uint8)
            
            try:
                flow = cv2.calcOpticalFlowFarneback(
                    prev_frame, curr_frame, None,
                    pyr_scale=0.5, levels=3, winsize=15,
                    iterations=3, poly_n=5, poly_sigma=1.2, flags=0
                )
                
                mag, ang = cv2.cartToPolar(flow[:,:,0], flow[:,:,1])
                
                mean_mag = np.mean(mag)
                dominant_dir = np.arctan2(np.mean(np.sin(ang)), np.mean(np.cos(ang)))
                
                flow_magnitudes.append(mean_mag)
                flow_directions.append(dominant_dir)
                
            except Exception as e:
                self.logger.debug(f"CPU optical flow failed: {e}")
                continue
    
    def _calculate_integrity_score(self, blend: Dict, duplicate: Dict, 
                                   cadence: Dict, flow: Dict) -> float:
        """
        Calculate overall motion integrity score (0-100).
        
        Higher score = better motion quality.
        """
        # Start with perfect score
        score = 100.0
        
        # Subtract penalties
        score -= blend.get('penalty', 0)
        score -= duplicate.get('penalty', 0)
        score -= cadence.get('penalty', 0)
        
        # Factor in motion flow quality
        flow_quality = (flow.get('smoothness', 100) + flow.get('consistency', 100)) / 2
        score = score * (flow_quality / 100)
        
        return float(max(0, min(100, score)))
    
    def _get_quality_rating(self, score: float) -> str:
        """Get human-readable quality rating."""
        if score >= 90:
            return 'excellent'
        elif score >= 75:
            return 'good'
        elif score >= 60:
            return 'acceptable'
        elif score >= 40:
            return 'poor'
        else:
            return 'bad'
    
    def _get_default_metrics(self) -> Dict[str, Any]:
        """Return default metrics when analysis fails."""
        return {
            'blend_ratio': 0.0,
            'blended_frame_count': 0,
            'blend_severity': 'unknown',
            'has_frame_blending': False,
            'duplicate_ratio': 0.0,
            'duplicate_frame_count': 0,
            'duplicate_severity': 'unknown',
            'has_duplicate_frames': False,
            'cadence_regularity': 1.0,
            'judder_score': 0.0,
            'cadence_pattern': 'unknown',
            'has_judder': False,
            'motion_smoothness': 100.0,
            'motion_consistency': 100.0,
            'motion_integrity_score': 100.0,
            'motion_quality_rating': 'unknown',
            'frames_analyzed': 0,
            'blend_penalty': 0.0,
            'duplicate_penalty': 0.0,
            'judder_penalty': 0.0,
            'total_penalty': 0.0
        }


def test_motion_integrity():
    """Test motion integrity analyzer with synthetic sequences."""
    print("Testing Motion Integrity Analyzer...")
    
    analyzer = MotionIntegrityAnalyzer()
    
    # Test 1: Normal motion sequence (linear movement)
    print("\n1. Normal motion sequence (linear movement):")
    normal_frames = []
    for i in range(30):
        frame = np.zeros((100, 100), dtype=np.uint8)
        # Moving square
        x = 10 + i * 2
        if x < 80:
            frame[40:60, x:x+20] = 200
        normal_frames.append(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
    
    normal_result = analyzer.analyze_frame_sequence(normal_frames)
    print(f"  Motion Integrity Score: {normal_result['motion_integrity_score']:.1f}")
    print(f"  Quality Rating: {normal_result['motion_quality_rating']}")
    print(f"  Blend Ratio: {normal_result['blend_ratio']:.3f}")
    print(f"  Duplicate Ratio: {normal_result['duplicate_ratio']:.3f}")
    
    # Test 2: Frame blending (every other frame is average of neighbors)
    print("\n2. Frame blending sequence:")
    blended_frames = []
    for i in range(30):
        frame = np.zeros((100, 100), dtype=np.uint8)
        x = 10 + i * 3
        if x < 80:
            frame[40:60, x:x+20] = 200
        blended_frames.append(frame.astype(np.float32))
    
    # Insert blended frames
    for i in range(1, len(blended_frames) - 1, 2):
        blended_frames[i] = (blended_frames[i-1] + blended_frames[i+1]) / 2
    
    blended_frames = [cv2.cvtColor(f.astype(np.uint8), cv2.COLOR_GRAY2BGR) for f in blended_frames]
    
    blend_result = analyzer.analyze_frame_sequence(blended_frames)
    print(f"  Motion Integrity Score: {blend_result['motion_integrity_score']:.1f}")
    print(f"  Blend Ratio: {blend_result['blend_ratio']:.3f} (severity: {blend_result['blend_severity']})")
    print(f"  Has Frame Blending: {blend_result['has_frame_blending']}")
    
    # Test 3: Duplicate frames (every 3rd frame is duplicate)
    print("\n3. Duplicate frames sequence:")
    dup_frames = []
    for i in range(30):
        frame = np.zeros((100, 100), dtype=np.uint8)
        x = 10 + (i // 2) * 3  # Duplicate every other frame
        if x < 80:
            frame[40:60, x:x+20] = 200
        dup_frames.append(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
    
    dup_result = analyzer.analyze_frame_sequence(dup_frames)
    print(f"  Motion Integrity Score: {dup_result['motion_integrity_score']:.1f}")
    print(f"  Duplicate Ratio: {dup_result['duplicate_ratio']:.3f} (severity: {dup_result['duplicate_severity']})")
    print(f"  Has Duplicate Frames: {dup_result['has_duplicate_frames']}")
    
    # Test 4: Static scene (all frames identical)
    print("\n4. Static scene (expected duplicates):")
    static_frames = []
    base_frame = np.ones((100, 100, 3), dtype=np.uint8) * 128
    for i in range(30):
        static_frames.append(base_frame.copy())
    
    static_result = analyzer.analyze_frame_sequence(static_frames)
    print(f"  Motion Integrity Score: {static_result['motion_integrity_score']:.1f}")
    print(f"  Duplicate Ratio: {static_result['duplicate_ratio']:.3f}")
    print("  Note: High duplicate ratio expected for static scenes")
    
    print("\n✅ Motion Integrity Analyzer tests complete!")
    return True


if __name__ == "__main__":
    test_motion_integrity()
