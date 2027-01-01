#!/usr/bin/env python3
"""
VMAF Calculator
Industry-standard perceptual video quality metric (Netflix)
"""

import subprocess
from bounded_subprocess import run_bounded
import json
import logging
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
import tempfile
import os
import re
from ffmpeg_locator import find_ffmpeg, find_ffprobe

_NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0


def _prepare_log_target(log_path: str) -> Tuple[str, str]:
    """
    Return (log_arg, run_cwd) for libvmaf's ``log_path`` option.

    Embedding an absolute temp path in the filtergraph breaks whenever the path holds a
    filtergraph metacharacter - an apostrophe in the Windows profile name
    (e.g. a Windows profile named O'Brien) ends the quoted option early and
    ffmpeg fails with "No such filter". The generated file name is plain [a-z0-9_.], so
    pass just that and run ffmpeg *in* the log's directory instead.
    """
    abs_path = os.path.abspath(log_path)
    return os.path.basename(abs_path), os.path.dirname(abs_path)


def _libvmaf_harmonic_mean(scores) -> float:
    """libvmaf's pooled harmonic mean: n / sum(1 / (x + 1)) - 1 (finite for x == 0)."""
    scores = [float(s) for s in scores]
    if not scores:
        return 0.0
    return len(scores) / sum(1.0 / (s + 1.0) for s in scores) - 1.0


class VMAFCalculator:
    """Calculate VMAF (Video Multimethod Assessment Fusion) scores"""
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        """
        Initialize VMAF calculator
        
        Args:
            logger: Optional logger instance
        """
        self.logger = logger or logging.getLogger(__name__)
        self.vmaf_available = None
        self.ffmpeg_path = find_ffmpeg(prefer_cuda=False, prefer_libvmaf=True) or "ffmpeg"
        self.ffprobe_path = find_ffprobe(self.ffmpeg_path) or "ffprobe"
    
    def check_vmaf_available(self) -> bool:
        """
        Check if ffmpeg with libvmaf is available
        
        Returns:
            True if VMAF is available, False otherwise
        """
        if self.vmaf_available is not None:
            return self.vmaf_available
        
        try:
            # Check if ffmpeg exists
            result = run_bounded(
                [self.ffmpeg_path, "-version"],
                capture_output=True,
                text=True,
                timeout=5
            )
            
            if result.returncode != 0:
                self.logger.warning("ffmpeg not found")
                self.vmaf_available = False
                return False
            
            # Check if libvmaf filter is available
            result = run_bounded(
                [self.ffmpeg_path, "-filters"],
                capture_output=True,
                text=True,
                timeout=5
            )
            
            filters_output = result.stdout.lower()
            if re.search(r'\blibvmaf\b', filters_output):
                self.logger.info("VMAF support detected in ffmpeg")
                self.vmaf_available = True
                return True
            else:
                self.logger.warning("ffmpeg found but libvmaf not available")
                self.vmaf_available = False
                return False
                
        except FileNotFoundError:
            self.logger.warning("ffmpeg not found in PATH")
            self.vmaf_available = False
            return False
        except subprocess.TimeoutExpired:
            self.logger.warning("ffmpeg check timed out")
            self.vmaf_available = False
            return False
        except Exception as e:
            self.logger.warning(f"Error checking VMAF availability: {e}")
            self.vmaf_available = False
            return False
    
    def _check_cuda_available(self) -> bool:
        """Check if CUDA GPU acceleration is available"""
        try:
            result = run_bounded(
                [self.ffmpeg_path, "-hwaccels"],
                capture_output=True,
                text=True,
                timeout=10
            )
            return "cuda" in result.stdout.lower()
        except Exception:
            return False
    
    def _get_video_resolution(self, video_path: Path) -> Optional[Tuple[int, int]]:
        """Get video resolution using ffprobe"""
        try:
            cmd = [
                self.ffprobe_path, "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=width,height",
                "-of", "csv=p=0",
                str(video_path)
            ]
            result = run_bounded(cmd, capture_output=True, text=True, timeout=30)
            if result.returncode == 0 and result.stdout.strip():
                parts = result.stdout.strip().split(',')
                if len(parts) >= 2:
                    return int(parts[0]), int(parts[1])
        except Exception as e:
            self.logger.warning(f"Could not get resolution: {e}")
        return None
    
    def _get_video_duration(self, video_path: Path) -> Optional[float]:
        """Get video duration in seconds"""
        try:
            cmd = [
                self.ffprobe_path, "-v", "error",
                "-show_entries", "format=duration",
                "-of", "csv=p=0",
                str(video_path)
            ]
            result = run_bounded(cmd, capture_output=True, text=True, timeout=30)
            if result.returncode == 0 and result.stdout.strip():
                return float(result.stdout.strip())
        except Exception as e:
            self.logger.warning(f"Could not get duration: {e}")
        return None
    
    def _run_ffmpeg(self, cmd: List[str], cwd: Optional[str], timeout: float) -> Tuple[Optional[int], str]:
        """Run ffmpeg; returns (returncode, stderr) or (None, "") on timeout.

        Output is decoded as UTF-8 with replacement: ffmpeg echoes input file names, and
        the locale code page (cp1252) rejects some bytes of non-ASCII names, which made
        ``communicate`` raise and VMAF vanish for such files.
        """
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding='utf-8',
            errors='replace',
            cwd=cwd,
            creationflags=_NO_WINDOW
        )
        try:
            _, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            try:
                process.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                process.terminate()
            return None, ""
        return process.returncode, stderr or ""

    def calculate_vmaf_fast(
        self,
        distorted_video: Path,
        reference_video: Path,
        sample_duration: int = 60,  # Analyze 60 seconds per sample
        num_samples: int = 5,  # Take 5 samples from different parts
        n_threads: int = 0,
        subsample: int = 4
    ) -> Optional[Dict[str, Any]]:
        """
        Fast VMAF calculation by sampling multiple short segments.
        
        Instead of analyzing the entire video, takes samples from:
        - Beginning (5% into video)
        - First third (33%)
        - Middle (50%)
        - Second third (66%)
        - End (90%)
        
        This gives a representative VMAF score in a fraction of the time.
        """
        if not self.check_vmaf_available():
            self.logger.error("VMAF not available")
            return None
        
        # Get video duration
        duration = self._get_video_duration(distorted_video)
        if not duration:
            self.logger.warning("Could not get duration, falling back to full analysis")
            return self.calculate_vmaf(distorted_video, reference_video, subsample=subsample)
        
        self.logger.info(f"Video duration: {duration/60:.1f} minutes")
        
        # Get resolutions
        dist_res = self._get_video_resolution(distorted_video)
        ref_res = self._get_video_resolution(reference_video)
        
        self.logger.info(f"Distorted: {dist_res}, Reference: {ref_res}")
        
        # Define sample points (as percentage of video)
        sample_points = [0.05, 0.33, 0.50, 0.66, 0.90][:num_samples]
        
        # Check for GPU
        use_gpu = self._check_cuda_available()
        if use_gpu:
            self.logger.info("🚀 Using CUDA GPU acceleration")
        
        all_scores = []
        
        for i, point in enumerate(sample_points):
            start_time = duration * point
            self.logger.info(f"📊 Sample {i+1}/{len(sample_points)}: Analyzing {sample_duration}s at {start_time/60:.1f}min...")
            
            # Create temp file for this sample
            with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as tmp:
                log_path = tmp.name

            try:
                log_path_fixed, run_cwd = _prepare_log_target(log_path)

                # Build filter
                if dist_res and ref_res and dist_res != ref_res:
                    filter_str = (
                        f"[0:v]setpts=PTS-STARTPTS[dist];"
                        f"[1:v]setpts=PTS-STARTPTS,scale={dist_res[0]}:{dist_res[1]}:flags=bicubic[ref];"
                        f"[dist][ref]libvmaf="
                        f"log_fmt=json:"
                        f"log_path='{log_path_fixed}':"
                        f"n_threads={n_threads}:"
                        f"n_subsample={subsample}"
                    )
                else:
                    filter_str = (
                        f"[0:v]setpts=PTS-STARTPTS[dist];"
                        f"[1:v]setpts=PTS-STARTPTS[ref];"
                        f"[dist][ref]libvmaf="
                        f"log_fmt=json:"
                        f"log_path='{log_path_fixed}':"
                        f"n_threads={n_threads}:"
                        f"n_subsample={subsample}"
                    )
                
                # Build command with seek and duration limit
                def _build_cmd(gpu: bool) -> List[str]:
                    cmd = [self.ffmpeg_path]
                    for src in (distorted_video, reference_video):
                        if gpu:
                            cmd += ["-hwaccel", "cuda"]
                        cmd += ["-ss", str(start_time), "-i", os.path.abspath(str(src))]
                    cmd += ["-t", str(sample_duration), "-lavfi", filter_str, "-f", "null", "-"]
                    return cmd

                # Run with shorter timeout (5 min per sample). A failed CUDA decode must
                # not silently drop every sample (the full-length path already falls back
                # to CPU), so retry on CPU and stay on CPU for the remaining samples.
                timed_out = False
                for attempt_gpu in ([True, False] if use_gpu else [False]):
                    rc, stderr = self._run_ffmpeg(_build_cmd(attempt_gpu), run_cwd, 300)
                    if rc is None:
                        timed_out = True
                        break
                    if rc == 0:
                        break
                    if attempt_gpu:
                        self.logger.warning(f"Sample {i+1}: GPU decoding failed, retrying on CPU...")
                        use_gpu = False
                if timed_out:
                    self.logger.warning(f"Sample {i+1} timed out, skipping...")
                    continue
                
                if rc != 0:
                    self.logger.warning(f"Sample {i+1} failed: {stderr[:200]}")
                    continue
                
                # Read results
                with open(log_path, 'r') as f:
                    vmaf_data = json.load(f)
                
                frames = vmaf_data.get('frames', [])
                scores = [f['metrics']['vmaf'] for f in frames if 'vmaf' in f.get('metrics', {})]
                
                if scores:
                    sample_mean = sum(scores) / len(scores)
                    all_scores.extend(scores)
                    self.logger.info(f"   Sample {i+1} VMAF: {sample_mean:.2f} ({len(scores)} frames)")
                
            finally:
                try:
                    os.unlink(log_path)
                except OSError as e:
                    self.logger.debug(f"Could not unlink temp log {log_path}: {e}")
        
        if not all_scores:
            self.logger.error("No VMAF scores obtained from any sample")
            return None
        
        # Calculate final statistics
        mean_score = sum(all_scores) / len(all_scores)
        results = {
            'mean': mean_score,
            'min': min(all_scores),
            'max': max(all_scores),
            'harmonic_mean': _libvmaf_harmonic_mean(all_scores),
            'frame_count': len(all_scores),
            'samples_analyzed': len(sample_points),
            'interpretation': self.interpret_vmaf_score(mean_score),
            'method': 'sampled'
        }
        
        self.logger.info(f"✅ Final VMAF Score: {mean_score:.2f} ({results['interpretation']})")
        
        return results

    def calculate_vmaf(
        self,
        distorted_video: Path,
        reference_video: Path,
        model: str = None,  # Use default model (vmaf_v0.6.1)
        n_threads: int = 0,  # 0 = auto-detect (use all cores)
        subsample: int = 1
    ) -> Optional[Dict[str, Any]]:
        """
        Calculate VMAF score between two videos
        
        Args:
            distorted_video: Path to video being evaluated
            reference_video: Path to reference video
            model: VMAF model to use (None = default vmaf_v0.6.1)
            n_threads: Number of threads for calculation
            subsample: Subsample factor (1=all frames, 2=every other frame, etc.)
            
        Returns:
            Dictionary with VMAF results or None if failed
        """
        if not self.check_vmaf_available():
            self.logger.error("VMAF not available")
            return None
        
        # Get resolutions of both videos
        dist_res = self._get_video_resolution(distorted_video)
        ref_res = self._get_video_resolution(reference_video)
        
        self.logger.info(f"Distorted video resolution: {dist_res}")
        self.logger.info(f"Reference video resolution: {ref_res}")
        
        # Check for GPU acceleration
        use_gpu = self._check_cuda_available()
        if use_gpu:
            self.logger.info("🚀 Using CUDA GPU acceleration for decoding")
        
        # Create temporary file for VMAF output
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as tmp:
            log_path = tmp.name
        
        try:
            self.logger.info(f"Calculating VMAF (subsampling every {subsample} frames)...")
            
            # Pass only the (safe) file name and run ffmpeg in its directory so no
            # drive colon / apostrophe / bracket in the temp path can break the filtergraph.
            log_path_fixed, run_cwd = _prepare_log_target(log_path)
            
            # Build filter string with resolution matching
            # Scale reference to match distorted video resolution if different
            if dist_res and ref_res and dist_res != ref_res:
                self.logger.info(f"Resolutions differ - scaling reference from {ref_res} to {dist_res}")
                filter_str = (
                    f"[0:v]setpts=PTS-STARTPTS[dist];"
                    f"[1:v]setpts=PTS-STARTPTS,scale={dist_res[0]}:{dist_res[1]}:flags=bicubic[ref];"
                    f"[dist][ref]libvmaf="
                    f"log_fmt=json:"
                    f"log_path='{log_path_fixed}':"
                    f"n_threads={n_threads}:"
                    f"n_subsample={subsample}"
                )
            else:
                # Same resolution or couldn't detect - try without scaling
                filter_str = (
                    f"[0:v]setpts=PTS-STARTPTS[dist];"
                    f"[1:v]setpts=PTS-STARTPTS[ref];"
                    f"[dist][ref]libvmaf="
                    f"log_fmt=json:"
                    f"log_path='{log_path_fixed}':"
                    f"n_threads={n_threads}:"
                    f"n_subsample={subsample}"
                )
            
            # Build ffmpeg command - use CUDA for decoding (speeds up HEVC/H.265)
            # The decoded frames go to CPU for VMAF processing
            def _build_cmd(gpu: bool) -> List[str]:
                cmd = [self.ffmpeg_path]
                for src in (distorted_video, reference_video):
                    if gpu:
                        cmd += ["-hwaccel", "cuda"]  # Use GPU for decoding this input
                    cmd += ["-i", os.path.abspath(str(src))]
                cmd += ["-lavfi", filter_str, "-f", "null", "-"]
                return cmd
            
            self.logger.debug(f"VMAF command: {' '.join(_build_cmd(use_gpu))}")
            
            # Run ffmpeg with very long timeout (2 hours). If GPU decoding fails,
            # retry on CPU (the filter graph is identical).
            self.logger.info("Starting VMAF analysis (this may take a while for long videos)...")
            returncode, stderr = self._run_ffmpeg(_build_cmd(use_gpu), run_cwd, 7200)
            if returncode is None:
                self.logger.error("VMAF calculation timed out after 2 hours")
                return None
            if returncode != 0 and use_gpu:
                self.logger.warning("GPU decoding failed, falling back to CPU...")
                returncode, stderr = self._run_ffmpeg(_build_cmd(False), run_cwd, 7200)
                if returncode is None:
                    self.logger.error("VMAF calculation timed out after 2 hours")
                    return None

            if returncode != 0:
                self.logger.error(f"VMAF calculation failed: {stderr}")
                return None
            
            # Read VMAF results
            with open(log_path, 'r') as f:
                vmaf_data = json.load(f)
            
            # Extract scores
            frames = vmaf_data.get('frames', [])
            if not frames:
                self.logger.error("No VMAF frames in output")
                return None
            
            # Calculate statistics
            vmaf_scores = [frame['metrics']['vmaf'] for frame in frames if 'vmaf' in frame.get('metrics', {})]
            
            if not vmaf_scores:
                self.logger.error("No VMAF scores found")
                return None
            
            results = {
                'mean': sum(vmaf_scores) / len(vmaf_scores),
                'min': min(vmaf_scores),
                'max': max(vmaf_scores),
                'harmonic_mean': vmaf_data.get('pooled_metrics', {}).get('vmaf', {}).get('harmonic_mean', 0),
                'frame_count': len(vmaf_scores),
                'interpretation': self.interpret_vmaf_score(sum(vmaf_scores) / len(vmaf_scores))
            }
            
            self.logger.info(f"VMAF Score: {results['mean']:.2f} ({results['interpretation']})")
            
            return results
            
        except subprocess.TimeoutExpired:
            self.logger.error("VMAF calculation timed out (>2 hours)")
            return None
        except json.JSONDecodeError as e:
            self.logger.error(f"Failed to parse VMAF output: {e}")
            return None
        except Exception as e:
            self.logger.error(f"VMAF calculation error: {e}")
            return None
        finally:
            # Clean up temporary file
            try:
                if os.path.exists(log_path):
                    os.unlink(log_path)
            except Exception:
                pass
    
    def interpret_vmaf_score(self, score: float) -> str:
        """
        Interpret VMAF score
        
        Args:
            score: VMAF score (0-100)
            
        Returns:
            Human-readable interpretation
        """
        if score >= 95:
            return "Excellent (visually lossless)"
        elif score >= 80:
            return "Good (minor differences)"
        elif score >= 60:
            return "Fair (noticeable differences)"
        elif score >= 40:
            return "Poor (significant quality loss)"
        else:
            return "Very Poor (severe quality loss)"
    
    def get_vmaf_explanation(self, score1: float, score2: float) -> str:
        """
        Generate explanation comparing two VMAF scores
        
        Args:
            score1: VMAF score for video 1
            score2: VMAF score for video 2
            
        Returns:
            Detailed explanation
        """
        diff = abs(score1 - score2)
        
        if diff < 3:
            return f"Both videos have similar perceptual quality (VMAF difference: {diff:.1f})"
        
        higher = "Video 1" if score1 > score2 else "Video 2"
        lower = "Video 2" if score1 > score2 else "Video 1"
        higher_score = max(score1, score2)
        lower_score = min(score1, score2)
        
        explanation = f"{higher} has better perceptual quality (VMAF: {higher_score:.1f} vs {lower_score:.1f}). "
        
        if diff >= 20:
            explanation += "This is a very significant difference that will be clearly visible."
        elif diff >= 10:
            explanation += "This is a significant difference that will be noticeable to most viewers."
        elif diff >= 5:
            explanation += "This is a moderate difference that may be noticeable in some scenes."
        else:
            explanation += "This is a small difference that may only be noticeable to trained viewers."
        
        return explanation
    
    def calculate_vmaf_quick(
        self,
        distorted_video: Path,
        reference_video: Path
    ) -> Optional[float]:
        """
        Quick VMAF calculation (subsampled)
        
        Args:
            distorted_video: Path to video being evaluated
            reference_video: Path to reference video
            
        Returns:
            Mean VMAF score or None if failed
        """
        results = self.calculate_vmaf(
            distorted_video,
            reference_video,
            subsample=4  # Sample every 4th frame for speed
        )
        
        if results:
            return results['mean']
        return None


# Convenience function
def check_vmaf_support() -> Tuple[bool, str]:
    """
    Check if VMAF is supported
    
    Returns:
        Tuple of (supported, message)
    """
    calc = VMAFCalculator()
    if calc.check_vmaf_available():
        return True, "VMAF support detected"
    else:
        return False, "VMAF not available. Install ffmpeg with libvmaf support."
