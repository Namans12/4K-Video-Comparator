#!/usr/bin/env python3
"""
Configuration Management for Video Comparator
Centralizes all constants and configurable parameters
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, Any
from pathlib import Path
import json
import os


# Resolve the project root once. This file lives at the repo root, so its parent
# directory is the project root — derive all default output locations from it
# instead of hardcoding the original developer's home directory.
PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"


def _default_reports_dir() -> str:
    """Return the configured reports directory, honoring VIDEO_COMPARATOR_REPORTS_DIR."""
    override = os.environ.get("VIDEO_COMPARATOR_REPORTS_DIR")
    return str(Path(override).expanduser()) if override else str(DEFAULT_REPORTS_DIR)


def _default_output_path(name: str) -> str:
    return str(Path(_default_reports_dir()) / name)


# ==================== CONSTANTS ====================

# Scene Detection Thresholds
DARK_SCENE_THRESHOLD = 50  # Average brightness below this is considered dark
BRIGHT_SCENE_THRESHOLD = 200  # Average brightness above this is considered bright
SHADOW_PIXEL_THRESHOLD = 30  # Pixels below this are considered shadows
HIGHLIGHT_PIXEL_THRESHOLD = 220  # Pixels above this are considered highlights

# Artifact Detection Thresholds
BANDING_GRADIENT_THRESHOLD = 5  # Gradient jump threshold for banding detection
BLOCKING_PATTERN_SIZE = 8  # DCT block size for blocking detection

# Quality Score Thresholds
BLACK_CRUSH_LOW_VARIANCE = 5  # Shadow variance below this indicates black crush
BLACK_CRUSH_MEDIUM_VARIANCE = 15  # Shadow variance threshold for medium risk
CLIPPING_HIGH_RATIO = 0.05  # Clipped pixels ratio for high risk
CLIPPING_MEDIUM_RATIO = 0.01  # Clipped pixels ratio for medium risk

# Motion Detection
MOTION_HIGH_THRESHOLD = 15  # Average motion above this is high complexity
MOTION_MEDIUM_THRESHOLD = 8  # Average motion above this is medium complexity

# Sharpness Benchmarks (for 4K)
SHARPNESS_EXCELLENT = 150  # Excellent sharpness for 4K
SHARPNESS_GOOD = 100  # Good sharpness for 4K
SHARPNESS_ACCEPTABLE = 50  # Acceptable sharpness for 4K

# Sharpness CPU-path downscaling. Anything taller than QHD (1440p) or wider
# than 2560px is downscaled to 1080p before running the Laplacian-variance
# sharpness calc, since a 4K Laplacian dominates the runtime budget without
# changing the relative ordering between two videos.
SHARPNESS_DOWNSCALE_TRIGGER_HEIGHT = 1440  # rows
SHARPNESS_DOWNSCALE_TRIGGER_WIDTH = 2560   # cols
SHARPNESS_DOWNSCALE_TARGET_HEIGHT = 1080
SHARPNESS_DOWNSCALE_TARGET_WIDTH = 1920
# Small kernel to denoise speckle without smoothing real edges.
SHARPNESS_DENOISE_KERNEL_SIZE = (3, 3)

# Bitrate Benchmarks (Mbps for 4K)
BITRATE_EXCELLENT = 40  # Excellent bitrate for 4K
BITRATE_GOOD = 20  # Good bitrate for 4K
BITRATE_ACCEPTABLE = 10  # Acceptable bitrate for 4K

# Comparison Thresholds
SHARPNESS_DIFFERENCE_THRESHOLD = 1.1  # 10% difference to declare winner
BITRATE_DIFFERENCE_THRESHOLD = 1.15  # 15% difference to declare winner

# Sampling Defaults
DEFAULT_SHARPNESS_SAMPLES = 15
DEFAULT_DYNAMIC_RANGE_SAMPLES = 10
DEFAULT_ARTIFACT_SAMPLES = 10
DEFAULT_COLOR_SAMPLES = 10
DEFAULT_DARK_SCENE_SAMPLES = 8
DEFAULT_BRIGHT_SCENE_SAMPLES = 8
DEFAULT_MOTION_SAMPLES = 5  # OPTIMIZED: Reduced from 15 for 3x speedup

# Performance Settings
MAX_WORKERS = 7  # Number of parallel analysis threads
FRAME_SEEK_TIMEOUT = 30  # Seconds to wait for frame seek operation
ANALYSIS_TIMEOUT = 3600  # Seconds (1 hour) max for entire analysis

# Cache Settings
CACHE_ENABLED = True
CACHE_DIR = ".video_comparator_cache"
CACHE_MAX_SIZE_MB = 500  # Maximum cache size in MB
CACHE_EXPIRY_DAYS = 30  # Cache entries older than this are deleted

# Supported Video Extensions
SUPPORTED_VIDEO_EXTENSIONS = {
    '.mkv', '.mp4', '.avi', '.mov', '.m2ts', '.ts', 
    '.webm', '.flv', '.wmv', '.mpg', '.mpeg'
}

# HDR Format Hierarchy (for scoring)
# 🏆 TOP MOST: DV FEL > DV MEL > DV (5/8) > HDR10+
# ✨ MID TIER: HDR10
# 📺 BROADCAST: HLG
# 🗂️ LOW/RARE: PQ10, Technicolor HDR
HDR_FORMAT_SCORES = {
    # Dolby Vision variants (20 points max)
    'Dolby Vision FEL': 20,      # Profile 7 FEL - Best
    'dvhe.07': 20,               # Profile 7 identifier
    'Dolby Vision MEL': 19,      # Profile 7 MEL
    'Dolby Vision': 18,          # Profile 5/8.x
    'dvhe.05': 18,               # Profile 5 identifier
    'dvhe.08': 18,               # Profile 8 identifier
    # HDR10+ (17 points)
    'HDR10+': 17,
    'HDR10+ Profile A': 17,
    'HDR10+ Profile B': 17,
    # HDR10 (15 points)
    'HDR10': 15,
    'SMPTE ST 2086': 15,         # HDR10 metadata standard
    # Broadcast HDR (12 points)
    'HLG': 12,
    # Low tier / Rare formats (10 points)
    'PQ10': 10,
    'PQ': 10,
    'Technicolor HDR': 10,
    'SL-HDR1': 10,
    'SL-HDR2': 10,
    'SL-HDR3': 10,
    # SDR (8 points)
    'SDR': 8,
    None: 5
}

HDR_FORMAT_HIERARCHY = {
    # Dolby Vision variants (highest priority)
    'Dolby Vision FEL': 10,      # Profile 7 FEL - Best
    'dvhe.07': 10,
    'Dolby Vision MEL': 9,       # Profile 7 MEL
    'Dolby Vision': 8,           # Profile 5/8.x
    'dvhe.05': 8,
    'dvhe.08': 8,
    # HDR10+ 
    'HDR10+': 7,
    'HDR10+ Profile A': 7,
    'HDR10+ Profile B': 7,
    # HDR10
    'HDR10': 5,
    'SMPTE ST 2086': 5,
    # Broadcast
    'HLG': 4,
    # Low tier
    'PQ10': 3,
    'PQ': 3,
    'Technicolor HDR': 2,
    'SL-HDR1': 2,
    'SL-HDR2': 2,
    'SL-HDR3': 2,
    # SDR
    'SDR': 0,
    None: 0
}

# Color Space Hierarchy
COLOR_SPACE_HIERARCHY = {
    'BT.2020': 3,
    'DCI P3': 2,
    'BT.709': 1,
    'BT.601': 0
}

# Audio Codec Scores
AUDIO_CODEC_SCORES = {
    'Atmos': 50,
    'TrueHD': 50,
    'DTS-HD': 45,
    'DTS:X': 45,
    'DTS-MA': 45,
    'DTS': 35,
    'AC-3': 30,
    'E-AC-3': 30,
    'DD+': 30,
    'AAC': 20,
}


@dataclass
class VideoAnalysisConfig:
    """Configuration for video analysis parameters"""
    
    # Sampling configuration - OPTIMIZED for speed
    sharpness_samples: int = 10  # OPTIMIZED: Reduced from 20
    dynamic_range_samples: int = 10  # OPTIMIZED: Reduced from 15
    artifact_samples: int = DEFAULT_ARTIFACT_SAMPLES
    color_samples: int = DEFAULT_COLOR_SAMPLES
    dark_scene_samples: int = DEFAULT_DARK_SCENE_SAMPLES
    bright_scene_samples: int = DEFAULT_BRIGHT_SCENE_SAMPLES
    motion_samples: int = DEFAULT_MOTION_SAMPLES
    
    # Smart sampling settings
    enable_smart_sampling: bool = True  # Use scene-aware sampling
    skip_intro_seconds: float = 120.0   # Skip first 2 minutes (logos/intros)
    skip_credits_seconds: float = 120.0 # Skip last 2 minutes (credits)
    enable_video_alignment: bool = True # Align videos before comparison (FAST - auto-detects if needed)
    
    # Adaptive sampling (NEW - auto-adjusts samples based on video length)
    enable_adaptive_sampling: bool = True
    samples_per_hour: int = 25      # Base rate: 25 frames per hour
    min_samples: int = 15           # Minimum for short videos (< 30min)
    max_samples: int = 100          # Maximum for very long videos (4+ hours)
    
    # Enhanced comparator sample count
    sample_count: int = 30          # Number of frame samples for enhanced comparison

    # Precision-first controls
    precision_mode: bool = True     # Prefer conservative confidence + stability weighting
    random_seed: Optional[int] = None  # If set, makes sampling/processing deterministic
    min_alignment_confidence: float = 0.75  # Below this, reduce confidence / relax hard rules
    require_alignment_for_hard_rules: bool = True  # Gate hard rules if alignment is weak
    confidence_calibration: bool = True  # Apply alignment/sample adequacy calibration
    precision_bias_strength: float = 0.6  # 0-1: how strongly stability impacts confidence
    enable_audio_tiebreaker: bool = True  # Allow audio metadata to break unresolved ties
    audio_tiebreak_min_gap: float = 12.0  # Minimum audio score gap to trigger tie-break
    enable_streaming: bool = True  # Streaming frame processing (no cache, memory-efficient)
    auto_adjust_samples: bool = True  # Increase samples if adequacy is low
    min_sample_adequacy: float = 0.8  # If below this, bump samples toward target
    
    # Performance optimizations
    sparse_candidate_stride: int = 2000  # Analyze every Nth frame for candidates (faster)
    cache_memory_limit_mb: int = 500     # Stop frame caching if exceeds this
    enable_progressive_reporting: bool = True  # Show real-time progress during analysis
    
    # Neural IQA tiebreaker (for edge cases when scores are close)
    enable_neural_iqa_tiebreaker: bool = True  # Use NIMA when scores are within threshold
    neural_iqa_threshold_pct: float = 5.0     # Activate if score diff < 5%
    
    # Same-source mode (optimized for comparing same movie in different formats)
    same_source_mode: bool = False            # Enable for same movie comparisons (HDR vs SDR)
    same_source_samples: int = 40             # Fewer samples needed for same content
    skip_alignment_for_same_source: bool = True  # No need to align identical content
    
    # Scoring weights (adjustable for different comparison types)
    weight_hdr_implementation: float = 0.25   # HDR grading quality weight
    weight_perceptual_quality: float = 0.50   # Visual quality (sharpness, detail) weight
    weight_technical_specs: float = 0.25      # Format/metadata weight
    
    # GPU memory management (for RTX 3050 Ti and similar 4GB cards)
    gpu_vram_total_mb: int = 4096             # Total VRAM (auto-detected if possible)
    gpu_vram_usage_fraction: float = 0.85     # Use 85% of VRAM for best performance
    gpu_max_batch_size: int = 12              # Larger batches for faster processing
    gpu_analysis_resolution: int = 1080       # Downscale to 1080p for analysis (saves VRAM)
    
    # Performance settings
    max_workers: int = MAX_WORKERS
    enable_parallel: bool = True
    frame_seek_timeout: int = FRAME_SEEK_TIMEOUT
    analysis_timeout: int = ANALYSIS_TIMEOUT
    
    # Cache settings
    cache_enabled: bool = CACHE_ENABLED
    cache_dir: str = CACHE_DIR
    cache_max_size_mb: int = CACHE_MAX_SIZE_MB
    cache_expiry_days: int = CACHE_EXPIRY_DAYS
    
    # Output settings - default to <project>/reports/, overridable via
    # the VIDEO_COMPARATOR_REPORTS_DIR environment variable.
    output_json: str = field(default_factory=lambda: _default_output_path("comparison_report.json"))
    output_text: str = field(default_factory=lambda: _default_output_path("comparison_report.txt"))
    output_html: str = field(default_factory=lambda: _default_output_path("comparison_report.html"))
    generate_html_report: bool = True
    verbose: bool = True
    
    # Logging settings
    log_level: str = "INFO"  # DEBUG, INFO, WARNING, ERROR
    log_to_file: bool = False
    log_file: str = "video_comparator.log"
    
    # VMAF settings (Phase 4)
    enable_vmaf: bool = True  # Re-enabled for Phase 9
    vmaf_model: str = ""  # Empty string uses default model
    vmaf_threads: int = 8  # Threads for VMAF calculation (increased for speed)
    vmaf_subsample: int = 10  # Subsample factor (10=every 10th frame for speed)
    
    # GPU settings (Phase 5)
    enable_gpu: bool = True  # Try to use GPU if available (auto-fallback to CPU)
    gpu_device_id: int = 0  # GPU device to use (for multi-GPU systems)
    gpu_batch_size: int = 10  # Frames to process in one batch
    
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary"""
        return {
            'sharpness_samples': self.sharpness_samples,
            'dynamic_range_samples': self.dynamic_range_samples,
            'artifact_samples': self.artifact_samples,
            'color_samples': self.color_samples,
            'dark_scene_samples': self.dark_scene_samples,
            'bright_scene_samples': self.bright_scene_samples,
            'motion_samples': self.motion_samples,
            'max_workers': self.max_workers,
            'enable_parallel': self.enable_parallel,
            'cache_enabled': self.cache_enabled,
            'output_json': self.output_json,
            'output_text': self.output_text,
            'verbose': self.verbose,
            'log_level': self.log_level,
            'enable_vmaf': self.enable_vmaf,
            'enable_gpu': self.enable_gpu,
            'enable_smart_sampling': self.enable_smart_sampling,
            'skip_intro_seconds': self.skip_intro_seconds,
            'skip_credits_seconds': self.skip_credits_seconds,
            'enable_video_alignment': self.enable_video_alignment,
            'precision_mode': self.precision_mode,
            'random_seed': self.random_seed,
            'min_alignment_confidence': self.min_alignment_confidence,
            'require_alignment_for_hard_rules': self.require_alignment_for_hard_rules,
            'confidence_calibration': self.confidence_calibration,
            'precision_bias_strength': self.precision_bias_strength,
            'enable_audio_tiebreaker': self.enable_audio_tiebreaker,
            'audio_tiebreak_min_gap': self.audio_tiebreak_min_gap,
            'enable_streaming': self.enable_streaming,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'VideoAnalysisConfig':
        """Create config from dictionary"""
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
    
    @classmethod
    def from_file(cls, filepath: Path) -> 'VideoAnalysisConfig':
        """Load configuration from JSON file"""
        with open(filepath, 'r') as f:
            data = json.load(f)
        return cls.from_dict(data)
    
    def save_to_file(self, filepath: Path) -> None:
        """Save configuration to JSON file"""
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)


# Default configuration instance
DEFAULT_CONFIG = VideoAnalysisConfig()


def get_fast_config() -> VideoAnalysisConfig:
    """Get configuration optimized for speed - good for 4K"""
    return VideoAnalysisConfig(
        sharpness_samples=5,
        dynamic_range_samples=5,
        artifact_samples=5,
        color_samples=5,
        dark_scene_samples=3,
        bright_scene_samples=3,
        motion_samples=5,
        max_workers=7,
        enable_parallel=True,
        
        # Reduce adaptive sampling for speed
        enable_adaptive_sampling=False,  # Use fixed sample counts
        enable_smart_sampling=True,      # Keep smart sampling for quality
        enable_video_alignment=False,    # Skip alignment for speed
    )


def get_accurate_config() -> VideoAnalysisConfig:
    """Get configuration optimized for accuracy"""
    return VideoAnalysisConfig(
        sharpness_samples=20,
        dynamic_range_samples=15,
        artifact_samples=15,
        color_samples=15,
        dark_scene_samples=10,
        bright_scene_samples=10,
        motion_samples=20,
        max_workers=7,
        enable_parallel=True,
        
        # More evidence, not less: the enhanced comparison sizes its sample from sample_count and
        # samples_per_hour (the per-category counts above only drive the legacy fast path). These
        # used to be BELOW the default (15 / hour, capped at 50), which made "Accurate" the least
        # thorough preset on a long film.
        enable_adaptive_sampling=True,
        sample_count=60,       # same as the CLI's --accurate; the GUI slider's maximum
        samples_per_hour=40,   # default 25
        min_samples=30,        # default 15
        max_samples=120,       # default 100
    )


def get_ultra_fast_config() -> VideoAnalysisConfig:
    """Get configuration optimized for maximum speed - ideal for 4K video"""
    return VideoAnalysisConfig(
        # Minimal samples for speed
        sharpness_samples=3,
        dynamic_range_samples=3,
        artifact_samples=3,
        color_samples=3,
        dark_scene_samples=2,
        bright_scene_samples=2,
        motion_samples=3,
        
        # Performance settings
        max_workers=7,
        enable_parallel=True,
        
        # DISABLE adaptive sampling to use fixed low counts
        enable_adaptive_sampling=False,
        
        # Reduce smart sampling overhead
        enable_smart_sampling=False,  # Skip scene detection for speed
        enable_video_alignment=False,  # Skip alignment for speed
        
        # Faster cache settings
        cache_memory_limit_mb=200,
        enable_progressive_reporting=True,
    )


def get_same_source_config() -> VideoAnalysisConfig:
    """
    Get configuration optimized for same-movie comparisons (HDR vs SDR).
    
    Optimized for RTX 3050 Ti (4GB VRAM):
    - Fewer samples (same content, focus on format differences)
    - Higher weight on HDR implementation quality
    - Skip alignment (same movie = same frame structure)
    - GPU memory management for 4GB VRAM
    """
    return VideoAnalysisConfig(
        # Same-source optimizations
        same_source_mode=True,
        same_source_samples=40,
        skip_alignment_for_same_source=True,
        
        # HDR-focused scoring weights
        weight_hdr_implementation=0.35,  # 35% on HDR grading quality
        weight_perceptual_quality=0.45,  # 45% on visual quality
        weight_technical_specs=0.20,     # Only 20% on specs (format isn't everything)
        
        # Reduced samples for same content
        sharpness_samples=10,
        dynamic_range_samples=8,
        artifact_samples=8,
        color_samples=8,
        dark_scene_samples=5,
        bright_scene_samples=5,
        motion_samples=5,
        
        # GPU memory management for 4GB VRAM
        gpu_vram_total_mb=4096,
        gpu_vram_usage_fraction=0.6,  # Use 60% = 2.4GB
        gpu_max_batch_size=8,
        gpu_analysis_resolution=1080,  # Downscale to 1080p for analysis
        
        # Performance
        max_workers=6,
        enable_parallel=True,
        enable_smart_sampling=True,
        enable_adaptive_sampling=False,  # Fixed sample count in same-source mode
    )
