# =============================================================================
# VIDEO COMPARATOR CONFIGURATION
# =============================================================================
# This file contains all configurable parameters for the video comparison system.
# Modify these values to tune the behavior of the comparison algorithms.
#
# Configuration is loaded from config.yaml if present, otherwise defaults are used.
# =============================================================================

import copy
import yaml
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import logging

logger = logging.getLogger('video_comparator.config_manager')

CONFIG_FILENAME = 'config.yaml'

# =============================================================================
# DEFAULT CONFIGURATION VALUES
# =============================================================================

DEFAULT_CONFIG = {
    # -------------------------------------------------------------------------
    # AXIS SCORING CONFIGURATION
    # -------------------------------------------------------------------------
    'axis_scoring': {
        # Per-axis k values for exponential decay: score = evidence * exp(-penalty/k)
        # Higher k = more penalty tolerance, Lower k = stricter penalties
        'k_values': {
            'blur': 15.0,          # Blur detection penalty decay
            'noise': 12.0,         # Noise detection penalty decay
            'compression': 20.0,   # Compression artifacts penalty decay
            'color_shift': 18.0,   # Color accuracy penalty decay
            'temporal': 25.0,      # Motion/temporal issues penalty decay
            'grain': 10.0,         # Film grain analysis penalty decay
            'perceptual': 22.0,    # Neural IQA penalty decay
        },
        
        # Evidence thresholds
        'min_evidence_threshold': 5.0,    # Below this, axis is auto-disabled
        'evidence_scale_factor': 1.0,      # Global evidence multiplier
        
        # Axis weights for final score calculation
        'axis_weights': {
            'blur': 1.0,
            'noise': 1.0,
            'compression': 1.2,    # Compression slightly more important
            'color_shift': 1.0,
            'temporal': 0.9,
            'grain': 0.8,
            'perceptual': 1.1,
        },
    },
    
    # -------------------------------------------------------------------------
    # CONFIDENCE CALCULATION
    # -------------------------------------------------------------------------
    'confidence': {
        'max_without_5_wins': 0.80,       # Cap confidence at 80% without 5+ axis wins
        'resolution_dampen_factor': 0.85,  # Dampen confidence when resolution differs
        'min_confidence': 0.0,
        'max_confidence': 100.0,
        
        # Tiered winner thresholds
        'winner_tiers': {
            'clear': 75.0,      # >= 75% = "Clear Winner"
            'moderate': 60.0,   # >= 60% = "Moderate Winner"
            'marginal': 50.0,   # >= 50% = "Marginal Winner"
        },
    },
    
    # -------------------------------------------------------------------------
    # HDR / DOLBY VISION CONFIGURATION
    # -------------------------------------------------------------------------
    'hdr': {
        # DV Profile detection
        'valid_dv_profiles': [5, 7, 8],
        'fake_dv_indicators': ['Fake', 'Invalid', 'Missing RPU'],
        
        # HDR metadata thresholds
        'min_max_cll': 100,        # Minimum MaxCLL for valid HDR
        'min_max_fall': 50,        # Minimum MaxFALL for valid HDR
        
        # Tonemapping detection
        'suspicious_nits_threshold': 100,  # Below this in HDR is suspicious
        
        # Penalties for HDR issues
        'penalties': {
            'fake_dv': 30.0,
            'partial_dv': 15.0,
            'missing_metadata': 10.0,
            'inconsistent_metadata': 8.0,
        },
    },
    
    # -------------------------------------------------------------------------
    # FRAME EXTRACTION & SAMPLING
    # -------------------------------------------------------------------------
    'frame_extraction': {
        'default_frame_count': 20,        # Number of frames to extract
        'max_frame_count': 100,           # Maximum frames for detailed analysis
        'min_frame_count': 5,             # Minimum frames required
        
        # Scene-based sampling
        'scene_detection_threshold': 30.0,  # Threshold for scene change detection
        'min_scene_frames': 2,              # Minimum frames per scene
        'max_scene_frames': 5,              # Maximum frames per scene
        
        # Frame quality requirements
        'min_frame_variance': 100,        # Skip frames with less variance (black frames)
        'edge_skip_percent': 2.0,         # Skip first/last X% of video
        
        # Extraction settings
        'jpeg_quality': 95,               # Quality for saved frames
        'resize_for_analysis': None,      # Resize before analysis (None = original)
    },
    
    # -------------------------------------------------------------------------
    # METRIC THRESHOLDS
    # -------------------------------------------------------------------------
    'metrics': {
        # Blur detection (Laplacian variance)
        'blur': {
            'sharp_threshold': 500.0,     # Above this is considered sharp
            'blurry_threshold': 100.0,    # Below this is considered blurry
            'difference_threshold': 50.0,  # Significant difference
        },
        
        # Noise detection
        'noise': {
            'clean_threshold': 5.0,       # Below this is considered clean
            'noisy_threshold': 15.0,      # Above this is considered noisy
            'difference_threshold': 3.0,
        },
        
        # Compression artifacts
        'compression': {
            'blockiness_threshold': 0.1,
            'ringing_threshold': 0.05,
            'banding_threshold': 0.1,
        },
        
        # Color accuracy
        'color': {
            'delta_e_good': 3.0,          # Below = good color match
            'delta_e_bad': 10.0,          # Above = poor color match
            'saturation_diff_threshold': 0.1,
        },
        
        # Temporal (motion)
        'temporal': {
            'frame_drop_threshold': 0.5,
            'judder_threshold': 0.3,
            'motion_blur_threshold': 0.4,
        },
        
        # Film grain
        'grain': {
            'grain_present_threshold': 0.1,
            'grain_preserved_ratio': 0.8,  # Ratio of grain preserved
            'excessive_grain_threshold': 0.5,
        },
        
        # Perceptual (NIMA/Neural)
        'perceptual': {
            'good_score': 6.0,            # NIMA score above = good
            'bad_score': 4.0,             # NIMA score below = bad
            'difference_threshold': 0.5,
        },
    },
    
    # -------------------------------------------------------------------------
    # PERFORMANCE SETTINGS
    # -------------------------------------------------------------------------
    'performance': {
        # Threading
        'max_workers': None,              # None = auto-detect (CPU count)
        'use_multiprocessing': True,
        
        # GPU acceleration
        'enable_gpu': True,               # Use GPU if available
        'gpu_device': 0,                  # GPU device index
        'gpu_memory_limit': None,         # Limit GPU memory (MB), None = auto
        
        # Caching
        'enable_frame_cache': True,
        'cache_max_frames': 1000,         # Maximum frames in memory cache
        'cache_dir': None,                # Directory for disk cache (None = temp)
        
        # Batch processing
        'batch_size': 10,                 # Frames per batch
        'prefetch_batches': 2,            # Batches to prefetch
        
        # Memory management
        'max_memory_percent': 80,         # Max memory usage before clearing cache
        'streaming_threshold_mb': 500,    # Use streaming for videos > this size
    },
    
    # -------------------------------------------------------------------------
    # REPORTING
    # -------------------------------------------------------------------------
    'reporting': {
        # Output formats
        'generate_json': True,
        'generate_txt': True,
        'generate_html': True,
        
        # HTML report settings
        'html_include_thumbnails': True,
        'thumbnail_count': 5,
        'thumbnail_width': 320,
        
        # Detail level
        'include_frame_details': False,   # Per-frame breakdown
        'include_timing_stats': True,
        'include_axis_details': True,
        
        # File naming
        'report_prefix': 'comparison',
        'timestamp_format': '%Y%m%d_%H%M%S',
    },
    
    # -------------------------------------------------------------------------
    # LOGGING
    # -------------------------------------------------------------------------
    'logging': {
        'console_level': 'INFO',          # DEBUG, INFO, WARNING, ERROR
        'file_level': 'DEBUG',
        'log_dir': 'logs',
        'max_log_size_mb': 10,
        'backup_count': 5,
        
        # Module-specific levels
        'module_levels': {
            'frame_extractor': 'INFO',
            'axis_scoring': 'INFO',
            'neural_iqa': 'WARNING',
        },
    },
    
    # -------------------------------------------------------------------------
    # PROGRESSIVE RESULTS
    # -------------------------------------------------------------------------
    'progressive': {
        'enable': True,
        'checkpoints': [25, 50, 75, 100],  # Percent checkpoints for updates
        'early_winner_threshold': 70.0,     # Confidence to declare early winner
        'min_frames_for_early': 10,         # Minimum frames before early prediction
    },
    
    # -------------------------------------------------------------------------
    # NEURAL IQA / ML SETTINGS
    # -------------------------------------------------------------------------
    'neural': {
        'enable_nima': True,
        'enable_clip': False,             # CLIP-based assessment
        'nima_model': 'mobilenet',        # mobilenet, vgg16, inception
        'clip_model': 'ViT-B/32',
        'batch_size': 8,
        
        # Quality prompts for CLIP
        'clip_prompts': {
            'positive': [
                "a high quality image",
                "sharp and clear image",
                "well exposed photograph",
            ],
            'negative': [
                "a low quality image",
                "blurry image",
                "compressed artifact image",
            ],
        },
    },
}


# =============================================================================
# CONFIGURATION CLASS
# =============================================================================

@dataclass
class VideoComparatorConfig:
    """
    Configuration container with dot-notation access and validation.
    """
    _config: Dict[str, Any] = field(default_factory=dict)
    _config_file: Optional[Path] = None
    
    def __post_init__(self):
        if not self._config:
            self._config = copy.deepcopy(DEFAULT_CONFIG)
    
    def __getattr__(self, name: str) -> Any:
        if name.startswith('_'):
            return super().__getattribute__(name)
        
        if name in self._config:
            value = self._config[name]
            if isinstance(value, dict):
                return ConfigSection(value)
            return value
        
        raise AttributeError(f"Config has no attribute '{name}'")
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get a config value with dot notation support (e.g., 'axis_scoring.k_values.blur')"""
        keys = key.split('.')
        value = self._config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    def set(self, key: str, value: Any):
        """Set a config value with dot notation support"""
        keys = key.split('.')
        config = self._config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary"""
        return self._config.copy()
    
    def save(self, path: str = None):
        """Save configuration to YAML file"""
        if path is None:
            path = self._config_file or Path(__file__).parent / CONFIG_FILENAME
        
        path = Path(path)
        with open(path, 'w') as f:
            yaml.dump(self._config, f, default_flow_style=False, sort_keys=False)
        
        logger.info(f"Configuration saved to {path}")
    
    @classmethod
    def load(cls, path: str = None) -> 'VideoComparatorConfig':
        """Load configuration from YAML file"""
        if path is None:
            path = Path(__file__).parent / CONFIG_FILENAME
        else:
            path = Path(path)
        
        import copy
        config = copy.deepcopy(DEFAULT_CONFIG)
        
        if path.exists():
            with open(path, 'r') as f:
                user_config = yaml.safe_load(f) or {}
            
            # Deep merge user config with defaults
            config = deep_merge(config, user_config)
            logger.info(f"Configuration loaded from {path}")
        else:
            logger.info("No config.yaml found, using defaults")
        
        instance = cls(_config=config, _config_file=path)
        return instance


class ConfigSection:
    """Helper class for dot-notation access to config sections"""
    
    def __init__(self, data: Dict[str, Any]):
        self._data = data
    
    def __getattr__(self, name: str) -> Any:
        if name.startswith('_'):
            return super().__getattribute__(name)
        
        if name in self._data:
            value = self._data[name]
            if isinstance(value, dict):
                return ConfigSection(value)
            return value
        
        raise AttributeError(f"Config section has no attribute '{name}'")
    
    def __getitem__(self, key: str) -> Any:
        return self._data[key]
    
    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)
    
    def items(self):
        return self._data.items()
    
    def keys(self):
        return self._data.keys()
    
    def values(self):
        return self._data.values()
    
    def to_dict(self) -> Dict[str, Any]:
        return self._data.copy()


def deep_merge(base: Dict, override: Dict) -> Dict:
    """Deep merge two dictionaries, with override taking precedence"""
    result = base.copy()
    
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    
    return result


# =============================================================================
# GLOBAL CONFIG INSTANCE
# =============================================================================

_global_config: Optional[VideoComparatorConfig] = None


def get_config() -> VideoComparatorConfig:
    """Get the global configuration instance"""
    global _global_config
    
    if _global_config is None:
        _global_config = VideoComparatorConfig.load()
    
    return _global_config


def reload_config(path: str = None):
    """Reload configuration from file"""
    global _global_config
    _global_config = VideoComparatorConfig.load(path)
    return _global_config


def save_default_config(path: str = None):
    """Save the default configuration to a YAML file"""
    if path is None:
        path = Path(__file__).parent / CONFIG_FILENAME
    
    with open(path, 'w') as f:
        yaml.dump(DEFAULT_CONFIG, f, default_flow_style=False, sort_keys=False)
    
    print(f"Default configuration saved to {path}")


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def get_k_value(axis: str) -> float:
    """Get the k value for a specific axis"""
    return get_config().get(f'axis_scoring.k_values.{axis}', 15.0)


def get_metric_threshold(category: str, threshold_name: str) -> float:
    """Get a metric threshold value"""
    return get_config().get(f'metrics.{category}.{threshold_name}', 0.0)


def get_performance_setting(setting: str) -> Any:
    """Get a performance setting"""
    return get_config().get(f'performance.{setting}')


def is_gpu_enabled() -> bool:
    """Check if GPU is enabled in config"""
    return get_config().get('performance.enable_gpu', True)


def get_log_level(module: str = None) -> str:
    """Get log level for a module"""
    if module:
        level = get_config().get(f'logging.module_levels.{module}')
        if level:
            return level
    return get_config().get('logging.console_level', 'INFO')


# =============================================================================
# MAIN - Generate default config file
# =============================================================================

if __name__ == '__main__':
    save_default_config()
    print("\nConfiguration structure:")
    config = get_config()
    
    # Print some example accesses
    print(f"\nBlur k-value: {config.axis_scoring.k_values['blur']}")
    print(f"Max confidence: {config.confidence.max_confidence}")
    print(f"Enable GPU: {config.performance.enable_gpu}")
    print(f"Log level: {config.logging.console_level}")
