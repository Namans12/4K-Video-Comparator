#!/usr/bin/env python3
"""
Neural Image Quality Assessment (Neural IQA)
Lightweight NIMA integration for edge cases where PIQE/BRISQUE scores are close.

Uses PyIQA library with NIMA (Neural Image Assessment) model.
Only activated when score difference is within threshold.

Key Features:
- NIMA aesthetic quality scoring (1-10 scale)
- CLIP-based semantic quality assessment (NEW)
- GPU accelerated (uses your RTX 3050 Ti)
- Lazy loading (model loaded only when needed)
- Batch processing for efficiency
- Edge case tiebreaker

Performance:
- Model size: ~150MB (NIMA), ~400MB (CLIP)
- First load: 2-3 seconds
- Per-frame inference: ~50ms on GPU
- Per-video (30 frames): ~1.5s

Usage:
    neural_iqa = NeuralIQA(device='cuda')
    score = neural_iqa.score_video(frames)  # Returns 1-10 score
    
    # CLIP-based assessment
    clip_iqa = CLIPQualityAssessor(device='cuda')
    quality = clip_iqa.assess_quality(frame)
"""

import runtime_bootstrap  # noqa: F401  (MUST be first: loads torch before numpy/cv2/scipy)
import os
import logging
from typing import List, Optional, Dict, Any, Tuple
from pathlib import Path

# Windows workaround: allow coexistence of OpenMP runtimes used by NumPy/torch stacks.
if os.name == 'nt':
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

# torch is preloaded (before numpy) by runtime_bootstrap to avoid shm.dll/OpenMP loader conflicts.
import sys as _sys
_TORCH_BOOTSTRAP = _sys.modules.get("torch")

import numpy as np


# =============================================================================
# CLIP QUALITY PROMPTS - Used for semantic quality assessment
# =============================================================================

DEFAULT_QUALITY_PROMPTS = {
    'positive': [
        "a high quality image with excellent detail",
        "a sharp and clear photograph",
        "a well-exposed image with good contrast",
        "a professionally captured image",
        "an image with natural colors and good saturation",
        "a crisp image without blur or artifacts",
    ],
    'negative': [
        "a low quality image with poor detail",
        "a blurry and unclear photograph",
        "a poorly exposed image with bad contrast",
        "an amateur captured image with issues",
        "an image with unnatural colors",
        "a compressed image with visible artifacts",
        "a noisy image with grain",
        "an image with banding artifacts",
    ],
    'artifact_specific': [
        ("compression artifacts visible", "clean without compression"),
        ("blocky macroblocking artifacts", "smooth gradients"),
        ("color banding visible", "smooth color transitions"),
        ("mosquito noise around edges", "clean sharp edges"),
        ("ringing artifacts", "natural edge transitions"),
    ]
}


# =============================================================================
# HELPERS: weight cache location + CLIP backend resolution
# =============================================================================

def _pyiqa_cache_dir() -> str:
    """Directory where pyiqa stores downloaded weights (follows TORCH_HOME / torch hub dir)."""
    try:
        from pyiqa.utils.download_util import DEFAULT_CACHE_DIR
        return str(DEFAULT_CACHE_DIR)
    except Exception:
        torch_home = os.environ.get('TORCH_HOME') or os.path.join(
            os.path.expanduser('~'), '.cache', 'torch')
        return os.path.join(torch_home, 'hub', 'pyiqa')


def to_open_clip_name(model_name: str) -> str:
    """
    Map an OpenAI-CLIP model name to the open_clip architecture name.

    'ViT-B/32' -> 'ViT-B-32', 'ViT-L/14@336px' -> 'ViT-L-14-336', 'RN50x4' -> 'RN50x4'.
    """
    name = model_name.strip().replace('@', '-').replace('/', '-')
    if name.endswith('px'):
        name = name[:-2]
    return name


def resolve_clip_backend() -> Tuple[Optional[str], Optional[Any]]:
    """
    Find an installed CLIP implementation.

    Order: (1) the ``clip`` module (PyPI ``openai-clip``), (2) ``open_clip``
    (PyPI ``open-clip-torch``). Returns ``(backend_name, module)`` or ``(None, None)``.
    An unrelated package that happens to be called ``clip`` (no load/tokenize) is skipped.
    """
    import importlib

    try:
        clip_mod = importlib.import_module('clip')
        if callable(getattr(clip_mod, 'load', None)) and callable(getattr(clip_mod, 'tokenize', None)):
            return 'clip', clip_mod
    except Exception:
        pass
    try:
        oc_mod = importlib.import_module('open_clip')
        if callable(getattr(oc_mod, 'create_model_and_transforms', None)):
            return 'open_clip', oc_mod
    except Exception:
        pass
    return None, None



class NeuralIQA:
    """
    Neural Image Quality Assessment using NIMA model.
    
    NIMA (Neural Image Assessment) predicts aesthetic quality scores
    on a 1-10 scale, trained on AVA dataset with 250k+ images rated
    by humans for aesthetic quality.
    
    This is used as a tiebreaker when PIQE/BRISQUE scores are close.
    """
    
    def __init__(
        self,
        device: str = 'cuda',
        logger: Optional[logging.Logger] = None,
        model_name: str = 'nima'
    ):
        """
        Initialize Neural IQA.
        
        Args:
            device: 'cuda' or 'cpu'
            logger: Optional logger
            model_name: PyIQA model name ('nima', 'musiq', 'clipiqa')
        """
        self.logger = logger or logging.getLogger(__name__)
        self.model_name = model_name
        self.model = None
        self._initialized = False

        # Torch is an optional dependency; keep import lazy/optional so the rest of the app
        # can run without crashing when Neural IQA isn't used.
        self._torch = _TORCH_BOOTSTRAP
        if self._torch is None:
            try:
                import torch as _torch
                self._torch = _torch
            except Exception:
                self._torch = None
        
        # Determine device
        if device == 'cuda' and self._torch is not None and self._torch.cuda.is_available():
            self.device = 'cuda'
            self.logger.info(f"🧠 Neural IQA: Using GPU ({self._torch.cuda.get_device_name(0)})")
        else:
            self.device = 'cpu'
            self.logger.info("🧠 Neural IQA: Using CPU")
    
    def _ensure_initialized(self) -> bool:
        """Lazy load model on first use."""
        if self._initialized:
            return self.model is not None
        
        self._initialized = True
        
        try:
            if self._torch is None:
                self.logger.warning("⚠️ PyTorch unavailable. Neural IQA disabled (install/fix torch to enable).")
                return False
            
            import contextlib
            import pyiqa

            cache_dir = _pyiqa_cache_dir()
            self.logger.info(
                f"🧠 Loading Neural IQA model '{self.model_name}' on {self.device} "
                f"(weights are downloaded on first use to: {cache_dir})"
            )

            # pyiqa prints download banners / tqdm bars to stdout+stderr; keep the log clean.
            # Failures are still reported through the exception handler below.
            with open(os.devnull, 'w') as devnull,                     contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
                self.model = pyiqa.create_metric(
                    self.model_name,
                    device=self.device,
                    as_loss=False
                )

            self.logger.debug(f"Neural IQA ({self.model_name}) loaded successfully")
            return True
            
        except ImportError:
            self.logger.warning("⚠️ PyIQA not installed. Run: pip install pyiqa")
            return False
        except Exception as e:
            self.logger.warning(
                f"⚠️ Failed to load neural IQA model '{self.model_name}': {e} "
                f"(if this was a download failure, check network access and that "
                f"{_pyiqa_cache_dir()} is writable)"
            )
            return False
    
    def score_frame(self, frame: np.ndarray) -> float:
        """
        Score a single frame.
        
        Args:
            frame: BGR numpy array (any resolution)
            
        Returns:
            Quality score (1-10, higher = better), or NaN when it could not be measured
        """
        if not self._ensure_initialized():
            return float("nan")  # not measured: never a made-up middle score
        
        try:
            import cv2

            torch = self._torch
            if torch is None:
                return float("nan")
            
            # Convert BGR to RGB
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Normalize to 0-1 range
            rgb_float = rgb.astype(np.float32) / 255.0
            
            # Convert to tensor [B, C, H, W]
            tensor = torch.from_numpy(rgb_float).permute(2, 0, 1).unsqueeze(0)
            tensor = tensor.to(self.device)
            
            # Get score
            with torch.no_grad():
                score = self.model(tensor).item()
            
            # NIMA returns 1-10 scale
            return float(score)
            
        except Exception as e:
            self.logger.warning(f"Neural IQA scoring failed: {e}")
            return float("nan")
    
    def score_frames_batch(self, frames: List[np.ndarray]) -> List[float]:
        """
        Score multiple frames efficiently.
        
        Args:
            frames: List of BGR numpy arrays
            
        Returns:
            List of quality scores (1-10), NaN where a frame could not be measured
        """
        if not self._ensure_initialized():
            return [float("nan")] * len(frames)
        
        if not frames:
            return []
        
        try:
            import cv2

            torch = self._torch
            if torch is None:
                return [float("nan")] * len(frames)
            
            scores = []
            
            # Process in batches of 8 to manage VRAM
            batch_size = 8
            
            for i in range(0, len(frames), batch_size):
                batch = frames[i:i + batch_size]
                
                # Convert batch to tensor
                tensors = []
                for frame in batch:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    rgb_float = rgb.astype(np.float32) / 255.0
                    tensor = torch.from_numpy(rgb_float).permute(2, 0, 1)
                    tensors.append(tensor)
                
                # Stack into batch [B, C, H, W]
                batch_tensor = torch.stack(tensors).to(self.device)
                
                # Get scores
                with torch.no_grad():
                    batch_scores = self.model(batch_tensor)
                    
                    # Handle different output formats. Models return [B], [B, 1] or
                    # [B, K]; always yield exactly one float per frame. (A [B, 1] output
                    # used to extend the list with one-element lists, so callers doing
                    # `score * 10` repeated the list ten times instead of scaling it.)
                    if batch_scores.dim() == 0:
                        scores.append(float(batch_scores.item()))
                    else:
                        per_frame = batch_scores.detach().cpu().numpy().reshape(len(batch), -1)
                        scores.extend(float(v) for v in per_frame[:, 0])
            
            return scores
            
        except Exception as e:
            self.logger.warning(f"Batch scoring failed: {e}")
            return [float("nan")] * len(frames)
    
    def score_video(
        self,
        frames: List[np.ndarray],
        max_frames: int = 20
    ) -> Dict[str, float]:
        """
        Score a video from sampled frames.
        
        Args:
            frames: List of sampled frames
            max_frames: Maximum frames to process (for speed)
            
        Returns:
            Dict with mean, std, min, max scores
        """
        if not frames:
            return {
                'mean': 5.0,
                'std': 0.0,
                'min': 5.0,
                'max': 5.0,
                'aesthetic_quality': 'unknown'
            }
        
        # Limit frames for speed
        if len(frames) > max_frames:
            # Sample evenly
            indices = np.linspace(0, len(frames) - 1, max_frames, dtype=int)
            frames = [frames[i] for i in indices]
        
        # Score all frames
        scores = self.score_frames_batch(frames)
        
        if not scores:
            return {
                'mean': 5.0,
                'std': 0.0,
                'min': 5.0,
                'max': 5.0,
                'aesthetic_quality': 'unknown'
            }
        
        mean_score = float(np.mean(scores))
        
        # Classify aesthetic quality
        if mean_score >= 7.0:
            quality = 'excellent'
        elif mean_score >= 6.0:
            quality = 'good'
        elif mean_score >= 5.0:
            quality = 'average'
        elif mean_score >= 4.0:
            quality = 'below_average'
        else:
            quality = 'poor'
        
        return {
            'mean': mean_score,
            'std': float(np.std(scores)),
            'min': float(np.min(scores)),
            'max': float(np.max(scores)),
            'aesthetic_quality': quality,
            'frames_analyzed': len(scores)
        }
    
    def compare_videos(
        self,
        frames1: List[np.ndarray],
        frames2: List[np.ndarray],
        score_threshold: float = 3.0
    ) -> Dict[str, Any]:
        """
        Compare two videos and determine if neural IQA can break a tie.
        
        Args:
            frames1: Frames from video 1
            frames2: Frames from video 2
            score_threshold: Minimum difference to declare winner
            
        Returns:
            Dict with comparison results
        """
        result1 = self.score_video(frames1)
        result2 = self.score_video(frames2)
        
        diff = result1['mean'] - result2['mean']
        
        # Determine winner
        if abs(diff) >= score_threshold * 0.1:  # 0.3 points on 1-10 scale
            winner = 'video1' if diff > 0 else 'video2'
            confidence = min(abs(diff) / 2.0, 1.0)  # Normalize to 0-1
        else:
            winner = 'tie'
            confidence = 0.0
        
        return {
            'video1_score': result1,
            'video2_score': result2,
            'score_difference': diff,
            'winner': winner,
            'confidence': confidence,
            'tiebreaker_used': winner != 'tie'
        }
    
    def is_available(self) -> bool:
        """Check if neural IQA is available."""
        try:
            import pyiqa
            return True
        except ImportError:
            return False
    
    def get_model_info(self) -> Dict[str, str]:
        """Get information about the loaded model."""
        return {
            'model': self.model_name,
            'device': self.device,
            'initialized': self._initialized,
            'available': self.model is not None
        }


# =============================================================================
# CLIP-BASED QUALITY ASSESSOR
# =============================================================================

class CLIPQualityAssessor:
    """
    CLIP-based semantic quality assessment.
    
    Uses CLIP (Contrastive Language-Image Pre-training) to assess image quality
    by comparing images against quality-related text prompts. This provides
    semantic understanding of quality that traditional metrics miss.
    
    Key features:
    - Detects semantic quality issues (composition, exposure, artifacts)
    - Customizable prompts for specific artifact detection
    - Works with any image resolution
    - GPU accelerated
    
    Usage:
        clip_iqa = CLIPQualityAssessor(device='cuda')
        result = clip_iqa.assess_quality(frame)
        print(f"Quality: {result['quality_score']:.2f}")
    """
    
    def __init__(
        self,
        device: str = 'cuda',
        model_name: str = 'ViT-B/32',
        logger: Optional[logging.Logger] = None,
        custom_prompts: Optional[Dict[str, List[str]]] = None
    ):
        """
        Initialize CLIP Quality Assessor.
        
        Args:
            device: 'cuda' or 'cpu'
            model_name: CLIP model variant ('ViT-B/32', 'ViT-B/16', 'ViT-L/14')
            logger: Optional logger
            custom_prompts: Optional custom quality prompts
        """
        self.logger = logger or logging.getLogger(__name__)
        self.model_name = model_name
        self.model = None
        self.preprocess = None
        self._initialized = False
        self._torch = None
        self._clip = None
        self._backend: Optional[str] = None   # 'clip' or 'open_clip'
        self._tokenizer = None
        
        # Try to import torch
        self._torch = _TORCH_BOOTSTRAP
        if self._torch is None:
            try:
                import torch
                self._torch = torch
            except Exception:
                self._torch = None
        
        # Determine device
        if device == 'cuda' and self._torch is not None and self._torch.cuda.is_available():
            self.device = 'cuda'
            self.logger.info("🎯 CLIP IQA: Using GPU")
        else:
            self.device = 'cpu'
            self.logger.info("🎯 CLIP IQA: Using CPU")
        
        # Set prompts
        self.prompts = custom_prompts or DEFAULT_QUALITY_PROMPTS
        
        # Pre-computed text features (cached after first use)
        self._positive_features = None
        self._negative_features = None
        self._artifact_features = None
    
    def _ensure_initialized(self) -> bool:
        """Lazy load CLIP model on first use."""
        if self._initialized:
            return self.model is not None
        
        self._initialized = True
        
        try:
            if self._torch is None:
                self.logger.warning("⚠️ PyTorch unavailable. CLIP IQA disabled.")
                return False
            
            backend, module = resolve_clip_backend()
            if backend is None:
                self.logger.warning(
                    "⚠️ CLIP not installed. Run: pip install openai-clip (or open-clip-torch)"
                )
                return False
            self._backend = backend
            self._clip = module

            self.logger.info(
                f"🎯 Loading CLIP model ({self.model_name}) via '{backend}' "
                f"on {self.device} (weights are downloaded on first use)..."
            )

            if backend == 'clip':
                # OpenAI CLIP caches in ~/.cache/clip unless CLIP_CACHE_DIR is set.
                download_root = os.environ.get('CLIP_CACHE_DIR') or None
                self.model, self.preprocess = module.load(
                    self.model_name, device=self.device, download_root=download_root
                )
                self._tokenizer = module.tokenize
            else:
                oc_name = to_open_clip_name(self.model_name)
                # The OpenAI weights were trained with QuickGELU; without force_quick_gelu
                # open_clip builds a GELU model and the features drift from OpenAI CLIP.
                self.model, _, self.preprocess = module.create_model_and_transforms(
                    oc_name, pretrained='openai', device=self.device, force_quick_gelu=True
                )
                self._tokenizer = module.get_tokenizer(oc_name)
            self.model.eval()

            # Pre-compute text features
            self._precompute_text_features()
            
            self.logger.info("✅ CLIP IQA loaded successfully")
            return True
            
        except Exception as e:
            self.logger.warning(f"⚠️ Failed to load CLIP model: {e}")
            return False
    
    def _encode_text(self, prompts: List[str]):
        """Encode prompts to L2-normalised float32 text features (backend independent)."""
        tokens = self._tokenizer(list(prompts)).to(self.device)
        feats = self.model.encode_text(tokens).float()
        return feats / feats.norm(dim=-1, keepdim=True)

    def _encode_image(self, image_tensor):
        """Encode a preprocessed image batch to L2-normalised float32 features."""
        feats = self.model.encode_image(image_tensor).float()
        return feats / feats.norm(dim=-1, keepdim=True)

    def _precompute_text_features(self):
        """Pre-compute text embeddings for efficiency."""
        if not self.model or not self._tokenizer:
            return

        torch = self._torch

        with torch.no_grad():
            # Positive / negative quality prompts
            self._positive_features = self._encode_text(self.prompts['positive'])
            self._negative_features = self._encode_text(self.prompts['negative'])

            # Artifact-specific prompts (pairs of bad/good)
            if 'artifact_specific' in self.prompts:
                self._artifact_features = []
                for bad_prompt, good_prompt in self.prompts['artifact_specific']:
                    self._artifact_features.append({
                        'name': bad_prompt.split()[0],  # First word as name
                        'bad': self._encode_text([bad_prompt]),
                        'good': self._encode_text([good_prompt]),
                    })

    def _preprocess_frame(self, frame: np.ndarray) -> 'torch.Tensor':
        """Convert numpy frame to CLIP-compatible tensor."""
        import cv2
        from PIL import Image
        
        # 10/16-bit frames cannot go through PIL's RGB mode; reduce to 8-bit first.
        if frame.dtype == np.uint16:
            frame = (frame >> 8).astype(np.uint8)
        elif frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)

        # Convert BGR to RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Convert to PIL Image
        pil_image = Image.fromarray(rgb)
        
        # Apply CLIP preprocessing
        tensor = self.preprocess(pil_image).unsqueeze(0).to(self.device)
        
        return tensor
    
    def assess_quality(self, frame: np.ndarray) -> Dict[str, Any]:
        """
        Assess quality of a single frame using CLIP.
        
        Args:
            frame: BGR numpy array
            
        Returns:
            Dict with quality assessment results
        """
        if not self._ensure_initialized():
            return {
                'quality_score': 5.0,
                'positive_similarity': 0.5,
                'negative_similarity': 0.5,
                'artifacts': {},
                'available': False
            }
        
        torch = self._torch
        
        try:
            # Preprocess frame
            image_tensor = self._preprocess_frame(frame)
            
            with torch.no_grad():
                # Get image features
                image_features = self._encode_image(image_tensor)
                
                # Calculate similarity to positive prompts
                pos_similarity = (image_features @ self._positive_features.T).mean().item()
                
                # Calculate similarity to negative prompts
                neg_similarity = (image_features @ self._negative_features.T).mean().item()
                
                # Calculate artifact-specific scores
                artifacts = {}
                if self._artifact_features:
                    for artifact in self._artifact_features:
                        bad_sim = (image_features @ artifact['bad'].T).item()
                        good_sim = (image_features @ artifact['good'].T).item()
                        
                        # Score: higher = more good, lower = more artifact
                        artifact_score = (good_sim - bad_sim + 1) / 2  # Normalize to 0-1
                        artifacts[artifact['name']] = artifact_score
                
                # Calculate overall quality score (1-10 scale)
                # Higher positive similarity and lower negative similarity = better quality
                quality_ratio = pos_similarity / (neg_similarity + 1e-6)
                quality_score = min(10, max(1, 5 + (quality_ratio - 1) * 2))
                
                return {
                    'quality_score': float(quality_score),
                    'positive_similarity': float(pos_similarity),
                    'negative_similarity': float(neg_similarity),
                    'quality_ratio': float(quality_ratio),
                    'artifacts': artifacts,
                    'available': True
                }
                
        except Exception as e:
            self.logger.warning(f"CLIP assessment failed: {e}")
            return {
                'quality_score': 5.0,
                'positive_similarity': 0.5,
                'negative_similarity': 0.5,
                'artifacts': {},
                'available': False,
                'error': str(e)
            }
    
    def assess_frames_batch(self, frames: List[np.ndarray]) -> List[Dict[str, Any]]:
        """
        Assess quality of multiple frames.
        
        Args:
            frames: List of BGR numpy arrays
            
        Returns:
            List of quality assessments
        """
        if not self._ensure_initialized():
            return [{'quality_score': 5.0, 'available': False} for _ in frames]
        
        results = []
        for frame in frames:
            results.append(self.assess_quality(frame))
        
        return results
    
    def compare_frames(
        self,
        frame1: np.ndarray,
        frame2: np.ndarray
    ) -> Dict[str, Any]:
        """
        Compare quality of two frames.
        
        Args:
            frame1: First frame (BGR)
            frame2: Second frame (BGR)
            
        Returns:
            Comparison results
        """
        result1 = self.assess_quality(frame1)
        result2 = self.assess_quality(frame2)
        
        diff = result1['quality_score'] - result2['quality_score']
        
        if diff > 0.5:
            frame_winner = 'frame1'
        elif diff < -0.5:
            frame_winner = 'frame2'
        else:
            frame_winner = 'tie'
        
        return {
            'frame1_score': result1['quality_score'],
            'frame2_score': result2['quality_score'],
            'difference': diff,
            'winner': frame_winner,
            'frame1_details': result1,
            'frame2_details': result2
        }
    
    def detect_artifacts(self, frame: np.ndarray) -> Dict[str, float]:
        """
        Detect specific artifacts in a frame.
        
        Args:
            frame: BGR numpy array
            
        Returns:
            Dict mapping artifact type to severity (0-1, lower = more artifact)
        """
        result = self.assess_quality(frame)
        return result.get('artifacts', {})
    
    def is_available(self) -> bool:
        """Check if a CLIP backend (openai-clip or open-clip-torch) is installed."""
        return resolve_clip_backend()[0] is not None


class NeuralIQATiebreaker:
    """
    Tiebreaker that only activates neural IQA when PIQE/BRISQUE scores are close.
    
    This saves computation by only running expensive neural inference
    when traditional metrics can't decisively determine a winner.
    """
    
    def __init__(
        self,
        threshold_pct: float = 5.0,
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize tiebreaker.
        
        Args:
            threshold_pct: Score difference below which to use neural IQA
            logger: Optional logger
        """
        self.threshold = threshold_pct
        self.logger = logger or logging.getLogger(__name__)
        self.neural_iqa: Optional[NeuralIQA] = None
    
    def should_use_neural(
        self,
        v1_score: float,
        v2_score: float,
        v1_piqe: float,
        v2_piqe: float
    ) -> bool:
        """
        Determine if neural IQA should be used.
        
        Args:
            v1_score: Video 1 total score
            v2_score: Video 2 total score
            v1_piqe: Video 1 PIQE score
            v2_piqe: Video 2 PIQE score
            
        Returns:
            True if scores are close enough to warrant neural tiebreaker
        """
        # Check overall score difference
        avg_score = (v1_score + v2_score) / 2
        score_diff_pct = abs(v1_score - v2_score) / avg_score * 100
        
        # Check PIQE difference
        avg_piqe = (v1_piqe + v2_piqe) / 2
        piqe_diff_pct = abs(v1_piqe - v2_piqe) / avg_piqe * 100
        
        # Use neural if both differences are below threshold
        use_neural = score_diff_pct < self.threshold and piqe_diff_pct < self.threshold * 2
        
        if use_neural:
            self.logger.info(
                f"🧠 Scores are close ({score_diff_pct:.1f}% diff), "
                f"using Neural IQA tiebreaker"
            )
        
        return use_neural
    
    def break_tie(
        self,
        frames1: List[np.ndarray],
        frames2: List[np.ndarray]
    ) -> Dict[str, Any]:
        """
        Use neural IQA to break a tie.
        
        Args:
            frames1: Frames from video 1
            frames2: Frames from video 2
            
        Returns:
            Neural comparison results
        """
        # Lazy initialize
        if self.neural_iqa is None:
            self.neural_iqa = NeuralIQA(device='cuda', logger=self.logger)
        
        return self.neural_iqa.compare_videos(frames1, frames2)
    
    def resolve_tiebreaker(
        self,
        video1_path: Path,
        video2_path: Path,
        _v1_analysis: Dict[str, Any],
        _v2_analysis: Dict[str, Any],
        frame_cache: Optional[Any] = None
    ) -> Optional[Dict[str, Any]]:
        """
        High-level tiebreaker that extracts frames and runs neural IQA.
        
        Args:
            video1_path: Path to video 1
            video2_path: Path to video 2
            _v1_analysis: Analysis results for video 1 (unused, kept for API)
            _v2_analysis: Analysis results for video 2 (unused, kept for API)
            frame_cache: Optional frame cache to use
            
        Returns:
            Neural IQA comparison results or None on failure
        """
        if not self._init_neural_iqa():
            return None
        
        num_samples = 10
        frames1, frames2 = self._get_cached_frames(frame_cache, video1_path, video2_path, num_samples)
        
        if not frames1 or not frames2:
            frames1, frames2 = self._extract_frames_direct(video1_path, video2_path, num_samples)
        
        if not frames1 or not frames2:
            self.logger.warning("   Failed to extract frames for neural analysis")
            return None
        
        return self.neural_iqa.compare_videos(frames1, frames2)
    
    def _init_neural_iqa(self) -> bool:
        """Lazy-initialize neural IQA and verify readiness."""
        if self.neural_iqa is None:
            self.neural_iqa = NeuralIQA(device='cuda', logger=self.logger)
        if not self.neural_iqa._ensure_initialized():
            self.logger.warning("Neural IQA initialization failed")
            return False
        return True
    
    def _get_cached_frames(
        self, frame_cache, video1_path: Path, video2_path: Path, num_samples: int
    ) -> Tuple[List, List]:
        """Try to retrieve frames from cache."""
        if not frame_cache:
            return [], []
        v1_frames = frame_cache.get_video_frames(video1_path)
        v2_frames = frame_cache.get_video_frames(video2_path)
        if not v1_frames or not v2_frames:
            return [], []
        v1_indices = list(v1_frames.keys())
        v2_indices = list(v2_frames.keys())
        step1 = max(1, len(v1_indices) // num_samples)
        step2 = max(1, len(v2_indices) // num_samples)
        frames1 = [v1_frames[v1_indices[i]] for i in range(0, len(v1_indices), step1)][:num_samples]
        frames2 = [v2_frames[v2_indices[i]] for i in range(0, len(v2_indices), step2)][:num_samples]
        return frames1, frames2
    
    def _extract_frames_direct(
        self, video1_path: Path, video2_path: Path, num_samples: int
    ) -> Tuple[List, List]:
        """Extract frames directly from video files."""
        import cv2
        self.logger.info("   Extracting frames for neural analysis...")
        frames1: List = []
        frames2: List = []
        for video_path, frame_list in [(video1_path, frames1), (video2_path, frames2)]:
            cap = cv2.VideoCapture(str(video_path))
            try:
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                step = max(1, total_frames // num_samples)
                for i in range(0, min(total_frames, num_samples * step), step):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                    ret, frame = cap.read()
                    if ret:
                        frame_list.append(frame)
                    if len(frame_list) >= num_samples:
                        break
            finally:
                cap.release()
        return frames1, frames2


# Quick test
if __name__ == "__main__":
    import cv2
    
    logging.basicConfig(level=logging.INFO)
    
    print("Testing Neural IQA...")
    
    # Create test image
    rng = np.random.default_rng(42)
    test_frame = rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    
    # Initialize
    neural = NeuralIQA(device='cuda')
    
    # Test single frame
    score = neural.score_frame(test_frame)
    print(f"Single frame score: {score:.2f}")
    
    # Test batch
    frames = [test_frame] * 5
    scores = neural.score_frames_batch(frames)
    print(f"Batch scores: {[f'{s:.2f}' for s in scores]}")
    
    # Test video scoring
    result = neural.score_video(frames)
    print(f"Video result: {result}")
    
    print("\n✅ Neural IQA test complete!")
