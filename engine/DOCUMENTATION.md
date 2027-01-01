# 4K Video Comparator Pro - Complete Documentation

> **LEGACY DOCUMENT (written December 2025).** The architecture and metric descriptions below are
> still a useful background reference, but several facts are out of date: the environment/installation
> instructions, the dependency list (`colormath` is no longer used - CIEDE2000 now comes from
> scikit-image), the license and the metric counts. For installation, usage, verification,
> troubleshooting and the current behaviour of the tool, use the **[README](README.md)**;
> for setup details see **[ENVIRONMENT_SETUP.md](ENVIRONMENT_SETUP.md)**.

**Version:** 3.2.0 (Axis-Based Scoring)  
**Last Updated:** December 30, 2025  
**Author:** Video Quality Analysis System  

---

## 📑 Table of Contents

1. [Overview](#overview)
2. [Features](#features)
3. [Installation](#installation)
4. [Quick Start](#quick-start)
5. [Architecture](#architecture)
6. [Modules Reference](#modules-reference)
7. [Metrics Reference](#metrics-reference)
8. [Scoring System](#scoring-system) ⭐ **NEW: Axis-Based Model**
9. [Configuration](#configuration)
10. [Troubleshooting](#troubleshooting)
11. [API Reference](#api-reference)

---

## Overview

The 4K Video Comparator Pro is an industry-grade video quality comparison tool designed for comparing different encodes of the same content. 

**🆕 Version 3.2.0 introduces Axis-Based Degradation Scoring** - a fundamentally redesigned scoring system that:
- Groups 26 metrics into 7 independent degradation axes
- Removes misleading quality bonuses (resolution/bitrate/HDR)
- Provides scene-level trade-off analysis
- Confidence now reflects axis win consistency, not metric voting

### Key Capabilities

- **Full Resolution Analysis** - Analyzes frames at native resolution (up to 4K/8K)
- **GPU Acceleration** - CUDA/CuPy support for 3-5x faster processing
- **HDR Support** - Dolby Vision, HDR10, HLG analysis with proper tone mapping
- **Neural IQA** - Deep learning-based quality assessment (NIMA model)
- **26 Quality Metrics** - Comprehensive quality analysis
- **Smart Sampling** - Scene-aware frame selection for representative analysis

---

## Features

### ✅ Implemented Features

| Feature | Status | Description |
|---------|--------|-------------|
| Full Resolution Analysis | ✅ | No quality-degrading downscaling |
| GPU Acceleration (CuPy) | ✅ | CUDA-accelerated metric calculations |
| GPU Acceleration (OpenCL) | ✅ | OpenCL fallback for non-NVIDIA GPUs |
| MS-SSIM | ✅ | Multi-scale structural similarity |
| Batch Neural IQA | ✅ | Efficient batch scoring with NIMA |
| Full HDR Subscores | ✅ | Shadow/midtone/highlight analysis |
| Perceptual Hashing | ✅ | Content verification between videos |
| Codec Family Detection | ✅ | H.264, HEVC, AV1, VP9, etc. |
| Dolby Vision Support | ✅ | Optimized FFmpeg extraction for DV files |
| Smart Scene Sampling | ✅ | Content-aware frame selection |
| HTML Reports | ✅ | Interactive visual reports |
| NumPy 2.0 Compatibility | ✅ | `colormath` was removed; Delta-E 2000 now uses scikit-image `deltaE_ciede2000` |

### Dependencies Status

```
=== Core Dependencies (Required) ===
✅ OpenCV: 4.12.0
✅ NumPy: 2.2.6
✅ Pillow: 12.0.0
✅ PyTorch: 2.9.1+cu126 (CUDA: True)
✅ scikit-image: 0.25.2
✅ SciPy: 1.16.3

=== Optional Dependencies ===
✅ CuPy: 13.6.0 (GPU acceleration)
✅ imagehash: 4.3.2 (perceptual hashing)
✅ scikit-image CIEDE2000 (Delta-E color difference; replaces the old `colormath` package)
✅ pytorch_msssim: installed (MS-SSIM metric)
✅ pyiqa: 0.1.14.1 (Neural IQA models)
```

---

## Installation

### Prerequisites

> **Superseded.** The conda-based steps that used to be here caused a DLL clash between
> conda-forge numpy (MKL) and pip torch (`WinError 127 ... shm.dll`) and a three-way OpenCV
> conflict. The supported installation is a **pip-only** environment created by the one-shot
> installer. Follow the README, section *Installation from scratch*.

```bat
:: from the project root, in a normal terminal (not conda-activated)
setup\setup_windows.bat -Gpu -Neural -Server -Dev
```

Prerequisites (details and download links in the README): Windows 10/11 x64, Python 3.11 x64 with
tcl/tk, an ffmpeg build with `libvmaf`, an NVIDIA driver for the GPU profile, and optionally the
MediaInfo CLI. Verify with:

```bat
.venv\Scripts\python.exe check_installation.py
```

---

## Quick Start

### GUI Mode (Recommended)

```bat
setupun_gui.bat
```

(or `python video_comparator_gui.py` with the project's environment). For the command line use
`python video_comparator.py video1.mkv video2.mkv` - see the README, section *Usage*.

### Python API (legacy example)

```python
from enhanced_comparator import EnhancedVideoComparator

comparator = EnhancedVideoComparator(
    video1_path="video1.mkv",
    video2_path="video2.mkv",
    num_samples=20,
    use_full_resolution=True
)

result = comparator.compare()
print(f"Winner: {result.winner}")
print(f"Scores: V1={result.video1_score:.1f}, V2={result.video2_score:.1f}")
```

### Batch Script (Windows)

Use the supplied launchers (no conda activation needed): `setupun_gui.bat` and
`setupun_cli.bat video1.mkv video2.mkv`.

---

## Architecture

### System Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                    video_comparator_gui.py                      │
│                    (Tkinter GUI Interface)                      │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                   enhanced_comparator.py                        │
│              (Main Comparison Engine - 1831 lines)              │
│                                                                 │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │ Metadata     │  │ Smart        │  │ Frame        │          │
│  │ Extractor    │  │ Sampler      │  │ Analysis     │          │
│  └──────────────┘  └──────────────┘  └──────────────┘          │
└─────────────────────────────────────────────────────────────────┘
                              │
        ┌─────────────────────┼─────────────────────┐
        ▼                     ▼                     ▼
┌───────────────┐    ┌───────────────┐    ┌───────────────┐
│ nriqa_metrics │    │ hdr_impl      │    │ grain_analyzer│
│ (PIQE/BRISQUE)│    │ (HDR Analysis)│    │ (Grain/Noise) │
└───────────────┘    └───────────────┘    └───────────────┘
        │                     │                     │
        ▼                     ▼                     ▼
┌───────────────┐    ┌───────────────┐    ┌───────────────┐
│ halo_detector │    │ motion_integ  │    │ color_analysis│
│ (Oversharpening)   │ (Motion QA)   │    │ (Delta-E)     │
└───────────────┘    └───────────────┘    └───────────────┘
        │                     │                     │
        └─────────────────────┼─────────────────────┘
                              ▼
                    ┌───────────────┐
                    │  neural_iqa   │
                    │  (NIMA Model) │
                    └───────────────┘
                              │
                              ▼
                    ┌───────────────┐
                    │ html_report   │
                    │ generator     │
                    └───────────────┘
```

### File Structure

```
Video - Claude2/
├── enhanced_comparator.py    # Main comparison engine (1831 lines)
├── video_comparator_gui.py   # GUI application
├── video_comparator.py       # Legacy comparator
│
├── # Analysis Modules
├── nriqa_metrics.py          # PIQE, BRISQUE, NIQE metrics (773 lines)
├── hdr_implementation.py     # HDR quality analysis (676 lines)
├── grain_analyzer.py         # Film grain vs noise (680 lines)
├── halo_detector.py          # Over-sharpening detection (684 lines)
├── motion_integrity.py       # Motion quality analysis (739 lines)
├── color_analysis.py         # Color accuracy (Delta-E) (400 lines)
├── neural_iqa.py             # Neural IQA (NIMA) (350 lines)
│
├── # Utility Modules
├── smart_sampler.py          # Scene-aware frame sampling
├── frame_extractor.py        # FFmpeg frame extraction
├── html_report_generator.py  # Report generation
├── gpu_accelerator.py        # GPU acceleration utilities
├── utils.py                  # Common utilities
├── config.py                 # Configuration management
│
├── # Output Files
├── comparison_report.html    # Visual HTML report
├── comparison_report.json    # Machine-readable results
├── comparison_report.txt     # Plain text summary
│
├── # Models
├── models/
│   ├── brisque_model_live.yml
│   └── brisque_range_live.yml
│
└── requirements.txt          # Python dependencies
```

---

## Modules Reference

### 1. enhanced_comparator.py

The main comparison engine that orchestrates all analysis.

#### Classes

##### `MetadataExtractor`

Extracts video metadata using OpenCV and MediaInfo.

```python
from enhanced_comparator import MetadataExtractor

extractor = MetadataExtractor()
metadata = extractor.extract(Path("video.mkv"))

print(f"Resolution: {metadata.width}x{metadata.height}")
print(f"HDR Format: {metadata.hdr_format}")
print(f"Bit Depth: {metadata.bit_depth}")
print(f"Codec: {metadata.codec}")
print(f"Perceptual Hash: {metadata.perceptual_hash}")
```

**VideoMetadata Fields:**
| Field | Type | Description |
|-------|------|-------------|
| `width` | int | Frame width in pixels |
| `height` | int | Frame height in pixels |
| `fps` | float | Frames per second |
| `frame_count` | int | Total frame count |
| `duration` | float | Duration in seconds |
| `resolution_label` | str | "4K UHD", "1080p FHD", etc. |
| `codec` | str | Video codec (from MediaInfo) |
| `codec_profile` | str | Codec profile |
| `codec_family` | str | "H.264/AVC", "H.265/HEVC", etc. |
| `bit_depth` | int | 8, 10, or 12 |
| `hdr_format` | str | "SDR", "Dolby Vision", "HDR10", etc. |
| `bitrate` | int | Bitrate in kbps |
| `perceptual_hash` | str | Content fingerprint (16 chars) |

##### `EnhancedVideoComparator`

Main comparison class.

```python
from enhanced_comparator import EnhancedVideoComparator

comparator = EnhancedVideoComparator(
    video1_path="video1.mkv",
    video2_path="video2.mkv",
    num_samples=20,                    # Number of frame pairs to analyze
    use_full_resolution=True,          # Analyze at native resolution
    progress_callback=my_callback,     # Optional progress updates
    logger=my_logger                   # Optional custom logger
)

result = comparator.compare()
```

**EnhancedComparisonResult Fields:**
| Field | Type | Description |
|-------|------|-------------|
| `winner` | str | "video1", "video2", or "tie" |
| `confidence` | float | 0-100 confidence level |
| `video1_score` | float | Overall weighted score |
| `video2_score` | float | Overall weighted score |
| `video1_wins` | int | Metrics won by video 1 |
| `video2_wins` | int | Metrics won by video 2 |
| `ties` | int | Tied metrics |
| `metrics` | List[MetricScore] | Per-metric results |
| `per_frame_analysis` | List[FramePairAnalysis] | Frame-by-frame data |
| `category_scores` | Dict | Category breakdown |
| `summary` | str | Human-readable summary |

---

### 2. nriqa_metrics.py

No-Reference Image Quality Assessment metrics.

```python
from nriqa_metrics import NRIQAMetrics

nriqa = NRIQAMetrics(use_gpu=True)

# PIQE - Primary metric (lower is better, 0-100)
piqe_score = nriqa.calculate_piqe(frame, bit_depth=10)

# BRISQUE - Secondary metric (lower is better, 0-100)
brisque_score = nriqa.calculate_brisque(frame, bit_depth=10)

# NIQE - Informational only (lower is better, 0-15)
niqe_score = nriqa.calculate_niqe(frame, bit_depth=10)

# Combined quality assessment
quality = nriqa.calculate_perceptual_quality(frame, bit_depth=10)
# Returns: {piqe, brisque, niqe, combined_score, quality_grade}
```

**Score Interpretation:**

| PIQE Score | BRISQUE Score | Quality |
|------------|---------------|---------|
| 0-20 | 0-20 | Excellent |
| 20-40 | 20-40 | Good |
| 40-60 | 40-60 | Fair |
| 60-80 | 60-80 | Poor |
| 80-100 | 80-100 | Bad |

---

### 3. hdr_implementation.py

HDR quality analysis with support for PQ, HLG, and SDR content.

```python
from hdr_implementation import HDRImplementationAnalyzer

analyzer = HDRImplementationAnalyzer()

# Analyze HDR frame
result = analyzer.analyze_frame(
    frame,                    # BGR numpy array
    transfer_function='pq',   # 'pq', 'hlg', or 'sdr'
    bit_depth=10
)

print(f"Implementation Score: {result['implementation_score']}")
print(f"Shadow Score: {result['shadow_score']}")
print(f"Midtone Score: {result['midtone_score']}")
print(f"Highlight Score: {result['highlight_score']}")
```

**HDR Subscores:**

| Score | Range | Description |
|-------|-------|-------------|
| `implementation_score` | 0-100 | Overall HDR quality |
| `shadow_score` | 0-100 | Shadow detail preservation |
| `midtone_score` | 0-100 | Midtone accuracy |
| `highlight_score` | 0-100 | Highlight detail preservation |

---

### 4. grain_analyzer.py

Distinguishes film grain (desirable) from compression noise (undesirable).

```python
from grain_analyzer import GrainAnalyzer

analyzer = GrainAnalyzer()

# Multi-frame analysis (recommended)
frames = [frame1, frame2, frame3, frame4, frame5]
result = analyzer.analyze_grain_vs_noise(frames)

print(f"Grain Score: {result['grain_score']}")
print(f"Noise Penalty: {result['noise_penalty']}")
print(f"Luma/Chroma Ratio: {result['luma_chroma_ratio']}")

# Single frame analysis (less accurate)
single_result = analyzer.analyze_single_frame(frame)
```

**Grain vs Noise Detection:**

| Characteristic | Film Grain | Compression Noise |
|----------------|------------|-------------------|
| Channel | Luma-dominant | Chroma-heavy |
| Temporal | Varies frame-to-frame | Static patterns |
| Frequency | High-frequency | Blocky/banded |
| Distribution | Uniform | Non-uniform |

---

### 5. halo_detector.py

Detects over-sharpening halos (bright/dark rings around edges).

```python
from halo_detector import HaloDetector

detector = HaloDetector(
    edge_threshold=50.0,
    halo_search_radius=5
)

result = detector.analyze_single_frame(frame, bit_depth=8)

print(f"Halo Score: {result['halo_score']}")  # 0-100, higher = more halos
print(f"Is Over-Sharpened: {result['is_over_sharpened']}")
print(f"Gradient Reversals: {result['gradient_reversals']}")
```

**Halo Score Interpretation:**

| Score | Severity | Description |
|-------|----------|-------------|
| 0-20 | None | Clean edges |
| 20-40 | Mild | Subtle halos |
| 40-60 | Moderate | Noticeable halos |
| 60-80 | Strong | Obvious over-sharpening |
| 80-100 | Severe | Heavy artifacts |

---

### 6. motion_integrity.py

Detects motion quality issues from bad encoding.

```python
from motion_integrity import MotionIntegrityAnalyzer

analyzer = MotionIntegrityAnalyzer(
    blend_threshold=0.85,
    duplicate_threshold=0.995
)

# Requires frame sequence (5+ frames recommended)
frames = [frame1, frame2, frame3, frame4, frame5]
result = analyzer.analyze_frame_sequence(frames)

print(f"Motion Integrity: {result['motion_integrity_score']}")
print(f"Judder Score: {result['judder_score']}")
print(f"Blend Ratio: {result['blend_ratio']}")
print(f"Duplicate Ratio: {result['duplicate_ratio']}")
```

**Motion Issues Detected:**

| Issue | Description |
|-------|-------------|
| Frame Blending | Bad motion interpolation |
| Duplicate Frames | Stutter/dropped frames |
| Judder | Cadence errors (improper pulldown) |
| Temporal Inconsistency | Irregular motion patterns |

---

### 7. color_analysis.py

Color accuracy and gamut analysis using Delta-E 2000.

```python
from color_analysis import ColorAnalyzer

analyzer = ColorAnalyzer()

# Delta-E color difference between two frames
delta_e = analyzer.calculate_delta_e(frame1, frame2, sample_points=100)
print(f"Mean Delta-E: {delta_e['mean']}")  # Lower = more similar

# Gamut coverage analysis
gamut = analyzer.analyze_gamut_coverage(frame, target_gamut='DCI-P3')
print(f"Coverage: {gamut['coverage_percentage']}%")

# Luminance distribution
lum = analyzer.analyze_luminance_distribution(frame, bit_depth=10)
print(f"Dynamic Range: {lum['dynamic_range']}")
```

**Delta-E Interpretation:**

| Delta-E | Perception |
|---------|------------|
| < 1.0 | Imperceptible |
| 1.0-2.0 | Just noticeable |
| 2.0-5.0 | Noticeable |
| 5.0-10.0 | Significant |
| > 10.0 | Very different |

---

### 8. neural_iqa.py

Neural network-based quality assessment using NIMA model.

```python
from neural_iqa import NeuralIQA

# Initialize with GPU
neural = NeuralIQA(device='cuda', model_name='nima')

# Score single frame (1-10 scale)
score = neural.score_frame(frame)
print(f"Aesthetic Score: {score}")

# Batch scoring (more efficient)
frames = [frame1, frame2, frame3]
scores = neural.score_frames_batch(frames)
```

**NIMA Score Interpretation:**

| Score | Quality |
|-------|---------|
| 1-3 | Poor |
| 3-5 | Below Average |
| 5-7 | Average |
| 7-8 | Good |
| 8-10 | Excellent |

---

## Metrics Reference

### Complete Metrics List (26 Total)

#### Detail & Sharpness (28% weight)

| Metric | Weight | Direction | Description |
|--------|--------|-----------|-------------|
| `sharpness` | 8% | Higher=Better | Laplacian variance |
| `edge_preservation` | 6% | Higher=Better | Sobel edge density |
| `detail_variance` | 4% | Higher=Better | Local variance |
| `halo_score` | 4% | Lower=Better | Over-sharpening halos |
| `ssim` | 3% | Higher=Better | Structural similarity |
| `ms_ssim` | 3% | Higher=Better | Multi-scale SSIM |

#### Noise & Artifacts (24% weight)

| Metric | Weight | Direction | Description |
|--------|--------|-----------|-------------|
| `noise_level` | 5% | Lower=Better | High-frequency noise |
| `chroma_noise` | 4% | Lower=Better | Color channel noise |
| `blocking` | 4% | Lower=Better | Block artifacts |
| `banding` | 4% | Lower=Better | Gradient banding |
| `grain_quality` | 4% | Higher=Better | Film grain preservation |
| `compression_noise` | 3% | Lower=Better | Compression artifacts |

#### Perceptual Quality (20% weight)

| Metric | Weight | Direction | Description |
|--------|--------|-----------|-------------|
| `piqe` | 8% | Lower=Better | Perception-based IQA |
| `brisque` | 6% | Lower=Better | Natural scene statistics |
| `neural_iqa` | 6% | Higher=Better | NIMA aesthetic score |

#### HDR & Color (18% weight)

| Metric | Weight | Direction | Description |
|--------|--------|-----------|-------------|
| `dynamic_range` | 3% | Higher=Better | Luminance range |
| `shadow_detail` | 2% | Higher=Better | Shadow visibility |
| `highlight_detail` | 2% | Higher=Better | Highlight detail |
| `hdr_implementation` | 3% | Higher=Better | HDR quality score |
| `hdr_shadow_score` | 2% | Higher=Better | HDR shadow quality |
| `hdr_midtone_score` | 2% | Higher=Better | HDR midtone quality |
| `hdr_highlight_score` | 2% | Higher=Better | HDR highlight quality |
| `color_accuracy` | 2% | Higher=Better | Delta-E similarity |

#### Motion Quality (10% weight)

| Metric | Weight | Direction | Description |
|--------|--------|-----------|-------------|
| `motion_integrity` | 5% | Higher=Better | Motion smoothness |
| `temporal_consistency` | 3% | Higher=Better | Frame-to-frame stability |
| `frame_blending` | 2% | Lower=Better | Blending artifacts |

---

## Scoring System

### ⚠️ NEW: Axis-Based Degradation Scoring (v3.2.0)

The scoring system has been completely redesigned based on the correct mental model for same-movie comparison:

> **"Given two distorted versions of the same content, which one preserves the original intent better?"**

### The Problem with the Old System

The old system had several flaws:
1. **Treated 26 metrics as independent votes** - They are NOT independent (sharpness ↔ halo ↔ noise are correlated)
2. **Quality bonuses for metadata** - Resolution/bitrate/HDR format don't guarantee better quality
3. **Inflated confidence** - Counting correlated signals multiple times

### The New Axis-Based Model

Instead of 26 metrics with weights, we now use **7 degradation axes**:

| Axis | Question Answered | Evidence Metrics | Penalties |
|------|-------------------|------------------|-----------|
| **1. Detail Preservation** | Who preserves fine detail without artifacts? | sharpness, edge_preservation, detail_variance | halo_score |
| **2. Noise Handling** | Who keeps film grain but removes compression noise? | grain_quality | chroma_noise, compression_noise |
| **3. Compression Damage** | Who has fewer encoder scars? | (none - pure penalty axis) | banding, blocking, noise_level |
| **4. Motion Integrity** | Who has correct cadence without blending? | motion_integrity, temporal_consistency | frame_blending |
| **5. HDR/Tonemap Fidelity** | Who has better highlight/shadow/midtone balance? | hdr_highlight_score, hdr_shadow_score, hdr_midtone_score, dynamic_range, shadow_detail, highlight_detail | (none) |
| **6. Color Stability** | Who has fewer unnatural color shifts? | color_accuracy, saturation | (none) |
| **7. Perceptual Quality** | Does either have obvious aesthetic degradation? | neural_iqa | piqe, brisque |

### How Axis Scoring Works

```python
# For each axis:
axis_score = weighted_evidence - (weighted_penalties * 0.5)
axis_winner = argmax(axis_score_v1, axis_score_v2)  # or 'tie' if within 5%

# Final winner:
winner = who_wins_more_axes()

# Confidence:
confidence = (axis_win_ratio * 40) + (avg_axis_decisiveness * 30) + (scene_consistency * 30)
```

### What This Tool Guarantees

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        WHAT THIS TOOL GUARANTEES                             │
├─────────────────────────────────────────────────────────────────────────────┤
│  Given two distorted versions of the SAME CONTENT, this tool identifies     │
│  which encode better preserves the original intent across 7 independent     │
│  degradation axes.                                                          │
│                                                                              │
│  The winner is determined by WHO WINS MORE AXES CONSISTENTLY.               │
│  Confidence reflects HOW CONSISTENTLY one version dominates.                │
│                                                                              │
│  ⚠️  This tool does NOT:                                                    │
│      - Measure absolute quality (only relative comparison)                  │
│      - Award points for resolution/bitrate/HDR format labels                │
│      - Count correlated metrics as independent votes                        │
│                                                                              │
│  ✅  Use this tool when:                                                     │
│      - Comparing different encodes of the SAME movie                        │
│      - Deciding between releases (web-dl vs remux vs encode)                │
│      - Understanding trade-offs (what each version does better)             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Removed: Quality Bonuses

The following bonuses have been **removed** because they don't guarantee quality:

| Old Bonus | Why Removed |
|-----------|-------------|
| Resolution Bonus | Same movie → resolution is implicit. Let detail+artifacts decide. |
| Bitrate Bonus | Bitrate ≠ quality. High bitrate can encode garbage. |
| HDR Format Bonus | Dolby Vision ≠ better encode. Fake DV exists. Bad HDR grading exists. |

### Scene-Level Analysis

The new system also tracks axis wins **per scene type**:

```
Winner: Version A
Confidence: Medium

Scene Analysis:
- Dark scenes: A wins
- Motion scenes: A wins  
- Bright HDR scenes: B wins
- Static detail scenes: Tie
```

This exposes the real-world trade-offs users care about when choosing releases.

### Confidence Interpretation

| Confidence | Meaning |
|------------|---------|
| ≥70% | Clear winner - one encode is demonstrably better |
| 50-70% | Moderate confidence - winner is better but margin is small |
| 30-50% | Low confidence - trade-off scenario, choose based on priorities |
| <30% | Very low confidence - encodes are essentially equivalent |

---

## Configuration

### SmartSamplingConfig

```python
from smart_sampler import SmartSamplingConfig

config = SmartSamplingConfig(
    very_dark_samples=4,      # Near-black scenes
    dark_samples=4,           # Dark scenes
    bright_samples=4,         # Bright scenes
    very_bright_samples=4,    # Near-white scenes
    midtone_samples=5,        # Normal lighting
    high_motion_samples=3,    # Action scenes
    high_detail_samples=3,    # Detailed textures
    skin_tone_samples=2,      # Faces/skin
    gradient_samples=3,       # Gradients (banding test)
)
```

### GPU Configuration

```python
# Check GPU availability
import cupy as cp
print(f"CuPy available: {cp.cuda.runtime.getDeviceCount() > 0}")

# Check PyTorch CUDA
import torch
print(f"PyTorch CUDA: {torch.cuda.is_available()}")
print(f"GPU: {torch.cuda.get_device_name(0)}")
```

---

## Troubleshooting

### Common Issues

#### 1. "No module named 'cv2'"
Install the single supported OpenCV build (never several OpenCV packages at once - they all own
the same `cv2/` folder and overwrite each other):
```bash
python -m pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless
python -m pip install --no-deps --force-reinstall "opencv-contrib-python>=4.8.0,<5"
```
See the README troubleshooting table for the full list of known failure modes.

#### 2. "CUDA out of memory"
```python
# Reduce batch size or use CPU
neural = NeuralIQA(device='cpu')
```

#### 3. "FFmpeg extraction slow for Dolby Vision"
The system automatically uses optimized parameters for DV files:
- `-map 0:v:0` to select base video layer
- `-pix_fmt rgb24` for reliable color conversion
- Longer timeouts (15-20s vs 10s)

#### 4. "numpy.asscalar AttributeError" (historical)
This came from the old `colormath` dependency. `colormath` has been removed; `color_analysis.py`
now computes CIEDE2000 with scikit-image (`skimage.color.deltaE_ciede2000`), so no shim is needed.

#### 5. "RuntimeWarning: invalid value encountered in divide"
Suppressed in motion_integrity.py and halo_detector.py:
```python
import warnings
warnings.filterwarnings('ignore', message='invalid value encountered in divide')
```

---

## API Reference

### Main Entry Points

```python
# GUI Application
python video_comparator_gui.py

# CLI Comparison
from enhanced_comparator import EnhancedVideoComparator

comparator = EnhancedVideoComparator(
    video1_path: str,                              # Path to first video
    video2_path: str,                              # Path to second video
    num_samples: int = 30,                         # Frame pairs to analyze
    use_full_resolution: bool = True,              # Native resolution analysis
    progress_callback: Callable[[float, str], None] = None,  # Progress updates
    logger: logging.Logger = None                  # Custom logger
)

result = comparator.compare()  # Returns EnhancedComparisonResult
```

### Report Generation

```python
from html_report_generator import HTMLReportGenerator

generator = HTMLReportGenerator()
html = generator.generate(
    result: EnhancedComparisonResult,
    video1_path: str,
    video2_path: str
)

with open('report.html', 'w') as f:
    f.write(html)
```

### Metadata Extraction

```python
from enhanced_comparator import MetadataExtractor

extractor = MetadataExtractor(logger=None)
metadata = extractor.extract(video_path: Path)  # Returns VideoMetadata
```

---

## Performance Benchmarks

### Test System
- CPU: AMD Ryzen 7
- GPU: NVIDIA RTX 3050 Ti (4GB VRAM)
- RAM: 16GB
- Storage: NVMe SSD

### Comparison Times

| Video Type | Resolution | Frames | Time |
|------------|------------|--------|------|
| SDR H.264 | 1080p | 20 | ~2 min |
| SDR HEVC | 4K | 20 | ~3 min |
| HDR10 HEVC | 4K | 20 | ~4 min |
| Dolby Vision | 4K | 20 | ~5 min |
| DV vs SDR | 4K vs 1080p | 25 | ~3.5 min |

### Memory Usage

| Component | VRAM | RAM |
|-----------|------|-----|
| Neural IQA (NIMA) | ~500MB | ~200MB |
| CuPy Operations | ~200MB | - |
| Frame Buffer (4K) | ~100MB | ~400MB |
| Total (Peak) | ~800MB | ~1GB |

---

## Version History

### v3.1.0 (December 30, 2025)
- Fixed NumPy 2.0 compatibility (colormath asscalar; colormath has since been replaced by scikit-image CIEDE2000)
- Optimized Dolby Vision frame extraction
- Parallel FFmpeg extraction (4x speedup)
- Suppressed expected numpy warnings
- Added comprehensive documentation

### v3.0.0 (December 28, 2025)
- Added GPU acceleration (CuPy)
- Added MS-SSIM metric
- Added batch Neural IQA processing
- Added full HDR subscores
- Added perceptual hashing
- Added codec family detection

### v2.0.0 (December 2025)
- Enhanced comparator with 26 metrics
- Full resolution analysis
- Smart scene-aware sampling
- HDR support (Dolby Vision, HDR10, HLG)

---

## License

Proprietary - see repository owner (consistent with `pyproject.toml`). The earlier "MIT" statement here was incorrect.

## Contributing

Contributions welcome! Please follow the existing code style and add tests for new features.

## Support

For issues and feature requests, please use the GitHub issue tracker.
