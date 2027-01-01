#!/usr/bin/env python3
"""
Canonical luma brightness bands - the single source of truth for scene classification.

Three modules previously carried their own, mutually inconsistent thresholds:

    enhanced_comparator._classify_scene   dark < 50,  bright > 200          (3 bands)
    axis_scoring.SCENE_TYPES              dark 30-60, bright 180-220        (5 bands)
    smart_sampler                         dark < 50,  bright > 178,
                                          very_bright > 230                 (5 bands)

So the sampler binned a frame one way and the scorer another, and a frame at
brightness 190 was simultaneously "bright" and "midtone" depending on who asked.
Everything now derives from BANDS below.

Scale: mean luma on the 8-bit scale (0-255), which is what cv2 gives for an 8-bit
frame. Callers holding 10-bit data must scale to 8-bit first (see to_8bit_scale).

Band edges were checked against real content rather than picked by feel: sampling
True Detective S01E01 every 5 s (717 samples) gives 10.3% very_dark, 38.8% dark,
49.1% midtone, 1.4% bright, 0.4% very_bright - a distribution that actually
separates the shadow-heavy material where encodes differ most.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

# Ordered dark -> bright. Ranges are [low, high).
BANDS: "OrderedDict[str, Tuple[float, float]]" = OrderedDict([
    ("very_dark",   (0.0,   25.0)),
    ("dark",        (25.0,  60.0)),
    ("midtone",     (60.0,  150.0)),
    ("bright",      (150.0, 200.0)),
    ("very_bright", (200.0, 256.0)),
])

BAND_NAMES: List[str] = list(BANDS.keys())

# Named thresholds for callers that want scalars rather than ranges.
VERY_DARK_MAX = BANDS["very_dark"][1]      # 25.0
DARK_MAX = BANDS["dark"][1]                # 60.0
MIDTONE_MAX = BANDS["midtone"][1]          # 150.0
BRIGHT_MAX = BANDS["bright"][1]            # 200.0

# Bands considered "shadow-heavy". Encode differences concentrate here, so callers
# use this to check that a sample actually covers the material that matters.
DARK_BANDS: Tuple[str, ...] = ("very_dark", "dark")


def classify(brightness: float) -> str:
    """
    Map a mean-luma value (0-255) to a band name.

    Values outside the range clamp to the end bands rather than raising, because a
    slightly out-of-range mean (e.g. from full-range signalling) is not an error.
    """
    try:
        b = float(brightness)
    except (TypeError, ValueError):
        return "midtone"
    if b != b:                                   # NaN
        return "midtone"
    for name, (low, high) in BANDS.items():
        if low <= b < high:
            return name
    return BAND_NAMES[0] if b < 0 else BAND_NAMES[-1]


def is_dark(brightness: float) -> bool:
    """True when the frame falls in a shadow-heavy band."""
    return classify(brightness) in DARK_BANDS


def to_8bit_scale(value: float, bit_depth: int = 8) -> float:
    """
    Normalise a luma value from `bit_depth` to the 8-bit scale these bands assume.

    Mixing scales is the other way this classification goes wrong: a 10-bit mean of
    ~600 is midtone, but compared against 8-bit edges it reads as very_bright.
    """
    if bit_depth <= 8:
        return float(value)
    return float(value) / float(1 << (bit_depth - 8))


def distribution(brightnesses: List[float]) -> Dict[str, int]:
    """Count frames per band. Bands with no frames are present with a count of 0."""
    counts = {name: 0 for name in BAND_NAMES}
    for b in brightnesses:
        counts[classify(b)] += 1
    return counts


def coverage_report(brightnesses: List[float],
                    min_per_dark_band: int = 3) -> Tuple[bool, List[str]]:
    """
    Check whether a sampled set actually covers the shadow-heavy bands.

    Returns (adequate, notes). This is what stops the tool reporting a confident
    verdict on a shadow-heavy film whose dark scenes were never sampled.
    """
    counts = distribution(brightnesses)
    notes: List[str] = []
    dark_total = sum(counts[b] for b in DARK_BANDS)
    adequate = True

    if not brightnesses:
        return False, ["no frames sampled"]

    if dark_total < min_per_dark_band:
        adequate = False
        notes.append(
            f"only {dark_total} dark/very_dark frame(s) sampled - shadow behaviour "
            "is where encodes differ most, so this verdict may miss the deciding evidence"
        )
    empty = [b for b in BAND_NAMES if counts[b] == 0]
    if empty:
        notes.append(f"no frames sampled in band(s): {', '.join(empty)}")
    notes.append("sampled distribution: " + ", ".join(
        f"{b}={counts[b]}" for b in BAND_NAMES))
    return adequate, notes
