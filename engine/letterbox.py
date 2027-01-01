"""Find and remove black bars (letterbox / pillarbox) so two pictures are compared on their real picture area.

A UHD Blu-ray remux of a 2.39:1 film is stored as 3840x2160 with ~280 black rows above and below the picture; a
typical encode of the same film is cropped to 3840x1598. Stretching one onto the other (what a plain resize does)
squeezes the remux's picture and bars into the encode's frame: every full-reference metric, the colour comparison, the
motion measurements and the content fingerprints used to align the two files then compare different pictures.

Two tools, both cheap and deterministic:

* ``detect_active_area`` / ``probe_active_area``: the bars common to ALL sampled frames of one video, as a rectangle
  in fractions of the frame (so it applies to a frame at any size). Conservative: a dark scene whose rows happen to
  be black never shrinks the rectangle, because the bars must be black in every usable sample.
* ``strip_black_borders``: per-frame bars, used for the alignment fingerprints (no state needed). The dark side of a
  dark scene can look like a bar here, so the alignment never relies on it alone.
"""

from __future__ import annotations

import os
import subprocess
from typing import List, Optional, Sequence, Tuple

import numpy as np

from bounded_subprocess import run_bounded

# A row / column is a bar when nearly all of it is black: video black is 16 in limited range (0 in full range).
BAR_LEVEL = 30              # luma (0-255) at or below which a pixel counts as black
BAR_COVERAGE = 0.995        # share of a row / column that must be black for it to be part of a bar
MIN_BAR_FRACTION = 0.015    # ignore bars thinner than this share of the dimension (not worth cropping)
MIN_USABLE_FRAMES = 4       # frames with a visible picture needed before a rectangle is trusted
MAX_BARS_FRACTION = 0.75    # bars may not take more than this share of a dimension (else the frame is "dark")
MATCH_TOLERANCE = 0.01     # picture sizes this close (share of the dimension) are one size, found slightly differently
EDGE_TRIM = 0.0025           # share of the picture left out next to a removed bar (4 of 1598 rows), in both files
EDGE_MARGIN_PX = 1          # extra pixels (of the detection frame) trimmed inside the picture: the bar edge is not perfectly sharp

Rect = Tuple[float, float, float, float]      # (left, top, right, bottom) as fractions of the frame, 0..1


def _bar_extent(black_share: np.ndarray) -> Tuple[int, int]:
    """Leading and trailing run of 'bar' entries of a per-row (or per-column) black share."""
    is_bar = black_share >= BAR_COVERAGE
    n = len(is_bar)
    lead = 0
    while lead < n and is_bar[lead]:
        lead += 1
    trail = 0
    while trail < n - lead and is_bar[n - 1 - trail]:
        trail += 1
    return lead, trail


def frame_bars(gray: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """(top, bottom, left, right) bar sizes in pixels of one frame; None for a frame with no visible picture."""
    if gray.ndim == 3:
        gray = gray[..., 1] if gray.shape[2] >= 2 else gray[..., 0]
    black = gray <= BAR_LEVEL
    top, bottom = _bar_extent(black.mean(axis=1))
    left, right = _bar_extent(black.mean(axis=0))
    h, w = gray.shape[:2]
    if top + bottom >= MAX_BARS_FRACTION * h or left + right >= MAX_BARS_FRACTION * w:
        return None                                 # (almost) all black: a fade or a dark scene, tells nothing
    return top, bottom, left, right


def detect_active_area(gray_frames: Sequence[np.ndarray]) -> Optional[Rect]:
    """Rectangle (fractions) left after removing the bars that are black in every usable sample, or None.

    None means "do not crop": no bars worth removing, too few usable frames, or the frames disagree.
    """
    bars = []
    size = None
    for g in gray_frames:
        if g is None or g.size == 0:
            continue
        if size is None:
            size = g.shape[:2]
        elif g.shape[:2] != size:
            continue
        b = frame_bars(g)
        if b is not None:
            bars.append(b)
    if size is None or len(bars) < MIN_USABLE_FRAMES:
        return None
    h, w = size
    top, bottom, left, right = (min(b[i] for b in bars) for i in range(4))   # bars common to every frame
    if max(top, bottom) / h < MIN_BAR_FRACTION and max(left, right) / w < MIN_BAR_FRACTION:
        return None
    t = min(h // 2 - 2, top + EDGE_MARGIN_PX) if top else 0
    b_ = min(h // 2 - 2, bottom + EDGE_MARGIN_PX) if bottom else 0
    l_ = min(w // 2 - 2, left + EDGE_MARGIN_PX) if left else 0
    r_ = min(w // 2 - 2, right + EDGE_MARGIN_PX) if right else 0
    return (l_ / w, t / h, 1.0 - r_ / w, 1.0 - b_ / h)


def crop_to_rect(frame: np.ndarray, rect: Optional[Rect]) -> np.ndarray:
    """Crop ``frame`` (any size) to a rectangle given in fractions; even pixel boundaries."""
    if rect is None:
        return frame
    h, w = frame.shape[:2]
    x0, y0 = int(round(rect[0] * w)) & ~1, int(round(rect[1] * h)) & ~1
    x1, y1 = int(round(rect[2] * w)) & ~1, int(round(rect[3] * h)) & ~1
    if x1 - x0 < 16 or y1 - y0 < 16:
        return frame
    if (x0, y0, x1, y1) == (0, 0, w & ~1, h & ~1) or (x0, y0, x1, y1) == (0, 0, w, h):
        return frame
    return frame[y0:y1, x0:x1]


def match_areas(rect1: Optional[Rect], size1: Tuple[int, int], rect2: Optional[Rect],
                size2: Tuple[int, int]) -> Tuple[Optional[Rect], Optional[Rect]]:
    """Both rectangles, made to keep exactly one picture size when the two pictures really have one size.

    The bar edges are found to within a few rows. A remux cut to 1593 rows next to a 1598-row encode was then
    stretched to 1598, and that resampling blurred only the remux: it lost half its fine texture. ``size``
    is (width, height) of the stored frame. Different resolutions or shapes are returned unchanged.
    """
    if rect1 is None and rect2 is None:
        return rect1, rect2

    def area(rect, size):
        r = rect or (0.0, 0.0, 1.0, 1.0)
        return r[0] * size[0], r[1] * size[1], r[2] * size[0], r[3] * size[1]

    a1, a2 = area(rect1, size1), area(rect2, size2)
    for i in (0, 1):
        n1, n2 = a1[i + 2] - a1[i], a2[i + 2] - a2[i]
        if min(n1, n2) <= 0 or abs(n1 - n2) > MATCH_TOLERANCE * max(n1, n2):
            return rect1, rect2
    if rect1 is not None and rect2 is not None:
        if tuple(size1) != tuple(size2):
            return rect1, rect2
        common = (max(rect1[0], rect2[0]), max(rect1[1], rect2[1]), min(rect1[2], rect2[2]), min(rect1[3], rect2[3]))
        return common, common

    barred, size, target = (a1, size1, size2) if rect1 is not None else (a2, size2, size1)
    start = []
    for i in (0, 1):                                        # same centre, exact size, even start (4:2:0 colour)
        if target[i] > size[i]:
            return rect1, rect2
        s = int(round((barred[i] + barred[i + 2] - target[i]) / 4.0)) * 2
        start.append(max(0, min(s, size[i] - target[i])))
    fixed = (start[0] / size[0], start[1] / size[1], (start[0] + target[0]) / size[0], (start[1] + target[1]) / size[1])
    return (fixed, None) if rect1 is not None else (None, fixed)


def inner_areas(rect1: Optional[Rect], size1: Tuple[int, int], rect2: Optional[Rect],
                size2: Tuple[int, int]) -> Tuple[Optional[Rect], Optional[Rect]]:
    """The areas to MEASURE: both pictures without the outermost rows (or columns) where bars were removed.

    The line between picture and bar is a hard edge, or not, depending on how each file was cropped and encoded. It is
    not picture detail, but it is strong enough to decide the sharpness of a whole frame. No bars: (None, None).
    """
    if rect1 is None and rect2 is None:
        return None, None
    bars = [any(r is not None and (r[i] > 0 or r[i + 2] < 1) for r in (rect1, rect2)) for i in (0, 1)]
    out = []
    for rect, size in ((rect1, size1), (rect2, size2)):
        edges = list(rect or (0.0, 0.0, 1.0, 1.0))
        for i in (0, 1):
            if bars[i]:
                trim = max(2, 2 * int(round((edges[i + 2] - edges[i]) * size[i] * EDGE_TRIM / 2))) / size[i]
                edges[i], edges[i + 2] = edges[i] + trim, edges[i + 2] - trim
        out.append(tuple(edges))
    return out[0], out[1]


def strip_black_borders(frame: np.ndarray) -> np.ndarray:
    """Remove the bars of ONE frame (for alignment fingerprints); unchanged when there are none worth removing."""
    try:
        gray = frame if frame.ndim == 2 else frame[..., 1]
        b = frame_bars(gray)
        if b is None:
            return frame
        top, bottom, left, right = b
        h, w = gray.shape[:2]
        if max(top, bottom) / h < MIN_BAR_FRACTION and max(left, right) / w < MIN_BAR_FRACTION:
            return frame
        y0, y1 = (top + EDGE_MARGIN_PX if top else 0), h - (bottom + EDGE_MARGIN_PX if bottom else 0)
        x0, x1 = (left + EDGE_MARGIN_PX if left else 0), w - (right + EDGE_MARGIN_PX if right else 0)
        if y1 - y0 < 16 or x1 - x0 < 16:
            return frame
        return frame[y0:y1, x0:x1]
    except Exception:
        return frame


def probe_active_area(ffmpeg: str, video_path, duration_s: float, samples: int = 12, width: int = 1280,
                      timeout_s: float = 60.0) -> Optional[Rect]:
    """Read ``samples`` frames spread over the film (skipping the first and last 5 %) and detect the bars."""
    if not ffmpeg or not duration_s or duration_s <= 0:
        return None
    frames: List[np.ndarray] = []
    for i in range(samples):
        t = duration_s * (0.05 + 0.90 * (i + 0.5) / samples)
        cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-ss", f"{t:.3f}", "-i", str(video_path),
               "-map", "0:v:0", "-an", "-sn", "-frames:v", "1", "-vf", f"scale={width}:-2:flags=area,format=gray",
               "-f", "rawvideo", "-"]
        try:
            data = run_bounded(cmd, capture_output=True, timeout=timeout_s,
                               creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0).stdout
        except Exception:
            continue
        if not data or len(data) % width:
            continue
        frames.append(np.frombuffer(data, np.uint8).reshape(-1, width))
    return detect_active_area(frames)


def describe(rect: Optional[Rect], width: int, height: int) -> str:
    """Human-readable form for the log / report."""
    if rect is None:
        return "no black bars"
    x0, y0 = rect[0] * width, rect[1] * height
    x1, y1 = rect[2] * width, rect[3] * height
    return (f"picture area {int(round(x1 - x0))}x{int(round(y1 - y0))} inside {width}x{height} "
            f"(bars: top {int(round(y0))} px, bottom {int(round(height - y1))} px, "
            f"left {int(round(x0))} px, right {int(round(width - x1))} px)")
