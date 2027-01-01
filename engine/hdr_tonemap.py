#!/usr/bin/env python3
"""Compare HDR and SDR pictures in ONE brightness domain, and measure whether HDR is real.

Why this exists
---------------
OpenCV hands the comparator 8-bit frames that still carry the file's own transfer curve:
an HDR10 / Dolby Vision frame holds PQ code values, an SDR frame holds gamma code values.
Sharpness, noise, texture and compression metrics computed on those two are NOT comparable
(a PQ picture looks "flat", has a very different code-value histogram, quantises its
shadows differently), so an HDR file lost on detail and texture axes purely because of its
encoding. For a pair that mixes HDR and SDR, both pictures are therefore first mapped to
what a display would show on an SDR screen (``tonemap_to_sdr``) and only then measured.

That mapping deliberately throws the HDR *benefit* away (the extra highlight range and
colour volume cannot be shown on an SDR screen). The benefit is judged separately, from
measurements, by ``assess_hdr_frames``: is the HDR genuine (real highlights well beyond SDR
white, not an SDR master in a PQ wrapper) and undamaged. The comparator combines the two:
a verified-genuine HDR file is credited for it, but only if its picture is not clearly worse.

Pure numpy / OpenCV; no torch.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from hdr_implementation import (
    FAKE_HDR_HEADROOM_NITS,
    FAKE_HDR_SUSTAINED_PEAK_NITS,
    hlg_signal_to_nits,
    pq_signal_to_nits,
)

# ITU-R BT.2408: HDR "reference white" (diffuse white) is 203 cd/m2 and corresponds to
# 100 % white of an SDR picture.
REFERENCE_WHITE_NITS = 203.0
# Everything below this fraction of SDR white is passed through 1:1; the range above it
# (203 nits up to the HDR peak) is rolled off smoothly into the remaining headroom.
SHOULDER_KNEE = 0.75
SDR_DISPLAY_GAMMA = 2.4        # BT.1886


def transfer_of(hdr_format: str, transfer_characteristics: str = "", dv_base_layer: Optional[str] = None) -> Optional[str]:
    """Which curve are the file's code values on: 'pq', 'hlg' or None (SDR / unknown).

    ``dv_base_layer`` is the Dolby Vision base-layer type from the RPU inspection
    ('HDR10' -> PQ, 'HLG' -> HLG). A Dolby Vision profile 5 stream (IPT-PQ-c2, no standard
    base layer) returns None: its decoded pixels cannot be interpreted, so they are left alone.
    """
    fmt = str(hdr_format or "").upper()
    tc = str(transfer_characteristics or "").upper()
    if fmt in ("", "SDR", "NONE"):
        return None
    if "DOLBY" in fmt or fmt == "DV":
        # The stream's OWN transfer tag describes the base-layer pixels the decoder hands over, so it
        # wins; the RPU's base-layer type is the fallback when the stream carries no usable tag.
        if "HLG" in tc or "ARIB" in tc:
            return "hlg"
        if "PQ" in tc or "2084" in tc:
            return "pq"
        base = str(dv_base_layer or "").upper()
        if base == "HLG":
            return "hlg"
        if base == "HDR10":
            return "pq"
        return None
    if "HLG" in fmt or "HLG" in tc or "ARIB STD-B67" in tc:
        return "hlg"
    return "pq"     # HDR10, HDR10+, plain "HDR": all PQ


def _shoulder(x: np.ndarray) -> np.ndarray:
    """Linear up to SHOULDER_KNEE, then an exponential roll-off that approaches 1.0."""
    x = np.maximum(np.asarray(x, dtype=np.float64), 0.0)
    span = 1.0 - SHOULDER_KNEE
    over = np.maximum(x - SHOULDER_KNEE, 0.0)
    return np.where(x <= SHOULDER_KNEE, x, SHOULDER_KNEE + span * (1.0 - np.exp(-over / span)))


def tonemap_lut(transfer: str) -> np.ndarray:
    """256-entry uint8 LUT: HDR 8-bit code value -> SDR-display 8-bit code value."""
    s = np.arange(256, dtype=np.float64) / 255.0
    nits = hlg_signal_to_nits(s) if transfer == "hlg" else pq_signal_to_nits(s)
    sdr_linear = np.clip(_shoulder(nits / REFERENCE_WHITE_NITS), 0.0, 1.0)
    code = np.power(sdr_linear, 1.0 / SDR_DISPLAY_GAMMA) * 255.0
    return np.clip(np.rint(code), 0, 255).astype(np.uint8)


_LUTS: Dict[str, np.ndarray] = {}


def tonemap_to_sdr(frame: np.ndarray, transfer: Optional[str]) -> np.ndarray:
    """Map an 8-bit HDR frame (BGR or gray) to SDR-display code values. Unchanged if ``transfer`` is None."""
    if transfer not in ("pq", "hlg") or frame is None:
        return frame
    if frame.dtype != np.uint8:
        # native 10/12/16-bit input: bring to 8 bits first
        top = float(frame.max()) if frame.size else 255.0
        scale = 255.0 / (1023.0 if top <= 1023 else 4095.0 if top <= 4095 else 65535.0)
        frame = np.clip(frame.astype(np.float32) * scale, 0, 255).astype(np.uint8)
    lut = _LUTS.get(transfer)
    if lut is None:
        lut = _LUTS[transfer] = tonemap_lut(transfer)
    import cv2
    return cv2.LUT(frame, lut)


def common_domain_transfers(t1: Optional[str], t2: Optional[str]) -> Dict[int, Optional[str]]:
    """Which side needs tone-mapping so both pictures are in the same domain? ({} = none).

    Same transfer on both sides (SDR/SDR, PQ/PQ, HLG/HLG): nothing to do, the code values
    are already comparable. Anything else: every HDR side is mapped to SDR.
    """
    if t1 == t2:
        return {}
    out: Dict[int, Optional[str]] = {}
    if t1:
        out[1] = t1
    if t2:
        out[2] = t2
    return out


# --------------------------------------------------------------------------- assessment

def frame_stats(frame: np.ndarray, transfer: str = "pq") -> Optional[Dict[str, float]]:
    """Luminance statistics of ONE decoded 8-bit HDR frame, in absolute nits (None if unusable)."""
    import cv2

    if frame is None or frame.size == 0:
        return None
    small = frame
    h, w = frame.shape[:2]
    if w > 640:
        small = cv2.resize(frame, (640, max(1, int(h * 640 / w))), interpolation=cv2.INTER_AREA)
    if small.dtype != np.uint8:
        top = float(small.max()) if small.size else 255.0
        small = np.clip(small.astype(np.float32) * (255.0 / (1023.0 if top <= 1023 else 65535.0)), 0, 255).astype(np.uint8)
    wcg = None
    if small.ndim == 3 and small.shape[2] >= 3:
        b, g, r = (small[:, :, i].astype(np.float32) for i in range(3))
        luma_code = 0.0593 * b + 0.6780 * g + 0.2627 * r       # BT.2020 weights on the non-linear signal
        wcg = float((cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[:, :, 1] > 180).mean() * 100.0)
    else:
        luma_code = small.astype(np.float32)
    signal = np.clip(luma_code / 255.0, 0.0, 1.0)
    nits = hlg_signal_to_nits(signal) if transfer == "hlg" else pq_signal_to_nits(signal)
    p999, p9999 = np.percentile(nits, [99.9, 99.99])
    return {
        "peak": float(p999), "headroom": float(p9999),
        "highlight_share": float((nits > REFERENCE_WHITE_NITS).mean() * 100.0),
        "black_share": float((nits < 0.05).mean() * 100.0),
        "wide_gamut": wcg,
    }


def summarize_stats(stats: Sequence[Optional[Dict[str, float]]], transfer: str = "pq",
                    declared_peak_nits: Optional[float] = None) -> Dict[str, Any]:
    """Turn per-frame statistics into the HDR-delivery verdict.

    Reported (absolute nits, from the PQ / HLG curve):
      sustained_peak_nits   90th percentile over frames of each frame's 99.9th-percentile luma
      headroom_nits         brightest 99.99th-percentile luma of any frame
      highlight_share_pct   share of pixels brighter than SDR reference white (203 nits)
      wide_gamut_share_pct  share of strongly saturated pixels (colour volume beyond Rec.709 usage)
      shadow_floor_pct      share of near-black pixels
    declared_peak_nits: the grade's own peak from metadata stored in the file itself (Dolby Vision RPU
      L1 MaxCLL). It counts only when the frames corroborate it: a dark film sampled at 60 places can
      legitimately show a lower peak than its brightest scene.
    verdict:
      'genuine'   real highlight headroom: some frame > 400 nits, or sustained > 250 nits, or the RPU's own
                  peak is > 400 nits and the sampled frames reach at least half of it
      'limited'   HDR with modest headroom: highlights clearly above SDR white (203 nits) exist, but the
                  grade never goes far beyond it (a dark or restrained grade; still real HDR)
      'fake'      nothing meaningfully above SDR white anywhere: an SDR grade in an HDR container
      'unknown'   no usable frames
    """
    good = [x for x in stats if x]
    if not good:
        return {"verdict": "unknown", "reason": "no frames to measure", "frames": 0}
    sustained = float(np.percentile([x["peak"] for x in good], 90))
    headroom = float(np.max([x["headroom"] for x in good]))
    declared = float(declared_peak_nits) if declared_peak_nits else None
    corroborated = bool(declared and declared > FAKE_HDR_HEADROOM_NITS and headroom >= 0.5 * declared)
    genuine = (sustained > FAKE_HDR_SUSTAINED_PEAK_NITS or headroom > FAKE_HDR_HEADROOM_NITS or corroborated)
    # "above SDR white" means a real margin over the 203-nit reference, not a few percent of overshoot
    share = float(np.mean([x["highlight_share"] for x in good]))
    above_sdr_white = headroom > 1.15 * REFERENCE_WHITE_NITS and share >= 0.02
    declared_txt = f"; the file's own metadata says its brightest content is {declared:.0f} nits" if declared else ""
    if genuine:
        verdict = "genuine"
        reason = (f"real HDR highlights: sustained peak {sustained:.0f} nits, brightest {headroom:.0f} nits "
                  f"(SDR white is {REFERENCE_WHITE_NITS:.0f}){declared_txt}")
    elif above_sdr_white:
        verdict = "limited"
        reason = (f"HDR with modest headroom: highlights reach {headroom:.0f} nits "
                  f"({share:.2f}% of pixels above SDR white, {REFERENCE_WHITE_NITS:.0f} nits){declared_txt}")
    else:
        verdict = "fake"
        reason = (f"nothing meaningfully brighter than SDR white (sustained peak {sustained:.0f} nits, "
                  f"brightest {headroom:.0f}): an SDR grade in an HDR container{declared_txt}")
    wcg = [x["wide_gamut"] for x in good if x.get("wide_gamut") is not None]
    return {
        "verdict": verdict, "reason": reason, "frames": len(good), "transfer": transfer,
        "declared_peak_nits": round(declared, 1) if declared else None,
        "sustained_peak_nits": round(sustained, 1), "headroom_nits": round(headroom, 1),
        "highlight_share_pct": round(float(np.mean([x["highlight_share"] for x in good])), 2),
        "wide_gamut_share_pct": round(float(np.mean(wcg)), 2) if wcg else None,
        "shadow_floor_pct": round(float(np.mean([x["black_share"] for x in good])), 2),
    }


def assess_hdr_frames(frames: Sequence[np.ndarray], transfer: str = "pq") -> Dict[str, Any]:
    """Measure, from decoded 8-bit HDR frames, whether the HDR is genuine (see summarize_stats)."""
    return summarize_stats([frame_stats(f, transfer) for f in frames], transfer)


def hdr_assessment_lines(assessment: Optional[Dict[str, Any]]) -> List[str]:
    """Plain-text lines for the reports (empty when there is nothing to say)."""
    if not assessment:
        return []
    lines: List[str] = []
    if assessment.get("common_domain"):
        lines.append("Both pictures were mapped to what an SDR display shows before the pixel metrics ran "
                     "(HDR and SDR code values are not comparable otherwise).")
    for side in (1, 2):
        info = assessment.get(f"video{side}") or {}
        verdict = info.get("verdict")
        if verdict == "sdr":
            lines.append(f"Video {side}: standard dynamic range.")
        elif verdict in ("genuine", "limited", "fake"):
            head = {"genuine": "GENUINE HDR", "limited": "REAL HDR, MODEST HEADROOM",
                    "fake": "FAKE HDR (SDR grade in an HDR container)"}[verdict]
            extra = []
            if info.get("highlight_share_pct") is not None:
                extra.append(f"{info['highlight_share_pct']:.1f}% of pixels above SDR white")
            if info.get("wide_gamut_share_pct") is not None:
                extra.append(f"{info['wide_gamut_share_pct']:.1f}% strongly saturated")
            if info.get("dolby_vision"):
                extra.append(f"Dolby Vision {info['dolby_vision']}")
            lines.append(f"Video {side}: {head} - {info.get('reason', '')}" + (f"; {'; '.join(extra)}" if extra else ""))
        elif verdict == "unjudgeable":
            lines.append(f"Video {side}: {info.get('reason', '')} - its decoded pixels are not its true picture, so it cannot be judged against SDR by measurement.")
        elif verdict == "unknown":
            lines.append(f"Video {side}: HDR delivery could not be measured ({info.get('reason', '')}).")
    if assessment.get("decision"):
        lines.append(f"How the dynamic-range question was settled: {assessment['decision']}")
    return lines
