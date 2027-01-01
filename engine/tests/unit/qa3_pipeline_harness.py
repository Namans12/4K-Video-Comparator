"""QA round 3 (2026-12-16): shared harness for the E1 pipeline tests.

Runs the REAL ``EnhancedVideoComparator.compare()`` tail (decision engine, demotion and retry,
low-alignment safeguards, winner resolution, audio tie-break, summary) and, when asked, the REAL
``VideoComparator._compare_with_enhanced`` export. Only the frame-level stages (metadata probing,
alignment, decoding, per-frame metrics, axis scoring) are replaced by fixed inputs.

Not a test module (no ``test_`` prefix); imported by the qa3 test files.
"""
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import enhanced_comparator as ec
from axis_scoring import AxisScoringEngine, AxisWinner

FIXTURE = Path(__file__).parent / "fixtures" / "qa3_full_pairs.json"

AXES = ["detail_preservation", "noise_handling", "compression_damage", "motion_integrity", "hdr_fidelity",
        "color_stability", "perceptual_quality", "texture_preservation", "information_preservation"]

HDR_INACTIVE_REASON = "HDR versus SDR: HDR delivery is assessed separately (see HDR assessment)"


def load_pairs():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def axis_entry(name, score_v1, score_v2, winner, margin=0.0, active=True, inactive_reason="", confidence=0.0):
    return SimpleNamespace(
        axis_name=name, display_name=name.replace("_", " ").title(), description="", active=active,
        inactive_reason=inactive_reason, winner=winner, margin=margin, significance=0.9,
        score_v1=float(score_v1), score_v2=float(score_v2), confidence=confidence,
        evidence_v1=float(score_v1), evidence_v2=float(score_v2), penalty_v1=0.0, penalty_v2=0.0,
        stability=1.0, stability_std=0.0)


def axes_from_fixture(rows, hdr_inactive):
    """Axis results as the real scorer hands them over: the archived scores, HDR marked inactive."""
    out = []
    for row in rows:
        inactive = hdr_inactive and row["name"] == "hdr_fidelity"
        out.append(axis_entry(
            row["name"], row["score_v1"], row["score_v2"], AxisWinner(row["winner"]), margin=row["margin"],
            active=not inactive, inactive_reason=HDR_INACTIVE_REASON if inactive else ""))
    return out


def counted_axes(v1, v2, total=9):
    """``total`` axes: the first v1 won by video 1, the next v2 by video 2, the rest tied (all active)."""
    out = []
    for i, name in enumerate(AXES[:total]):
        if i < v1:
            out.append(axis_entry(name, 62.0, 50.0, AxisWinner.VIDEO1, margin=12.0))
        elif i < v1 + v2:
            out.append(axis_entry(name, 50.0, 62.0, AxisWinner.VIDEO2, margin=12.0))
        else:
            out.append(axis_entry(name, 50.0, 50.0, AxisWinner.TIE))
    return out


def calibrated(raw, axes, alignment, hdr_mode="standard"):
    """The real calibration step (alignment, sampling, near-tie caps) for this axis outcome."""
    eng = AxisScoringEngine(confidence_calibration=True)
    eng.set_alignment_confidence(alignment)
    eng.set_sample_adequacy(1.0)
    eng.set_hdr_analysis_mode(hdr_mode)
    return eng._calibrate_confidence(raw, axes)


def axis_result(axes, confidence, notes=()):
    active = [a for a in axes if a.active]
    v1 = sum(1 for a in active if a.winner == AxisWinner.VIDEO1)
    v2 = sum(1 for a in active if a.winner == AxisWinner.VIDEO2)
    ties = sum(1 for a in active if a.winner == AxisWinner.TIE)
    winner = AxisWinner.VIDEO1 if v1 > v2 else AxisWinner.VIDEO2 if v2 > v1 else AxisWinner.TIE
    return SimpleNamespace(axis_results=axes, axis_wins_v1=v1, axis_wins_v2=v2, axis_ties=ties, winner=winner,
                           confidence=float(confidence), confidence_notes=list(notes), scene_analysis=[],
                           strengths_v1=[], strengths_v2=[], trade_offs=[])


def meta(name, hdr="SDR", audio=("E-AC-3", 6, 768), transfer=None):
    is_hdr = hdr not in ("SDR", "")
    return ec.VideoMetadata(
        path=Path(name), filename=name, file_size_bytes=1, duration_seconds=3600.0, frame_count=86400, fps=24.0,
        width=3840, height=2160, resolution_label="4K UHD", bit_depth=10, hdr_format=hdr,
        color_space="BT.2020" if is_hdr else "BT.709", color_primaries="BT.2020" if is_hdr else "BT.709",
        transfer_characteristics=transfer or ("SMPTE ST 2084" if is_hdr else "BT.709"), codec="hevc",
        codec_profile="", codec_family="H.265/HEVC", bitrate_kbps=20000, audio_codec=audio[0],
        audio_channels=audio[1], audio_bitrate_kbps=audio[2], perceptual_hash="")


def comparator(meta1, meta2, axis, alignment=0.95, audio_tiebreak=True, hdr_assessment=None):
    """An EnhancedVideoComparator whose frame stages are fixed; everything after axis scoring is real."""
    comp = ec.EnhancedVideoComparator.__new__(ec.EnhancedVideoComparator)
    comp.logger = logging.getLogger("qa3")
    comp.cancel_event = None
    comp.progress_callback = None
    comp.ffmpeg_input1 = comp.ffmpeg_input2 = None
    comp.video1_path, comp.video2_path = Path(meta1.filename), Path(meta2.filename)
    comp.num_samples, comp.samples_per_hour, comp.auto_adjust_samples = 30, 25, False
    comp.precision_mode = False
    comp.min_samples, comp.max_samples, comp.min_sample_adequacy = 15, 100, 0.8
    comp.disable_dv_analysis = True
    comp.enable_audio_tiebreaker = audio_tiebreak
    comp.audio_tiebreak_min_gap = 12.0
    comp.min_alignment_confidence = 0.75
    comp.require_alignment_for_hard_rules = True
    comp.confidence_calibration = True
    comp.use_full_resolution = True
    comp._hdr_analysis_mode_note = ""
    metas = {meta1.filename: meta1, meta2.filename: meta2}
    comp.metadata_extractor = SimpleNamespace(
        extract=lambda p, preferred_audio_languages=None: metas[Path(p).name])
    comp.smart_sampler = SimpleNamespace(
        align_videos=lambda a, b: SimpleNamespace(confidence=alignment, method="fingerprint_matching"),
        get_matched_frame_pairs=lambda a, b, num_pairs, alignment: [(i * 10, i * 10) for i in range(30)])
    frames = [ec.FramePairAnalysis(i * 10, i * 10, float(i), "midtone", {"mean_luma": (100.0, 100.0)})
              for i in range(30)]
    comp._analyze_frame_pairs = lambda pairs, m1, m2: (frames, {}, {})
    comp._aggregate_metrics = lambda results: ([], {})
    comp._setup_picture_area = lambda m1, m2: None
    comp._verify_same_content = lambda m1, m2: (True, 0.0, "")
    comp._setup_axis_engine = lambda *a, **k: (axis, {}, {})
    comp._analyze_dolby_vision = lambda m1, m2: (None, False)
    comp._get_hdr_warnings = lambda *a, **k: []

    if hdr_assessment is not None:
        def _assessment(dv_report):
            comp._hdr_assessment = hdr_assessment
            return hdr_assessment
        comp._build_hdr_assessment = _assessment
    return comp


def genuine_hdr_assessment(hdr_side=1):
    """HDR side measured genuine (as in the archived mixed pairs), the other side SDR."""
    sdr_side = 2 if hdr_side == 1 else 1
    return {"sdr_vs_hdr": True, "common_domain": True, "hdr_side": hdr_side, "decision": "",
            f"video{hdr_side}": {"verdict": "genuine", "reason": "measured highlights above SDR range"},
            f"video{sdr_side}": {"verdict": "sdr", "reason": "standard dynamic range"}}


def export_through_video_comparator(monkeypatch, comp, tmp_path):
    """Run the real VideoComparator._compare_with_enhanced around ``comp`` and return its results dict."""
    import video_comparator as vc

    monkeypatch.setattr(vc, "EnhancedVideoComparator", lambda *a, **k: comp)
    monkeypatch.setattr(vc, "build_enhanced_comparator_kwargs", lambda config, num_samples=None: {})
    vcomp = vc.MovieVideoComparator.__new__(vc.MovieVideoComparator)
    vcomp.config = SimpleNamespace(sample_count=30)
    vcomp.video1_path, vcomp.video2_path = comp.video1_path, comp.video2_path
    vcomp.logger = logging.getLogger("qa3.vc")
    vcomp.progress_callback = None
    vcomp.cancel_event = None
    return vcomp._compare_with_enhanced()
