#!/usr/bin/env python3
"""
HTML Report Generator
Creates the standalone HTML comparison report, plus the shared readers the text reports use.

The report repeats the comparison result; it never recounts or re-decides it. Every number shown comes from
the result's own fields (winner, decision stage, rule, confidence, axis results with their active flags,
the score calculation record, the measured metrics). Older saved results lack some fields; the readers
below fill the gaps with safe defaults and never with a manufactured 50 or 0.
"""

import html as _html
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime


def _num(value: Any, default: float = 0.0) -> float:
    """Finite float for display; None / NaN / inf / non-numeric fall back to ``default``."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def _finite(value: Any) -> Optional[float]:
    """The value as a finite float, or None when it is missing, failed (NaN / inf) or not a number."""
    if value is None or isinstance(value, bool):
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _esc(value: Any) -> str:
    """Text for the page: file names, magnet display names and engine text are never markup."""
    return _html.escape("" if value is None else str(value), quote=True)


# =============================================================================
# Shared readers (HTML and text reports)
# =============================================================================

NOT_MEASURED = "not measured"
HDR_IMPLEMENTATION_METRICS = ('hdr_implementation', 'hdr_shadow_score', 'hdr_midtone_score',
                              'hdr_highlight_score')
SDR_HDR_METRIC_REASON = "one file is SDR: no HDR implementation to grade"
INACTIVE_HDR_REASON = "HDR versus SDR: HDR delivery is assessed separately (see HDR assessment)"
_ACRONYMS = {'piqe': 'PIQE', 'brisque': 'BRISQUE', 'niqe': 'NIQE', 'ssim': 'SSIM', 'ms_ssim': 'MS-SSIM',
             'neural_iqa': 'Neural IQA', 'vmaf': 'VMAF', 'psnr': 'PSNR', 'lpips': 'LPIPS', 'dists': 'DISTS'}
# Words that are written in capitals inside longer metric names ('hdr_shadow_score' -> 'HDR Shadow Score').
_ACRONYM_WORDS = {'hdr': 'HDR', 'sdr': 'SDR', 'iqa': 'IQA', 'ssim': 'SSIM', 'vmaf': 'VMAF', 'psnr': 'PSNR',
                  'piqe': 'PIQE', 'brisque': 'BRISQUE', 'niqe': 'NIQE', 'dv': 'DV', 'rpu': 'RPU'}
_SIDES = ('video1', 'video2')
# Weighted picture scores closer than this are "within 1 point" (the same gap as videosuite.ranking.DEMOTED_TIE_GAP).
CLOSE_SCORE_GAP = 1.0


def fmt_measure(value: Any) -> str:
    """A measured metric value: 2 decimals from 10 up, 3 below; missing or failed values say so."""
    v = _finite(value)
    if v is None:
        return NOT_MEASURED
    return f"{v:.2f}" if abs(v) >= 10 else f"{v:.3f}"


def fmt_score(value: Any, digits: int = 2) -> str:
    v = _finite(value)
    return NOT_MEASURED if v is None else f"{v:.{digits}f}"


def format_fps(fps: Any) -> str:
    """Frame rate for people: '23.976 fps (24000/1001)'; zero or missing is 'unknown'."""
    v = _finite(fps)
    if v is None or v <= 0:
        return "unknown"
    for num, den in ((24000, 1001), (30000, 1001), (60000, 1001)):
        exact = num / den
        if abs(v - exact) / exact <= 1e-4:
            return f"{exact:.3f} fps ({num}/{den})"
    return f"{v:.3f} fps"


def fps_words(video: Dict[str, Any]) -> str:
    """The frame rate of a report's ``metadata.video`` block: the average, or 'variable (12.05 to 24.39 fps; 23.976 average)'."""
    fps = video.get('fps', video.get('frame_rate'))
    if video.get('fps_mode') != 'vfr':
        return format_fps(fps)
    low, high, average = _finite(video.get('fps_min')), _finite(video.get('fps_max')), _finite(fps)
    parts = [f"{low:.2f} to {high:.2f} fps"] if low and high else []
    if average and average > 0:
        parts.append(f"{average:.3f} average")
    return "variable" + (f" ({'; '.join(parts)})" if parts else "")


# Where a video bitrate came from, in plain words. A whole-file rate is never used as a video rate any more; reports
# saved before that rule can still carry it.
BITRATE_SOURCE_WORDS = {
    'mediainfo_track': "from the video track",
    'ffprobe_stream': "from the video track",
    'stream_size_duration': "video track size divided by its length",
    'mediainfo_nominal': "the target rate written by the encoder",
    'ffprobe_stream_tag': "from the file's tag",
    'container_minus_audio': "estimated: file total minus audio",
    'ffprobe_format': "whole file, audio included",
}
BITRATE_UNKNOWN = "not recorded in the file"


def bitrate_words(bits_per_second: Any, source: Any = None) -> str:
    """'9.21 Mbps (estimated: file total minus audio)', or 'not recorded in the file' for a missing rate."""
    v = _finite(bits_per_second)
    if v is None or v <= 0:
        return BITRATE_UNKNOWN
    words = BITRATE_SOURCE_WORDS.get(str(source or ''))
    return f"{v / 1_000_000:.2f} Mbps" + (f" ({words})" if words else "")


def audio_text(codec: Any, channels: Any = None, bitrate_kbps: Any = None) -> str:
    """'AAC 2ch, 192 kbps'; an unknown channel count or bitrate is left out, never shown as 0."""
    count, rate = _finite(channels) or 0, _finite(bitrate_kbps) or 0
    return (str(codec or '').strip() or "Unknown") + (f" {int(count)}ch" if count > 0 else "") + (
        f", {int(rate)} kbps" if rate > 0 else "")


def format_duration(seconds: Any) -> str:
    """Duration for people: '2 h 25 min 0.65 s'; zero or missing is 'unknown'."""
    v = _finite(seconds)
    if v is None or v <= 0:
        return "unknown"
    hours = int(v // 3600)
    minutes = int((v - hours * 3600) // 60)
    rest = v - hours * 3600 - minutes * 60
    parts = []
    if hours:
        parts.append(f"{hours} h")
    if hours or minutes:
        parts.append(f"{minutes} min")
    parts.append(f"{rest:.2f} s")
    return " ".join(parts)


def _engine_identity() -> Dict[str, str]:
    out = {}
    try:
        from videosuite import __version__
        out['engine_version'] = str(__version__)
    except Exception:
        pass
    try:
        from videosuite.pixel import ENGINE_TAG
        out['engine_tag'] = str(ENGINE_TAG)
    except Exception:
        pass
    return out


def _identity_text(ident: Dict[str, Any]) -> str:
    parts = []
    if ident.get('engine_version'):
        parts.append(f"Comparison engine (VideoSuite) {ident['engine_version']}")
    if ident.get('engine_tag'):
        parts.append(f"engine tag {ident['engine_tag']}")
    return ", ".join(parts)


def version_text() -> str:
    """The real product and engine versions of THIS code, when they can be read; nothing is invented."""
    return _identity_text(_engine_identity())


def provenance_record() -> Dict[str, Any]:
    """Saved with every JSON result: which engine measured it, and when (the report repeats it, never re-dates it)."""
    return dict(_engine_identity(), product="4K Video Comparator",
                measured_at=datetime.now().isoformat(timespec='seconds'))


def provenance_lines(data: Dict[str, Any]) -> Dict[str, str]:
    """'measured' (header), 'measured_by' and 'rendered_by' (footer) for a result, old or new.

    A result saved with ``provenance`` names the engine and time that measured it. An older result has none: the
    report says so and names the current engine only as the one that made the page, never as the one that measured.
    """
    prov = data.get('provenance') if isinstance(data.get('provenance'), dict) else None
    now = _engine_identity()
    if prov:
        when = str(prov.get('measured_at') or '').replace('T', ' ')[:16] or "not recorded"
        measured_by = f"Measured by: {_identity_text(prov) or 'engine not recorded'}, on {when}."
        rendered_by = ""
        if prov.get('engine_tag') != now.get('engine_tag'):
            rendered_by = (f"Page made by: {_identity_text(now)} (this page only; the measurements were not re-run).")
        return {'measured': f"Measured: {when}", 'measured_by': measured_by, 'rendered_by': rendered_by}
    return {'measured': "Measured: not recorded (older result)",
            'measured_by': "Measured by: not recorded (an older result).",
            'rendered_by': f"Page made by: {_identity_text(now)} (this page only; the measurements were not re-run)."}


def _videos(data: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    v1 = data.get('video1', data.get('video1_analysis', {})) or {}
    v2 = data.get('video2', data.get('video2_analysis', {})) or {}
    return v1, v2


def _names(data: Dict[str, Any]) -> Dict[str, str]:
    v1, v2 = _videos(data)
    return dict(zip(_SIDES, distinct_names(str(v1.get('filename', 'Video 1')), str(v2.get('filename', 'Video 2')),
                                           v1.get('folder'), v2.get('folder'))))


def folder_name(path: Any) -> Optional[str]:
    """The name of the folder a file is in (never the whole path), or None when it is not known."""
    parent = Path(str(path)).parent
    return parent.name or parent.drive.replace("\\", "/").rsplit("/", 1)[-1] or None


def distinct_names(name1: str, name2: str, folder1: Any = None, folder2: Any = None) -> Tuple[str, str]:
    """The two file names for people. Names that differ only in capitals, or not at all, get their folder: 'A.mkv (in Blu-ray)'."""
    if name1.casefold() != name2.casefold():
        return name1, name2
    if folder1 and folder2 and str(folder1).casefold() != str(folder2).casefold():
        return f"{name1} (in {folder1})", f"{name2} (in {folder2})"
    return f"{name1} (the first file)", f"{name2} (the second file)"


def _title(name: str) -> str:
    if name in _ACRONYMS:
        return _ACRONYMS[name]
    return " ".join(_ACRONYM_WORDS.get(w, w.capitalize()) for w in str(name).split('_'))


def metric_display_name(name: str) -> str:
    """The proper name of a metric for people: 'ssim' -> 'SSIM', 'ms_ssim' -> 'MS-SSIM', 'noise_level' -> 'Noise Level'."""
    return _title(name)


# Raw codec IDs (Matroska codec IDs, MP4 sample entries, ffprobe names) to one plain label per stream.
_CODEC_LABELS = (
    (('hevc', 'h265', 'h.265', 'hvc1', 'hev1', 'x265', 'mpegh'), "HEVC (H.265)"),
    (('avc', 'h264', 'h.264', 'x264'), "AVC (H.264)"),
    (('av1', 'av01'), "AV1"),
    (('vp9', 'vp09'), "VP9"),
    (('vp8', 'vp08'), "VP8"),
    (('vvc', 'h266', 'h.266', 'vvc1', 'vvi1'), "VVC (H.266)"),
    (('mpeg2', 'mpeg-2', 'mp2v'), "MPEG-2"),
    (('vc-1', 'vc1', 'wvc1'), "VC-1"),
)


def codec_label(raw: Any) -> str:
    """One plain label for a stream's codec ('V_MPEGH/ISO/HEVC' and 'hev1' are both 'HEVC (H.265)').

    An ID that is not recognised is shown as it is; a missing one is 'unknown'. The raw ID stays in the JSON.
    """
    text = "" if raw is None else str(raw).strip()
    if not text:
        return "unknown"
    low = text.lower()
    for keys, label in _CODEC_LABELS:
        if any(k in low for k in keys):
            return label
    return text


def axis_rows(comparison: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Axis rows with a resolved ``active`` flag and reason.

    New results carry ``active`` / ``inactive_reason``. Older results have no flag: there the HDR axis is
    inactive exactly when the pair was HDR versus SDR (the engine already disabled it, but did not say so).
    """
    mode = comparison.get('hdr_analysis_mode')
    out = []
    for a in comparison.get('axis_results') or []:
        if not isinstance(a, dict):
            continue
        name = a.get('name', '')
        flag = a.get('active')
        hdr_mixed = name == 'hdr_fidelity' and mode == 'sdr_vs_hdr'
        active = (not hdr_mixed) if flag is None else bool(flag)
        reason = a.get('inactive_reason') or ''
        if not active and not reason:
            reason = INACTIVE_HDR_REASON if hdr_mixed or name == 'hdr_fidelity' else "no valid measurement"
        row = dict(a)
        row.update(active=active, inactive_reason=reason, label=a.get('display_name') or _title(name))
        out.append(row)
    return out


def picture_counts(comparison: Dict[str, Any]) -> Dict[str, Any]:
    """The result's own axis counts. They are read, not recounted; only a result without them is counted."""
    rows = axis_rows(comparison)
    active = [r for r in rows if r['active']]

    def read(key, fallback):
        v = comparison.get(key)
        return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else fallback

    v1 = read('video1_wins', sum(1 for r in active if r.get('winner') == 'video1'))
    v2 = read('video2_wins', sum(1 for r in active if r.get('winner') == 'video2'))
    ties = read('ties', sum(1 for r in active if r.get('winner') == 'tie'))
    return {'v1': v1, 'v2': v2, 'ties': ties, 'compared': v1 + v2 + ties,
            'not_compared': [(r['label'], r['inactive_reason']) for r in rows if not r['active']]}


def _sdr_side(data: Dict[str, Any]) -> Optional[str]:
    v1, v2 = _videos(data)
    sdr = [side for side, v in zip(_SIDES, (v1, v2))
           if str(((v.get('metadata') or {}).get('video') or {}).get('hdr_format_commercial') or 'SDR')
           .upper() == 'SDR']
    return sdr[0] if len(sdr) == 1 else None


def display_even(value1: Any, value2: Any, margin: Any = None) -> bool:
    """True when two measured values are the same at the precision the reports show, so no winner is named for them.

    Display only: the axis scores use the full values.
    """
    v1, v2, m = _finite(value1), _finite(value2), _finite(margin)
    if v1 is None or v2 is None:
        return False
    return fmt_measure(v1) == fmt_measure(v2) or (m is not None and f"{abs(m):.1f}" == "0.0")


def metric_rows(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Measured metrics, each bound to its value, direction and whether it counted.

    Missing, failed or inapplicable values are shown as such and win nothing; real zeros stay zeros.
    """
    comparison = data.get('comparison') or {}
    cats = comparison.get('category_winners') or {}
    mixed = comparison.get('hdr_analysis_mode') == 'sdr_vs_hdr'
    sdr_side = _sdr_side(data)
    out = []
    for name, m in cats.items():
        if not isinstance(m, dict):
            continue
        values = {'video1': _finite(m.get('video1_value')), 'video2': _finite(m.get('video2_value'))}
        texts = {side: fmt_measure(values[side]) for side in _SIDES}
        hib = m.get('higher_is_better')
        direction = 'higher is better' if hib is True else 'lower is better' if hib is False else ''
        winner = m.get('winner', 'tie')
        reason = str(m.get('exclusion_reason') or '')
        counted = m.get('counted_in_score', True) is not False
        if winner == 'not_applicable' or (mixed and name in HDR_IMPLEMENTATION_METRICS):
            result = 'not_applicable'
            counted = False
            reason = reason or SDR_HDR_METRIC_REASON
            if sdr_side:
                texts[sdr_side] = "not applicable (SDR file)"
        elif values['video1'] is None or values['video2'] is None:
            result, counted = 'not_measured', False
            reason = "a value was not measured"
        else:
            result = winner if winner in ('video1', 'video2') else 'tie'
        margin = _finite(m.get('margin_percent', m.get('percentage_diff')))
        if result in _SIDES and display_even(values['video1'], values['video2'], margin):
            result = 'tie'
        difference = f"+{margin:.1f}%" if result in _SIDES and margin and margin > 0 else "-"
        out.append({
            'name': name, 'label': _title(name), 'category': m.get('category', ''), 'video1': texts['video1'],
            'video2': texts['video2'], 'direction': direction, 'result': result, 'difference': difference,
            'counted': counted, 'reason': reason, 'note': str(m.get('explanation') or ''),
        })
    return out


RESULT_WORDS = {'video1': 'Video 1', 'video2': 'Video 2', 'tie': 'Even', 'not_applicable': 'not applicable',
                'not_measured': 'No result'}


# ----------------------------------------------------------------------------- the picture result on its own
# ONE definition, used by the engine (enhanced_comparator._final_confidence), these reports and the ranking
# (videosuite.ranking.pair_from_report): what the measured pictures said, apart from any rule or preference.
PICTURE_SAME = 'picture_same'              # every compared axis tied (or the files are equivalent)
PICTURE_BALANCED = 'picture_balanced'      # differences both ways, no overall picture lead
PICTURE_UNCERTAIN = 'picture_uncertain'    # the frames could not be matched well enough to call a difference
NO_LEAD_BASES = (PICTURE_SAME, PICTURE_BALANCED, PICTURE_UNCERTAIN)
KNOWN_BASES = NO_LEAD_BASES + ('measured_picture', 'rule_against_picture')
# Stages where a rule, a preference or the audio picked the file rather than the measured pictures.
PICK_STAGES = ('hard_rules', 'tie_break', 'audio_tie_break', 'equivalence_override')
# The engine's own note when weak frame alignment turned a near tie into a tie (enhanced_comparator).
LOW_ALIGNMENT_TIE_NOTE = "Low alignment confidence + near-tie axis result treated as tie"
# comparison.match_warning: said when a pick stands although the engine capped its confidence for weak frame alignment.
PARTLY_MATCHED_TEXT = "The frames of the two files matched only partly, so treat this as a hint."
# The error of a comparison that was refused; videosuite.pixel.failure_reason looks for it in the engine's log.
DIFFERENT_PICTURES_TEXT = "No place was found where the two files show the same picture, so they were not compared."


def _axes_words(n: int) -> str:
    return f"{n} axis" if n == 1 else f"{n} axes"


def classify_picture(winner: str, stage: str, v1_wins: int, v2_wins: int, equivalent: bool = False,
                     low_alignment_tie: bool = False) -> Tuple[str, str]:
    """(confidence_basis, picture_leader) from a result's decision fields.

    ``picture_leader`` is the file the measured pictures favoured, or 'tie' when they show no overall lead:
    the winner when the measurements decided (axis count or weighted scores), the axis count when a rule,
    a preference or the audio picked the file. ``confidence_basis`` says what kind of picture result it is.
    """
    if equivalent:
        return PICTURE_SAME, 'tie'
    if winner not in _SIDES and low_alignment_tie:
        return PICTURE_UNCERTAIN, 'tie'
    if winner in _SIDES and stage not in PICK_STAGES:
        return 'measured_picture', winner
    if v1_wins == v2_wins:
        return (PICTURE_SAME if v1_wins == 0 else PICTURE_BALANCED), 'tie'
    leader = 'video1' if v1_wins > v2_wins else 'video2'
    if winner not in _SIDES or stage != 'hard_rules':
        # The engine declined to call it (the axis count and the weighted scores disagree, or the evidence was too
        # thin) and a tie-break, or nothing, picked the file.
        return PICTURE_BALANCED, 'tie'
    return ('measured_picture' if winner == leader else 'rule_against_picture'), leader


def picture_words(basis: str, v1_wins: int, v2_wins: int) -> str:
    """The plain phrase for a result with no overall picture lead ('' for the other bases)."""
    if basis == PICTURE_SAME:
        return "the pictures measure the same"
    if basis == PICTURE_UNCERTAIN:
        return "the frames could not be matched well enough to call a difference"
    if basis == PICTURE_BALANCED:
        if v1_wins == v2_wins:
            return f"each file measured better on {_axes_words(v1_wins)}; no overall picture lead"
        return (f"the measurements were too mixed to call (Video 1 won {_axes_words(v1_wins)}, Video 2 won "
                f"{_axes_words(v2_wins)}); no overall picture lead")
    return ""


def picture_view(comparison: Dict[str, Any]) -> Dict[str, Any]:
    """The picture result of a saved comparison: basis, leader, the leader's measured confidence and the counts.

    New results store it (``confidence_basis``, ``picture_leader``, ``picture_leader_confidence``). Older results
    (and the unshipped interim basis 'picture_tie') get the same answer from ``classify_picture`` on their stored
    counts and decision stage. In older results a rule pick against the measured axes exported the other file's
    measured lead as its confidence, so that number is the lean, not the pick's confidence. ``counts_known`` is
    False when the result has neither stored counts nor axis rows.
    """
    comparison = comparison or {}
    counts = picture_counts(comparison)
    known = bool(comparison.get('axis_results')) or any(
        isinstance(comparison.get(k), (int, float)) and not isinstance(comparison.get(k), bool)
        for k in ('video1_wins', 'video2_wins', 'ties'))
    stored = comparison.get('confidence_basis')
    if stored in KNOWN_BASES:
        leader = comparison.get('picture_leader')
        if leader not in ('video1', 'video2', 'tie'):
            leader = classify_picture(str(comparison.get('winner')), str(comparison.get('decision_stage') or ''),
                                      counts['v1'], counts['v2'])[1]
        return {'basis': stored, 'leader': leader, 'leader_confidence': _finite(comparison.get('picture_leader_confidence')),
                'counts': counts, 'counts_known': known}
    winner = comparison.get('winner', 'tie')
    stage = str(comparison.get('decision_stage') or '')
    equivalent = (comparison.get('classification') == 'equivalence' or stage == 'equivalence_override'
                  or comparison.get('is_equivalent') is True)
    low = any(LOW_ALIGNMENT_TIE_NOTE in str(n) for n in comparison.get('confidence_notes') or [])
    basis, leader = classify_picture(winner, stage, counts['v1'], counts['v2'], equivalent, low)
    conf = _finite(comparison.get('confidence_score'))
    lead = conf if basis in ('measured_picture', 'rule_against_picture') else None
    return {'basis': basis, 'leader': leader, 'leader_confidence': lead, 'counts': counts, 'counts_known': known}


# ----------------------------------------------------------------------------- the lean, said with its basis
# The lean (``picture_leader`` for a rule pick) is the file that won more picture checks (axes). Every sentence that
# states it names that basis, and adds what the overall picture scores say when they are close or favour the other
# file, so a reader never sees "leaned to X" next to a higher score for Y without the explanation. Used by the
# reports, the engine's summary and meaning, and the ranking's rule sentence.

def _other_side(side: str) -> str:
    return 'video2' if side == 'video1' else 'video1'


def checks_won_text(leader_name: str, other_name: str, leader_won: int, other_won: int, even: int) -> str:
    """'ETHEL won 2 picture checks, this file won none, 6 were even'."""
    checks = "picture check" if leader_won == 1 else "picture checks"
    return (f"{leader_name} won {leader_won} {checks}, {other_name} won {other_won if other_won else 'none'}, "
            f"{even} {'was' if even == 1 else 'were'} even")


def _favoured(scores: Optional[Dict[str, Optional[float]]]) -> Optional[str]:
    if not scores or any(scores.get(s) is None for s in _SIDES) or scores['video1'] == scores['video2']:
        return None
    return 'video1' if scores['video1'] > scores['video2'] else 'video2'


def lean_score_note(leader: str, names: Dict[str, str], scores: Optional[Dict[str, Any]],
                    averages: Optional[Dict[str, Any]] = None) -> str:
    """What the overall picture scores say beside a lean by picture checks won ('' when nothing needs saying).

    ``scores`` are the overall (weighted) picture scores per side, ``averages`` the picture averages when the report
    also shows them. Said only when the scores are within CLOSE_SCORE_GAP or favour the file that won fewer checks.
    Each number is labelled with its file ('56.81 for the recommended file, 56.37 for the other file'), favoured
    file first.
    """
    if leader not in _SIDES:
        return ""
    s = {side: _finite((scores or {}).get(side)) for side in _SIDES}
    if s['video1'] is None or s['video2'] is None:
        return ""
    a = {side: _finite((averages or {}).get(side)) for side in _SIDES} if averages else None
    if a and (a['video1'] is None or a['video2'] is None):
        a = None
    other = _other_side(leader)

    def each(v):
        return f"{v[other]:.2f} for {names[other]}, {v[leader]:.2f} for {names[leader]}"

    close = abs(s['video1'] - s['video2']) < CLOSE_SCORE_GAP
    within = f"the overall picture scores are within {CLOSE_SCORE_GAP:g} point of each other"
    if _favoured(s) == other:
        head = (f"{within} and slightly favour {names[other]}" if close
                else f"the overall picture scores favour {names[other]}")
        nums = f"weighted decision scores {each(s)}; picture averages {each(a)}" if a else each(s)
        return f"{head} ({nums})"
    if a and _favoured(a) == other:
        head = (f"{within}; " if close else "") + f"the picture averages favour {names[other]}"
        return f"{head} ({each(a)})"
    return within if close else ""


def picture_scores(comparison: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """(overall picture scores, picture averages) of a saved result, for ``lean_score_note``.

    The overall scores are the weighted decision scores, except under the Dolby Vision quality rule, whose decision
    score is the Dolby Vision quality and not a picture score: then the picture averages stand alone.
    """
    averages = {'video1': comparison.get('axis_avg_score_v1'), 'video2': comparison.get('axis_avg_score_v2')}
    rule = str(comparison.get('hard_rule_applied') or '').strip().upper()
    if rule.startswith('DV_QUALITY') or (comparison.get('score_calculation') or {}).get('score_basis') == 'dv_quality':
        return averages, None
    return {'video1': comparison.get('video1_score'), 'video2': comparison.get('video2_score')}, averages


def measured_pick_note(winner: str, scores: Optional[Dict[str, Any]], averages: Optional[Dict[str, Any]] = None) -> str:
    """For a file recommended on its measured lead: says when the overall scores or averages favour the OTHER file ('' when not)."""
    if winner not in _SIDES:
        return ""
    other = _other_side(winner)
    if other not in (_favoured({s: _finite((v or {}).get(s)) for s in _SIDES}) for v in (scores, averages)):
        return ""
    return lean_score_note(winner, {winner: "the recommended file", other: "the other file"}, scores, averages)


# ----------------------------------------------------------------------------- the leans under a result with no lead
LEAN_METRICS = 3


def picture_leans(comparison: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """What leaned to which file when the result has no overall picture lead (uncertain or balanced), else None.

    ``axes``: every axis a file won, with its scores; ``metrics``: the largest metric differences. ``margin_pct`` is the
    difference as a percentage of the lower value (for a metric: the number the metric table shows). ``trusted`` is always False: these did not decide anything, and
    ``why`` says why not.
    """
    view = picture_view(comparison)
    if view['basis'] not in (PICTURE_BALANCED, PICTURE_UNCERTAIN):
        return None

    def entry(kind, name, label, leader, v1, v2):
        low = min(abs(v1), abs(v2))
        return {kind: name, 'label': label, 'leader': leader, 'v1': v1, 'v2': v2,
                'margin_pct': round(abs(v1 - v2) / low * 100, 1) if low > 0 else None}

    axes = [entry('axis', r.get('name', ''), r['label'], r['winner'], _finite(r.get('score_v1')), _finite(r.get('score_v2')))
            for r in axis_rows(comparison) if r['active'] and r.get('winner') in _SIDES
            and _finite(r.get('score_v1')) is not None and _finite(r.get('score_v2')) is not None]
    raw = comparison.get('category_winners') or {}
    metrics = [entry('metric', r['name'], r['label'], r['result'], _finite(raw[r['name']].get('video1_value')),
                     _finite(raw[r['name']].get('video2_value')))
               for r in metric_rows({'comparison': comparison}) if r['counted'] and r['result'] in _SIDES]
    for m in metrics:
        shown = _finite(raw[m['metric']].get('margin_percent', raw[m['metric']].get('percentage_diff')))
        if shown is not None:
            m['margin_pct'] = round(abs(shown), 1)
    metrics.sort(key=lambda m: -(m['margin_pct'] or 0.0))
    if not axes and not metrics:
        return None
    return {'trusted': False, 'why': picture_words(view['basis'], view['counts']['v1'], view['counts']['v2']),
            'axes': axes, 'metrics': metrics[:LEAN_METRICS]}


def picture_lean_lines(leans: Optional[Dict[str, Any]]) -> List[str]:
    """The leans in plain words: a heading that says they are not trusted, then one line each ([] without leans)."""
    if not leans:
        return []

    def line(e):
        apart = f"; {e['margin_pct']:.1f}% apart" if e.get('margin_pct') is not None else ""
        return (f"{e['label']}: {RESULT_WORDS[e['leader']]} measured better (Video 1 {fmt_measure(e['v1'])}, "
                f"Video 2 {fmt_measure(e['v2'])}{apart})")

    lines = [f"Measured leans (not trusted enough to decide: {leans['why']}):"]
    lines += [line(e) for e in leans['axes']]
    if leans['metrics']:
        lines += [f"Largest metric difference, {line(e)}" for e in leans['metrics']]
    return lines


# ----------------------------------------------------------------------------- the size the pictures were measured at
def measured_at_record(detail_size: Optional[Tuple[int, int]], resized_from: Optional[Tuple[int, int]] = None,
                       reduced: bool = False, bars_removed: bool = False) -> Optional[Dict[str, str]]:
    """``comparison.measured_at`` for two pictures of different sizes (width, height), else None.

    ``detail_size``: the size the detail checks used; ``resized_from``: the size of the picture that was resized to it (the
    same size when the reduction to 1080 lines had already made the two equal). ``reduced``: the fast comparison, which
    first reduces every picture taller than 1080 lines. ``bars_removed``: black bars were cut off before comparing.
    """
    if not detail_size:
        return None
    width, height = int(detail_size[0]), int(detail_size[1])
    size = f"{width}x{height}"
    small = (int(resized_from[0]), int(resized_from[1])) if resized_from else None
    if small == (width, height):
        note = (f"The two pictures differ in size. Pictures taller than 1080 lines were first reduced to 1080 for every check, "
                f"which left both at {size}: the extra detail of the larger one was not measured.")
        return {'detail': size, 'other': 'native', 'note': note}
    after = ", after black bars were removed" if bars_removed else ""
    if small and (small[0] > width or small[1] > height):
        how = (f"the size of the one with more pixels{after}: the shapes differ, so the other picture ({small[0]}x{small[1]}) was "
               "resized to it, larger one way and smaller the other. The other checks did not resize either picture.")
    else:
        how = (f"the size of the larger one{after}: the smaller picture was enlarged to it. "
               "The other checks did not enlarge either picture.")
    return {'detail': size, 'other': 'native',
            'note': (f"The detail checks compared both pictures at {size}, {how}"
                     + (" Pictures taller than 1080 lines were first reduced to 1080 for every check." if reduced else ""))}


def measured_at_note(comparison: Dict[str, Any]) -> str:
    record = comparison.get('measured_at')
    return str(record.get('note') or '') if isinstance(record, dict) else ''


def even_axes_title(comparison: Dict[str, Any]) -> str:
    """The heading of the ``tradeoffs`` list: an axis result lists its even axes there, an older one its trade-offs."""
    return "Even axes (no winner)" if comparison.get('axis_results') else "Trade-off summary"


def _sentence(text: str) -> str:
    return (text[:1].upper() + text[1:] + ".") if text else ""


def _decided_by(stage: str, rule: str) -> str:
    if stage == 'hard_rules':
        return f"the rule {rule}" if rule else "a format rule"
    if stage == 'tie_break':
        return f"the tie-break rule {rule}" if rule else "a tie-break rule"
    if stage == 'audio_tie_break':
        return "the audio tie-break (the better audio track)"
    if stage == 'weighted_scoring':
        return "the weighted picture scores"
    if stage == 'equivalence_override':
        return f"the preference {rule}" if rule else "a preference"
    return "the measured picture axes"


def undecided_reason(comparison: Dict[str, Any]) -> str:
    """Why nothing decided between the files, for a result without a pick; '' when a file was picked."""
    if comparison.get('winner', 'tie') in _SIDES:
        return ""
    view = picture_view(comparison)
    return picture_words(view['basis'], view['counts']['v1'], view['counts']['v2']) or "no overall picture lead"


def rule_notes(comparison: Dict[str, Any]) -> List[str]:
    """Plain explanation of the rule that decided, kept apart from the measured axis counts (none without a pick)."""
    if undecided_reason(comparison):
        return []
    stage = comparison.get('decision_stage') or ''
    rule = str(comparison.get('hard_rule_applied') or '')
    reasons = [str(r) for r in comparison.get('decision_reasons') or []]
    if 'DYNAMIC_RANGE' in reasons or rule.upper().startswith('DYNAMIC_RANGE'):
        return ["Dolby Vision or HDR over SDR: when one file is HDR or Dolby Vision and the other is SDR, the HDR "
                "file is recommended. The picture axes compare both files after the HDR one is converted to SDR, "
                "so they do not decide this question. The rule is set aside when the measurements show the HDR is "
                "not real, and it is overturned only when the SDR pictures measure clearly better."]
    if stage in ('tie_break', 'audio_tie_break'):
        view = picture_view(comparison)
        why = picture_words(view['basis'], view['counts']['v1'], view['counts']['v2']) or "no overall picture lead"
        if stage == 'tie_break':
            return [f"Tie-break preference ({rule or 'no rule named'}): used only because {why}. It is a preference, "
                    "not a picture difference."]
        return [f"Audio tie-break: used only because {why}. The file with the better audio track is picked; this "
                "adds no picture confidence."]
    if stage == 'hard_rules':
        return [f"Format rule ({rule or 'no rule named'}): format rules are checked before the picture scores "
                "and can decide the recommendation on their own."]
    return []


def verdict_view(data: Dict[str, Any]) -> Dict[str, Any]:
    """What the result decided, in plain sentences, from the result's own decision fields."""
    comparison = data.get('comparison') or {}
    names = _names(data)
    winner = comparison.get('winner', 'tie')
    pick = f"Video {winner[-1]} ({names[winner]})" if winner in _SIDES else ""

    if not comparison.get('axis_results'):
        # Older per-metric reports: no axes, no decision stage. Repeat their winner and label.
        lines = [f"WINNER: {pick}" if pick else "RESULT: TIE"]
        if comparison.get('confidence'):
            lines.append(f"Confidence: {comparison['confidence']}")
        return {'kind': 'legacy', 'winner': winner, 'headline': lines, 'picture': '', 'confidence': '',
                'decided_by': '', 'notes': [], 'lines': lines}

    stage = str(comparison.get('decision_stage') or '')
    rule = str(comparison.get('hard_rule_applied') or '')
    pv = picture_view(comparison)
    counts = pv['counts']
    basis, lean = pv['basis'], pv['leader_confidence']
    undecided = undecided_reason(comparison)
    decided_by = "" if undecided else _decided_by(stage, rule)
    conf = _finite(comparison.get('confidence_score'))
    stored = f"{conf:.0f}%" if conf is not None else "no number"
    equivalent = comparison.get('classification') == 'equivalence' or stage == 'equivalence_override'

    if basis in NO_LEAD_BASES:
        words = picture_words(basis, counts['v1'], counts['v2'])
        if basis == PICTURE_SAME:
            headline = ["RESULT: TIE. " + ("The files are functionally the same." if equivalent
                                           else "The pictures measure the same.")]
            meaning = "for a tie that number is not a 50/50 guess, it means no measured picture difference"
        elif basis == PICTURE_BALANCED:
            headline = [f"RESULT: EVEN. {words[0].upper()}{words[1:]}."]
            meaning = "it is not a 50/50 guess and not a lead for either file"
        else:
            headline = [f"RESULT: TIE. {words[0].upper()}{words[1:]}."]
            meaning = "it is not a 50/50 guess and not a lead for either file"
        if pick:
            headline.append(f"RECOMMENDED: {pick}, picked by {decided_by}, not by picture quality.")
        else:
            headline.append("Neither file is recommended over the other.")
        confidence = f"Picture confidence: none, because {words} (the report stores {stored}; {meaning})."
    elif basis == 'rule_against_picture':
        leader = pv['leader'] if pv['leader'] in _SIDES and pv['leader'] != winner else _other_side(winner)
        won = {'video1': counts['v1'], 'video2': counts['v2']}
        checks = checks_won_text("the other file", "the recommended file", won[leader], won[winner], counts['ties'])
        scores, averages = picture_scores(comparison)
        note = lean_score_note(leader, {winner: "the recommended file", leader: "the other file"}, scores, averages)
        headline = [f"RECOMMENDED: {pick}, picked by {decided_by}.",
                    f"The measured pictures leaned to the other file by picture checks won: {checks}."
                    + (f" {_sentence(note)}" if note else "")]
        lean_text = f"{lean:.0f}%" if lean is not None else "not recorded"
        confidence = ("Picture confidence: none for the recommended file, because the rule decided. "
                      f"Confidence of the other file's lead in picture checks won: {lean_text}.")
    else:
        headline = [f"WINNER: {pick}, decided by {decided_by}." if pick else "RESULT: TIE."]
        confidence = (f"Picture confidence: {stored} (how sure the measurements are that the recommended file "
                      "has the better picture)." if conf is not None else "Picture confidence: not recorded.")
        note = measured_pick_note(winner, *picture_scores(comparison))
        if note:
            confidence += f" {_sentence(note)}"

    compared = f"{counts['compared']} axes compared"
    if counts['not_compared']:
        compared += "; not compared: " + ", ".join(label for label, _ in counts['not_compared'])
    if winner in _SIDES:
        own, other = (counts['v1'], counts['v2']) if winner == 'video1' else (counts['v2'], counts['v1'])
        picture = (f"Picture axes for the recommended file: {own} won, {other} lost, {counts['ties']} even "
                   f"({compared}).")
    else:
        picture = (f"Picture axes: Video 1 won {counts['v1']}, Video 2 won {counts['v2']}, {counts['ties']} even "
                   f"({compared}).")
    return {'kind': 'axis', 'winner': winner, 'headline': headline, 'picture': picture, 'confidence': confidence,
            'decided_by': decided_by, 'undecided': undecided, 'notes': rule_notes(comparison), 'basis': basis, 'counts': counts,
            'leader': pv['leader'], 'leans': picture_lean_lines(picture_leans(comparison)),
            'warning': str(comparison.get('match_warning') or ''),
            'lines': headline + [picture, confidence] + [w for w in [comparison.get('match_warning')] if w]}


def picture_average_label(comparison: Dict[str, Any]) -> str:
    """How the per-file picture average was made, read from the result (never re-derived)."""
    calc = comparison.get('score_calculation') or {}
    if calc.get('active_count') is not None:
        return f"average of the {calc['active_count']} compared axes"
    rows = comparison.get('axis_results') or []
    label = f"average of the {len(rows)} axis scores in this report"
    # An older result averaged every row, including an axis the comparison did not count: say so (9 versus 8).
    skipped = [r['label'] for r in axis_rows(comparison) if not r['active']]
    if skipped:
        label += (f", including {', '.join(skipped)}, which " + ("was" if len(skipped) == 1 else "were")
                  + " not compared")
    return label


def text_video_lines(video_data: Dict[str, Any], label: str, score: Any = None,
                     comparison: Optional[Dict[str, Any]] = None, name: Optional[str] = None) -> List[str]:
    """One file's block in a text report (``name``: the file's name for people, when it is not simply the file name)."""
    meta = video_data.get('metadata') or {}
    vid = meta.get('video') or {}
    bitrate_text = bitrate_words(vid.get('bitrate'), (meta.get('enhanced') or {}).get('bitrate_source'))
    lines = [f"{label}: {name or video_data.get('filename', '')}", "-" * 70,
             f"Resolution: {vid.get('width')}x{vid.get('height')}",
             f"Codec: {codec_label(vid.get('codec'))}",
             f"Bitrate: {bitrate_text}",
             f"HDR Format: {vid.get('hdr_format_commercial') or 'SDR'}",
             f"Bit Depth: {vid.get('bit_depth')}-bit",
             f"Color Space: {vid.get('color_primaries')}"]
    if 'fps' in vid or 'duration' in vid:
        lines.append(f"Frame rate: {fps_words(vid)}" if vid.get('fps_mode') == 'vfr'
                     else f"Frame rate (video stream average): {format_fps(vid.get('fps'))}")
        lines.append(f"Duration (video stream: frame count / frame rate): {format_duration(vid.get('duration'))}")
    if score is None:
        score = video_data.get('total_score')
    if comparison and comparison.get('axis_results'):
        lines.append(f"Picture average for this pair: {fmt_score(score)} ({picture_average_label(comparison)}; "
                     "compare only within this report)")
    elif _finite(score) is None:
        lines.append("Quality Score: not measured")
    else:
        lines.append(f"Quality Score: {_finite(score):.2f}/100")
    return lines + [""]


def text_verdict_lines(data: Dict[str, Any]) -> List[str]:
    view = verdict_view(data)
    lines = ["=" * 70] + view['lines']
    if view['kind'] == 'axis':
        lines.append(f"Nothing decided it: {view['undecided']}." if view['undecided'] else f"Decided by: {view['decided_by']}")
        lines.extend(view['notes'])
        lines.extend(f"  {line}" if n else line for n, line in enumerate(view['leans']))
    return lines + ["=" * 70, ""]


def text_metric_lines(data: Dict[str, Any]) -> List[str]:
    rows = metric_rows(data)
    lines = ["MEASURED METRICS (average over the compared frame pairs, each on its own scale):", "-" * 70]
    size_note = measured_at_note(data.get('comparison') or {})
    if size_note:
        lines.append(size_note)
    if not rows:
        return lines + ["No measured metrics in this report.", ""]
    lines.append(f"{'Metric':<22} {'Video 1':<26} {'Video 2':<26} {'Result':<15} {'Difference':<10} Note")
    for r in rows:
        note = r['direction']
        if not r['counted']:
            note = (note + "; " if note else "") + f"not counted: {r['reason']}"
        lines.append(f"{r['label']:<22} {r['video1']:<26} {r['video2']:<26} {RESULT_WORDS[r['result']]:<15} "
                     f"{r['difference']:<10} {note}".rstrip())
    return lines + [""]


# =============================================================================
# HTML report
# =============================================================================

class HTMLReportGenerator:
    """Generate interactive HTML reports for video comparisons"""

    # Text colours come from the per-theme variables in _get_css_styles (both themes meet 4.5:1).
    _CSS_GREEN_BOLD = 'color: var(--good); font-weight: bold;'
    _CSS_GREEN = 'color: var(--good);'
    _CSS_ORANGE = 'color: var(--warn);'
    _CSS_RED = 'color: var(--bad);'
    _CSS_RED_BOLD = 'color: var(--bad); font-weight: bold;'
    _CSS_BG_GREEN = 'background: rgba(76, 175, 80, 0.08);'
    _CSS_BG_BLUE = 'background: rgba(33, 150, 243, 0.08);'
    _CSS_MUTED = 'color: var(--text-secondary);'

    def __init__(self):
        """Initialize HTML report generator"""
        try:
            from frame_extractor import FrameExtractor
            self.frame_extractor = FrameExtractor()
        except Exception:
            self.frame_extractor = None

    def generate_report(
        self,
        comparison_data: Dict[str, Any],
        output_path: str = "comparison_report.html",
        video1_path: str = None,
        video2_path: str = None
    ) -> None:
        """
        Generate HTML report from comparison data

        Args:
            comparison_data: Comparison results dictionary
            output_path: Path to save HTML report
            video1_path: Optional path to video 1 for thumbnails
            video2_path: Optional path to video 2 for thumbnails
        """
        thumbnails_v1 = []
        thumbnails_v2 = []

        if video1_path and self.frame_extractor:
            thumbnails_v1 = self.frame_extractor.extract_thumbnails(Path(video1_path), num_thumbnails=6)
        if video2_path and self.frame_extractor:
            thumbnails_v2 = self.frame_extractor.extract_thumbnails(Path(video2_path), num_thumbnails=6)

        html_content = self._create_html_template(comparison_data, thumbnails_v1, thumbnails_v2)

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html_content)

        print(f"HTML report saved to: {output_path}")

    def _create_html_template(self, data: Dict[str, Any], thumbnails_v1: list = None, thumbnails_v2: list = None) -> str:
        """Create complete HTML template with embedded data"""
        v1, v2 = _videos(data)
        comparison = data.get('comparison', {}) or {}
        names = _names(data)
        axis_report = bool(comparison.get('axis_results'))
        prov = provenance_lines(data)

        # Scripts are marked data-report-script: the standalone file runs them (the theme control); the
        # Dashboard's sandboxed preview strips them. No inline event handlers anywhere.
        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>4K Video Comparator report</title>
    <style>
        {self._get_css_styles()}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>🎬 4K Video Comparator report</h1>
            <p class="timestamp">{_esc(prov['measured'])}; page made: {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>
            <button type="button" class="theme-toggle">🌓 Toggle Theme</button>
        </header>

        {self._create_summary_section(data)}

        {self._create_decision_explanation_section(comparison)}

        {self._create_category_breakdown_section(data)}

        {self._create_axis_breakdown_section(comparison)}
        {self._create_precision_context_section(comparison)}

        {self._create_scene_axis_section(comparison)}

        {self._create_tradeoff_section(comparison)}

        {self._create_hdr_warnings_section(comparison)}

        {self._create_dv_section(comparison)}
        {self._create_hdr_assessment_section(comparison)}
        {self._create_audio_section(data.get('audio_comparison'))}

        {self._create_score_breakdown_section(v1, v2, comparison)}

        {self._create_thumbnail_section(names['video1'], names['video2'], thumbnails_v1 or [], thumbnails_v2 or [])}

        {self._create_score_chart_section(v1, v2, comparison)}

        {'' if axis_report else self._create_radar_section(v1, v2)}

        {self._create_scene_section(v1, v2)}

        {self._create_legacy_metrics_section(v1, v2, comparison)}

        <section class="technical-section">
            <h2>🔧 Technical Details</h2>
            {self._create_technical_tables(v1, v2)}
        </section>

        <footer>
            <p>Generated by 4K Video Comparator</p>
            <p>{_esc(prov['measured_by'])}</p>
            {f"<p>{_esc(prov['rendered_by'])}</p>" if prov['rendered_by'] else ''}
        </footer>
    </div>

    <script data-report-script>
        {self._get_javascript(v1, v2, comparison)}
    </script>
</body>
</html>"""

        return html

    def _get_css_styles(self) -> str:
        """Embedded CSS. Text colours are per-theme variables; fills such as --accent-color are never text."""
        return """
        :root {
            --bg-primary: #ffffff;
            --bg-secondary: #f5f5f5;
            --text-primary: #333333;
            --text-secondary: #595959;
            --border-color: #dddddd;
            --accent-color: #4CAF50;
            --winner-bg: #e8f5e9;
            --accent-text: #1b5e20;
            --good: #1b5e20;
            --blue: #0d47a1;
            --warn: #8a3300;
            --bad: #b71c1c;
            --button-bg: #1565c0;
            --badge-from: #1b5e20;
            --badge-to: #2e7d32;
            --chart-v1: #2e7d32;
            --chart-v2: #1565c0;
            --focus: #0d47a1;
            --shadow: 0 2px 8px rgba(0,0,0,0.1);
        }

        [data-theme="dark"] {
            --bg-primary: #1a1a1a;
            --bg-secondary: #2d2d2d;
            --text-primary: #e0e0e0;
            --text-secondary: #c2c2c2;
            --border-color: #404040;
            --winner-bg: #1b3a1b;
            --accent-text: #8fd19e;
            --good: #8fd19e;
            --blue: #9ccfff;
            --warn: #ffc27a;
            --bad: #ffb3b3;
            --button-bg: #1565c0;
            --badge-from: #1b5e20;
            --badge-to: #2e7d32;
            --chart-v1: #81c784;
            --chart-v2: #90caf9;
            --focus: #9ccfff;
            --shadow: 0 2px 8px rgba(0,0,0,0.3);
        }

        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: var(--bg-secondary);
            color: var(--text-primary);
            line-height: 1.6;
            transition: background 0.3s, color 0.3s;
        }

        .container {
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
        }

        header {
            background: var(--bg-primary);
            padding: 30px;
            border-radius: 10px;
            box-shadow: var(--shadow);
            margin-bottom: 30px;
            text-align: center;
            position: relative;
        }

        h1 {
            font-size: 2.5em;
            margin-bottom: 10px;
            color: var(--accent-text);
        }

        .timestamp {
            color: var(--text-secondary);
            font-size: 0.9em;
        }

        .theme-toggle {
            position: absolute;
            top: 20px;
            right: 20px;
            padding: 10px 20px;
            background: var(--button-bg);
            color: white;
            border: none;
            border-radius: 5px;
            cursor: pointer;
            font-size: 1em;
        }

        .theme-toggle:hover {
            opacity: 0.9;
        }

        .theme-toggle:focus-visible, summary:focus-visible {
            outline: 3px solid var(--focus);
            outline-offset: 2px;
        }

        section {
            background: var(--bg-primary);
            padding: 30px;
            border-radius: 10px;
            box-shadow: var(--shadow);
            margin-bottom: 30px;
        }

        h2 {
            font-size: 1.8em;
            margin-bottom: 20px;
            color: var(--accent-text);
            border-bottom: 2px solid var(--border-color);
            padding-bottom: 10px;
        }

        .winner-card {
            background: var(--winner-bg);
            padding: 20px;
            border-radius: 8px;
            margin-bottom: 20px;
        }

        .winner-card h3 {
            font-size: 1.4em;
            margin-bottom: 10px;
        }

        .winner-card p {
            margin: 6px 0;
        }

        .scores {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
            margin-top: 12px;
        }

        .score-item {
            display: flex;
            justify-content: space-between;
            padding: 10px;
            background: var(--bg-primary);
            border-radius: 5px;
        }

        .score-item .label {
            font-weight: bold;
        }

        .score-item .value {
            color: var(--accent-text);
            font-size: 1.2em;
            font-weight: bold;
        }

        .note {
            font-size: 0.9em;
            color: var(--text-secondary);
        }

        .key-differences {
            margin-top: 20px;
        }

        .key-differences ul {
            list-style: none;
            padding-left: 0;
        }

        .key-differences li {
            padding: 10px;
            margin: 5px 0;
            background: var(--bg-secondary);
            border-radius: 5px;
            border-left: 4px solid var(--accent-color);
        }

        /* Charts are drawn in the page (no script, no network): a bar per value, coloured per theme. */
        .bar-chart {
            margin: 10px 0 20px;
        }

        .bar-chart figcaption {
            font-weight: bold;
            margin-bottom: 8px;
        }

        .bar-row {
            display: grid;
            grid-template-columns: minmax(6em, 12em) 1fr minmax(6em, 9em);
            align-items: center;
            gap: 10px;
            margin: 6px 0;
        }

        .bar-track {
            display: block;
            height: 22px;
            background: var(--bg-secondary);
            border: 1px solid var(--border-color);
            border-radius: 4px;
            overflow: hidden;
        }

        .bar-fill {
            display: block;
            height: 100%;
            -webkit-print-color-adjust: exact;
            print-color-adjust: exact;
        }

        .bar-value {
            font-variant-numeric: tabular-nums;
        }

        .chart-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 20px;
        }

        table {
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }

        th, td {
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid var(--border-color);
        }

        th {
            background: var(--bg-secondary);
            font-weight: bold;
            color: var(--accent-text);
        }

        tr:hover {
            background: var(--bg-secondary);
        }

        footer {
            text-align: center;
            padding: 20px;
            color: var(--text-secondary);
            font-size: 0.9em;
        }

        .thumbnail-grid {
            display: flex;
            flex-direction: column;
            gap: 15px;
        }

        .thumbnail-row {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 15px;
        }

        .thumbnail-item {
            text-align: center;
        }

        .thumbnail-item img {
            width: 100%;
            height: auto;
            border-radius: 8px;
            box-shadow: var(--shadow);
            transition: transform 0.2s;
        }

        .thumbnail-item img:hover {
            transform: scale(1.05);
            cursor: pointer;
        }

        .thumbnail-label {
            margin-top: 8px;
            font-size: 0.9em;
            color: var(--text-secondary);
        }

        .category-breakdown table {
            font-size: 0.95em;
        }

        .category-breakdown th {
            background: var(--bg-secondary);
            position: sticky;
            top: 0;
        }

        .tradeoff-summary {
            background: var(--bg-primary);
        }

        .tradeoff-list {
            list-style: none;
            padding: 0;
        }

        .tradeoff-list li {
            padding: 15px 20px;
            margin: 10px 0;
            background: var(--bg-secondary);
            border-radius: 8px;
            border-left: 4px solid var(--accent-color);
            font-size: 1em;
            line-height: 1.5;
        }

        .tradeoff-list li:hover {
            transform: translateX(5px);
            transition: transform 0.2s;
        }

        @media (prefers-reduced-motion: reduce) {
            * { transition: none !important; }
            .tradeoff-list li:hover, .thumbnail-item img:hover { transform: none; }
        }

        @media print {
            .theme-toggle {
                display: none;
            }

            section {
                page-break-inside: avoid;
            }
        }

        @media (max-width: 768px) {
            h1 {
                font-size: 1.8em;
            }

            .theme-toggle {
                position: static;
                margin-top: 10px;
            }

            .scores {
                grid-template-columns: 1fr;
            }
        }
        """

    def _format_key_reasons(self, reasons: list) -> str:
        """Format key reasons as HTML list items"""
        if not reasons:
            return "<li>No significant differences detected</li>"
        return "".join(f"<li>{_esc(reason)}</li>\n" for reason in reasons[:5])

    # ------------------------------------------------------------------ summary

    def _create_summary_section(self, data: Dict[str, Any]) -> str:
        """The answer first: what the result decided, the picture counts, the confidence, the averages."""
        comparison = data.get('comparison', {}) or {}
        v1, v2 = _videos(data)
        view = verdict_view(data)
        headline = view['headline']
        body = "".join(f"<p>{_esc(line)}</p>" for line in headline[1:])
        if view['kind'] == 'axis':
            body += f"<p>{_esc(view['picture'])}</p><p>{_esc(view['confidence'])}</p>"
            if view['warning']:
                body += f"<p><strong>{_esc(view['warning'])}</strong></p>"
            if view['leans']:
                body += (f"<p class=\"note\">{_esc(view['leans'][0])}</p><ul class=\"note\">"
                         + "".join(f"<li>{_esc(line)}</li>" for line in view['leans'][1:]) + "</ul>")
            label = "Picture average for this pair"
            s1 = fmt_score(comparison.get('axis_avg_score_v1', v1.get('total_score')))
            s2 = fmt_score(comparison.get('axis_avg_score_v2', v2.get('total_score')))
            note = (f"<p class=\"note\">Picture average: the {_esc(picture_average_label(comparison))} (each axis "
                    "is scored 0 to 100). It describes this pair only: the same file can get a different average "
                    "against another file, so compare it only within this report.</p>")
        else:
            label = "Quality score"
            s1, s2 = (NOT_MEASURED if _finite(v.get('total_score')) is None else f"{_finite(v.get('total_score')):.1f}/100"
                      for v in (v1, v2))
            note = ""
        reasons = ""
        if comparison.get('reasons'):
            reasons = f"""
            <div class="key-differences">
                <h4>Key Differences:</h4>
                <ul>
                    {self._format_key_reasons(comparison.get('reasons', []))}
                </ul>
            </div>"""
        return f"""
        <section class="summary">
            <h2>📊 Executive Summary</h2>
            <div class="winner-card">
                <h3>{_esc(headline[0])}</h3>
                {body}
                <div class="scores">
                    <div class="score-item">
                        <span class="label">{label}, Video 1:</span>
                        <span class="value">{_esc(s1)}</span>
                    </div>
                    <div class="score-item">
                        <span class="label">{label}, Video 2:</span>
                        <span class="value">{_esc(s2)}</span>
                    </div>
                </div>
                {note}
            </div>
            {reasons}
        </section>
        """

    # ------------------------------------------------------------------ N01: how the scores were calculated

    def _create_score_breakdown_section(self, v1: Dict, v2: Dict, comparison: Optional[Dict] = None) -> str:
        """The real calculation behind the numbers shown.

        Axis reports: the active-axis average and the weighted decision score, copied from the result's
        ``score_calculation`` record. Older axis reports without that record get one sentence naming the
        real calculation and no invented parts. Legacy per-file reports keep their own breakdown.
        """
        comparison = comparison or {}
        if comparison.get('axis_results'):
            return self._create_score_calculation_section(comparison)
        if not (v1.get('score_breakdown') or v2.get('score_breakdown')):
            return ""
        return self._create_legacy_score_breakdown(v1, v2)

    def _create_score_calculation_section(self, comparison: Dict) -> str:
        calc = comparison.get('score_calculation') or {}
        rows = {r.get('name'): r for r in axis_rows(comparison)}
        w1, w2 = fmt_score(comparison.get('video1_score')), fmt_score(comparison.get('video2_score'))
        meanings = """
            <ul class="note" style="margin: 10px 0 0 18px;">
                <li>Weighted decision score: the weighted average the decision engine compares.</li>
                <li>Picture confidence: how sure the measurements are that the recommended file has the better picture (see the summary).</li>
                <li>Ranking shares and device scores in the app are separate numbers and are not part of this report.</li>
            </ul>"""
        if not calc:
            n = len(rows)
            body = (f"<p>This report was made by an older version and has no calculation record, so no breakdown "
                    f"is shown. Its picture averages are Video 1 {_esc(fmt_score(comparison.get('axis_avg_score_v1')))} "
                    f"and Video 2 {_esc(fmt_score(comparison.get('axis_avg_score_v2')))}, over the {n} axis scores in "
                    "the axis table (the summary says how they were made).</p>"
                    f"<p>Weighted decision score (what the decision engine compared): Video 1 {_esc(w1)}, "
                    f"Video 2 {_esc(w2)}. Its parts were not recorded.</p>")
            return f"""
        <section class="score-calculation">
            <h2>⚖️ How the scores were calculated</h2>
            {body}
            {meanings}
        </section>
        """

        weighted = calc.get('weighted') or {}
        contributions = weighted.get('contributions') or {}
        table_rows = ""
        for axis in calc.get('active_axes') or []:
            name = axis.get('name', '')
            label = (rows.get(name) or {}).get('label') or _title(name)
            c = contributions.get(name)
            if c and c.get('status') == 'active':
                weight = f"{_num(c.get('weight')):.3f}".rstrip('0').rstrip('.')
                part1, part2 = fmt_score(c.get('contribution_v1'), 3), fmt_score(c.get('contribution_v2'), 3)
            elif c:
                weight, part1, part2 = "0 (not weighted)", "-", "-"
            else:
                weight, part1, part2 = "-", "-", "-"
            table_rows += (f"<tr><td>{_esc(label)}</td><td>{fmt_score(axis.get('score_v1'))}</td>"
                           f"<td>{fmt_score(axis.get('score_v2'))}</td><td>{_esc(weight)}</td>"
                           f"<td>{part1}</td><td>{part2}</td></tr>")
        count = calc.get('active_count', len(calc.get('active_axes') or []))
        table_rows += (f"<tr style=\"background-color: var(--winner-bg);\"><td><strong>Picture average for this "
                       f"pair</strong> (the {count} compared axes: sum of the scores divided by {count})</td>"
                       f"<td><strong>{fmt_score(calc.get('active_mean_v1'))}</strong></td>"
                       f"<td><strong>{fmt_score(calc.get('active_mean_v2'))}</strong></td><td></td><td></td><td></td></tr>")
        if weighted:
            total = fmt_score(weighted.get('total_weight'))
            table_rows += (f"<tr style=\"background-color: var(--winner-bg);\"><td><strong>Weighted decision "
                           f"score</strong> (sum of the weighted parts divided by the total weight {total})</td>"
                           f"<td><strong>{fmt_score(weighted.get('score_v1'))}</strong></td>"
                           f"<td><strong>{fmt_score(weighted.get('score_v2'))}</strong></td><td>{total}</td>"
                           "<td></td><td></td></tr>")
        inactive = calc.get('inactive_axes') or []
        inactive_html = ""
        if inactive:
            items = "".join(
                f"<li>{_esc((rows.get(a.get('name')) or {}).get('label') or _title(a.get('name', '')))}: "
                f"{_esc(a.get('reason') or 'no valid measurement')}</li>" for a in inactive)
            inactive_html = f"<p>Not compared (left out of both numbers):</p><ul style=\"margin: 0 0 0 18px;\">{items}</ul>"
        basis = calc.get('score_basis')
        if basis == 'dv_quality':
            basis_text = ("The decision score for this result is the Dolby Vision implementation quality used by the "
                          f"Dolby Vision quality rule (Video 1 {w1}, Video 2 {w2}), not a picture average.")
        elif basis == 'weighted_axes' and weighted:
            basis_text = ("The decision engine compared the weighted decision scores. The picture average is shown "
                          "for reading only.")
        else:
            basis_text = ("No weighted score was used for this result: the decision score is the picture average "
                          f"(Video 1 {w1}, Video 2 {w2}).")
        return f"""
        <section class="score-calculation">
            <h2>⚖️ How the scores were calculated</h2>
            <p>{_esc(basis_text)}</p>
            <table>
                <thead>
                    <tr><th>Axis</th><th>Video 1</th><th>Video 2</th><th>Weight</th><th>Weighted part, Video 1</th><th>Weighted part, Video 2</th></tr>
                </thead>
                <tbody>
                    {table_rows}
                </tbody>
            </table>
            {inactive_html}
            <p class="note">Numbers are rounded only for display: scores to 2 decimals, weighted parts to 3.</p>
            {meanings}
        </section>
        """

    def _create_legacy_score_breakdown(self, v1: Dict, v2: Dict) -> str:
        """Legacy per-file reports only: their own metadata / perceptual / penalty breakdown."""
        v1_breakdown = v1.get('score_breakdown', {}) or {}
        v2_breakdown = v2.get('score_breakdown', {}) or {}

        v1_metadata = _num(v1_breakdown.get('metadata_score', 0))
        v2_metadata = _num(v2_breakdown.get('metadata_score', 0))
        v1_perceptual = _num(v1_breakdown.get('perceptual_score', 0))
        v2_perceptual = _num(v2_breakdown.get('perceptual_score', 0))
        v1_penalty = _num(v1_breakdown.get('penalty_score', 0))
        v2_penalty = _num(v2_breakdown.get('penalty_score', 0))

        def format_penalties(penalties: dict) -> str:
            if not penalties:
                return f"<span style='{self._CSS_GREEN}'>None</span>"
            items = []
            for name, value in penalties.items():
                display_name = str(name).replace('_penalty', '').replace('_', ' ').title()
                items.append(f"<span style='{self._CSS_RED}'>{_esc(display_name)}: -{_num(value):.1f}</span>")
            return ", ".join(items)

        def get_score_color(score, max_score):
            pct = (score / max_score) * 100 if max_score else 0
            if pct >= 80:
                return self._CSS_GREEN_BOLD
            if pct >= 60:
                return self._CSS_GREEN
            if pct >= 40:
                return self._CSS_ORANGE
            return self._CSS_RED

        def get_penalty_color(penalty):
            if penalty <= 2:
                return self._CSS_GREEN
            if penalty <= 5:
                return self._CSS_ORANGE
            return self._CSS_RED_BOLD

        def total(v):
            t = _finite(v.get('video_quality_score', v.get('total_score')))
            return NOT_MEASURED if t is None else f"{t:.1f}/100"

        return f"""
        <section class="score-breakdown">
            <h2>⚖️ Score Breakdown</h2>
            <p style="font-size: 0.9em; color: var(--text-secondary); margin-bottom: 15px;">
                <em>Older per-file scoring: Metadata (max 45pts) + Perceptual (max 55pts) - Penalties (up to -20pts)</em>
            </p>
            <table>
                <thead>
                    <tr><th>Component</th><th>Video 1</th><th>Video 2</th><th>Description</th></tr>
                </thead>
                <tbody>
                    <tr>
                        <td><strong>Metadata Score</strong></td>
                        <td style="{get_score_color(v1_metadata, 45)}">{v1_metadata:.1f}/45</td>
                        <td style="{get_score_color(v2_metadata, 45)}">{v2_metadata:.1f}/45</td>
                        <td>HDR format, bit depth, color space, bitrate</td>
                    </tr>
                    <tr>
                        <td><strong>Perceptual Score</strong></td>
                        <td style="{get_score_color(v1_perceptual, 55)}">{v1_perceptual:.1f}/55</td>
                        <td style="{get_score_color(v2_perceptual, 55)}">{v2_perceptual:.1f}/55</td>
                        <td>Sharpness, artifacts, NR-IQA, dynamic range, motion, color</td>
                    </tr>
                    <tr>
                        <td><strong>Penalty Deduction</strong></td>
                        <td style="{get_penalty_color(v1_penalty)}">-{v1_penalty:.1f}</td>
                        <td style="{get_penalty_color(v2_penalty)}">-{v2_penalty:.1f}</td>
                        <td>Over-sharpening, halos, banding, noise, motion issues</td>
                    </tr>
                    <tr style="background-color: var(--winner-bg);">
                        <td><strong>FINAL SCORE</strong></td>
                        <td><strong>{total(v1)}</strong></td>
                        <td><strong>{total(v2)}</strong></td>
                        <td>= Metadata + Perceptual - Penalties</td>
                    </tr>
                </tbody>
            </table>

            <table style="margin-top: 15px;">
                <thead>
                    <tr><th colspan="3">Penalty Details</th></tr>
                    <tr><th>Video</th><th>Penalties Applied</th><th>Total</th></tr>
                </thead>
                <tbody>
                    <tr>
                        <td>Video 1</td>
                        <td>{format_penalties(v1_breakdown.get('penalties', {}))}</td>
                        <td style="{get_penalty_color(v1_penalty)}">-{v1_penalty:.1f}</td>
                    </tr>
                    <tr>
                        <td>Video 2</td>
                        <td>{format_penalties(v2_breakdown.get('penalties', {}))}</td>
                        <td style="{get_penalty_color(v2_penalty)}">-{v2_penalty:.1f}</td>
                    </tr>
                </tbody>
            </table>
        </section>
        """

    # ------------------------------------------------------------------ axes (A03, N03)

    def _create_axis_breakdown_section(self, comparison: Dict) -> str:
        """Axis table. Counts are the result's own; an inactive axis shows 'Not compared' and no scores."""
        rows_data = axis_rows(comparison)
        if not rows_data:
            return ""

        rows = ""
        for axis in rows_data:
            label = f"<strong>{_esc(axis['label'])}</strong><br><small style=\"color: var(--text-secondary);\">{_esc(axis.get('description', ''))}</small>"
            if not axis['active']:
                rows += f"""
                <tr>
                    <td>{label}</td>
                    <td colspan="5" style="color: var(--text-secondary);">Not compared: {_esc(axis['inactive_reason'])}</td>
                </tr>
            """
                continue
            winner = axis.get('winner', 'tie')
            confidence = _num(axis.get('confidence', 0))
            stability = _num(axis.get('stability', 1.0), 1.0)
            stability_std = _num(axis.get('stability_std', 0.0))
            if winner == 'video1':
                winner_display = f'<span style="{self._CSS_GREEN_BOLD}">🏆 V1</span>'
                row_style = self._CSS_BG_GREEN
            elif winner == 'video2':
                winner_display = '<span style="color: var(--blue); font-weight: bold;">🏆 V2</span>'
                row_style = self._CSS_BG_BLUE
            else:
                winner_display = f'<span style="{self._CSS_MUTED}">= Tie</span>'
                row_style = ''
            if confidence > 0.7:
                conf_display = f'<span style="{self._CSS_GREEN}">●●●</span>'
            elif confidence > 0.3:
                conf_display = f'<span style="{self._CSS_ORANGE}">●●○</span>'
            else:
                conf_display = f'<span style="{self._CSS_MUTED}">●○○</span>'
            rows += f"""
                <tr style="{row_style}">
                    <td>{label}</td>
                    <td style="text-align: center;">{fmt_score(axis.get('score_v1'), 1)}</td>
                    <td style="text-align: center;">{fmt_score(axis.get('score_v2'), 1)}</td>
                    <td style="text-align: center;">{winner_display}</td>
                    <td style="text-align: center;">{conf_display}</td>
                    <td style="text-align: center;">{stability:.2f} (σ={stability_std:.1f})</td>
                </tr>
            """

        counts = picture_counts(comparison)
        not_compared = ""
        if counts['not_compared']:
            not_compared = f"""
                <div style="background: rgba(128, 128, 128, 0.1); padding: 15px; border-radius: 8px; text-align: center;">
                    <h4 style="{self._CSS_MUTED} margin: 0;">Not compared</h4>
                    <span style="font-size: 2em; font-weight: bold; {self._CSS_MUTED}">{len(counts['not_compared'])}</span>
                </div>"""
        columns = 4 if not_compared else 3
        view = verdict_view({'comparison': comparison})
        stage = comparison.get('decision_stage') or ''
        if view['undecided']:
            decided = f"Nothing decided between the files: {view['undecided']}."
        elif stage in ('hard_rules', 'tie_break', 'audio_tie_break', 'equivalence_override'):
            decided = (f"The recommendation was made by {view['decided_by']}, which the measured axes did not "
                       "decide (see How the recommendation was made).")
        elif stage == 'weighted_scoring':
            decided = "The recommendation follows the weighted picture scores (see How the scores were calculated)."
        else:
            decided = "The recommendation follows the measured picture axes."

        return f"""
        <section class="axis-breakdown">
            <h2>🎯 Degradation Axis Analysis</h2>
            <p style="font-size: 0.9em; color: var(--text-secondary); margin-bottom: 15px;">
                <em>Each axis measures one kind of picture damage. Measured picture result: Video 1 won {counts['v1']}, Video 2 won {counts['v2']}, {counts['ties']} even. {_esc(decided)}</em>
            </p>
            <div style="display: grid; grid-template-columns: repeat({columns}, 1fr); gap: 10px; margin-bottom: 20px;">
                <div style="background: rgba(76, 175, 80, 0.1); padding: 15px; border-radius: 8px; text-align: center;">
                    <h4 style="{self._CSS_GREEN} margin: 0;">V1 Wins</h4>
                    <span style="font-size: 2em; font-weight: bold; {self._CSS_GREEN}">{counts['v1']}</span>
                </div>
                <div style="background: rgba(33, 150, 243, 0.1); padding: 15px; border-radius: 8px; text-align: center;">
                    <h4 style="color: var(--blue); margin: 0;">V2 Wins</h4>
                    <span style="font-size: 2em; font-weight: bold; color: var(--blue);">{counts['v2']}</span>
                </div>
                <div style="background: rgba(128, 128, 128, 0.1); padding: 15px; border-radius: 8px; text-align: center;">
                    <h4 style="{self._CSS_MUTED} margin: 0;">Ties</h4>
                    <span style="font-size: 2em; font-weight: bold; {self._CSS_MUTED}">{counts['ties']}</span>
                </div>{not_compared}
            </div>
            <table>
                <thead>
                    <tr>
                        <th style="width: 40%;">Degradation Axis</th>
                        <th style="width: 12%; text-align: center;">V1 Score</th>
                        <th style="width: 12%; text-align: center;">V2 Score</th>
                        <th style="width: 12%; text-align: center;">Winner</th>
                        <th style="width: 12%; text-align: center;">Axis confidence</th>
                        <th style="width: 12%; text-align: center;">Stability</th>
                    </tr>
                </thead>
                <tbody>
                    {rows}
                </tbody>
            </table>
            <p style="font-size: 0.85em; color: var(--text-secondary); margin-top: 15px;">
                <strong>Axis confidence legend:</strong> ●●● = High (over 70%) | ●●○ = Medium (30 to 70%) | ●○○ = Low (under 30%)
            </p>
        </section>
        """

    def _create_precision_context_section(self, comparison: Dict) -> str:
        """Create precision context section (alignment confidence, sampling adequacy)."""
        alignment_conf = comparison.get('alignment_confidence')
        sample_adequacy = comparison.get('sample_adequacy', {}) or {}
        notes = comparison.get('confidence_notes', []) or []

        if alignment_conf is None and not sample_adequacy and not notes:
            return ""

        align_display = f"{alignment_conf:.0%}" if isinstance(alignment_conf, (int, float)) else "N/A"
        samples_per_hour = sample_adequacy.get('samples_per_hour', 'N/A')
        target_sph = sample_adequacy.get('target_samples_per_hour', 'N/A')
        adequacy = sample_adequacy.get('adequacy', 'N/A')

        notes_html = ""
        if notes:
            notes_html = "<ul style=\"margin: 10px 0 0 18px;\">" + "".join(f"<li>{_esc(n)}</li>" for n in notes) + "</ul>"

        return f"""
        <section class="precision-context" style="background: rgba(255, 193, 7, 0.08); border: 1px solid rgba(255, 193, 7, 0.35); border-radius: 10px; padding: 18px; margin: 18px 0;">
            <h3 style="margin: 0 0 8px 0;">🎯 Precision Context</h3>
            <p style="margin: 6px 0;"><strong>Alignment confidence:</strong> {_esc(align_display)}</p>
            <p style="margin: 6px 0;"><strong>Sampling adequacy:</strong> {_esc(adequacy)} (samples/hr: {_esc(samples_per_hour)}, target: {_esc(target_sph)})</p>
            {notes_html}
        </section>
        """

    def _create_scene_axis_section(self, comparison: Dict) -> str:
        """Scene-level axis analysis; axes that were not compared for the pair are left out here too."""
        scene_analysis = comparison.get('scene_analysis', []) or []
        if not scene_analysis:
            return ""
        inactive = {r.get('name') for r in axis_rows(comparison) if not r['active']}

        rows = ""
        for scene in scene_analysis:
            scene_type = str(scene.get('scene_type', 'unknown')).replace('_', ' ').title()
            frame_count = scene.get('frame_count', 0)
            winners = {k: w for k, w in (scene.get('axis_winners') or {}).items() if k not in inactive}
            v1_wins = sum(1 for w in winners.values() if w == 'video1')
            v2_wins = sum(1 for w in winners.values() if w == 'video2')
            ties = sum(1 for w in winners.values() if w == 'tie')
            if v1_wins > v2_wins:
                scene_winner = f'<span style="{self._CSS_GREEN_BOLD}">V1 🏆</span>'
                row_style = self._CSS_BG_GREEN
            elif v2_wins > v1_wins:
                scene_winner = '<span style="color: var(--blue); font-weight: bold;">V2 🏆</span>'
                row_style = self._CSS_BG_BLUE
            else:
                scene_winner = f'<span style="{self._CSS_MUTED}">Tie</span>'
                row_style = ''
            rows += f"""
                <tr style="{row_style}">
                    <td><strong>{_esc(scene_type)}</strong></td>
                    <td style="text-align: center;">{_esc(frame_count)}</td>
                    <td style="text-align: center;">{v1_wins}</td>
                    <td style="text-align: center;">{v2_wins}</td>
                    <td style="text-align: center;">{ties}</td>
                    <td style="text-align: center;">{scene_winner}</td>
                </tr>
            """

        return f"""
        <section class="scene-axis-analysis">
            <h2>🎬 Scene-Level Analysis</h2>
            <p style="font-size: 0.9em; color: var(--text-secondary); margin-bottom: 15px;">
                <em>How each encode performs in different scene types. Encodes often have different strengths in dark vs bright scenes.</em>
            </p>
            <table>
                <thead>
                    <tr>
                        <th>Scene Type</th>
                        <th style="text-align: center;">Frames</th>
                        <th style="text-align: center;">V1 Wins</th>
                        <th style="text-align: center;">V2 Wins</th>
                        <th style="text-align: center;">Ties</th>
                        <th style="text-align: center;">Scene Winner</th>
                    </tr>
                </thead>
                <tbody>
                    {rows}
                </tbody>
            </table>
        </section>
        """

    # ------------------------------------------------------------------ N02: measured metrics

    def _create_category_breakdown_section(self, data: Dict[str, Any]) -> str:
        """One table of the measured metrics: value, direction, result, difference and whether it counted."""
        if 'comparison' not in data and 'category_winners' in data:
            data = {'comparison': data}      # older callers passed the comparison dict itself
        metric_list = metric_rows(data)
        if not metric_list:
            return ""
        frames = (data.get('comparison') or {}).get('frames_compared')
        scope = f"the {frames} compared frame pairs" if isinstance(frames, int) and frames > 0 else "the compared frame pairs"
        size_note = measured_at_note(data.get('comparison') or {})
        size_html = f'<p class="note">{_esc(size_note)}</p>' if size_note else ''

        rows = ""
        for r in metric_list:
            result = r['result']
            if result == 'video1':
                result_html = f'<span style="{self._CSS_GREEN_BOLD}">Video 1</span>'
                row_style = self._CSS_BG_GREEN
            elif result == 'video2':
                result_html = '<span style="color: var(--blue); font-weight: bold;">Video 2</span>'
                row_style = self._CSS_BG_BLUE
            else:
                result_html = f'<span style="{self._CSS_MUTED}">{_esc(RESULT_WORDS[result])}</span>'
                row_style = ''
            counted = "Yes" if r['counted'] else f"No: {r['reason']}"
            rows += f"""
                <tr style="{row_style}">
                    <td><strong>{_esc(r['label'])}</strong></td>
                    <td>{_esc(r['video1'])}</td>
                    <td>{_esc(r['video2'])}</td>
                    <td>{_esc(r['direction'])}</td>
                    <td>{result_html}</td>
                    <td>{_esc(r['difference'])}</td>
                    <td style="font-size: 0.9em; color: var(--text-secondary);">{_esc(counted)}</td>
                </tr>
            """

        return f"""
        <section class="category-breakdown">
            <h2>📊 Measured metrics</h2>
            <p style="font-size: 0.9em; color: var(--text-secondary); margin-bottom: 15px;">
                <em>Each value is the average over {_esc(scope)}, on that metric's own scale. "Not measured" and "not applicable" are never counted as a win; a real 0 is a measured 0.</em>
            </p>
            {size_html}
            <table>
                <thead>
                    <tr>
                        <th>Metric</th>
                        <th>Video 1</th>
                        <th>Video 2</th>
                        <th>Better when</th>
                        <th>Result</th>
                        <th>Difference</th>
                        <th>Counted</th>
                    </tr>
                </thead>
                <tbody>
                    {rows}
                </tbody>
            </table>
        </section>
        """

    def _create_tradeoff_section(self, comparison: Dict) -> str:
        """The axes that came out even (an older per-metric report: its trade-offs in words)."""
        tradeoffs = comparison.get('tradeoffs', []) or []
        if not tradeoffs:
            return ""

        items = ""
        for tradeoff in tradeoffs:
            text = str(tradeoff)
            if text.startswith('💡'):
                items += f'<li style="background: rgba(255, 193, 7, 0.15); border-left: 4px solid #FFC107;">{_esc(text)}</li>'
            else:
                items += f'<li>{_esc(text)}</li>'

        return f"""
        <section class="tradeoff-summary">
            <h2>⚖️ {_esc(even_axes_title(comparison))}</h2>
            <ul class="tradeoff-list">
                {items}
            </ul>
        </section>
        """

    def _create_hdr_assessment_section(self, comparison: Dict) -> str:
        """Measured HDR delivery for HDR / Dolby Vision files, and how HDR versus SDR was settled."""
        try:
            from hdr_tonemap import hdr_assessment_lines
            lines = hdr_assessment_lines(comparison.get('hdr_assessment'))
        except Exception:
            lines = []
        if not lines:
            return ""
        items = "".join(f'<li>{_esc(l)}</li>' for l in lines)
        return f"""
        <section class="hdr-assessment-section" style="border: 1px solid rgba(111, 66, 193, 0.4); border-radius: 8px; padding: 20px; margin: 20px 0;">
            <h2>🌈 HDR assessment</h2>
            <p style="font-size: 0.9em; color: var(--text-secondary); margin-bottom: 15px;"><em>Measured from the decoded pictures, not read from file labels.</em></p>
            <ul style="padding-left: 20px;">{items}</ul>
        </section>
        """

    def _create_audio_section(self, audio_summary) -> str:
        """Per-track audio comparison, measured from the decoded signal."""
        try:
            from audio_analyzer import audio_comparison_lines
            lines = audio_comparison_lines(audio_summary)
        except Exception:
            lines = []
        if not lines:
            return ""
        items = "".join(
            f'<li style="margin-left: {20 if l.startswith(" ") else 0}px; list-style: {"none" if l.startswith(" ") or l.endswith(":") else "disc"};">{_esc(l.strip())}</li>'
            for l in lines)
        return f"""
        <section class="audio-section" style="border: 1px solid rgba(23, 162, 184, 0.4); border-radius: 8px; padding: 20px; margin: 20px 0;">
            <h2>🔊 Audio comparison</h2>
            <p style="font-size: 0.9em; color: var(--text-secondary); margin-bottom: 15px;"><em>Measured from the decoded audio signal, not read from codec names.</em></p>
            <ul style="padding-left: 20px;">{items}</ul>
        </section>
        """

    def _create_dv_section(self, comparison: Dict) -> str:
        """Dolby Vision facts per file (profile 8.1 / 8.4 / 5 / 7, base layer, RPU status)."""
        try:
            from dolby_vision_analyzer import dv_report_lines
            lines = dv_report_lines(comparison.get('dv_report'))
        except Exception:
            lines = []
        if not lines:
            return ""
        items = ""
        for line in lines:
            low = line.lower()
            if 'no rpu' in low or 'not dolby vision' in low and 'claims' in low:
                style = 'background: rgba(220, 53, 69, 0.15); border-left: 4px solid #DC3545;'
                icon = '🚨'
            elif low.startswith('warning') or 'could not be verified' in low:
                style = 'background: rgba(255, 193, 7, 0.15); border-left: 4px solid #FFC107;'
                icon = '⚠️'
            else:
                style = 'background: rgba(23, 162, 184, 0.15); border-left: 4px solid #17A2B8;'
                icon = 'ℹ️'
            items += f'<li style="{style}">{icon} {_esc(line.strip())}</li>'
        return f"""
        <section class="dv-section" style="border: 1px solid rgba(23, 162, 184, 0.4); border-radius: 8px; padding: 20px; margin: 20px 0;">
            <h2>🎬 Dolby Vision</h2>
            <p style="font-size: 0.9em; color: var(--text-secondary); margin-bottom: 15px;">
                <em>A file only counts as Dolby Vision when it actually contains an RPU. 8.1 has an HDR10 base layer, 8.4 an HLG base layer, 5 has none.</em>
            </p>
            <ul class="dv-list" style="list-style: none; padding: 0;">
                {items}
            </ul>
        </section>
        """

    def _create_hdr_warnings_section(self, comparison: Dict) -> str:
        """Create HDR quality warnings section for DV/HDR issues."""
        hdr_warnings = comparison.get('hdr_warnings', []) or []
        if not hdr_warnings:
            return ""

        items = ""
        for warning in hdr_warnings:
            text = str(warning)
            if 'CRITICAL' in text.upper() or 'FAKE' in text.upper():
                items += f'<li style="background: rgba(220, 53, 69, 0.15); border-left: 4px solid #DC3545;">🚨 {_esc(text)}</li>'
            elif 'PARTIAL' in text.upper() or 'INCONSISTENT' in text.upper():
                items += f'<li style="background: rgba(255, 193, 7, 0.15); border-left: 4px solid #FFC107;">⚠️ {_esc(text)}</li>'
            else:
                items += f'<li style="background: rgba(23, 162, 184, 0.15); border-left: 4px solid #17A2B8;">ℹ️ {_esc(text)}</li>'

        return f"""
        <section class="hdr-warnings-section" style="background: linear-gradient(135deg, rgba(220, 53, 69, 0.1), rgba(255, 193, 7, 0.1)); border: 1px solid rgba(220, 53, 69, 0.3); border-radius: 8px; padding: 20px; margin: 20px 0;">
            <h2 style="color: var(--bad);">⚠️ HDR Quality Warnings</h2>
            <p style="font-size: 0.9em; color: var(--text-secondary); margin-bottom: 15px;">
                <em>Detected issues with HDR/Dolby Vision metadata or implementation</em>
            </p>
            <ul class="hdr-warnings-list" style="list-style: none; padding: 0;">
                {items}
            </ul>
        </section>
        """

    def _create_decision_explanation_section(self, comparison: Dict) -> str:
        """How the recommendation was made: the stage and rule from the result, and the rule in plain words."""
        decision_stage = comparison.get('decision_stage', '') or ''
        decision_reasons = comparison.get('decision_reasons', []) or []
        hard_rule = comparison.get('hard_rule_applied', '') or ''
        confidence_reason = comparison.get('decision_confidence_reason', '') or ''

        if not decision_stage and not decision_reasons:
            return ""

        undecided = undecided_reason(comparison)
        if undecided:
            heading, decision_html = "Why neither file is recommended", f"<strong>Nothing decided it:</strong> {_esc(undecided)}."
        else:
            heading = "How the recommendation was made"
            decision_html = f"<strong>Decided by:</strong> {_esc(_decided_by(decision_stage, str(hard_rule)))}"

        reason_explanations = {
            'SOURCE_CLASS': 'Source quality hierarchy (REMUX > WEB-DL > WEBRip)',
            'REMUX_VS_WEB': 'REMUX preserves original quality vs. re-encoded web release',
            'DYNAMIC_RANGE': 'Higher dynamic range format detected',
            'DV_VS_HDR10': 'Dolby Vision provides superior HDR metadata',
            'HDR_VS_SDR': 'HDR format preserves more highlight/shadow detail',
            'BIT_DEPTH': 'Higher bit depth provides smoother gradients',
            'CONTAINER': 'Container preference (used only when the measured pictures show no overall lead)',
            'CONTAINER_FORMAT': 'Container format quality difference',
            'RELEASE_TYPE': 'Release source hierarchy applied',
            'CODEC_HIERARCHY': 'More efficient codec detected',
            'BITRATE_STARVATION': 'One video has insufficient bitrate for quality',
            'TIE_BREAK': 'The measured pictures show no overall lead, so a tie-break preference was applied',
            'AUDIO_QUALITY': 'The measured pictures show no overall lead, so the better audio track picked the file',
            'HYBRID_MUX': 'Hybrid mux combines best audio/video sources',
            'MKV_VS_MP4': 'MKV container preference',
            'BIT_DEPTH_10': '10-bit encoding provides better quality',
            'HIGHER_BITRATE': 'Higher bitrate allows more detail',
            'WEIGHTED_SCORING': 'Winner determined by reliability-weighted axis scores',
            'AXIS_WIN_COUNT': 'Winner based on number of axes won'
        }
        reasons_html = ""
        for reason in decision_reasons:
            code = str(reason)
            explanation = reason_explanations.get(code, code.replace('_', ' ').title())
            reasons_html += f'<li><strong>{_esc(code)}</strong>: {_esc(explanation)}</li>'
        factors_html = "" if undecided else f"""
            <div class="decision-reasons" style="margin: 20px 0;">
                <h4 style="color: var(--text-primary);">Key Factors:</h4>
                <ul style="list-style: none; padding-left: 0;">
                    {reasons_html}
                </ul>
            </div>
"""

        hard_rule_html = ""
        if hard_rule and not undecided:
            hard_rule_html = f"""
            <div class="hard-rule-badge" style="background: linear-gradient(135deg, var(--badge-from), var(--badge-to)); color: white; padding: 12px 20px; border-radius: 8px; display: inline-block; margin: 10px 0; font-weight: bold; font-size: 1.1em;">
                ✓ {_esc(hard_rule)}
            </div>
            """
        notes_html = "".join(f"<p style=\"margin: 10px 0;\">{_esc(n)}</p>" for n in rule_notes(comparison))
        confidence_html = ""
        if confidence_reason:
            confidence_html = f'<p style="color: var(--text-secondary); font-style: italic;">Engine note: {_esc(confidence_reason)}</p>'

        return f"""
        <section class="decision-explanation-section" style="background: linear-gradient(135deg, rgba(76, 175, 80, 0.1), rgba(33, 150, 243, 0.1)); border: 2px solid rgba(76, 175, 80, 0.4); border-radius: 12px; padding: 25px; margin: 20px 0;">
            <h2 style="margin-bottom: 15px;">🧠 {heading}</h2>

            <div class="decision-stage" style="font-size: 1.2em; margin-bottom: 15px;">
                {decision_html}
            </div>

            {hard_rule_html}
            {notes_html}
{factors_html}
            {confidence_html}

            <details style="margin-top: 15px; cursor: pointer;">
                <summary style="color: var(--text-secondary);">About how the recommendation is made</summary>
                <p style="font-size: 0.9em; color: var(--text-secondary); margin-top: 10px; line-height: 1.6;">
                    {_esc(self._about_decisions_text(bool(undecided)))}
                </p>
            </details>
        </section>
        """

    @staticmethod
    def _about_decisions_text(undecided: bool = False) -> str:
        weights = ""
        try:
            from decision_engine import AXIS_WEIGHTS
            parts = [f"{_title(name).lower()} {w * 100:.0f}%" + (" (half when the files are not both HDR)"
                                                                   if name == 'hdr_fidelity' else "")
                     for name, w in sorted(AXIS_WEIGHTS.items(), key=lambda kv: -kv[1])]
            weights = " with these weights: " + ", ".join(parts) + "; the other axes are shown but weigh 0"
        except Exception:
            pass
        tie_break = ("can still pick a file; here none did." if undecided
                     else "picks the file, and that adds no picture confidence.")
        return ("Format rules (source class, dynamic range, bit depth) are checked first and can decide the "
                "recommendation on their own; the report says when one did. If no rule decides, the weighted "
                f"axis score decides{weights}. When the measured pictures show no overall lead, a tie-break preference (for "
                f"example the container or the audio) {tie_break}")

    def _create_thumbnail_section(self, v1_name: str, v2_name: str, thumbnails_v1: list, thumbnails_v2: list) -> str:
        """Create video preview thumbnail section"""
        if not thumbnails_v1 and not thumbnails_v2:
            return ""

        thumbnail_html = """
        <section class="thumbnail-section">
            <h2>🎥 Video Preview</h2>
            <div class="thumbnail-grid">
        """
        num_thumbs = max(len(thumbnails_v1), len(thumbnails_v2))
        for i in range(num_thumbs):
            thumbnail_html += '<div class="thumbnail-row">'
            for n, (thumbs, name) in enumerate(((thumbnails_v1, v1_name), (thumbnails_v2, v2_name)), start=1):
                if i < len(thumbs):
                    thumbnail_html += f'''
                <div class="thumbnail-item">
                    <img src="{_esc(thumbs[i])}" alt="{_esc(name)} frame {i+1}">
                    <p class="thumbnail-label">Video {n} - Frame {i+1}</p>
                </div>
                '''
                else:
                    thumbnail_html += '<div class="thumbnail-item"></div>'
            thumbnail_html += '</div>'

        thumbnail_html += """
            </div>
        </section>
        """
        return thumbnail_html

    # ------------------------------------------------------------------ charts, drawn in the page (NEW-2)

    @staticmethod
    def _bar_figure(caption: str, rows: List[Tuple[str, Any, str]], digits: int = 1, scale: float = 100.0,
                    value_text=None) -> str:
        """A bar chart as plain HTML: one row per (label, value, colour variable).

        The bar length is the value on a 0 to ``scale`` line; the number is printed beside it, and a missing value
        says 'not measured' with no bar (never a 0). Colours are the per-theme variables, so both themes work without
        a script; the figure carries the whole chart in words for screen readers.
        """
        parts, words = [], []
        for label, value, colour in rows:
            v = _finite(value)
            text = NOT_MEASURED if v is None else (value_text(v) if value_text else f"{v:.{digits}f}")
            words.append(f"{label} {text}")
            if v is None or scale <= 0:
                fill = ""
            else:
                width = max(0.0, min(100.0, v / scale * 100.0))
                fill = f'<span class="bar-fill" style="width: {width:.2f}%; background: var({colour});"></span>'
            parts.append(f'<div class="bar-row"><span class="bar-label">{_esc(label)}</span>'
                         f'<span class="bar-track" aria-hidden="true">{fill}</span>'
                         f'<span class="bar-value">{_esc(text)}</span></div>')
        aria = f"{caption}: " + ", ".join(words)
        return (f'<figure class="bar-chart" role="img" aria-label="{_esc(aria)}">'
                f'<figcaption>{_esc(caption)}</figcaption>{"".join(parts)}</figure>')

    def _create_score_chart_section(self, v1: Dict, v2: Dict, comparison: Dict) -> str:
        """The two files' picture averages (axis reports) or quality scores (older reports) on a 0 to 100 bar."""
        comparison = comparison or {}
        if comparison.get('axis_results'):
            s1 = comparison.get('axis_avg_score_v1', v1.get('total_score'))
            s2 = comparison.get('axis_avg_score_v2', v2.get('total_score'))
            caption, digits = "Picture average for this pair (0 to 100; compare only within this report)", 2
        else:
            s1, s2 = v1.get('total_score'), v2.get('total_score')
            caption, digits = "Quality score (0 to 100)", 1
        figure = self._bar_figure(caption, [("Video 1", s1, '--chart-v1'), ("Video 2", s2, '--chart-v2')], digits)
        return f"""
        <section class="chart-section score-chart">
            <h2>📈 Score Comparison</h2>
            {figure}
        </section>
        """

    def _create_radar_section(self, v1: Dict, v2: Dict) -> str:
        """Older per-file reports only (axis reports have no inputs for it): each measured value as a pair of bars.

        Only measured values (no HDR row: it used to plot a fixed 80 or 20 from the format label); a missing value
        says 'not measured'.
        """
        def _sharp(v):
            mean = _finite((v.get('sharpness') or {}).get('mean'))
            return None if mean is None else min(100.0, mean / 5)

        def _temporal(v):
            return (v.get('temporal_consistency') or {}).get('temporal_stability')

        rows = [("Video quality", lambda v: v.get('video_quality_score')),
                ("Audio quality", lambda v: v.get('audio_quality_score')),
                ("Sharpness", _sharp),
                ("Temporal stability", _temporal)]
        figures = "".join(
            self._bar_figure(f"{label} (0 to 100)", [("Video 1", read(v1), '--chart-v1'),
                                                     ("Video 2", read(v2), '--chart-v2')])
            for label, read in rows)
        return f"""
        <section class="chart-section metric-breakdown">
            <h2>🎯 Metric Breakdown</h2>
            {figures}
        </section>
        """

    def _create_scene_section(self, v1: Dict, v2: Dict) -> str:
        """Scene types per file (older per-file reports): each type's count as a share of that file's scenes."""
        v1_scenes = v1.get('scenes', {}) or {}
        v2_scenes = v2.get('scenes', {}) or {}
        if not v1_scenes and not v2_scenes:
            return ""

        def figure(n: int, scenes: Dict, colour: str) -> str:
            dist = scenes.get('distribution', {}) or {}
            values = {str(k): _finite(v) for k, v in dist.items()}
            total = math.fsum(v for v in values.values() if v is not None and v > 0)
            caption = f"Video {n}: {scenes.get('total_scenes', 0)} scenes"
            if not values:
                return f"<p><strong>{_esc(caption)}</strong>: no scene types recorded.</p>"
            return self._bar_figure(caption, [(_title(k), v, colour) for k, v in values.items()], scale=total,
                                    value_text=lambda x: f"{x:g}")

        return f"""
        <section class="chart-section scene-distribution">
            <h2>🎞️ Scene Distribution</h2>
            <div class="chart-grid">
                <div>{figure(1, v1_scenes, '--chart-v1')}</div>
                <div>{figure(2, v2_scenes, '--chart-v2')}</div>
            </div>
        </section>
        """

    # ---- Style helpers for the older per-file metrics tables ----

    def _get_impl_style(self, rating: str) -> str:
        if rating in ['excellent', 'good']:
            return self._CSS_GREEN_BOLD
        if rating == 'acceptable':
            return self._CSS_ORANGE
        return self._CSS_RED_BOLD

    def _get_motion_severity_style(self, severity: str) -> str:
        if severity in ['none', 'low']:
            return self._CSS_GREEN
        if severity == 'moderate':
            return self._CSS_ORANGE
        return self._CSS_RED_BOLD

    def _get_motion_score_style(self, score: Any) -> str:
        score = _finite(score)
        if score is None:
            return ''
        if score >= 70:
            return self._CSS_GREEN_BOLD
        if score >= 50:
            return self._CSS_ORANGE
        return self._CSS_RED_BOLD

    def _get_halo_style(self, severity: str) -> str:
        if severity in ['minimal', 'low']:
            return self._CSS_GREEN
        if severity == 'moderate':
            return self._CSS_ORANGE
        return self._CSS_RED_BOLD

    def _get_grain_style(self, classification: str) -> str:
        if classification == 'film_grain':
            return self._CSS_GREEN_BOLD
        if classification == 'compression_noise':
            return self._CSS_RED_BOLD
        return self._CSS_ORANGE

    @staticmethod
    def _penalty_style(value: Any, threshold: float = 5) -> str:
        v = _finite(value)
        return 'color: var(--bad);' if v is not None and v > threshold else ''

    @staticmethod
    def _v(d: Dict, key: str, digits: int = 1, scale: float = 1.0, suffix: str = "") -> str:
        """An older per-file measurement, or 'not measured' (never a stand-in default)."""
        v = _finite((d or {}).get(key))
        return NOT_MEASURED if v is None else f"{v * scale:.{digits}f}{suffix}"

    @staticmethod
    def _word(d: Dict, key: str) -> str:
        value = (d or {}).get(key)
        return NOT_MEASURED if value in (None, '') else _esc(str(value).replace('_', ' ').title())

    # ---- Per-section HTML builders for the older per-file metrics tables ----

    def _metrics_hdr_format_table(self, diffs: Dict) -> str:
        if 'hdr_format' not in diffs:
            return ""
        hdr = diffs['hdr_format']
        return f"""
        <table>
            <thead><tr><th colspan="2">HDR Format</th></tr></thead>
            <tbody>
                <tr><td>Video 1</td><td>{_esc(hdr.get('video1', NOT_MEASURED))}</td></tr>
                <tr><td>Video 2</td><td>{_esc(hdr.get('video2', NOT_MEASURED))}</td></tr>
                <tr><td>Winner</td><td>{_esc(str(hdr.get('winner', 'tie')).upper())}</td></tr>
            </tbody>
        </table>
        """

    def _metrics_hdr_implementation_table(self, v1: Dict, v2: Dict) -> str:
        v1_hdr = v1.get('hdr_implementation')
        v2_hdr = v2.get('hdr_implementation')
        if not v1_hdr and not v2_hdr:
            return ""
        v1_hdr, v2_hdr = v1_hdr or {}, v2_hdr or {}
        v1_r = v1_hdr.get('implementation_rating') or ''
        v2_r = v2_hdr.get('implementation_rating') or ''
        v = self._v
        return f"""
        <table>
            <thead>
                <tr><th colspan="3">HDR Implementation Quality</th></tr>
                <tr><th>Metric</th><th>Video 1</th><th>Video 2</th></tr>
            </thead>
            <tbody>
                <tr>
                    <td><strong>Rating</strong></td>
                    <td style="{self._get_impl_style(v1_r) if v1_r else ''}">{self._word(v1_hdr, 'implementation_rating')}</td>
                    <td style="{self._get_impl_style(v2_r) if v2_r else ''}">{self._word(v2_hdr, 'implementation_rating')}</td>
                </tr>
                <tr><td>Implementation Score</td><td>{v(v1_hdr, 'implementation_score', suffix='/100')}</td><td>{v(v2_hdr, 'implementation_score', suffix='/100')}</td></tr>
                <tr><td>Quality Adjustment</td><td>{v(v1_hdr, 'hdr_implementation_quality')}</td><td>{v(v2_hdr, 'hdr_implementation_quality')}</td></tr>
            </tbody>
        </table>

        <table style="margin-top: 10px;">
            <thead>
                <tr><th colspan="3">Shadow / Midtone / Highlight Analysis</th></tr>
                <tr><th>Region</th><th>Video 1</th><th>Video 2</th></tr>
            </thead>
            <tbody>
                <tr><td>Shadow Score (0.1-5%)</td><td>{v(v1_hdr, 'shadow_score')}</td><td>{v(v2_hdr, 'shadow_score')}</td></tr>
                <tr><td>Midtone Score (20-60%)</td><td>{v(v1_hdr, 'midtone_score')}</td><td>{v(v2_hdr, 'midtone_score')}</td></tr>
                <tr><td>Highlight Score (95-99.9%)</td><td>{v(v1_hdr, 'highlight_score')}</td><td>{v(v2_hdr, 'highlight_score')}</td></tr>
                <tr><td>Black Crush Penalty</td><td style="{self._penalty_style(v1_hdr.get('black_crush_penalty'))}">{v(v1_hdr, 'black_crush_penalty')}</td><td style="{self._penalty_style(v2_hdr.get('black_crush_penalty'))}">{v(v2_hdr, 'black_crush_penalty')}</td></tr>
                <tr><td>Clipping Penalty</td><td style="{self._penalty_style(v1_hdr.get('clipping_penalty'))}">{v(v1_hdr, 'clipping_penalty')}</td><td style="{self._penalty_style(v2_hdr.get('clipping_penalty'))}">{v(v2_hdr, 'clipping_penalty')}</td></tr>
                <tr><td>Raised Blacks Penalty</td><td style="{self._penalty_style(v1_hdr.get('raised_blacks_penalty'))}">{v(v1_hdr, 'raised_blacks_penalty')}</td><td style="{self._penalty_style(v2_hdr.get('raised_blacks_penalty'))}">{v(v2_hdr, 'raised_blacks_penalty')}</td></tr>
            </tbody>
        </table>
        <p style="font-size: 0.85em; color: var(--text-secondary); margin-top: 5px;">
            <em>HDR implementation quality affects the base HDR format score.<br>
            A bad Dolby Vision encode won't automatically beat a well-graded HDR10 or SDR master.</em>
        </p>
        """

    def _metrics_motion_integrity_table(self, v1: Dict, v2: Dict) -> str:
        v1_m = v1.get('motion_integrity')
        v2_m = v2.get('motion_integrity')
        if not v1_m and not v2_m:
            return ""
        v1_m, v2_m = v1_m or {}, v2_m or {}
        v = self._v

        def severity(m, ratio_key, sev_key):
            ratio = v(m, ratio_key, scale=100, suffix='%')
            sev = m.get(sev_key)
            return ratio if not sev else f"{ratio} ({_esc(sev)})"

        html = f"""
        <table>
            <thead>
                <tr><th colspan="3">Motion Integrity Analysis</th></tr>
                <tr><th>Metric</th><th>Video 1</th><th>Video 2</th></tr>
            </thead>
            <tbody>
                <tr>
                    <td><strong>Integrity Score</strong></td>
                    <td style="{self._get_motion_score_style(v1_m.get('motion_integrity_score'))}">{v(v1_m, 'motion_integrity_score', suffix='/100')}</td>
                    <td style="{self._get_motion_score_style(v2_m.get('motion_integrity_score'))}">{v(v2_m, 'motion_integrity_score', suffix='/100')}</td>
                </tr>
                <tr>
                    <td>Frame Blending</td>
                    <td style="{self._get_motion_severity_style(v1_m.get('blend_severity'))}">{severity(v1_m, 'blend_ratio', 'blend_severity')}</td>
                    <td style="{self._get_motion_severity_style(v2_m.get('blend_severity'))}">{severity(v2_m, 'blend_ratio', 'blend_severity')}</td>
                </tr>
                <tr>
                    <td>Duplicate Frames</td>
                    <td style="{self._get_motion_severity_style(v1_m.get('duplicate_severity'))}">{severity(v1_m, 'duplicate_ratio', 'duplicate_severity')}</td>
                    <td style="{self._get_motion_severity_style(v2_m.get('duplicate_severity'))}">{severity(v2_m, 'duplicate_ratio', 'duplicate_severity')}</td>
                </tr>
                <tr><td>Judder Score</td><td>{v(v1_m, 'judder_score')}</td><td>{v(v2_m, 'judder_score')}</td></tr>
                <tr><td>Cadence Pattern</td><td>{self._word(v1_m, 'cadence_pattern')}</td><td>{self._word(v2_m, 'cadence_pattern')}</td></tr>
                <tr>
                    <td>Quality Penalty</td>
                    <td style="{self._penalty_style(v1_m.get('total_penalty'))}">{v(v1_m, 'total_penalty')}</td>
                    <td style="{self._penalty_style(v2_m.get('total_penalty'))}">{v(v2_m, 'total_penalty')}</td>
                </tr>
            </tbody>
        </table>
        """
        html += self._metrics_motion_issues_table(v1_m, v2_m)
        html += """
        <p style="font-size: 0.85em; color: var(--text-secondary); margin-top: 5px;">
            <em>Motion integrity detects frame blending, duplicates, and judder from bad encodes.<br>
            High blending/duplicate ratios indicate re-encoding issues (e.g., WEBRips, improper frame rate conversion).</em>
        </p>
        """
        return html

    def _metrics_motion_issues_table(self, v1_m: Dict, v2_m: Dict) -> str:
        v1_issues = v1_m.get('issues', []) or []
        v2_issues = v2_m.get('issues', []) or []
        if not v1_issues and not v2_issues:
            return ""

        def cell(issues):
            if not issues:
                return f"<span style='{self._CSS_GREEN}'>No issues</span>"
            return ("<ul style='margin: 0; padding-left: 20px;'>"
                    + "".join(f"<li style='{self._CSS_RED}'>{_esc(i)}</li>" for i in issues) + "</ul>")

        return f"""
        <table style="margin-top: 10px;">
            <thead>
                <tr><th colspan="2">Motion Issues Detected</th></tr>
                <tr><th>Video 1</th><th>Video 2</th></tr>
            </thead>
            <tbody><tr><td>{cell(v1_issues)}</td><td>{cell(v2_issues)}</td></tr></tbody>
        </table>
        """

    def _metrics_resolution_table(self, diffs: Dict) -> str:
        if 'resolution' not in diffs:
            return ""
        res = diffs['resolution']
        r1, r2 = res.get('video1', {}) or {}, res.get('video2', {}) or {}
        return f"""
        <table>
            <thead><tr><th colspan="2">Resolution</th></tr></thead>
            <tbody>
                <tr><td>Video 1</td><td>{_esc(r1.get('name', NOT_MEASURED))} ({_esc(r1.get('dimensions', NOT_MEASURED))})</td></tr>
                <tr><td>Video 2</td><td>{_esc(r2.get('name', NOT_MEASURED))} ({_esc(r2.get('dimensions', NOT_MEASURED))})</td></tr>
                <tr><td>Pixel Ratio</td><td>{self._v(res, 'pixel_ratio', 2, suffix='x')}</td></tr>
            </tbody>
        </table>
        """

    def _metrics_sharpness_halo_table(self, diffs: Dict, v1: Dict, v2: Dict) -> str:
        if 'sharpness' not in diffs:
            return ""
        sharp = diffs['sharpness']
        v1_s = v1.get('sharpness', {}) or {}
        v2_s = v2.get('sharpness', {}) or {}
        v1_hs = v1_s.get('halo_severity') or ''
        v2_hs = v2_s.get('halo_severity') or ''
        v = self._v

        def adjusted(s):
            return v(s, 'adjusted_mean', 2) if _finite(s.get('adjusted_mean')) is not None else v(s, 'mean', 2)

        def over(s):
            flag = s.get('is_over_sharpened')
            if flag is None:
                return '', NOT_MEASURED
            return (self._CSS_RED_BOLD, 'Yes ⚠️') if flag else (self._CSS_GREEN, 'No ✓')

        o1, o2 = over(v1_s), over(v2_s)
        return f"""
        <table>
            <thead>
                <tr><th colspan="3">Sharpness & Edge Quality</th></tr>
                <tr><th>Metric</th><th>Video 1</th><th>Video 2</th></tr>
            </thead>
            <tbody>
                <tr><td>Raw Sharpness (Laplacian)</td><td>{v(sharp, 'video1', 2)}</td><td>{v(sharp, 'video2', 2)}</td></tr>
                <tr><td>Adjusted Sharpness (after halo penalty)</td><td>{adjusted(v1_s)}</td><td>{adjusted(v2_s)}</td></tr>
                <tr><td>Winner</td><td colspan="2" style="text-align: center;"><strong>{_esc(str(sharp.get('winner', 'tie')).upper())}</strong></td></tr>
            </tbody>
        </table>

        <table style="margin-top: 15px;">
            <thead>
                <tr><th colspan="3">Halo / Over-Sharpening Detection</th></tr>
                <tr><th>Metric</th><th>Video 1</th><th>Video 2</th></tr>
            </thead>
            <tbody>
                <tr>
                    <td><strong>Halo Severity</strong></td>
                    <td style="{self._get_halo_style(v1_hs) if v1_hs else ''}">{self._word(v1_s, 'halo_severity')}</td>
                    <td style="{self._get_halo_style(v2_hs) if v2_hs else ''}">{self._word(v2_s, 'halo_severity')}</td>
                </tr>
                <tr><td>Halo Score (0-100)</td><td>{v(v1_s, 'halo_score')}</td><td>{v(v2_s, 'halo_score')}</td></tr>
                <tr><td>Median edge overshoot (fraction of edge step)</td><td>{v(v1_s, 'gradient_reversals', 4)}</td><td>{v(v2_s, 'gradient_reversals', 4)}</td></tr>
                <tr><td>Edges with a halo (share)</td><td>{v(v1_s, 'ring_intensity', 4)}</td><td>{v(v2_s, 'ring_intensity', 4)}</td></tr>
                <tr><td>Edges with a halo on both sides (share)</td><td>{v(v1_s, 'edge_symmetry', 3)}</td><td>{v(v2_s, 'edge_symmetry', 3)}</td></tr>
                <tr><td>Sharpness Penalty</td><td>{v(v1_s, 'sharpness_penalty', scale=100, suffix='%')}</td><td>{v(v2_s, 'sharpness_penalty', scale=100, suffix='%')}</td></tr>
                <tr>
                    <td>Over-Sharpened?</td>
                    <td style="{o1[0]}">{o1[1]}</td>
                    <td style="{o2[0]}">{o2[1]}</td>
                </tr>
            </tbody>
        </table>
        <p style="font-size: 0.85em; color: var(--text-secondary); margin-top: 5px;">
            <em>Halos = bright/dark rings around edges from artificial sharpening.<br>
            High halo scores indicate over-sharpened TV/web encodes that may look worse than cleaner, softer sources.</em>
        </p>
        """

    def _metrics_temporal_table(self, diffs: Dict) -> str:
        if 'temporal' not in diffs:
            return ""
        temp = diffs['temporal']
        v1_t = temp.get('video1', {}) or {}
        v2_t = temp.get('video2', {}) or {}
        v = self._v
        return f"""
        <table>
            <thead>
                <tr><th colspan="3">Temporal Consistency</th></tr>
                <tr><th>Metric</th><th>Video 1</th><th>Video 2</th></tr>
            </thead>
            <tbody>
                <tr><td>Stability</td><td>{v(v1_t, 'temporal_stability', suffix='/100')}</td><td>{v(v2_t, 'temporal_stability', suffix='/100')}</td></tr>
                <tr><td>Frame Drops</td><td>{v(v1_t, 'frame_drops', 0)}</td><td>{v(v2_t, 'frame_drops', 0)}</td></tr>
                <tr><td>Judder</td><td>{v(v1_t, 'judder_score')}</td><td>{v(v2_t, 'judder_score')}</td></tr>
                <tr><td>Flicker</td><td>{v(v1_t, 'flicker_score')}</td><td>{v(v2_t, 'flicker_score')}</td></tr>
            </tbody>
        </table>
        """

    def _metrics_artifacts_table(self, v1: Dict, v2: Dict) -> str:
        v1_a = v1.get('artifacts')
        v2_a = v2.get('artifacts')
        if not v1_a and not v2_a:
            return ""
        v1_a, v2_a = v1_a or {}, v2_a or {}
        v1_gc = v1_a.get('grain_classification') or ''
        v2_gc = v2_a.get('grain_classification') or ''
        v = self._v
        return f"""
        <table>
            <thead>
                <tr><th colspan="3">Artifacts & Perceptual Quality</th></tr>
                <tr><th>Metric</th><th>Video 1</th><th>Video 2</th></tr>
            </thead>
            <tbody>
                <tr><td>Blocking</td><td>{v(v1_a, 'blocking', 2)}</td><td>{v(v2_a, 'blocking', 2)}</td></tr>
                <tr><td>Banding</td><td>{v(v1_a, 'banding', 4)}</td><td>{v(v2_a, 'banding', 4)}</td></tr>
                <tr><td><strong>PIQE</strong> (primary, lower=better)</td><td><strong>{v(v1_a, 'piqe')}</strong></td><td><strong>{v(v2_a, 'piqe')}</strong></td></tr>
                <tr><td>BRISQUE (secondary, lower=better)</td><td>{v(v1_a, 'brisque')}</td><td>{v(v2_a, 'brisque')}</td></tr>
                <tr><td><em>NIQE (info only)</em></td><td><em>{v(v1_a, 'niqe', 2)}</em></td><td><em>{v(v2_a, 'niqe', 2)}</em></td></tr>
                <tr style="background-color: var(--winner-bg);"><td><strong>Perceptual Quality Score</strong></td><td><strong>{v(v1_a, 'perceptual_quality', suffix='/100')}</strong></td><td><strong>{v(v2_a, 'perceptual_quality', suffix='/100')}</strong></td></tr>
            </tbody>
        </table>

        <table style="margin-top: 15px;">
            <thead>
                <tr><th colspan="3">Grain vs Noise Analysis</th></tr>
                <tr><th>Metric</th><th>Video 1</th><th>Video 2</th></tr>
            </thead>
            <tbody>
                <tr>
                    <td><strong>Classification</strong></td>
                    <td style="{self._get_grain_style(v1_gc) if v1_gc else ''}">{self._word(v1_a, 'grain_classification')}</td>
                    <td style="{self._get_grain_style(v2_gc) if v2_gc else ''}">{self._word(v2_a, 'grain_classification')}</td>
                </tr>
                <tr><td>Grain Score (higher=more grain-like)</td><td>{v(v1_a, 'grain_score')}</td><td>{v(v2_a, 'grain_score')}</td></tr>
                <tr><td>Luma Noise</td><td>{v(v1_a, 'luma_noise', 2)}</td><td>{v(v2_a, 'luma_noise', 2)}</td></tr>
                <tr><td>Chroma Noise (bad if high)</td><td>{v(v1_a, 'chroma_noise', 2)}</td><td>{v(v2_a, 'chroma_noise', 2)}</td></tr>
                <tr><td>Luma/Chroma Ratio (higher=grain)</td><td>{v(v1_a, 'luma_chroma_ratio', 2)}</td><td>{v(v2_a, 'luma_chroma_ratio', 2)}</td></tr>
                <tr><td>Temporal Consistency</td><td>{v(v1_a, 'temporal_consistency', 3)}</td><td>{v(v2_a, 'temporal_consistency', 3)}</td></tr>
                <tr><td>Noise Penalty</td><td>{v(v1_a, 'noise_penalty', 3)}</td><td>{v(v2_a, 'noise_penalty', 3)}</td></tr>
            </tbody>
        </table>
        <p style="font-size: 0.85em; color: var(--text-secondary); margin-top: 5px;">
            <em>Film Grain = intentional, luma-dominant, temporally stable (not penalized)<br>
            Compression Noise = chroma-heavy, random, temporally inconsistent (penalized)</em>
        </p>
        """

    def _create_metrics_tables(self, v1: Dict, v2: Dict, comparison: Dict) -> str:
        """Older per-file metric tables; each one only when its measurements exist in the report."""
        diffs = comparison.get('differences', {}) or {}
        parts = [
            self._metrics_hdr_format_table(diffs),
            self._metrics_hdr_implementation_table(v1, v2),
            self._metrics_motion_integrity_table(v1, v2),
            self._metrics_resolution_table(diffs),
            self._metrics_sharpness_halo_table(diffs, v1, v2),
            self._metrics_temporal_table(diffs),
            self._metrics_artifacts_table(v1, v2),
        ]
        body = "".join(parts)
        return f"<div class='metrics-grid'>{body}</div>" if body.strip() else ""

    def _create_legacy_metrics_section(self, v1: Dict, v2: Dict, comparison: Dict) -> str:
        tables = self._create_metrics_tables(v1, v2, comparison)
        if not tables:
            return ""
        return f"""
        <section class="metrics-section">
            <h2>📋 Detailed Metrics</h2>
            {tables}
        </section>
        """

    def _create_technical_tables(self, v1: Dict, v2: Dict) -> str:
        """Stream facts as read and decoded, with units; missing values say 'unknown'."""
        metas = [((v.get('metadata') or {}).get('video') or {}) for v in (v1, v2)]

        def text(meta, key):
            value = meta.get(key)
            return "unknown" if value in (None, '', 0) else str(value)

        sources = [((v.get('metadata') or {}).get('enhanced') or {}).get('bitrate_source') for v in (v1, v2)]

        def bitrate(meta):
            return bitrate_words(meta.get('bitrate'), sources[0 if meta is metas[0] else 1])

        def size(meta):
            w, h = _finite(meta.get('width')), _finite(meta.get('height'))
            return f"{w:.0f}x{h:.0f}" if w and h else "unknown"

        names = _names({'video1': v1, 'video2': v2})

        def file_name(meta):
            return names['video1' if meta is metas[0] else 'video2']

        def depth(meta):
            v = _finite(meta.get('bit_depth'))
            return "unknown" if v is None or v <= 0 else f"{v:.0f}-bit"

        properties = [
            ("File", file_name),
            ("Resolution", size),
            ("Codec", lambda m: codec_label(m.get('codec'))),
            ("Video bitrate", bitrate),
            ("Bit depth", depth),
            ("Color primaries", lambda m: text(m, 'color_primaries')),
            ("HDR format", lambda m: str(m.get('hdr_format_commercial') or 'SDR')),
            ("Frame rate (video stream average)", fps_words),
            ("Duration (video stream: frame count / frame rate)", lambda m: format_duration(m.get('duration'))),
        ]
        html = """
        <table>
            <thead>
                <tr><th>Property</th><th>Video 1</th><th>Video 2</th></tr>
            </thead>
            <tbody>
        """
        for label, read in properties:
            html += f"<tr><td>{_esc(label)}</td><td>{_esc(read(metas[0]))}</td><td>{_esc(read(metas[1]))}</td></tr>\n"
        html += "</tbody></table>"
        html += ('<p class="note">Frame rate and duration come from the decoded video stream. The container\'s own '
                 'values are not recorded in this report.</p>')
        return html

    def _get_javascript(self, v1: Dict, v2: Dict, comparison: Dict) -> str:
        """The theme control only. The charts are plain HTML coloured by the theme's variables (no chart library)."""
        return """
        // Saved theme (the standalone file); a host page may also set data-theme itself.
        let savedTheme = null;
        try { savedTheme = localStorage.getItem('theme'); } catch (e) { savedTheme = null; }
        if (savedTheme === 'dark' || savedTheme === 'light') {
            document.documentElement.setAttribute('data-theme', savedTheme);
        }

        function toggleTheme() {
            const root = document.documentElement;
            const next = root.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
            root.setAttribute('data-theme', next);
            try { localStorage.setItem('theme', next); } catch (e) { /* storage unavailable */ }
        }

        const themeButton = document.querySelector('.theme-toggle');
        if (themeButton) themeButton.addEventListener('click', toggleTheme);
        """
