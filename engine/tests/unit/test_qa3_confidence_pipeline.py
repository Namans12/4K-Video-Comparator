"""QA round 3 (2026-12-16), A04 and N13: the final exported confidence obeys every advertised cap.

Runs the real ``compare()`` tail (decision engine, demotion and retry, safeguards, audio tie-break,
summary) and the real JSON export. Only the frame stages are fixed inputs (see qa3_pipeline_harness).

Single tie scale: every final picture tie exports 0 ("no measured picture difference"), the same value
the decision engine already used for a tie-break; the 50 / 55 near-tie values are upper limits.
"""
import pytest

import enhanced_comparator as ec
import qa3_pipeline_harness as h

RAW = 68.78                      # Measurements.json confidence.cases: the raw value of the numeric case
STRONG = ("TrueHD", 8, 3800)     # owner's task file: TrueHD 8 ch 3800 kb/s
WEAK = ("E-AC-3", 6, 768)        # versus E-AC-3 6 ch 768 kb/s
REMUX, WEBRIP = "Movie.2160p.BluRay.REMUX.HEVC-AAA.mkv", "Movie.2160p.WEBRip.x265-BBB.mkv"

CASES = [((1, 0), 55.0), ((0, 1), 55.0), ((4, 3), 55.0), ((0, 0), 50.0), ((3, 3), 50.0), ((6, 3), RAW)]


@pytest.mark.parametrize("counts,expected", CASES, ids=[f"{a}-{b}" for (a, b), _ in CASES])
def test_calibration_counts_respect_caps(counts, expected):
    conf, notes = h.calibrated(RAW, h.counted_axes(*counts), alignment=0.95)
    assert conf == pytest.approx(expected, abs=1e-9)
    if expected < RAW:
        assert any("Near-tie outcome confidence cap" in n for n in notes)


@pytest.mark.parametrize("counts,cap", CASES, ids=[f"{a}-{b}" for (a, b), _ in CASES])
def test_final_exported_confidence_respects_caps_through_compare(counts, cap, monkeypatch, tmp_path):
    """Axis path (decision engine off): the exported value never exceeds the calibrated cap."""
    monkeypatch.setattr(ec, "DECISION_ENGINE_AVAILABLE", False)
    axes = h.counted_axes(*counts)
    conf, notes = h.calibrated(RAW, axes, alignment=0.95)
    comp = h.comparator(h.meta("a.mkv"), h.meta("b.mkv"), h.axis_result(axes, conf, notes))
    c = h.export_through_video_comparator(monkeypatch, comp, tmp_path)["comparison"]
    assert c["confidence_score"] <= cap
    if counts[0] == counts[1]:
        assert c["winner"] == "tie"
        assert c["confidence_score"] == 0.0           # one tie scale, same as a decision-engine tie
        assert "not a 50/50" in c["confidence_meaning"]
    else:
        assert c["winner"] == ("video1" if counts[0] > counts[1] else "video2")
        assert c["confidence_score"] == pytest.approx(cap, abs=1e-9)
        assert c["confidence_basis"] == "measured_picture"


def _audio_run(audio1, audio2, alignment, monkeypatch, tmp_path, names=(REMUX, WEBRIP)):
    assert ec.DECISION_ENGINE_AVAILABLE, "the real decision engine must run"
    axes = h.counted_axes(0, 0)
    conf, notes = h.calibrated(RAW, axes, alignment=alignment)
    assert conf == 50.0 and any("Near-tie" in n for n in notes)
    comp = h.comparator(h.meta(names[0], audio=audio1), h.meta(names[1], audio=audio2),
                        h.axis_result(axes, conf, notes), alignment=alignment)
    return h.export_through_video_comparator(monkeypatch, comp, tmp_path)["comparison"]


@pytest.mark.parametrize("alignment", [0.85, 0.95])
def test_audio_preference_never_lifts_a_capped_tie_through_compare(alignment, monkeypatch, tmp_path):
    c = _audio_run(STRONG, WEAK, alignment, monkeypatch, tmp_path)
    assert c["decision_stage"] == "audio_tie_break"
    assert c["winner"] == "video1"
    assert c["confidence_score"] <= 50.0
    assert c["confidence_score"] == 0.0               # audio is a preference, not picture certainty
    assert c["confidence_basis"] == "picture_same"       # EF: the interim 'picture_tie' basis is now picture_same (0-0)
    assert "55%" not in c["summary"] and "55%" not in c["detailed_explanation"]
    assert "TIE" in c["summary"] and "audio" in c["summary"].lower()
    assert "picked by audio" in c["detailed_explanation"]
    assert "Audio tie-break preference" in c["decision_confidence_reason"]
    assert "audio" in c["confidence_meaning"].lower()


@pytest.mark.parametrize("alignment", [0.85, 0.95])
def test_equal_audio_stays_a_tie(alignment, monkeypatch, tmp_path):
    c = _audio_run(WEAK, WEAK, alignment, monkeypatch, tmp_path)
    assert c["winner"] == "tie" and c["decision_stage"] != "audio_tie_break"
    assert c["confidence_score"] == 0.0


@pytest.mark.parametrize("alignment", [0.85, 0.95])
def test_reversed_audio_picks_video2_without_lifting(alignment, monkeypatch, tmp_path):
    c = _audio_run(WEAK, STRONG, alignment, monkeypatch, tmp_path)
    assert c["winner"] == "video2" and c["decision_stage"] == "audio_tie_break"
    assert c["confidence_score"] == 0.0
    assert "55%" not in c["summary"]


def test_without_a_demoted_rule_the_tie_break_blocks_audio(monkeypatch, tmp_path):
    names = ("Movie.2160p.WEB-DL.HEVC-AAA.mkv", "Movie.2160p.WEB-DL.HEVC-BBB.mkv")
    c = _audio_run(STRONG, WEAK, 0.95, monkeypatch, tmp_path, names=names)
    assert c["winner"] == "tie" and c["decision_stage"] == "tie_break"
    assert c["confidence_score"] == 0.0


def test_rule_winner_does_not_inherit_the_other_files_lead(monkeypatch, tmp_path):
    """BTM-vs-ETHEL: the pictures lean to video 2 (0-2); the DV-over-SDR rule picks video 1."""
    pairs = h.load_pairs()
    pair = pairs["BTM-vs-ETHEL"]
    archived_conf = pair["comparison"]["confidence_score"]
    axes = h.axes_from_fixture(pair["comparison"]["axis_results"], hdr_inactive=True)
    comp = h.comparator(h.meta(pair["video1"]["filename"], hdr="Dolby Vision"),
                        h.meta(pair["video2"]["filename"], hdr="SDR"),
                        h.axis_result(axes, archived_conf), hdr_assessment=h.genuine_hdr_assessment(1))
    c = h.export_through_video_comparator(monkeypatch, comp, tmp_path)["comparison"]
    assert c["winner"] == "video1" and c["decision_stage"] == "hard_rules"
    assert c["confidence_score"] == 0.0               # no measured advantage for the rule's pick
    assert c["confidence_basis"] == "rule_against_picture"
    assert c["picture_leader"] == "video2"
    assert c["picture_leader_confidence"] == pytest.approx(archived_conf, abs=1e-9)
    assert f"{archived_conf:.0f}% confidence" not in c["summary"]
    # FIX2 (NEW-1): the lean names its basis (picture checks won).
    assert "leaned to the other file by picture checks won" in c["summary"]
    assert "Analytical Confidence: 28% (quality difference detected)" not in c["detailed_explanation"]
    assert "picked by rule" in c["detailed_explanation"]
    assert "the other file won 2 picture checks" in c["confidence_meaning"]


def test_tie_break_and_axis_ties_export_the_same_value(monkeypatch, tmp_path):
    """A decision-engine tie-break (MKV over MP4 on equal pictures) and an axis-path tie: one scale."""
    axes = h.counted_axes(0, 0)
    conf, notes = h.calibrated(RAW, axes, alignment=0.95)
    comp = h.comparator(h.meta("Movie.2160p.WEB-DL-AAA.mkv"), h.meta("Movie.2160p.WEB-DL-AAA.mp4"),
                        h.axis_result(axes, conf, notes), audio_tiebreak=False)
    tie_break = h.export_through_video_comparator(monkeypatch, comp, tmp_path)["comparison"]
    assert tie_break["decision_stage"] == "tie_break" and tie_break["winner"] == "video1"

    monkeypatch.setattr(ec, "DECISION_ENGINE_AVAILABLE", False)
    comp = h.comparator(h.meta("a.mkv"), h.meta("b.mkv"), h.axis_result(axes, conf, notes))
    axis_tie = h.export_through_video_comparator(monkeypatch, comp, tmp_path)["comparison"]
    assert axis_tie["winner"] == "tie"

    assert tie_break["confidence_score"] == axis_tie["confidence_score"] == 0.0
    for c in (tie_break, axis_tie):
        assert c["confidence_basis"] == "picture_same"   # EF: every axis tied (0-0), so the pictures measure the same
        assert "0%" in c["confidence_meaning"] and "not a 50/50" in c["confidence_meaning"]
