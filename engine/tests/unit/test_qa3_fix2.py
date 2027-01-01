"""QA round 3, FIX2: engine fixes from the live pass (LIVE-A2 report).

N02 residual: the export never writes an audio score it did not measure (null, not 0); old JSON with 0 still loads.
NEW-1: a sentence that states the picture lean names its basis (picture checks won) and, when the overall picture
       scores are close or favour the other file, says so; no bare percentage is shown as the lean.
NEW-2: the standalone HTML report loads nothing from the network; the score chart is drawn in the page.
NEW-6: the "Picture average" explanation appears once.
NEW-4: proper metric names (SSIM, MS-SSIM, PIQE ...) and one plain codec label per stream.
NEW-5: report file names keep the distinguishing tail of each name.

Inputs: the archived Full reports (``fixtures/qa3_full_pairs.json``, old shape) and the same pairs through the real
``compare()`` tail and export (``qa3_pipeline_harness``, new shape). Expected numbers are worked out here.
"""
import copy
import json
import logging
import math
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

import enhanced_comparator as ec
import qa3_pipeline_harness as h
import html_report_generator as hrg
from html_report_generator import HTMLReportGenerator, text_verdict_lines
from test_qa3_html_report_truth import independent, new_shape, section, visible
from test_qa3_text_report import write_text
from videosuite import cli
from videosuite.fusion import fuse
from videosuite.pixel import pair_report_name
from videosuite.ranking import merge_pairs, pair_from_report, rank_quality

FULL = h.load_pairs()
MIXED = ("BYNDR-vs-ETHEL", "BTM-vs-ETHEL")
NAMES = {"BYNDR-vs-BTM": ("BYNDR", "BTM"), "BYNDR-vs-ETHEL": ("BYNDR", "ETHEL"), "BTM-vs-ETHEL": ("BTM", "ETHEL")}
IDS = ["BYNDR", "BTM", "ETHEL"]


def _new(pair, monkeypatch):
    return new_shape(FULL, pair, monkeypatch)


def _page(data):
    return HTMLReportGenerator()._create_html_template(copy.deepcopy(data))


# ================================================================ N02: no audio score that was never measured

def test_engine_export_leaves_the_unmeasured_audio_score_empty(monkeypatch):
    results = _new("BYNDR-vs-ETHEL", monkeypatch)
    for side in ("video1", "video2"):
        assert "audio_quality_score" in results[side] and results[side]["audio_quality_score"] is None
    assert '"audio_quality_score": null' in json.dumps(results)


def test_fast_path_export_leaves_the_unmeasured_audio_score_empty(monkeypatch):
    import video_comparator as vc
    fast = SimpleNamespace(winner="video1", video1_wins=7, video2_wins=5, ties=0, frames_compared=25,
                           elapsed_seconds=1.0, metrics=[])
    monkeypatch.setattr(vc, "FastVideoComparator", lambda *a, **k: SimpleNamespace(compare=lambda: fast))
    comp = vc.MovieVideoComparator.__new__(vc.MovieVideoComparator)
    comp.config = SimpleNamespace(skip_intro_seconds=0.0)
    comp.video1_path, comp.video2_path = Path("a.mkv"), Path("b.mkv")
    comp.logger = logging.getLogger("fix2.fast")
    comp.progress_callback = None
    comp.extract_full_metadata = lambda p: {"video": {}}
    results = comp._compare_with_fast()
    assert results["video1"]["audio_quality_score"] is None and results["video2"]["audio_quality_score"] is None


def test_unknown_video_bitrate_is_exported_as_missing_not_zero(monkeypatch):
    m1 = h.meta("a.mkv")
    m1.bitrate_kbps = 0
    axes = h.counted_axes(3, 1)
    comp = h.comparator(m1, h.meta("b.mkv"), h.axis_result(axes, 60.0))
    results = h.export_through_video_comparator(monkeypatch, comp, None)
    assert results["video1"]["metadata"]["video"]["bitrate"] is None
    assert results["video2"]["metadata"]["video"]["bitrate"] == 20_000_000


def test_unknown_metadata_in_the_enhanced_block_is_exported_as_missing_not_zero(monkeypatch, tmp_path):
    """FIX2 round 1 (M3): frame rate, duration, audio channels and audio bitrate that were not read export null."""
    m1 = h.meta("a.mkv", audio=("E-AC-3", 0, 0))
    m1.fps, m1.duration_seconds = 0.0, 0.0
    comp = h.comparator(m1, h.meta("b.mkv"), h.axis_result(h.counted_axes(3, 1), 60.0))
    results = h.export_through_video_comparator(monkeypatch, comp, None)
    unknown = results["video1"]["metadata"]["enhanced"]
    known = results["video2"]["metadata"]["enhanced"]
    for key in ("fps", "duration", "audio_channels", "audio_bitrate_kbps"):
        assert unknown[key] is None, key
    assert unknown["audio"] == "E-AC-3"                                   # no "0ch" in the label either
    assert (known["fps"], known["duration"], known["audio_channels"], known["audio_bitrate_kbps"]) == \
        (24.0, "60m 0s", 6, 768)
    # every engine reader of the export handles the nulls
    text = write_text(results, tmp_path)
    assert "Frame rate (video stream average): unknown" in text and "WINNER: Video 1 (a.mkv)" in text
    assert "a.mkv" in visible(_page(results))


def test_old_json_with_zero_metadata_still_loads_and_renders(tmp_path):
    data = copy.deepcopy(FULL["BYNDR-vs-ETHEL"])
    for side in ("video1", "video2"):
        data[side]["metadata"]["enhanced"] = {"fps": 0, "duration": "0m 0s", "audio_channels": 0,
                                              "audio_bitrate_kbps": 0, "audio": "E-AC-3 0ch"}
    assert "Picture average" in visible(_page(data))
    assert "RECOMMENDED" in write_text(data, tmp_path)


def test_old_json_with_an_audio_zero_still_loads_and_renders(tmp_path):
    data = copy.deepcopy(FULL["BYNDR-vs-ETHEL"])
    for side in ("video1", "video2"):
        data[side]["audio_quality_score"] = 0
    assert "Picture average" in visible(_page(data))
    assert "RECOMMENDED" in write_text(data, tmp_path)


def test_a_missing_audio_score_is_never_drawn_as_a_number():
    legacy = {"video1": {"filename": "a.mkv", "total_score": 71.0, "video_quality_score": 71.0,
                         "audio_quality_score": None, "metadata": {"video": {}}},
              "video2": {"filename": "b.mkv", "total_score": 60.0, "video_quality_score": 60.0,
                         "audio_quality_score": 80.0, "metadata": {"video": {}}},
              "comparison": {"winner": "video1"}}
    chart = section(_page(legacy), "chart-section metric-breakdown")
    audio = [visible(f) for f in re.findall(r"(?is)<figure\b[^>]*>(.*?)</figure>", chart) if "Audio" in visible(f)]
    assert len(audio) == 1, chart
    assert "Video 1 not measured" in audio[0] and "Video 2 80.0" in audio[0]
    assert "0.0" not in audio[0].replace("80.0", "")


# ================================================================ NEW-1: one lean, its basis named, never two opposite messages

def _expected_scores(pair):
    """Independent: the weighted decision scores and the active-axis averages from the archived axis rows."""
    calc = independent(FULL[pair]["comparison"]["axis_results"])
    return calc["weighted"], calc["mean"]


@pytest.mark.parametrize("pair", MIXED)
def test_report_lean_names_checks_won_and_the_closer_scores(pair, monkeypatch, tmp_path):
    data = _new(pair, monkeypatch)
    c = data["comparison"]
    (w1, w2), (m1, m2) = _expected_scores(pair)
    # Numbers are unchanged by the wording fix.
    assert c["winner"] == "video1" and c["confidence_score"] == 0.0 and c["confidence_basis"] == "rule_against_picture"
    assert c["video1_score"] == pytest.approx(w1, abs=1e-3) and c["video2_score"] == pytest.approx(w2, abs=1e-3)
    assert w1 > w2 and m1 > m2 and abs(w1 - w2) < 1.0        # the recommended file scores (slightly) higher
    lean = f"{c['picture_leader_confidence']:.0f}%"
    labelled = f"Confidence of the other file's lead in picture checks won: {lean}"
    verdicts = ("\n".join(text_verdict_lines(data)), visible(section(_page(data), "summary")))
    for text in verdicts + (write_text(data, tmp_path),):
        assert "the other file won 2 picture checks, the recommended file won none, 6 were even" in text
        assert ("the overall picture scores are within 1 point of each other and slightly favour the recommended "
                f"file (weighted decision scores {w1:.2f} for the recommended file, {w2:.2f} for the other file; "
                f"picture averages {m1:.2f} for the recommended file, {m2:.2f} for the other file)") \
            in text.lower()                                              # FIX2 M4: each number names its file
        assert "Measured lean toward the other file" not in text
        assert labelled in text
    for text in verdicts:                                                # the percentage only with its label
        assert re.search(r"(?<![\d.])%s" % re.escape(lean), text.replace(labelled, "")) is None


@pytest.mark.parametrize("pair", MIXED)
def test_old_shape_report_lean_names_checks_won_and_the_closer_scores(pair, tmp_path):
    data = copy.deepcopy(FULL[pair])
    c = data["comparison"]
    s1, s2 = c["video1_score"], c["video2_score"]
    text = "\n".join(text_verdict_lines(data))
    assert "the other file won 2 picture checks, the recommended file won none, 6 were even" in text
    assert (f"slightly favour the recommended file (weighted decision scores {s1:.2f} for the recommended file, "
            f"{s2:.2f} for the other file") in text
    assert f"Confidence of the other file's lead in picture checks won: {c['confidence_score']:.0f}%" in text


@pytest.mark.parametrize("pair", MIXED)
def test_engine_summary_and_meaning_name_checks_won_and_the_closer_scores(pair, monkeypatch):
    c = _new(pair, monkeypatch)["comparison"]
    (w1, w2), _ = _expected_scores(pair)
    for text in (c["summary"], c["confidence_meaning"], c["detailed_explanation"]):
        assert "picture checks won" in text, text
        assert "slightly favour" in text and "picture axes" not in text, text            # M5: one word, picture checks
        assert "picture evidence favoured" not in text.lower() and "measured better on" not in text
    assert f"{w1:.2f} for this file, {w2:.2f} for the other file" in c["summary"]       # M4: each number names its file
    assert f"{w1:.2f} for the recommended file, {w2:.2f} for the other file" in c["confidence_meaning"]
    assert f"{w1:.2f} for this file, {w2:.2f} for the other file" in c["detailed_explanation"]
    assert "picture checks 0 won, 2 lost, 6 even" in c["summary"]               # the counts sit in the same summary
    for text in (c["confidence_meaning"], c["detailed_explanation"]):
        assert "the other file won 2 picture checks" in text and "won none, 6 were even" in text, text
    assert f"{c['picture_leader_confidence']:.0f}% is the confidence of the other file's lead in picture checks won" \
        in c["confidence_meaning"]


def test_tie_pair_wording_is_unchanged(monkeypatch):
    data = _new("BYNDR-vs-BTM", monkeypatch)
    text = "\n".join(text_verdict_lines(data))
    assert "RESULT: TIE. The pictures measure the same." in text and "picture checks" not in text
    assert "picture checks" not in data["comparison"]["summary"] + data["comparison"]["confidence_meaning"]


def _rank(doc, labels):
    items = [(a, b, pair_from_report(doc[key])) for key, (a, b) in NAMES.items()]
    return rank_quality(IDS, merge_pairs(items), labels=labels)


def test_ranking_rule_sentence_names_checks_won_and_the_closer_scores():
    labels = {"BYNDR": "BYNDR.mkv", "BTM": "BTM.mp4", "ETHEL": "ETHEL.mkv"}
    rows = {r["id"]: r for r in _rank(FULL, labels)}
    entry = rows["BYNDR"]["rule_wins"][0]
    c = FULL["BYNDR-vs-ETHEL"]["comparison"]
    assert entry["picture_lean"] == "ETHEL" and entry["score_gap"] == round(abs(c["video1_score"] - c["video2_score"]), 4)
    assert entry["picture_checks"] == {"winner": 0, "loser": 2, "even": 6}
    assert entry["picture_scores"] == {"winner": round(c["video1_score"], 4), "loser": round(c["video2_score"], 4)}
    pb = {i: {"score": 80.0, "score_range": [80.0, 80.0], "verdict": "PLAYS_WELL", "issues": [], "effective_hdr": "sdr",
              "effective_audio": None, "evidence": None} for i in IDS}
    fused = {r["id"]: r for r in fuse(list(rows.values()), pb, 0.5, 0.5, labels)["ranking"]}
    for top, s1, s2 in (("BYNDR", c["video1_score"], c["video2_score"]),
                        ("BTM", FULL["BTM-vs-ETHEL"]["comparison"]["video1_score"],
                         FULL["BTM-vs-ETHEL"]["comparison"]["video2_score"])):
        note = " ".join(fused[top]["rule_notes"])
        assert (f"{labels[top]} ranks above ETHEL.mkv by the Dolby Vision over SDR rule, although the measured pictures "
                f"leaned to ETHEL.mkv by picture checks won: ETHEL.mkv won 2 picture checks, {labels[top]} won none, "
                f"6 were even; the overall picture scores are within 1 point of each other and slightly favour "
                f"{labels[top]} ({s1:.2f} for {labels[top]}, {s2:.2f} for ETHEL.mkv)") in note, note
    # rank, shares and leans are unchanged
    assert [r["id"] for r in sorted(rows.values(), key=lambda r: r["rank"])][0] in ("BYNDR", "BTM")


@pytest.mark.parametrize("wins,s1,s2,clause", [
    ((0, 2), 55.0, 60.0, None),                                         # B leads on checks and on scores, far apart
    ((0, 2), 60.0, 55.0, "favour A (60.00 for A, 55.00 for B)"),        # the scores favour the rule's pick by 5 points
    ((0, 2), 60.4, 60.0, "are within 1 point of each other and slightly favour A (60.40 for A, 60.00 for B)"),
    ((0, 2), 62.0, 60.0, "favour A (62.00 for A, 60.00 for B)"),
    ((0, 2), 60.0, 60.4, "are within 1 point of each other"),           # close, and they lean the same way as the checks
])
def test_rank_lean_clause_follows_the_scores(wins, s1, s2, clause):
    rule = "DYNAMIC_RANGE: DOLBY_VISION > SDR"
    rep = {"comparison": {"winner": "video1", "classification": "hard_win", "decision_stage": "hard_rules",
                          "video1_score": s1, "video2_score": s2, "hard_rule_applied": rule,
                          "video1_wins": wins[0], "video2_wins": wins[1], "ties": 8 - sum(wins)}}
    rows = {r["id"]: r for r in rank_quality(["A", "B"], {("A", "B"): pair_from_report(rep)}, labels={"A": "A", "B": "B"})}
    pb = {i: {"score": 80.0, "score_range": [80.0, 80.0], "verdict": "PLAYS_WELL", "issues": [], "effective_hdr": "sdr",
              "effective_audio": None, "evidence": None} for i in ("A", "B")}
    note = " ".join({r["id"]: r for r in fuse(list(rows.values()), pb, 0.5, 0.5, {"A": "A", "B": "B"})["ranking"]}["A"]["rule_notes"])
    assert "B won 2 picture checks, A won none, 6 were even" in note
    if clause is None:
        assert "overall picture scores" not in note
    else:
        assert "the overall picture scores " + clause in note, note
    if s1 > s2:
        assert "favour A" in note                                        # never "leaned to B" beside a higher A without it


@pytest.mark.parametrize("lean,words", [("same", "the pictures measure the same"),
                                        ("even", "the measured pictures showed no overall lead"),
                                        ("uncertain", "the frames could not be matched well enough"),
                                        (None, "the measured picture result was not recorded")])
def test_rule_sentence_keeps_the_closeness_clause_for_word_leans(lean, words):
    """FIX2 round 1 (M2): as before FIX2 (and as the Dashboard words it), a close pair with no lean keeps the clause."""
    from videosuite.ranking import rule_sentence
    close = rule_sentence("A", "B", "DYNAMIC_RANGE: DOLBY_VISION > SDR", lean, 0.4)
    assert close == (f"A ranks above B by the Dolby Vision over SDR rule; {_lean_words(lean)}; "
                     "the picture scores are within 1 point of each other")
    assert words in close
    far = rule_sentence("A", "B", "DYNAMIC_RANGE: DOLBY_VISION > SDR", lean, 3.0)
    assert "within" not in far and rule_sentence("A", "B", "X: A > B", lean).endswith(_lean_words(lean))


def _lean_words(lean):
    from videosuite.ranking import _LEAN_WORDS
    return _LEAN_WORDS[lean]


def test_cli_format_rule_line_names_checks_won(tmp_path, capsys):
    from videosuite.ranking import rule_sentence
    text = rule_sentence("A.mkv", "B.mkv", "DYNAMIC_RANGE: DOLBY_VISION > SDR", "B.mkv", 0.44,
                         checks={"winner": 0, "loser": 2, "even": 6}, scores={"winner": 56.81, "loser": 56.37})
    assert text == ("A.mkv ranks above B.mkv by the Dolby Vision over SDR rule, although the measured pictures leaned to "
                    "B.mkv by picture checks won: B.mkv won 2 picture checks, A.mkv won none, 6 were even; the overall "
                    "picture scores are within 1 point of each other and slightly favour A.mkv (56.81 for A.mkv, 56.37 for B.mkv)")


# ================================================================ NEW-2: fully offline report

_REMOTE = [r"<script\b[^>]*\bsrc\s*=\s*[\"']?\s*(?:https?:)?//", r"<link\b[^>]*\bhref\s*=\s*[\"']?\s*(?:https?:)?//",
           r"@import", r"url\(\s*[\"']?\s*(?:https?:)?//", r"<(?:img|iframe|source|video|audio|embed)\b[^>]*\bsrc\s*=\s*[\"']?\s*(?:https?:)?//",
           r"@font-face"]


def _legacy():
    return {"video1": {"filename": "a.mkv", "total_score": 71.0, "video_quality_score": 71.0, "audio_quality_score": 50.0,
                       "sharpness": {"mean": 300.0}, "scenes": {"total_scenes": 4, "distribution": {"dark": 2, "action": 2}},
                       "metadata": {"video": {"hdr_format_commercial": "HDR10"}}},
            "video2": {"filename": "b.mkv", "total_score": 60.0, "video_quality_score": 60.0,
                       "scenes": {"total_scenes": 1, "distribution": {"bright": 1}},
                       "metadata": {"video": {"hdr_format_commercial": "SDR"}}},
            "comparison": {"winner": "video1"}}


@pytest.mark.parametrize("kind", ["new", "old", "legacy"])
def test_html_report_loads_nothing_from_the_network(kind, monkeypatch):
    data = _new("BYNDR-vs-ETHEL", monkeypatch) if kind == "new" else (
        copy.deepcopy(FULL["BYNDR-vs-ETHEL"]) if kind == "old" else _legacy())
    page = _page(data)
    for pattern in _REMOTE:
        assert re.search(pattern, page, re.I) is None, pattern
    assert "jsdelivr" not in page and "new Chart(" not in page and "<canvas" not in page


@pytest.mark.parametrize("pair", MIXED)
def test_score_chart_is_drawn_in_the_page_with_the_same_numbers(pair, monkeypatch):
    data = _new(pair, monkeypatch)
    _, (m1, m2) = _expected_scores(pair)
    chart = section(_page(data), "chart-section score-chart")
    text = visible(chart)
    assert "Score Comparison" in text and "Picture average for this pair" in text
    assert f"Video 1 {m1:.2f}" in text and f"Video 2 {m2:.2f}" in text
    widths = [float(w) for w in re.findall(r"width:\s*([0-9.]+)%", chart)]
    assert widths == pytest.approx([m1, m2], abs=0.01)                  # bar length = value on the 0 to 100 scale
    assert "var(--chart-v1)" in chart and "var(--chart-v2)" in chart     # both themes define these colours
    assert re.search(r'role="img"[^>]*aria-label="[^"]*Video 1 %.2f[^"]*Video 2 %.2f' % (m1, m2), chart)


def test_legacy_metric_and_scene_charts_are_drawn_in_the_page():
    page = _page(_legacy())
    metric = visible(section(page, "chart-section metric-breakdown"))
    assert "HDR" not in metric                                           # no invented HDR spoke
    assert "Sharpness" in metric and "not measured" in metric           # video 2 has no sharpness: no bar, never 0
    scenes = visible(section(page, "chart-section scene-distribution"))
    assert "Dark 2" in scenes and "Action 2" in scenes and "Bright 1" in scenes


# ================================================================ NEW-6: the picture average is explained once

@pytest.mark.parametrize("kind", ["new", "old"])
def test_picture_average_is_explained_once(kind, monkeypatch):
    data = _new("BYNDR-vs-ETHEL", monkeypatch) if kind == "new" else copy.deepcopy(FULL["BYNDR-vs-ETHEL"])
    text = visible(_page(data))
    explained = re.findall(r"Picture average(?: for this pair)?: (?:the|is the) (?:plain )?average", text)
    assert len(explained) == 1, explained


# ================================================================ NEW-4: proper names

def test_engine_metric_display_names_are_proper_names(monkeypatch):
    names = {"ssim": "SSIM", "ms_ssim": "MS-SSIM", "piqe": "PIQE", "brisque": "BRISQUE", "neural_iqa": "Neural IQA",
             "hdr_shadow_score": "HDR Shadow Score", "noise_level": "Noise Level"}
    comp = h.comparator(h.meta("a.mkv"), h.meta("b.mkv"), h.axis_result(h.counted_axes(1, 0), 50.0))
    frames = [ec.FramePairAnalysis(i, i, float(i), "midtone", {n: (10.0 + i, 12.0) for n in names}) for i in range(3)]
    metrics, _ = ec.EnhancedVideoComparator._aggregate_metrics(comp, frames)
    assert {m.name: m.display_name for m in metrics} == names
    for raw, proper in names.items():
        assert hrg.metric_display_name(raw) == proper
    assert hrg.metric_display_name("vmaf") == "VMAF"


@pytest.mark.parametrize("raw,label", [("V_MPEGH/ISO/HEVC", "HEVC (H.265)"), ("hev1", "HEVC (H.265)"),
                                       ("hvc1", "HEVC (H.265)"), ("hevc", "HEVC (H.265)"),
                                       ("V_MPEG4/ISO/AVC", "AVC (H.264)"), ("avc1", "AVC (H.264)"), ("h264", "AVC (H.264)"),
                                       ("av01", "AV1"), ("V_AV1", "AV1"), ("vp09", "VP9"), ("", "unknown"),
                                       (None, "unknown"), ("XYZ1", "XYZ1")])
def test_codec_label(raw, label):
    assert hrg.codec_label(raw) == label


def test_reports_show_one_codec_label_and_the_json_keeps_the_raw_id(monkeypatch, tmp_path):
    data = _new("BYNDR-vs-BTM", monkeypatch)
    data["video2"]["metadata"]["video"]["codec"] = "hev1"                 # the MP4's raw sample entry
    assert data["video1"]["metadata"]["video"]["codec"] == "V_MPEGH/ISO/HEVC"
    text = write_text(data, tmp_path)
    assert text.count("Codec: HEVC (H.265)") == 2 and "V_MPEGH" not in text.split("MEASURED METRICS")[0]
    tech = visible(section(_page(data), "technical-section"))
    assert "Codec HEVC (H.265) HEVC (H.265)" in tech and "hev1" not in tech
    m = h.meta("a.mkv")
    m.codec = "V_MPEGH/ISO/HEVC"
    comp = h.comparator(m, h.meta("b.mkv"), h.axis_result(h.counted_axes(3, 1), 60.0))
    video = h.export_through_video_comparator(monkeypatch, comp, None)["video1"]["metadata"]["video"]
    assert video["codec"] == "V_MPEGH/ISO/HEVC" and video["codec_label"] == "HEVC (H.265)"


def test_json_and_html_metric_names_are_proper_names(monkeypatch):
    data = _new("BTM-vs-ETHEL", monkeypatch)
    metrics = visible(section(_page(data), "category-breakdown"))
    for proper in ("SSIM", "MS-SSIM", "PIQE", "BRISQUE", "Neural IQA"):
        assert proper in metrics
    for wrong in ("Ssim", "Ms Ssim", "Piqe", "Brisque", "Neural Iqa"):
        assert wrong not in metrics


# ================================================================ NEW-5: distinguishable report names

FILM = "Some.Long.Film.Title.Here.2026.2160p"


def _media(tmp_path, name):
    d = tmp_path / "media"
    d.mkdir(exist_ok=True)
    (d / name).write_bytes(b"x")
    return str(d / name)


def test_report_names_keep_the_distinguishing_tail(tmp_path):
    a = _media(tmp_path, f"{FILM}.iT.WEB-DL.DDP5.1.Atmos.DV.HDR.H.265-GRPONE.mkv")
    b = _media(tmp_path, f"{FILM}.iT.WEB-DL.DV.HDR10+[Group Two].mp4")
    c = _media(tmp_path, f"{FILM}.WEB.h265-GRPTHREE.mkv")
    names = [pair_report_name(x, y, "accurate") for x, y in ((a, b), (a, c), (b, c))]
    visible_parts = [n.rsplit("_accurate_", 1)[0] for n in names]
    assert len(set(visible_parts)) == 3, visible_parts                   # they differ before the hash
    for n, tails in zip(visible_parts, (("GRPONE", "[Group Two]"), ("GRPONE", "GRPTHREE"), ("[Group Two]", "GRPTHREE"))):
        stems = n.split("_vs_")
        assert len(stems) == 2 and all(s.startswith("Some.Long.Film") for s in stems), n
        assert tails[0] in stems[0] and tails[1] in stems[1], n
    for n in names:
        assert len(n) < 90 and not any(ch in n for ch in '<>:"/\\|?*')
        assert cli._report_mode(Path(n), None) == "accurate"


@pytest.mark.parametrize("x,y", [
    ("Some.Long.Film.Title.Here.2026.1080p.WEB.h264-GROUP.mkv", "Some.Long.Film.Title.Here.2026.720p.WEB.h264-GROUP.mkv"),
    ("Some.Long.Film.Title.Here.2026.2160p.iT.WEB-DL.DDP5.1.Atmos.DV.HDR.H.265-GRPONE.mkv",
     "Some.Long.Film.Title.Here.2026.1080p.iT.WEB-DL.DDP5.1.Atmos.DV.HDR.H.265-GRPONE.mkv"),
])
def test_names_that_differ_only_in_the_middle_still_read_differently(tmp_path, x, y):
    """FIX2 round 1 (M1): same release group, different resolution: the part that differs is kept in the name."""
    a, b = _media(tmp_path, x), _media(tmp_path, y)
    name = pair_report_name(a, b, "accurate")
    stems = name.rsplit("_accurate_", 1)[0].split("_vs_")
    assert len(stems) == 2 and stems[0] != stems[1], name
    differs = {"1080p", "720p", "2160p"}
    assert all(any(d in st for d in differs) for st in stems), stems
    assert all(st.startswith("Some") and st.endswith("GROUP" if "GROUP" in x else "GRPONE") for st in stems), stems
    assert all(len(st) <= 30 for st in stems) and not any(ch in name for ch in '<>:"/\\|?*')
    assert name == pair_report_name(b, a, "accurate")                    # deterministic, either order
    assert cli._report_mode(Path(name), None) == "accurate"


def test_short_names_are_kept_whole(tmp_path):
    a, b = _media(tmp_path, "A film (2024).mkv"), _media(tmp_path, "B film.mkv")
    assert pair_report_name(a, b, "fast").startswith("A film (2024)_vs_B film_fast_")
