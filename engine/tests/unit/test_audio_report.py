"""The pair reports carry a per-track audio comparison (JSON, text, HTML, console/GUI lines)."""

import io
import json

import audio_analyzer as aa
import remux_planner as rp
from html_report_generator import HTMLReportGenerator
from video_comparator import MovieVideoComparator as VideoComparator

A = r"C:\x\a.mkv"
B = r"C:\x\b.mp4"


def _track(path, idx, atmos, bitrate, cutoff=None):
    t = aa.AudioTrackAnalysis(file_path=path, stream_index=idx, codec="eac3", language="eng", channels=6,
                              bitrate_kbps=bitrate, atmos=atmos, spectral_cutoff=cutoff, loudness_i=-23.4,
                              loudness_range=9.5, true_peak=-2.0)
    aa._derive_flags(t)
    return t


def _comparison(monkeypatch):
    tracks = {A: [_track(A, 1, True, 768)], B: [_track(B, 1, True, 768), _track(B, 2, False, 960, cutoff=18500.0)]}
    monkeypatch.setattr(aa, "analyze_file_audio", lambda p, total_duration=None, languages=None: tracks[p])
    return aa.compare_audio([A, B], preferred_languages=["eng"], prefer_file=A)


def test_summary_lists_every_track_with_scores_and_the_chosen_one(monkeypatch):
    s = aa.summarize_audio_comparison(_comparison(monkeypatch), [A, B], labels=["one.mkv", "two.mp4"], preferred_languages=["eng"])
    assert [f["label"] for f in s["files"]] == ["one.mkv", "two.mp4"]
    assert [len(f["tracks"]) for f in s["files"]] == [1, 2]
    assert s["verdict"] == "tie"                              # Atmos 65 vs plain 60 inside the same file / Atmos beds equal
    atmos_a, atmos_b, plain_b = s["files"][0]["tracks"][0], *s["files"][1]["tracks"]
    assert atmos_a["score"] == atmos_b["score"] > plain_b["score"]
    assert atmos_a["selected"] and not plain_b["selected"]
    assert s["selected"]["eng"]["label"] == "one.mkv"         # stays with the video winner's file
    assert any("Atmos" in c for c in s["caveats"])
    json.dumps(s)                                             # must be JSON-serialisable


def test_lines_are_readable_and_empty_without_data(monkeypatch):
    assert aa.audio_comparison_lines(None) == [] and aa.audio_comparison_lines({}) == []
    s = aa.summarize_audio_comparison(_comparison(monkeypatch), [A, B], labels=["one.mkv", "two.mp4"], preferred_languages=["eng"])
    text = "\n".join(aa.audio_comparison_lines(s))
    assert "Audio verdict: TIE" in text and "one.mkv:" in text and "two.mp4:" in text
    assert "Dolby Atmos" in text and "best of its language" in text and "loudness -23.4 LUFS" in text
    assert "Track to use for [eng]" in text


def test_lossless_is_not_listed_as_a_defect(monkeypatch):
    lossless = _track(A, 1, True, 0)
    lossless.codec = "truehd"
    monkeypatch.setattr(aa, "analyze_file_audio", lambda p, total_duration=None, languages=None: [lossless])
    cmp_ = aa.compare_audio([A], preferred_languages=["eng"])
    s = aa.summarize_audio_comparison(cmp_, [A], labels=["one.mkv"])
    assert s["files"][0]["tracks"][0]["lossless"] is True
    assert s["files"][0]["tracks"][0]["defects"] == []
    assert "defects: none found" in "\n".join(aa.audio_comparison_lines(s))


def test_a_clearly_better_file_is_named_in_the_verdict(monkeypatch):
    tracks = {A: [_track(A, 1, False, 192, cutoff=14000.0)], B: [_track(B, 1, True, 768)]}
    monkeypatch.setattr(aa, "analyze_file_audio", lambda p, total_duration=None, languages=None: tracks[p])
    cmp_ = aa.compare_audio([A, B], preferred_languages=["eng"], prefer_file=A)
    s = aa.summarize_audio_comparison(cmp_, [A, B], labels=["one.mkv", "two.mp4"])
    assert s["verdict"] == "file2" and s["verdict_label"] == "two.mp4"
    assert "better audio in two.mp4" in aa.audio_comparison_lines(s)[0]


def test_the_remux_plan_carries_the_audio_comparison(monkeypatch):
    monkeypatch.setattr(rp, "probe_file", lambda p: {"path": p, "duration": 100.0, "start_time": 0.0, "size": 1,
                                                       "video": [], "audio": [], "subtitle": [], "attachments": []})
    monkeypatch.setattr(aa, "analyze_file_audio", lambda p, total_duration=None, languages=None: [_track(p, 1, True, 768)])
    monkeypatch.setattr(rp, "build_remux_plan", lambda **kw: rp.RemuxPlan(needed=False, skip_reason="same file"))
    plan = rp.plan_best_of_breed([A, B], 0, preferred_languages=["eng"], labels=["one.mkv", "two.mp4"])
    assert plan.audio_comparison["files"][1]["label"] == "two.mp4"
    assert "audio_comparison" in plan.to_dict()


def test_text_and_html_reports_show_the_audio_section(monkeypatch):
    s = aa.summarize_audio_comparison(_comparison(monkeypatch), [A, B], labels=["one.mkv", "two.mp4"], preferred_languages=["eng"])
    buf = io.StringIO()
    VideoComparator._write_audio_section(buf, s)
    assert buf.getvalue().startswith("AUDIO COMPARISON") and "one.mkv:" in buf.getvalue()
    empty = io.StringIO()
    VideoComparator._write_audio_section(empty, None)
    assert empty.getvalue() == ""
    html = HTMLReportGenerator()._create_audio_section(s)
    assert "Audio comparison" in html and "one.mkv:" in html and "Dolby Atmos" in html
    assert HTMLReportGenerator()._create_audio_section(None) == ""
