"""QA round 3 (2026-12-16), E2: the text report, the log text and the report regenerator repeat the result.

Inputs are the archived Full reports (``fixtures/qa3_full_pairs.json``, old shape) and the same pairs through the
real ``compare()`` tail and export (new shape, see ``test_qa3_html_report_truth.new_shape``).
"""
import copy
import json
import logging
import re
from types import SimpleNamespace

import pytest

import qa3_pipeline_harness as h
from test_qa3_html_report_truth import new_shape


@pytest.fixture(scope="module")
def pairs():
    return h.load_pairs()


def write_text(results, tmp_path):
    import video_comparator as vc
    comp = vc.MovieVideoComparator.__new__(vc.MovieVideoComparator)
    comp.results = copy.deepcopy(results)
    comp.config = SimpleNamespace(output_text=str(tmp_path / "report.txt"))
    comp.logger = logging.getLogger("qa3.text")
    comp.generate_text_report()
    return (tmp_path / "report.txt").read_text(encoding="utf-8")


def shape(pairs, pair, kind, monkeypatch):
    return copy.deepcopy(pairs[pair]) if kind == "old" else new_shape(pairs, pair, monkeypatch)


@pytest.mark.parametrize("kind", ["old", "new"])
def test_tie_break_text_says_tie_and_names_the_mkv_rule(pairs, kind, monkeypatch, tmp_path):
    text = write_text(shape(pairs, "BYNDR-vs-BTM", kind, monkeypatch), tmp_path)
    assert text.startswith("=" * 70 + "\n4K VIDEO COMPARATOR REPORT\n")
    assert "RESULT: TIE" in text and "pictures measure the same" in text
    assert "CONTAINER: MKV > MP4" in text and "not by picture quality" in text
    assert not re.search(r"(?m)^WINNER: Video 1", text)
    assert "Confidence: low" not in text and "not a 50/50 guess" in text
    assert not re.search(r"/100(?!\d)", text) and "Picture average for this pair" in text


@pytest.mark.parametrize("kind", ["old", "new"])
def test_rule_winner_text_names_the_rule_and_the_lost_axes(pairs, kind, monkeypatch, tmp_path):
    text = write_text(shape(pairs, "BTM-vs-ETHEL", kind, monkeypatch), tmp_path)
    assert "RECOMMENDED: Video 1 (V1.mp4), picked by the rule DYNAMIC_RANGE: DOLBY_VISION > SDR" in text
    assert "0 won, 2 lost, 6 even" in text and "8 axes compared" in text
    # FIX2 (NEW-1): the percentage is labelled as the confidence of the other file's lead in picture checks won.
    assert "rule decided" in text and "Confidence of the other file's lead in picture checks won: 28%" in text
    assert "28% confidence" not in text and not re.search(r"(?<![\d.])0% confidence", text)
    assert "Dolby Vision or HDR" in text


@pytest.mark.parametrize("kind,avg", [("old", ("42.58", "42.45")), ("new", ("41.65", "41.51"))])
def test_picture_average_is_labelled_for_this_pair(pairs, kind, avg, monkeypatch, tmp_path):
    text = write_text(shape(pairs, "BTM-vs-ETHEL", kind, monkeypatch), tmp_path)
    lines = [l for l in text.splitlines() if l.startswith("Picture average for this pair")]
    assert len(lines) == 2 and avg[0] in lines[0] and avg[1] in lines[1]
    assert "Quality Score" not in text


@pytest.mark.parametrize("kind", ["old", "new"])
def test_metric_table_uses_margin_percent_and_marks_not_applicable(pairs, kind, monkeypatch, tmp_path):
    text = write_text(shape(pairs, "BTM-vs-ETHEL", kind, monkeypatch), tmp_path)
    row = lambda label: next(l for l in text.splitlines() if l.startswith(label))
    assert "+4.5%" in row("PIQE") and "Video 2" in row("PIQE")
    assert "not applicable" in row("HDR Implementation") and "Video 1" not in row("HDR Implementation")
    assert row("Frame Blending").count("0.000") == 2


def test_text_report_still_writes_a_fast_report(tmp_path):
    fast = {"video1": {"filename": "a.mkv", "total_score": 50.0, "metadata": {"video": {}}},
            "video2": {"filename": "b.mkv", "total_score": 25.0, "metadata": {"video": {}}},
            "comparison": {"winner": "video1", "confidence": "medium", "video1_wins": 6, "video2_wins": 3, "ties": 3,
                           "category_winners": {"sharpness": {"winner": "video1", "video1_value": 120.0,
                                                              "video2_value": 100.0, "margin_percent": 20.0}}}}
    text = write_text(fast, tmp_path)
    assert "WINNER: Video 1 (a.mkv)" in text and "+20.0%" in text


# ---------------------------------------------------------------- log / summary text (A03)

def test_guarantee_text_no_longer_claims_the_axis_majority_always_wins():
    from axis_scoring import TOOL_GUARANTEE
    assert "WHO WINS MORE AXES" not in TOOL_GUARANTEE.upper()
    assert "rule" in TOOL_GUARANTEE.lower()
    widths = {len(line) for line in TOOL_GUARANTEE.strip("\n").splitlines()}
    assert len(widths) == 1, widths


def test_log_explanation_marks_the_inactive_axis_not_compared(pairs, monkeypatch):
    results = new_shape(pairs, "BTM-vs-ETHEL", monkeypatch)
    log = results["comparison"]["detailed_explanation"]
    assert "WHO WINS MORE AXES" not in log.upper()
    axes_part = log[log.index("DEGRADATION AXIS RESULTS"):]
    blocks = [b for b in axes_part.split("\n\n") if "Not compared:" in b]
    assert len(blocks) == 1
    assert "hdr" in blocks[0].lower() and "SDR" in blocks[0] and "TIE" not in blocks[0] and "Score:" not in blocks[0]


# ---------------------------------------------------------------- report regenerator (second text writer)

def test_regenerator_uses_the_same_verdict_and_keeps_saved_averages(pairs, tmp_path, monkeypatch):
    import report_regenerator as rr
    data = copy.deepcopy(pairs["BYNDR-vs-BTM"])
    path = tmp_path / "comparison_report.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    def _no_thumbnails(self, d, output_path, **_k):
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(self._create_html_template(d))
    monkeypatch.setattr(rr.HTMLReportGenerator, "generate_report", _no_thumbnails)
    rr.regenerate_reports(path, tmp_path)
    text = (tmp_path / "comparison_report.txt").read_text(encoding="utf-8")
    assert "4K VIDEO COMPARATOR REPORT" in text and "RESULT: TIE" in text and "CONTAINER: MKV > MP4" in text
    saved = json.loads(path.read_text(encoding="utf-8"))["comparison"]
    assert saved["axis_avg_score_v1"] == data["comparison"]["axis_avg_score_v1"]
