"""QA round 3 (2026-12-16), E2: the HTML report repeats the result, it never invents or recounts.

Inputs:
- OLD shape: the archived Full reports in ``fixtures/qa3_full_pairs.json`` exactly as saved (no ``active`` flag,
  no ``score_calculation``, no ``confidence_basis``). Old saved reports must keep rendering truthfully.
- NEW shape: the same archived axis scores run through the real ``compare()`` tail and the real JSON export
  (E1 harness). The harness fixes the frame stages, so the archived measured metrics and stream values are put
  back in, with the four HDR implementation metrics marked the way the engine now marks them for HDR versus SDR.

Expected numbers are recomputed here from the raw archived values (no production scoring code).
"""
import copy
import math
import re
from html import unescape

import pytest

import qa3_pipeline_harness as h
from html_report_generator import HTMLReportGenerator

MIXED = ("BTM-vs-ETHEL", "BYNDR-vs-ETHEL")
HDR_IMPL = ("hdr_implementation", "hdr_shadow_score", "hdr_midtone_score", "hdr_highlight_score")
WEIGHTS = {"information_preservation": 0.30, "noise_handling": 0.25, "motion_integrity": 0.20,
           "texture_preservation": 0.18, "hdr_fidelity": 0.15, "compression_damage": 0.10}


class _MP:
    def setattr(self, obj, name, value):
        setattr(obj, name, value)


@pytest.fixture(scope="module")
def pairs():
    return h.load_pairs()


def old_shape(pairs, pair):
    return copy.deepcopy(pairs[pair])


def new_shape(pairs, pair, monkeypatch):
    """The archived pair through the real compare() tail and export (frame stages fixed by the harness)."""
    p = pairs[pair]
    c = p["comparison"]
    mixed = c["hdr_analysis_mode"] == "sdr_vs_hdr"
    axes = h.axes_from_fixture(c["axis_results"], hdr_inactive=mixed)
    axis = h.axis_result(axes, c["confidence_score"])
    m1 = h.meta(p["video1"]["filename"], hdr=p["video1"]["metadata"]["video"]["hdr_format_commercial"])
    m2 = h.meta(p["video2"]["filename"], hdr=p["video2"]["metadata"]["video"]["hdr_format_commercial"])
    comp = h.comparator(m1, m2, axis, hdr_assessment=h.genuine_hdr_assessment(1) if mixed else None)
    results = h.export_through_video_comparator(monkeypatch, comp, None)
    # Put back what the harness does not measure: the scorer's axis names, the archived metric table and
    # the stream values.
    archived = {a["name"]: a for a in c["axis_results"]}
    for row in results["comparison"]["axis_results"]:
        row.update({k: archived[row["name"]][k] for k in ("display_name", "description")})
    cats = copy.deepcopy(c["category_winners"])
    if mixed:
        for name in HDR_IMPL:
            cats[name].update(winner="not_applicable", margin_percent=0.0, counted_in_score=False,
                              exclusion_reason="one file is SDR: no HDR implementation to grade")
    results["comparison"]["category_winners"] = cats
    for side in ("video1", "video2"):
        results[side]["metadata"]["video"].update(
            {k: p[side]["metadata"]["video"][k] for k in ("fps", "duration", "codec", "bitrate")})
    return results


def render(data):
    return HTMLReportGenerator()._create_html_template(copy.deepcopy(data))


def visible(fragment):
    fragment = re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", fragment)
    text = re.sub(r"(?s)<[^>]+>", " ", fragment)
    return re.sub(r"\s+", " ", unescape(text)).strip()


def section(html, cls):
    m = re.search(r'(?is)<section class="%s"[^>]*>(.*?)</section>' % re.escape(cls), html)
    assert m, f"section {cls!r} missing"
    return m.group(1)


def rows(fragment):
    return [visible(r) for r in re.findall(r"(?is)<tr\b[^>]*>(.*?)</tr>", fragment)]


def row_for(fragment, label):
    found = [r for r in rows(fragment) if r.lower().startswith(label.lower())]
    assert found, f"no row starting with {label!r}"
    return found[0]


def independent(rows_, inactive=("hdr_fidelity",)):
    active = [r for r in rows_ if r["name"] not in inactive]
    mean = tuple(math.fsum(r[k] for r in active) / len(active) for k in ("score_v1", "score_v2"))
    num1 = num2 = den = 0.0
    for r in active:
        w = WEIGHTS.get(r["name"], 0.0) * (0.5 if r["name"] == "hdr_fidelity" else 1.0)
        num1 += r["score_v1"] * w
        num2 += r["score_v2"] * w
        den += w
    return {"mean": mean, "weighted": (num1 / den, num2 / den), "den": den, "active": len(active)}


# ---------------------------------------------------------------- N01: no invented formula, the real calculation

def test_old_axis_report_has_no_metadata_perceptual_penalty_formula(pairs):
    data = old_shape(pairs, "BTM-vs-ETHEL")
    html = render(data)
    text = visible(html)
    for invented in ("max 45pts", "Metadata + Perceptual", "Metadata Score", "Penalty Deduction", "0.0/45",
                     "0.0/55", "FINAL SCORE"):
        assert invented not in text, invented
    calc = visible(section(html, "score-calculation"))
    # The older report stored the plain average of all 9 axis rows: say exactly that, invent nothing.
    assert "older" in calc and "9 axis scores" in calc
    assert "42.58" in calc and "42.45" in calc
    # The weighted decision scores are named as such.
    assert "Weighted decision score" in calc and "56.39" in calc and "55.78" in calc


@pytest.mark.parametrize("pair", MIXED)
def test_new_axis_report_shows_the_real_active_axis_calculation(pairs, pair, monkeypatch):
    data = new_shape(pairs, pair, monkeypatch)
    calc_expected = independent(pairs[pair]["comparison"]["axis_results"])
    html = render(data)
    calc = visible(section(html, "score-calculation"))
    m1, m2 = calc_expected["mean"]
    w1, w2 = calc_expected["weighted"]
    for number in (f"{m1:.2f}", f"{m2:.2f}", f"{w1:.2f}", f"{w2:.2f}", f"{calc_expected['den']:.2f}"):
        assert number in calc, number
    assert "8 compared axes" in calc
    assert "HDR/Tonemap Fidelity" in calc and "not compared" in calc.lower()
    # Each weighted contribution is printed: information preservation weighs 0.30.
    info = next(r for r in pairs[pair]["comparison"]["axis_results"] if r["name"] == "information_preservation")
    assert f"{info['score_v1'] * 0.30:.3f}" in calc
    # The executive summary shows the same active-only average, labelled for this pair, without "/100".
    summary = visible(section(html, "summary"))
    assert f"{m1:.2f}" in summary and f"{m2:.2f}" in summary
    assert "Picture average for this pair" in summary and "/100" not in summary


def test_legacy_report_with_score_breakdown_still_renders():
    legacy = {
        "video1": {"filename": "a.mkv", "total_score": 71.0, "video_quality_score": 71.0,
                   "score_breakdown": {"metadata_score": 30.0, "perceptual_score": 44.0, "penalty_score": 3.0,
                                       "penalties": {"banding_penalty": 3.0}},
                   "metadata": {"video": {"fps": 24.0, "duration": 600.0}}},
        "video2": {"filename": "b.mkv", "total_score": 60.0, "video_quality_score": 60.0,
                   "score_breakdown": {"metadata_score": 25.0, "perceptual_score": 35.0, "penalty_score": 0.0,
                                       "penalties": {}},
                   "metadata": {"video": {"fps": 24.0, "duration": 600.0}}},
        "comparison": {"winner": "video1"},
    }
    html = render(legacy)
    breakdown = visible(section(html, "score-breakdown"))
    assert "30.0/45" in breakdown and "44.0/55" in breakdown and "Banding: -3.0" in breakdown


# ---------------------------------------------------------------- N02: measured values, never defaults

def test_detailed_metrics_repeat_the_measured_values(pairs):
    html = render(old_shape(pairs, "BTM-vs-ETHEL"))
    metrics = section(html, "category-breakdown")
    assert "41.00" in row_for(metrics, "PIQE") and "39.24" in row_for(metrics, "PIQE")
    assert "3.536" in row_for(metrics, "BRISQUE") and "4.087" in row_for(metrics, "BRISQUE")
    assert "1.075" in row_for(metrics, "Blocking") and "1.161" in row_for(metrics, "Blocking")
    assert "45.07" in row_for(metrics, "Banding") and "40.84" in row_for(metrics, "Banding")
    assert "lower is better" in row_for(metrics, "PIQE")
    # A real zero stays a zero.
    assert row_for(metrics, "Frame Blending").count("0.000") == 2
    text = visible(html)
    # Template defaults that used to stand in for measurements.
    for default in ("50.0/100", "Rating Unknown", "Implementation Score", "Integrity Score", "Grain Score",
                    "Perceptual Quality Score"):
        assert default not in text, default
    # One measured-metrics table, not a second "Detailed Metrics" copy of default values.
    assert "Detailed Metrics" not in text


def test_missing_metric_value_shows_not_measured_and_wins_nothing(pairs):
    data = old_shape(pairs, "BTM-vs-ETHEL")
    data["comparison"]["category_winners"]["brisque"]["video2_value"] = None
    data["comparison"]["category_winners"]["neural_iqa"]["video1_value"] = float("nan")
    metrics = section(render(data), "category-breakdown")
    for label in ("BRISQUE", "Neural IQA"):
        row = row_for(metrics, label)
        assert "not measured" in row
        assert "Video 1" not in row and "Video 2" not in row and "%" not in row


@pytest.mark.parametrize("shape", ["old", "new"])
def test_sdr_side_hdr_metric_is_not_applicable_and_wins_nothing(pairs, shape, monkeypatch):
    data = old_shape(pairs, "BTM-vs-ETHEL") if shape == "old" else new_shape(pairs, "BTM-vs-ETHEL", monkeypatch)
    metrics = section(render(data), "category-breakdown")
    for name, measured in (("HDR Implementation", "75.94"), ("HDR Midtone", "88.08")):
        row = row_for(metrics, name)
        assert "not applicable" in row.lower()
        assert measured in row          # the HDR file's own measurement is still shown
        assert "50.00" not in row       # the SDR side's manufactured 50 is not shown as a measurement
        assert "Video 1" not in row and "+" not in row


def test_category_difference_uses_margin_percent(pairs):
    metrics = section(render(old_shape(pairs, "BTM-vs-ETHEL")), "category-breakdown")
    assert "+4.5%" in row_for(metrics, "PIQE")
    assert "+15.6%" in row_for(metrics, "BRISQUE")


# ---------------------------------------------------------------- A03: counts from the data, rule explained apart

@pytest.mark.parametrize("shape", ["old", "new"])
@pytest.mark.parametrize("pair", MIXED)
def test_axis_counts_match_the_result_and_hdr_row_is_not_compared(pairs, pair, shape, monkeypatch):
    data = old_shape(pairs, pair) if shape == "old" else new_shape(pairs, pair, monkeypatch)
    if shape == "old":
        assert all("active" not in a for a in data["comparison"]["axis_results"])
    html = render(data)
    axes = visible(section(html, "axis-breakdown"))
    assert "V1 Wins 0" in axes and "V2 Wins 2" in axes and "Ties 6" in axes and "Not compared 1" in axes
    hdr_row = row_for(section(html, "axis-breakdown"), "HDR/Tonemap Fidelity")
    assert "Not compared" in hdr_row and "50.0" not in hdr_row and "Tie" not in hdr_row
    assert "who wins more axes" not in html.lower()


def test_axis_counts_are_read_not_recounted(pairs):
    data = old_shape(pairs, "BTM-vs-ETHEL")
    # A saved result is the source of truth: the report repeats its counts even if a row says otherwise.
    data["comparison"].update(video1_wins=1, video2_wins=1, ties=6)
    axes = visible(section(render(data), "axis-breakdown"))
    assert "V1 Wins 1" in axes and "V2 Wins 1" in axes and "Ties 6" in axes


@pytest.mark.parametrize("shape", ["old", "new"])
def test_rule_decision_is_explained_separately_from_the_measured_axes(pairs, shape, monkeypatch):
    data = old_shape(pairs, "BTM-vs-ETHEL") if shape == "old" else new_shape(pairs, "BTM-vs-ETHEL", monkeypatch)
    html = render(data)
    decision = visible(section(html, "decision-explanation-section"))
    assert "DYNAMIC_RANGE: DOLBY_VISION > SDR" in decision
    assert "Dolby Vision or HDR" in decision and "SDR" in decision
    summary = visible(section(html, "summary"))
    assert "0 won, 2 lost, 6 even" in summary
    assert "V1.mp4" in summary and "picked by the rule DYNAMIC_RANGE: DOLBY_VISION > SDR" in summary


# ---------------------------------------------------------------- confidence wording (E1 ruling)

@pytest.mark.parametrize("shape,lean", [("old", "28%"), ("new", "28%")])
def test_rule_pick_confidence_is_worded_as_rule_decided_with_measured_lean(pairs, shape, lean, monkeypatch):
    data = old_shape(pairs, "BTM-vs-ETHEL") if shape == "old" else new_shape(pairs, "BTM-vs-ETHEL", monkeypatch)
    summary = visible(section(render(data), "summary"))
    # FIX2 (NEW-1): the percentage is labelled as the confidence of the other file's lead in picture checks won.
    assert "rule decided" in summary and f"Confidence of the other file's lead in picture checks won: {lean}" in summary
    assert not re.search(r"(?<![\d.])0% confidence", summary)
    assert "28% confidence" not in summary


@pytest.mark.parametrize("shape", ["old", "new"])
def test_tie_break_pair_says_same_picture_and_names_the_rule(pairs, shape, monkeypatch):
    data = old_shape(pairs, "BYNDR-vs-BTM") if shape == "old" else new_shape(pairs, "BYNDR-vs-BTM", monkeypatch)
    html = render(data)
    summary = visible(section(html, "summary"))
    assert "RESULT: TIE" in summary and "pictures measure the same" in summary
    assert "CONTAINER: MKV > MP4" in summary and "not by picture quality" in summary
    assert "not a 50/50 guess" in summary
    assert "WINNER" not in summary
    assert not re.search(r"(?<![\d.])0% confidence", visible(html))


# ---------------------------------------------------------------- N09: frame rate, duration, versions

def test_technical_details_show_frame_rate_and_readable_duration(pairs):
    html = render(old_shape(pairs, "BTM-vs-ETHEL"))
    tech = section(html, "technical-section")
    fps_row = row_for(tech, "Frame rate")
    assert fps_row.count("23.976 fps") == 2 and "24000/1001" in fps_row
    duration_row = row_for(tech, "Duration")
    assert duration_row.count("2 h 25 min") == 2
    assert "8700.650000000001" not in html and "N/A" not in visible(tech)
    footer = visible(re.search(r"(?is)<footer>(.*?)</footer>", html).group(1))
    assert "v2.0" not in html and "4K Video Comparator" in footer
    import videosuite
    assert videosuite.__version__ in footer


def test_unknown_frame_rate_and_duration_say_unknown(pairs):
    data = old_shape(pairs, "BTM-vs-ETHEL")
    data["video1"]["metadata"]["video"].update(fps=0, duration=None)
    del data["video2"]["metadata"]["video"]["fps"]
    tech = section(render(data), "technical-section")
    assert row_for(tech, "Frame rate").count("unknown") == 2
    assert "unknown" in row_for(tech, "Duration")


# ---------------------------------------------------------------- N12, N16: name, escaping, script marking

def test_report_title_is_the_product_name(pairs):
    html = render(old_shape(pairs, "BTM-vs-ETHEL"))
    assert "<title>4K Video Comparator report</title>" in html
    assert "4K Video Comparator report" in visible(re.search(r"(?is)<h1>(.*?)</h1>", html).group(1))


def test_names_and_engine_text_are_escaped(pairs):
    data = old_shape(pairs, "BTM-vs-ETHEL")
    evil = 'Film <img src=x onerror=alert(1)> & "q".mkv'
    data["video1"]["filename"] = evil
    c = data["comparison"]
    c["hard_rule_applied"] = "RULE <b>x</b>"
    c["tradeoffs"] = ["<i>t</i>"]
    c["confidence_notes"] = ["<u>n</u>"]
    c["reasons"] = ["<s>r</s>"]
    c["decision_confidence_reason"] = "<em>why</em>"
    c["axis_results"][0]["description"] = "<marquee>d</marquee>"
    html = render(data)
    for raw in ("<img src=x", "<b>x</b>", "<i>t</i>", "<u>n</u>", "<s>r</s>", "<em>why</em>", "<marquee>"):
        assert raw not in html, raw
    assert "&lt;img src=x onerror=alert(1)&gt; &amp; &quot;q&quot;.mkv" in html


def test_scripts_are_marked_and_there_are_no_inline_handlers(pairs):
    html = render(old_shape(pairs, "BTM-vs-ETHEL"))
    tags = re.findall(r"(?i)<script\b[^>]*>", html)
    assert tags and all("data-report-script" in t for t in tags)
    without_scripts = re.sub(r"(?is)<script\b.*?</script>", "", html)
    assert not re.search(r"(?i)<[^>]+\son[a-z]+\s*=", without_scripts)
    assert 'class="theme-toggle"' in html
    assert '<html lang="en">' in html          # the Dashboard adds its theme attribute here


# ---------------------------------------------------------------- parse checks over every archived pair

@pytest.mark.parametrize("shape", ["old", "new"])
@pytest.mark.parametrize("pair", ["BYNDR-vs-BTM", "BYNDR-vs-ETHEL", "BTM-vs-ETHEL"])
def test_no_duplicated_sections_contradictory_winners_or_template_defaults(pairs, pair, shape, monkeypatch):
    data = old_shape(pairs, pair) if shape == "old" else new_shape(pairs, pair, monkeypatch)
    html = render(data)
    headings = [visible(x) for x in re.findall(r"(?is)<h2[^>]*>(.*?)</h2>", html)]
    assert len(headings) == len(set(headings)), headings
    text = visible(html)
    for default in ("0.0/100", "N/A N/A", "50.0/100", "Unknown 50.0", "v2.0", "/45"):
        assert default not in text, default
    summary = visible(section(html, "summary"))
    winner = data["comparison"]["winner"]
    other = {"video1": "video2", "video2": "video1"}[winner]
    names = {k: data[k]["filename"] for k in ("video1", "video2")}
    assert names[winner] in summary
    # The other file is never called the winner or the recommendation.
    for label in ("WINNER", "RECOMMENDED", "Recommended"):
        assert f"{label}: {names[other]}" not in summary
        assert f"{label}: Video {other[-1]}" not in summary
    axes = visible(section(html, "axis-breakdown"))
    c = data["comparison"]
    assert f"Ties {c['ties']}" in axes and f"V1 Wins {c['video1_wins']}" in axes
