import re

from html_report_generator import HTMLReportGenerator


def _data(total_v1, total_v2):
    return {
        "video1": {"filename": "a.mkv", "total_score": total_v1, "video_quality_score": total_v1,
                   "metadata": {"video": {}}},
        "video2": {"filename": "b.mkv", "total_score": total_v2, "video_quality_score": total_v2,
                   "metadata": {"video": {}}},
        "comparison": {"winner": "tie"},
    }


def _script(html):
    start = html.index("<script data-report-script>\n")
    return html[start:]


def test_nan_scores_do_not_emit_invalid_javascript():
    html = HTMLReportGenerator()._create_html_template(_data(float("nan"), float("inf")))
    script = _script(html)
    # "nan"/"inf" are not JS literals: the ReferenceError aborts every chart.
    assert "nan," not in script and "[nan" not in script and "inf]" not in script and "inf," not in script
    # FIX2 (NEW-2): the bars drawn in the page never get a NaN or infinite length either.
    assert "width: nan" not in html.lower() and "width: inf" not in html.lower()


def test_none_scores_do_not_crash_the_report():
    html = HTMLReportGenerator()._create_html_template(_data(None, None))
    assert "4K Video Comparator report" in html
    # A missing score is shown as missing, never as a manufactured 0.
    assert "not measured" in html and "0.0/100" not in html
    # FIX2 (NEW-2): the chart is drawn in the page; a missing score has no bar and says so.
    chart = html[html.index('class="chart-section score-chart"'):]
    chart = chart[:chart.index("</section>")]
    assert "bar-fill" not in chart and chart.count("not measured") >= 2


def test_normal_scores_unchanged():
    html = HTMLReportGenerator()._create_html_template(_data(81.25, 77.5))
    assert "81.2/100" in html or "81.3/100" in html
    # FIX2 (NEW-2): the same numbers drawn as bars in the page (length on the 0 to 100 line).
    assert "width: 81.25%" in html and "width: 77.50%" in html
    assert ">81.2<" in html or ">81.3<" in html


# ---------------------------------------------------------------- N04: contrast in both themes (QA round 3)

def _hex(c):
    c = c.strip().lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def _lum(rgb):
    def ch(v):
        v /= 255.0
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    r, g, b = (ch(v) for v in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _ratio(a, b):
    la, lb = sorted((_lum(a), _lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def _over(rgba, base):
    r, g, b, a = rgba
    return tuple(round(a * c + (1 - a) * bc) for c, bc in zip((r, g, b), base))


def _vars(css, selector):
    block = re.search(re.escape(selector) + r"\s*\{(.*?)\}", css, re.S).group(1)
    return dict(re.findall(r"(--[\w-]+)\s*:\s*([^;]+);", block))


def _themes(html):
    css = re.search(r"(?is)<style>(.*?)</style>", html).group(1)
    light = _vars(css, ":root")
    dark = dict(light, **_vars(css, '[data-theme="dark"]'))
    return {"light": light, "dark": dark}


def _rendered():
    data = _data(50, 50)
    data["comparison"] = {
        "winner": "video1", "decision_stage": "hard_rules", "hard_rule_applied": "DYNAMIC_RANGE: DOLBY_VISION > SDR",
        "decision_reasons": ["DYNAMIC_RANGE"], "video1_wins": 1, "video2_wins": 1, "ties": 1,
        "confidence_score": 40.0, "hdr_warnings": ["CRITICAL x", "PARTIAL y", "note z"],
        "tradeoffs": ["a", "💡 b"], "confidence_notes": ["n"], "alignment_confidence": 0.9,
        "axis_results": [
            {"name": "noise_handling", "display_name": "Noise", "score_v1": 60, "score_v2": 50, "winner": "video1",
             "confidence": 0.8, "active": True},
            {"name": "motion_integrity", "display_name": "Motion", "score_v1": 50, "score_v2": 60, "winner": "video2",
             "confidence": 0.5, "active": True},
            {"name": "texture_preservation", "display_name": "Texture", "score_v1": 50, "score_v2": 50,
             "winner": "tie", "confidence": 0.1, "active": True},
        ],
        "category_winners": {"piqe": {"winner": "video1", "video1_value": 30.0, "video2_value": 40.0,
                                      "margin_percent": 25.0, "higher_is_better": False, "counted_in_score": True}},
        "scene_analysis": [{"scene_type": "dark", "axis_winners": {"noise_handling": "video1"}, "frame_count": 3}],
    }
    return HTMLReportGenerator()._create_html_template(data)


def test_report_text_meets_contrast_in_both_themes():
    html = _rendered()
    themes = _themes(html)
    body = re.sub(r"(?is)<script\b.*?</script>", "", html)

    # Every text colour is a theme variable (no light-only literals such as #666, #4CAF50 or #2196F3).
    text_colours = re.findall(r"(?<![-\w])color\s*:\s*([^;\"'}]+)", body)
    literal = [c.strip() for c in text_colours if not c.strip().startswith("var(--") and c.strip() != "white"]
    assert not literal, literal
    tokens = sorted({re.search(r"var\((--[\w-]+)\)", c).group(1) for c in text_colours if "var(" in c})
    assert "#e8f5e9" not in body.split("</style>", 1)[1]

    # Backgrounds text can sit on: the page surfaces, and every tint composited over both page surfaces.
    inline = body.split("</style>", 1)[1]
    backgrounds_css = " ".join(re.findall(r"background(?:-color)?\s*:\s*([^;\"]+)", inline))
    tints = [tuple(float(x) for x in m) for m in
             re.findall(r"rgba\(\s*(\d+),\s*(\d+),\s*(\d+),\s*([\d.]+)\s*\)", backgrounds_css)]
    assert tints, "the rendered report has tinted rows and sections"
    for name, v in themes.items():
        surfaces = [_hex(v[k]) for k in ("--bg-primary", "--bg-secondary", "--winner-bg")]
        backgrounds = surfaces + [_over(t, s) for t in tints for s in surfaces[:2]]
        for token in tokens:
            fg = _hex(v[token])
            worst = min(_ratio(fg, bg) for bg in backgrounds)
            assert worst >= 4.5, (name, token, v[token], round(worst, 2))

        # Controls with white text, and chart marks (3:1 for graphics).
        assert _ratio((255, 255, 255), _hex(v["--button-bg"])) >= 4.5, name
        for stop in ("--badge-from", "--badge-to"):
            assert _ratio((255, 255, 255), _hex(v[stop])) >= 4.5, (name, stop)
        for mark in ("--chart-v1", "--chart-v2", "--focus"):
            assert _ratio(_hex(v[mark]), _hex(v["--bg-primary"])) >= 3.0, (name, mark)

    # The white text only appears on those two controls.
    assert len(re.findall(r"(?<![-\w])color\s*:\s*white", body)) == 2


def test_theme_toggle_re_themes_the_charts():
    html = _rendered()
    script = _script(html)
    toggle = script[script.index("function toggleTheme"):]
    # FIX2 (NEW-2): the charts are coloured by the theme variables, so setting data-theme re-themes them (no script).
    assert "setAttribute('data-theme', next)" in toggle
    assert "var(--chart-v1)" in html and "var(--chart-v2)" in html
    # The toggle is bound by the script, not by an inline handler.
    assert "addEventListener('click', toggleTheme)" in script and "onclick" not in html
