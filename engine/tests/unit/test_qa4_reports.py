"""QA round 4: what the reports say. P2, P4, P5, P8, R1 (titles), R2 and N09 (words), GUI (audio), m-a."""
import copy
import json
import re
from types import SimpleNamespace

import pytest

import enhanced_comparator as ec
import html_report_generator as hr
import qa3_pipeline_harness as h
from axis_scoring import TOOL_GUARANTEE, DegradationAxes
from test_qa3_text_report import write_text

NUMBERS_720P_LEANS = dict(video1_score=47.82, video2_score=44.87, axis_avg_score_v1=43.14, axis_avg_score_v2=41.41)


def axis(name, v1, v2, winner, active=True):
    return dict(name=name, display_name=name.replace("_", " ").capitalize(), description="", score_v1=v1, score_v2=v2,
                winner=winner, margin=abs(v1 - v2), active=active, inactive_reason="")


def metric(v1, v2, winner, margin, higher=True, counted=True):
    return dict(winner=winner, video1_value=v1, video2_value=v2, margin_percent=margin, higher_is_better=higher,
                counted_in_score=counted, exclusion_reason="")


def results(winner="tie", basis="picture_uncertain", wins=(1, 0, 8), axes=None, metrics=None, **extra):
    c = dict(winner=winner, classification="tie" if winner == "tie" else "soft_preference", confidence="low",
             confidence_score=0.0 if winner == "tie" else 50.0, confidence_basis=basis, confidence_meaning="",
             picture_leader="tie" if winner == "tie" else winner, video1_wins=wins[0], video2_wins=wins[1], ties=wins[2],
             decision_stage="weighted_scoring", hard_rule_applied="", video1_score=49.5, video2_score=48.3,
             axis_avg_score_v1=44.5, axis_avg_score_v2=43.8, frames_compared=120, alignment_confidence=0.69,
             axis_results=axes if axes is not None else [axis("motion_integrity", 61.09, 49.23, "video1"),
                                                         axis("noise_handling", 62.1, 62.0, "tie")],
             category_winners=metrics if metrics is not None else {
                 "noise_level": metric(1.964, 2.768, "video1", 40.9, higher=False),
                 "sharpness": metric(20.0, 21.0, "video2", 5.0)})
    c.update(extra)
    video = lambda n: dict(filename=n, metadata=dict(video=dict(width=1920, height=1080, codec="AVC", bitrate=9_210_000,   # noqa: E731
                                                                fps=23.976, bit_depth=8)))
    return dict(video1=video("One.mkv"), video2=video("Two.mkv"), comparison=c)


def html(data, tmp_path):
    out = tmp_path / "r.html"
    hr.HTMLReportGenerator().generate_report(copy.deepcopy(data), str(out))
    return out.read_text(encoding="utf-8")


# ---- P8 ----

def test_uncertain_result_lists_leans_with_not_trusted_label(tmp_path):
    data = results()
    text, page = write_text(data, tmp_path), html(data, tmp_path)
    for where in (text, page):
        assert "Measured leans (not trusted enough to decide: " in where
        assert "could not be matched" in where.split("Measured leans", 1)[1][:200]
        assert "Motion integrity: Video 1 measured better (Video 1 61.09, Video 2 49.23; 24.1% apart)" in where


def test_leans_match_axis_results():
    data = results(basis="picture_balanced", wins=(1, 1, 7), axes=[axis("motion_integrity", 61.09, 49.23, "video1"),
                                                                   axis("detail_preservation", 10.0, 14.0, "video2"),
                                                                   axis("hdr_fidelity", 1.0, 2.0, "video2", active=False)])
    leans = hr.picture_leans(data["comparison"])
    assert leans["trusted"] is False
    assert [(a["axis"], a["leader"], a["v1"], a["v2"], a["margin_pct"]) for a in leans["axes"]] == [
        ("motion_integrity", "video1", 61.09, 49.23, 24.1), ("detail_preservation", "video2", 10.0, 14.0, 40.0)]
    assert [(m["metric"], m["leader"]) for m in leans["metrics"]] == [("noise_level", "video1"), ("sharpness", "video2")]


def test_a_metric_lean_shows_the_same_difference_as_the_metric_table(tmp_path):
    """The table's difference is capped; the lean must not print a second, larger number for the same metric."""
    data = results(metrics={"banding": metric(72.52, 13.10, "video2", 200.0, higher=False)})
    text = write_text(data, tmp_path)
    assert "+200.0%" in text and "200.0% apart" in text and "453.6" not in text


def test_measured_result_has_no_leans_block(tmp_path):
    data = results(winner="video1", basis="measured_picture", wins=(3, 1, 5))
    assert hr.picture_leans(data["comparison"]) is None
    assert "Measured leans" not in write_text(data, tmp_path)


def test_leans_are_exported_and_in_the_engine_summary(monkeypatch):
    comp = h.comparator(h.meta("a.mkv"), h.meta("b.mkv"), h.axis_result(h.counted_axes(1, 0), 40.0), alignment=0.69)
    r = comp.compare()
    assert "Measured leans (not trusted enough to decide: " in r.detailed_explanation
    c = h.export_through_video_comparator(monkeypatch, comp, None)["comparison"]
    assert c["confidence_basis"] == "picture_uncertain" and c["picture_leans"]["axes"][0]["leader"] == "video1"
    json.dumps(c["picture_leans"])


# ---- P2 ----

def rule_pick(**scores):
    return results(winner="video2", basis="measured_picture", wins=(2, 3, 4), decision_stage="hard_rules",
                   hard_rule_applied="CODEC: x264 > x265@553kbps (min 1300)", **scores)


def test_measured_pick_with_lower_scores_says_so(tmp_path):
    data = rule_pick(**NUMBERS_720P_LEANS)
    for where in (write_text(data, tmp_path), html(data, tmp_path)):
        assert "favour the other file" in where
        assert all(n in where for n in ("47.82", "44.87", "43.14", "41.41"))


def test_measured_pick_with_higher_scores_unchanged(tmp_path):
    higher = dict(video1_score=44.87, video2_score=47.82, axis_avg_score_v1=41.41, axis_avg_score_v2=43.14)
    assert "the other file" not in write_text(rule_pick(**higher), tmp_path)
    assert "favour the other file" in write_text(rule_pick(**NUMBERS_720P_LEANS), tmp_path)


def test_the_engine_meaning_names_the_scores_too():
    comp = ec.EnhancedVideoComparator.__new__(ec.EnhancedVideoComparator)
    _, basis, meaning, _, _ = comp._final_confidence(
        "video2", 50.0, 2, 3, 50.0, "hard_rules", False, rule_label="CODEC: x264 > x265@553kbps (min 1300)", ties=4,
        scores={"video1": 47.82, "video2": 44.87}, averages={"video1": 43.14, "video2": 41.41})
    assert basis == "measured_picture" and "favour the other file" in meaning and "47.82" in meaning


# ---- P4 ----

def test_equal_at_shown_precision_reads_even(tmp_path):
    data = results(metrics={"halo_score": metric(11.54, 11.5401, "video1", 0.0009, higher=False)})
    row = hr.metric_rows(data)[0]
    assert row["result"] == "tie"
    line = next(l for l in write_text(data, tmp_path).splitlines() if "11.54" in l)
    assert "Even" in line and "+0.0%" not in line and "Video 1" not in line


def test_real_difference_still_named():
    data = results(metrics={"halo_score": metric(11.54, 11.60, "video1", 0.52, higher=False),
                            "sharpness": metric(20.0, 20.0004, "video2", 0.002)})
    rows = {r["name"]: r["result"] for r in hr.metric_rows(data)}
    assert rows == {"halo_score": "video1", "sharpness": "tie"}


def test_axis_scores_unchanged_by_display_even(monkeypatch):
    comp = h.comparator(h.meta("a.mkv"), h.meta("b.mkv"), h.axis_result(h.counted_axes(2, 1), 60.0))
    m = ec.MetricScore(name="halo_score", display_name="Halo", video1_value=11.54, video2_value=11.5401, winner="video1",
                       margin_percent=0.0009, weight=1.0, higher_is_better=False, category="artifacts")
    comp._aggregate_metrics = lambda r: ([m], {})
    c = h.export_through_video_comparator(monkeypatch, comp, None)["comparison"]
    stored = c["category_winners"]["halo_score"]
    assert stored["display_even"] is True and stored["winner"] == "video1"          # the stored result is not rewritten
    assert [a["score_v1"] for a in c["axis_results"]][:3] == [62.0, 62.0, 50.0]


# ---- P5 ----

def test_even_axes_section_name(tmp_path):
    data = results(tradeoffs=["Noise handling: V1=62.1, V2=62.0"])
    text, page = write_text(data, tmp_path), html(data, tmp_path)
    assert "EVEN AXES (NO WINNER):" in text and "TRADE-OFF SUMMARY" not in text
    assert "Even axes (no winner)" in page and "Trade-off Summary" not in page


def test_information_preservation_label_says_from_file_labels():
    info = DegradationAxes.INFORMATION_PRESERVATION
    assert "from file labels" in info["display_name"]
    assert "not measured from the pictures" in info["description"]


def test_the_guarantee_box_is_true_about_the_label_axis():
    assert "Add points to picture scores for resolution" not in TOOL_GUARANTEE
    assert "Axes 1 to 8 measure the pictures" in TOOL_GUARANTEE and "From the file labels" in TOOL_GUARANTEE
    widths = {len(l) for l in TOOL_GUARANTEE.strip().splitlines()}
    assert len(widths) == 1


# ---- R1 (titles) ----

def test_report_titles_differ_for_same_names(tmp_path):
    data = results()
    data["video1"].update(filename="Movie.2026.1080p.mkv", folder="Blu-ray")
    data["video2"].update(filename="movie.2026.1080p.MKV", folder="WEB")
    text = write_text(data, tmp_path)
    assert "VIDEO 1: Movie.2026.1080p.mkv (in Blu-ray)" in text and "VIDEO 2: movie.2026.1080p.MKV (in WEB)" in text
    assert "(in Blu-ray)" in html(data, tmp_path)


def test_folder_is_exported_without_the_whole_path(monkeypatch):
    m1, m2 = h.meta("a.mkv"), h.meta("b.mkv")
    m1.path, m2.path = ec.Path(r"D:\Films\Blu-ray\a.mkv"), ec.Path(r"D:\Films\WEB\b.mkv")
    r = h.export_through_video_comparator(monkeypatch, h.comparator(m1, m2, h.axis_result(h.counted_axes(3, 1), 60.0)), None)
    assert (r["video1"]["folder"], r["video2"]["folder"]) == ("Blu-ray", "WEB")


# ---- R2 and N09 (words) ----

@pytest.mark.parametrize("rate,source,words", [
    (9_210_000, "container_minus_audio", "Bitrate: 9.21 Mbps (estimated: file total minus audio)"),
    (9_210_000, "ffprobe_stream_tag", "Bitrate: 9.21 Mbps (from the file's tag)"),
    (0, "unknown", "Bitrate: not recorded in the file")])
def test_text_report_names_bitrate_source(rate, source, words, tmp_path):
    data = results()
    data["video1"]["metadata"]["video"]["bitrate"] = rate
    data["video1"]["metadata"]["enhanced"] = dict(bitrate_source=source)
    assert words in write_text(data, tmp_path)
    assert words.split(": ", 1)[1].replace("'", "&#x27;") in html(data, tmp_path)


def test_a_variable_frame_rate_is_named(tmp_path):
    data = results()
    data["video1"]["metadata"]["video"].update(fps_mode="vfr", fps_min=12.048, fps_max=24.390)
    data["video2"]["metadata"]["video"].update(fps_mode="cfr", fps_min=None, fps_max=None)
    text = write_text(data, tmp_path)
    assert text.count("variable (12.05 to 24.39 fps; 23.976 average)") == 1
    assert "variable (12.05 to 24.39 fps; 23.976 average)" in html(data, tmp_path)


# ---- GUI ----

def test_audio_text_omits_unknown_channels():
    assert hr.audio_text("AAC", 0) == "AAC" and hr.audio_text("AAC", 2) == "AAC 2ch"
    assert hr.audio_text("", None, 0) == "Unknown" and hr.audio_text("AAC", 2, 192) == "AAC 2ch, 192 kbps"


def test_gui_audio_label_no_0ch():
    gui = pytest.importorskip("video_comparator_gui")
    assert gui._audio_label({"audio_codec": "AAC", "audio_channels": 0, "audio_bitrate_kbps": 0}) == "AAC"
    assert gui._audio_label(SimpleNamespace(audio_codec="AAC", audio_channels=6, audio_bitrate_kbps=384)) == "AAC 6ch, 384 kbps"


def test_engine_summary_has_no_0ch():
    comp = h.comparator(h.meta("a.mkv", audio=("AAC", 0, 0)), h.meta("b.mkv", audio=("", 0, 0)), h.axis_result(h.counted_axes(3, 1), 60.0))
    text = comp.compare().detailed_explanation
    assert not re.search(r"\b0ch\b", text) and "Audio: AAC" in text and "Audio: Unknown" in text


# ---- m-a (pinning: nothing changed in the code) ----

@pytest.mark.parametrize("counts", [(2, 1), (1, 0)])
def test_audio_never_picks_low_alignment_tie(counts, monkeypatch):
    comp = h.comparator(h.meta("a.mkv", audio=("AAC", 2, 128)), h.meta("b.mkv", audio=("TrueHD", 8, 3800)),
                        h.axis_result(h.counted_axes(*counts), 40.0), alignment=0.69)
    c = h.export_through_video_comparator(monkeypatch, comp, None)["comparison"]
    assert c["winner"] == "tie" and c["decision_stage"] != "audio_tie_break" and c["confidence_basis"] == "picture_uncertain"
    assert "could not be matched" in c["confidence_meaning"]


# ---- wording rule ----

def test_new_owner_text_has_no_long_dashes(tmp_path):
    texts = [write_text(results(), tmp_path), write_text(rule_pick(**NUMBERS_720P_LEANS), tmp_path), TOOL_GUARANTEE,
             hr.measured_at_record((1920, 804), reduced=True)["note"], *hr.BITRATE_SOURCE_WORDS.values()]
    assert not [t for t in texts if "\u2014" in t or "\u2013" in t]


# ---- TIE-WORDS (live check): a result without a pick names no decider, on any line ----

NAMES_A_DECIDER = re.compile(r"decided by|no rule named|a tie-break rule|recommendation (was made|follows)|key factors|"
                             r"preference (was )?applied|picks the file|how the recommendation was made|Decision Method|Rule Applied", re.I)
TIES = {
    "uncertain": (dict(basis="picture_uncertain", wins=(0, 1, 8), decision_reasons=["NOISE_HANDLING", "AXIS_SCORE"]),
                  "the frames could not be matched well enough to call a difference"),
    "same": (dict(basis="picture_same", wins=(0, 0, 9), decision_stage="tie_break", decision_reasons=["TIE_BREAK"]),
             "the pictures measure the same"),
    "same, equivalent files": (dict(basis="picture_same", wins=(0, 0, 9), decision_stage="equivalence_override", classification="equivalence"),
                               "the pictures measure the same"),
    "balanced": (dict(basis="picture_balanced", wins=(2, 2, 5), decision_stage="tie_break", decision_reasons=["TIE_BREAK"]),
                 "each file measured better on 2 axes; no overall picture lead"),
    "a rule was found but the match was too weak": (dict(basis="picture_uncertain", wins=(1, 0, 8), decision_stage="hard_rules",
                                                         decision_reasons=["DYNAMIC_RANGE"], hard_rule_applied="DYNAMIC_RANGE: DOLBY_VISION > SDR"),
                                                    "the frames could not be matched well enough to call a difference"),
}


@pytest.mark.parametrize("fields,why", TIES.values(), ids=TIES)
def test_a_tie_says_that_nothing_decided_it_and_why(fields, why, tmp_path):
    data = results(**fields)
    text = write_text(data, tmp_path)
    page = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", re.sub(r"(?s)<(style|script).*?</\1>", "", html(data, tmp_path))))
    assert "Neither file is recommended over the other." in text
    assert f"Nothing decided it: {why}." in text and f"Nothing decided it: {why}." in page
    assert f"Nothing decided between the files: {why}." in page and "Why neither file is recommended" in page
    for where in (text, page):
        assert NAMES_A_DECIDER.search(where) is None, NAMES_A_DECIDER.search(where)
        assert "DOLBY_VISION" not in where


@pytest.mark.parametrize("fields,decider", [
    (dict(winner="video1", basis="measured_picture", wins=(3, 1, 5)), "the weighted picture scores"),
    (dict(winner="video1", basis="picture_same", wins=(0, 0, 9), decision_stage="tie_break", decision_reasons=["TIE_BREAK", "CONTAINER"],
          hard_rule_applied="CONTAINER: MKV > MP4"), "the tie-break rule CONTAINER: MKV > MP4"),
], ids=["scores", "preference"])
def test_a_result_with_a_pick_still_names_its_decider(fields, decider, tmp_path):
    data = results(**fields)
    text, page = write_text(data, tmp_path), html(data, tmp_path).replace("&gt;", ">")
    assert f"Decided by: {decider}\n" in text and f"<strong>Decided by:</strong> {decider}\n" in page
    assert "How the recommendation was made</h2>" in page and "Key Factors:" in page
    assert "picks the file, and that adds no picture confidence." in page
    assert "Nothing decided" not in text + page


def test_the_dynamic_range_line_of_a_tie_names_no_decider(monkeypatch):
    def decision(wins, alignment):
        comp = h.comparator(h.meta("a.mkv", hdr="Dolby Vision"), h.meta("b.mkv"), h.axis_result(h.counted_axes(*wins), 40.0),
                            alignment=alignment, hdr_assessment=h.genuine_hdr_assessment(1))
        c = h.export_through_video_comparator(monkeypatch, comp, None)["comparison"]
        return c["winner"], c["hdr_assessment"]["decision"]
    winner, said = decision((1, 0), 0.60)
    assert winner == "tie"
    assert said.startswith("nothing decided it, because the frames could not be matched well enough to call a difference")
    winner, said = decision((3, 0), 0.95)
    assert winner == "video1" and said.startswith("decided by ")


def test_the_engine_summary_of_equal_files_names_no_rule(monkeypatch):
    comp = h.comparator(h.meta("a.mkv", hdr="Dolby Vision"), h.meta("b.mkv"), h.axis_result(h.counted_axes(3, 0), 60.0))
    said = comp.compare().detailed_explanation
    assert "Rule Applied: DYNAMIC_RANGE" in said                       # with a pick the rule stays named
    monkeypatch.setattr(comp, "_resolve_winner", lambda *a, **k: ("tie", 0.0))          # as for functionally equal files
    said = comp.compare().detailed_explanation
    assert "Decision Method" not in said and "Rule Applied" not in said


def test_the_classic_window_names_no_decider_for_a_tie():
    gui = pytest.importorskip("video_comparator_gui")
    owner = next(v for v in vars(gui).values() if isinstance(v, type) and "_decision_words" in vars(v))
    assert owner._decision_words(dict(winner="tie", decision_stage="tie_break")) == "none, nothing decided between the files"
    assert owner._decision_words(dict(winner="video1", decision_stage="tie_break", hard_rule_applied="CONTAINER: MKV > MP4")) == (
        "tie_break | Rule: CONTAINER: MKV > MP4")
    assert owner._decision_words(dict(winner="video2", decision_stage="weighted_scoring", hard_rule_applied="")) == "weighted_scoring"


# ---- LOW-MATCH-WORDS (live check): a pick that stands on a weak frame match says so in plain words ----

HINT = "The frames of the two files matched only partly, so treat this as a hint."


def _measured(monkeypatch, alignment, wins=(3, 0)):
    comp = h.comparator(h.meta("a.mkv"), h.meta("b.mkv"), h.axis_result(h.counted_axes(*wins), 40.0), alignment=alignment)
    return h.export_through_video_comparator(monkeypatch, comp, None)


def _without_stamp(text):
    return re.sub(r"(?m)^.*(engine tag|Generated|Page made by).*$", "", text)


@pytest.mark.parametrize("alignment", [0.56, 0.70])
def test_a_pick_on_a_weak_frame_match_carries_the_plain_warning(alignment, monkeypatch, tmp_path):
    data = _measured(monkeypatch, alignment)
    c = data["comparison"]
    assert c["winner"] == "video1" and c["match_warning"] == HINT
    text, page = write_text(data, tmp_path), html(data, tmp_path)
    assert text.count(HINT) == 1 and HINT in page
    assert text.index("Picture confidence:") < text.index(HINT) < text.index("Decided by:")


@pytest.mark.parametrize("alignment", [0.75, 0.92, 1.0])
def test_a_normal_match_keeps_its_words(alignment, monkeypatch, tmp_path):
    data = _measured(monkeypatch, alignment)
    assert data["comparison"]["winner"] == "video1" and data["comparison"]["match_warning"] is None
    text, page = write_text(data, tmp_path), html(data, tmp_path)
    assert "matched only partly" not in text + page
    del data["comparison"]["match_warning"]                          # an older result without the field reads the same
    assert _without_stamp(write_text(data, tmp_path)) == _without_stamp(text)
    assert _without_stamp(html(data, tmp_path)) == _without_stamp(page)


def test_a_tie_on_a_weak_match_keeps_its_own_words(monkeypatch, tmp_path):
    data = _measured(monkeypatch, 0.56, wins=(1, 0))
    assert data["comparison"]["winner"] == "tie" and data["comparison"]["match_warning"] is None
    assert "matched only partly" not in write_text(data, tmp_path)


def test_the_ranking_names_the_files_whose_frames_matched_only_partly():
    from videosuite.fusion import fuse
    from videosuite.ranking import pair_from_report, rank_quality
    weak = results(winner="video1", basis="measured_picture", wins=(3, 0, 6), match_warning=HINT)
    good = results(winner="video1", basis="measured_picture", wins=(3, 0, 6), match_warning=None)
    pairs = [("a", "b", pair_from_report(weak)), ("a", "c", pair_from_report(good)), ("b", "c", pair_from_report(good))]
    rows = rank_quality(["a", "b", "c"], pairs)
    assert {r["id"]: r.get("partly_matched") for r in rows} == {"a": ["b"], "b": ["a"], "c": None}
    plain = rank_quality(["a", "b", "c"], [(a, b, pair_from_report(good)) for a, b, _ in pairs])
    assert [{k: v for k, v in r.items() if k != "partly_matched"} for r in rows] == plain           # no score, place or basis moved
    playback = {i: dict(score=80.0, verdict="PLAYS_WELL", issues=[]) for i in "abc"}
    device = {r["id"]: r.get("partly_matched") for r in fuse(rows, playback)["ranking"]}
    assert device == {"a": ["b"], "b": ["a"], "c": None}
