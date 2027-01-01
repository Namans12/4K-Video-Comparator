"""DV raised-blacks must be judged in nits, and missing mastering metadata is unknown."""
import logging

import pytest

from dolby_vision_analyzer import DolbyVisionAnalyzer, DolbyVisionMetadata


def _md(min_nits=0.0001, max_nits=1000.0, known=True, **kw):
    base = dict(
        profile=8, level=0, bl_compatible_id=0, min_pq=min_nits, max_pq=max_nits,
        avg_pq=(min_nits + max_nits) / 2, total_frames=1000, rpu_count=1000,
        has_dynamic_metadata=True, l5_metadata_present=True, cross_component=False,
        scene_count=500, dynamic_trim_variance=6.0, static_metadata=False,
        mastering_display_known=known,
    )
    base.update(kw)
    return DolbyVisionMetadata(**base)


def _summary(mastering_line="RPU mastering display: 0.0001/1000 nits"):
    lines = [
        "Frames: 1000",
        "Profile: 8",
        "DM version: 1 (CM v4.0)",
        "Scene/shot count: 500",
    ]
    if mastering_line:
        lines.append(mastering_line)
    return "\n".join(lines)


def _parse(summary):
    an = DolbyVisionAnalyzer.__new__(DolbyVisionAnalyzer)
    an.logger = logging.getLogger("bias_dv")
    return an._parse_dovi_summary(summary)


# --------------------------------------------------------------------------- raised blacks

@pytest.mark.parametrize("min_nits", [0.0, 0.0001, 0.0005, 0.005, 0.01, 0.05])
def test_real_mastering_displays_are_not_raised_blacks(min_nits):
    md = _md(min_nits=min_nits)
    assert md.raised_blacks is False
    assert md.quality_score == pytest.approx(_md(min_nits=0.0001).quality_score, abs=0.1)


@pytest.mark.parametrize("min_nits", [0.1, 0.5, 1.0])
def test_genuinely_raised_black_is_flagged_and_penalised(min_nits):
    md = _md(min_nits=min_nits)
    assert md.raised_blacks is True
    assert md.quality_score == pytest.approx(_md(min_nits=0.0001).quality_score - 5.0, abs=0.1)


def test_same_master_is_symmetric():
    a, b = _md(min_nits=0.005), _md(min_nits=0.005)
    res = DolbyVisionAnalyzer.__new__(DolbyVisionAnalyzer).compare(a, b)
    assert res["winner"] == "tie"
    assert res["v1_quality"] == pytest.approx(res["v2_quality"])


def test_0005_vs_00001_nit_masters_no_longer_decide_the_winner():
    res = DolbyVisionAnalyzer.__new__(DolbyVisionAnalyzer).compare(
        _md(min_nits=0.005), _md(min_nits=0.0001))
    assert res["winner"] == "tie"


# --------------------------------------------------------------------------- parsing

def test_parser_reads_present_mastering_display():
    md = _parse(_summary("RPU mastering display: 0.005/4000 nits"))
    assert md.mastering_display_known is True
    assert (md.min_pq, md.max_pq) == (0.005, 4000.0)
    assert md.raised_blacks is False
    assert md.pq_range_utilization == 100.0


def test_parser_marks_missing_mastering_display_as_unknown():
    md = _parse(_summary(None))
    assert md.mastering_display_known is False
    assert md.raised_blacks is False and md.compressed_highlights is False
    assert md.pq_range_utilization == 0.0


def test_parser_raised_black_display():
    md = _parse(_summary("RPU mastering display: 0.1/1000 nits"))
    assert md.mastering_display_known and md.raised_blacks


# --------------------------------------------------------------------------- unknown is neutral

def test_missing_metadata_does_not_earn_full_pq_utilisation_credit():
    known_600 = _md(min_nits=0.0001, max_nits=600.0)          # honest, modest master
    missing = _md(0.0, 0.0, known=False)
    an = DolbyVisionAnalyzer.__new__(DolbyVisionAnalyzer)
    res = an.compare(known_600, missing)
    # Old behaviour: the missing line defaulted to 0.0001/1000 nits -> full credit,
    # so "missing" beat an honest 600-nit master. Now both are scored without it.
    assert res["v1_quality"] == pytest.approx(res["v2_quality"])
    assert res["winner"] == "tie"


def test_missing_metadata_scoring_is_symmetric_in_argument_order():
    an = DolbyVisionAnalyzer.__new__(DolbyVisionAnalyzer)
    a, b = _md(0.0001, 4000.0), _md(0.0, 0.0, known=False)
    r1, r2 = an.compare(a, b), an.compare(b, a)
    assert r1["v1_quality"] == pytest.approx(r2["v2_quality"])
    assert r1["v2_quality"] == pytest.approx(r2["v1_quality"])


def test_missing_metadata_skips_range_reasons_and_warnings():
    an = DolbyVisionAnalyzer.__new__(DolbyVisionAnalyzer)
    res = an.compare(_md(0.0001, 4000.0), _md(0.0, 0.0, known=False))
    assert not any("HDR range" in r for r in res["reasons"])
    assert not any("Narrow HDR range" in w for w in res["warnings"])


def test_unknown_score_is_rescaled_not_deflated():
    # With the mastering points removed the best case still reaches 100.
    best = _md(0.0, 0.0, known=False, scene_count=2000, dynamic_trim_variance=20.0)
    assert best.quality_score_without_mastering() == pytest.approx(100.0)


def test_both_known_unchanged_by_unknown_path():
    an = DolbyVisionAnalyzer.__new__(DolbyVisionAnalyzer)
    a, b = _md(0.0001, 1000.0), _md(0.0001, 600.0)
    res = an.compare(a, b)
    assert res["v1_quality"] == pytest.approx(a.quality_score)
    assert res["v2_quality"] == pytest.approx(b.quality_score)
    assert res["v1_quality"] > res["v2_quality"]
