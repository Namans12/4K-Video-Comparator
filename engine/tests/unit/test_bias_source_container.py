"""Container extension must never change the source class / pipeline trust."""
import pytest

from axis_scoring import AxisScorer, classify_release_name
from decision_engine import SourceClass, VideoAttributes

CONTAINERS = [".mkv", ".mp4", ".m2ts", ".ts", ".mov"]

# stem -> (axis label, decision-engine class)
MATRIX = {
    "Movie.2020.2160p.WEB-DL.x265": ("web-dl", SourceClass.WEBDL),
    "Movie.2020.2160p.WEBDL.DDP5.1.HEVC-GRP": ("web-dl", SourceClass.WEBDL),
    "Movie.2020.2160p.WEB.H265-GRP": ("web-dl", SourceClass.WEBDL),
    "Movie.2020.2160p.WEB-DL.x265-SPARKS": ("web-dl", SourceClass.WEBDL),
    "Movie.2020.1080p.WEBRip.x264": ("webrip", SourceClass.WEBRIP),
    "Movie.2020.1080p.WEBRip.x265-RARBG": ("webrip", SourceClass.WEBRIP),
    "Movie.2020.2160p.BluRay.REMUX.HEVC": ("remux", SourceClass.REMUX),
    "Movie.2020.2160p.UHD.BluRay.x265-SPARKS": ("encode", SourceClass.ENCODE),
    "Movie.2020.1080p.BluRay.x264": ("bluray", SourceClass.ENCODE),
    "Movie.2020.1080p.BDRip.x265": ("bluray", SourceClass.ENCODE),
    "Movie.2020.1080i.HDTV.x264": ("hdtv", SourceClass.HDTV),
    "Movie.2020.HDTV.x264-NTB": ("hdtv", SourceClass.HDTV),
    "Movie.2020.CAM.x264": ("cam", SourceClass.CAM),
    "Movie.2020.HDCAM.x264-YTS": ("cam", SourceClass.CAM),
    "Movie.2020.TS.x264": ("cam", SourceClass.CAM),
    "Movie.2020.TC.x264": ("cam", SourceClass.CAM),
    "Movie.2020.TELESYNC": ("cam", SourceClass.CAM),
    "Movie.2020.2160p.x265": ("unknown", SourceClass.UNKNOWN),
    "Movie.2020.2160p": ("unknown", SourceClass.UNKNOWN),
    # titles that previously (or could) false-match
    "American.Sniper.2014.2160p.UHD": ("unknown", SourceClass.UNKNOWN),
    "Camp.Rock.2008.2160p": ("unknown", SourceClass.UNKNOWN),
    "Scam.1992.2160p.x265": ("unknown", SourceClass.UNKNOWN),
    "Cameron.Crowe.Documentary.2160p": ("unknown", SourceClass.UNKNOWN),
    "Pyts.and.Pans.2019.2160p.x265": ("unknown", SourceClass.UNKNOWN),
}


@pytest.mark.parametrize("stem", sorted(MATRIX))
@pytest.mark.parametrize("ext", CONTAINERS)
def test_axis_and_decision_agree_for_every_container(stem, ext):
    label, cls = MATRIX[stem]
    name = stem + ext
    assert AxisScorer()._detect_source_type(name) == label
    assert VideoAttributes._parse_source_class(name) == cls


@pytest.mark.parametrize("stem", sorted(MATRIX))
def test_identical_stems_classify_identically_across_containers(stem):
    results = {classify_release_name(stem + ext) for ext in CONTAINERS + [""]}
    assert len(results) == 1


def test_mkv_x265_web_dl_has_same_trust_as_mp4():
    a, b = AxisScorer(), AxisScorer()
    a.set_source_pipeline_info("Movie.WEB-DL.x265.mkv", "Movie.WEB-DL.x265.mp4")
    assert a._source_trust_v1 == a._source_trust_v2 == 1.0
    b.set_source_pipeline_info("Movie.x265.mkv", "Movie.x265.mp4")
    assert b._source_trust_v1 == b._source_trust_v2


def test_identical_streams_in_different_containers_tie_on_pipeline_axes():
    scorer = AxisScorer()
    scorer.set_source_pipeline_info("Movie.WEB-DL.x265.mkv", "Movie.WEB-DL.x265.mp4")
    m = {"noise_level": 5.0, "blockiness": 2.0, "sharpness": 300.0,
         "temporal_consistency": 90.0, "texture_retention": 90.0}
    for r in scorer.score_axes(m, dict(m)):
        assert r.winner.value == "tie", r.axis_name
        assert r.score_v1 == pytest.approx(r.score_v2)


def test_directory_names_do_not_affect_classification():
    assert classify_release_name(r"C:\Movies\CAM Rips\Movie.2020.2160p.WEB-DL.mkv") == "web-dl"
    assert classify_release_name("/data/TS/Movie.2020.2160p.x265.mkv") == "unknown"


def test_ts_extension_is_not_a_telesync_tag():
    assert classify_release_name("Movie.2020.2160p.ts") == "unknown"
    assert classify_release_name("Movie.2020.TS.mp4") == "cam"


def test_cam_is_beaten_by_web_dl_via_hard_rule():
    import logging
    from tests.unit.test_decision_engine_source_rules import _attrs
    from decision_engine import HierarchicalDecisionEngine
    engine = HierarchicalDecisionEngine(logger=logging.getLogger("bias_cam"))
    web = _attrs(VideoAttributes._parse_source_class("Movie.WEB-DL.x265.mkv"))
    cam = _attrs(VideoAttributes._parse_source_class("Movie.HDCAM.x264.mkv"))
    assert engine._check_source_class_rule(web, cam, lambda *a, **k: "hard-rule") == "hard-rule"


def test_a_name_that_only_says_re_encoded_or_nothing_costs_no_points():
    """Avatar 2027-01-01: r00t lost 20 % on three areas for its name, although it was measured closer to the disc."""
    scorer = AxisScorer()
    m = {"noise_level": 5.0, "blockiness": 2.0, "sharpness": 300.0,
         "temporal_consistency": 90.0, "texture_retention": 90.0}
    names = ("Movie.2025.2160p.WEB-DL.x265.mkv", "Movie (2025) (2160p UHD BluRay x265 10bit DV HDR10+ r00t).mkv",
             "Movie.2025.1080p.BluRay.x264.mkv", "Movie.2025.mkv")
    for other in names[1:]:
        for pair in ((names[0], other), (other, names[0])):
            scorer.set_source_pipeline_info(*pair)
            for r in scorer.score_axes(m, dict(m)):
                assert r.score_v1 == pytest.approx(r.score_v2), (pair, r.axis_name)


def test_screen_captures_and_broadcasts_keep_their_lower_trust():
    scorer = AxisScorer()
    scorer.set_source_pipeline_info("Movie.2020.1080p.WEBRip.x264.mkv", "Movie.2020.CAM.x264.mkv")
    assert (scorer._source_trust_v1, scorer._source_trust_v2) == (0.80, 0.40)
