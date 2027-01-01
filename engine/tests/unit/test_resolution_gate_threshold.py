"""A file is "lower resolution" only when it really has far fewer pixels, not for a rounding-sized deficit."""

import pytest

from axis_scoring import AxisScorer


def test_nearly_equal_pictures_have_no_lower_resolution_file():
    s = AxisScorer()
    s.set_resolution_info((3840, 1593), (3840, 1598))
    assert s._lower_res_video is None


def test_the_motion_score_is_untouched_when_resolutions_are_nearly_equal():
    s = AxisScorer()
    s.set_resolution_info((3840, 1593), (3840, 1598))
    s._texture_evidence_v1, s._texture_evidence_v2 = 23.0, 30.0       # low texture evidence used to scale the score down
    assert s._apply_score_modifiers('motion_integrity', 81.5, 80.1) == (81.5, 80.1)


@pytest.mark.parametrize("v1,v2,lower", [((3840, 2160), (1920, 1080), 'v2'), ((1280, 720), (3840, 2160), 'v1'),
                                         ((3840, 2160), (2560, 1440), 'v2')])
def test_a_real_resolution_gap_is_still_gated(v1, v2, lower):
    s = AxisScorer()
    s.set_resolution_info(v1, v2)
    assert s._lower_res_video == lower and s._resolution_ratio < s.RESOLUTION_RATIO_THRESHOLD


def test_just_inside_the_threshold_is_not_gated_and_just_outside_is():
    s = AxisScorer()
    s.set_resolution_info((1000, 1000), (1000, 760))                  # 0.76 of the pixels
    assert s._lower_res_video is None
    s.set_resolution_info((1000, 1000), (1000, 740))                  # 0.74
    assert s._lower_res_video == 'v2'
