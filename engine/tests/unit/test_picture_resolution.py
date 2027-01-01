"""The resolution gates must compare PICTURES, not frames with black bars."""

import types

from axis_scoring import AxisScorer
from enhanced_comparator import EnhancedVideoComparator as E


def _cmp(rects):
    c = E.__new__(E)
    c._picture_rect = rects
    return c


def _meta(w, h):
    return types.SimpleNamespace(width=w, height=h)


def test_a_letterboxed_remux_and_its_cropped_encode_have_the_same_picture_size():
    remux, encode = _meta(3840, 2160), _meta(3840, 1598)
    c = _cmp({1: (0.0, 0.1305, 1.0, 0.8681), 2: None})
    w1, h1 = c._picture_resolution(remux, 1)
    w2, h2 = c._picture_resolution(encode, 2)
    assert (w1, w2) == (3840, 3840) and abs(h1 - h2) <= 8


def test_without_bars_the_stored_size_is_the_picture_size():
    assert _cmp({1: None, 2: None})._picture_resolution(_meta(1920, 1080), 1) == (1920, 1080)
    assert E.__new__(E)._picture_resolution(_meta(1920, 1080), 2) == (1920, 1080)      # no detection ran at all


def test_the_gate_no_longer_treats_the_crop_as_lower_resolution():
    c = _cmp({1: (0.0, 0.1305, 1.0, 0.8681), 2: None})
    scorer = AxisScorer()
    scorer.set_resolution_info(c._picture_resolution(_meta(3840, 2160), 1), c._picture_resolution(_meta(3840, 1598), 2))
    assert scorer._resolution_ratio >= scorer.RESOLUTION_RATIO_THRESHOLD       # gating switched off
    raw = AxisScorer()
    raw.set_resolution_info((3840, 2160), (3840, 1598))
    assert raw._resolution_ratio < raw.RESOLUTION_RATIO_THRESHOLD and raw._lower_res_video == 'v2'    # the old behaviour
