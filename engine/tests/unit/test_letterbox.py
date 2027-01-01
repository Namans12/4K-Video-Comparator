"""Black-bar detection: a letterboxed remux and a cropped encode must end up on the same picture area."""

import cv2
import numpy as np
import pytest

import letterbox as lb


def _picture(h=540, w=960, seed=0):
    rng = np.random.default_rng(seed)
    p = cv2.GaussianBlur(rng.integers(30, 230, (h // 8, w // 8), dtype=np.uint8), (0, 0), 1.2)
    return cv2.resize(p, (w, h), interpolation=cv2.INTER_CUBIC)


def _letterboxed(pic, top, bottom, left=0, right=0, level=16):
    h, w = pic.shape
    out = np.full((h + top + bottom, w + left + right), level, np.uint8)
    out[top:top + h, left:left + w] = pic
    return out


def test_symmetric_letterbox_is_detected_with_the_right_size():
    frames = [_letterboxed(_picture(seed=s), 70, 70) for s in range(6)]          # 540 picture rows + 140 bars
    rect = lb.detect_active_area(frames)
    assert rect is not None
    h = 680
    assert rect[0] == 0 and rect[2] == 1.0
    assert rect[1] * h == pytest.approx(71, abs=1.5) and (1 - rect[3]) * h == pytest.approx(71, abs=1.5)   # 70 + 2 margin


def test_pillarbox_and_both_directions():
    frames = [_letterboxed(_picture(seed=s), 40, 40, 100, 100) for s in range(6)]
    rect = lb.detect_active_area(frames)
    assert rect is not None and rect[0] > 0.08 and rect[1] > 0.04 and rect[2] < 0.92 and rect[3] < 0.96


def test_no_bars_means_no_crop():
    assert lb.detect_active_area([_picture(seed=s) for s in range(6)]) is None


def test_a_dark_scene_never_shrinks_the_rectangle():
    """Bars must be black in EVERY usable sample: a frame whose picture is mostly black cannot widen them."""
    bright = [_letterboxed(_picture(seed=s), 50, 50) for s in range(5)]
    dim = _picture(seed=9)
    dim[:200] = 16                                           # top of the picture is black in this scene
    rect = lb.detect_active_area(bright + [_letterboxed(dim, 50, 50)])
    assert rect is not None and rect[1] * 640 == pytest.approx(51, abs=1.5)


def test_all_black_frames_are_ignored_and_too_few_frames_give_no_crop():
    black = np.full((640, 960), 16, np.uint8)
    assert lb.frame_bars(black) is None
    assert lb.detect_active_area([black] * 10) is None
    assert lb.detect_active_area([_letterboxed(_picture(seed=s), 50, 50) for s in range(3)]) is None


def test_thin_bars_are_not_worth_cropping():
    frames = [_letterboxed(_picture(h=1000, seed=s), 4, 4) for s in range(6)]       # 0.4 % bars
    assert lb.detect_active_area(frames) is None


def test_crop_to_rect_works_at_any_resolution():
    big = _letterboxed(_picture(seed=1), 70, 70)
    rect = lb.detect_active_area([big] * 5)
    small = cv2.resize(big, (480, 340), interpolation=cv2.INTER_AREA)
    c_big, c_small = lb.crop_to_rect(big, rect), lb.crop_to_rect(small, rect)
    assert c_big.shape[0] / c_big.shape[1] == pytest.approx(c_small.shape[0] / c_small.shape[1], rel=0.03)
    assert lb.crop_to_rect(big, None) is big


def test_remux_and_cropped_encode_end_up_the_same_size():
    pic = _picture(h=1598 // 3, w=3840 // 3, seed=4)                                  # the encode: picture only
    remux = _letterboxed(pic, (2160 - 1598) // 6, (2160 - 1598) // 6)                 # same picture, bars added
    rect = lb.detect_active_area([remux] * 5)
    cropped = lb.crop_to_rect(remux, rect)
    assert abs(cropped.shape[0] - pic.shape[0]) <= 8 and cropped.shape[1] == pic.shape[1]
    # and the content matches what the encode shows (no squeeze)
    resized = cv2.resize(cropped, (pic.shape[1], pic.shape[0]), interpolation=cv2.INTER_AREA)
    assert np.abs(resized.astype(int) - pic.astype(int)).mean() < 6


def test_strip_black_borders_is_per_frame_and_safe():
    f = cv2.cvtColor(_letterboxed(_picture(seed=2), 60, 60), cv2.COLOR_GRAY2BGR)
    s = lb.strip_black_borders(f)
    assert s.shape[0] < f.shape[0] and s.shape[1] == f.shape[1]
    plain = cv2.cvtColor(_picture(seed=2), cv2.COLOR_GRAY2BGR)
    assert lb.strip_black_borders(plain) is plain
    dark = np.full((300, 500, 3), 16, np.uint8)
    assert lb.strip_black_borders(dark) is dark


def test_describe_is_readable():
    assert lb.describe(None, 3840, 2160) == "no black bars"
    text = lb.describe((0.0, 0.13, 1.0, 0.87), 3840, 2160)
    assert "3840x1598" in text or "3840x1597" in text or "3840x1599" in text


def _pixels(rect, w, h):
    return tuple(int(round(v * s)) for v, s in zip(rect, (w, h, w, h)))


def test_a_slightly_wrong_bar_edge_is_corrected_to_the_other_files_size():
    # Rush (2013): the bars were found 2 to 3 rows too deep, and the remux was then stretched from 1593 to 1598 rows
    rect = (0.0, 282 / 2160, 1.0, 1875 / 2160)
    r1, r2 = lb.match_areas(rect, (3840, 2160), None, (3840, 1598))
    assert _pixels(r1, 3840, 2160) == (0, 280, 3840, 1878) and r2 is None
    r1, r2 = lb.match_areas(None, (3840, 1598), rect, (3840, 2160))
    assert r1 is None and _pixels(r2, 3840, 2160) == (0, 280, 3840, 1878)


def test_two_files_with_the_same_bars_get_one_rectangle():
    a, b = (0.0, 279 / 2160, 1.0, 1881 / 2160), (0.0, 282 / 2160, 1.0, 1878 / 2160)
    r1, r2 = lb.match_areas(a, (3840, 2160), b, (3840, 2160))
    assert r1 == r2 == b


def test_really_different_pictures_are_left_alone():
    rect = (0.0, 280 / 2160, 1.0, 1878 / 2160)
    assert lb.match_areas(rect, (3840, 2160), None, (1920, 800)) == (rect, None)        # another resolution
    assert lb.match_areas(rect, (3840, 2160), None, (3840, 1920)) == (rect, None)       # another shape
    assert lb.match_areas(None, (3840, 2160), None, (3840, 1598)) == (None, None)       # no bars found
    other = (0.0, 130 / 2160, 1.0, 2030 / 2160)
    assert lb.match_areas(rect, (3840, 2160), other, (3840, 2160)) == (rect, other)


def test_the_remux_keeps_its_exact_pixels_next_to_the_cropped_encode():
    picture = np.random.default_rng(3).integers(40, 230, (1598, 384, 3), np.uint8)
    remux = np.full((2160, 384, 3), 16, np.uint8)
    remux[280:1878] = picture
    rect, _ = lb.match_areas((0.0, 283 / 2160, 1.0, 1875 / 2160), (384, 2160), None, (384, 1598))
    assert np.array_equal(lb.crop_to_rect(remux, rect), picture)


def test_the_rows_next_to_removed_bars_are_not_measured_in_either_file():
    # Rush (2013): one hard dark line at the bottom edge of the encode made it look sharper than the remux
    remux, encode = (3840, 2160), (3840, 1598)
    r1, r2 = lb.inner_areas((0.0, 280 / 2160, 1.0, 1878 / 2160), remux, None, encode)
    assert _pixels(r1, *remux) == (0, 284, 3840, 1874) and _pixels(r2, *encode) == (0, 4, 3840, 1594)
    assert lb.inner_areas(None, remux, None, encode) == (None, None)                   # no bars: nothing is trimmed


def test_edge_rows_are_trimmed_in_proportion_at_another_resolution():
    r1, r2 = lb.inner_areas((0.0, 280 / 2160, 1.0, 1880 / 2160), (3840, 2160), None, (1920, 800))
    assert _pixels(r1, 3840, 2160) == (0, 284, 3840, 1876) and _pixels(r2, 1920, 800) == (0, 2, 1920, 798)
