"""Files that start at different points (2026-12-26): the exact difference is found on single frames, a pair without a
shared picture is refused, and a pair that matches only in part never gets full trust."""
import json

import cv2
import numpy as np
import pytest

import enhanced_comparator as ec
import qa3_pipeline_harness as h
from html_report_generator import DIFFERENT_PICTURES_TEXT
from smart_sampler import SmartSampler, VideoAlignment
from test_alignment_identity_check import FPS, H, W, _film, _write
from test_videosuite_cli import _ok_runner, _run, _three
from videosuite import pixel

SCENES = [(i, 48) for i in range(1, 31)]                            # 60 s


@pytest.fixture(scope="module")
def film():
    return _film(SCENES)


def offset(al):
    return al.video2_offset_frames - al.video1_offset_frames


@pytest.mark.parametrize("cut", [101, 431])
def test_the_exact_start_difference_is_found_both_ways(film, tmp_path, cut):
    a, b = _write(tmp_path / "a.avi", film), _write(tmp_path / "b.avi", film[cut:])
    for pair, true in (((a, b), -cut), ((b, a), cut)):
        al = SmartSampler().align_videos(*pair)
        assert offset(al) == true and al.confidence >= 0.90


def test_a_trusted_wrong_offset_is_replaced(film, tmp_path):
    a, b = _write(tmp_path / "a.avi", film), _write(tmp_path / "b.avi", film[200:])
    wrong = VideoAlignment(video2_offset_frames=300, confidence=0.85, method="fingerprint_matching")
    al = SmartSampler()._settle_offset(a, b, wrong)
    assert (al.video1_offset_frames, al.video2_offset_frames, al.method) == (200, 0, "frame_search")
    assert 0.90 <= al.confidence <= 0.95


def test_a_right_offset_is_left_exactly_as_it_was(film, tmp_path):
    a, b = _write(tmp_path / "a.avi", film), _write(tmp_path / "b.avi", film)
    for start in (VideoAlignment(confidence=0.81, method="fingerprint_matching"), VideoAlignment(confidence=0.30, method="assumed_aligned")):
        assert SmartSampler()._settle_offset(a, b, start) is start


def test_two_parts_of_one_film_that_do_not_overlap_share_no_picture(film, tmp_path):
    a, b = _write(tmp_path / "a.avi", film[:700]), _write(tmp_path / "b.avi", film[720:])
    al = SmartSampler().align_videos(a, b)
    assert al.method == SmartSampler.NO_SHARED_PICTURE and al.confidence == 0.0


def test_black_pictures_prove_nothing_and_are_not_called_different(tmp_path):
    black = [np.zeros((H, W, 3), np.uint8)] * int(40 * FPS)
    a, b = _write(tmp_path / "a.avi", black), _write(tmp_path / "b.avi", black)
    start = VideoAlignment(confidence=0.69, method="fingerprint_matching")
    assert SmartSampler()._settle_offset(a, b, start) is start


def test_a_copy_with_the_sides_cut_off_is_found_but_only_as_a_hint(film, tmp_path):
    side = W // 8
    narrow = [f[:, side:W - side] for f in film[150:]]
    a, b = _write(tmp_path / "a.avi", film), tmp_path / "b.avi"
    w = cv2.VideoWriter(str(b), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W - 2 * side, H))
    for f in narrow:
        w.write(np.ascontiguousarray(f))
    w.release()
    al = SmartSampler()._settle_offset(a, b, VideoAlignment(confidence=0.30, method="assumed_aligned"))
    assert offset(al) == -150 and al.confidence == 0.70 and al.method == "frame_search_partly"


def test_the_search_stops_when_the_comparison_is_cancelled(film, tmp_path):
    a, b = _write(tmp_path / "a.avi", film), _write(tmp_path / "b.avi", film[200:])
    s, start = SmartSampler(), VideoAlignment(confidence=0.6, method="fingerprint_matching")
    s.cancelled = lambda: True
    assert s._settle_offset(a, b, start) is start


def test_the_comparison_is_refused_before_any_picture_is_measured(monkeypatch):
    comp = h.comparator(h.meta("a.mkv"), h.meta("b.mkv"), h.axis_result(h.counted_axes(3, 1), 60.0))
    comp.smart_sampler.align_videos = lambda *a: VideoAlignment(confidence=0.0, method=SmartSampler.NO_SHARED_PICTURE)
    comp._analyze_frame_pairs = lambda *a: pytest.fail("pictures were measured")
    with pytest.raises(ValueError, match="show the same picture"):
        comp.compare()


def test_the_compare_command_says_which_pair_was_refused(tmp_path, capsys):
    (a, b, c), table = _three(tmp_path)
    calls = []

    def runner(cmd, **kw):
        calls.append(cmd)
        if len(calls) == 1:
            kw["stdout"].write(f"Unexpected error: {DIFFERENT_PICTURES_TEXT}\n")
            return type("Done", (), {"returncode": 1})()
        if len(calls) == 2:
            return type("Done", (), {"returncode": 1})()             # an ordinary failure has no reason
        return _ok_runner(cmd, **kw)

    rc, out, err = _run(["compare", a, b, c, "--out", str(tmp_path / "o"), "--top", "3", "--json"], table, capsys, runner=runner)
    doc = json.loads(out)
    assert rc == 1 and doc["failed"] == 2
    first, second, third = doc["pairs"]
    assert first["reason"] == "different_pictures" and len(first["ids"]) == 2 and first["report"] is None
    assert "reason" not in second and "reason" not in third
    assert "not the same film or cut, not compared" in err


def test_no_log_means_no_reason(tmp_path):
    for name in ("a.mkv", "b.mkv"):
        (tmp_path / name).write_bytes(b"x")
    assert pixel.failure_reason(str(tmp_path / "a.mkv"), str(tmp_path / "b.mkv"), tmp_path) is None


def _dim(frames, dark_to):
    """The same film with the right 45 % of most scenes in shadow, at most ``dark_to`` bright there."""
    out = []
    for i, f in enumerate(frames):
        g = f.astype(np.float32) * 0.6
        if (i // 48) % 4:
            x = int(W * 0.55)
            g[:, x:] = f[:, x:].astype(np.float32) / 255 * dark_to
        out.append(g.astype(np.uint8))
    return out


@pytest.mark.parametrize("cut", [0, 101])
def test_the_dark_side_of_a_scene_is_not_a_black_bar(film, tmp_path, cut):
    """2026-12-28, Troy 1 against 2: the darker copy lost the dark side of its scenes, so equal pictures did not match."""
    a, b = _write(tmp_path / "a.avi", _dim(film, 24)), _write(tmp_path / "b.avi", _dim(film, 90)[cut:])
    al = SmartSampler().align_videos(a, b)
    assert offset(al) == -cut and al.confidence >= 0.90


def test_the_bars_of_the_whole_film_are_used_in_dark_scenes(film, tmp_path):
    import letterbox
    bar = 20
    tall = [cv2.copyMakeBorder(f, bar, bar, 0, 0, cv2.BORDER_CONSTANT) for f in _dim(film, 24)]
    a, b = tmp_path / "a.avi", _write(tmp_path / "b.avi", _dim(film, 90))
    w = cv2.VideoWriter(str(a), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H + 2 * bar))
    for f in tall:
        w.write(f)
    w.release()
    sampler = SmartSampler()
    sampler.picture_areas = {str(a): letterbox.detect_active_area(tall[10::120])}
    al = sampler.align_videos(a, b)
    assert offset(al) == 0 and al.confidence >= 0.90


def _write_at(path, frames, fps):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (W, H))
    for f in frames:
        w.write(f)
    w.release()
    return path


def _at_25(frames):
    """The same running time at 25 frames a second: some frames are shown twice."""
    return [frames[min(len(frames) - 1, int(round(i * FPS / 25)))] for i in range(int(len(frames) * 25 / FPS))]


@pytest.mark.parametrize("cut", [0, 120])
def test_a_copy_at_another_frame_rate_is_lined_up_by_time(film, tmp_path, cut):
    """2026-12-31: the difference between two frame NUMBERS was used as a time, so a 25 fps copy was half a second off."""
    a, b = _write_at(tmp_path / "a.avi", film, FPS), _write_at(tmp_path / "b.avi", _at_25(film[cut:]), 25)
    for pair, seconds in (((a, b), -cut / FPS), ((b, a), cut / FPS)):
        al = SmartSampler().align_videos(*pair)
        fps1, fps2 = (FPS, 25) if pair[0] == a else (25, FPS)
        assert abs(al.video2_offset_frames / fps2 - al.video1_offset_frames / fps1 - seconds) < 0.06
        assert al.confidence >= 0.90


def test_another_film_is_refused_at_another_frame_rate_too(film, tmp_path):
    other = _film([(i, 48) for i in range(201, 231)])
    a, b = _write_at(tmp_path / "a.avi", film, FPS), _write_at(tmp_path / "b.avi", _at_25(other), 25)
    for pair in ((a, b), (b, a)):
        assert SmartSampler().align_videos(*pair).method == SmartSampler.NO_SHARED_PICTURE


def test_a_faster_copy_with_another_length_is_not_called_another_film(film, tmp_path):
    a, b = _write_at(tmp_path / "a.avi", film, FPS), _write_at(tmp_path / "b.avi", film[200:], 25)
    for pair in ((a, b), (b, a)):
        al = SmartSampler().align_videos(*pair)
        assert al.method != SmartSampler.NO_SHARED_PICTURE and al.confidence < 0.75


def test_a_black_pause_in_both_does_not_make_two_films_the_same(tmp_path):
    """The three pictures of the quick check all fell into the same black pause: 100 % sure, and a winner was named."""
    black = [np.zeros((H, W, 3), np.uint8)] * 72
    one, two = (_film([(i, 48) for i in range(s, s + 15)]) + black + _film([(i, 48) for i in range(s + 15, s + 29)]) for s in (1, 201))
    a, b = _write(tmp_path / "a.avi", one), _write(tmp_path / "b.avi", two)
    assert SmartSampler()._quick_alignment_check(a, b)["hash_matches"] == 0
    assert SmartSampler().align_videos(a, b).method == SmartSampler.NO_SHARED_PICTURE
