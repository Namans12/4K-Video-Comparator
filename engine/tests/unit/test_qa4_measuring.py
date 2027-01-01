"""QA round 4: how two files are measured. P1 (different picture sizes), P3 (the size is stated), AL (the chosen
alignment is checked)."""
import logging
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import enhanced_comparator as ec
import fast_comparator as fc
import qa3_pipeline_harness as h
from smart_sampler import SmartSampler, VideoAlignment
from test_alignment_identity_check import FPS, H, SHOTS, W, _film, _shot, _write

DETAIL = ("sharpness", "acutance", "edge_preservation", "detail_variance", "ssim", "ms_ssim", "texture_retention", "edge_strength")


def fine_texture(width=1920, height=1080, seed=4):
    """A picture with real detail at the pixel level over a smooth gradient."""
    rng = np.random.default_rng(seed)
    ramp = np.linspace(60, 180, width, dtype=np.float32)[None, :].repeat(height, 0)
    fine = cv2.GaussianBlur(rng.normal(0, 14, (height, width)).astype(np.float32), (0, 0), 0.7)
    grey = np.clip(ramp + fine, 0, 255).astype(np.uint8)
    return cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)


def engine():
    """The real per-frame analysis with the neural and no-reference models stubbed (they are not detail checks)."""
    comp = ec.EnhancedVideoComparator.__new__(ec.EnhancedVideoComparator)
    comp.logger = logging.getLogger("qa4")
    comp.halo_detector = ec.HaloDetector()
    comp.nriqa = SimpleNamespace(calculate_piqe=lambda f, d: 1.0, calculate_brisque=lambda f, d: 1.0)
    comp.neural_iqa = SimpleNamespace(score_frame=lambda f: 5.0)
    comp.color_analyzer = ec.ColorAnalyzer()
    comp.hdr_analyzer = ec.HDRImplementationAnalyzer()
    comp.grain_analyzer = ec.GrainAnalyzer()
    comp.use_gpu = False
    comp.gpu = None
    return comp


# ---- P1 ----

def test_match_resolution_scales_smaller_up():
    big, small = np.zeros((804, 1920), np.uint8), np.zeros((536, 1280), np.uint8)
    for comp in (ec.EnhancedVideoComparator.__new__(ec.EnhancedVideoComparator), fc.FastVideoComparator("a", "b")):
        a, b = comp._match_resolution(big, small)
        assert a is big and b.shape == big.shape                     # the larger picture is never touched
        a, b = comp._match_resolution(small, big)
        assert b is big and a.shape == big.shape                     # order kept


def test_plain_low_res_does_not_beat_high_res_on_detail():
    """A plain copy at two thirds of the size has lost detail: it must not measure sharper than its source."""
    high = fine_texture()
    low = cv2.resize(high, (1280, 720), interpolation=cv2.INTER_AREA)
    comp = ec.EnhancedVideoComparator.__new__(ec.EnhancedVideoComparator)
    comp.use_gpu = False
    a, b = comp._match_resolution(cv2.cvtColor(high, cv2.COLOR_BGR2GRAY), cv2.cvtColor(low, cv2.COLOR_BGR2GRAY))
    assert comp._calc_sharpness(a) > comp._calc_sharpness(b) * 1.5
    assert comp._calc_texture_retention(a) > comp._calc_texture_retention(b) * 1.2


def test_only_the_detail_checks_see_the_enlarged_picture(monkeypatch):
    high = fine_texture()
    low = cv2.resize(high, (1280, 720), interpolation=cv2.INTER_AREA)
    comp, seen = engine(), {}
    for name in ("_calc_sharpness", "_calc_texture_retention", "_calc_noise", "_calc_blocking", "_calc_banding"):
        real = getattr(comp, name)
        monkeypatch.setattr(comp, name, lambda g, real=real, name=name: (seen.setdefault(name, []).append(g.shape), real(g))[1])
    comp._analyze_single_pair(high, low, h.meta("a.mkv"), h.meta("b.mkv"), precomputed_neural=(5.0, 5.0))
    assert seen["_calc_sharpness"][:2] == seen["_calc_texture_retention"][:2] == [(1080, 1920), (1080, 1920)]
    for name in ("_calc_noise", "_calc_blocking", "_calc_banding"):
        assert seen[name][:2] == [(1080, 1920), (720, 1280)], name


def test_equal_sizes_untouched():
    """Pinning (passes before too for the values): a same-size pair is handed on as it is, so its metrics cannot move."""
    a, b = np.zeros((804, 1920), np.uint8), np.ones((804, 1920), np.uint8)
    for comp in (ec.EnhancedVideoComparator.__new__(ec.EnhancedVideoComparator), fc.FastVideoComparator("a", "b")):
        x, y = comp._match_resolution(a, b)
        assert x is a and y is b


# ---- P3 ----

def exported(monkeypatch, sizes=None):
    comp = h.comparator(h.meta("a.mkv"), h.meta("b.mkv"), h.axis_result(h.counted_axes(3, 1), 60.0))
    if sizes:
        real = comp._analyze_frame_pairs

        def with_sizes(pairs, m1, m2):
            engine_like = ec.EnhancedVideoComparator._match_resolution
            a, b = (np.zeros((hh, ww), np.uint8) for ww, hh in sizes)
            m = engine_like(comp, a, b)
            if a.shape != b.shape:
                comp._detail_size = (m[0].shape[1], m[0].shape[0])
            return real(pairs, m1, m2)
        comp._analyze_frame_pairs = with_sizes
    return h.export_through_video_comparator(monkeypatch, comp, None)


def test_measured_at_recorded_when_sizes_differ(monkeypatch):
    m = exported(monkeypatch, sizes=((1280, 536), (1920, 804)))["comparison"]["measured_at"]
    assert m["detail"] == "1920x804" and m["other"] == "native"
    assert "enlarged" in m["note"] and "1920x804" in m["note"] and "\u2014" not in m["note"] and "\u2013" not in m["note"]


def test_the_analysis_itself_records_the_size():
    high = fine_texture()
    low = cv2.resize(high, (1280, 720), interpolation=cv2.INTER_AREA)
    comp = engine()
    comp._analyze_single_pair(low, high, h.meta("a.mkv"), h.meta("b.mkv"), precomputed_neural=(5.0, 5.0))
    assert comp._detail_size == (1920, 1080)


def test_no_measured_at_note_when_sizes_match(monkeypatch):
    c = exported(monkeypatch, sizes=((1920, 804), (1920, 804)))["comparison"]
    assert "measured_at" in c and c["measured_at"] is None


def test_the_size_sentence_is_in_the_text_report_only_when_sizes_differ(monkeypatch):
    from html_report_generator import text_metric_lines
    for sizes, wanted in ((((1280, 536), (1920, 804)), 1), (((1920, 804), (1920, 804)), 0)):
        r = exported(monkeypatch, sizes=sizes)
        text = "\n".join(text_metric_lines(r))
        assert text.count("was enlarged to it") == wanted
        assert r["comparison"]["measured_at"] is None or wanted


def test_the_fast_comparison_says_it_reduced_tall_pictures_first():
    comp = fc.FastVideoComparator("a", "b")
    high = fine_texture()
    comp._compare_frame_pair(high, cv2.resize(high, (1280, 720), interpolation=cv2.INTER_AREA))
    assert comp.detail_size == (1920, 1080)
    from html_report_generator import measured_at_record
    assert "first reduced to 1080" in measured_at_record(comp.detail_size, reduced=True)["note"]


# ---- AL ----

def align(monkeypatch, a, b, found):
    """The real ``align_videos`` with only the fingerprint vote fixed (it is what under-reports the trust)."""
    s = SmartSampler()
    monkeypatch.setattr(s, "_quick_alignment_check", lambda *x: {"already_aligned": False, "confidence": 0.0})
    monkeypatch.setattr(s, "_get_alignment_fingerprints", lambda p: [(0, "x")])
    monkeypatch.setattr(s, "_find_best_alignment", lambda f1, f2: found)
    monkeypatch.setattr(s, "_refine_alignment_with_content_search", lambda v1, v2, al: None)
    return s.align_videos(a, b)


def vote(confidence=0.69, offset2=0):
    return VideoAlignment(video1_offset_frames=0, video2_offset_frames=offset2, confidence=confidence, method="fingerprint_matching")


def test_zero_offset_is_verified_by_probes(monkeypatch, tmp_path):
    base = _film(SHOTS)
    a, b = _write(tmp_path / "a.avi", base), _write(tmp_path / "b.avi", base)
    al = align(monkeypatch, a, b, vote())
    assert al.method == "fingerprint_verified" and 0.90 <= al.confidence <= 0.95
    assert (al.video1_offset_frames, al.video2_offset_frames) == (0, 0)


def test_nonzero_offset_verified(monkeypatch, tmp_path):
    base = _film(SHOTS)
    a, b = _write(tmp_path / "a.avi", base), _write(tmp_path / "b.avi", _shot(77, 60) + base)
    al = align(monkeypatch, a, b, vote(0.6, offset2=60))
    assert al.method == "fingerprint_verified" and al.confidence >= 0.90
    assert (al.video1_offset_frames, al.video2_offset_frames) == (0, 60)


def test_looping_content_is_verified(monkeypatch, tmp_path):
    """One loop earlier and later looks the same, so the vote spreads; the chosen place still shows the same picture."""
    loop = _film([(i, 48) for i in range(1, 5)]) * 6                               # an 8 s loop, 48 s long
    a, b = _write(tmp_path / "a.avi", loop), _write(tmp_path / "b.avi", loop)
    al = align(monkeypatch, a, b, vote())
    assert al.confidence >= 0.90 and al.video2_offset_frames == 0


@pytest.mark.parametrize("kind", ["still", "black"])
def test_static_content_is_not_promoted(monkeypatch, tmp_path, kind):
    """Safety rule: a picture that never moves matches everywhere, so it proves nothing about the place."""
    frame = _shot(5, 1)[0] if kind == "still" else np.zeros((H, W, 3), np.uint8)
    a, b = (_write(tmp_path / f"{n}.avi", [frame] * int(40 * FPS)) for n in "ab")
    al = align(monkeypatch, a, b, vote())
    assert al.confidence == 0.69 and al.method == "fingerprint_matching"


def test_unrelated_files_stay_low(monkeypatch, tmp_path):
    a = _write(tmp_path / "a.avi", _film(SHOTS))
    b = _write(tmp_path / "b.avi", _film([(1000 + i, 48) for i in range(20)]))
    assert SmartSampler()._verify_chosen_offset(a, b, vote()) == vote()
    al = align(monkeypatch, a, b, vote())                            # and the whole check says that they are not one film
    assert al.confidence == 0.0 and al.method == "no_shared_picture"


def test_a_wrong_offset_is_not_promoted(monkeypatch, tmp_path):
    base = _film(SHOTS)
    a, b = _write(tmp_path / "a.avi", base), _write(tmp_path / "b.avi", _shot(77, 60) + base)
    al = SmartSampler()._verify_chosen_offset(a, b, vote(0.69, offset2=300))
    assert al.confidence == 0.69 and al.video2_offset_frames == 300


# Fix round 1: an offset wrong by a few frames still looks 0.9 alike, so the frames around it are read too.

def slow_shot(seed, n):
    """Large soft shapes moving half a pixel a frame: a few frames apart they still look nearly the same."""
    rng = np.random.default_rng(seed)
    wide = cv2.GaussianBlur(rng.integers(20, 235, (H // 15, 2 * W // 15, 3), dtype=np.uint8), (0, 0), 0.6)
    wide = cv2.resize(wide, (4 * W, 2 * H), interpolation=cv2.INTER_CUBIC)
    return [cv2.resize(wide[:, i:i + 2 * W], (W, H), interpolation=cv2.INTER_AREA) for i in range(n)]


def slow_film(shots=12, length=96):
    frames = []
    for seed in range(1, shots + 1):
        frames += slow_shot(seed, length)
    return frames


@pytest.fixture(scope="module")
def slow_pair(tmp_path_factory):
    """One film, and the same film with 60 other frames in front: the true offset is +60."""
    folder, film = tmp_path_factory.mktemp("slow"), slow_film()
    return _write(folder / "a.avi", film), _write(folder / "b.avi", _shot(77, 60) + film)


@pytest.mark.parametrize("wrong", [-12, -8, -4, 4, 8, 12])
def test_a_slightly_wrong_offset_is_corrected_when_trust_is_low(monkeypatch, slow_pair, wrong):
    al = align(monkeypatch, *slow_pair, vote(0.6, offset2=60 + wrong))
    assert (al.video1_offset_frames, al.video2_offset_frames) == (0, 60)
    assert al.method == "fingerprint_corrected" and 0.90 <= al.confidence <= 0.95


@pytest.mark.parametrize("wrong", [-12, -8, -4, 4, 8, 12])
def test_a_slightly_wrong_offset_from_075_up_is_settled_on_the_pictures(monkeypatch, slow_pair, wrong):
    """The nearby check leaves it alone; the check on single frames (2026-12-26) then finds the right one."""
    chosen = vote(0.75, offset2=60 + wrong)
    al = SmartSampler()._verify_chosen_offset(*slow_pair, chosen)
    assert al.confidence == 0.75 and al.method == "fingerprint_matching" and al.video2_offset_frames == 60 + wrong
    al = align(monkeypatch, *slow_pair, chosen)
    assert al.method == "frame_search" and 0.90 <= al.confidence <= 0.95
    assert (al.video1_offset_frames, al.video2_offset_frames) == (0, 60)


@pytest.mark.parametrize("wrong", [-1, 0, 1])
def test_one_frame_off_ends_on_the_exact_frame(monkeypatch, slow_pair, wrong):
    """One frame off is still trusted, and the start difference that is used is the exact one."""
    al = align(monkeypatch, *slow_pair, vote(0.6, offset2=60 + wrong))
    assert al.method == "fingerprint_verified" and al.confidence >= 0.90 and al.video2_offset_frames == 60


@pytest.mark.parametrize("missing", [4, 48])
@pytest.mark.parametrize("trust", [0.6, 0.9])
def test_a_cut_in_the_middle_is_not_promoted(monkeypatch, tmp_path, missing, trust):
    """Frames missing from 65% on: the start matches, the last probes do not, so the offset is not right everywhere."""
    film = slow_film()
    at = int(len(film) * 0.65)
    a = _write(tmp_path / "a.avi", film)
    b = _write(tmp_path / "b.avi", film[:at] + film[at + missing:] + slow_shot(500, missing))
    al = align(monkeypatch, a, b, vote(trust))
    # two seconds missing: more than half the film still matches, so the result may only be given as a hint
    assert al.confidence == (trust if missing == 4 else min(trust, 0.70))
    assert al.method == "fingerprint_matching" and al.video2_offset_frames == 0


def test_a_negative_offset_is_corrected_on_the_other_file(monkeypatch, slow_pair):
    a, b = slow_pair
    found = VideoAlignment(video1_offset_frames=54, video2_offset_frames=0, confidence=0.6, method="fingerprint_matching")
    al = align(monkeypatch, b, a, found)
    assert (al.video1_offset_frames, al.video2_offset_frames, al.method) == (60, 0, "fingerprint_corrected")


def test_the_check_is_skipped_when_trust_cannot_rise(monkeypatch, slow_pair):
    s = SmartSampler()
    monkeypatch.setattr("smart_sampler.cv2.VideoCapture", lambda *a: pytest.fail("a file was opened"))
    al = s._verify_chosen_offset(*slow_pair, vote(0.95, offset2=60))
    assert al.confidence == 0.95 and al.method == "fingerprint_matching"


def test_the_check_stops_when_the_comparison_is_cancelled(monkeypatch, slow_pair):
    s = SmartSampler()
    asked = []
    s.cancelled = lambda: (asked.append(1), len(asked) > 1)[1]
    al = s._verify_chosen_offset(*slow_pair, vote(0.6, offset2=60))
    assert len(asked) == 2 and al.confidence == 0.6 and al.method == "fingerprint_matching"


def test_the_engine_hands_its_cancel_signal_to_the_check():
    import threading
    stop = threading.Event()
    comp = ec.EnhancedVideoComparator("a.mkv", "b.mkv", cancel_event=stop)
    assert comp.smart_sampler.cancelled() is False
    stop.set()
    assert comp.smart_sampler.cancelled() is True


# Fix round 1: what the size note says (M1 black bars, M2 mixed shapes, M3 fast mode).

def analysed(small, high, **state):
    comp = engine()
    for key, value in state.items():
        setattr(comp, key, value)
    comp._analyze_single_pair(small, high, h.meta("a.mkv"), h.meta("b.mkv"), precomputed_neural=(5.0, 5.0))
    return comp._measured_at()


def test_the_note_says_black_bars_were_removed():
    high = fine_texture(960, 540)
    low = cv2.resize(high, (640, 268), interpolation=cv2.INTER_AREA)
    note = analysed(low, high, _picture_rect={1: None, 2: (0.0, 0.13, 1.0, 0.87)})["note"]
    assert "after black bars were removed" in note and "960x400" in note
    assert "black bars" not in analysed(low, high)["note"]


def test_the_note_is_true_for_mixed_shapes():
    """1440x1080 holds more pixels than 1920x800, so the wide picture is made narrower: nothing may say 'enlarged'."""
    square, wide = fine_texture(720, 540), fine_texture(960, 400)
    for pair in ((square, wide), (wide, square)):
        m = analysed(*pair)
        assert m["detail"] == "720x540" and "enlarge" not in m["note"] and "(960x400) was resized to it" in m["note"]


def test_the_fast_comparison_records_a_reduction_that_made_the_sizes_equal(tmp_path):
    from html_report_generator import measured_at_record
    paths = []
    for name, size in (("a", (3840, 2160)), ("b", (1920, 1080)), ("c", (1920, 1080))):
        w = cv2.VideoWriter(str(tmp_path / f"{name}.avi"), cv2.VideoWriter_fourcc(*"MJPG"), FPS, size)
        for _ in range(12):
            w.write(np.full((size[1], size[0], 3), 90, np.uint8))
        w.release()
        paths.append(str(tmp_path / f"{name}.avi"))

    def note(v1, v2):
        comp = fc.FastVideoComparator(v1, v2)
        comp.num_pairs = 2
        for pair in comp._extract_frame_pairs(comp._align_videos()):
            comp._compare_frame_pair(*pair)
        return measured_at_record(getattr(comp, "detail_size", None), getattr(comp, "detail_resized_from", None), reduced=True)

    m = note(paths[0], paths[1])
    assert m["detail"] == "1920x1080" and "left both at 1920x1080" in m["note"] and "enlarged" not in m["note"]
    assert note(paths[1], paths[2]) is None


def test_low_trust_threshold_is_unchanged():
    from config import DEFAULT_CONFIG
    assert DEFAULT_CONFIG.min_alignment_confidence == 0.75 and SmartSampler.IDENTITY_STRONG_MATCH == 0.90
