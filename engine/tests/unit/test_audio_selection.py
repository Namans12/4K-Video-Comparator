"""Audio selection for the best-of-breed remux: deterministic, order independent, no pointless cross-file picks."""

import itertools
import json

import pytest

import audio_analyzer as aa
import remux_planner as rp

A = r"C:\x\a.mkv"
B = r"C:\x\b.mkv"


def _track(score, channels=6, bitrate=768, idx=1, reasons=None):
    return {"stream_index": idx, "language": "eng", "codec": "eac3", "channels": channels, "score": score,
            "reasons": reasons or [], "analysis": {"bitrate_kbps": bitrate, "is_lossless": False}}


def test_identical_tracks_stay_with_the_video_winner_in_either_order():
    for order in itertools.permutations([(A, _track(42.0)), (B, _track(42.0))]):
        for video_file in (A, B):
            path, _tr, why = aa._pick_best_track(list(order), prefer_file=video_file)
            assert path == video_file, "equal audio must stay with the picture, whatever the argument order"
            assert "best measured audio" in why


def test_clearly_better_track_in_the_other_file_wins():
    entries = [(A, _track(42.0)), (B, _track(60.0))]
    path, _tr, why = aa._pick_best_track(entries, prefer_file=A)
    assert path == B and "highest measured audio score" in why


def test_track_within_the_margin_is_not_worth_a_cross_file_remux():
    entries = [(A, _track(57.0)), (B, _track(59.5))]
    path, _tr, why = aa._pick_best_track(entries, prefer_file=A)
    assert path == A and "not worth a cross-file remux" in why


def test_without_a_preferred_file_the_choice_is_order_independent():
    results = set()
    for order in itertools.permutations([(A, _track(42.0)), (B, _track(42.0))]):
        results.add(aa._pick_best_track(list(order), prefer_file=None)[0])
    assert len(results) == 1


def test_ties_prefer_the_richer_track_before_the_path():
    entries = [(A, _track(42.0, channels=2, bitrate=256)), (B, _track(42.0, channels=6, bitrate=640))]
    assert aa._pick_best_track(entries, prefer_file=None)[0] == B


# ------------------------------------------------------------------ planner

def _probe(path, nb_frames=2400):
    return {"path": path, "duration": 100.0, "start_time": 0.0, "size": 1,
            "video": [{"index": 0, "codec": "hevc", "width": 3840, "height": 2160, "fps": 24.0,
                       "nb_frames": nb_frames, "start_time": 0.0, "language": "", "title": "", "bitrate_kbps": 20000}],
            "audio": [{"index": 1, "codec": "eac3", "language": "eng", "channels": 6, "bitrate_kbps": 640,
                       "start_time": 0.0, "title": ""}],
            "subtitle": [], "attachments": []}


def _plan(monkeypatch, pick_file):
    probes = {A: _probe(A), B: _probe(B)}
    monkeypatch.setattr(rp, "probe_file", lambda p: json.loads(json.dumps(probes[p])))
    monkeypatch.setattr(rp, "count_video_packets", lambda path, idx, **kw: None)
    monkeypatch.setattr(rp, "find_ffmpeg", lambda *a, **k: r"C:\ff\ffmpeg.exe")
    monkeypatch.setattr(rp, "find_ffprobe", lambda *a, **k: r"C:\ff\ffprobe.exe")
    best = {"eng": {"file": pick_file, "stream_index": 1, "codec": "eac3", "channels": 6, "score": 42.0,
                    "reasons": ["evidence of a lossy->lossy transcode chain"],
                    "why_selected": "the video file's own track is the best measured audio (score 42.0); no other file is better"}}
    return rp.build_remux_plan([A, B], 1, audio_best_per_language=best, preferred_languages=["eng"],
                               include_subtitles=False)


def test_audio_in_the_winners_own_file_means_no_remux(monkeypatch):
    plan = _plan(monkeypatch, pick_file=B)
    assert plan.needed is False and "no remux needed" in plan.skip_reason


def test_reason_explains_the_choice_and_lists_defects_separately(monkeypatch):
    plan = _plan(monkeypatch, pick_file=A)            # audio from the other file
    reason = plan.audio[0].reason
    assert reason.startswith("the video file's own track is the best measured audio")
    assert "measured: evidence of a lossy->lossy transcode chain" in reason


# ------------------------------------------------------------------ Dolby Atmos beds are not judged on bandwidth
def _eac3(atmos):
    a = aa.AudioTrackAnalysis(file_path="x.mkv", stream_index=1, codec="eac3", channels=6, bitrate_kbps=768,
                              atmos=atmos, spectral_cutoff=16350.0, loudness_range=9.5, true_peak=-11.0)
    aa._derive_flags(a)
    return a


def test_a_16_khz_cutoff_marks_plain_eac3_as_a_transcode_but_not_an_atmos_stream():
    plain, atmos = _eac3(False), _eac3(True)
    assert plain.transcode_suspect is True
    assert atmos.transcode_suspect is False
    assert any("Dolby Atmos" in n and "5.1 bed" in n for n in atmos.notes)


def test_atmos_beds_get_no_bandwidth_bonus_or_penalty_in_the_score():
    s_plain, _ = aa._track_quality_score(_eac3(False))
    s_atmos, why = aa._track_quality_score(_eac3(True))
    assert s_atmos > s_plain                              # no transcode penalty
    assert not any("bandwidth" in w for w in why)


def _plain_960(cutoff=18500.0):
    a = aa.AudioTrackAnalysis(file_path="x.mkv", stream_index=2, codec="eac3", channels=6, bitrate_kbps=960,
                              atmos=False, spectral_cutoff=cutoff, loudness_range=9.5, true_peak=-11.0)
    aa._derive_flags(a)
    return a


def test_an_atmos_track_outscores_a_plain_5_1_track_of_the_same_codec_even_at_a_higher_bitrate():
    """Real case: Atmos E-AC-3 768 kb/s next to a plain E-AC-3 5.1 960 kb/s that earns a bandwidth credit."""
    s_atmos, _ = aa._track_quality_score(_eac3(True))
    for cutoff in (18500.0, 20500.0):
        s_plain, _ = aa._track_quality_score(_plain_960(cutoff))
        assert s_atmos > s_plain


def test_a_gap_equal_to_the_tie_margin_is_a_tie_in_the_overall_verdict(monkeypatch):
    """The file-level verdict and the per-track pick must use the same boundary (was < 3.0 vs <= 3.0)."""
    def fake(path, total_duration=None, languages=None):
        a = _eac3(False) if path == A else _plain_960()
        a.file_path, a.language = path, "eng"
        return [a]
    monkeypatch.setattr(aa, "analyze_file_audio", fake)
    monkeypatch.setattr(aa, "_track_quality_score",
                        lambda t: ((57.0 if t.file_path == A else 60.0), []))
    res = aa.compare_audio([A, B], preferred_languages=["eng"], prefer_file=A)
    assert res.winner == "tie"
    assert res.best_track_per_language["eng"]["file"] == A


def test_probe_reports_the_stream_profile(monkeypatch):
    out = json.dumps({"streams": [{"index": 1, "codec_name": "eac3", "profile": "Dolby Digital Plus + Dolby Atmos",
                                   "channels": 6, "bit_rate": "768000", "tags": {"language": "eng"}}]})
    monkeypatch.setattr(aa, "_run", lambda cmd, timeout=600: (0, out))
    streams = aa.probe_audio_streams("x.mkv")
    assert streams[0]["profile"].endswith("Atmos")
    assert "atmos" in streams[0]["profile"].lower()
