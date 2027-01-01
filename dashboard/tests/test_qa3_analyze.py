"""QA round 3 (2026-12-16), task D3: Analyze wording and facts (N07, M05 legacy text, N11 periods).

Pure-function tests: no HTTP and no real tools. The bitrate examples use the rates of three
real files (read from their ffprobe data) only as test inputs.
"""
from __future__ import annotations

import pytest

import analysis
import hdr10plus_scan


# --- N07: a missing video bitrate never becomes the whole-file rate ------------------------------

WHOLE_FILE_BYTES = 13_687_435_930          # about 12.6 Mbps over 145 min
DURATION_MIN = 145.0


def test_unknown_audio_gives_no_video_bitrate_estimate():
    # Old: whole-file rate times 0.97 (about 12.2 Mbps), as if it were the video rate.
    assert analysis.estimate_video_bitrate_mbps(WHOLE_FILE_BYTES, DURATION_MIN, 0.0) is None


def test_known_audio_still_gives_an_estimate():
    mbps = analysis.estimate_video_bitrate_mbps(WHOLE_FILE_BYTES, DURATION_MIN, 768.0)
    assert 11.0 < mbps < 12.0


def test_magnet_probe_without_any_rate_reports_not_read():
    # Partial probe, no stream rate, audio rate unknown: nothing real is known about the video rate.
    mbps, estimated = analysis.get_bitrate_info(
        {"Duration": "37.162"}, {"tags": {}}, {"format": {"bit_rate": "30852"}},
        file_size_gb=13.69, duration_min=145.0, audio_total_kbps=0.0, partial=True)
    assert mbps == 0.0 and estimated is False


def test_complete_file_container_rate_is_labelled_as_an_estimate():
    # Container (whole-file) rate used because the video stream states none: say so.
    mbps, estimated = analysis.get_bitrate_info(
        None, {"tags": {}}, {"format": {"bit_rate": "24975508"}},
        file_size_gb=28.2, duration_min=150.0, audio_total_kbps=768.0, partial=False)
    assert mbps == 24.98 and estimated is True


def test_stream_rate_stays_a_measured_value():
    mbps, estimated = analysis.get_bitrate_info(
        None, {"bit_rate": "24200657"}, {"format": {"bit_rate": "25942419"}},
        file_size_gb=28.2, duration_min=150.0, audio_total_kbps=1728.0, partial=False)
    assert mbps == 24.2 and estimated is False


def test_not_read_bitrate_gets_no_verdict_and_no_fake_number():
    summary, text = analysis.build_insights(
        profile="None", layer_variant="", bitrate_mbps=0.0, source="WEB", audio_details="EAC3",
        subtitle_count=0, tv_support_note="n/a", dovi_scan={}, confidence=80)
    low = text.lower()
    assert "tier" not in low and "compressed" not in low
    assert "video bitrate could not be read" in low
    assert "0.00" not in summary and "bitrate not read" in summary


def test_analysis_result_flags_an_unread_bitrate(monkeypatch):
    mi = {"media": {"track": [
        {"@type": "General", "Duration": "8700.65", "FileSize": "33554432", "Format": "Matroska"},
        {"@type": "Video", "Format": "HEVC", "transfer_characteristics": "BT.709", "Duration": "37.162"},
    ]}}
    monkeypatch.setattr(analysis, "probe_metadata", lambda path: (mi, {"streams": [], "format": {}}))
    result = analysis._analyze_file_inner("nowhere.mkv", skip_dovi_scan=True,
                                          size_override_bytes=13_687_435_930)
    assert result["bitrate_mbps"] == 0.0
    assert result["bitrate_unknown"] is True and result["bitrate_estimated"] is False
    assert "tier" not in result["insights"].lower()


# --- N07: honest coverage of the HDR10+ scan ----------------------------------------------------

def _fake_tools(monkeypatch, frames_by_slice, positions):
    monkeypatch.setattr(hdr10plus_scan, "resolve_tool", lambda name: "tool")
    monkeypatch.setattr(hdr10plus_scan, "_resolve_hdr10plus_tool", lambda: "tool")
    monkeypatch.setattr(hdr10plus_scan, "_build_slice_positions", lambda size, dur: positions)
    monkeypatch.setattr(hdr10plus_scan, "_extract_slice", lambda *a: True)
    queue = list(frames_by_slice)
    monkeypatch.setattr(hdr10plus_scan, "_scan_slice",
                        lambda *a: {"frames": queue.pop(0), "first_scene": None})


def test_hdr10plus_single_slice_says_the_rest_was_not_scanned(monkeypatch):
    _fake_tools(monkeypatch, [500], [("head", 0.0)])
    result = hdr10plus_scan.scan_hdr10_plus("x.mkv", duration_seconds=8700.0)
    text = " ".join(result["details"]).lower()
    assert result["status"] == "confirmed"
    assert "not scanned" in text and "500" in text
    assert result["stop_reason"] == "first_match"
    assert result["slices_planned"] == 1 and result["slices_scanned"] == 1


def test_hdr10plus_negative_names_the_limited_sample(monkeypatch):
    _fake_tools(monkeypatch, [0], [("head", 0.0)])
    result = hdr10plus_scan.scan_hdr10_plus("x.mkv", duration_seconds=8700.0)
    text = " ".join(result["details"]).lower()
    assert result["status"] == "negative"
    assert "not scanned" in text
    assert result["stop_reason"] == "all_planned_scanned"


def test_hdr10plus_multi_slice_match_keeps_its_stop_reason(monkeypatch):
    _fake_tools(monkeypatch, [0, 120], [("head", 0.0), ("mid-1", 900.0), ("tail", 8000.0)])
    result = hdr10plus_scan.scan_hdr10_plus("x.mkv", duration_seconds=8700.0)
    assert result["status"] == "confirmed" and result["stop_reason"] == "first_match"
    assert result["slices_planned"] == 3 and result["slices_scanned"] == 2


# --- N07: scopes of light levels are named ------------------------------------------------------

def test_signal_facts_label_the_rpu_light_level_with_its_sample():
    dv = {"profile": "8.1", "layer_variant": "", "bl": "Yes", "el": "No", "rpu": "Yes"}
    scan = {"status": "partial", "summary": {"frames": 30, "rpu_content_light_level": "100.10 / 10.05"}}
    facts = {f["label"]: f["value"] for f in analysis.build_signal_facts(dv, scan)}
    label = next(k for k in facts if "light" in k.lower())
    assert "first 30 frames" in label.lower() and facts[label] == "100.10 / 10.05"
    coverage = next(v for k, v in facts.items() if "coverage" in k.lower())
    assert "first 30 frames" in coverage and "not the whole film" in coverage


def test_media_facts_label_container_light_levels_as_container_values():
    vt = {"MaxCLL": "705", "MaxFALL": "336"}
    facts = analysis.build_media_facts(
        {"FileSize": "33554432"}, vt, None, None, "EAC3", 0, 10, "MKV",
        {"container_compatibility": "Good"})
    row = next(f for f in facts if "light" in f["label"].lower())
    assert "container" in row["label"].lower()
    assert row["value"] == "MaxCLL 705 nits / MaxFALL 336 nits"
    assert "measured" in row["label"].lower() or "not measured" in row["label"].lower()


# --- M05 (legacy text): file capability, player support and fallback are not one claim -----------

@pytest.mark.parametrize("profile", ["8.1", "8.4", "5", "8.2", "8"])
def test_legacy_tv_note_does_not_promise_dolby_vision(profile):
    tv = analysis.tv_compatibility_heuristic(profile, profile, "No", "", "MKV", "HEVC")
    note = tv["note"].lower()
    for banned in ("best native", "works great", "excellent on this tv", "likely works"):
        assert banned not in note
    assert "not confirmed" in note


def test_legacy_8_1_note_explains_the_hdr10_fallback():
    tv = analysis.tv_compatibility_heuristic("8.1", "8.1", "No", "", "MKV", "HEVC")
    assert "hdr10 base layer" in tv["note"].lower() and "if not" in tv["note"].lower()


def test_legacy_recommendation_has_no_native_dv_claim():
    tv = analysis.tv_compatibility_heuristic("8.1", "8.1", "No", "", "MKV", "HEVC")
    text = analysis.build_recommendation(70, 60, 60, tv, "8.1", "", container_short="MP4")
    assert "native DV" not in text and "Dolby Vision profile 8.1" in text


def test_hdr10plus_note_does_not_promise_dolby_vision():
    note = analysis.hdr10plus_note("Yes")
    assert "shows Dolby Vision" not in note
    assert "not confirmed" in note.lower()


def test_legacy_dv_scores_are_unchanged():
    # Frozen legacy scoring: the wording fix must not move a single number.
    assert analysis.BRAVIA_8_II["dv_tv_score"] == {
        "8.1": 35, "8.4": 32, "5": 30, "8.x": 27, "8.2": 25,
        "7-MEL": 30, "7-FEL": 22, "7": 26, "4": 15, "None": 0,
        "HDR10": 26, "HLG": 22, "SDR": 10,
    }
    assert {k: v[0] for k, v in analysis.BRAVIA_8_II["dv_support"].items()} == {
        "8.1": "Yes", "8.4": "Yes", "5": "Yes", "8.2": "Yes", "8.x": "Yes",
        "7": "Partial", "4": "Limited", "None": "No"}


# --- N11: no doubled periods in the evidence text -----------------------------------------------

@pytest.mark.parametrize("variant,reason", [
    ("FEL", "dovi_tool reports FEL."), ("MEL", analysis.FILENAME_HINT_REASON), ("", ""),
])
@pytest.mark.parametrize("estimated", [False, True])
def test_insights_never_double_a_period(variant, reason, estimated):
    _s, text = analysis.build_insights(
        profile="7" if variant else "None", layer_variant=variant, bitrate_mbps=11.7, source="WEB",
        audio_details="EAC3", subtitle_count=2, tv_support_note="Works. With a note.",
        dovi_scan={"status": "partial", "summary": {"frames": 30}}, confidence=70,
        layer_reason=reason, bitrate_estimated=estimated)
    assert ".." not in text and ". ." not in text
    assert "—" not in text and "–" not in text
    assert text.endswith(".")


# --- DF I1: an unread video bitrate never wins or loses a bitrate comparison --------------------
# Review scenario: 24.2 Mbps against a magnet whose video bitrate was not read (0.0 with bitrate_unknown).

import comparison  # noqa: E402

UNREAD = {"bitrate_mbps": 0.0, "bitrate_unknown": True, "bitrate_estimated": False}


def _release(name, **kw):
    base = {"file": name, "tv_score": 80, "bitrate_mbps": 24.2, "audio_tracks": [{"atmos": False}], "has_atmos": False,
            "has_dtsx": False, "dv_profile": "None", "dv_tool": "mediainfo + ffprobe", "hdr": ""}
    base.update(kw)
    return comparison.enrich_release(base, display_name=name)


def test_unread_bitrate_gives_no_higher_bitrate_reason():
    known, unread = _release("Movie.2160p.WEB-DL.A.mkv"), _release("Movie.2160p.WEB-DL.B.mkv", **UNREAD)
    for order in ([known, unread], [unread, known]):
        reasons = comparison.pick_winner(order)["reasons"]
        assert not any("bitrate" in r.lower() for r in reasons), reasons
        assert not any("0.0 Mbps" in r for r in reasons), reasons


def test_unread_bitrate_does_not_decide_the_winner():
    # Everything else equal: the order of the input decides, never the missing rate.
    known, unread = _release("Movie.2160p.WEB-DL.A.mkv"), _release("Movie.2160p.WEB-DL.B.mkv", **UNREAD)
    assert comparison.pick_winner([unread, known])["winner_index"] == 0
    assert comparison.pick_winner([known, unread])["winner_index"] == 0


def _bitrate_row(releases):
    return next(r for r in comparison.build_comparison_matrix(releases)["rows"] if r["label"] == "Bitrate")


def test_unread_bitrate_never_wins_or_loses_the_bitrate_row():
    known, unread = _release("Movie.2160p.WEB-DL.A.mkv"), _release("Movie.2160p.WEB-DL.B.mkv", **UNREAD)
    row = _bitrate_row([known, unread])
    assert row["highlight"] is None
    assert row["values"] == ["24.2 Mbps", "not read"]
    # two read rates still compare; the unread one is left out of the comparison
    third = _release("Movie.2160p.WEB-DL.C.mkv", bitrate_mbps=30.0)
    row = _bitrate_row([known, unread, third])
    assert row["highlight"] == 2 and row["values"][1] == "not read"


def test_release_blurb_says_not_read_instead_of_zero():
    text = comparison.build_release_recommendation(_release("Movie.2160p.WEB-DL.B.mkv", **UNREAD))
    assert "0.0 Mbps" not in text and "video bitrate not read" in text
    # an old saved result with 0 and no flag is the same: nothing was read
    old = _release("Movie.2160p.WEB-DL.B.mkv", bitrate_mbps=0)
    assert "0.0 Mbps" not in comparison.build_release_recommendation(old)


# --- DF I2 (M05, Analyze): the TV line never says a plain "Yes" for a Dolby Vision path that is not confirmed -----

def test_tv_line_says_dolby_vision_is_expected_not_a_plain_yes():
    text = analysis.tv_playback_text({"profile_supported": "Yes", "el_usable": "No", "container_compatibility": "Compatible"})
    assert not text.startswith("Yes")
    assert text.startswith("Dolby Vision expected (not confirmed)")
    assert text.endswith("| EL No | Compatible")
    # the other answers keep their words
    assert analysis.tv_playback_text({"profile_supported": "No", "el_usable": "No", "container_compatibility": "Compatible"}) == "No | EL No | Compatible"
