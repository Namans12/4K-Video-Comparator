"""QA round 2026-12-14, task D1: fact reading in Analyze (M01, M04, M05, M07, D6, D7)."""
from __future__ import annotations

import subprocess

import pytest

import analysis
import comparison
import hdr10plus_scan


# --- M04: sampled bitrate on a partial read ----------------------------------------------------

def _partial_bitrate(**kw):
    return analysis.get_bitrate_info(
        {"BitRate": "6434338", "Duration": "37.162"}, {"tags": {}},
        {"format": {"bit_rate": "30852"}},
        file_size_gb=13.69, duration_min=145.0, audio_total_kbps=768, **kw)


def test_partial_head_sample_rate_is_not_the_stream_rate():
    mbps, estimated = _partial_bitrate(partial=True)
    assert 11.0 < mbps < 12.5 and estimated is True
    assert 11.0 < analysis.get_bitrate_mbps(
        {"BitRate": "6434338"}, {"tags": {}}, {"format": {"bit_rate": "30852"}},
        file_size_gb=13.69, duration_min=145.0, audio_total_kbps=768, partial=True) < 12.5


def test_full_file_mediainfo_rate_is_unchanged():
    mbps, estimated = _partial_bitrate(partial=False)
    assert mbps == 6.43 and estimated is False


def test_partial_keeps_a_rate_the_container_states():
    mbps, estimated = analysis.get_bitrate_info(
        {"BitRate": "6434338"}, {"bit_rate": "24200000"}, None,
        file_size_gb=28.2, duration_min=155.0, audio_total_kbps=768, partial=True)
    assert mbps == 24.2 and estimated is False


# --- D7: neutral wording, no verdict on an estimate ---------------------------------------------

def _insight(bitrate, estimated):
    return analysis.build_insights(
        profile="None", layer_variant="", bitrate_mbps=bitrate, source="WEB", audio_details="EAC3",
        subtitle_count=0, tv_support_note="n/a", dovi_scan={}, confidence=80,
        bitrate_estimated=estimated)


def test_estimated_rate_gets_no_compression_verdict():
    summary, text = _insight(11.7, True)
    assert "compressed" not in text.lower() and "estimated from the file size" in text
    assert summary.startswith("WEB | DV None | about 11.70")


def test_measured_low_rate_keeps_a_tier_in_neutral_words():
    _summary, text = _insight(11.7, False)
    assert "compressed" not in text.lower() and "Lower bitrate tier" in text


# --- M05: the HDR10+ note depends on Dolby Vision support ----------------------------------------

def _heur(hdr, profile="None"):
    return analysis.tv_compatibility_heuristic(
        profile, profile, "Unknown", "Single-layer", "MP4", "HEVC Main 10", hdr_summary=hdr)


def test_dv_file_with_hdr10plus_does_not_claim_hdr10_fallback():
    note = _heur("Dolby Vision / SMPTE ST 2094 App 4 | HDR10 / HDR10+ Profile B", "8.1")["note"]
    assert "falls back" not in note and "plays the HDR10" not in note and "use the Dolby Vision layer" in note


def test_non_dv_hdr10plus_note_names_the_hdr10_layer():
    note = _heur("HDR10 / HDR10+ Profile B")["note"]
    assert "HDR10+ present in stream" in note and "HDR10 base layer" in note


# --- M07: hdr10plus_tool negative result and SDR video -------------------------------------------

def _fake_run(returncode, stderr):
    def run(args, timeout):
        return subprocess.CompletedProcess(args, returncode, stdout="", stderr=stderr)
    return run


def test_dynamic_metadata_message_is_a_clean_negative(monkeypatch):
    monkeypatch.setattr(hdr10plus_scan, "run_command",
                        _fake_run(1, "Error: File doesn't contain dynamic metadata"))
    assert hdr10plus_scan._scan_slice("tool", "slice.hevc") == {"frames": 0, "first_scene": None}


def test_other_tool_failures_still_fail(monkeypatch):
    monkeypatch.setattr(hdr10plus_scan, "run_command", _fake_run(1, "Error: broken pipe"))
    assert hdr10plus_scan._scan_slice("tool", "slice.hevc") is None


@pytest.mark.parametrize("mi,ff,expected", [
    ({"transfer_characteristics": "BT.709"}, None, True),
    (None, {"color_transfer": "bt709"}, True),
    ({"transfer_characteristics": "PQ"}, {"color_transfer": "smpte2084"}, False),
    ({}, {}, False),
    (None, None, False),
])
def test_explicit_sdr_needs_the_stream_to_say_so(mi, ff, expected):
    assert analysis.is_explicit_sdr(mi, ff) is expected


def test_sdr_video_is_not_scanned(monkeypatch):
    mi = {"media": {"track": [
        {"@type": "General", "Duration": "8700.65", "FileSize": "33554432", "Format": "Matroska"},
        {"@type": "Video", "Format": "HEVC", "transfer_characteristics": "BT.709",
         "BitRate": "6434338", "Duration": "37.162"},
    ]}}
    monkeypatch.setattr(analysis, "probe_metadata", lambda path: (mi, {"streams": [], "format": {}}))

    def boom(*a, **k):
        raise AssertionError("the HDR10+ scan must not run on SDR video")
    monkeypatch.setattr(hdr10plus_scan, "scan_hdr10_plus", boom)
    result = analysis._analyze_file_inner("nowhere.mkv", skip_dovi_scan=True,
                                          size_override_bytes=13_687_435_930)
    assert result["hdr10_plus_status"] == "not_applicable"
    assert result["hdr10_plus_confirmed"] is None   # unchanged for the legacy score
    # QA round 3 (N07): with no stream rate and no audio rate there is no honest video rate,
    # so none is made up (it used to become about 97 percent of the whole-file rate).
    assert result["bitrate_unknown"] is True and result["bitrate_estimated"] is False
    assert result["bitrate_mbps"] == 0.0
    report = next(r for r in result["tool_reports"] if r["name"] == "hdr10plus_tool")
    assert report["status"] == "ok" and "SDR" in report["headline"]


def test_genuine_scan_failure_is_shown_with_the_result():
    reports = analysis.build_tool_reports(
        {}, {}, {}, None, {}, "",
        hdr10_plus_scan={"status": "error", "headline": "HDR10+ scan inconclusive.", "details": []})
    r = next(r for r in reports if r["name"] == "hdr10plus_tool")
    assert r["status"] == "error" and "inconclusive" in r["headline"]


# --- M01 + D6: measurement first, name only as a labelled fallback --------------------------------

def _release(name, **analysis_kw):
    base = {"file": name, "tv_score": 80, "bitrate_mbps": 20.0, "audio_tracks": [{"atmos": False}],
            "has_atmos": False, "has_dtsx": False, "dv_profile": "None", "dv_tool": "mediainfo + ffprobe", "hdr": ""}
    base.update(analysis_kw)
    rel = comparison.enrich_release(base, display_name=name)
    return rel


def _row(release_list, label):
    matrix = comparison.build_comparison_matrix(release_list)
    return next(r for r in matrix["rows"] if r["label"] == label)["values"]


def test_verified_hdr10plus_shows_yes_even_if_the_name_does_not_say_it():
    rel = _release("Movie.2026.2160p.WEB-DL.DV.HDR.H.265-GRP.mkv",
                   hdr10_plus_confirmed=True, hdr10_plus_status="confirmed")
    assert _row([rel], "HDR10+") == ["Yes"]
    assert "HDR10+" in rel["badges"]


def test_mediainfo_hdr10plus_profile_b_is_a_yes():
    rel = _release("Movie.2026.2160p.WEB-DL.mkv", hdr="HDR10 / HDR10+ Profile B",
                   hdr10_plus_confirmed=None)
    assert _row([rel], "HDR10+") == ["Yes"]


def test_name_claiming_hdr10plus_is_no_when_the_scan_found_none():
    rel = _release("Movie.2026.2160p.WEB-DL.DV.HDR10+.mkv",
                   hdr10_plus_confirmed=False, hdr10_plus_status="negative")
    assert _row([rel], "HDR10+") == ["No"]
    assert "HDR10+" not in rel["badges"]


def test_unchecked_name_claim_is_labelled():
    rel = _release("Movie.2026.2160p.WEB-DL.DV.HDR10+.Atmos.mkv", hdr10_plus_confirmed=None,
                   dv_profile="Unknown", audio_tracks=[], has_atmos=False)
    assert _row([rel], "HDR10+") == [comparison.NAME_ONLY_YES]
    assert _row([rel], "Dolby Vision") == [comparison.NAME_ONLY_YES]
    assert _row([rel], "Atmos") == [comparison.NAME_ONLY_YES]
    assert "HDR10+ (name only)" in rel["badges"]


def test_measured_dv_atmos_and_dtsx_beat_the_name():
    rel = _release("Movie.2026.2160p.WEB-DL.mkv", dv_profile="8.1", has_atmos=True,
                   audio_tracks=[{"atmos": True}], has_dtsx=True)
    assert _row([rel], "Dolby Vision") == ["Yes"]
    assert _row([rel], "Atmos") == ["Yes"]
    assert _row([rel], "DTS:X") == ["Yes"]
    assert {"DV", "Atmos", "DTS:X"} <= set(rel["badges"])


def test_measured_no_dv_beats_a_name_claim():
    rel = _release("Movie.DV.mkv", dv_profile="None")
    assert _row([rel], "Dolby Vision") == ["No"]


def test_bitrate_row_marks_an_estimate():
    rel = _release("Movie.mkv", bitrate_estimated=True, bitrate_mbps=11.7)
    assert _row([rel], "Bitrate") == ["about 11.7 Mbps (estimated)"]


def test_winner_reasons_come_from_the_measurement_and_use_the_dv_note():
    best = _release("A.2026.2160p.WEB-DL.mkv", tv_score=90, dv_profile="8.1",
                    tv_profile_supported="Yes", hdr10_plus_confirmed=True,
                    hdr10_plus_status="confirmed", hdr="Dolby Vision | HDR10+")
    other = _release("B.2026.2160p.WEB-DL.DV.HDR10+.mkv", tv_score=70, dv_profile="None",
                     hdr10_plus_confirmed=False, hdr10_plus_status="negative")
    reasons = comparison.pick_winner([best, other])["reasons"]
    text = " ".join(reasons)
    assert "fall back" not in text and "falls back" not in text
    assert "use the Dolby Vision layer" in text
    assert "Only release with Dolby Vision." in reasons


def test_winner_name_only_claim_is_labelled():
    best = _release("A.2026.DV.mkv", tv_score=90, dv_profile="Unknown")
    other = _release("B.2026.mkv", tv_score=70, dv_profile="Unknown")
    reasons = comparison.pick_winner([best, other])["reasons"]
    assert any("not checked" in r and "Dolby Vision" in r for r in reasons)


def test_a_stated_rate_above_the_whole_files_rate_is_a_wrong_label():
    # The Sixth Sense, GalaxyRG: the label says 22.86 Mbps, the whole file has 3.0
    mbps, estimated = analysis.get_bitrate_info(
        {"BitRate": "22857601"}, {"tags": {"BPS": "22857601"}}, None,
        file_size_gb=2.42, duration_min=107.39, audio_total_kbps=384)
    assert estimated and 2.5 < mbps < 2.7
