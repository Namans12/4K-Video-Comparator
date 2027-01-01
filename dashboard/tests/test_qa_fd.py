"""QA round 2026-12-14, task FD: review fixes M-4, L-6, L-7, L-9 and the rank-row issues contract."""
from __future__ import annotations

import pytest

import comparison
import magnet
import hdr10plus_scan  # noqa: F401  (import check only)


def test_m4_magnet_sizes_are_decimal_gb():
    # 210 GB (decimal) is 279 GiB: the message must say 300.00 GB, never the binary number.
    reasons = magnet._classify_file("Movie.2026.2160p.mkv", 300_000_000_000)["reasons"]
    assert any("300.00 GB" in r for r in reasons)
    assert not any("279" in r for r in reasons)


def test_m4_no_binary_gb_left_in_magnet_messages():
    source = open(magnet.__file__, encoding="utf-8").read()
    assert "1024**3:.2f} GB" not in source and "1024**3:.1f} GB" not in source


def test_l6_name_only_hdr_badges_are_labelled():
    intel = {"hdr10": True}
    measured_sdr = comparison.resolved_badges(intel, {"hdr": "SDR", "dv_tool": "mediainfo"})
    assert "HDR10 (name only)" in measured_sdr
    measured_hdr = comparison.resolved_badges(intel, {"hdr": "HDR10 / SMPTE ST 2084", "dv_tool": "mediainfo"})
    assert "HDR10" in measured_hdr and "HDR10 (name only)" not in measured_hdr
    assert "HDR (name only)" in comparison.resolved_badges({"hdr_generic": True}, {"hdr": "SDR"})


def test_l7_dolby_vision_no_needs_a_real_read():
    release = lambda tool: {"analysis": {"dv_profile": "None", "dv_tool": tool}, "intel": {"dolby_vision": True}}
    assert comparison.feature_state(release("mediainfo + ffprobe"), "dolby_vision") == (False, "measured")
    assert comparison.feature_state(release("unknown"), "dolby_vision") == (True, "name")
    assert comparison.feature_state({"analysis": {"dv_profile": "None"}, "intel": {}}, "dolby_vision") == (None, "name")


def test_l9_a_real_parse_error_mentioning_metadata_is_not_a_clean_negative():
    import inspect
    text = inspect.getsource(hdr10plus_scan)
    assert 'doesn\'t contain dynamic metadata' in text
    assert '"dynamic metadata" in stderr' not in text


def test_rank_rows_may_carry_an_issues_list_but_it_must_be_a_list():
    import copy
    import json
    from pathlib import Path
    from suite_client import SuiteError, parse_document
    doc = json.loads(Path(__file__).parent.joinpath("fixtures", "suite", "rank.json").read_text(encoding="utf-8"))
    device = next(d for d in doc["devices"].values() if d["ranking"])
    device["ranking"][0]["issues"] = [{"code": "fat32_limit", "severity": "warn", "message": "m", "confidence": "official"}]
    parse_document("rank", json.dumps(doc).encode())
    bad = copy.deepcopy(doc)
    next(d for d in bad["devices"].values() if d["ranking"])["ranking"][0]["issues"] = "nope"
    with pytest.raises(SuiteError):
        parse_document("rank", json.dumps(bad).encode())
