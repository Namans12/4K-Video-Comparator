"""Playback compatibility against the read-only snapshot frozen before Plan 4A."""

from copy import deepcopy
import json
from pathlib import Path

from videosuite.device_profile import get_player, load_profiles
from videosuite.facts import build_record
from videosuite.playback import evaluate
from videosuite.record import FACTS_VERSION, validate_record


# The only differences the owner approved since (2026-12-28); every other row and field must be identical to the frozen file.
#  - subtitles nobody tested no longer lower the score (+5) or widen its range (item 22)
#  - Dolby Vision profile 7 does not open on the TV's own player (item 11)
#  - many subtitle tracks no longer widen the range (item 6)
_UNTESTED = {"subtitles_unverified"}
APPROVED = {     # (file, device, player): (score, range, verdict, evidence, issues gone, issues new); None = as frozen
    ("sdr_h264_ac3", "vivobook_pro_16x", "windows_player"): (70.0, [55.0, 85.0], None, "inferred", set(), _UNTESTED),
    ("dv7_truehd_compat", "vivobook_pro_16x", "windows_player"): (54.0, [39.0, 69.0], None, None, set(), _UNTESTED),
    ("av1_opus", "galaxy_tab_s9_ultra", "vlc"): (82.0, [67.0, 97.0], None, "inferred", set(), _UNTESTED),
    ("av1_opus", "galaxy_tab_s9_ultra", "samsung_video"): (70.8, [55.8, 85.8], None, None, set(), _UNTESTED),
    ("av1_opus", "sony_bravia_8_ii", "just_player"): (70.8, [55.8, 85.8], None, None, set(), _UNTESTED),
    ("av1_opus", "vivobook_pro_16x", "windows_player"): (58.8, [43.8, 73.8], None, None, set(), _UNTESTED),
    ("pgs_only_subs", "galaxy_tab_s9_ultra", "vlc"): (88.0, [73.0, 100.0], None, "inferred", set(), _UNTESTED),
    ("pgs_only_subs", "galaxy_tab_s9_ultra", "samsung_video"): (76.0, [61.0, 91.0], None, None, set(), _UNTESTED),
    ("pgs_only_subs", "sony_bravia_8_ii", "just_player"): (88.0, [73.0, 100.0], None, "inferred", set(), _UNTESTED),
    ("pgs_only_subs", "vivobook_pro_16x", "windows_player"): (55.2, [40.2, 70.2], None, None, set(), _UNTESTED),
    ("many_subs", "vivobook_pro_16x", "windows_player"): (55.2, [40.2, 70.2], None, None, set(), _UNTESTED),
    ("many_subs", "sony_bravia_8_ii", "builtin_usb"): (None, [88.0, 88.0], None, "reviewed", {"many_subtitle_tracks", "unverified_path"}, set()),
    ("dv7_truehd_compat", "sony_bravia_8_ii", "builtin_usb"): (58.0, [58.0, 58.0], "WONT_PLAY", "owner", {"hdr_downgrade", "unverified_path"}, {"hdr_wont_open"}),
}


def _same_as_frozen(result, row):
    """The frozen result, with exactly the approved differences of this row (and no fewer)."""
    where = (row["fixture"].rsplit("\\", 1)[-1], row["device"], row["player"])
    if where not in APPROVED:
        assert result == row["result"], where
        return
    score, spread, verdict, evidence, gone, new = APPROVED[where]
    wanted = deepcopy(row["result"])
    for key, value in (("score", score), ("score_range", spread), ("verdict", verdict), ("evidence", evidence)):
        if value is not None:
            assert wanted[key] != value, (where, key)
            wanted[key] = value
    if "hdr_wont_open" in new:
        wanted["effective_hdr"] = "nothing: the file does not open"
    assert {i["code"] for i in wanted["issues"]} - gone | new == {i["code"] for i in result["issues"]}, where
    # the "least certain rule" line names another rule once the subtitles no longer count; every other line is the frozen one
    moved = gone | new | ({"unverified_path"} if evidence else set())
    assert [i for i in result["issues"] if i["code"] not in moved] == [i for i in wanted["issues"] if i["code"] not in moved], where
    result, wanted = dict(result, issues=None), dict(wanted, issues=None)
    assert result == wanted, where


def test_scores_unchanged_without_new_modes():
    fixture = Path(__file__).parent / "fixtures" / "videosuite_scores_before_plan4a.json"
    snapshot = json.loads(fixture.read_text(encoding="utf-8"))
    assert snapshot["schema"] == "videosuite-scores-snapshot/1"
    records = {record["source"]["path"]: record for record in snapshot["inputs"]}
    profiles = load_profiles()
    assert len(snapshot["rows"]) == 56
    for row in snapshot["rows"]:
        profile = profiles[row["device"]]
        # C0's generator froze every row with exFAT and English selected.
        result = evaluate(records[row["fixture"]], profile, get_player(profile, row["player"]),
                          usb_filesystem="exfat", lang="eng")
        _same_as_frozen(result, row)


def test_scores_unchanged_with_an_explicit_best_track_selection():
    # C4 gives the Sony players an inferred "best" rule; R2 says explicit "best" equals an absent section (no evidence).
    fixture = Path(__file__).parent / "fixtures" / "videosuite_scores_before_plan4a.json"
    snapshot = json.loads(fixture.read_text(encoding="utf-8"))
    records = {record["source"]["path"]: record for record in snapshot["inputs"]}
    profiles = load_profiles()
    for profile in profiles.values():
        for player in profile["players"]:
            player["behaviour"] = {"audio_track_selection": {"value": "best", "conf": "inferred",
                                                             "note": "assumed (untested)", "src": "inference"}}
    for row in snapshot["rows"]:
        profile = profiles[row["device"]]
        result = evaluate(records[row["fixture"]], profile, get_player(profile, row["player"]),
                          usb_filesystem="exfat", lang="eng")
        _same_as_frozen(result, row)


def test_decode_objects_keeps_built_record_keys_and_facts_version(tmp_path):
    path = tmp_path / "synthetic.mkv"
    path.write_bytes(b"synthetic probe input")
    probe = {"format_name": "matroska", "duration": 10.0,
             "video": [{"index": 0, "codec": "h264", "width": 1920, "height": 1080, "fps": 24.0}],
             "audio": [{"index": 1, "codec": "eac3", "channels": 6, "language": "eng",
                        "profile": "Dolby Digital Plus + Dolby Atmos", "default": True}], "subtitle": []}
    record = build_record(str(path), probe_fn=lambda _: probe)
    snapshot = json.loads((Path(__file__).parent / "fixtures" / "videosuite_scores_before_plan4a.json").read_text(encoding="utf-8"))
    frozen = snapshot["inputs"][0]
    assert record.keys() == frozen.keys()
    for section in ("source", "container", "video", "hdr", "claims", "verification"):
        assert record[section].keys() == frozen[section].keys()
    assert record["audio"][0].keys() == frozen["audio"][0].keys()
    # The frozen fixture is history (facts version 2); QA round 2026-12-14 moved the live version to 3 (video bitrate is never the container total).
    assert frozen["facts_version"] == 2
    assert record["facts_version"] == FACTS_VERSION == 3
    assert validate_record(record) == []
    before = deepcopy(record)
    profile = load_profiles()["sony_bravia_8_ii"]
    get_player(profile)["audio"]["eac3"]["mode"] = "decode_objects"
    assert evaluate(record, profile)["effective_audio"] == "EAC3 6ch (Atmos objects)"
    assert record == before
