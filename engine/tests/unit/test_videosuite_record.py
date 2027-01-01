import json

import pytest

from videosuite.record import FACTS_VERSION, SCHEMA, new_record, record_id, validate_record
from vs_helpers import make_record


def test_new_record_is_valid_and_json_round_trips():
    rec = new_record(r"C:\media\Film (2024).mkv", size_bytes=123, mtime_ns=456)
    assert rec["schema"] == SCHEMA and rec["facts_version"] == FACTS_VERSION == 3
    assert validate_record(rec) == []
    assert json.loads(json.dumps(rec)) == rec
    assert rec["claims"]["claimed_resolution_weak"] is False and rec["source"]["tools"] == {}


def test_record_id_is_stable_and_depends_on_size_and_mtime():
    a = record_id(r"C:\a.mkv", 10, 20)
    assert a == record_id(r"C:\a.mkv", 10, 20)
    assert a != record_id(r"C:\a.mkv", 11, 20)
    assert a != record_id(r"C:\a.mkv", 10, 21)
    assert len(a) == 40


def test_validate_reports_missing_keys_and_bad_audio():
    rec = new_record("x.mkv")
    del rec["hdr"]
    del rec["facts_version"]
    rec["audio"] = [{"lang": "eng"}]
    problems = validate_record(rec)
    assert "missing key: hdr" in problems and "missing key: facts_version" in problems
    assert "audio[0] has no codec" in problems


def test_validate_rejects_non_objects_and_wrong_schema():
    assert validate_record([]) == ["record is not an object"]
    rec = new_record("x.mkv")
    rec["schema"] = "other/9"
    assert any("schema" in p for p in validate_record(rec))


@pytest.mark.parametrize("path, value, fragment", [
    (("container", "size_bytes"), "x", "container.size_bytes"),
    (("container", "size_bytes"), True, "container.size_bytes"),
    (("container", "size_bytes"), 1.5, "container.size_bytes"),
    (("container", "duration_s"), "7200", "container.duration_s"),
    (("video", "codec"), 5, "video.codec"),
    (("video", "width"), "3840", "video.width"),
    (("video", "fps"), float("nan"), "video.fps"),
    (("hdr", "formats"), "hdr10", "hdr.formats"),
    (("hdr", "formats"), [1], "hdr.formats"),
    (("hdr", "max_cll"), "1000", "hdr.max_cll"),
    (("hdr", "dolby_vision"), [], "hdr.dolby_vision"),
    (("source", "path"), None, "source.path"),
    (("verification", "trust_score"), "100", "verification.trust_score"),
    (("verification", "flags"), {}, "verification.flags"),
    (("claims",), [], "claims"),
    (("playback",), None, "playback"),
    (("facts_version",), "2", "facts_version"),
    (("id",), 5, "id"),
])
def test_validate_checks_field_types_and_reports_instead_of_raising(path, value, fragment):
    rec = make_record(audio=[("eac3", 6, "", False, "none")], subtitles=["subrip"])
    target = rec
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    problems = validate_record(rec)
    assert any(fragment in p for p in problems), problems


def test_validate_checks_track_fields_and_tolerates_garbage_anywhere():
    rec = make_record(audio=[("eac3", 6, "", False, "none")], subtitles=["subrip"])
    rec["audio"][0]["channels"] = "6"
    rec["audio"][0]["lossless"] = "no"
    rec["subtitles"][0]["lang"] = None
    problems = validate_record(rec)
    assert any("audio[0].channels" in p for p in problems) and any("audio[0].lossless" in p for p in problems)
    assert any("subtitles[0].lang" in p for p in problems)
    for key in ("source", "container", "video", "hdr", "audio", "subtitles", "claims", "verification", "playback", "pixel_results"):
        for junk in (None, 7, "x", [], {}):
            broken = make_record(subtitles=["subrip"])
            broken[key] = junk
            assert isinstance(validate_record(broken), list)                       # never raises
    assert validate_record(make_record(audio=[("eac3", 6, "", False, "none")], subtitles=["subrip"])) == []
    nested = make_record()
    nested["audio"] = ["x", 5, None]
    assert len(validate_record(nested)) == 3
