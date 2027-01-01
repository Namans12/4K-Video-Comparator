"""QA round 4: P7 (shared first place), R1 (short names), m-b, B1 (--probed-bytes)."""
import json

import pytest

from videosuite import cli, pixel
from videosuite.fusion import fuse
from videosuite.ranking import pair_from_report, rank_quality
from test_qa3_ranking_picture_tie import archived_items, comparison
from test_videosuite_cli import REAL_NAME, REAL_SIZE, _builder, _partial_file, _partial_record

A, B = "a", "b"
SIZES = {A: 6_490, B: 3_450}


def tie(basis, wins=(1, 0, 8)):
    return pair_from_report(comparison("tie", "weighted_scoring", 49.5, 48.3, cls="tie", confidence_basis=basis, picture_leader="tie",
                                       video1_wins=wins[0], video2_wins=wins[1], ties=wins[2], confidence_score=0.0))


def ranked(basis, wins=(1, 0, 8)):
    pairs = [(A, B, tie(basis, wins))]
    return rank_quality([A, B], pairs, SIZES), pairs


@pytest.mark.parametrize("basis,reason", [("picture_uncertain", "uncertain"), ("picture_balanced", "balanced")])
def test_no_lead_tie_shares_first_place(basis, reason):
    """test_uncertain_tie_shares_first_place and test_balanced_tie_shares_first_place of RC-E."""
    rows, pairs = ranked(basis)
    assert [r["rank"] for r in rows] == [1, 1] and all(r["shared_rank"] is True for r in rows)
    assert {r["order_basis"] for r in rows} == {"no clear pick: listed smaller first"}
    assert [r["id"] for r in rows] == [B, A]
    from videosuite.ranking import no_clear_pick
    assert no_clear_pick(rows, pairs) == {"reason": reason, "ids": [B, A]}


def test_same_picture_keeps_smaller_file_first_and_names_it():
    rows, pairs = ranked("picture_same", (0, 0, 9))
    assert [(r["id"], r["rank"], r["shared_rank"]) for r in rows] == [(B, 1, False), (A, 2, False)]
    assert {r["order_basis"] for r in rows} == {"same picture: smaller file first"}
    from videosuite.ranking import no_clear_pick
    assert no_clear_pick(rows, pairs) is None


def test_measured_order_unchanged():
    """The archived trio keeps today's order and its separate places; only the new keys are added."""
    rows = rank_quality(["BYNDR", "BTM", "ETHEL"], archived_items(), {"BYNDR": 3, "BTM": 2, "ETHEL": 1})
    assert [(r["id"], r["rank"]) for r in rows] == [("BYNDR", 1), ("BTM", 2), ("ETHEL", 3)]
    assert not any(r["shared_rank"] for r in rows) and all(r["order_basis"] in ("measured", "rule") for r in rows)


def test_a_measured_win_is_never_shared():
    pair = pair_from_report(comparison("video1", "weighted_scoring", 60.0, 40.0, confidence_basis="measured_picture",
                                       picture_leader="video1", video1_wins=5, video2_wins=1, ties=3, confidence_score=80.0))
    rows = rank_quality([A, B], [(A, B, pair)], SIZES)
    assert [(r["id"], r["rank"], r["shared_rank"], r["order_basis"]) for r in rows] == [(A, 1, False, "measured"), (B, 2, False, "measured")]


def playback(score):
    return {"verdict": "PLAYS_WELL", "score": score, "score_low": score, "score_high": score, "reasons": [], "evidence": "x"}


def test_device_rows_share_the_place_unless_playback_separates_them():
    rows, _ = ranked("picture_uncertain")
    try:
        even = fuse(rows, {A: playback(80), B: playback(80)})["ranking"]
        split = fuse(rows, {A: playback(90), B: playback(60)})["ranking"]
    except KeyError as exc:                                             # the playback row needs another key: name it plainly
        pytest.fail(f"playback stub is missing {exc}")
    assert [r["device_rank"] for r in even] == [1, 1] and all(r["shared_rank"] for r in even)
    assert [(r["id"], r["device_rank"]) for r in split] == [(A, 1), (B, 2)]
    assert {r["order_basis"] for r in split} == {"playback on this device"}


def test_the_order_basis_names_playback_when_it_turned_the_order_round():
    """Fix round 1, the Spider-Man case: the archived trio's rule order is BYNDR, BTM, ETHEL; playback puts BTM first."""
    rows = rank_quality(["BYNDR", "BTM", "ETHEL"], archived_items(), {"BYNDR": 3, "BTM": 2, "ETHEL": 1})
    kept = {r["id"]: r["order_basis"] for r in rows}
    even = fuse(rows, {i: playback(84) for i in kept}, 0.05, 0.95)["ranking"]
    assert [r["id"] for r in even] == ["BYNDR", "BTM", "ETHEL"] and {r["id"]: r["order_basis"] for r in even} == kept
    turned = fuse(rows, {"BYNDR": playback(84), "BTM": playback(94), "ETHEL": playback(20)}, 0.05, 0.95)["ranking"]
    assert [(r["id"], r["order_basis"]) for r in turned] == [
        ("BTM", "playback on this device"), ("BYNDR", "playback on this device"), ("ETHEL", kept["ETHEL"])]


def test_the_larger_of_two_same_pictures_first_because_it_plays_better():
    rows, _ = ranked("picture_same", (0, 0, 9))
    result = fuse(rows, {A: playback(95), B: playback(80)})                                # A is the larger file
    assert [(r["id"], r["order_basis"]) for r in result["ranking"]] == [(A, "playback on this device"), (B, "playback on this device")]
    assert "playback decides on this device (playback 95 vs 80)" in result["crossing_note"]


def test_a_file_that_playback_moves_up_leaves_a_shared_place_shared():
    pairs = [(A, B, tie("picture_uncertain")), (A, "c", tie("picture_uncertain")), (B, "c", tie("picture_uncertain"))]
    rows = rank_quality([A, B, "c"], pairs, {A: 3, B: 2, "c": 4})
    ranking = fuse(rows, {A: playback(80), B: playback(80), "c": playback(90)})["ranking"]
    assert [(r["id"], r["order_basis"]) for r in ranking] == [
        ("c", "playback on this device"), (B, "no clear pick: listed smaller first"), (A, "no clear pick: listed smaller first")]


def test_same_picture_and_equal_playback_names_the_size_order():
    rows, _ = ranked("picture_same", (0, 0, 9))
    result = fuse(rows, {A: playback(80), B: playback(80)})
    assert [r["id"] for r in result["ranking"]] == [B, A]
    assert "playback decides" not in result["crossing_note"] and result["crossing_note"].endswith("so the smaller file is listed first.")


def test_the_folder_of_a_file_in_the_root_of_a_share_is_one_name():
    from html_report_generator import folder_name
    assert folder_name(r"\\nas\films\A.mkv") == "films" and folder_name(r"\\nas\films\New\A.mkv") == "New"
    assert folder_name(r"D:\A.mkv") == "D:"


# ---- m-b (pinning: nothing changed in the code) ----

def test_legacy_tie_without_counts_is_even_not_same():
    p = pair_from_report(comparison("tie", "weighted_scoring", 49.5, 49.5, cls="tie"))
    rows = rank_quality([A, B], [(A, B, p)], SIZES)
    assert {r["quality_score"] for r in rows} == {50.0} and not any(r["same_picture_as"] for r in rows)


# ---- R1 ----

def names(a, b):
    return pixel._stem(a, b), pixel._stem(b, a)


def test_case_only_difference_keeps_differing_word():
    a, b = names(r"D:\x\Rise Of A Legend 2026 Extended 1080p WEB.mkv", r"D:\x\Rise of a Legend 2026 THEATRICAL 1080p WEB.mkv")
    assert "Extended" in a and "THEATRICAL" in b
    a, b = names(r"D:\one\Rise Of A Legend 2026 Extended 1080p WEB.mkv", r"D:\two\Rise of a Legend 2026 EXTENDED 1080p WEB.mkv")
    assert a.casefold() != b.casefold() and "one" in a and "two" in b


@pytest.mark.parametrize("name", ["Movie.2026.1080p.mkv", "Ramayana Part 1 2026 2160p WEB-DL DDP5.1 Atmos HDR x264-GRP.mkv"])
def test_same_name_two_folders_uses_folder(name):
    a, b = names("D:\\Films\\Blu-ray\\" + name, "D:\\Films\\WEB\\" + name)
    assert "Blu-ray" in a and "WEB" in b and a.casefold() != b.casefold()
    assert max(len(a), len(b)) <= pixel._STEM_LENGTH


# ---- B1 ----

def score_partial(tmp_path, capsys, *extra):
    f = _partial_file(tmp_path, size=4096)
    rc = cli.main(["score", f, "--real-size", str(REAL_SIZE), "--real-name", REAL_NAME, "--json", *extra], build_fn=_builder({f: _partial_record(f)}))
    out = capsys.readouterr()
    return rc, out.out, out.err


def test_probed_bytes_states_what_was_downloaded(tmp_path, capsys):
    rc, out, _ = score_partial(tmp_path, capsys, "--probed-bytes", "1500")
    source = json.loads(out)["records"][0]["source"]
    assert rc == 0 and source["probed_bytes"] == 1500 and source["partial"] is True


@pytest.mark.parametrize("value", ["-1", str(REAL_SIZE + 1)])
def test_probed_bytes_outside_the_file_is_refused(tmp_path, capsys, value):
    rc, _, err = score_partial(tmp_path, capsys, "--probed-bytes", value)
    assert rc == 2 and "--probed-bytes must be between 0 and --real-size" in err


def test_probed_bytes_needs_the_real_size(tmp_path, capsys):
    f = _partial_file(tmp_path)
    assert cli.main(["facts", f, "--probed-bytes", "10"], build_fn=_builder({f: _partial_record(f)})) == 2
    assert "needs --real-size" in capsys.readouterr().err
