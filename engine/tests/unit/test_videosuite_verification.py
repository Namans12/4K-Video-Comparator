import videosuite.verification as verification_module
from videosuite.verification import apply_verification, verify
from vs_helpers import make_record


def flags(rec):
    return {f["code"] for f in verify(rec)["flags"]}


def severity(rec, code):
    return next(f["severity"] for f in verify(rec)["flags"] if f["code"] == code)


def test_clean_file_has_full_trust():
    v = verify(make_record(claims={"claimed_resolution": "2160p"}))
    assert v == {"trust_score": 100, "flags": [], "vetoes": []}


def test_fake_dv_is_an_error_and_a_veto_only_when_measured_absent():
    rec = make_record(claims={"claimed_hdr": ["dolby_vision"]})              # dolby_vision status: no_dv (measured)
    v = verify(rec)
    assert "fake_dv" in {f["code"] for f in v["flags"]} and "fake_dv" in v["vetoes"] and v["trust_score"] == 70
    unknown = make_record(claims={"claimed_hdr": ["dolby_vision"]})
    unknown["hdr"]["dolby_vision"]["status"] = "unknown"                      # not measured: only a warning
    assert verify(unknown)["vetoes"] == [] and "dv_unconfirmed" in flags(unknown)


def test_dv_signalled_without_an_rpu_is_measured_fake_dv():
    rec = make_record(claims={"claimed_hdr": ["dolby_vision"]})
    rec["hdr"]["dolby_vision"]["status"] = "rpu_missing"
    assert "fake_dv" in verify(rec)["vetoes"]


def test_atmos_claim_is_judged_across_all_tracks_not_only_the_best_one():
    ddp = ("eac3", 6, "", False, "none")
    truehd_atmos = ("truehd", 8, "Dolby TrueHD + Dolby Atmos", True, "atmos")
    rec = make_record(audio=[ddp, truehd_atmos], claims={"claimed_audio": ["atmos"]})
    assert "fake_atmos" not in flags(rec) and "atmos_unconfirmed" not in flags(rec)
    none = make_record(audio=[ddp], claims={"claimed_audio": ["atmos"]})
    assert "fake_atmos" in flags(none)
    maybe = make_record(audio=[("truehd", 8, "", True, "unknown")], claims={"claimed_audio": ["atmos"]})
    assert "fake_atmos" not in flags(maybe) and "atmos_unconfirmed" in flags(maybe)


def test_scope_release_is_not_a_resolution_mismatch_but_a_1080p_file_claiming_2160p_is():
    assert "resolution_mismatch" not in flags(make_record(width=3840, height=1600, claims={"claimed_resolution": "2160p"}))
    bad = make_record(width=1920, height=1080, claims={"claimed_resolution": "2160p"})
    assert "resolution_mismatch" in flags(bad) and "resolution_mismatch" in verify(bad)["vetoes"] and severity(bad, "resolution_mismatch") == "error"


def test_a_weak_uhd_claim_warns_but_never_vetoes():
    weak = make_record(width=1920, height=1080, claims={"claimed_resolution": "2160p", "claimed_resolution_weak": True})
    v = verify(weak)
    assert severity(weak, "resolution_mismatch") == "warn" and v["vetoes"] == [] and v["trust_score"] == 90
    explicit = make_record(width=1920, height=1080, claims={"claimed_resolution": "2160p", "claimed_resolution_weak": False})
    assert "resolution_mismatch" in verify(explicit)["vetoes"]
    correct_1080 = make_record(width=1920, height=1080, claims={"claimed_resolution": "1080p", "claimed_resolution_weak": False})
    assert verify(correct_1080)["flags"] == []                                  # "UHD.BluRay.1080p" at 1920 wide is simply correct


def test_a_1080p_claim_on_a_4k_picture_is_only_a_warning():
    rec = make_record(width=3840, claims={"claimed_resolution": "1080p"})
    assert severity(rec, "resolution_mismatch") == "warn" and verify(rec)["vetoes"] == []


def test_a_claimed_hdr10plus_not_seen_in_the_sample_is_info_and_not_scanned_is_silent():
    claim = {"claimed_hdr": ["hdr10plus"]}
    rec = make_record(claims=claim)
    rec["hdr"]["hdr10plus"]["status"] = "not_found_in_sample"
    assert severity(rec, "hdr10plus_not_seen") == "info" and verify(rec)["vetoes"] == [] and verify(rec)["trust_score"] == 97
    rec["hdr"]["hdr10plus"]["status"] = "not_scanned"
    assert "hdr10plus_not_seen" not in flags(rec)
    rec["hdr"]["hdr10plus"]["status"] = "confirmed"
    assert "hdr10plus_not_seen" not in flags(rec)
    unclaimed = make_record()
    unclaimed["hdr"]["hdr10plus"]["status"] = "not_found_in_sample"
    assert "hdr10plus_not_seen" not in flags(unclaimed)


def test_failed_probe_is_a_warning():
    rec = make_record()
    rec["source"]["probe_coverage"] = "failed"
    assert "no_probe" in flags(rec) and severity(rec, "no_probe") == "warn" and verify(rec)["trust_score"] == 90


def test_failed_probe_with_dv_atmos_and_2160p_claims_only_says_nothing_was_verified():
    rec = make_record(width=640, height=360, audio=[("eac3", 6, "", False, "none")],
                      claims={"claimed_resolution": "2160p", "claimed_hdr": ["dolby_vision", "hdr10plus"], "claimed_audio": ["atmos"]})
    rec["source"]["probe_coverage"] = "failed"
    v = verify(rec)
    assert [f["code"] for f in v["flags"]] == ["no_probe"] and v["vetoes"] == [] and v["trust_score"] == 90


def test_trust_is_floored_at_zero_when_the_penalties_exceed_100(monkeypatch):
    # every error-severity check at once (fake DV, fake Atmos, explicit 2160p on a 640 px picture) is 90 points ...
    many = make_record(width=640, height=360, audio=[("eac3", 6, "", False, "none")],
                       claims={"claimed_resolution": "2160p", "claimed_hdr": ["dolby_vision", "hdr10plus"], "claimed_audio": ["atmos"]})
    many["hdr"]["dolby_vision"]["status"] = "no_dv"
    v = verify(many)
    assert many["source"]["probe_coverage"] != "failed"                      # a failed probe checks nothing, so the floor needs a real record
    assert [f["severity"] for f in v["flags"]].count("error") == 3 and v["trust_score"] == 10
    # ... an unseen HDR10+ claim adds 3 more (93), and a heavier error penalty pushes the raw sum below 0: the score stops at 0
    many["hdr"]["hdr10plus"]["status"] = "not_found_in_sample"
    monkeypatch.setitem(verification_module._PENALTY, "error", 40)
    v = verify(many)
    assert 100 - sum(verification_module._PENALTY[f["severity"]] for f in v["flags"]) == -23
    assert v["trust_score"] == 0 and sorted(v["vetoes"]) == ["fake_dv", "resolution_mismatch"]


def test_apply_verification_writes_the_record():
    rec = apply_verification(make_record(claims={"claimed_hdr": ["dolby_vision"]}))
    assert rec["verification"]["trust_score"] == 70 and rec["verification"]["vetoes"] == ["fake_dv"]
