import json
import os

import pytest

from videosuite import pipeline
from videosuite.pipeline import atomic_write_json, default_cache_dir, estimate_pixel_minutes, load_or_build_record, shortlist
from videosuite.record import record_id
from vs_helpers import make_record


def test_atomic_write_leaves_no_partial_file_and_replaces_content(tmp_path):
    f = tmp_path / "x.json"
    atomic_write_json(f, {"a": 1})
    atomic_write_json(f, {"a": 2, "ü": "ñ"})
    assert json.loads(f.read_text(encoding="utf-8")) == {"a": 2, "ü": "ñ"}
    assert [p.name for p in tmp_path.iterdir()] == ["x.json"]


def test_atomic_write_cleans_its_temp_file_when_the_replace_fails(tmp_path, monkeypatch):
    f = tmp_path / "x.json"
    atomic_write_json(f, {"a": 1})

    def broken_replace(src, dst):
        raise PermissionError("locked")

    monkeypatch.setattr(pipeline.os, "replace", broken_replace)
    with pytest.raises(PermissionError):
        atomic_write_json(f, {"a": 2})
    assert [p.name for p in tmp_path.iterdir()] == ["x.json"] and json.loads(f.read_text(encoding="utf-8")) == {"a": 1}
    with pytest.raises(TypeError):                                    # a value that cannot be serialised leaves nothing behind either
        atomic_write_json(tmp_path / "y.json", {"a": object()})
    assert [p.name for p in tmp_path.iterdir()] == ["x.json"]


def test_default_cache_dir_follows_vc_cache_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("VC_CACHE_DIR", str(tmp_path / "base"))
    assert default_cache_dir() == tmp_path / "base" / "media_records"
    monkeypatch.delenv("VC_CACHE_DIR")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    assert default_cache_dir() == tmp_path / "local" / "VideoComparator" / "cache" / "media_records"


def _media(tmp_path, data=b"1234", name="Film.mkv"):
    media = tmp_path / name
    media.write_bytes(data)
    return media


def _rid(path):
    st = os.stat(path)
    return record_id(str(path), st.st_size, st.st_mtime_ns)


def _record(path, **kw):
    """What the real builder produces: a record whose id is the file's (path, size, mtime) id."""
    rec = make_record(name=str(path), size_bytes=os.path.getsize(path), **kw)
    rec["id"] = _rid(path)
    return rec


def test_record_cache_hits_until_the_file_changes(tmp_path):
    media = _media(tmp_path)
    calls = []

    def build(p):
        calls.append(p)
        return _record(p)

    cache = tmp_path / "cache"
    r1 = load_or_build_record(str(media), build, cache)
    r2 = load_or_build_record(str(media), lambda p: pytest.fail("must come from the cache"), cache)
    assert len(calls) == 1 and r1 == r2
    media.write_bytes(b"12345678")                     # size changed: stale cache must not be served
    load_or_build_record(str(media), build, cache)
    assert len(calls) == 2


def test_the_default_cache_dir_is_the_isolated_test_folder_and_can_be_bypassed(tmp_path):
    media = _media(tmp_path)
    load_or_build_record(str(media), _record)
    before = sorted(default_cache_dir().glob("*.json"))
    assert len(before) == 1 and os.environ["VC_CACHE_DIR"] in str(default_cache_dir())
    other = _media(tmp_path, b"zz", "Other.mkv")
    calls = []
    load_or_build_record(str(other), lambda p: calls.append(p) or _record(p), use_cache=False)
    load_or_build_record(str(other), lambda p: calls.append(p) or _record(p), use_cache=False)
    assert len(calls) == 2 and sorted(default_cache_dir().glob("*.json")) == before        # neither read nor written


def test_failed_probe_and_uninspected_hevc_are_not_cached(tmp_path):
    media = _media(tmp_path, b"1")
    cache = tmp_path / "cache"
    failed = _record(media)
    failed["source"]["probe_coverage"] = "failed"
    assert load_or_build_record(str(media), lambda p: failed, cache)["source"]["probe_coverage"] == "failed"
    assert load_or_build_record(str(media), _record, cache)["source"]["probe_coverage"] == "full"
    media.write_bytes(b"2")
    no_dovi = _record(media)
    no_dovi["hdr"]["dolby_vision"]["status"] = "unknown"                     # dovi_tool was not available this time
    load_or_build_record(str(media), lambda p: no_dovi, cache)
    assert load_or_build_record(str(media), _record, cache)["hdr"]["dolby_vision"]["status"] == "no_dv"
    h264 = _record(media, codec="h264")                                      # only HEVC can carry the unreadable-DV state
    h264["hdr"]["dolby_vision"]["status"] = "unknown"
    cache2 = tmp_path / "cache2"
    load_or_build_record(str(media), lambda p: h264, cache2)
    assert len(list(cache2.glob("*.json"))) == 1


def test_corrupt_cache_file_is_rebuilt(tmp_path):
    media = _media(tmp_path, b"1")
    cache = tmp_path / "cache"

    def build(p):
        return _record(p)

    load_or_build_record(str(media), build, cache)
    for f in cache.iterdir():
        f.write_text("{broken", encoding="utf-8")
    assert load_or_build_record(str(media), build, cache)["schema"] == "media-record/1"
    for f in cache.iterdir():
        f.write_bytes(b"\xff\xfe\x00bad")                       # not UTF-8
    assert load_or_build_record(str(media), build, cache)["schema"] == "media-record/1"


def _poison(cache, media, mutate):
    """Replace the cached record of ``media`` by a mutated copy; return how many builds a reload needed."""
    (cached,) = list(cache.glob("*.json"))
    rec = json.loads(cached.read_text(encoding="utf-8"))
    mutate(rec)
    cached.write_text(json.dumps(rec), encoding="utf-8")
    calls = []
    out = load_or_build_record(str(media), lambda p: calls.append(p) or _record(p), cache)
    return len(calls), out


@pytest.mark.parametrize("name, mutate", [
    ("id", lambda r: r.__setitem__("id", "0" * 40)),
    ("path", lambda r: r["source"].__setitem__("path", "somewhere/else.mkv")),
    ("facts_version", lambda r: r.__setitem__("facts_version", 1)),
    ("no facts_version", lambda r: r.pop("facts_version")),
    ("size type", lambda r: r["container"].__setitem__("size_bytes", "x")),
    ("codec type", lambda r: r["video"].__setitem__("codec", 7)),
    ("formats type", lambda r: r["hdr"].__setitem__("formats", "hdr10")),
    ("channels type", lambda r: r["audio"].append({"codec": "ac3", "channels": "6"})),
])
def test_a_cached_record_that_does_not_belong_or_is_malformed_is_rebuilt(tmp_path, name, mutate):
    media = _media(tmp_path)
    cache = tmp_path / "cache"
    load_or_build_record(str(media), lambda p: _record(p), cache)
    builds, out = _poison(cache, media, mutate)
    assert builds == 1 and out["source"]["path"] == str(media)


def test_an_oversized_cache_file_is_not_read(tmp_path, monkeypatch):
    media = _media(tmp_path)
    cache = tmp_path / "cache"
    load_or_build_record(str(media), _record, cache)
    (cached,) = list(cache.glob("*.json"))
    assert pipeline._read_cached(cached, _rid(media), str(media)) is not None
    monkeypatch.setattr(pipeline, "MAX_CACHED_RECORD_BYTES", cached.stat().st_size - 1)
    assert pipeline._read_cached(cached, _rid(media), str(media)) is None
    calls = []
    load_or_build_record(str(media), lambda p: calls.append(p) or _record(p), cache)
    assert len(calls) == 1                                                  # too big to trust: rebuilt


def test_a_missing_file_is_built_without_touching_the_cache(tmp_path):
    cache = tmp_path / "cache"
    rec = load_or_build_record(str(tmp_path / "gone.mkv"), lambda p: make_record(name=p), cache)
    assert rec["source"]["path"].endswith("gone.mkv") and not cache.exists()


# ---- shortlist ----

def _pb(score, verdict="PLAYS_WELL"):
    return {"tv": {"score": score, "verdict": verdict}}


def test_shortlist_drops_unplayable_duplicates_and_vetoed_files_and_caps_at_2k():
    recs = [make_record(name=f"f{i}", size_bytes=1000 + i) for i in range(1, 9)]
    dup = make_record(name="copy", size_bytes=recs[0]["container"]["size_bytes"])      # same size and duration as f1
    recs.append(dup)
    recs[1]["verification"] = {"trust_score": 70, "flags": [], "vetoes": ["fake_dv"]}
    pb = {r["id"]: _pb(50 + i, "PLAYS_WELL") for i, r in enumerate(recs)}
    pb[recs[5]["id"]] = _pb(99, "WONT_PLAY")
    out = shortlist(recs, pb, k=2)
    assert 2 <= len(out["keep"]) <= 4
    reasons = {d["id"]: d["reason"] for d in out["dropped"]}
    assert reasons[recs[5]["id"]] == "will not play on any device"
    assert reasons[recs[1]["id"]] == "verification veto: fake_dv" and recs[1]["id"] not in out["keep"]
    dups = [d for d in out["dropped"] if d["reason"].startswith("duplicate")]
    assert len(dups) == 1 and dups[0]["id"] in {dup["id"], recs[0]["id"]}
    assert recs[5]["id"] not in out["keep"]
    assert set(out["keep"]).isdisjoint(reasons) and len(out["keep"]) + len(out["dropped"]) == len(recs)


def test_the_best_picture_file_with_poor_playback_is_kept():
    def rec(name, width, formats, bitrate, lossless):
        r = make_record(name=name, width=width, formats=formats, size_bytes=1000 + sum(map(ord, name)),
                        audio=[("truehd" if lossless else "ac3", 6, "", lossless, "none")])
        r["video"]["bitrate_kbps"] = bitrate
        return r

    remux = rec("remux4k", 3840, ["dolby_vision", "hdr10"], 80000, True)
    easy = [rec(f"easy{i:02d}", 1920, [], 8000, False) for i in range(1, 6)]
    pb = {remux["id"]: _pb(30, "PLAYS_DEGRADED")}
    pb.update({r["id"]: _pb(95 - i) for i, r in enumerate(easy)})
    out = shortlist([remux] + easy, pb, k=3)
    assert remux["id"] in out["keep"]                                    # the top three by playback are all 1080p SDR
    assert {r["id"] for r in easy[:3]} <= set(out["keep"]) and len(out["keep"]) <= 6
    narrow = shortlist([remux] + easy, pb, k=1)
    assert set(narrow["keep"]) == {remux["id"], easy[0]["id"]}            # k=1: the playback leader and the picture leader
    assert all(d["reason"].startswith("outside the top 1") for d in narrow["dropped"])


def test_picture_prior_orders_width_then_hdr_then_bitrate_then_lossless():
    prior = pipeline.picture_prior
    assert prior(make_record(width=3840)) > prior(make_record(width=1920))
    dv = make_record(width=3840, dv=dict(profile=8, sub_profile="8.1"))
    assert prior(dv) > prior(make_record(width=3840, formats=["hdr10", "hdr10plus"]))
    assert (prior(make_record(width=3840, formats=["hdr10plus"])) > prior(make_record(width=3840, formats=["hdr10"]))
            > prior(make_record(width=3840, formats=["hlg"])) > prior(make_record(width=3840, formats=[])))
    hi, lo = make_record(width=3840), make_record(width=3840)
    hi["video"]["bitrate_kbps"], lo["video"]["bitrate_kbps"] = 60000, 20000
    assert prior(hi) > prior(lo)
    lossless = make_record(width=3840, audio=[("truehd", 8, "", True, "none")])
    assert prior(lossless) > prior(make_record(width=3840, audio=[("ac3", 6, "", False, "none")]))
    wide = make_record(width=3840)
    wide["video"]["picture_width"] = 1920
    assert prior(wide)[0] == 1920                                          # the picture area (black bars removed) counts when known


def test_shortlist_is_deterministic_and_handles_degenerate_input():
    recs = [make_record(name=n, size_bytes=1000 + i) for i, n in enumerate(["b.mkv", "a.mkv", "c.mkv", "d.mkv"])]
    pb = {r["id"]: _pb(80) for r in recs}
    one = shortlist(recs, pb, k=2)
    two = shortlist(list(reversed(recs)), pb, k=2)
    assert one["keep"] == two["keep"] and sorted(d["id"] for d in one["dropped"]) == sorted(d["id"] for d in two["dropped"])
    assert shortlist([], {}) == {"keep": [], "dropped": []}
    lone = make_record(name="a")
    assert shortlist([lone], {})["keep"] == [lone["id"]]                  # no playback data at all: nothing to drop it for


def test_shortlist_keeps_a_file_that_plays_on_at_least_one_device():
    r = make_record(name="a")
    pb = {r["id"]: {"tv": {"score": 10, "verdict": "WONT_PLAY"}, "tab": {"score": 70, "verdict": "PLAYS_WELL"}}}
    assert shortlist([r], pb)["keep"] == [r["id"]]


def test_cost_estimate():
    assert estimate_pixel_minutes(4, "accurate") == {"pairs": 6, "minutes": 90}
    assert estimate_pixel_minutes(1, "fast") == {"pairs": 0, "minutes": 0}
    assert estimate_pixel_minutes(3, "fast") == {"pairs": 3, "minutes": 12}


def test_cost_estimate_follows_length_dolby_vision_and_av1():
    film = lambda hours, codec="hevc", formats=(): {"container": {"duration_s": hours * 3600}, "video": {"codec": codec}, "hdr": {"formats": list(formats)}}
    minutes = lambda *records: estimate_pixel_minutes(len(records), "accurate", list(records))["minutes"]
    assert minutes(film(2), film(2)) == 15 and minutes(film(0.3), film(0.3)) == 3
    assert minutes(film(2), film(2, formats=["hdr10", "dolby_vision"])) == 20
    assert minutes(film(2), film(2, "av1")) == 23
    assert minutes(film(2), {}) == 15                      # length not known
