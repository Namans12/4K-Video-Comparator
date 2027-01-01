"""QA round 4, DFIX4-A, B2: the Deep HDR10+ scan (Analyze, magnets) reads every planned place and says what it added.

Compare keeps its 3-frame engine sample (ruling 2026-12-22). Tools are stubbed: no ffmpeg, no hdr10plus_tool, no media.
"""
from __future__ import annotations

import os
import struct

import pytest

import analysis
import hdr10plus_scan as hs
import magnet

GIB = 2 ** 30


@pytest.fixture
def tools(monkeypatch):
    """Stubbed tools: every slice extracts; ``found`` lists the slice labels that hold HDR10+ (frames per slice: 500)."""
    state = {"found": set(), "extracted": [], "size": 27 * GIB}
    monkeypatch.setattr(hs, "resolve_tool", lambda name: "ffmpeg.exe")
    monkeypatch.setattr(hs, "_resolve_hdr10plus_tool", lambda: "hdr10plus_tool.exe")
    monkeypatch.setattr(hs.os.path, "getsize", lambda p: state["size"])
    labels = {}

    def extract(ffmpeg, path, start, out):
        label = next(lbl for lbl, t in hs._build_slice_positions(state["size"], 8700.0) if t == start)
        labels[out] = label
        state["extracted"].append(label)
        return True

    def scan(tool, path):
        frames = 500 if labels[path] in state["found"] else 0
        return {"frames": frames, "first_scene": None}
    monkeypatch.setattr(hs, "_extract_slice", extract)
    monkeypatch.setattr(hs, "_scan_slice", scan)
    monkeypatch.setattr(hs, "remove_if_exists", lambda p: None)
    return state


def test_deep_reads_every_planned_slice(tools):
    tools["found"] = {"head", "tail"}
    out = hs.scan_hdr10_plus("x.mkv", duration_seconds=8700.0, read_all=True)
    assert out["slices_planned"] == 3 and out["slices_scanned"] == 3
    assert out["stop_reason"] == "all_planned_scanned"
    assert out["places_checked"] == ["head", "mid-1", "tail"]
    assert out["places_found"] == ["head", "tail"]
    assert out["slices_with_hdr10_plus"] == 2
    assert out["deep"] == "all_places"
    assert out["status"] == "confirmed"
    assert any("All 3 planned slice(s) were read" in d for d in out["details"])


def test_default_still_stops_at_first_match(tools):
    tools["found"] = {"head", "tail"}
    out = hs.scan_hdr10_plus("x.mkv", duration_seconds=8700.0)
    assert out["slices_scanned"] == 1 and out["stop_reason"] == "first_match"
    assert tools["extracted"] == ["head"]
    assert out["places_checked"] == ["head"] and out["deep"] is None


# ── review I1: a place of a partial file is read by its bytes ────────────────────────────────────────────────────────

def _nal(frame):                                            # one picture NAL, tagged so a test can find it again
    body = b"\x02\x01" + b"frame%05d" % frame
    return struct.pack(">I", len(body)) + body


HVCC = b"\x01" + bytes(20) + b"\x03" + b"\x01" + b"\x20\x00\x01" + struct.pack(">H", 5) + b"\x40\x01VPS"
FRAMES_PER_CLUSTER = 10


def _el(kind, body):
    return kind + b"\x01" + len(body).to_bytes(7, "big") + body


def _mkv(clusters):
    entry = _el(b"\xae", _el(b"\xd7", b"\x01") + _el(b"\x86", b"V_MPEGH/ISO/HEVC") + _el(b"\x63\xa2", HVCC))
    head = _el(b"\x1a\x45\xdf\xa3", b"") + b"\x18\x53\x80\x67\x01" + b"\xff" * 7 + _el(b"\x16\x54\xae\x6b", entry)
    starts, data = [], head
    for c in range(clusters):
        starts.append(len(data))
        blocks = b"".join(_el(b"\xa3", b"\x81\0\0\x80" + _nal(c * FRAMES_PER_CLUSTER + i)) for i in range(FRAMES_PER_CLUSTER - 1))
        # audio blocks are left out, and a BlockGroup counts as a frame
        blocks += _el(b"\xa3", b"\x82\0\0\x80audio")
        blocks += _el(b"\xa0", _el(b"\xa1", b"\x81\0\0\0" + _nal(c * FRAMES_PER_CLUSTER + FRAMES_PER_CLUSTER - 1)))
        data += _el(b"\x1f\x43\xb6\x75", _el(b"\xe7", b"\0") + blocks)
    return data, starts


def _mp4(frames, per_chunk=4):
    def box(kind, body): return struct.pack(">I", len(body) + 8) + kind + body
    ftyp, samples = box(b"ftyp", b"isom"), [_nal(i) for i in range(frames)]
    mdat = box(b"mdat", b"".join(samples))
    at, chunks = len(ftyp) + 8, []
    for i in range(0, frames, per_chunk):
        chunks.append(at)
        at += sum(map(len, samples[i:i + per_chunk]))
    full = lambda *n: b"\0" * 4 + struct.pack(f">{len(n)}I", *n)
    stbl = box(b"stbl", box(b"stsd", full(1) + box(b"hvc1", bytes(78) + box(b"hvcC", HVCC)))
               + box(b"stsc", full(1, 1, per_chunk, 1)) + box(b"stsz", full(0, frames, *map(len, samples)))
               + box(b"stco", full(len(chunks), *chunks)))
    moov = box(b"moov", box(b"trak", box(b"mdia", box(b"minf", stbl))))
    return ftyp + mdat + moov, len(ftyp) + 8, len(samples[0])


def _partial(path, data, places):
    """Only the bytes of ``places`` are there; everything else reads as zeros, as in a sparse torrent file."""
    kept = bytearray(len(data))
    for _label, start, end in places:
        kept[start:end] = data[start:end]
    path.write_bytes(bytes(kept))
    return str(path)


@pytest.fixture
def reader(monkeypatch):
    """The real byte reader; only hdr10plus_tool is replaced (it reports the frames it was given)."""
    got = []

    def scan(tool, path, timeout=None):
        with open(path, "rb") as f:
            nals = f.read().split(b"\0\0\0\1")[1:]
        got.append(nals)
        return {"frames": len(nals) - 1, "first_scene": None}
    monkeypatch.setattr(hs, "resolve_tool", lambda name: "ffmpeg.exe")
    monkeypatch.setattr(hs, "_resolve_hdr10plus_tool", lambda: "hdr10plus_tool.exe")
    monkeypatch.setattr(hs, "_scan_slice", scan)
    monkeypatch.setattr(hs, "_extract_slice", lambda *a, **k: pytest.fail("a time seek cannot read a partial file"))
    return got


def test_deep_reads_the_middle_piece_of_a_partial_mkv(tmp_path, reader):
    data, starts = _mkv(9)
    # the piece starts and ends inside a Cluster: Cluster 5 is whole, Cluster 6 is cut in the middle
    places = [("head", 0, starts[2]), ("mid-1", starts[4] + 40, starts[6] + 200)]
    out = hs.scan_hdr10_plus(_partial(tmp_path / "x.mkv", data, places), 8700.0, read_all=True, places=places, real_size=len(data))
    assert out["places_checked"] == out["places_planned"] == ["head", "mid-1"] and out["deep"] == "all_places"
    assert reader[1][0] == b"\x40\x01VPS"                                 # the film's own setup comes first
    assert reader[1][1].endswith(b"frame00050") and len(reader[1]) > 1 + FRAMES_PER_CLUSTER
    assert not [n for n in reader[1] if b"audio" in n]


def test_deep_reads_the_middle_and_end_of_a_partial_mp4(tmp_path, reader):
    data, first, size = _mp4(100)
    places = [("head", 0, first + 10 * size), ("mid-1", first + 40 * size + 3, first + 50 * size - 3),
              ("tail", first + 90 * size, len(data))]
    out = hs.scan_hdr10_plus(_partial(tmp_path / "x.mp4", data, places), 8700.0, read_all=True, places=places, real_size=len(data))
    assert out["places_checked"] == ["head", "mid-1", "tail"] and out["deep"] == "all_places"
    # only the frames lying fully inside the downloaded piece: 41 to 48
    assert [n[-5:] for n in reader[1][1:]] == [b"%05d" % i for i in range(41, 49)]


@pytest.mark.parametrize("ext,build", [(".mkv", lambda: _mkv(9)[0]), (".mp4", lambda: _mp4(100)[0])])
def test_a_place_that_did_not_arrive_is_reported_as_not_read(tmp_path, reader, monkeypatch, ext, build):
    data = build()
    index_at = data.find(b"moov") - 4 if ext == ".mp4" else len(data)
    hole = (len(data) // 3, len(data) // 2)
    kept = [("head", 0, len(data) // 4), ("index", index_at, len(data))]
    path = _partial(tmp_path / ("x" + ext), data, kept)
    # mid-1 holds zeros although it is called downloaded; mid-2 never arrived at all
    places = [("head", 0, len(data) // 4), ("mid-1", *hole), ("mid-2", hole[0], hole[0])]
    out = hs.scan_hdr10_plus(path, 8700.0, read_all=True, places=places, real_size=len(data))
    assert out["places_planned"] == ["head", "mid-1", "mid-2"] and out["places_checked"] == ["head"]
    assert out["deep"] == "some_places"
    assert any("Only 1 of 3" in d for d in out["details"])


def test_no_temp_file_stays_behind_and_the_time_is_bounded(tmp_path, reader, monkeypatch):
    data, starts = _mkv(9)
    places = [("head", 0, starts[2]), ("mid-1", starts[4], starts[6]), ("mid-2", starts[6], starts[8])]
    made, real = [], hs.make_temp_path
    monkeypatch.setattr(hs, "make_temp_path", lambda suffix: made.append(real(suffix)) or made[-1])
    # the budget runs out while the tool reads the first place
    clock, scan_one = [0.0], hs._scan_slice

    def slow(*a, **k):
        clock[0] += hs.PLACES_BUDGET_S + 1.0
        return scan_one(*a, **k)
    monkeypatch.setattr(hs, "_scan_slice", slow)
    monkeypatch.setattr(hs.time, "monotonic", lambda: clock[0])
    out = hs.scan_hdr10_plus(_partial(tmp_path / "x.mkv", data, places), 8700.0, read_all=True, places=places, real_size=len(data))
    assert out["places_checked"] == ["head"] and out["deep"] == "some_places"
    assert made and not [p for p in made if os.path.exists(p)]
    assert hs.PLACE_TIMEOUT_S <= 15 and hs.PLACES_BUDGET_S <= 60


def test_the_places_come_from_the_pieces_really_held():
    piece, size = 8 * 2 ** 20, 27 * GIB
    class Handle:
        missing = set()
        def have_piece(self, p): return p not in self.missing
    handle = Handle()
    middle = (magnet.HEAD_BYTES + magnet.MIDDLE_SAMPLE_INTERVAL_BYTES) // piece
    mkv = magnet.hdr10plus_places(handle, piece, 0, size, ".mkv", True)
    assert mkv == [("head", 0, magnet.HEAD_BYTES), ("mid-1", middle * piece, (middle + 1) * piece)]   # no end for an MKV
    mp4 = magnet.hdr10plus_places(handle, piece, 0, size, ".mp4", True)
    assert mp4[2] == ("tail", size - magnet.TAIL_BYTES, size)
    handle.missing = {1, middle}
    mkv = magnet.hdr10plus_places(handle, piece, 0, size, ".mkv", True)
    assert mkv == [("head", 0, piece), ("mid-1", middle * piece, middle * piece)]
    # a file that starts inside a piece: places are in bytes of the file, not of the torrent
    offset = 3 * 2 ** 20
    head, mid = magnet.hdr10plus_places(Handle(), piece, offset, size, ".mkv", True)
    assert head == ("head", 0, magnet.HEAD_BYTES)
    assert mid[2] - mid[1] == piece and (mid[1] + offset) % piece == 0
    # review I2: 15 to about 21 GB gets no middle piece, whatever the size limits say
    assert [p[0] for p in magnet.hdr10plus_places(Handle(), piece, 0, 18 * GIB, ".mkv", True)] == ["head"]


def test_analysis_passes_the_deep_flag_and_reports_the_places(monkeypatch):
    mi = {"media": {"track": [
        {"@type": "General", "Duration": "8700.65", "FileSize": "33554432", "Format": "Matroska"},
        {"@type": "Video", "Format": "HEVC", "transfer_characteristics": "PQ"},
    ]}}
    monkeypatch.setattr(analysis, "probe_metadata", lambda path: (mi, {"streams": [], "format": {}}))
    seen = {}

    def scan(path, duration_seconds=None, read_all=False, places=None, real_size=None, cancelled=None):
        assert cancelled is None                      # only analyze_file has something to cancel with
        seen.update(read_all=read_all, places=places, real_size=real_size)
        return {"status": "confirmed", "headline": "h", "details": [], "frames": 1000, "confirmed": True,
                "slices_scanned": 3, "slices_planned": 3, "stop_reason": "all_planned_scanned",
                "places_planned": ["head", "mid-1", "tail"],
                "places_checked": ["head", "mid-1", "tail"], "places_found": ["head", "tail"], "deep": "all_places"}
    monkeypatch.setattr(hs, "scan_hdr10_plus", scan)
    result = analysis._analyze_file_inner("nowhere.mkv", skip_dovi_scan=True, hdr10plus_read_all=True,
                                          size_override_bytes=27 * GIB, hdr10plus_places=[("head", 0, 9)])
    assert seen == {"read_all": True, "places": [("head", 0, 9)], "real_size": 27 * GIB}
    assert result["hdr10_plus_places_planned"] == ["head", "mid-1", "tail"]
    assert result["hdr10_plus_places_checked"] == ["head", "mid-1", "tail"]
    assert result["hdr10_plus_places_found"] == ["head", "tail"]
    assert result["hdr10_plus_deep"] == "all_places"


@pytest.mark.parametrize("ext,deep", [(".mkv", True), (".mp4", True), (".mkv", False)])
def test_a_deep_magnet_run_asks_the_scan_to_read_every_place(monkeypatch, ext, deep):
    import types
    from test_magnet_session import _FakeLtFull
    lt = _FakeLtFull(ext)
    monkeypatch.setattr(magnet, "_load_libtorrent", lambda: lt)
    monkeypatch.setattr(magnet, "_check_temp_disk_space", lambda p: None)
    monkeypatch.setattr(magnet.time, "sleep", lambda s: None)
    monkeypatch.setattr(magnet.proc_guard, "run_tool", lambda *a, **kw: types.SimpleNamespace(returncode=0))
    monkeypatch.setattr(magnet, "tail_is_present", lambda *a: True)
    calls, messages = [], []
    monkeypatch.setattr(magnet, "analyze_file", lambda *a, **kw: calls.append(kw) or {"score": 5})
    magnet.set_partial_scorer(None)
    magnet.fetch_magnet_metadata("magnet:?xt=urn:btih:" + "0" * 40, enable_hdr10plus=deep, emit=messages.append)
    assert calls[0]["hdr10plus_read_all"] is deep
    planned = [p[0] for p in calls[0]["hdr10plus_places"]]
    assert ("mid-1" in planned) is deep and ("tail" in planned) is (ext == ".mp4")
    notes = [m for m in messages if m.startswith("Deep HDR10+ scan on")]
    assert notes == (["Deep HDR10+ scan on: also fetching 2 small piece(s) from the middle to check HDR10+ there."] if deep else [])


def test_the_progress_line_does_not_promise_a_piece_no_file_gets(monkeypatch):
    import types
    from test_magnet_session import _FakeLtFull
    lt = _FakeLtFull(".mkv")

    class Session(lt.session):
        delete_files = 1
        def add_torrent(self, params):
            handle = super().add_torrent(params)
            info = handle.torrent_file()
            info.file_size = lambda i: 18 * GIB
            info.files = lambda: info
            handle.torrent_file = lambda: info
            return handle
    lt.session = Session
    monkeypatch.setattr(magnet, "_load_libtorrent", lambda: lt)
    monkeypatch.setattr(magnet, "_check_temp_disk_space", lambda p: None)
    monkeypatch.setattr(magnet.time, "sleep", lambda s: None)
    monkeypatch.setattr(magnet.proc_guard, "run_tool", lambda *a, **kw: types.SimpleNamespace(returncode=0))
    monkeypatch.setattr(magnet, "analyze_file", lambda *a, **kw: {"score": 5})
    messages = []
    magnet.set_partial_scorer(None)
    magnet.fetch_magnet_metadata("magnet:?xt=urn:btih:" + "0" * 40, enable_hdr10plus=True, emit=messages.append)
    assert [m for m in messages if m.startswith("Deep")] == [
        "Deep HDR10+ scan on, but nothing here is large enough for an extra piece from the middle."]
