"""QA round 4, DFIX4-A: B1 (exact count of the magnet bytes downloaded) and B6 (a user cancel is a normal cancel in the log).

Synthetic inputs only: fake torrent handles, no libtorrent, no network, no owner media.
"""
from __future__ import annotations

import logging
import types
from pathlib import Path

import pytest

import comparison_runs as cr
import magnet
import magnet_suite as ms
from test_magnet_session import _FakeLtFull

MIB = 2 ** 20
PIECE = 8 * MIB
LINK2_SIZE = 28_214_489_521          # Round 3 link 2: the size, piece length and offset are public torrent facts


class Held:
    """A torrent handle that holds every piece except the ones listed."""
    def __init__(self, missing=()):
        self.missing = set(missing)

    def have_piece(self, p):
        return p not in self.missing


def _overlap(p, piece, start, end):
    return max(0, min((p + 1) * piece, end) - max(p * piece, start))


# --- B1 -------------------------------------------------------------------------------------------

def test_b1_round3_link2_exact_bytes():
    wanted = magnet._pieces_for_file(PIECE, 0, LINK2_SIZE, ".mp4")
    assert len(wanted) == 13 and wanted[-1] == 3363
    assert magnet.downloaded_bytes(Held(), PIECE, wanted, 0, LINK2_SIZE) == 104_264_113


def test_b1_boundary_pieces_count_only_this_files_bytes():
    offset = 3 * MIB                    # the file starts 3 MiB into a piece shared with the file before it
    size = 20 * 2 ** 30 + 1234
    wanted = magnet._pieces_for_file(PIECE, offset, size, ".mp4")
    expected = sum(_overlap(p, PIECE, offset, offset + size) for p in wanted)
    assert magnet.downloaded_bytes(Held(), PIECE, wanted, offset, size) == expected
    assert expected < len(wanted) * PIECE


def test_b1_missing_piece_is_not_counted():
    wanted = magnet._pieces_for_file(PIECE, 0, LINK2_SIZE, ".mp4")
    full = magnet.downloaded_bytes(Held(), PIECE, wanted, 0, LINK2_SIZE)
    assert magnet.downloaded_bytes(Held({3363}), PIECE, wanted, 0, LINK2_SIZE) == full - 3_600_817
    assert magnet.downloaded_bytes(Held({1}), PIECE, wanted, 0, LINK2_SIZE) == full - PIECE


def _head_only_torrent(monkeypatch, missing):
    lt = _FakeLtFull(".mkv")
    lt.torrent_flags = types.SimpleNamespace(upload_mode=1)
    lt.parse_magnet_uri = lambda uri: types.SimpleNamespace(flags=0)
    original = lt.session

    class Session(original):
        def add_torrent(self, params):
            handle = super().add_torrent(params)
            handle.have_piece = lambda p: p not in missing
            handle.unset_flags = lambda flags: None
            handle.prioritize_pieces = lambda priorities: None
            handle.flush_cache = lambda: None
            info = handle.torrent_file()
            info.num_pieces = lambda: 2560
            handle.torrent_file = lambda: info
            self.pop_alerts = lambda: [type("file_prio_alert", (), {"handle": handle})(),
                                      type("cache_flushed_alert", (), {"handle": handle})()]
            return handle
    lt.session = Session
    lt.session.delete_files = 1
    monkeypatch.setattr(magnet, "_load_libtorrent", lambda: lt)
    monkeypatch.setattr(magnet, "_check_temp_disk_space", lambda p: None)
    monkeypatch.setattr(magnet.time, "sleep", lambda s: None)
    monkeypatch.setattr(magnet, "PIECE_TIMEOUT_S", -1)          # a piece that never arrives times out at once
    monkeypatch.setattr(magnet.proc_guard, "run_tool", lambda *a, **k: types.SimpleNamespace(returncode=0))
    seen = []

    def facts(rows, emit, cancel):
        seen.extend(dict(r) for r in rows)
        return {rows[0]["key"]: {"status": "ok"}}
    magnet.fetch_magnet_metadata("magnet:?xt=urn:btih:" + "0" * 40, selected_file_index=0,
                                 use_default_scorer=False, partial_scorer=facts)
    return seen[0]


def test_b1_head_only_timeout_reports_what_arrived(monkeypatch):
    # piece 16 MiB (the fake torrent), head 32 MiB = pieces 0 and 1; piece 1 never arrived
    entry = _head_only_torrent(monkeypatch, missing={1})
    assert entry["coverage"] == "head"
    assert entry["downloaded_bytes"] == 16 * MIB


def test_b1_head_only_complete_reports_the_head():
    entry_pieces = magnet._pieces_for_range(16 * MIB, 0, 40 * 2 ** 30, magnet.HEAD_BYTES, 0)
    assert magnet.downloaded_bytes(Held(), 16 * MIB, entry_pieces, 0, magnet.HEAD_BYTES) == magnet.HEAD_BYTES


# --- B6 -------------------------------------------------------------------------------------------

def test_b6_cancel_is_its_own_type_and_still_reads_as_cancelled():
    exc = magnet.MagnetCancelled()
    assert isinstance(exc, RuntimeError) and str(exc) == "Cancelled"
    import main
    assert main._is_user_cancel(exc)


@pytest.mark.parametrize("stage", ["metadata", "partial_facts"])
def test_b6_user_cancel_is_logged_at_info_not_as_a_runtime_error(caplog, stage):
    uri = "magnet:?xt=urn:btih:" + "ab" * 20
    with caplog.at_level(logging.DEBUG, logger=cr.logger.name):
        kind, reason = cr._magnet_failure(magnet.MagnetCancelled(), uri, stage)
    assert kind == "cancelled"
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert "RuntimeError" not in caplog.text
    infos = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert infos == [f"Magnet {stage} hash=abababab: cancelled by the user"]


def test_b6_real_failures_are_still_warnings(caplog):
    uri = "magnet:?xt=urn:btih:" + "ab" * 20
    with caplog.at_level(logging.DEBUG, logger=cr.logger.name):
        kind, _ = cr._magnet_failure(RuntimeError("tracker exploded"), uri, "metadata")
    assert kind == "torrent_runtime"
    assert [r.levelno for r in caplog.records] == [logging.WARNING]


def test_b6_partial_facts_cancel_is_info(caplog):
    state = {"cancel": False}

    def cancel_check():
        return state["cancel"]

    class Flip:
        def facts_partial(self, path, **kwargs):
            state["cancel"] = True                             # the owner pressed Cancel while the engine ran
            return None                                        # the client was cancelled and killed the process
    row = dict(key="k", path="p.mkv", real_name="A.mkv", real_size=10, coverage="head")
    with caplog.at_level(logging.DEBUG, logger=ms.logger.name):
        out = ms.partial_facts([row], lambda s: None, cancel_check, client=Flip())[0]
    assert out["error"]["message"] == ms.LINK_CANCELLED
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert any("cancelled by the user" in r.getMessage() for r in caplog.records if r.levelno == logging.INFO)


def test_b6_magnet_raises_the_cancel_type(monkeypatch):
    lt = _FakeLtFull(".mkv")

    class NoMeta(lt.session):
        def add_torrent(self, params):
            handle = super().add_torrent(params)
            handle.status = lambda: types.SimpleNamespace(has_metadata=False)
            return handle
    lt.session = NoMeta
    lt.session.delete_files = 1
    monkeypatch.setattr(magnet, "_load_libtorrent", lambda: lt)
    monkeypatch.setattr(magnet, "_check_temp_disk_space", lambda p: None)
    monkeypatch.setattr(magnet.time, "sleep", lambda s: None)
    with pytest.raises(magnet.MagnetCancelled):
        magnet.fetch_magnet_metadata("magnet:?xt=urn:btih:" + "0" * 40, cancel_check=lambda: True)
    assert not Path(lt.workdir).exists()


# --- Analyze downloads only what it planned (LIVE4-C ANALYZE-EXTRA-DOWNLOAD) ----------------------
class _Torrent:
    """A torrent that behaves like libtorrent 2: file priorities are applied later by the storage thread and then reset
    the piece priorities; every wanted piece is downloaded as soon as downloading is allowed."""

    def __init__(self, monkeypatch, files, *, piece=16 * MIB, total=None, answers=True):
        self.files, self.piece, self.answers = files, piece, answers      # files: [(name, offset, size)]
        self.total = total or max(o + s for _n, o, s in files)
        self.count = -(-self.total // piece)
        self.priority, self.got, self.order, self.upload_mode = [4] * self.count, set(), [], False
        self.waiting, self.messages, self.calls = None, [], []
        lt, torrent = _FakeLtFull(), self

        class Handle:
            def status(self): torrent.download(); return types.SimpleNamespace(has_metadata=True)
            def torrent_file(self): return Info()
            def prioritize_files(self, wanted):
                torrent.order.append("files")
                torrent.waiting = wanted
            def prioritize_pieces(self, wanted):
                torrent.order.append("zero" if not any(wanted) and len(wanted) == torrent.count else "other")
                torrent.priority = list(wanted)
            def piece_priority(self, p, value):
                torrent.order.append(p)
                torrent.priority[p] = value
            def set_piece_deadline(self, p, _ms): assert torrent.priority[p]
            def unset_flags(self, flags):
                torrent.order.append("resume")
                torrent.upload_mode = torrent.upload_mode and not flags & 1
            def have_piece(self, p): torrent.download(); return p in torrent.got
            def flush_cache(self): torrent.order.append("flush")
            def pause(self): pass

        class Info:
            def files(self): return self
            def num_files(self): return len(torrent.files)
            def file_path(self, i): return torrent.files[i][0]
            def file_offset(self, i): return torrent.files[i][1]
            def file_size(self, i): return torrent.files[i][2]
            def piece_length(self): return torrent.piece
            def num_pieces(self): return torrent.count
            def piece_size(self, p): return torrent.size([p])
            def name(self): return "Show"
            def info_hash(self): return "hash"

        class Session(lt.session):
            delete_files = 1
            def add_torrent(self, params):
                torrent.workdir, torrent.upload_mode = params.save_path, bool(params.flags & 1)
                for name, _offset, _size in torrent.files:
                    Path(params.save_path, name).write_bytes(b"header")
                self.handle = Handle()
                return self.handle
            def pop_alerts(self):
                if not torrent.answers:
                    return []
                torrent.settle()
                return [type(n, (), {"handle": self.handle})() for n in ("file_prio_alert", "cache_flushed_alert")]
        lt.session = Session
        monkeypatch.setattr(magnet, "_load_libtorrent", lambda: lt)
        monkeypatch.setattr(magnet, "_check_temp_disk_space", lambda p: None)
        monkeypatch.setattr(magnet.time, "sleep", lambda s: None)
        monkeypatch.setattr(magnet.proc_guard, "run_tool", lambda *a, **k: types.SimpleNamespace(returncode=0))
        monkeypatch.setattr(magnet, "tail_is_present", lambda *a: True)
        monkeypatch.setattr(magnet, "analyze_file", lambda *a, **k: self.calls.append((a, k)) or {"score": 5})
        magnet.set_partial_scorer(None)

    def size(self, pieces):
        return sum(min((p + 1) * self.piece, self.total) - p * self.piece for p in pieces)

    def settle(self):
        """The storage thread finished: the file priorities now set every piece of a wanted file to wanted."""
        if self.waiting is not None:
            self.priority = [max(w for w, (_n, o, s) in zip(self.waiting, self.files) if o < (p + 1) * self.piece and o + s > p * self.piece)
                             for p in range(self.count)]
            self.waiting = None

    def download(self):
        if not self.upload_mode:
            self.got |= {p for p, value in enumerate(self.priority) if value}

    def analyze(self, **kwargs):
        return magnet.fetch_magnet_metadata("magnet:?xt=urn:btih:" + "0" * 40, emit=self.messages.append, **kwargs)

    def planned(self, deep):
        return sorted({p for name, offset, size in self.files if name.endswith((".mkv", ".mp4", ".m2ts"))
                       for p in magnet._pieces_for_file(self.piece, offset, size, Path(name).suffix, deep)})


GIB = 2 ** 30
_ONE_MKV = [("a.mkv", 0, 40 * GIB)]
_ONE_MP4 = [("a.mp4", 0, LINK2_SIZE)]
_PACK = [("info.txt", 0, 3 * MIB), ("a.mkv", 3 * MIB, 30 * GIB), ("b.m2ts", 3 * MIB + 30 * GIB, 26 * GIB + 777), ("c.srt", 56 * GIB + 3 * MIB + 777, 5 * MIB)]


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("files", [_ONE_MKV, _ONE_MP4, _PACK], ids=["mkv", "mp4", "pack"])
def test_analyze_downloads_only_the_pieces_it_planned(monkeypatch, files, deep):
    torrent = _Torrent(monkeypatch, files)
    out = torrent.analyze(enable_hdr10plus=deep)
    planned = torrent.planned(deep)
    assert (len(planned) > len(torrent.planned(False))) is deep
    assert sorted(torrent.got) == planned
    # the same order as Compare: the file priorities have settled, everything off, the planned pieces on, then download
    assert torrent.order == ["files", "zero", *planned, "resume", *(["flush"] if deep else [])]
    assert len(out["analyses"]) == len(torrent.calls) == sum(f[0][-4:] in (".mkv", ".mp4", "m2ts") for f in files)
    said, = [m for m in torrent.messages if m.startswith("Downloading")]
    assert said == f"Downloading {len(planned)} piece(s) (~{torrent.size(planned) / 1e6:.1f} MB) for verification…"


def test_analyze_says_the_real_size_of_a_short_last_piece(monkeypatch):
    torrent = _Torrent(monkeypatch, _ONE_MP4, piece=8 * MIB)
    torrent.analyze()
    assert "Downloading 13 piece(s) (~104.3 MB) for verification…" in torrent.messages       # link 2 of the live test: 104,264,113 bytes


@pytest.mark.parametrize("deep", [False, True])
def test_analyze_keeps_its_result_when_the_storage_does_not_answer(monkeypatch, deep):
    wait = magnet._wait_storage_alert
    monkeypatch.setattr(magnet, "_wait_storage_alert", lambda *a: wait(*a, timeout=0))
    torrent = _Torrent(monkeypatch, _ONE_MP4, answers=False)
    out = torrent.analyze(enable_hdr10plus=deep)
    assert len(out["analyses"]) == 1 and out["files"][0]["ffprobe_ok"]
    assert set(torrent.planned(deep)) <= torrent.got
    assert torrent.order[:2] == ["files", "zero"] and "resume" in torrent.order


def test_compare_still_stops_when_the_storage_does_not_answer(monkeypatch):
    wait = magnet._wait_storage_alert
    monkeypatch.setattr(magnet, "_wait_storage_alert", lambda *a: wait(*a, timeout=0))
    torrent = _Torrent(monkeypatch, _ONE_MKV, answers=False)
    with pytest.raises(TimeoutError, match="storage did not become ready"):
        torrent.analyze(use_default_scorer=False, partial_scorer=lambda *a: {}, selected_file_index=0)
    assert not torrent.got


def test_cancel_while_analyze_waits_for_the_storage(monkeypatch):
    torrent = _Torrent(monkeypatch, _ONE_MKV, answers=False)
    with pytest.raises(magnet.MagnetCancelled):
        torrent.analyze(cancel_check=lambda: "files" in torrent.order)
    assert not torrent.got and not Path(torrent.workdir).exists()
