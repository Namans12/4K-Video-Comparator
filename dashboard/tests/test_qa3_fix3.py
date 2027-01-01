"""QA round 3, FIX3: B5 (honest confidence after a sample-only scan) and B1 (probed bytes are the bytes downloaded).

Synthetic inputs only: no real tools, no network, no owner media.
"""
from __future__ import annotations

import copy

import analysis
import magnet
import magnet_suite as ms
from suite_client import SuiteUnavailable  # noqa: F401  (import keeps the module path honest)

MI = {"media": {"track": [
    {"@type": "General", "Duration": "8700.65", "FileSize": "33554432", "Format": "Matroska"},
    {"@type": "Video", "Format": "HEVC", "transfer_characteristics": "BT.709", "Duration": "37.162"},
]}}
FF = {"streams": [], "format": {}}


def _run(monkeypatch, **kw):
    monkeypatch.setattr(analysis, "probe_metadata", lambda path: (MI, FF))
    monkeypatch.setattr(analysis, "score_confidence", lambda **k: 95)
    return analysis._analyze_file_inner("nowhere.mkv", skip_dovi_scan=True, **kw)


# --- B5 -------------------------------------------------------------------------------------------

def test_b5_sample_only_scan_is_not_very_high(monkeypatch):
    result = _run(monkeypatch, size_override_bytes=13_687_435_930)
    assert result["confidence_score"] <= 69
    assert result["confidence_label"] != "Very High"
    assert result["confidence_basis"] == "sample"
    assert "based on a sample" in result["insights"]
    assert "95" not in result["insights"]


def test_b5_full_local_scan_keeps_its_value(monkeypatch):
    result = _run(monkeypatch)
    assert result["confidence_score"] == 95
    assert result["confidence_label"] == "Very High"
    assert result["confidence_basis"] == "full"
    assert "based on a sample" not in result["insights"]


# --- B1 -------------------------------------------------------------------------------------------

class _Suite:
    """A client whose engine reports the sparse file's apparent size as the probed bytes (what the engine does today)."""
    def __init__(self, record):
        self.record = record

    def facts_partial(self, path, **kwargs):
        return {"records": [copy.deepcopy(self.record)]}


def _record(size):
    return {"id": "x" * 40, "facts_version": 3, "container": {"size_bytes": size},
            "source": {"path": "p.mp4", "partial": True, "probed_bytes": size, "probe_coverage": "head_tail",
                       "real_name": "A.mp4", "caveats": []}}


def _row(**extra):
    return dict(key="k", path="p.mp4", real_name="A.mp4", real_size=28_214_489_521, coverage="head_tail", **extra)


def test_b1_probed_bytes_is_what_was_downloaded_and_size_keeps_its_own_field():
    client = _Suite(_record(28_214_489_521))
    row = ms.partial_facts([_row(downloaded_bytes=104_857_600)], lambda s: None, lambda: False, client=client)[0]
    assert row["record"]["source"]["probed_bytes"] == 104_857_600
    assert row["record"]["container"]["size_bytes"] == 28_214_489_521


def test_b1_old_rows_without_a_download_count_keep_the_engine_value():
    client = _Suite(_record(33_554_432))
    row = ms.partial_facts([dict(_row(), coverage="head")], lambda s: None, lambda: False, client=client)[0]
    assert row["record"]["source"]["probed_bytes"] == 33_554_432


def test_b1_download_count_is_pieces_held_capped_at_the_file():
    piece = 16 * 2**20

    class Handle:
        def have_piece(self, p):
            return p != 5            # one wanted piece never arrived
    wanted = [0, 1, 2, 5, 900]
    # QA round 4, B1: (range offset, range size) and each piece counts only its overlap with the range
    assert magnet.downloaded_bytes(Handle(), piece, wanted, 0, 28_214_489_521) == 4 * piece
    assert magnet.downloaded_bytes(Handle(), piece, wanted, 0, 10 * 2**20) == 10 * 2**20
