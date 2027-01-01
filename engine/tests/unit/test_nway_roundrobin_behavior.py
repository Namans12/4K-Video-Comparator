from types import SimpleNamespace

import pytest


vcg = pytest.importorskip("video_comparator_gui")
RoundRobinComparisonDialog = vcg.RoundRobinComparisonDialog


def _make_dialog_stub():
    dlg = RoundRobinComparisonDialog.__new__(RoundRobinComparisonDialog)
    dlg._video_ids = ["a", "b"]
    dlg._video_names = {"a": "A.mkv", "b": "B.mkv"}
    dlg.video_stats = {}
    dlg._init_video_stats()
    return dlg


def test_roundrobin_classification_normalization():
    hard = SimpleNamespace(classification="tie", decision_stage="hard_rules")
    assert RoundRobinComparisonDialog._normalize_roundrobin_classification(hard, "video1") == "hard_win"

    soft = SimpleNamespace(classification="equivalence", decision_stage="")
    assert RoundRobinComparisonDialog._normalize_roundrobin_classification(soft, "video1") == "soft_preference"

    tie = SimpleNamespace(classification="equivalence", decision_stage="")
    assert RoundRobinComparisonDialog._normalize_roundrobin_classification(tie, "tie") == "equivalence"

    equiv_override = SimpleNamespace(classification="equivalence", decision_stage="equivalence_override")
    assert RoundRobinComparisonDialog._normalize_roundrobin_classification(equiv_override, "tie") == "equivalence"


def test_apply_result_to_stats_preserves_pair_fields():
    dlg = _make_dialog_stub()
    row = {
        "video1_id": "a",
        "video2_id": "b",
        "winner": "video1",
        "classification": "tie",  # should normalize to soft_preference
        "confidence": 62.5,
        "v1_score": 70.0,
        "v2_score": 66.0,
        "alignment_confidence": 0.93,
        "hdr_analysis_mode": "fallback_partial",
        "audio1": "E-AC-3 6ch, 768 kbps",
        "audio2": "TrueHD 8ch, 3200 kbps",
    }

    dlg._apply_result_to_stats(row)

    assert row["classification"] == "soft_preference"
    assert row["alignment_confidence"] == pytest.approx(0.93)
    assert row["hdr_analysis_mode"] == "fallback_partial"
    assert row["audio1"] == "E-AC-3 6ch, 768 kbps"
    assert row["audio2"] == "TrueHD 8ch, 3200 kbps"
    assert dlg.video_stats["a"]["wins"] == 1
    assert dlg.video_stats["b"]["losses"] == 1
    assert dlg.video_stats["a"]["total_confidence"] == pytest.approx(62.5)


def test_apply_result_to_stats_handles_equivalence():
    dlg = _make_dialog_stub()
    row = {
        "video1_id": "a",
        "video2_id": "b",
        "winner": "tie",
        "classification": "equivalence",
        "confidence": 0.0,
        "v1_score": 50.0,
        "v2_score": 50.0,
    }
    dlg._apply_result_to_stats(row)

    assert dlg.video_stats["a"]["ties"] == 1
    assert dlg.video_stats["b"]["ties"] == 1
    assert dlg.video_stats["a"]["equivalences"] == 1
    assert dlg.video_stats["b"]["equivalences"] == 1
    assert dlg.video_stats["a"]["points"] == pytest.approx(0.5)
    assert dlg.video_stats["b"]["points"] == pytest.approx(0.5)
