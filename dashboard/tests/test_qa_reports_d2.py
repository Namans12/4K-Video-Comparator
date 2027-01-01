"""QA round 2026-12-14, task D2 (A02, X4, X5): every report names its own pair, in the report's own order."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import comparison_contracts as cc
import comparison_runs as cr
from test_comparison_runs import FakeSuite, request, run_to_end, seams  # noqa: F401

STEM = "Movie.Name.2026"
LONG = {"A": f"{STEM}.2160p.WEB-DL.DDP5.1.Atmos.H.265-BYNDR.mkv", "B": f"{STEM}.2160p.DV.HDR10+[Ben The Men].mp4",
        "C": f"{STEM}.2160p.WEB.h265-ETHEL.mkv"}


class SharedStemSuite(FakeSuite):
    """Writes three reports that share one file-name stem; pair 2 is in the reverse of the compare document's a/b order."""

    def compare(self, paths, out_dir, mode="fast", top=4, **kwargs):
        self._call("compare", dict(kwargs, paths=list(paths), out_dir=out_dir, mode=mode))
        doc = copy.deepcopy(self.compare_doc)
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        for n, pair in enumerate(doc["pairs"]):
            first, second = pair["a"][0], pair["b"][0]
            if n == 1:
                first, second = second, first          # the report's VIDEO1/VIDEO2 order differs from a/b
            path = Path(out_dir) / f"{STEM}_vs_{STEM}_accurate_{n:02d}abcdef12.json"
            path.write_text(json.dumps({"video1": {"filename": LONG[first]}, "video2": {"filename": LONG[second]}}),
                            encoding="utf-8", newline="\n")
            path.with_suffix(".txt").write_text("text report", encoding="utf-8", newline="\n")
            pair["report"] = str(path)
        return doc


def test_report_refs_carry_each_pairs_own_names(seams):
    client = SharedStemSuite()
    run_id, _ = run_to_end(request("overall", "full"), client)
    result = cr.store.result(run_id)
    assert cc.validate_run_result(result) == result
    refs = result["reports"]
    assert len(refs) == 6
    pairs = [tuple(r["pair"]) for r in refs]
    assert len(set(pairs)) == 3
    assert (LONG["C"], LONG["A"]) in pairs and (LONG["A"], LONG["C"]) not in pairs     # the report's own orientation
    assert all(a != b for a, b in pairs)
    # sorted by pair: the two reports of one pair sit next to each other, json before text
    assert [p for i, p in enumerate(pairs) if i == 0 or p != pairs[i - 1]] == sorted(set(pairs), key=lambda p: [x.lower() for x in p])
    for i in range(0, 6, 2):
        assert refs[i]["pair"] == refs[i + 1]["pair"] and (refs[i]["kind"], refs[i + 1]["kind"]) == ("json", "text")


def test_pair_falls_back_to_the_compare_labels_when_the_json_has_no_names(seams):
    client = FakeSuite()
    run_id, _ = run_to_end(request("overall", "full"), client)
    refs = cr.store.result(run_id)["reports"]
    assert {tuple(r["pair"]) for r in refs} == {("A.mkv", "B.mkv"), ("A.mkv", "C.mkv"), ("B.mkv", "C.mkv")}


def test_report_ref_contract_accepts_a_pair_and_stays_valid_without_one():
    base = {"report_id": "r1", "name": "x.json", "kind": "json", "url": "/comparison/runs/run-1/reports/r1", "sha256": "0" * 64}
    assert cc.ReportRef.model_validate(dict(base, pair=["a.mkv", "b.mkv"])).pair == ["a.mkv", "b.mkv"]
    assert cc.ReportRef.model_validate(base).pair is None
    for bad in (["only"], ["a", "b", "c"], ["a", ""]):
        try:
            cc.ReportRef.model_validate(dict(base, pair=bad))
        except ValueError:
            continue
        raise AssertionError(bad)
