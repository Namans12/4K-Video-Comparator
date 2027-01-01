import json

import reference_runner


def test_reference_runner_outputs_reports(tmp_path, monkeypatch):
    reference_path = tmp_path / "REFERENCE.json"
    reference_path.write_text(
        json.dumps(
            {
                "tests": [
                    {
                        "id": "TC01",
                        "title": "Smoke",
                        "inputs": [
                            {"label": "A", "path": "A.mkv", "video": {"hdr": "HDR10"}},
                            {"label": "B", "path": "B.mkv", "video": {"hdr": "HDR10"}},
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        reference_runner,
        "_run_real_case",
        lambda case, config, timeout_tag="": {
            "winner": "B",
            "winner_raw": "video2",
            "confidence": 61.0,
            "decision_stage": "weighted_scoring",
            "decision_reasons": ["AXIS_SCORE"],
            "hard_rule_applied": None,
            "hdr_warnings": [],
            "hdr_analysis_mode": "standard",
            "alignment_confidence": 0.92,
            "alignment_method": "fingerprint_matching",
            "axis_results": [],
            "video1_wins": 1,
            "video2_wins": 3,
            "ties": 5,
            "sample_adequacy": {"adequacy": 1.0},
            "runtime_seconds": 1.0,
            "error": None,
        },
    )

    out_json = tmp_path / "reference_eval_latest.json"
    out_md = tmp_path / "reference_eval_latest.md"
    report = reference_runner.run_reference_evaluation(
        reference_path=reference_path,
        report_json_path=out_json,
        report_md_path=out_md,
        tuning_path=None,
        apply_tuning=False,
    )

    assert out_json.exists()
    assert out_md.exists()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert "summary" in payload
    assert "cases" in payload
    assert payload["cases"][0]["test_id"] == "TC01"
    assert report["summary"]["total"] == 1
