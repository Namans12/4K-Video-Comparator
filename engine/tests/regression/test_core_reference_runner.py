"""Regression tests for reference_runner.py / validation_runner.py robustness fixes."""
import json
import sys

import numpy as np
import pytest

import reference_runner


def _write_reference(path, n=1):
    path.write_text(json.dumps({"tests": [
        {"id": f"TC0{i + 1}", "title": "t",
         "inputs": [{"label": "A", "path": "A.mkv"}, {"label": "B", "path": "B.mkv"}]}
        for i in range(n)]}), encoding="utf-8")


def _actual(**over):
    base = {
        "winner": "B", "winner_raw": "video2", "confidence": 61.0, "decision_stage": "weighted",
        "decision_reasons": [], "hard_rule_applied": None, "hdr_warnings": [],
        "hdr_analysis_mode": "standard", "alignment_confidence": 0.92, "alignment_method": "fp",
        "axis_results": [], "video1_wins": 1, "video2_wins": 3, "ties": 5,
        "sample_adequacy": {"adequacy": 1.0}, "runtime_seconds": 1.0, "error": None,
    }
    base.update(over)
    return base


def test_tuning_profile_is_reset_even_when_the_run_raises(tmp_path, monkeypatch):
    """apply_tuning_profile mutates process-global state; the reset used to run only on the
    success path, so a bad REFERENCE.json (or any failure) left stale tuning applied."""
    calls = []
    monkeypatch.setattr(reference_runner, "apply_tuning_profile", lambda p: calls.append("apply") or {"x": 1})
    monkeypatch.setattr(reference_runner, "reset_tuning_profile", lambda: calls.append("reset"))
    tuning = tmp_path / "tuning.json"
    tuning.write_text("{}", encoding="utf-8")
    bad_ref = tmp_path / "REFERENCE.json"
    bad_ref.write_text("{ not json", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        reference_runner.run_reference_evaluation(
            reference_path=bad_ref, report_json_path=tmp_path / "o.json",
            report_md_path=tmp_path / "o.md", tuning_path=tuning, apply_tuning=True)
    assert calls == ["apply", "reset"]


def test_report_with_numpy_float32_and_nan_is_still_written_as_valid_json(tmp_path, monkeypatch):
    """json.dumps on a numpy float32 raised TypeError AFTER the whole evaluation had run,
    losing every result; NaN was written as the invalid bare token NaN."""
    ref = tmp_path / "REFERENCE.json"
    _write_reference(ref)
    monkeypatch.setattr(
        reference_runner, "_run_real_case",
        lambda case, config, timeout_tag="": _actual(
            runtime_seconds=np.float32(1.5),
            axis_results=[{"name": "noise_handling", "winner": "video2", "margin": float("nan")}]))
    out_json = tmp_path / "o.json"
    reference_runner.run_reference_evaluation(
        reference_path=ref, report_json_path=out_json, report_md_path=tmp_path / "o.md",
        tuning_path=None, apply_tuning=False)

    def reject(name):
        raise ValueError(f"invalid constant {name}")

    data = json.loads(out_json.read_text(encoding="utf-8"), parse_constant=reject)
    assert data["cases"][0]["actual"]["axis_results"][0]["margin"] is None


def test_main_exits_nonzero_when_a_case_could_not_be_evaluated(tmp_path, monkeypatch, capsys):
    ref = tmp_path / "REFERENCE.json"
    _write_reference(ref, n=2)

    def fake_run(case, config, timeout_tag=""):
        return _actual(error="missing_files") if case["id"] == "TC02" else _actual()

    monkeypatch.setattr(reference_runner, "_run_real_case", fake_run)
    monkeypatch.setattr(sys, "argv", [
        "reference_runner", "--reference", str(ref), "--output-json", str(tmp_path / "o.json"),
        "--output-md", str(tmp_path / "o.md"), "--no-tuning"])
    with pytest.raises(SystemExit) as exc:
        reference_runner.main()
    assert exc.value.code == 1
    assert "TC02" in capsys.readouterr().err


def test_main_exits_zero_when_all_cases_ran(tmp_path, monkeypatch):
    ref = tmp_path / "REFERENCE.json"
    _write_reference(ref)
    monkeypatch.setattr(reference_runner, "_run_real_case", lambda case, config, timeout_tag="": _actual())
    monkeypatch.setattr(sys, "argv", [
        "reference_runner", "--reference", str(ref), "--output-json", str(tmp_path / "o.json"),
        "--output-md", str(tmp_path / "o.md"), "--no-tuning"])
    reference_runner.main()  # returns normally -> exit code 0


def test_validation_runner_uses_sys_exit_not_site_builtin():
    """exit() is injected by the `site` module and is absent under `python -S` / embedded
    interpreters without site; the CLI must use sys.exit."""
    import re
    from pathlib import Path
    src = (Path(__file__).resolve().parents[2] / "validation_runner.py").read_text(encoding="utf-8")
    assert not re.search(r"^\s*exit\(", src, flags=re.MULTILINE)
    assert "sys.exit(" in src
