#!/usr/bin/env python3
from __future__ import annotations

import runtime_bootstrap  # noqa: F401  (MUST be first: loads torch before numpy/cv2/scipy)
import argparse
import gc
import json
import sys
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config import DEFAULT_CONFIG
from video_comparator import MovieVideoComparator, _json_safe

try:
    from rl.weight_adapter import apply_tuning_profile, reset_tuning_profile
except Exception:  # pragma: no cover - optional helper module
    apply_tuning_profile = None
    reset_tuning_profile = None


REFERENCE_PATH = Path("REFERENCE.json")
REPORT_JSON = Path("reports/reference_eval_latest.json")
REPORT_MD = Path("reports/reference_eval_latest.md")

EXPECTED_OUTCOMES: Dict[str, Dict[str, str]] = {
    "TC01": {"winner": "B", "confidence": "medium"},
    "TC02": {"winner": "B", "confidence": "high"},
    "TC03": {"winner": "A", "confidence": "medium"},
    "TC04": {"winner": "A", "confidence": "high"},
    "TC05": {"winner": "A", "confidence": "high"},
    "TC06": {"winner": "tie", "confidence": "low"},
}

FAILURE_TAXONOMY = [
    "possible_dv_bias",
    "source_hierarchy_failure",
    "hdr_handling_issue",
    "noise_vs_grain_confusion",
    "compression_detection_weak",
    "alignment_or_sampling_issue",
    "confidence_overstatement",
    "confidence_understatement",
    "metadata_rule_overreach",
    "tie_handling_failure",
]


@dataclass
class CasePaths:
    a_path: str
    b_path: str
    a_meta: Dict[str, Any]
    b_meta: Dict[str, Any]


def _winner_to_label(winner: str) -> str:
    if winner == "video1":
        return "A"
    if winner == "video2":
        return "B"
    return "tie"


def _infer_source_tier(path: str) -> str:
    p = path.lower()
    if "remux" in p:
        return "remux"
    if "web-dl" in p or "webdl" in p:
        return "web-dl"
    if "webrip" in p:
        return "webrip"
    if "encode" in p or "x265" in p or "x264" in p or "bdrip" in p:
        return "encode"
    return "unknown"


def _extract_case_paths(test: Dict[str, Any]) -> CasePaths:
    inputs = test.get("inputs", [])
    by_label = {str(i.get("label", "")).upper(): i for i in inputs}
    a = by_label.get("A", inputs[0] if inputs else {})
    b = by_label.get("B", inputs[1] if len(inputs) > 1 else {})
    return CasePaths(
        a_path=str(a.get("path", "")),
        b_path=str(b.get("path", "")),
        a_meta=a,
        b_meta=b,
    )


def _build_config(sample_count: int, no_cache: bool):
    cfg = deepcopy(DEFAULT_CONFIG)
    cfg.precision_mode = True
    cfg.random_seed = 1337
    cfg.enable_smart_sampling = True
    cfg.enable_video_alignment = True
    cfg.enable_streaming = True
    cfg.auto_adjust_samples = True
    cfg.sample_count = int(sample_count)
    cfg.cache_enabled = not bool(no_cache)
    cfg.generate_html_report = False
    cfg.verbose = True
    return cfg


def _confidence_target_floor(conf_label: str) -> float:
    label = (conf_label or "").lower()
    if label == "high":
        return 60.0
    if label == "medium":
        return 45.0
    return 30.0


def classify_issues(
    expected: Dict[str, Any],
    actual: Dict[str, Any],
    case_paths: CasePaths,
) -> List[str]:
    issues: List[str] = []
    expected_winner = expected["winner"]
    actual_winner = actual.get("winner", "tie")
    confidence = float(actual.get("confidence", 0.0) or 0.0)
    hard_rule = str(actual.get("hard_rule_applied") or "")
    decision_stage = str(actual.get("decision_stage") or "")
    hdr_mode = str(actual.get("hdr_analysis_mode") or "")
    alignment_conf = actual.get("alignment_confidence")
    v1_wins = int(actual.get("video1_wins", 0) or 0)
    v2_wins = int(actual.get("video2_wins", 0) or 0)
    axis_results = actual.get("axis_results", []) or []

    if hard_rule and abs(v1_wins - v2_wins) <= 1:
        issues.append("metadata_rule_overreach")
    if decision_stage in {"hard_rules", "tie_break"} and hard_rule and expected_winner == "tie" and actual_winner != "tie":
        issues.append("metadata_rule_overreach")

    if expected_winner != "tie" and actual_winner != expected_winner and confidence >= 70.0:
        issues.append("confidence_overstatement")
    if expected_winner == "tie" and actual_winner != "tie" and confidence > 60.0:
        issues.append("tie_handling_failure")
        issues.append("confidence_overstatement")

    if expected_winner != "tie" and actual_winner == expected_winner:
        min_expected = _confidence_target_floor(expected.get("confidence", "medium"))
        if confidence < (min_expected - 10.0):
            issues.append("confidence_understatement")

    if isinstance(alignment_conf, (int, float)) and float(alignment_conf) < 0.75:
        issues.append("alignment_or_sampling_issue")
    adequacy = ((actual.get("sample_adequacy") or {}).get("adequacy") if isinstance(actual.get("sample_adequacy"), dict) else None)
    if isinstance(adequacy, (int, float)) and float(adequacy) < 0.80:
        issues.append("alignment_or_sampling_issue")

    a_hdr = str((case_paths.a_meta.get("video") or {}).get("hdr", "")).upper()
    b_hdr = str((case_paths.b_meta.get("video") or {}).get("hdr", "")).upper()
    if "DV" in hard_rule.upper() or "DYNAMIC_RANGE" in hard_rule.upper():
        if expected_winner != actual_winner:
            issues.append("possible_dv_bias")
    if "FALLBACK_PARTIAL" in hdr_mode.upper() and "DYNAMIC_RANGE" in hard_rule.upper():
        issues.append("possible_dv_bias")

    if expected_winner != actual_winner and ("HDR" in hard_rule.upper() or "MIXED_FORMATS" in hdr_mode.upper()):
        issues.append("hdr_handling_issue")
    if expected_winner != actual_winner and ("SDR" in a_hdr or "SDR" in b_hdr):
        issues.append("hdr_handling_issue")

    a_src = _infer_source_tier(case_paths.a_path)
    b_src = _infer_source_tier(case_paths.b_path)
    if expected_winner == "A" and a_src == "remux" and actual_winner == "B":
        issues.append("source_hierarchy_failure")
    if expected_winner == "B" and b_src == "remux" and actual_winner == "A":
        issues.append("source_hierarchy_failure")

    noise_axis = next((x for x in axis_results if str(x.get("name", "")).lower() == "noise_handling"), None)
    if noise_axis and expected_winner != "tie":
        axis_winner = _winner_to_label(str(noise_axis.get("winner", "tie")))
        if axis_winner not in {"tie", expected_winner} and actual_winner != expected_winner:
            issues.append("noise_vs_grain_confusion")

    compression_axis = next((x for x in axis_results if str(x.get("name", "")).lower() == "compression_damage"), None)
    if compression_axis and expected_winner != "tie":
        margin = float(compression_axis.get("margin", 0.0) or 0.0)
        if actual_winner != expected_winner and margin < 3.0:
            issues.append("compression_detection_weak")

    # stable unique issue order
    uniq: List[str] = []
    for issue in issues:
        if issue in FAILURE_TAXONOMY and issue not in uniq:
            uniq.append(issue)
    return uniq


def _suggestions_for_issues(issues: List[str]) -> List[str]:
    mapping = {
        "possible_dv_bias": "Reduce DV/dynamic-range rule influence when fallback_partial or low evidence.",
        "source_hierarchy_failure": "Increase source hierarchy guardrails unless 2+ decisive visual axes disagree.",
        "hdr_handling_issue": "Gate HDR hard rules behind verified DV-aware path and stronger axis separation.",
        "noise_vs_grain_confusion": "Re-check grain/noise thresholds for film-grain friendly behavior.",
        "compression_detection_weak": "Increase compression-axis sensitivity for low-margin close cases.",
        "alignment_or_sampling_issue": "Increase sample density or tighten low-alignment demotion.",
        "confidence_overstatement": "Lower confidence caps for near-ties and metadata-driven outcomes.",
        "confidence_understatement": "Relax confidence dampening when multiple decisive axes agree.",
        "metadata_rule_overreach": "Demote metadata tie-breaks to annotation unless evidence thresholds are met.",
        "tie_handling_failure": "Require tie or low-confidence soft preference on near-even axis outcomes.",
    }
    return [mapping[i] for i in issues if i in mapping]


def _evaluate_correctness(expected: Dict[str, Any], actual_winner: str, confidence: float) -> Tuple[str, str]:
    expected_winner = expected["winner"]
    target = str(expected.get("confidence", "medium")).lower()

    if expected_winner == "tie":
        if actual_winner == "tie":
            return "pass", "low"
        if confidence <= 55.0:
            return "acceptable", "low"
        return "fail", "high" if confidence >= 70.0 else "medium"

    if actual_winner != expected_winner:
        return "fail", "high" if confidence >= 70.0 else "medium"

    if target == "high" and confidence < 55.0:
        return "acceptable", "low"
    if target == "medium" and confidence < 40.0:
        return "acceptable", "low"
    return "pass", "low"


def _run_real_case(case: Dict[str, Any], config, timeout_tag: str = "") -> Dict[str, Any]:
    def _release_case_resources() -> None:
        gc.collect()
        try:
            import cupy as cp  # type: ignore
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
        except Exception:
            pass
        try:
            import torch  # type: ignore
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    case_paths = _extract_case_paths(case)
    a_exists = Path(case_paths.a_path).exists()
    b_exists = Path(case_paths.b_path).exists()
    if not a_exists or not b_exists:
        missing = []
        if not a_exists:
            missing.append("A")
        if not b_exists:
            missing.append("B")
        return {
            "winner": "tie",
            "winner_raw": "tie",
            "confidence": 0.0,
            "decision_stage": "unavailable",
            "decision_reasons": [],
            "hard_rule_applied": None,
            "hdr_warnings": [f"Missing input files: {', '.join(missing)}"],
            "hdr_analysis_mode": "unknown",
            "alignment_confidence": None,
            "alignment_method": None,
            "axis_results": [],
            "video1_wins": 0,
            "video2_wins": 0,
            "ties": 0,
            "sample_adequacy": {},
            "runtime_seconds": 0.0,
            "error": "missing_files",
        }

    start = time.time()
    comparator = None
    results = None
    try:
        comparator = MovieVideoComparator(case_paths.a_path, case_paths.b_path, config=config)
        results = comparator.compare_videos()
        comp = results.get("comparison", {})
        winner_raw = str(comp.get("winner", "tie"))
        return {
            "winner": _winner_to_label(winner_raw),
            "winner_raw": winner_raw,
            "confidence": float(comp.get("confidence_score", 0.0) or 0.0),
            "decision_stage": comp.get("decision_stage") or "",
            "decision_reasons": list(comp.get("decision_reasons") or []),
            "hard_rule_applied": comp.get("hard_rule_applied"),
            "hdr_warnings": list(comp.get("hdr_warnings") or []),
            "hdr_analysis_mode": comp.get("hdr_analysis_mode") or "standard",
            "alignment_confidence": comp.get("alignment_confidence"),
            "alignment_method": comp.get("alignment_method"),
            "axis_results": list(comp.get("axis_results") or []),
            "video1_wins": int(comp.get("video1_wins", 0) or 0),
            "video2_wins": int(comp.get("video2_wins", 0) or 0),
            "ties": int(comp.get("ties", 0) or 0),
            "sample_adequacy": comp.get("sample_adequacy") or {},
            "runtime_seconds": float(comp.get("elapsed_seconds", 0.0) or (time.time() - start)),
            "error": None,
        }
    except Exception as exc:
        return {
            "winner": "tie",
            "winner_raw": "tie",
            "confidence": 0.0,
            "decision_stage": "error",
            "decision_reasons": [],
            "hard_rule_applied": None,
            "hdr_warnings": [f"Comparator error{timeout_tag}: {exc}"],
            "hdr_analysis_mode": "unknown",
            "alignment_confidence": None,
            "alignment_method": None,
            "axis_results": [],
            "video1_wins": 0,
            "video2_wins": 0,
            "ties": 0,
            "sample_adequacy": {},
            "runtime_seconds": float(time.time() - start),
            "error": str(exc),
        }
    finally:
        comparator = None
        results = None
        _release_case_resources()


def evaluate_case(case: Dict[str, Any], config) -> Dict[str, Any]:
    test_id = str(case.get("id", "")).upper()
    expected = EXPECTED_OUTCOMES.get(test_id, {"winner": "tie", "confidence": "low"})
    actual = _run_real_case(case, config=config)
    correctness, severity = _evaluate_correctness(expected, actual["winner"], float(actual.get("confidence", 0.0)))
    case_paths = _extract_case_paths(case)
    issues = classify_issues(expected, actual, case_paths)
    suggestions = _suggestions_for_issues(issues)

    if actual.get("error") and correctness != "fail":
        correctness = "fail"
        severity = "high"

    return {
        "test_id": test_id,
        "title": case.get("title", ""),
        "expected": expected,
        "actual": actual,
        "correctness": correctness,
        "severity": severity,
        "issues": issues,
        "suggestions": suggestions,
        "inputs": {
            "A": case_paths.a_path,
            "B": case_paths.b_path,
        },
    }


def _count_issues(cases: List[Dict[str, Any]]) -> Dict[str, int]:
    counts = {name: 0 for name in FAILURE_TAXONOMY}
    for case in cases:
        for issue in case.get("issues", []):
            if issue in counts:
                counts[issue] += 1
    return counts


def write_markdown(report: Dict[str, Any], output_path: Path) -> None:
    summary = report["summary"]
    lines = [
        "# Reference Evaluation",
        "",
        f"- Generated at: {report['generated_at']}",
        f"- Total: {summary['total']}",
        f"- Pass: {summary['pass']}",
        f"- Acceptable: {summary['acceptable']}",
        f"- Fail: {summary['fail']}",
        f"- Accuracy: {summary['accuracy_percent']:.1f}%",
        "",
        "## Case Table",
        "",
        "| ID | Expected | Actual | Confidence | Correctness | Decision | Hard Rule | Alignment |",
        "|---|---|---|---:|---|---|---|---|",
    ]

    for case in report["cases"]:
        actual = case["actual"]
        lines.append(
            f"| {case['test_id']} | {case['expected']['winner']} | {actual['winner']} | "
            f"{float(actual.get('confidence', 0.0)):.1f} | {case['correctness']} | "
            f"{actual.get('decision_stage') or '-'} | {actual.get('hard_rule_applied') or '-'} | "
            f"{actual.get('alignment_confidence') if actual.get('alignment_confidence') is not None else '-'} |"
        )

    lines.extend([
        "",
        "## Failure Taxonomy Counts",
        "",
    ])
    for key, value in report.get("issue_counts", {}).items():
        lines.append(f"- {key}: {value}")

    lines.extend(["", "## Per-Case Notes", ""])
    for case in report["cases"]:
        actual = case["actual"]
        lines.append(f"### {case['test_id']} — {case['title']}")
        lines.append(f"- Expected: {case['expected']['winner']} ({case['expected']['confidence']})")
        lines.append(f"- Actual: {actual['winner']} ({float(actual.get('confidence', 0.0)):.1f})")
        lines.append(f"- Axis wins: V1={actual.get('video1_wins', 0)}, V2={actual.get('video2_wins', 0)}, ties={actual.get('ties', 0)}")
        lines.append(f"- HDR mode: {actual.get('hdr_analysis_mode')}")
        if case.get("issues"):
            lines.append(f"- Issues: {', '.join(case['issues'])}")
        if case.get("suggestions"):
            for suggestion in case["suggestions"]:
                lines.append(f"  - Suggestion: {suggestion}")
        lines.append("")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def run_reference_evaluation(
    reference_path: Path = REFERENCE_PATH,
    report_json_path: Path = REPORT_JSON,
    report_md_path: Path = REPORT_MD,
    tuning_path: Optional[Path] = Path("config/reference_tuning.json"),
    sample_count: int = 45,
    no_cache: bool = True,
    apply_tuning: bool = True,
    case_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    previous_summary = None
    if report_json_path.exists():
        try:
            previous_summary = json.loads(report_json_path.read_text(encoding="utf-8")).get("summary")
        except Exception:
            previous_summary = None

    tuning_applied = {}
    if apply_tuning and tuning_path and tuning_path.exists() and apply_tuning_profile:
        tuning_applied = apply_tuning_profile(str(tuning_path))

    try:
        payload = json.loads(reference_path.read_text(encoding="utf-8"))
        tests = payload.get("tests", [])
        if case_ids:
            selected = {c.strip().upper() for c in case_ids if c and str(c).strip()}
            tests = [t for t in tests if str(t.get("id", "")).upper() in selected]
        config = _build_config(sample_count=sample_count, no_cache=no_cache)
        cases = [evaluate_case(test, config=config) for test in tests]

        passed = sum(1 for c in cases if c["correctness"] == "pass")
        acceptable = sum(1 for c in cases if c["correctness"] == "acceptable")
        failed = sum(1 for c in cases if c["correctness"] == "fail")
        total = len(cases)
        accuracy = (passed / total * 100.0) if total else 0.0
        issue_counts = _count_issues(cases)

        report = {
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "reference_path": str(reference_path),
            "tuning_path": str(tuning_path) if tuning_path else None,
            "tuning_applied": tuning_applied,
            "previous_summary": previous_summary,
            "summary": {
                "total": total,
                "pass": passed,
                "acceptable": acceptable,
                "fail": failed,
                "accuracy_percent": accuracy,
            },
            "issue_counts": issue_counts,
            "cases": cases,
        }

        report_json_path.parent.mkdir(parents=True, exist_ok=True)
        # default=str: numpy scalars / odd values must not abort the write AFTER a
        # multi-hour evaluation has already finished. _json_safe: NaN -> null (valid JSON).
        report_json_path.write_text(
            json.dumps(_json_safe(report), indent=2, default=str), encoding="utf-8")
        write_markdown(report, report_md_path)
    finally:
        # The tuning profile is process-global state: always restore it, even if a case
        # or the report write raised, or later work in this process runs with stale tuning.
        if apply_tuning and reset_tuning_profile:
            reset_tuning_profile()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real reference-case evaluation against REFERENCE.json")
    parser.add_argument("--reference", default=str(REFERENCE_PATH), help="Path to REFERENCE.json")
    parser.add_argument("--output-json", default=str(REPORT_JSON), help="Output JSON report path")
    parser.add_argument("--output-md", default=str(REPORT_MD), help="Output markdown report path")
    parser.add_argument("--tuning", default="config/reference_tuning.json", help="Path to tuning profile JSON")
    parser.add_argument("--sample-count", type=int, default=45, help="Comparator sample count per case")
    parser.add_argument("--use-cache", action="store_true", help="Use comparator cache (default: disabled)")
    parser.add_argument("--no-tuning", action="store_true", help="Do not apply tuning profile during run")
    parser.add_argument("--cases", default="", help="Comma-separated case IDs to run (default: all)")
    args = parser.parse_args()

    case_ids = [c.strip() for c in str(args.cases).split(",") if c.strip()]

    report = run_reference_evaluation(
        reference_path=Path(args.reference),
        report_json_path=Path(args.output_json),
        report_md_path=Path(args.output_md),
        tuning_path=Path(args.tuning) if args.tuning else None,
        sample_count=int(args.sample_count),
        no_cache=not bool(args.use_cache),
        apply_tuning=not bool(args.no_tuning),
        case_ids=case_ids or None,
    )

    summary = report["summary"]
    print(
        f"Reference evaluation complete: {summary['pass']} pass, {summary['acceptable']} acceptable, "
        f"{summary['fail']} fail (accuracy {summary['accuracy_percent']:.1f}%)."
    )
    # A case whose comparison could not run at all (missing file, decoder error) is a
    # tooling failure, not a verdict: exit non-zero so scripts/CI notice.
    errored = [c["test_id"] for c in report["cases"] if (c.get("actual") or {}).get("error")]
    if errored:
        print(f"ERROR: {len(errored)} case(s) could not be evaluated: {', '.join(errored)}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
