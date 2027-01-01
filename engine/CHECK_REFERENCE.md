# CHECK_REFERENCE.md

## Purpose

This file is the execution brief for the agent that must validate and tune this repo against the tracked reference cases.

Do not build a separate toy RL project.
Do not create a parallel comparator architecture.
Work inside the existing codebase and improve the real app.

## Source Of Truth

Use these three files together:

1. `REFERENCE.md`
Human-readable intent for each comparison case.

2. `REFERENCE.json`
Machine-readable list of comparison inputs.

3. `CHECK_REFERENCE.md`
This execution and tuning brief.

## Repo Reality

This repository already has the core system:

- `enhanced_comparator.py`
- `video_comparator.py`
- `decision_engine.py`
- `axis_scoring.py`
- `validation_runner.py`
- `tests/unit/`
- `tests/regression/`

The job is not to invent a new framework.
The job is to make the existing comparator behave correctly on the tracked cases, verify it, log it, and tighten weights/rules/confidence where needed.

## Agent Type

Use a coding agent that can read the repo, edit files, run Python, and run tests.

Recommended mode:

- Primary agent: implementation / debugging agent
- Optional helper: code explorer agent for reading only

No special skill is required.
If a skill must be selected, prefer a general coding workflow, not browser or image skills.

## Hard Constraints

- Do not replace the existing comparator with a new RL scaffold.
- Do not delete or ignore current tests.
- Do not add metadata-only bonuses that bypass measured quality.
- Do not blindly favor Dolby Vision.
- Do not allow SDR to beat HDR unless HDR is actually broken.
- REMUX should generally beat encode unless measured evidence and existing policy clearly justify otherwise.
- Confidence must be conservative on close calls.
- Keep all tuning explainable.

## Files You May Need To Edit

Primary tuning files:

- `axis_scoring.py`
- `decision_engine.py`
- `enhanced_comparator.py`
- `validation_runner.py`

Expected support files:

- `tests/unit/test_axis_scoring_precision.py`
- `tests/unit/test_enhanced_decision_gating.py`
- `tests/unit/test_confidence_rules.py`
- `tests/regression/test_behavior.py`

Files you may create if missing:

- `reference_runner.py`
- `reports/reference_eval_latest.json`
- `reports/reference_eval_latest.md`
- `tests/regression/test_reference_cases.py`

## Required Outcome

Implement a real reference-case evaluation loop that:

1. Reads `REFERENCE.json`
2. Uses expectation data from `CHECK_REFERENCE.md` and `REFERENCE.md`
3. Runs the actual comparator on each pair
4. Captures:
   - winner
   - confidence
   - axis results
   - decision stage
   - decision reasons
   - hard rule used
   - HDR or DV warnings
   - alignment confidence if present
5. Compares actual outcome against expected outcome
6. Produces a structured report
7. Identifies failure patterns
8. Tunes weights / gates / confidence logic where justified
9. Re-runs validation and records before/after results

## Expected Outcomes Per Test

Use these as the expected labels:

- `TC01` expected winner: `B`
- `TC02` expected winner: `B`
- `TC03` expected winner: `A`
- `TC04` expected winner: `A`
- `TC05` expected winner: `A`
- `TC06` expected winner: `tie`

Expected confidence intent:

- `TC01`: medium
- `TC02`: high
- `TC03`: medium
- `TC04`: high
- `TC05`: high
- `TC06`: low

## Failure Taxonomy

When a case fails, classify it using one or more of:

- `possible_dv_bias`
- `source_hierarchy_failure`
- `hdr_handling_issue`
- `noise_vs_grain_confusion`
- `compression_detection_weak`
- `alignment_or_sampling_issue`
- `confidence_overstatement`
- `confidence_understatement`
- `metadata_rule_overreach`
- `tie_handling_failure`

## Required Per-Case Output

Write each case result in a structure like:

```json
{
  "test_id": "TC01",
  "title": "Dune Part Two",
  "expected": {
    "winner": "B",
    "confidence": "medium"
  },
  "actual": {
    "winner": "B",
    "confidence": 61.4,
    "decision_stage": "weighted_scoring",
    "decision_reasons": ["SOURCE_CLASS", "AXIS_SCORE"],
    "hard_rule_applied": null,
    "alignment_confidence": 0.91
  },
  "correctness": "pass",
  "severity": "low",
  "issues": [],
  "suggestions": []
}
```

## Required Global Output

After all cases, output:

- total cases
- passes
- fails
- accuracy percent
- common failure types
- exact files changed
- exact knobs changed
- remaining risks
- final status:
  - `production_ready`
  - `needs_tuning`
  - `not_ready`

## Tuning Guidance

If tuning is required, inspect and adjust only the real control points in this repo:

### 1. `decision_engine.py`

Review:

- `AXIS_WEIGHTS`
- hard rules
- tie-break rules
- dynamic range logic
- source class logic
- metadata-rule demotion behavior

### 2. `axis_scoring.py`

Review:

- axis evidence weights
- penalty weights
- tie margins
- confidence caps
- weak-axis handling
- HDR fallback confidence dampening
- alignment/sample adequacy calibration

### 3. `enhanced_comparator.py`

Review:

- decision-engine integration
- low-alignment safeguards
- equivalence / tie classification
- report payload completeness

### 4. `validation_runner.py`

Review:

- synthetic validation still passes
- k-value calibration still behaves sensibly

## Required Commands

Use commands like these from repo root:

```powershell
python -m pytest tests/unit/test_axis_scoring_precision.py tests/unit/test_enhanced_decision_gating.py tests/unit/test_confidence_rules.py tests/regression/test_behavior.py
python validation_runner.py
python reference_runner.py
```

Use the same Python environment for all commands.
Do not assume `python`, `py`, and `pytest` resolve to the same interpreter on Windows.
If needed, first identify the interpreter that has the project dependencies installed, then use that interpreter consistently.

If you add a dedicated reference regression test, also run:

```powershell
python -m pytest tests/regression/test_reference_cases.py
```

Use `python -m pytest`, not bare `pytest`, if import path issues appear.

## Implementation Sequence

Follow this order:

1. Read `REFERENCE.md`, `REFERENCE.json`, and this file.
2. Inspect comparator result shape in `enhanced_comparator.py` and `video_comparator.py`.
3. Ensure existing validation commands run.
4. Build or repair a real `reference_runner.py` that evaluates the actual tracked cases.
5. Save machine-readable results to `reports/reference_eval_latest.json`.
6. Save a concise human summary to `reports/reference_eval_latest.md`.
7. Identify the top 1-3 systemic issues.
8. Tune rules / weights conservatively.
9. Re-run unit tests, regression tests, synthetic validation, and reference evaluation.
10. Record before/after deltas in the final report.

## Decision Rules For Correctness

Apply these rules when judging each case:

### Non-tie expected cases

- pass if actual winner matches expected winner
- acceptable if winner matches but confidence is slightly lower than intended
- fail if wrong winner
- fail if confidence is strongly overstated on weak evidence

### Tie expected cases

- pass if actual winner is `tie`
- acceptable if actual winner is `A` or `B` but confidence is low and evidence is near-even
- fail if the system gives a strong winner on a near-tie

## Severity Rules

- `high`: clearly wrong winner or unsafe confidence
- `medium`: likely wrong or policy overreach
- `low`: acceptable variance, minor calibration issue

## Final Deliverable Format

Return:

1. What was broken
2. What files were changed
3. What was added
4. Validation command results
5. Reference-case pass/fail table
6. Global recommendations
7. Remaining uncertainty

## Important Note

If you cannot run the actual media files because paths are unavailable from the current machine, do not fake the evaluation.

In that case:

- make the runner robust
- validate it against mocks or dry-run checks where possible
- state exactly which file paths were unavailable
- still leave the repo ready for the owner to run the reference evaluation locally
