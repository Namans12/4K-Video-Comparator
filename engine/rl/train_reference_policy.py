from __future__ import annotations

import json
import random
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict

from rl.reward_model import score_case


def mutate_weights(weights: Dict[str, Any], step_size: float) -> Dict[str, Any]:
    trial = deepcopy(weights)
    axis_weights = trial.get("decision_engine", {}).get("axis_weights", {})
    for key, value in axis_weights.items():
        axis_weights[key] = max(0.0, float(value) + random.uniform(-step_size, step_size))

    total = sum(axis_weights.values())
    if total > 0:
        for key in list(axis_weights.keys()):
            axis_weights[key] = axis_weights[key] / total
    return trial


def _score_report(report_path: Path, reward_cfg: Dict[str, float] | None = None) -> float:
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    return float(sum(score_case(case, reward_cfg=reward_cfg) for case in payload.get("cases", [])))


def _evaluate_candidate(candidate_cfg: Dict[str, Any], dry_run: bool, baseline_score: float) -> float:
    if dry_run:
        return baseline_score

    with TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        cfg_path = tmp_dir / "candidate_tuning.json"
        out_json = tmp_dir / "candidate_eval.json"
        cfg_path.write_text(json.dumps(candidate_cfg, indent=2), encoding="utf-8")
        cmd = [
            sys.executable,
            "reference_runner.py",
            "--tuning",
            str(cfg_path),
            "--output-json",
            str(out_json),
            "--output-md",
            str(tmp_dir / "candidate_eval.md"),
        ]
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0 or not out_json.exists():
            return -1e9
        return _score_report(out_json, reward_cfg=candidate_cfg.get("reward"))


def train(
    initial_config_path: str = "config/reference_tuning.json",
    results_path: str = "reports/reference_eval_latest.json",
    dry_run: bool = True,
) -> float:
    config_path = Path(initial_config_path)
    results_file = Path(results_path)
    best = json.loads(config_path.read_text(encoding="utf-8"))

    if not results_file.exists():
        raise FileNotFoundError(f"Missing baseline results at {results_file}")

    best_score = _score_report(results_file, reward_cfg=best.get("reward"))
    step_size = float(best.get("search", {}).get("step_size", 0.05))
    iterations = int(best.get("search", {}).get("iterations", 50))
    random.seed(int(best.get("search", {}).get("seed", 42)))

    for _ in range(iterations):
        candidate = mutate_weights(best, step_size)
        candidate_score = _evaluate_candidate(candidate, dry_run=dry_run, baseline_score=best_score)
        if candidate_score > best_score:
            best = candidate
            best_score = candidate_score

    config_path.write_text(json.dumps(best, indent=2), encoding="utf-8")
    return float(best_score)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train reference tuning profile with simple random search.")
    parser.add_argument("--config", default="config/reference_tuning.json")
    parser.add_argument("--results", default="reports/reference_eval_latest.json")
    parser.add_argument("--run-real", action="store_true", help="Evaluate candidates via real reference_runner runs")
    args = parser.parse_args()

    best_score = train(
        initial_config_path=args.config,
        results_path=args.results,
        dry_run=not args.run_real,
    )
    print(f"Best reward score: {best_score:.3f}")
