from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


def load_tuning(path: str = "config/reference_tuning.json") -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def get_axis_weight_overrides(tuning: Dict[str, Any]) -> Dict[str, float]:
    return tuning.get("decision_engine", {}).get("axis_weights", {})


def get_confidence_overrides(tuning: Dict[str, Any]) -> Dict[str, float]:
    return tuning.get("axis_scoring", {})


def apply_tuning_profile(path: str = "config/reference_tuning.json") -> Dict[str, Any]:
    tuning = load_tuning(path)
    from decision_engine import apply_decision_engine_overrides
    from axis_scoring import apply_axis_scoring_overrides

    applied_weights = apply_decision_engine_overrides(get_axis_weight_overrides(tuning))
    applied_conf = apply_axis_scoring_overrides(get_confidence_overrides(tuning))
    return {
        "decision_engine": {"axis_weights": applied_weights},
        "axis_scoring": applied_conf,
    }


def reset_tuning_profile() -> Dict[str, Any]:
    from decision_engine import reset_decision_engine_overrides
    from axis_scoring import reset_axis_scoring_overrides

    weights = reset_decision_engine_overrides()
    conf = reset_axis_scoring_overrides()
    return {
        "decision_engine": {"axis_weights": weights},
        "axis_scoring": conf,
    }
