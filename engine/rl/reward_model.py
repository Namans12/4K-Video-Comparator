from __future__ import annotations

from typing import Any, Dict


DEFAULT_REWARD = {
    "correct_winner": 3.0,
    "correct_tie": 2.0,
    "acceptable_tie_low_confidence": 1.0,
    "wrong_winner": -4.0,
    "overconfidence_penalty": -2.0,
}


def score_case(case_result: Dict[str, Any], reward_cfg: Dict[str, float] | None = None) -> float:
    reward_cfg = {**DEFAULT_REWARD, **(reward_cfg or {})}

    expected = case_result["expected"]["winner"]
    actual = case_result["actual"]["winner"]
    confidence = float(case_result["actual"].get("confidence", 0.0))

    if expected == "tie":
        if actual == "tie":
            reward = reward_cfg["correct_tie"]
        elif confidence <= 55:
            reward = reward_cfg["acceptable_tie_low_confidence"]
        else:
            reward = reward_cfg["wrong_winner"]
    else:
        reward = reward_cfg["correct_winner"] if actual == expected else reward_cfg["wrong_winner"]

    if actual != expected and confidence >= 70:
        reward += reward_cfg["overconfidence_penalty"]

    return float(reward)
