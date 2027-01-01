"""Load and validate the calibration catalogue and predict observable outcomes."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from videosuite import device_profile as dp
from .adapter import outcome_to_rule


CATALOGUE_SCHEMA = "videosuite-calibration-catalogue/1"
_DEFAULT_DEVICE = "sony_bravia_8_ii"
_ENVELOPE_KEYS = frozenset(("schema", "version", "device", "tests"))
_TEST_KEYS = frozenset(("id", "title", "class", "players", "rule", "source",
                        "instruction", "question", "outcomes", "conditions", "manual", "required_conditions"))
_OUTCOME_KEYS = frozenset(("id", "text", "value"))
_FIXED_OUTCOMES = (
    {"id": "unsure", "text": "Not sure", "value": None},
    {"id": "skipped", "text": "Skip", "value": None},
)


class CatalogueError(ValueError):
    """An unreadable or invalid calibration catalogue."""


def _rule_parts(rule_id: Any, test_id: Optional[str] = None):
    """Validate against profile key tables, independently of bundled rule presence."""
    if not isinstance(rule_id, str) or rule_id.count(".") != 1:
        raise ValueError("rule must be section.key")
    section, key = rule_id.split(".")
    if key == "dv_p7_{el}" and section == "hdr_map" and test_id == "T06":
        return section, key
    base, container = dp.split_key(key)
    keys = dp.LIMIT_KEYS if section == "limits" else dp._BASE_KEYS.get(section, ())
    if base not in keys:
        raise ValueError(f"unknown rule section or key: {rule_id}")
    if "@" in key and (section not in dp._CONTAINER_SUFFIX_SECTIONS or container not in dp.CONTAINER_KEYS):
        raise ValueError(f"invalid container suffix in rule key: {rule_id}")
    return section, key


def load_catalogue(path: Optional[Path] = None) -> Dict[str, Any]:
    """Load catalogue data, adding the two fixed, storage-only outcomes.

    Files contain only test-specific outcomes. Validation also accepts the loaded
    form so later callers can validate it again without changing it.
    """
    path = Path(path) if path is not None else Path(__file__).with_name("catalogue.json")
    try:
        cat = json.loads(path.read_text(encoding="utf-8"))
        errors = validate_catalogue(cat, dp.load_profiles())
    except (dp.ProfileError, RecursionError, OSError, ValueError, json.JSONDecodeError) as exc:
        raise CatalogueError(f"{path.name}: cannot read catalogue: {exc}") from exc
    if errors:
        raise CatalogueError(f"{path.name}: " + "; ".join(errors))
    for test in cat["tests"]:
        if any(o["id"] in ("unsure", "skipped") for o in test["outcomes"]):
            raise CatalogueError(f"{path.name}: reserved outcome ids cannot appear in the catalogue file")
        test["outcomes"].extend(dict(outcome) for outcome in _FIXED_OUTCOMES)
    return cat


def _unknown_keys(obj: dict, allowed: frozenset, level: str) -> List[str]:
    unknown = set(obj) - allowed
    if not unknown:
        return []
    return [f"unknown {level} keys: {', '.join(sorted(map(str, unknown)))}; "
            f"allowed: {', '.join(sorted(allowed))}"]


def validate_catalogue(cat: Dict[str, Any], profiles: Dict[str, dict]) -> List[str]:
    """Return all catalogue errors without mutating the data or the profiles."""
    errors: List[str] = []
    if not isinstance(cat, dict):
        return ["catalogue must be an object"]
    errors.extend(_unknown_keys(cat, _ENVELOPE_KEYS, "envelope"))
    if cat.get("schema") != CATALOGUE_SCHEMA:
        errors.append(f"schema must be {CATALOGUE_SCHEMA}")
    version = cat.get("version")
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        errors.append("version must be a positive integer")
    device = cat.get("device")
    profile = profiles.get(device) if isinstance(device, str) else None
    if profile is None:
        errors.append("device must name a known profile")
    tests = cat.get("tests")
    if not isinstance(tests, list) or not tests:
        return errors + ["tests must be a non-empty list"]
    seen = set()
    for index, test in enumerate(tests):
        where = f"tests[{index}]"
        if not isinstance(test, dict):
            errors.append(f"{where}: test must be an object")
            continue
        errors.extend(f"{where}: {error}" for error in _unknown_keys(test, _TEST_KEYS, "test"))
        tid = test.get("id")
        if not isinstance(tid, str) or re.fullmatch(r"T[0-9]{2}", tid) is None:
            errors.append(f"{where}: id must be T followed by two digits")
        elif tid in seen:
            errors.append(f"{where}: duplicate test id {tid}")
        else:
            seen.add(tid)
        for field in ("title", "instruction", "question"):
            text = test.get(field)
            if not isinstance(text, str) or not text.strip():
                errors.append(f"{where}: {field} must be a non-empty string")
            elif field != "title" and len(text) > 240:
                errors.append(f"{where}: {field} must be at most 240 characters")
        if test.get("class") not in ("decisive", "informational"):
            errors.append(f"{where}: class must be decisive or informational")
        players = test.get("players")
        known = {p["id"] for p in profile["players"]} if profile else set()
        if not isinstance(players, list) or not players:
            errors.append(f"{where}: players must be a non-empty list")
        else:
            pseen = set()
            for player in players:
                if not isinstance(player, str) or player not in known:
                    errors.append(f"{where}: unknown player {player!r}")
                elif player in pseen:
                    errors.append(f"{where}: duplicate player {player}")
                else:
                    pseen.add(player)
        conditions = test.get("conditions")
        if (not isinstance(conditions, list) or
                any(not isinstance(c, str) or c not in ("audio_output", "usb_filesystem") for c in conditions)):
            errors.append(f"{where}: conditions must list audio_output and/or usb_filesystem")
        elif len(set(conditions)) != len(conditions):
            errors.append(f"{where}: duplicate conditions")
        fixed = test.get("required_conditions", {})
        allowed = {"audio_output": ("tv_speakers", "avr", "soundbar"),
                   "usb_filesystem": ("fat32", "exfat", "ntfs")}
        if (not isinstance(fixed, dict) or not isinstance(conditions, list)
                or any(k not in conditions or k not in allowed or v not in allowed[k]
                       for k, v in fixed.items())):
            errors.append(f"{where}: required_conditions must use listed conditions and valid values")
        source = test.get("source")
        if not isinstance(source, dict) or source.get("kind") not in ("invented", "excerpt", "manual"):
            errors.append(f"{where}: source must have kind invented, excerpt or manual")
        else:
            if source["kind"] == "manual" and test.get("class") == "decisive":
                errors.append(f"{where}: decisive test cannot use a manual source")
            required = {"invented": "recipe", "excerpt": "selector"}.get(source["kind"])
            if required and not (isinstance(source.get(required), (str, dict)) and source[required]):
                errors.append(f"{where}: source requires {required}")
        section, key = None, None
        if test.get("rule") is not None or test.get("class") == "decisive":
            try:
                section, key = _rule_parts(test.get("rule"), tid)
            except ValueError as exc:
                errors.append(f"{where}: {exc}")
        outcomes = test.get("outcomes")
        if not isinstance(outcomes, list) or not outcomes:
            errors.append(f"{where}: outcomes must be a non-empty list")
            continue
        if test.get("class") == "decisive" and not any(
                isinstance(outcome, dict) and outcome.get("value") is not None
                for outcome in outcomes):
            errors.append(f"{where}: decisive test requires a non-null outcome value")
        ids, observables = set(), []
        for outcome in outcomes:
            if not isinstance(outcome, dict):
                errors.append(f"{where}: outcome must be an object")
                continue
            errors.extend(f"{where}: {error}" for error in
                          _unknown_keys(outcome, _OUTCOME_KEYS, "outcome"))
            oid = outcome.get("id")
            if not isinstance(oid, str) or not oid.strip():
                errors.append(f"{where}: outcome id must be a non-empty string")
            elif oid in ids:
                errors.append(f"{where}: duplicate outcome id {oid}")
            else:
                ids.add(oid)
            if oid in ("unsure", "skipped") and outcome not in _FIXED_OUTCOMES:
                errors.append(f"{where}: reserved outcome id {oid}")
            if not isinstance(outcome.get("text"), str) or not outcome["text"].strip():
                errors.append(f"{where}: outcome text must be a non-empty string")
            if "value" not in outcome:
                errors.append(f"{where}: outcome needs a value (null for storage only)")
            value = outcome.get("value")
            if value is None:
                continue
            if (section == "hdr_map" and isinstance(value, dict)
                    and value.get("out") == "dolby_vision" and value.get("qoe") != "KEEP"):
                errors.append(f"{where}: outcome {oid}: dolby_vision outcome must use qoe KEEP")
            observable = value.get("out") if section == "hdr_map" and isinstance(value, dict) else value
            if any(observable == previous for previous in observables):
                errors.append(f"{where}: duplicate observable value for outcome {oid}")
            observables.append(observable)
            if section is not None:
                # A P7 template is validated as both possible concrete targets.
                keys = ("dv_p7_mel", "dv_p7_fel") if key == "dv_p7_{el}" else (key,)
                for concrete in keys:
                    try:
                        outcome_to_rule(section, concrete, {"qoe": dp.QOE_FALLBACK}, value,
                                        conf="owner", note="catalogue validation", src="owner_test")
                    except ValueError as exc:
                        errors.append(f"{where}: outcome {oid}: {exc}")
    return errors


def effective_rule(profile: dict, player_id: str, rule_id: str) -> Optional[Dict[str, Any]]:
    """Read an effective player rule, preferring a container-specific entry."""
    try:
        section, key = _rule_parts(rule_id)
        player = dp.get_player(profile, player_id)
    except (ValueError, KeyError, TypeError):
        return None
    base, container = dp.split_key(key)
    return dp.lookup_rule(player.get(section) or {}, base, container)[1]


def predict(test: Dict[str, Any], profiles: Dict[str, dict], player_id: str) -> Dict[str, Any]:
    """Match live rule values to one observable outcome; never infer a match."""
    unknown = {"outcome": None, "text": "unknown", "evidence": "unknown"}
    if not isinstance(test, dict):
        return dict(unknown, text="test must be an object")
    outcomes = test.get("outcomes")
    if not isinstance(outcomes, list):
        return dict(unknown, text="outcomes must be a list")
    for outcome in outcomes:
        if (not isinstance(outcome, dict)
                or not isinstance(outcome.get("id"), str) or not outcome["id"].strip()
                or not isinstance(outcome.get("text"), str) or not outcome["text"].strip()
                or "value" not in outcome):
            return dict(unknown, text="malformed outcome")
    device = test.get("device", _DEFAULT_DEVICE)
    profile = profiles.get(device) if isinstance(device, str) else None
    rule_id = test.get("rule")
    if profile is None or not isinstance(rule_id, str):
        return unknown
    rule = effective_rule(profile, player_id, rule_id)
    if not isinstance(rule, dict):
        return unknown
    unknown["evidence"] = rule.get("conf", "unknown")
    section = rule_id.split(".", 1)[0]
    field = dp._VALUE_FIELD.get(section, "value")
    observable = rule.get(field)
    if observable is None:
        return unknown
    matches = []
    for outcome in outcomes:
        if not isinstance(outcome, dict) or outcome.get("value") is None:
            continue
        value = outcome["value"]
        if section == "hdr_map":
            value = value.get("out") if isinstance(value, dict) else None
        if value == observable:
            matches.append(outcome)
    if len(matches) != 1:
        return unknown
    match = matches[0]
    return {"outcome": match["id"], "text": match["text"], "evidence": unknown["evidence"]}
