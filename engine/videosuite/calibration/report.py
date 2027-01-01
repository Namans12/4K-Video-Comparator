"""Calibration report (R13): what a kit's applied answers changed in the PLAYBACK result of the owner's files.

Playback only (never a quality ranking), read-only (nothing is written, no cache is touched). "Before" is the current
settings minus the entries the kit's committed apply transactions wrote, plus the entries those transactions replaced
(taken from the immutable transaction record); "after" is the current settings. Both are evaluated in memory, each
evaluation on its own deep copy of the record.
"""
from __future__ import annotations

import copy
import json
from typing import Any, Dict, List, Optional, Tuple

from videosuite import settings as suite_settings
from videosuite.fusion import best_player
from videosuite.playback import evaluate

from . import apply as _apply
from .store import StoreError

NOTE = "playback only, not a quality ranking"
_SHOWN = ("verdict", "score", "evidence", "effective_audio", "effective_hdr")


def _side(result: Dict[str, Any]) -> Dict[str, Any]:
    return {key: result.get(key) for key in _SHOWN}


def _label(record: Dict[str, Any]) -> str:
    source = record.get("source") or {}
    return source.get("path") or source.get("real_name") or str(record.get("id", ""))


def _evaluate_state(records: List[Dict[str, Any]], profiles: Dict[str, dict], loaded: Dict[str, Any],
                    fs: Optional[str], lang: str) -> Dict[str, Dict[str, Any]]:
    """``{record id: {"device/player": result, ..., "best": {device: best_player result}}}`` for one settings state."""
    merged, _ = suite_settings.apply_settings(profiles, loaded, cli_fs=fs)
    out: Dict[str, Dict[str, Any]] = {}
    for index, record in enumerate(records):
        results: Dict[str, Any] = {}
        best: Dict[str, Any] = {}
        for device, profile in merged.items():
            owner = profile.get("settings") or {}
            usb = fs or owner.get("usb_filesystem")
            per_player: Dict[str, Dict[str, Any]] = {}
            for player in profile["players"]:
                result = evaluate(copy.deepcopy(record), profile, player, usb_filesystem=usb, lang=lang)
                per_player[player["id"]] = result
                results[f"{device}/{player['id']}"] = result
            if len(profile["players"]) >= 2:
                default = next((p["id"] for p in profile["players"] if p.get("default")), profile["players"][0]["id"])
                best[device] = best_player(per_player, default, {p["id"]: p["label"] for p in profile["players"]})
        out[index] = {"results": results, "best": best}
    return out


def rescore_diff(records: List[Dict[str, Any]], profiles: Dict[str, dict], settings_before: Dict[str, Any],
                 settings_after: Dict[str, Any], *, fs: Optional[str], lang: str, kit_active: bool = True) -> Dict[str, Any]:
    """The ``videosuite-calibrate-report/1`` body for ``records`` scored under two settings states (``load_settings``
    style dicts). Every evaluation works on a deep copy of the record; ``profiles`` and the records are never changed."""
    before = _evaluate_state(records, profiles, settings_before, fs, lang)
    after = _evaluate_state(records, profiles, settings_after, fs, lang)
    files: List[Dict[str, Any]] = []
    best_changes: List[Dict[str, Any]] = []
    for index, record in enumerate(records):
        path = _label(record)
        for key, new in after[index]["results"].items():
            old = before[index]["results"][key]
            b, a = _side(old), _side(new)
            files.append({"path": path, "player": key, "before": b, "after": a, "changed": b != a})
        for device, new in after[index]["best"].items():
            old = before[index]["best"].get(device)
            if old is not None and (old["player"], old["verdict"]) != (new["player"], new["verdict"]):
                best_changes.append({"path": path, "device": device, "before": old, "after": new})
    return {"note": NOTE, "kit_active": bool(kit_active), "recovery_required": False,
            "files": files, "best_player_changes": best_changes}


def _entry_scope(entry: Dict[str, Any]) -> Tuple[Any, ...]:
    return _apply._scope(entry)


def settings_before_kit(raw: Optional[bytes], settings_path, store_data: Dict[str, Any], kit_id: str) -> Tuple[Dict[str, Any], bool]:
    """``(settings as loaded before the kit applied, kit_active)`` from the exact current bytes and the store.

    The kit is active while a committed apply (since its last committed undo) wrote an entry that is STILL in the
    settings exactly as written. An undone or superseded kit is not active and nothing is attributed to it.
    """
    doc, after_loaded = _apply._settings_document(raw, settings_path)
    if doc is None:
        return after_loaded, False
    # One rule with undo (B3 fix F4): the entry each scope's write replaced, latest first; a scope whose record lists
    # several replaced entries at once is never reconstructed from part of them (its entry stays: nothing attributed).
    active, _, replaced_by_scope, ambiguous = _apply.replacement_history(store_data["applied"], kit_id)
    current = list(doc.get("rule_overrides") or [])
    written = {_apply._canon(e) for tx in active for e in tx.get("entries_written") or [] if isinstance(e, dict)}
    present = [item for item in current if isinstance(item, dict) and _apply._canon(item) in written]
    if not present:
        return after_loaded, False
    before_list: List[Any] = []
    for item in current:
        if isinstance(item, dict) and _apply._canon(item) in written and _entry_scope(item) not in ambiguous:
            history = replaced_by_scope.get(_entry_scope(item)) or []
            if history:
                before_list.append(copy.deepcopy(history[-1]))
            continue
        before_list.append(item)
    before_doc = copy.deepcopy(doc)
    before_doc["rule_overrides"] = before_list
    payload = json.dumps(before_doc, ensure_ascii=False).encode("utf-8")
    return suite_settings.parse_settings_bytes(payload, settings_path), True


def kit_report(records: List[Dict[str, Any]], profiles: Dict[str, dict], raw: Optional[bytes], settings_path,
               store_data: Dict[str, Any], kit_id: str, *, fs: Optional[str], lang: str) -> Dict[str, Any]:
    """The report body for one kit; a pending transaction means recovery is required and nothing is attributed."""
    known = kit_id in store_data["kits"] or any(t.get("kit") == kit_id for t in store_data["applied"])
    if not known:
        raise StoreError(f"unknown calibration kit {kit_id!r}")
    if any(t.get("state") == "pending" for t in store_data["applied"]):
        return {"note": NOTE, "kit_active": False, "recovery_required": True, "files": [], "best_player_changes": []}
    before, active = settings_before_kit(raw, settings_path, store_data, kit_id)
    after = suite_settings.parse_settings_bytes(raw, settings_path)
    return rescore_diff(records, profiles, before, after, fs=fs, lang=lang, kit_active=active)
