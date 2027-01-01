"""Apply a calibration kit's answers to the owner's ``settings.json``, and undo them (Plan 4A rulings R4-R9).

Data safety is the point of this module:

* Only DECISIVE tests with a concrete outcome value become rule overrides; everything else is listed as ``skip`` with a
  reason (unsure/skipped/null answers, informational tests, a null or unresolved rule, answers from older TV software,
  conditions that are unknown or differ from the settings in force, manual entries in the same scope, conflicts).
* Every written entry is forced to confidence ``owner``, source ``owner_test`` and ``"owner_statement": true``
  (``outcome_to_rule`` is not an authorization check) and carries ``kit``, ``applied_at`` and ``when``.
* A veto (a decisive value ``silent``/``unsupported``) is written only when its change id is in ``confirm_veto`` AND
  the ``revision`` equals the preview's.
* ``settings.json`` is preserved semantically: every other key and entry keeps its content and order; the original
  bytes go to ``settings.json.bak`` before every write; a file that is not a readable ``videosuite-settings/1`` object is
  never overwritten (a missing file is created).
* Apply and undo are transactions recorded in the store under ONE OS lock: recover -> pending tx in the store ->
  the exact settings bytes are checked again (changed by another program: nothing is written, the tx is discarded) ->
  settings written atomically, the validated bytes as backup -> tx committed (R7, B3 fix F3).
* An entry is kit-owned (replaceable, removable by undo) only when the loader accepts it and its exact content is an
  entry a committed, not undone transaction wrote; any other entry in the scope is the owner's and is never replaced
  ("manual entry present"); a scope holding several entries is never touched (B3 fixes F2, F4).

Scope (R9): ``(device, player, rule, canonical when)``. ``when`` holds only the condition tokens the test lists, taken
from the answer's immutable session snapshot.

Response body (``videosuite-calibrate-apply/1``): ``{revision, applied, recovery_required, changes, conflicts, skipped}``.
``changes`` has one item per recorded answer (and, for undo, per entry the kit wrote); ``skipped`` repeats every
``skip`` as ``{test, player, reason}`` and adds the kit's tests that have no answer yet.
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import uuid

from videosuite import device_profile as dp
from videosuite import settings as _settings
from . import store as _store
from .adapter import outcome_to_rule
from .catalogue import _rule_parts, effective_rule

VETO_VALUES = ("silent", "unsupported")
DEFAULT_LOCK_TIMEOUT_S = 30.0
_FIXED = ("unsure", "skipped")


class ApplyRefused(RuntimeError):
    """An apply/undo that must not proceed; nothing was written."""


class SettingsRefused(ApplyRefused):
    """The settings file is not a readable ``videosuite-settings/1`` object; it is never overwritten."""


class StaleRevision(ApplyRefused):
    """The store, the catalogue, the settings bytes or the conditions changed since the preview."""


class SettingsChanged(ApplyRefused):
    """Another program changed the settings file after apply/undo read it; nothing was written to it (B3 fix F3)."""


# ---------------------------------------------------------------------------------------------- settings document

def read_settings_bytes(path: Path) -> Optional[bytes]:
    """The exact bytes of the settings file; ``None`` when it does not exist. Any other read problem refuses."""
    try:
        return Path(path).read_bytes()
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise SettingsRefused(f"cannot read the settings file {path}: {exc}; it was not changed") from exc


def _settings_document(raw: Optional[bytes], path: Path) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """``(raw JSON object or None for a missing file, the loader's view of the same bytes)``; refuses an unusable file."""
    loaded = _settings.parse_settings_bytes(raw, Path(path))
    if raw is None:
        return None, loaded
    if not loaded["loaded"]:
        raise SettingsRefused(f"{Path(path).name} cannot be used as a settings document "
                              f"({'; '.join(loaded['errors']) or 'unreadable'}); it was not changed. Fix it by hand first")
    doc = json.loads(raw.decode("utf-8-sig"))
    if "rule_overrides" in doc and not isinstance(doc["rule_overrides"], list):
        raise SettingsRefused(f"{Path(path).name}: rule_overrides is not a list; it was not changed. Fix it by hand first")
    return doc, loaded


def _serialize(doc: Dict[str, Any]) -> bytes:
    """Exactly the bytes ``store.write_json_atomic`` writes (its ``settings_post`` digest must match the file)."""
    return (json.dumps(doc, indent=1, ensure_ascii=False) + "\n").encode("utf-8")


def _write_settings(path: Path, doc: Dict[str, Any], preimage: Optional[bytes]) -> None:
    """Step 2: the atomic settings write. ``settings.json.bak`` receives ``preimage``, the exact bytes that were read and
    validated (never whatever is in the file at this moment); a file that did not exist gets no backup."""
    _store.write_json_atomic(Path(path), doc, keep_backup=preimage is not None, backup_bytes=preimage)


def _settings_unchanged(path: Path, pre: Optional[str]) -> bool:
    """The settings file still has the exact bytes (digest ``pre``) the transaction was planned on; unreadable = changed."""
    try:
        return _store.settings_digest(Path(path)) == pre
    except (OSError, ValueError):
        return False


def _commit(store_path: Path, data: Dict[str, Any], tx_id: str) -> None:
    """Step 3: mark the transaction committed."""
    for tx in data["applied"]:
        if tx.get("tx") == tx_id:
            tx["state"] = "committed"
    _store._save(Path(store_path), data)


# ---------------------------------------------------------------------------------------------- helpers

def _canonical_when(when: Any) -> Optional[str]:
    return json.dumps(when, sort_keys=True) if isinstance(when, dict) else None


def _part(value: Any) -> Any:
    """A scope component that is always hashable (a hand-edited entry may hold a list where a text belongs)."""
    return value if value is None or isinstance(value, str) else "\0" + json.dumps(value, sort_keys=True, default=str)


def _scope(entry: Dict[str, Any]) -> Tuple[Any, ...]:
    when = entry.get("when", {})
    return (_part(entry.get("device")), _part(entry.get("player")), _part(entry.get("rule")), _canonical_when(when))


def _is_kit_entry(entry: Any) -> bool:
    return isinstance(entry, dict) and isinstance(entry.get("kit"), str) and bool(entry.get("kit"))


def _canon(entry: Any) -> str:
    """Exact content of an entry, independent of key order (``True`` and ``1`` stay different)."""
    return json.dumps(entry, sort_keys=True, ensure_ascii=False, default=str)


def _loads_cleanly(entry: Any) -> bool:
    """The settings loader accepts this entry on its own with no error (unknown keys, bad marks, missing fields fail)."""
    if not isinstance(entry, dict):
        return False
    mini = {"schema": _settings.SETTINGS_SCHEMA, "rule_overrides": [entry]}
    loaded = _settings.parse_settings_bytes(_serialize(mini), Path("settings.json"))
    return bool(loaded["loaded"]) and not loaded["errors"] and len(loaded["data"]["rule_overrides"]) == 1


def _written_by_active_kits(applied: List[Dict[str, Any]]) -> set:
    """``_canon`` of every entry a committed, not undone apply transaction wrote (any kit)."""
    out = set()
    for kit in dict.fromkeys(tx.get("kit") for tx in applied):
        for tx in _active_txs(applied, kit):
            out.update(_canon(e) for e in tx.get("entries_written") or [])
    return out


def _written_ever(applied: List[Dict[str, Any]]) -> set:
    """``_canon`` of every entry any committed apply transaction wrote, undone or not."""
    return {_canon(e) for tx in applied if tx.get("state") == "committed" and tx.get("kind") == "apply"
            for e in tx.get("entries_written") or []}


def _kit_owned(entry: Any, owned: set) -> bool:
    """B3 fix F2: an entry is kit-owned (replaceable by a later apply, removable by undo) ONLY when the loader accepts it
    AND its exact content is an entry a committed, not undone transaction wrote. A ``kit`` key alone proves nothing: such
    an entry is the owner's (a manual entry), and an entry the loader rejects is always preserved where it is."""
    return isinstance(entry, dict) and _canon(entry) in owned and _loads_cleanly(entry)


def _overlaps(manual_when: Any, planned: Dict[str, str]) -> bool:
    """A manual entry collides when it can be in force under the planned conditions (no shared condition differs)."""
    if not isinstance(manual_when, dict):
        return True                                            # absent (everywhere) or unreadable: treat as colliding
    return all(planned.get(k) == v for k, v in manual_when.items() if k in planned)


def _compact(section: str, rule: Optional[Dict[str, Any]]) -> Optional[List[Any]]:
    if not isinstance(rule, dict):
        return None
    fields = _settings._LIMIT_FIELDS if section == "limits" else dp._FIELDS.get(section)
    if not fields:
        return None
    return [rule.get(f) for f in fields]


def _rank(descriptor: Dict[str, Any]) -> int:
    source = descriptor.get("source") or {}
    verified = ((source.get("verification") or {}).get("status")) == "verified"
    return 2 if source.get("kind") == "excerpt" and verified else 1


def _catalogue_digest(catalogue: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(catalogue, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()


def compute_revision(data: Dict[str, Any], catalogue: Dict[str, Any], settings_bytes: Optional[bytes],
                     conditions: Dict[str, Dict[str, Optional[str]]], kit_id: str) -> str:
    """R8: one hash over the store ``rev``, the catalogue identity, the exact settings bytes and the effective conditions."""
    payload = {"kit": kit_id, "rev": data.get("rev"), "catalogue": _catalogue_digest(catalogue),
               "settings": hashlib.sha256(settings_bytes).hexdigest() if settings_bytes is not None else None,
               "conditions": conditions}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _store_data(store: Dict[str, Any]) -> Dict[str, Any]:
    """Accept the store data or a ``load_store`` result; a damaged store refuses. Store data handed over directly is
    validated exactly like a loaded file (B3 fix F1)."""
    if isinstance(store, dict) and "damaged" in store and "data" in store:
        if store["damaged"]:
            raise _store.StoreDamaged(f"calibration store {store.get('path')} is damaged "
                                      f"({'; '.join(store.get('errors') or [])}); it was not changed")
        return store["data"]
    errors = _store._validate(store)
    if errors:
        raise _store.StoreDamaged(f"the calibration store is damaged ({'; '.join(errors)}); it was not changed")
    return store


def _load_data(store_path: Path) -> Dict[str, Any]:
    loaded = _store.load_store(Path(store_path))
    return copy.deepcopy(_store_data(loaded))


def _conditions(loaded: Dict[str, Any], profiles: Dict[str, dict]) -> Dict[str, Dict[str, Optional[str]]]:
    return _settings.effective_conditions(loaded, profiles)


def _now(now: Optional[str]) -> str:
    return now if now is not None else datetime.now(timezone.utc).isoformat(timespec="seconds")


def _change(cid: str, test: str, player: str, rule: Any, action: str, reason: str, previous: Any = None,
            value: Any = None, veto: bool = False) -> Dict[str, Any]:
    return {"id": cid, "test": test, "player": player, "rule": rule, "action": action, "reason": reason,
            "previous": previous, "value": value, "veto": bool(veto)}


def _validates(entry: Dict[str, Any], profiles: Dict[str, dict]) -> Optional[str]:
    """Defence in depth: the entry must load and merge with zero errors, exactly as ``score`` will read it."""
    when = entry.get("when") or {}
    mini = {"schema": _settings.SETTINGS_SCHEMA, "devices": {entry["device"]: dict(when)}, "rule_overrides": [entry]}
    loaded = _settings.parse_settings_bytes(_serialize(mini), Path("settings.json"))
    if loaded["errors"] or not loaded["loaded"]:
        return "; ".join(loaded["errors"]) or "not loadable"
    _, report = _settings.apply_settings(profiles, loaded)
    if report["errors"] or report["inactive"] or len([a for a in report["applied"] if a["source"] == "rule_overrides"]) != 1:
        return "; ".join(report["errors"] + [i["reason"] for i in report["inactive"]]) or "not applied"
    return None


# ---------------------------------------------------------------------------------------------- planning

def _plan(data: Dict[str, Any], catalogue: Dict[str, Any], profiles: Dict[str, dict], raw: Optional[bytes],
          conditions: Dict[str, Dict[str, Optional[str]]], kit_id: str, settings_path: Path,
          now: Optional[str] = None) -> Dict[str, Any]:
    """Everything apply would do, without doing it: the response body plus the internal ``writes``."""
    doc, loaded = _settings_document(raw, settings_path)
    kit = _store._kit_or_error(data, kit_id)
    if any(not isinstance(item, dict) for item in list(kit["answers"]) + list(kit["descriptor"]["descriptors"])
           + list(kit["sessions"])):
        raise _store.StoreDamaged(f"the record of kit {kit_id} in the calibration store is malformed; it was not changed")
    device = catalogue.get("device")
    merged, _ = _settings.apply_settings(profiles, loaded)
    profile = merged.get(device) if isinstance(device, str) else None
    latest = _store._latest_session(kit)
    latest_tv = (latest or {}).get("tv_software")
    applied_at = _now(now)
    overrides = list((doc or {}).get("rule_overrides") or [])
    changes: List[Dict[str, Any]] = []
    candidates: List[Dict[str, Any]] = []
    answered = set()

    for answer in kit["answers"]:
        test, player, outcome_id = answer.get("test"), answer.get("player"), answer.get("outcome")
        answered.add((test, player))
        d = _store._find_descriptor(kit, test, player)
        rule_id = (d or {}).get("rule")
        cid = f"{test}:{player}:{rule_id}"

        def skip(reason: str, previous: Any = None, value: Any = None, veto: bool = False) -> None:
            changes.append(_change(cid, test, player, rule_id, "skip", reason, previous, value, veto))

        if d is None:
            skip("this test is not part of the kit")
            continue
        try:
            section, key = _rule_parts(rule_id)
        except ValueError:
            section = key = None
        previous = None
        if section is not None and profile is not None:
            previous = _compact(section, effective_rule(profile, player, rule_id))
        if d.get("class") != "decisive" or d.get("manual"):
            skip("informational test: the answer is stored only, never applied", previous)
            continue
        if section is None or section not in _settings.OVERRIDE_SECTIONS:
            skip("no resolved rule for this test (stored only)", previous)
            continue
        if outcome_id in _FIXED:
            skip(f"the answer was {'unsure' if outcome_id == 'unsure' else 'skipped'}: nothing is applied", previous)
            continue
        outcome = next((o for o in d.get("outcomes") or [] if isinstance(o, dict) and o.get("id") == outcome_id), None)
        if outcome is None or outcome.get("value") is None:
            skip("this outcome is stored only; it does not change a rule", previous)
            continue
        if test in ('T10', 'T11') and not isinstance((d.get('source') or {}).get('stream'), dict):
            skip("this older test does not identify the track to select; rebuild the kit and answer again", previous)
            continue
        # B3 fix round 3, defence behind the store validator: a decisive test is applied only with its complete
        # condition list and an answer snapshot holding every condition token; anything less is skipped, never
        # written as an unconditional (when: {}) entry.
        required = d.get("conditions")
        snapshot = answer.get("conditions")
        if not isinstance(required, list) or any(not isinstance(t, str) for t in required):
            skip("the test descriptor has no valid condition list: the answer cannot be applied", previous)
            continue
        if not isinstance(snapshot, dict) or any(k not in snapshot for k in ("tv_software", *required)):
            skip("the answer does not record every condition this test needs: the answer cannot be applied", previous)
            continue
        # Consult the catalogue as well as the frozen descriptor, so earlier kits
        # cannot scope a TV-speaker observation to an AVR or soundbar session.
        definition = next((t for t in catalogue['tests'] if t['id'] == test), {})
        fixed = dict(d.get('required_conditions') or {})
        fixed.update(definition.get('required_conditions') or {})
        mismatch = next(((token, value) for token, value in fixed.items()
                         if snapshot.get(token) != value), None)
        if mismatch:
            token, value = mismatch
            label = 'TV speakers' if value == 'tv_speakers' else value
            skip(f"this test needs {label}; your session says {snapshot.get(token) or 'unknown'} — "
                 "change the settings, confirm the conditions again, answer again", previous)
            continue
        tv = snapshot.get("tv_software")
        if latest_tv is not None and tv != latest_tv:
            skip(f"answer from older TV software ({tv}; the latest session says {latest_tv}): record a fresh answer", previous)
            continue
        when: Dict[str, str] = {}
        problem = None
        for token in required:
            measured = snapshot.get(token)
            now_value = (conditions.get(device) or {}).get(token)
            if token not in _settings.CONDITION_TOKENS:
                problem = f"unknown condition {token!r}"
            elif measured is None:
                problem = f"the {token.replace('_', ' ')} was not confirmed in the session: the answer cannot be applied"
            elif measured != now_value:
                problem = (f"measured under other settings ({token} {measured}; now {now_value or 'unknown'}): "
                           "not applied")
            else:
                when[token] = measured
                continue
            break
        if problem:
            skip(problem, previous)
            continue
        if profile is None or not any(p.get("id") == player for p in profile.get("players") or []):
            skip(f"unknown device or player {device}/{player}", previous)
            continue
        current = effective_rule(profile, player, rule_id)
        date = str(answer.get("at") or "")[:10]
        note = f"owner test {test}: {outcome.get('text')} (kit {kit_id}, TV software {tv}, {date})"
        try:
            compact = outcome_to_rule(section, key, current, outcome["value"], conf="owner", note=note, src="owner_test")
        except ValueError as exc:
            skip(f"cannot build the rule: {exc}", previous)
            continue
        compact[-3], compact[-1] = "owner", "owner_test"                       # forced: never trust the adapter for this
        veto = section != "hdr_map" and compact[0] in VETO_VALUES
        observed = compact[:-3]
        same = previous is not None and previous[:-3] == observed
        action = "veto" if veto else ("confirm" if same else "change")
        entry = {"device": device, "player": player, "rule": rule_id, "value": compact,
                 "reason": f"calibration kit {kit_id}: {test} {d.get('title')}: {outcome.get('text')} "
                           f"(TV software {tv}, tested {date})",
                 "owner_statement": True, "kit": kit_id, "applied_at": applied_at, "when": when}
        invalid = _validates(entry, profiles)
        if invalid:
            skip(f"the rule would not load: {invalid}", previous, compact, veto)
            continue
        item = _change(cid, test, player, rule_id, action,
                       "confirmed: confidence becomes owner, value unchanged" if action == "confirm" else
                       ("VETO: the file will be marked as not playing; confirm this change separately" if veto else
                        "the rule changes to what you observed"),
                       previous, compact, veto)
        changes.append(item)
        candidates.append({"change": item, "entry": entry, "rank": _rank(d), "scope": _scope(entry),
                           "observed": json.dumps(observed)})

    # R9: within one scope a verified excerpt outranks an invented clip; a remaining contradiction is a conflict
    conflicts: List[Dict[str, Any]] = []
    writes: List[Dict[str, Any]] = []
    owned = _written_by_active_kits(data.get("applied") or [])
    groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
    for c in candidates:
        groups.setdefault(c["scope"], []).append(c)
    for scope, group in groups.items():
        best = max(c["rank"] for c in group)
        top = [c for c in group if c["rank"] == best]
        for c in group:
            if c["rank"] < best:
                c["change"].update(action="skip", reason=f"outranked by the verified excerpt test {top[0]['change']['test']}")
        if len({c["observed"] for c in top}) > 1:
            tests = sorted(c["change"]["test"] for c in top)
            conflicts.append({"rule": scope[2], "player": scope[1], "tests": tests})
            for c in top:
                c["change"].update(action="skip", reason=f"conflict between {', '.join(tests)} for this rule: nothing is "
                                                         "applied; re-record one of them as skipped")
            continue
        for c in top[1:]:
            c["change"].update(action="skip", reason=f"same result as {top[0]['change']['test']}")
        keep = top[0]
        entry = keep["entry"]
        same_scope = [i for i, o in enumerate(overrides) if isinstance(o, dict) and _scope(o) == keep["scope"]]
        if len(same_scope) > 1:          # B3 fix F4: never pick one of several entries (checked first, so it is explained)
            keep["change"].update(action="skip", reason=(
                "several entries for this rule and scope exist; remove the duplicates by hand "
                f"(rule_overrides {', '.join(map(str, same_scope))})"))
            continue
        manual = next((i for i, o in enumerate(overrides) if isinstance(o, dict) and not _kit_owned(o, owned)
                       and o.get("device") == entry["device"] and o.get("player") == entry["player"]
                       and o.get("rule") == entry["rule"] and _overlaps(o.get("when"), entry["when"])), None)
        if manual is not None:
            keep["change"].update(action="skip", reason=f"manual entry present (rule_overrides[{manual}]); "
                                                        "a hand-written entry is never replaced")
            continue
        replaced = [i for i, o in enumerate(overrides) if _kit_owned(o, owned) and _scope(o) == keep["scope"]]
        if any(overrides[i].get("kit") == kit_id and overrides[i].get("value") == entry["value"]
               and overrides[i].get("reason") == entry["reason"] for i in replaced):
            keep["change"].update(action="skip", reason="already applied by this kit (unchanged)")
            continue
        writes.append({"change": keep["change"], "entry": entry, "replaced": replaced})

    skipped = [{"test": c["test"], "player": c["player"], "reason": c["reason"]} for c in changes if c["action"] == "skip"]
    for d in kit["descriptor"]["descriptors"]:
        if (d.get("test"), d.get("player")) not in answered:
            skipped.append({"test": d.get("test"), "player": d.get("player"), "reason": "no answer recorded yet"})
    body = {"revision": compute_revision(data, catalogue, raw, conditions, kit_id), "applied": False,
            "recovery_required": any(t.get("state") == "pending" for t in data.get("applied") or []),
            "changes": changes, "conflicts": conflicts, "skipped": skipped}
    return {"body": body, "writes": writes, "doc": doc, "overrides": overrides}


def preview_apply(store: Dict, catalogue: Dict, profiles: Dict[str, dict], settings_bytes: Optional[bytes],
                  effective_conditions: Dict[str, Dict[str, Optional[str]]], kit_id: str) -> Dict[str, Any]:
    """The ``videosuite-calibrate-apply/1`` body with ``applied: False``. Read-only: never writes, never locks.

    ``profiles`` are the BUNDLED profiles (the settings bytes are merged here); ``effective_conditions`` must be
    ``settings.effective_conditions`` of the same bytes (the CLI and ``apply_changes`` derive them that way).
    """
    data = _store_data(store)
    return _plan(data, catalogue, profiles, settings_bytes, effective_conditions, kit_id, _settings.settings_path())["body"]


# ---------------------------------------------------------------------------------------------- transactions

def _transaction(store_path: Path, settings_path: Path, data: Dict[str, Any], kit_id: str, kind: str,
                 raw: Optional[bytes], new_doc: Optional[Dict[str, Any]], written: List[Dict[str, Any]],
                 replaced: List[Dict[str, Any]]) -> None:
    """R7 order: (1) store with the pending tx, (2) settings (atomic, ``.bak`` of the original bytes), (3) tx committed.

    ``new_doc`` None = the settings do not change (an undo whose entries are all gone): one committed record, no write.
    """
    pre = hashlib.sha256(raw).hexdigest() if raw is not None else None
    tx_id = uuid.uuid4().hex
    tx = {"tx": tx_id, "state": "pending", "kit": kit_id, "kind": kind, "settings_pre": pre, "settings_post": pre,
          "entries_written": written, "entries_replaced": replaced}
    if new_doc is None:
        tx["state"] = "committed"
        data["applied"].append(tx)
        _store._save(Path(store_path), data)
        return
    payload = _serialize(new_doc)
    if len(payload) > _settings.MAX_SETTINGS_BYTES:
        raise SettingsRefused("the settings file would grow beyond 1 MB (the loader would ignore it); nothing was written")
    tx["settings_post"] = hashlib.sha256(payload).hexdigest()
    data["applied"].append(tx)
    _store._save(Path(store_path), data)                                       # (1)
    # B3 fix F3: another program may have written the settings since they were read. The OS lock only keeps other
    # calibrate commands out, so check the exact preimage again: on a change nothing is written and the tx is discarded.
    # (An editor that writes between this check and the replacement below cannot be excluded by a lock it does not
    # take; the check narrows that window, and the backup is always the validated preimage, never the third state.)
    if not _settings_unchanged(Path(settings_path), pre):
        tx["state"] = "discarded"
        _store._save(Path(store_path), data)
        again = "apply --undo" if kind == "undo" else "apply"
        raise SettingsChanged(f"settings changed while applying; run {again} again: {Path(settings_path).name} was "
                              "changed by another program after it was read, so nothing was written to it")
    _write_settings(Path(settings_path), new_doc, raw)                         # (2)
    _commit(Path(store_path), data, tx_id)                                     # (3)


def apply_changes(settings_path: Path, store_path: Path, catalogue: Dict, profiles: Dict[str, dict], kit_id: str, *,
                  revision: str, confirm_veto: Sequence[str] = (), now: Optional[str] = None,
                  lock_timeout_s: float = DEFAULT_LOCK_TIMEOUT_S) -> Dict[str, Any]:
    """Write the previewed changes under the lock (R6/R7/R8). Refuses a stale revision, unknown veto ids, an unusable
    settings file, a damaged store and an unresolvable pending transaction (nothing is written then)."""
    settings_path, store_path = Path(settings_path), Path(store_path)
    with _store.locked(settings_path, timeout_s=lock_timeout_s):
        _store.recover(settings_path, store_path)
        data = _load_data(store_path)
        raw = read_settings_bytes(settings_path)
        _, loaded = _settings_document(raw, settings_path)
        conditions = _conditions(loaded, profiles)
        plan = _plan(data, catalogue, profiles, raw, conditions, kit_id, settings_path, now)
        body = plan["body"]
        if revision != body["revision"]:
            raise StaleRevision("the calibration store, the catalogue, the settings file or the conditions changed since "
                                "the preview; run apply --preview again and confirm the new revision")
        veto_ids = {c["id"] for c in body["changes"] if c["veto"]}
        unknown = [i for i in confirm_veto if i not in veto_ids]
        if unknown:
            raise ValueError(f"--confirm-veto names no veto of this preview: {', '.join(unknown)}")
        writes = []
        for w in plan["writes"]:
            if w["change"]["action"] == "veto" and w["change"]["id"] not in confirm_veto:
                w["change"].update(action="skip", reason=f"veto not confirmed: it needs --confirm-veto {w['change']['id']} "
                                                         "with the preview's --revision")
                continue
            writes.append(w)
        body["skipped"] = [s for s in body["skipped"] if s["reason"] == "no answer recorded yet"] + [
            {"test": c["test"], "player": c["player"], "reason": c["reason"]} for c in body["changes"] if c["action"] == "skip"]
        if not writes:
            return body
        overrides = plan["overrides"]
        first_slot: Dict[int, Dict[str, Any]] = {}
        dropped = set()
        appended: List[Dict[str, Any]] = []
        written: List[Dict[str, Any]] = []
        replaced: List[Dict[str, Any]] = []
        for w in writes:
            written.append(w["entry"])
            replaced.extend(copy.deepcopy(overrides[i]) for i in w["replaced"])
            if w["replaced"]:
                first_slot[w["replaced"][0]] = w["entry"]
                dropped.update(w["replaced"][1:])
            else:
                appended.append(w["entry"])
        new_list = []
        for i, entry in enumerate(overrides):
            if i in first_slot:
                new_list.append(first_slot[i])
            elif i not in dropped:
                new_list.append(entry)
        new_list.extend(appended)
        doc = copy.deepcopy(plan["doc"]) if plan["doc"] is not None else {"schema": _settings.SETTINGS_SCHEMA}
        doc["rule_overrides"] = new_list
        _transaction(store_path, settings_path, data, kit_id, "apply", raw, doc, written, replaced)
        body["applied"] = True
        body["recovery_required"] = False
        body["revision"] = compute_revision(data, catalogue, _serialize(doc), conditions, kit_id)
        return body


def _bundled_revision(data: Dict[str, Any], settings_bytes: Optional[bytes], loaded: Dict[str, Any], kit_id: str) -> str:
    """The revision a fresh preview would show after an undo (bundled catalogue and profiles); "" if they cannot load."""
    from .catalogue import CatalogueError, load_catalogue
    try:
        profiles = dp.load_profiles()
        return compute_revision(data, load_catalogue(), settings_bytes, _conditions(loaded, profiles), kit_id)
    except (CatalogueError, dp.ProfileError):
        return ""


def _active_txs(applied: List[Dict[str, Any]], kit_id: str) -> List[Dict[str, Any]]:
    """The committed apply transactions of a kit since its last committed undo (empty = the kit is not active)."""
    active: List[Dict[str, Any]] = []
    for tx in applied:
        if tx.get("kit") != kit_id or tx.get("state") != "committed":
            continue
        if tx.get("kind") == "undo":
            active = []
        elif tx.get("kind") == "apply":
            active.append(tx)
    return active


def replacement_history(applied: List[Dict[str, Any]], kit_id: str):
    """The kit's active history, shared by undo and the report (one rule for both, B3 fix F4).

    Returns ``(active txs, last_written, replaced_by_scope, ambiguous)``: per scope the entry the kit wrote last; per scope
    the entries its writes replaced, oldest first, without the kit's own earlier entries (an own re-apply chain points
    back to what was there before the kit); and the scopes in which ONE transaction replaced several entries. Apply
    refuses such scopes since the B3 fix, so they only come from an older or hand-edited store: their order among the
    other entries is not recorded, so they are never reconstructed (undo leaves them, the report attributes nothing).
    """
    active = _active_txs(applied, kit_id)
    last_written: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    replaced_by_scope: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
    ambiguous = set()
    written_ever = _written_ever(applied)
    for tx in active:
        written, replaced = tx.get("entries_written"), tx.get("entries_replaced")
        if not isinstance(written, list) or not isinstance(replaced, list) \
                or any(not isinstance(e, dict) for e in written + replaced):
            raise _store.StoreDamaged(f"transaction {tx.get('tx')!r} of kit {kit_id} in the calibration store is "
                                      "malformed; nothing was changed")
        for entry in written:
            last_written[_scope(entry)] = entry
        per_tx: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
        for entry in replaced:
            per_tx.setdefault(_scope(entry), []).append(entry)
        for scope, entries in per_tx.items():
            if len(entries) > 1:
                ambiguous.add(scope)
            for entry in entries:
                own = _is_kit_entry(entry) and entry["kit"] == kit_id and _canon(entry) in written_ever
                if not own:
                    replaced_by_scope.setdefault(scope, []).append(entry)
    return active, last_written, replaced_by_scope, ambiguous


def undo_kit(settings_path: Path, store_path: Path, kit_id: str, *, now: Optional[str] = None,
             lock_timeout_s: float = DEFAULT_LOCK_TIMEOUT_S) -> Dict[str, Any]:
    """Remove the entries a kit wrote that are still exactly as it wrote them; restore the entry each one replaced when
    that entry's kit is still active. A changed entry is left and reported (``left``). Repeating it changes nothing."""
    del now                                                                       # kept for a symmetric signature
    settings_path, store_path = Path(settings_path), Path(store_path)
    with _store.locked(settings_path, timeout_s=lock_timeout_s):
        _store.recover(settings_path, store_path)
        data = _load_data(store_path)
        if kit_id not in data["kits"] and not any(t.get("kit") == kit_id for t in data["applied"]):
            raise _store.StoreError(f"unknown calibration kit {kit_id!r}")
        raw = read_settings_bytes(settings_path)
        doc, loaded = _settings_document(raw, settings_path)
        kit = data["kits"].get(kit_id) or {"descriptor": {"descriptors": []}}
        body = {"revision": "", "applied": False, "recovery_required": False, "changes": [], "conflicts": [], "skipped": []}
        active = _active_txs(data["applied"], kit_id)
        if not active:
            body["revision"] = _bundled_revision(data, raw, loaded, kit_id)
            return body
        _, last_written, replaced_by_scope, ambiguous = replacement_history(data["applied"], kit_id)
        written_ever = _written_ever(data["applied"])

        def restorable(entry: Dict[str, Any]) -> bool:
            if _is_kit_entry(entry) and _canon(entry) in written_ever and _loads_cleanly(entry):
                return bool(_active_txs(data["applied"], entry["kit"]))      # a kit's entry: only while that kit is active
            return True                     # the owner's own entry that an older version replaced: never dropped (F2)

        current = list((doc or {}).get("rule_overrides") or [])
        removed: List[Dict[str, Any]] = []
        restored: List[Dict[str, Any]] = []
        for scope, entry in last_written.items():
            test = next((d.get("test") for d in kit["descriptor"]["descriptors"]
                         if isinstance(d, dict) and d.get("player") == entry.get("player") and d.get("rule") == entry.get("rule")), "")
            cid = f"{test}:{entry.get('player')}:{entry.get('rule')}"
            index = next((i for i, o in enumerate(current) if _canon(o) == _canon(entry)), None)
            reason = None
            if index is None:
                now_entry = next((o for o in current if isinstance(o, dict) and _scope(o) == scope), None)
                reason = ("changed or replaced after this kit applied it; left as it is" if now_entry is not None
                          else "no longer in the settings file")
            elif not _loads_cleanly(current[index]):
                reason = "not a valid settings entry; left as it is"
            elif scope in ambiguous:
                reason = ("this kit replaced several entries of this rule and scope at once (an older or hand-edited "
                          "store); left as it is: fix the entries by hand")
            if reason is not None:
                now_entry = current[index] if index is not None else next(
                    (o for o in current if isinstance(o, dict) and _scope(o) == scope), None)
                body["changes"].append(_change(cid, test, entry.get("player"), entry.get("rule"), "left", reason,
                                               entry.get("value"), (now_entry or {}).get("value")))
                continue
            back = next((e for e in reversed(replaced_by_scope.get(scope, []))
                         if restorable(e) and all(_canon(e) != _canon(o) for o in current)), None)
            removed.append(entry)
            if back is not None:
                current[index] = copy.deepcopy(back)
                restored.append(back)
                reason = (f"removed; the entry of kit {back['kit']} it had replaced is back" if _is_kit_entry(back)
                          else "removed; the entry it had replaced is back")
            else:
                del current[index]
                reason = "removed"
            body["changes"].append(_change(cid, test, entry.get("player"), entry.get("rule"), "undo", reason,
                                           entry.get("value"), back.get("value") if back else None))
        new_doc = None
        if removed:
            new_doc = copy.deepcopy(doc)
            new_doc["rule_overrides"] = current
        _transaction(store_path, settings_path, data, kit_id, "undo", raw, new_doc, restored, removed)
        body["applied"] = bool(removed)
        body["revision"] = _bundled_revision(data, _serialize(new_doc) if new_doc is not None else raw, loaded, kit_id)
        return body
