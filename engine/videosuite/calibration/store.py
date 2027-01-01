"""The calibration store (``calibration.json``): kits, sessions, answers and apply/undo transaction records (R7, R10, R11).

Mutating callers (the ``calibrate`` commands) hold ``locked(settings_path)`` around the whole read-modify-write and call
``recover`` first; the functions here do not lock by themselves. ``kit_status`` and ``load_store`` never write.

Store shape::

    {"schema", "rev": int,
     "kits": {<kit id>: {"descriptor": {id, catalogue_version, built_at, out, descriptors}, "sessions": [...],
                         "answers": [...current, one per test+player...], "superseded": [...replaced answers...]}},
     "applied": [{tx, state: pending|committed|discarded, kit, kind, settings_pre, settings_post,
                  entries_written, entries_replaced}]}

``settings_pre`` / ``settings_post`` are ``settings_digest`` values: the sha256 of the exact settings bytes, or ``None``
when the settings file does not exist.
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
import unicodedata
from typing import Any, Dict, List, Optional

from videosuite import settings as _settings
from .lock import LockTimeout, locked  # noqa: F401  (re-exported: C9 imports the lock from here)

ENV_CALIBRATION = "VIDEOSUITE_CALIBRATION"
STORE_SCHEMA = "videosuite-calibration/1"
TX_STATES = ("pending", "committed", "discarded")
TX_KINDS = ("apply", "undo")
FIXED_OUTCOMES = ("unsure", "skipped")
MAX_NOTE_CHARS = 500
MAX_TV_SOFTWARE_CHARS = 100
MAX_KIT_FILE_BYTES = 8 * 1024 * 1024
_SESSION_KEYS = ("tv_software", "audio_output", "usb_filesystem")


class StoreError(ValueError):
    """A store operation that must not proceed."""


class StoreDamaged(StoreError):
    """The store is unreadable or unrecognized; it is never overwritten (the file and its ``.bak`` stay as evidence)."""


class RecoveryRefused(StoreError):
    """A pending transaction matches neither the settings before nor after it; the owner must decide."""


# ---------------------------------------------------------------------------------------------- paths and files

def calibration_path() -> Path:
    """``calibration.json`` next to the settings file (``VIDEOSUITE_CALIBRATION`` overrides the whole path)."""
    override = os.environ.get(ENV_CALIBRATION)
    return Path(override) if override else _settings.settings_path().parent / "calibration.json"


def settings_digest(path: Path) -> Optional[str]:
    """sha256 of the exact bytes of ``path``; ``None`` when the file does not exist (the value recorded in a transaction)."""
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except FileNotFoundError:
        return None


def _replace(source: str, destination: Path) -> None:
    for attempt in range(6):          # a Windows reader or scanner can hold the target for a moment
        try:
            os.replace(source, destination)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.02)


def write_json_atomic(path: Path, data: Any, *, keep_backup: bool, backup_bytes: Optional[bytes] = None) -> None:
    """Write JSON so that a reader sees the old file or the new one, never a partial one.

    A unique temporary file is written, flushed and fsynced, closed, and only then ``os.replace``d over the target. With
    ``keep_backup`` the previous bytes are first copied to ``<name>.bak``: ``backup_bytes`` when given (the exact bytes the
    caller read and validated, so a file changed meanwhile never becomes the backup), else the file's current bytes. A
    failure leaves the old file in place and removes the temporary file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(data, indent=1, ensure_ascii=False) + "\n").encode("utf-8")
    descriptor, temporary = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if keep_backup and (backup_bytes is not None or path.is_file()):
            previous = backup_bytes if backup_bytes is not None else path.read_bytes()
            backup = path.with_name(path.name + ".bak")
            descriptor2, backup_tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".bak.", suffix=".tmp")
            try:
                with os.fdopen(descriptor2, "wb") as handle:
                    handle.write(previous)
                    handle.flush()
                    os.fsync(handle.fileno())
                _replace(backup_tmp, backup)
            finally:
                try:
                    os.unlink(backup_tmp)
                except FileNotFoundError:
                    pass
        _replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
    if os.name != "nt":
        try:
            fd = os.open(str(path.parent), os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        except OSError:
            pass


# ---------------------------------------------------------------------------------------------- load

def _empty() -> Dict[str, Any]:
    return {"schema": STORE_SCHEMA, "rev": 0, "kits": {}, "applied": []}


_HEX64 = re.compile(r"[0-9a-f]{64}")
_MAX_REPORTED_ERRORS = 8


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value)


def _token(value: Any, allowed: Any) -> bool:
    return value is None or (isinstance(value, str) and value in allowed)


DESCRIPTOR_CLASSES = ("decisive", "informational")
SOURCE_KINDS = ("invented", "excerpt", "manual")
_DESCRIPTOR_KEYS = ("title", "class", "rule", "instruction", "question", "outcomes", "conditions", "manual", "file",
                    "source", "prediction")
_DESCRIPTOR_TYPES = (("title", (str,)), ("class", (str,)), ("rule", (str, type(None))), ("instruction", (str,)),
                     ("question", (str,)), ("outcomes", (list,)), ("conditions", (list,)), ("manual", (bool,)),
                     ("file", (str, type(None))), ("source", (dict,)), ("prediction", (dict,)))


def descriptor_errors(item: Any) -> Optional[str]:
    """Why one test descriptor (R11) cannot be used, or ``None``. The same check guards ``session`` (the kit file) and the
    store loader, so a descriptor the store accepted once can always be read back."""
    if not isinstance(item, dict):
        return "a descriptor must be an object"
    if not (_text(item.get("test")) and _text(item.get("player"))):
        return "a descriptor needs test and player"
    where = f"descriptor {item['test']}/{item['player']}"
    missing = [k for k in _DESCRIPTOR_KEYS if k not in item]
    if missing:                                                  # B3 fix round 3: every R11 field is required
        return f"{where}: missing {', '.join(missing)}"
    for key, types in _DESCRIPTOR_TYPES:
        if not isinstance(item[key], types):
            return f"{where}: {key} has the wrong type"
    if item["class"] not in DESCRIPTOR_CLASSES:
        return f"{where}: class must be one of {', '.join(DESCRIPTOR_CLASSES)}"
    outcomes = item["outcomes"]
    if not outcomes or any(not isinstance(o, dict) or not _text(o.get("id")) or not isinstance(o.get("text"), str)
                           or "value" not in o for o in outcomes):
        return f"{where}: outcomes must be a non-empty list of objects with id, text and value"
    if len({o["id"] for o in outcomes}) != len(outcomes):
        return f"{where}: two outcomes share one id"
    if any(not isinstance(c, str) or c not in _settings.CONDITION_TOKENS for c in item["conditions"]):
        return f"{where}: conditions must be known condition tokens ({', '.join(_settings.CONDITION_TOKENS)})"
    fixed = item.get('required_conditions', {})
    allowed = {'audio_output': _settings.AUDIO_OUTPUTS, 'usb_filesystem': _settings.FILESYSTEMS}
    if (not isinstance(fixed, dict) or any(k not in item['conditions'] or k not in allowed or v not in allowed[k]
                                           for k, v in fixed.items())):
        return f"{where}: required_conditions must use listed conditions and valid values"
    source = item["source"]
    if any(k not in source for k in ("kind", "file", "verification")) or source["kind"] not in SOURCE_KINDS \
            or not isinstance(source["file"], (str, type(None))) or not isinstance(source["verification"], (dict, type(None))):
        return f"{where}: source must be {{kind ({'/'.join(SOURCE_KINDS)}), file (text or null), verification (object or null)}}"
    if 'stream' in source:
        stream = source['stream']
        if (not isinstance(stream, dict) or stream.get('kind') not in ('audio', 'subtitle')
                or type(stream.get('ordinal')) is not int or stream['ordinal'] < 1
                or not _text(stream.get('codec'))
                or (stream.get('index') is not None and
                    (type(stream['index']) is not int or stream['index'] < 0))
                or any(k not in stream or not isinstance(stream[k], (str, type(None)))
                       for k in ('profile', 'language', 'title'))):
            return f"{where}: source stream must identify its kind, ordinal, codec and metadata"
    prediction = item["prediction"]
    if any(k not in prediction for k in ("outcome", "text", "evidence")) \
            or not isinstance(prediction["outcome"], (str, type(None))) \
            or not isinstance(prediction["text"], str) or not isinstance(prediction["evidence"], str):
        return f"{where}: prediction must be {{outcome (text or null), text, evidence}}"
    return None


def _session_errors(where: str, session: Any) -> Optional[str]:
    if not isinstance(session, dict):
        return f"{where}: a session must be an object"
    if not _text(session.get("tv_software")) or not isinstance(session.get("confirmed_at"), str):
        return f"{where}: a session needs tv_software and confirmed_at"
    if not _token(session.get("audio_output", "?"), _settings.AUDIO_OUTPUTS) \
            or not _token(session.get("usb_filesystem", "?"), _settings.FILESYSTEMS):
        return f"{where}: a session needs a known (or null) audio_output and usb_filesystem"
    return None


def _answer_errors(where: str, kit_id: str, answer: Any) -> Optional[str]:
    if not isinstance(answer, dict):
        return f"{where}: an answer must be an object"
    if answer.get("kit_id") != kit_id or not all(_text(answer.get(k)) for k in ("test", "player", "outcome")) \
            or not isinstance(answer.get("note"), str) or not isinstance(answer.get("at"), str):
        return f"{where}: an answer needs kit_id (this kit), test, player, outcome, note and at"
    cond = answer.get("conditions")
    if not isinstance(cond, dict) or any(k not in cond for k in _SESSION_KEYS) \
            or not _token(cond["audio_output"], _settings.AUDIO_OUTPUTS) \
            or not _token(cond["usb_filesystem"], _settings.FILESYSTEMS) \
            or not isinstance(cond["tv_software"], (str, type(None))):
        return f"{where}: answer {answer.get('test')}/{answer.get('player')} has malformed conditions"
    return None


def _kit_errors(kit_id: str, kit: Any) -> List[str]:
    where = f"kit {kit_id}"
    if not isinstance(kit, dict):
        return [f"{where}: must be an object"]
    errors: List[str] = []
    descriptor = kit.get("descriptor")
    if not isinstance(descriptor, dict) or descriptor.get("id") != kit_id \
            or not isinstance(descriptor.get("descriptors"), list) or not descriptor["descriptors"]:
        errors.append(f"{where}: descriptor must be an object with this kit's id and a list of descriptors")
    else:
        seen = set()
        for item in descriptor["descriptors"]:
            problem = descriptor_errors(item)
            if problem:
                errors.append(f"{where}: {problem}")
            elif (item["test"], item["player"]) in seen:
                errors.append(f"{where}: two descriptors for {item['test']}/{item['player']}")
            else:
                seen.add((item["test"], item["player"]))
    for key in ("sessions", "answers", "superseded"):
        if not isinstance(kit.get(key), list):
            errors.append(f"{where}: {key} must be a list")
    if isinstance(kit.get("sessions"), list):
        errors.extend(p for p in (_session_errors(where, s) for s in kit["sessions"]) if p)
    current = set()
    for key in ("answers", "superseded"):
        for answer in kit.get(key) if isinstance(kit.get(key), list) else []:
            problem = _answer_errors(where, kit_id, answer)
            if problem:
                errors.append(problem)
            elif key == "answers":
                if (answer["test"], answer["player"]) in current:
                    errors.append(f"{where}: two current answers for {answer['test']}/{answer['player']}")
                current.add((answer["test"], answer["player"]))
    return errors


def _transaction_errors(index: int, tx: Any) -> Optional[str]:
    where = f"applied[{index}]"
    if not isinstance(tx, dict):
        return f"{where}: a transaction must be an object"
    missing = [k for k in ("tx", "state", "kit", "kind", "settings_pre", "settings_post", "entries_written",
                           "entries_replaced") if k not in tx]
    if missing:
        return f"{where}: missing {', '.join(missing)}"
    if not _text(tx["tx"]) or not _text(tx["kit"]):
        return f"{where}: tx and kit must be non-empty texts"
    if tx["state"] not in TX_STATES or tx["kind"] not in TX_KINDS:
        return f"{where}: unknown state or kind"
    for key in ("settings_pre", "settings_post"):
        if tx[key] is not None and not (isinstance(tx[key], str) and _HEX64.fullmatch(tx[key])):
            return f"{where}: {key} must be a sha256 digest (64 hex digits) or null"
    for key in ("entries_written", "entries_replaced"):
        if not isinstance(tx[key], list) or any(not isinstance(e, dict) for e in tx[key]):
            return f"{where}: {key} must be a list of settings entries (objects)"
    return None


def _validate(data: Any) -> List[str]:
    """Every part of the document (B3 fix F1): kits with their descriptors, sessions, answers and superseded answers, and
    every transaction. Any problem makes the whole store damaged: every mutating command refuses before it writes."""
    if not isinstance(data, dict):
        return ["the store must be a JSON object"]
    if data.get("schema") != STORE_SCHEMA:
        return [f"unrecognized store schema {data.get('schema')!r}"]
    errors: List[str] = []
    rev = data.get("rev")
    if not isinstance(rev, int) or isinstance(rev, bool) or rev < 0:
        errors.append("rev must be a whole number")
    kits = data.get("kits")
    if not isinstance(kits, dict):
        errors.append("kits must be an object")
    else:
        for kit_id, kit in kits.items():
            errors.extend(_kit_errors(kit_id, kit))
    applied = data.get("applied")
    if not isinstance(applied, list):
        errors.append("applied must be a list of transactions")
    else:
        ids = set()
        for index, tx in enumerate(applied):
            problem = _transaction_errors(index, tx)
            if problem:
                errors.append(problem)
            elif tx["tx"] in ids:
                errors.append(f"applied[{index}]: transaction id {tx['tx']!r} is used twice")
            else:
                ids.add(tx["tx"])
    if len(errors) > _MAX_REPORTED_ERRORS:
        errors = errors[:_MAX_REPORTED_ERRORS] + [f"... and {len(errors) - _MAX_REPORTED_ERRORS} more problems"]
    return errors


def load_store(path: Optional[Path] = None) -> Dict[str, Any]:
    """``{"path", "loaded", "errors", "data", "damaged"}``; never raises. A missing file is an empty, undamaged store."""
    path = Path(path) if path is not None else calibration_path()
    result = {"path": str(path), "loaded": False, "errors": [], "data": _empty(), "damaged": False}
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return result
    except OSError as exc:
        result.update(damaged=True, errors=[f"cannot read the store: {exc}"])
        return result
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        result.update(damaged=True, errors=[f"the store is not valid JSON: {exc}"])
        return result
    errors = _validate(data)
    if errors:
        result.update(damaged=True, errors=errors)
        return result
    result.update(loaded=True, data=data)
    return result


def _load_for_mutation(path: Path) -> Dict[str, Any]:
    loaded = load_store(path)
    if loaded["damaged"]:
        raise StoreDamaged(f"calibration store {path} is damaged and was left untouched ({'; '.join(loaded['errors'])}); "
                           f"repair or move it, a backup may be at {Path(path).name}.bak")
    return copy.deepcopy(loaded["data"])


def _save(path: Path, data: Dict[str, Any]) -> None:
    data["rev"] = int(data.get("rev", 0)) + 1
    write_json_atomic(path, data, keep_backup=True)


def _now(now: Optional[str]) -> str:
    return now if now is not None else datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------------------------- helpers

def _clean_text(value: Any, limit: int) -> str:
    text = "".join(ch for ch in str(value or "") if unicodedata.category(ch) != "Cc")
    return text[:limit]


def _read_kit_file(kit_file: Path) -> Dict[str, Any]:
    kit_file = Path(kit_file)
    try:
        if kit_file.stat().st_size > MAX_KIT_FILE_BYTES:
            raise StoreError(f"kit file {kit_file} is too large")
        doc = json.loads(kit_file.read_text("utf-8"))
    except OSError as exc:
        raise StoreError(f"cannot read kit file {kit_file}: {exc}") from exc
    except ValueError as exc:
        raise StoreError(f"kit file {kit_file} is not valid JSON: {exc}") from exc
    kit_id = doc.get("id") or doc.get("kit_id") if isinstance(doc, dict) else None
    descriptors = doc.get("descriptors") if isinstance(doc, dict) else None
    if not isinstance(kit_id, str) or not kit_id or not isinstance(descriptors, list) or not descriptors:
        raise StoreError(f"{kit_file} is not a calibration kit descriptor (kit.json)")
    seen = set()
    for item in descriptors:
        problem = descriptor_errors(item)                  # the store loader applies the same check (B3 fix F1)
        if problem:
            raise StoreError(f"{kit_file}: malformed test descriptor ({problem})")
        key = (item["test"], item["player"])
        if key in seen:
            raise StoreError(f"{kit_file}: duplicate descriptor for {key[0]} / {key[1]}")
        seen.add(key)
    return {"id": kit_id, "catalogue_version": doc.get("catalogue_version"), "built_at": doc.get("built_at"),
            "out": doc.get("out"), "descriptors": descriptors}


def _latest_session(kit: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    return kit["sessions"][-1] if kit["sessions"] else None


def _match(descriptor: Dict[str, Any], outcome: str) -> str:
    if outcome == "unsure":
        return "unsure"
    predicted = (descriptor.get("prediction") or {}).get("outcome")
    if outcome == "skipped" or not predicted:
        return "none"
    return "matches" if outcome == predicted else "differs"


def _find_descriptor(kit: Dict[str, Any], test: str, player: str) -> Optional[Dict[str, Any]]:
    return next((d for d in kit["descriptor"]["descriptors"] if d.get("test") == test and d.get("player") == player), None)


def _public_answer(kit: Dict[str, Any], answer: Dict[str, Any]) -> Dict[str, Any]:
    latest = _latest_session(kit)
    descriptor = _find_descriptor(kit, answer["test"], answer["player"]) or {}
    out = {key: copy.deepcopy(answer.get(key)) for key in ("kit_id", "test", "player", "outcome", "note", "conditions", "at")}
    out["older_tv_software"] = bool(latest and (answer.get("conditions") or {}).get("tv_software") != latest.get("tv_software"))
    out["match"] = _match(descriptor, answer["outcome"])
    return out


def _summary(kit: Dict[str, Any]) -> Dict[str, int]:
    matches = differs = 0
    for answer in kit["answers"]:
        verdict = _match(_find_descriptor(kit, answer["test"], answer["player"]) or {}, answer["outcome"])
        matches += verdict == "matches"
        differs += verdict == "differs"
    return {"done": len(kit["answers"]), "total": len(kit["descriptor"]["descriptors"]), "matches": matches, "differs": differs}


def _kit_or_error(data: Dict[str, Any], kit_id: str) -> Dict[str, Any]:
    kit = data["kits"].get(kit_id) if isinstance(kit_id, str) else None
    if kit is None:
        raise StoreError(f"unknown calibration kit {kit_id!r}; run calibrate session --kit-file <out>\\kit.json first")
    return kit


# ---------------------------------------------------------------------------------------------- session / record / status

def set_session(store_path: Path, kit_file: Path, *, tv_software: str, audio_output: Optional[str],
                usb_filesystem: Optional[str], now: Optional[str] = None) -> Dict[str, Any]:
    """Store the conditions the owner CONFIRMED for a kit and copy the kit descriptor into the store (R10, R11)."""
    tv = _clean_text(tv_software, MAX_TV_SOFTWARE_CHARS).strip()
    if not tv:
        raise StoreError("--tv-software is required: the TV software version the owner confirmed")
    if audio_output is not None and audio_output not in _settings.AUDIO_OUTPUTS:
        raise StoreError(f"audio output must be one of {', '.join(_settings.AUDIO_OUTPUTS)}")
    if usb_filesystem is not None and usb_filesystem not in _settings.FILESYSTEMS:
        raise StoreError(f"USB file system must be one of {', '.join(_settings.FILESYSTEMS)}")
    descriptor = _read_kit_file(kit_file)
    data = _load_for_mutation(Path(store_path))
    existing = data["kits"].get(descriptor["id"])
    if existing is not None and existing["descriptor"]["descriptors"] != descriptor["descriptors"]:
        raise StoreError("the kit file differs from the descriptor stored for this kit id; predictions are frozen at build time")
    kit = existing if existing is not None else data["kits"].setdefault(
        descriptor["id"], {"descriptor": descriptor, "sessions": [], "answers": [], "superseded": []})
    session = {"tv_software": tv, "audio_output": audio_output, "usb_filesystem": usb_filesystem, "confirmed_at": _now(now)}
    kit["sessions"].append(session)
    _save(Path(store_path), data)
    return {"kit_id": descriptor["id"], "session": dict(session)}


def record_answer(store_path: Path, *, kit: str, test: str, player: str, outcome: str, note: str = "",
                  now: Optional[str] = None) -> Dict[str, Any]:
    """Record one answer with an immutable snapshot of the latest confirmed session; replaces the current answer of that test."""
    data = _load_for_mutation(Path(store_path))
    entry = _kit_or_error(data, kit)
    descriptor = _find_descriptor(entry, test, player)
    if descriptor is None:
        raise StoreError(f"test {test!r} with player {player!r} is not part of kit {kit}")
    allowed = {o["id"] for o in descriptor["outcomes"]} | set(FIXED_OUTCOMES)
    if outcome not in allowed:
        raise StoreError(f"outcome {outcome!r} is not one of this test's outcomes: {', '.join(sorted(allowed))}")
    session = _latest_session(entry)
    if session is None:
        raise StoreError("record needs a session: run calibrate session first to confirm the TV software and conditions")
    when = _now(now)
    answer = {"kit_id": kit, "test": test, "player": player, "outcome": outcome, "note": _clean_text(note, MAX_NOTE_CHARS),
              "conditions": {"audio_output": session.get("audio_output"), "usb_filesystem": session.get("usb_filesystem"),
                             "tv_software": session.get("tv_software")},
              "at": when}
    kept = []
    for old in entry["answers"]:
        if old["test"] == test and old["player"] == player:
            entry["superseded"].append(old)
        else:
            kept.append(old)
    entry["answers"] = kept + [answer]
    _save(Path(store_path), data)
    return {"answer": _public_answer(entry, answer), "summary": _summary(entry)}


def kit_status(store_path: Path, kit: Optional[str] = None) -> Dict[str, Any]:
    """Read-only status from the stored descriptor (works offline); never writes, never takes the lock."""
    loaded = load_store(Path(store_path))
    if loaded["damaged"]:
        raise StoreDamaged(f"calibration store {store_path} is damaged ({'; '.join(loaded['errors'])}); it was not changed")
    data = loaded["data"]
    pending = any(t.get("state") == "pending" for t in data["applied"])
    empty = {"done": 0, "total": 0, "matches": 0, "differs": 0}
    if kit is None:
        if not data["kits"]:
            return {"recovery_required": pending, "kit": None, "session": None, "answers": [], "summary": empty}
        kit = max(data["kits"], key=lambda k: (str((_latest_session(data["kits"][k]) or {}).get("confirmed_at") or ""),
                                              list(data["kits"]).index(k)))
    entry = _kit_or_error(data, kit)
    descriptor = entry["descriptor"]
    return {"recovery_required": pending,
            "kit": {"id": descriptor.get("id", kit), "catalogue_version": descriptor.get("catalogue_version"),
                    "built_at": descriptor.get("built_at"), "out": descriptor.get("out"),
                    "descriptors": copy.deepcopy(descriptor["descriptors"])},
            "session": copy.deepcopy(_latest_session(entry)),
            "answers": [_public_answer(entry, a) for a in entry["answers"]],
            "summary": _summary(entry)}


# ---------------------------------------------------------------------------------------------- recovery

def recover(settings_path: Path, store_path: Path) -> Optional[str]:
    """R7 recovery, called under the lock by every mutating command before it changes anything.

    For each ``pending`` transaction: settings bytes hash == ``settings_post`` -> ``committed``; == ``settings_pre`` ->
    ``discarded``; anything else -> ``RecoveryRefused`` and nothing is written (the transaction stays pending as
    evidence). Returns ``None`` when nothing was pending, else the resolution(s) applied (``"committed"``,
    ``"discarded"`` or both joined by a comma).
    """
    data = _load_for_mutation(Path(store_path))
    pending = [t for t in data["applied"] if t.get("state") == "pending"]
    if not pending:
        return None
    current = settings_digest(Path(settings_path))
    resolutions = []
    for tx in pending:
        post, pre = tx.get("settings_post"), tx.get("settings_pre")
        if "settings_post" in tx and current == post:
            resolutions.append((tx, "committed"))
        elif "settings_pre" in tx and current == pre:
            resolutions.append((tx, "discarded"))
        else:
            raise RecoveryRefused(
                f"settings file {settings_path} matches neither the state before nor after the unfinished calibration "
                f"transaction {tx.get('tx')!r}; it was left pending. Restore {Path(settings_path).name}.bak or the file's "
                "earlier content, or decide by hand, then run the command again")
    for tx, state in resolutions:
        tx["state"] = state
    _save(Path(store_path), data)
    return ",".join(dict.fromkeys(state for _, state in resolutions))
