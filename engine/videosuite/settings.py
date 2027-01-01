"""Owner settings: facts only the owner knows (USB file system, audio output, installed Store codecs, calibration results).

The file lives outside the repository and the installed package, so it survives a reinstall:
``<base>/VideoComparator/suite/settings.json`` with ``<base>`` = ``%LOCALAPPDATA%``, else ``$XDG_DATA_HOME``, else
``~/.local/share``; the environment variable ``VIDEOSUITE_SETTINGS`` (a full file path) overrides it.

A problem in the file is never fatal: ``load_settings`` returns the errors, drops the entries it cannot use and keeps the
rest; ``apply_settings`` merges the valid facts into COPIES of the device profiles and lists every change it made.

Evidence rule for ``rule_overrides`` (spec 7.1, ruling R19): an override can never claim ``official`` evidence; the confidence
``owner`` needs ``"owner_statement": true`` (the owner's deliberate statement that they tested it) and the source
``owner_test`` or ``owner_settings``; every weaker confidence is accepted but can never veto.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from videosuite import device_profile as dp
from videosuite.playback import DEFAULT_LIMITS

SETTINGS_SCHEMA = "videosuite-settings/1"
ENV_SETTINGS = "VIDEOSUITE_SETTINGS"
FILESYSTEMS = ("fat32", "exfat", "ntfs")
AUDIO_OUTPUTS = ("tv_speakers", "soundbar", "avr")
MAX_SETTINGS_BYTES = 1024 * 1024
OVERRIDE_SECTIONS = ("video_codecs", "containers", "hdr_map", "audio", "subtitles", "limits", "behaviour")

_TOP_KEYS = ("schema", "devices", "rule_overrides")
_DEVICE_KEYS = ("usb_filesystem", "audio_output", "players")
_PLAYER_ENTRY_KEYS = ("store_extensions",)
_OVERRIDE_KEYS = ("device", "player", "rule", "value", "reason", "owner_statement", "kit", "applied_at", "when")
CONDITION_TOKENS = {"audio_output": AUDIO_OUTPUTS, "usb_filesystem": FILESYSTEMS}   # the keys an override's ``when`` may name
_LIMIT_FIELDS = ("value", "conf", "note", "src")
_OWNER_SOURCES = ("owner_test", "owner_settings")
_OWNER_SETTINGS_SOURCE = "owner_settings"


def settings_dir() -> Path:
    """``<base>/VideoComparator/suite``; ``<base>`` is LOCALAPPDATA, else XDG_DATA_HOME, else ``~/.local/share`` (pathlib only)."""
    local = os.environ.get("LOCALAPPDATA")
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(local) if local else Path(xdg) if xdg else Path.home() / ".local" / "share"
    return base / "VideoComparator" / "suite"


def settings_path() -> Path:
    """The settings file: the file named by ``VIDEOSUITE_SETTINGS`` when that variable is set and not empty, else the default."""
    override = os.environ.get(ENV_SETTINGS)
    return Path(override) if override else settings_dir() / "settings.json"


def _empty_data() -> Dict[str, Any]:
    return {"devices": {}, "rule_overrides": []}


def _parse_devices(name: str, raw: Any, errors: List[str]) -> Dict[str, Any]:
    devices: Dict[str, Any] = {}
    if not isinstance(raw, dict):
        errors.append(f"{name}: devices must be an object")
        return devices
    for dev, entry in raw.items():
        if not isinstance(entry, dict):
            errors.append(f"{name}: devices.{dev} must be an object")
            continue
        for key in entry:
            if key not in _DEVICE_KEYS:
                errors.append(f"{name}: unknown key {key!r} in devices.{dev} (typo?)")
        item: Dict[str, Any] = {"usb_filesystem": None, "audio_output": None, "players": {}}
        fs = entry.get("usb_filesystem")
        if "usb_filesystem" in entry:
            if isinstance(fs, str) and fs in FILESYSTEMS:
                item["usb_filesystem"] = fs
            else:
                errors.append(f"{name}: devices.{dev}.usb_filesystem must be one of {', '.join(FILESYSTEMS)}")
        out = entry.get("audio_output")
        if "audio_output" in entry:
            if isinstance(out, str) and out in AUDIO_OUTPUTS:
                item["audio_output"] = out
            else:
                errors.append(f"{name}: devices.{dev}.audio_output must be one of {', '.join(AUDIO_OUTPUTS)}")
        if "players" in entry:
            players = entry["players"]
            if not isinstance(players, dict):
                errors.append(f"{name}: devices.{dev}.players must be an object")
                players = {}
            for pid, pentry in players.items():
                where = f"devices.{dev}.players.{pid}"
                if not isinstance(pentry, dict):
                    errors.append(f"{name}: {where} must be an object")
                    continue
                for key in pentry:
                    if key not in _PLAYER_ENTRY_KEYS:
                        errors.append(f"{name}: unknown key {key!r} in {where} (typo?)")
                ext: Dict[str, bool] = {}
                raw_ext = pentry.get("store_extensions", {})
                if not isinstance(raw_ext, dict):
                    errors.append(f"{name}: {where}.store_extensions must be an object")
                    raw_ext = {}
                for codec, flag in raw_ext.items():
                    if isinstance(flag, bool):
                        ext[codec] = flag
                    else:
                        errors.append(f"{name}: {where}.store_extensions.{codec} must be true or false")
                item["players"][pid] = {"store_extensions": ext}
        devices[dev] = item
    return devices


def _parse_overrides(name: str, raw: Any, errors: List[str]) -> List[Dict[str, Any]]:
    kept: List[Dict[str, Any]] = []
    if not isinstance(raw, list):
        errors.append(f"{name}: rule_overrides must be a list")
        return kept
    for i, entry in enumerate(raw):
        if not isinstance(entry, dict):
            errors.append(f"{name}: rule_overrides[{i}] must be an object")
            continue
        before = len(errors)
        for key in entry:
            if key not in _OVERRIDE_KEYS:
                errors.append(f"{name}: unknown key {key!r} in rule_overrides[{i}] (typo?)")
        if not all(isinstance(entry.get(k), str) and entry.get(k) for k in ("device", "player", "rule")) or "value" not in entry:
            errors.append(f"{name}: rule_overrides[{i}] needs device, player, rule (text) and value")
        reason = entry.get("reason")
        if not (isinstance(reason, str) and reason.strip()):
            errors.append(f"{name}: rule_overrides[{i}] needs a non-empty reason")
        if "owner_statement" in entry and not isinstance(entry["owner_statement"], bool):
            errors.append(f"{name}: rule_overrides[{i}]: owner_statement must be true or false")
        if "kit" in entry and not (isinstance(entry["kit"], str) and entry["kit"]):
            errors.append(f"{name}: rule_overrides[{i}]: kit must be a non-empty text")
        if "applied_at" in entry and not isinstance(entry["applied_at"], str):
            errors.append(f"{name}: rule_overrides[{i}]: applied_at must be a text")
        if "when" in entry:
            _check_when(f"{name}: rule_overrides[{i}]", entry["when"], errors)
        if len(errors) == before:
            when = entry.get("when")
            kept.append({"index": i, "device": entry["device"], "player": entry["player"], "rule": entry["rule"],
                         "value": entry["value"], "reason": reason, "owner_statement": bool(entry.get("owner_statement")),
                         "kit": entry.get("kit"), "applied_at": entry.get("applied_at"),
                         "when": dict(when) if isinstance(when, dict) else None})
    return kept


def _check_when(where: str, when: Any, errors: List[str]) -> None:
    """``when`` (R5): the conditions an override was measured under; every value must be a concrete known token."""
    if not isinstance(when, dict):
        errors.append(f"{where}: when must be an object such as {{'audio_output': 'tv_speakers'}}")
        return
    for key, value in when.items():
        allowed = CONDITION_TOKENS.get(key)
        if allowed is None:
            errors.append(f"{where}: unknown condition {key!r} in when (known: {', '.join(CONDITION_TOKENS)})")
        elif not (isinstance(value, str) and value in allowed):
            errors.append(f"{where}: when.{key} must be one of {', '.join(allowed)}")


_MAX_ERROR_CHARS = 600


def _clean(text: Any) -> str:
    """One error text on ONE line: every character that is not printable (a newline, a NUL, a line separator) becomes '?'.

    Names from the settings file end up in error texts; this keeps a hostile name from forging a second line or flooding it.
    """
    out = "".join(c if c.isprintable() else "?" for c in str(text))
    return out if len(out) <= _MAX_ERROR_CHARS else out[:_MAX_ERROR_CHARS - 3] + "..."


def load_settings(path: Optional[Path] = None) -> Dict[str, Any]:
    """Read and validate the settings file. Never raises: ``{"path", "loaded", "errors", "data"}``.

    A missing file is not an error (``loaded`` False). A file that cannot be used at all is reported and ignored; an invalid
    entry inside a usable file is reported and dropped, the valid ones are kept.
    """
    result = _load_settings(path)
    result["errors"] = [_clean(e) for e in result["errors"]]
    return result


def _load_settings(path: Optional[Path]) -> Dict[str, Any]:
    try:
        p = Path(path) if path is not None else settings_path()
    except (RuntimeError, KeyError, OSError) as exc:
        return {"path": "", "loaded": False, "errors": [f"settings: cannot find the settings folder: {exc}"], "data": _empty_data()}
    name = p.name
    result: Dict[str, Any] = {"path": str(p), "loaded": False, "errors": [], "data": _empty_data()}
    errors: List[str] = result["errors"]
    try:
        with open(p, "rb") as fh:
            raw = fh.read(MAX_SETTINGS_BYTES + 1)
    except FileNotFoundError:
        return result
    except (OSError, ValueError) as exc:                               # ValueError: an embedded NUL character in the path
        errors.append(f"{name}: cannot read settings: {exc}")
        return result
    return _parse_bytes(raw, result)


def parse_settings_bytes(raw: Optional[bytes], path: Path) -> Dict[str, Any]:
    """``load_settings`` for bytes already read (``None`` = the file does not exist); the same result, never raises.

    The calibration ``apply`` reads the exact settings bytes once under its lock and validates THOSE bytes with this.
    """
    result: Dict[str, Any] = {"path": str(path), "loaded": False, "errors": [], "data": _empty_data()}
    if raw is not None:
        _parse_bytes(raw, result)
    result["errors"] = [_clean(e) for e in result["errors"]]
    return result


def _parse_bytes(raw: bytes, result: Dict[str, Any]) -> Dict[str, Any]:
    name = Path(result["path"]).name if result["path"] else "settings"
    errors: List[str] = result["errors"]
    if len(raw) > MAX_SETTINGS_BYTES:
        errors.append(f"{name}: settings file is larger than 1 MB; it is ignored")
        return result
    try:
        obj = json.loads(raw.decode("utf-8-sig"))
    except (ValueError, RecursionError) as exc:
        errors.append(f"{name}: cannot read settings: {exc}")
        return result
    if not isinstance(obj, dict):
        errors.append(f"{name}: settings must be a JSON object")
        return result
    schema = obj.get("schema")
    if schema != SETTINGS_SCHEMA:
        errors.append(f"{name}: schema must be '{SETTINGS_SCHEMA}' (found {dp._short(schema)}); the file is ignored")
        return result
    for key in obj:
        if key not in _TOP_KEYS:
            errors.append(f"{name}: unknown key {key!r} (typo?)")
    result["loaded"] = True
    if "devices" in obj:
        result["data"]["devices"] = _parse_devices(name, obj["devices"], errors)
    if "rule_overrides" in obj:
        result["data"]["rule_overrides"] = _parse_overrides(name, obj["rule_overrides"], errors)
    return result


def _existing_rule(player: Dict[str, Any], section: str, key: str) -> Optional[Dict[str, Any]]:
    """The rule an override would replace: the exact key, or, for ``key@container``, the plain key it would shadow.

    For ``limits`` the player's own limit, else the evaluator's default limit (``playback.DEFAULT_LIMITS``).
    """
    if section == "limits":
        return {**DEFAULT_LIMITS, **(player.get("limits") or {})}.get(key)
    rules = player.get(section) or {}
    rule = rules.get(key)
    if rule is None and "@" in key:
        rule = rules.get(dp.split_key(key)[0])
    return rule


def _check_override_evidence(where: str, rule_name: str, section: str, value: Any, statement: bool,
                             existing: Optional[Dict[str, Any]]) -> Optional[str]:
    """The evidence rule (R19). Returns an error text, or None when ``expand_rule`` should look at the rule next.

    An override of a rule that is itself ``official`` or ``owner`` evidence must be a deliberate ``owner`` statement:
    a weaker override could otherwise remove a documented veto or an owner's own finding.
    """
    fields = _LIMIT_FIELDS if section == "limits" else dp._FIELDS[section]
    if not isinstance(value, (list, tuple)) or len(value) != len(fields):
        return None                                                  # the shape error comes from expand_rule
    conf = value[fields.index("conf")]
    if not (isinstance(conf, str) and conf in dp.CONFIDENCE):
        return None                                                  # so does an unknown confidence word
    if conf == "official":
        return f"{where}: an override cannot claim official evidence"
    if conf == "owner":
        if not statement:
            return (f'{where}: confidence owner needs "owner_statement": true '
                    "(your own deliberate statement that you tested this)")
        if value[fields.index("src")] not in _OWNER_SOURCES:
            return f"{where}: confidence owner needs src owner_test or owner_settings"
    elif statement:
        return f"{where}: owner_statement is only used with confidence owner"
    if existing is not None and existing.get("conf") in dp.VETO_CONFIDENCE and conf != "owner":
        return (f'{where}: {dp._clip(rule_name)} overrides an {existing["conf"]} rule; '
                'that needs confidence owner and "owner_statement": true')
    return None


def effective_conditions(loaded: Dict[str, Any], profiles: Dict[str, dict], *,
                         cli_fs: Optional[str] = None) -> Dict[str, Dict[str, Optional[str]]]:
    """Per device the conditions in force NOW (R5): ``audio_output`` from the settings file; ``usb_filesystem`` = the
    command line ``--fs`` when given, else the settings file. ``None`` = unknown (an override that names it never applies)."""
    devices = ((loaded.get("data") or {}).get("devices")) or {}
    out: Dict[str, Dict[str, Optional[str]]] = {}
    for dev in profiles:
        entry = devices.get(dev) or {}
        out[dev] = {"audio_output": entry.get("audio_output"), "usb_filesystem": cli_fs or entry.get("usb_filesystem")}
    return out


def when_matches(when: Optional[Dict[str, Any]], conditions: Dict[str, Optional[str]]) -> bool:
    """True when every condition an override was measured under equals the condition in force (an unknown one never does)."""
    return all(conditions.get(key) is not None and conditions.get(key) == value for key, value in (when or {}).items())


def apply_settings(profiles: Dict[str, dict], loaded: Dict[str, Any], *,
                   cli_fs: Optional[str] = None) -> Tuple[Dict[str, dict], Dict[str, Any]]:
    """Merge the owner's facts into deep copies of the profiles.

    Returns ``(profiles, report)``; the report is ``{"path", "loaded", "errors", "applied", "inactive"}`` and ``applied`` lists every
    change as ``{"device", "player", "rule", "source", "reason", "confidence"}``. Every merged profile carries
    ``profile["settings"] = {"usb_filesystem": ..., "audio_output": ...}`` (None when not set).

    R5: the effective conditions of every device (``effective_conditions``, ``cli_fs`` = the command line ``--fs``) are
    computed FIRST. Every override is validated first (evidence rule, value); an invalid one is an error whatever its
    ``when``. A VALID override whose ``when`` differs from the conditions (or names a condition that is unknown now) is
    not used and is listed in ``inactive`` as ``{"rule", "device", "player", "reason"}``. Its reason says "... was
    measured under other settings (...); it is not used"; an inactive entry is not an error.
    """
    out = copy.deepcopy(profiles)
    path_text = str(loaded.get("path", ""))
    name = Path(path_text).name if path_text else "settings"
    errors: List[str] = list(loaded.get("errors") or [])
    applied: List[Dict[str, str]] = []
    inactive: List[Dict[str, str]] = []
    data = loaded.get("data") or _empty_data()
    devices = data.get("devices") or {}
    conditions = effective_conditions(loaded, profiles, cli_fs=cli_fs)          # before any merge

    def record(dev: str, pid: str, rule: str, source: str, reason: str, conf: str) -> None:
        applied.append({"device": dev, "player": pid, "rule": rule, "source": source, "reason": reason, "confidence": conf})

    def players_of(dev: str) -> Dict[str, Dict[str, Any]]:
        return {p["id"]: p for p in out[dev]["players"]}

    # 1. unknown devices and players
    known_players: Dict[str, List[str]] = {}
    for dev, entry in devices.items():
        if dev not in out:
            errors.append(f"{name}: devices.{dev}: no such device (known: {sorted(out)})")
            continue
        have = players_of(dev)
        known_players[dev] = []
        for pid in entry["players"]:
            if pid in have:
                known_players[dev].append(pid)
            else:
                errors.append(f"{name}: devices.{dev}.players.{pid}: no such player")

    # 2. audio output: only players that declare rules for that output change
    for dev in known_players:
        output = devices[dev]["audio_output"]
        if output not in ("soundbar", "avr"):
            continue
        for player in out[dev]["players"]:
            for key, rule in (player.get("audio_by_output") or {}).get(output, {}).items():
                player["audio"][key] = copy.deepcopy(rule)
                record(dev, player["id"], f"audio.{key}", "audio_output", f"audio output is {output} (owner settings)", rule["conf"])

    # 3. Store extensions: an owner fact that can only say "ok", so it can never veto
    for dev, pids in known_players.items():
        have = players_of(dev)
        for pid in pids:
            player = have[pid]
            for codec, flag in devices[dev]["players"][pid]["store_extensions"].items():
                declared = (player.get("store_extensions") or {}).get(codec)
                if not declared:
                    errors.append(f"{name}: devices.{dev}.players.{pid}.store_extensions.{codec}: "
                                  f"this player declares no Store extension for {codec}")
                    continue
                if flag:
                    player["video_codecs"][codec] = {"status": "ok", "conf": "owner", "src": _OWNER_SETTINGS_SOURCE,
                                                     "note": f"{declared} installed (owner settings); playback itself is not yet tested"}
                    player["sources"][_OWNER_SETTINGS_SOURCE] = path_text
                    record(dev, pid, f"video_codecs.{codec}", "store_extensions", f"{declared} installed (owner settings)", "owner")

    # 4. rule overrides, one at a time; the later of two overrides of the same rule wins
    for o in data.get("rule_overrides") or []:
        where = f"{name}: rule_overrides[{o['index']}]"
        dev, pid = o["device"], o["player"]
        if dev not in out:
            errors.append(f"{where}: no such device {dev!r} (known: {sorted(out)})")
            continue
        player = players_of(dev).get(pid)
        if player is None:
            errors.append(f"{where}: no such player {pid!r} on device {dev!r}")
            continue
        section, dot, key = o["rule"].partition(".")
        if not dot or not key or section not in OVERRIDE_SECTIONS:
            errors.append(f"{where}: rule must be <section>.<key> with section one of {list(OVERRIDE_SECTIONS)}")
            continue
        # B3 fix round 3: the entry is validated FIRST (evidence rule, value shape and words), exactly as with matching
        # conditions; an invalid entry is an error whatever its ``when``. Only a valid entry that is merely out of
        # condition is listed in ``inactive`` (and is not merged).
        refused = _check_override_evidence(where, o["rule"], section, o["value"], o["owner_statement"],
                                           _existing_rule(player, section, key))
        if refused:
            errors.append(refused)
            continue
        sources = {**player["sources"], _OWNER_SETTINGS_SOURCE: path_text}
        rule, rule_errors = dp.expand_rule(where, section, key, o["value"], sources)
        if rule is None or rule_errors:
            errors.extend(rule_errors or [f"{where}: the rule is not valid"])
            continue
        when = o.get("when")
        if when and not when_matches(when, conditions[dev]):
            now = ", ".join(f"{k} {conditions[dev].get(k) or 'unknown'}" for k in when)
            reason = (f"{where}: {o['rule']} was measured under other settings ("
                      + ", ".join(f"{k} {v}" for k, v in when.items()) + f"; now {now}); it is not used")
            inactive.append({"rule": o["rule"], "device": dev, "player": pid, "reason": _clean(reason)})
            continue
        player.setdefault(section, {})[key] = rule                   # an optional section (behaviour) may be absent
        if rule["src"] == _OWNER_SETTINGS_SOURCE:
            player["sources"][_OWNER_SETTINGS_SOURCE] = path_text
        record(dev, pid, o["rule"], "rule_overrides", o["reason"], rule["conf"])

    # 5. the plain facts every consumer may need
    for dev, profile in out.items():
        entry = devices.get(dev) or {}
        profile["settings"] = {"usb_filesystem": entry.get("usb_filesystem"), "audio_output": entry.get("audio_output")}

    return out, {"path": path_text, "loaded": bool(loaded.get("loaded")), "errors": [_clean(e) for e in errors],
                 "applied": applied, "inactive": inactive}
