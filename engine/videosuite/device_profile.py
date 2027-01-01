"""Device profiles are DATA (videosuite/devices/*.json), strictly validated.

Rules are compact arrays ending in a source id: ``[value, confidence, note, src]``; HDR rules are
``[out, risk, qoe, confidence, note, src]``. ``src`` is a key of the player's ``sources`` map (a URL or a text),
``inference`` (our own deduction) or ``owner_test`` (the owner tried it on the device). The optional ``behaviour``
section (absent = empty) holds player behaviours such as ``audio_track_selection`` (``best`` or ``default``).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

# Evidence strength, strongest first (``evidence`` in a playback result is the weakest rule that was used).
CONFIDENCE = ("official", "owner", "reviewed", "forum", "inferred", "unknown")
VETO_CONFIDENCE = ("official", "owner")          # only these may make a file WONT_PLAY
SOURCED_CONFIDENCE = ("official", "owner", "reviewed", "forum")      # these need a real source id
UNCERTAIN_CONFIDENCE = ("forum", "inferred", "unknown")             # these widen the score range

# Quality-of-experience values of an HDR path. They are EDITORIAL POLICY, not measurements: they decide how much a
# path is worth next to the others (a Dolby Vision file shown as Dolby Vision beats the same file shown through its
# HDR10 base layer, which beats tone-mapped SDR). Profiles may only use these constants (a test enforces it), so the
# policy lives in one place and can be changed in one place.
QOE_EXCELLENT = 100        # Dolby Vision with its dynamic metadata on a Dolby Vision display
QOE_VERY_GOOD = 90         # Dolby Vision with a known restriction (profile 5 colour limits, base layer + RPU only); HDR10+ shown as HDR10+
QOE_GOOD = 85              # static HDR10 on an HDR display; Dolby Vision whose enhancement layer is not rendered
QOE_DECENT = 80            # HLG on an HDR display
QOE_FALLBACK = 75          # Dolby Vision file shown through its HDR10 base layer on a Dolby Vision display (the Sony), or a Dolby Vision path nobody has verified yet; on displays without Dolby Vision the same case uses the HDR10 value (QOE_GOOD on the tablet, QOE_TONEMAPPED_HDR on the laptop)
QOE_PLAIN = 70             # SDR shown as SDR
QOE_LIMITED = 60           # a weak HDR path (base layer of a profile 7 FEL file, HLG-based Dolby Vision, rare variants)
QOE_TONEMAPPED_HDR = 55    # HDR10/HDR10+/HLG tone-mapped to SDR
QOE_TONEMAPPED_DV = 50     # Dolby Vision tone-mapped to SDR
QOE_BROKEN = 10            # wrong colours (Dolby Vision profile 5 without a Dolby Vision decoder)
QOE_VALUES = (QOE_EXCELLENT, QOE_VERY_GOOD, QOE_GOOD, QOE_DECENT, QOE_FALLBACK, QOE_PLAIN, QOE_LIMITED,
              QOE_TONEMAPPED_HDR, QOE_TONEMAPPED_DV, QOE_BROKEN)

HDR_KEYS = ("dv_p5", "dv_p7_mel", "dv_p7_fel", "dv_p8_1", "dv_p8_4", "dv_other", "hdr10plus", "hdr10", "hlg", "sdr")
VIDEO_CODEC_KEYS = ("hevc", "h264", "av1", "vp9", "vp8", "mpeg4", "mpeg2video", "vc1", "prores")
CONTAINER_KEYS = ("matroska", "mp4", "mpegts", "avi", "mpeg")
AUDIO_KEYS = ("ac3", "eac3", "dts", "dts_hd", "truehd", "aac", "flac", "opus", "vorbis", "mp3", "pcm", "alac")
SUBTITLE_KEYS = ("subrip", "ass", "mov_text", "hdmv_pgs_subtitle", "dvd_subtitle", "webvtt")
LIMIT_KEYS = ("max_width", "max_height", "max_fps", "max_hevc_level", "max_subtitle_tracks")      # optional guard limits of a player
PROFILE_DIR = Path(__file__).resolve().parent / "devices"

_STATUS = {"ok", "risky", "unsupported"}
_FIELDS = {
    "video_codecs": ("status", "conf", "note", "src"),
    "containers": ("status", "conf", "note", "src"),
    "hdr_map": ("out", "risk", "qoe", "conf", "note", "src"),
    "audio": ("mode", "conf", "note", "src"),
    "subtitles": ("mode", "conf", "note", "src"),
    "behaviour": ("value", "conf", "note", "src"),
}
_OPTIONAL_SECTIONS = ("behaviour",)                     # rule sections a player may leave out (absent = an empty section)
_VALUE_FIELD = {"video_codecs": "status", "containers": "status", "hdr_map": "out", "audio": "mode", "subtitles": "mode",
                "behaviour": "value"}
_ENUMS = {
    ("video_codecs", "status"): _STATUS, ("containers", "status"): _STATUS,
    ("hdr_map", "out"): {"dolby_vision", "hdr10", "hdr10plus", "hlg", "sdr", "tonemapped_sdr", "wrong_colours"},
    ("hdr_map", "risk"): {"none", "hang", "wont_open"},
    ("audio", "mode"): {"decode", "decode_objects", "passthrough", "core_only", "silent", "unknown"},
    ("subtitles", "mode"): {"supported", "external_only", "unreliable", "unsupported", "unknown"},
    ("behaviour", "value"): {"best", "default"},
}
_BASE_KEYS = {"video_codecs": VIDEO_CODEC_KEYS, "containers": CONTAINER_KEYS, "hdr_map": HDR_KEYS,
              "audio": AUDIO_KEYS, "subtitles": SUBTITLE_KEYS, "behaviour": ("audio_track_selection",)}
_CONTAINER_SUFFIX_SECTIONS = ("hdr_map", "audio")      # keys like "dv_p8_1@matroska" or "dts@mp4"
_UNKNOWN_CONF_VALUES = {"video_codecs": ("risky",), "containers": ("risky",), "audio": ("unknown",), "subtitles": ("unknown",),
                        "behaviour": ()}
_WEIGHTS = ("video", "audio", "subtitles", "container")


class ProfileError(ValueError):
    """A device profile is malformed; the message names the file and the rule path."""


def _clip(text: str, limit: int = 80) -> str:
    """At most ``limit`` characters; a longer text is cut and ends with '...' (a bad value must not flood an error text)."""
    return text if len(text) <= limit else text[:limit - 3] + "..."


def _short(value: Any) -> str:
    """``repr`` of a bad value, cut to 80 characters."""
    return _clip(repr(value))


def split_key(key: str) -> Tuple[str, Optional[str]]:
    """``'dv_p8_1@matroska'`` -> ``('dv_p8_1', 'matroska')``; a plain key has no container."""
    base, sep, container = key.partition("@")
    return base, (container if sep else None)


def lookup_rule(rules: Dict[str, Dict[str, Any]], key: str, container: Optional[str]) -> Tuple[str, Optional[Dict[str, Any]]]:
    """Container-conditional lookup: ``key@container`` first, then ``key``. Returns ``(matched key, rule or None)``."""
    if container and f"{key}@{container}" in rules:
        return f"{key}@{container}", rules[f"{key}@{container}"]
    return key, rules.get(key)


def _check_key(where: str, section: str, key: str, errors: List[str]) -> bool:
    base, container = split_key(key)
    if base not in _BASE_KEYS[section]:
        errors.append(f"{where}: unknown key {_short(key)} in {section} (typo? known: {list(_BASE_KEYS[section])})")
        return False
    if "@" in key:
        if section not in _CONTAINER_SUFFIX_SECTIONS:
            errors.append(f"{where}: {section} keys cannot carry a container suffix ({_short(key)})")
            return False
        if container not in CONTAINER_KEYS:
            errors.append(f"{where}: {_short(key)} names an unknown container (known: {list(CONTAINER_KEYS)})")
            return False
    return True


def _expand(src: str, section: str, key: str, rule: Any, sources: Dict[str, str], errors: List[str]) -> Optional[Dict[str, Any]]:
    where = f"{src}: {section}.{_clip(str(key))}"
    fields = _FIELDS[section]
    if not isinstance(rule, (list, tuple)) or len(rule) != len(fields):
        errors.append(f"{where} must be a list of {len(fields)} items {list(fields)}")
        return None
    d = dict(zip(fields, rule))
    ok = True
    for (sec, field), allowed in _ENUMS.items():
        if sec == section and not (isinstance(d[field], str) and d[field] in allowed):
            errors.append(f"{where}: {field} {_short(d[field])} is not one of {sorted(allowed)}")
            ok = False
    conf = d["conf"]
    if not (isinstance(conf, str) and conf in CONFIDENCE):
        errors.append(f"{where}: confidence {_short(conf)} is not one of {list(CONFIDENCE)}")
        return None
    if not isinstance(d["note"], str):
        errors.append(f"{where}: note must be a string")
        ok = False
    if section == "hdr_map":
        q = d["qoe"]
        if not (isinstance(q, (int, float)) and not isinstance(q, bool) and 0 <= q <= 100):
            errors.append(f"{where}: qoe must be 0-100")
            ok = False
        if conf == "unknown":
            errors.append(f"{where}: an HDR rule cannot have confidence 'unknown'; use inferred (or forum) and say so in the note")
            ok = False
    elif conf == "unknown" and ok and d[_VALUE_FIELD[section]] not in _UNKNOWN_CONF_VALUES[section]:
        errors.append(f"{where}: confidence 'unknown' can only carry {list(_UNKNOWN_CONF_VALUES[section])}, not {_short(d[_VALUE_FIELD[section]])}; "
                      "use inferred or forum for a definite value")
        ok = False
    s = d["src"]
    if not isinstance(s, str):
        errors.append(f"{where}: src must be a string")
        ok = False
    elif conf in SOURCED_CONFIDENCE:
        if not (s in sources or (s == "owner_test" and conf == "owner")):
            errors.append(f"{where}: confidence {_short(conf)} needs a src that is a key of this player's sources {sorted(sources)}"
                          f"{' (or owner_test for owner)' if conf == 'owner' else ''}, not {_short(s)}")
            ok = False
    elif s not in ("", "inference", "owner_test") and s not in sources:
        errors.append(f"{where}: src {_short(s)} is not a key of this player's sources and not 'inference'")
        ok = False
    return d if ok else None


def _expand_limit(where: str, key: str, rule: Any, sources: Dict[str, str], errors: List[str]) -> Optional[Dict[str, Any]]:
    """Validate one ``limits`` rule ``[value, conf, note, src]``; ``where`` is the full location prefix. None after an error."""
    if not isinstance(rule, (list, tuple)) or len(rule) != 4:
        errors.append(f"{where} must be a list of 4 items [value, conf, note, src]")
        return None
    if key not in LIMIT_KEYS:
        errors.append(f"{where}: unknown key {_short(key)} in limits (typo? known: {list(LIMIT_KEYS)})")
        return None
    value, conf, note, s = rule
    ok = True
    number = isinstance(value, (int, float)) and not isinstance(value, bool)
    if number:
        try:
            number = math.isfinite(value) and value > 0           # an int above the float range overflows isfinite: not a usable number
        except OverflowError:
            number = False
    if number and key != "max_fps" and not isinstance(value, int):
        number = False                                                  # only the frame rate may be fractional
    if not number:
        errors.append(f"{where}: value must be a number above 0 (a whole number for {key})")
        ok = False
    if conf == "unknown":
        errors.append(f"{where}: a limit cannot have confidence 'unknown'")
        return None
    if not (isinstance(conf, str) and conf in CONFIDENCE):
        errors.append(f"{where}: confidence {_short(conf)} is not one of {list(CONFIDENCE)}")
        return None
    if not isinstance(note, str):
        errors.append(f"{where}: note must be a string")
        ok = False
    if not isinstance(s, str):
        errors.append(f"{where}: src must be a string")
        ok = False
    elif conf in SOURCED_CONFIDENCE:
        if not (s in sources or (s == "owner_test" and conf == "owner")):
            errors.append(f"{where}: confidence {_short(conf)} needs a src that is a key of this player's sources {sorted(sources)}")
            ok = False
    elif s not in ("", "inference", "owner_test") and s not in sources:
        errors.append(f"{where}: src {_short(s)} is not a key of this player's sources and not 'inference'")
        ok = False
    return {"value": value, "conf": conf, "note": note, "src": s} if ok else None


def expand_rule(where: str, section: str, key: str, rule: Any, sources: Dict[str, str]) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """Validate one rule of a player section (the five rule sections or ``limits``) with the profile loader's own checks.

    ``where`` is the location prefix of the error texts. Returns ``(expanded rule or None, errors)``.
    """
    errors: List[str] = []
    if section == "limits":
        return _expand_limit(f"{where}: limits.{_clip(str(key))}", key, rule, sources, errors), errors
    if section not in _FIELDS:
        errors.append(f"{where}: {_short(section)} is not a rule section (known: {[*_FIELDS, 'limits']})")
        return None, errors
    if not _check_key(where, section, key, errors):
        return None, errors
    return _expand(where, section, key, rule, sources, errors), errors


_AUDIO_OUTPUTS = ("soundbar", "avr")       # outputs a player may declare its own audio rules for (``audio_by_output``)
_PLAYER_KEYS = set(_FIELDS) | {"id", "label", "default", "filesystem", "weights", "sources", "limits", "store_extensions",
                               "audio_by_output"}


def _expand_player(src: str, player: Any, errors: List[str]) -> Optional[Dict[str, Any]]:
    if not isinstance(player, dict):
        errors.append(f"{src}: every entry of players must be an object")
        return None
    pid_raw = player.get("id")
    pid = pid_raw if isinstance(pid_raw, str) and pid_raw else None
    out: Dict[str, Any] = {"id": pid, "label": player.get("label", ""), "default": bool(player.get("default"))}
    tag = f"{src} [{pid or '?'}]"
    if pid is None:
        errors.append(f"{src}: a player has no id (a non-empty string is required)")
    for extra in sorted(set(player) - _PLAYER_KEYS):
        errors.append(f"{tag}: unknown key {extra!r} (typo?)")
    raw_sources = player.get("sources")
    if not (isinstance(raw_sources, dict) and all(isinstance(k, str) and k and isinstance(v, str) and v for k, v in raw_sources.items())):
        errors.append(f"{tag}: sources must be an object mapping a source id to a URL or text")
        raw_sources = {}
    out["sources"] = dict(raw_sources)
    for section in _FIELDS:
        rules = player.get(section)
        if section in _OPTIONAL_SECTIONS and section not in player:
            rules = {}
        if not isinstance(rules, dict):
            errors.append(f"{tag}: {section} must be an object" if section in _OPTIONAL_SECTIONS else f"{tag}: section {section} is missing")
            out[section] = {}
            continue
        out[section] = {}
        for key, rule in rules.items():
            if not _check_key(f"{tag}: {section}.{key}", section, key, errors):
                continue
            d = _expand(tag, section, key, rule, out["sources"], errors)
            if d is not None:
                out[section][key] = d
    out["limits"] = {}
    raw_limits = player.get("limits", {})
    if not isinstance(raw_limits, dict):
        errors.append(f"{tag}: limits must be an object")
    else:
        for key, rule in raw_limits.items():
            d = _expand_limit(f"{tag}: limits.{key}", key, rule, out["sources"], errors)
            if d is not None:
                out["limits"][key] = d
    out["store_extensions"] = {}
    raw_ext = player.get("store_extensions", {})
    if not isinstance(raw_ext, dict):
        errors.append(f"{tag}: store_extensions must be an object mapping a video codec to the name of its Store extension")
    else:
        for codec, ext in raw_ext.items():
            if codec not in VIDEO_CODEC_KEYS:
                errors.append(f"{tag}: store_extensions.{codec}: unknown codec (known: {list(VIDEO_CODEC_KEYS)})")
            elif not (isinstance(ext, str) and ext.strip()):
                errors.append(f"{tag}: store_extensions.{codec} must be a non-empty string (the name of the Store extension)")
            else:
                out["store_extensions"][codec] = ext
    out["audio_by_output"] = {}
    raw_abo = player.get("audio_by_output", {})
    if not isinstance(raw_abo, dict):
        errors.append(f"{tag}: audio_by_output must be an object mapping an audio output to audio rules")
    else:
        for output, rules in raw_abo.items():
            if output not in _AUDIO_OUTPUTS:
                errors.append(f"{tag}: audio_by_output has unknown output {output!r} (known: {list(_AUDIO_OUTPUTS)})")
            elif not isinstance(rules, dict):
                errors.append(f"{tag}: audio_by_output.{output} must be an object of audio rules")
            else:
                out["audio_by_output"][output] = {}
                for key, rule in rules.items():
                    where = f"{tag}: audio_by_output.{output}"
                    if not _check_key(f"{where}: audio.{key}", "audio", key, errors):
                        continue
                    d = _expand(where, "audio", key, rule, out["sources"], errors)
                    if d is not None:
                        out["audio_by_output"][output][key] = d
    for key in HDR_KEYS:
        if key not in out["hdr_map"]:
            errors.append(f"{tag}: hdr_map.{key} is missing")
    fs = player.get("filesystem") or {}
    cap = fs.get("fat32_max_bytes") if isinstance(fs, dict) else None
    if not isinstance(fs, dict) or not (cap is None or (isinstance(cap, int) and not isinstance(cap, bool) and cap > 0)):
        errors.append(f"{tag}: filesystem.fat32_max_bytes must be a positive integer or null")
        fs, cap = {}, None
    out["filesystem"] = {"fat32_max_bytes": cap, "note": str(fs.get("note", ""))}
    w = player.get("weights")
    w = w if isinstance(w, dict) else {}
    if not all(isinstance(w.get(k), (int, float)) and not isinstance(w.get(k), bool) and w[k] >= 0 for k in _WEIGHTS) or sum(w.get(k, 0) for k in _WEIGHTS if isinstance(w.get(k), (int, float))) <= 0:
        errors.append(f"{tag}: weights must give non-negative numbers for {list(_WEIGHTS)}")
    out["weights"] = {k: float(w[k]) if isinstance(w.get(k), (int, float)) else 0.0 for k in _WEIGHTS}
    return out


def load_profile(path: Union[str, Path]) -> Dict[str, Any]:
    """Load and validate one profile file; every problem is collected into one ``ProfileError`` naming the file."""
    path = Path(path)
    src = path.name
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ProfileError(f"{src}: cannot read profile: {exc}") from exc
    if not isinstance(raw, dict):
        raise ProfileError(f"{src}: a profile must be a JSON object")
    errors: List[str] = []
    for key in ("id", "label", "display", "players"):
        if key not in raw:
            errors.append(f"{src}: missing key {key}")
    if "id" in raw and not (isinstance(raw["id"], str) and raw["id"]):
        errors.append(f"{src}: id must be a non-empty string")
    plist = raw.get("players")
    if not isinstance(plist, list) or not plist:
        errors.append(f"{src}: players must be a non-empty list")
        plist = []
    players = [p for p in (_expand_player(src, p, errors) for p in plist) if p is not None]
    defaults = sum(1 for p in players if p["default"])
    if players and defaults != 1:
        errors.append(f"{src}: exactly one default player is required (found {defaults})")
    ids = [p["id"] for p in players if p["id"]]
    for dup in sorted({i for i in ids if ids.count(i) > 1}):
        errors.append(f"{src}: duplicate player id {dup!r}")
    display = raw.get("display")
    if "display" in raw and not isinstance(display, dict):
        errors.append(f"{src}: display must be an object")
    peak = display.get("peak_nits") if isinstance(display, dict) else None
    if not (isinstance(peak, list) and len(peak) == 2 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in peak)
            and peak[0] <= peak[1]):
        errors.append(f"{src}: display.peak_nits must be two ascending numbers [low, high]")
    if errors:
        raise ProfileError("; ".join(errors))
    profile = {k: raw[k] for k in ("id", "label", "display")}
    profile.update({"rules_version": raw.get("rules_version", 1), "verified_by_owner": bool(raw.get("verified_by_owner")),
                    "players": players})
    return profile


def load_profiles(directory: Optional[Union[str, Path]] = None) -> Dict[str, Dict[str, Any]]:
    """Load every ``*.json`` profile of a folder (default: the bundled ``devices`` folder); ids must be unique."""
    folder = Path(directory) if directory else PROFILE_DIR
    profiles: Dict[str, Dict[str, Any]] = {}
    for f in sorted(folder.glob("*.json")):
        p = load_profile(f)
        if p["id"] in profiles:
            raise ProfileError(f"{f.name}: profile id {p['id']!r} is already defined by another file")
        profiles[p["id"]] = p
    return profiles


def get_player(profile: Dict[str, Any], player_id: Optional[str] = None) -> Dict[str, Any]:
    """The named player, or the profile's default player when ``player_id`` is None."""
    for p in profile["players"]:
        if (player_id is None and p["default"]) or p["id"] == player_id:
            return p
    raise ProfileError(f"{profile['id']}: no player {player_id!r}")
