"""Evaluate one media record against one (device, player): verdict, score, evidence, what you will actually see and hear."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from videosuite.device_profile import CONFIDENCE, UNCERTAIN_CONFIDENCE, VETO_CONFIDENCE, ProfileError, get_player, lookup_rule

_DV_KEYS = {"dv_p5", "dv_p7_mel", "dv_p7_fel", "dv_p8_1", "dv_p8_4", "dv_other"}
_OUT_LABEL = {"dolby_vision": "Dolby Vision", "hdr10": "HDR10", "hdr10plus": "HDR10+", "hlg": "HLG",
              "sdr": "SDR", "tonemapped_sdr": "SDR (tone-mapped)", "wrong_colours": "wrong colours"}
_OUT_CLASS = {"dolby_vision": "dolby_vision", "hdr10plus": "hdr10plus", "hdr10": "hdr10", "hlg": "hlg", "sdr": "sdr",
              "tonemapped_sdr": "sdr", "wrong_colours": "broken"}                  # what the picture LOOKS like on the player
_HYBRID_KEYS = ("dv_p8_1",)                                # Dolby Vision files whose base layer can carry HDR10+ as well
_SOURCE_LABEL = {"hdr10": "HDR10", "hdr10plus": "HDR10+", "hlg": "HLG"}
_NO_RULE = {"mode": "unknown", "conf": "unknown", "note": "", "src": ""}
_UNUSABLE_SUBTITLES = ("external_only", "unreliable", "unsupported")       # embedded tracks that will not show
_RANGE_PAD = 15.0
ATMOS_OBJECTS_BONUS: float = 10.0
DEFAULT_SILENT_AUDIO_SCORE: float = 30.0       # audio part when the default track is silent and the owner must switch tracks (R2)
_SELECTION_RULE = "behaviour.audio_track_selection"
_LANGUAGE_GROUPS = (
    ("eng", "en", "english"), ("fre", "fra", "fr", "french"), ("ger", "deu", "de", "german"), ("spa", "es", "spanish"),
    ("ita", "it", "italian"), ("por", "pt", "portuguese"), ("rus", "ru", "russian"), ("jpn", "ja", "japanese"),
    ("chi", "zho", "zh", "chinese"), ("kor", "ko", "korean"), ("hin", "hi", "hindi"), ("ara", "ar", "arabic"),
    ("dut", "nld", "nl", "dutch"), ("swe", "sv", "swedish"), ("dan", "da", "danish"), ("nor", "nob", "no", "nb", "norwegian"),
    ("fin", "fi", "finnish"), ("pol", "pl", "polish"), ("tur", "tr", "turkish"), ("cze", "ces", "cs", "czech"),
    ("gre", "ell", "el", "greek"), ("heb", "he", "hebrew"), ("hun", "hu", "hungarian"), ("tha", "th", "thai"),
    ("ukr", "uk", "ukrainian"), ("bul", "bg", "bulgarian"), ("rum", "ron", "ro", "romanian"), ("vie", "vi", "vietnamese"),
    ("ind", "id", "indonesian"), ("tam", "ta", "tamil"), ("tel", "te", "telugu"))
_LANGUAGE = {alias: group[0] for group in _LANGUAGE_GROUPS for alias in group}
_UNDETERMINED = ("", "und", "unk", "zxx", "mul", "mis")
_DEFAULT_LIMIT_NOTE = ("no rule of this player covers it; files above 4096x2304, above 60 fps or with HEVC level above 5.2 "
                       "are outside what the profiles were checked for")
# Used for a player that declares no limit of its own (a player's own limit wins). There is no default subtitle-track limit.
DEFAULT_LIMITS = {key: {"value": value, "conf": "inferred", "note": _DEFAULT_LIMIT_NOTE, "src": "inference"}
                  for key, value in (("max_width", 4096), ("max_height", 2304), ("max_fps", 60.0), ("max_hevc_level", 156))}


def normalise_language(value: Any) -> str:
    """ISO 639-1/2 codes and English names to one three-letter code (``en``/``eng``/``English`` -> ``eng``); '' = unknown."""
    v = str(value or "").strip().lower().replace("_", "-").split("-")[0]
    if v in _UNDETERMINED:
        return ""
    return _LANGUAGE.get(v, v)


def hdr_key(record: Dict[str, Any]) -> str:
    """The rule key for the file's HDR type: ``dv_p5``, ``dv_p7_fel``, ``dv_p8_1``, ``hdr10plus``, ``hdr10``, ``hlg``, ``sdr``..."""
    hdr = record.get("hdr") or {}
    dv = hdr.get("dolby_vision") or {}
    if dv.get("status") == "ok":
        profile, sub = dv.get("profile"), str(dv.get("sub_profile") or "")
        if profile == 5:
            return "dv_p5"
        if profile == 7:
            return "dv_p7_mel" if dv.get("el_type") == "MEL" else "dv_p7_fel"      # unknown layer: assume the worse
        if profile == 8:
            if sub == "8.1" or dv.get("base_layer") == "hdr10":
                return "dv_p8_1"
            if sub == "8.4" or dv.get("base_layer") == "hlg":
                return "dv_p8_4"
        return "dv_other"
    formats = hdr.get("formats") or []
    if "hdr10plus" in formats:
        return "hdr10plus"
    if "hdr10" in formats:
        return "hdr10"
    if "hlg" in formats:
        return "hlg"
    return "sdr"


def audio_key(track: Dict[str, Any]) -> str:
    """The rule key for an audio track (``dts_hd`` covers DTS-HD MA/HRA and DTS:X; ``pcm`` covers every PCM variant)."""
    codec = (track.get("codec") or "").lower()
    profile = (track.get("profile") or "").lower()
    if codec == "dts":
        return "dts_hd" if any(t in profile for t in ("dts-hd ma", "dts-hd hra", "dts:x", "dts-x")) else "dts"
    if codec.startswith("pcm"):
        return "pcm"
    return codec


def _audio_label(track: Dict[str, Any], mode: str) -> str:
    key = audio_key(track)
    channels = track.get("channels") or 0
    if mode == "core_only":
        key, channels = ("dts" if key == "dts_hd" else key), min(channels, 6) if channels else 0
    name = "DTS-HD" if key == "dts_hd" else (key.upper() or "AUDIO")
    return f"{name} {channels or '?'}ch"


def _issue(code: str, severity: str, message: str, conf: str = "n/a", rule: str = "") -> Dict[str, str]:
    return {"code": code, "severity": severity, "message": message, "confidence": conf, "rule": rule}


def _status_factor(rule: Optional[Dict[str, Any]], what: str, key: Any, section: str,
                   issues: List[Dict[str, str]]) -> float:
    """1.0 ok, 0.6 risky/unlisted, 0.0 vetoed (documented unsupported), 0.2 unsupported but only below official level."""
    rid = f"{section}.{key}"
    if rule is None:
        issues.append(_issue(f"{section}_unlisted", "risk", f"{what} {key!r} is not covered by this player's rules", "unknown", rid))
        return 0.6
    status, conf, note = rule["status"], rule["conf"], rule.get("note", "")
    if status == "ok":
        if note:
            issues.append(_issue(f"{'video_codec' if section == 'video_codecs' else 'container'}_note", "info", f"{what} {key}: {note}", conf, rid))
        return 1.0
    if status == "risky":
        issues.append(_issue(f"{section}_risky", "risk", f"{what} {key} may not play: {note or 'not confirmed'}", conf, rid))
        return 0.6
    if conf in VETO_CONFIDENCE:
        issues.append(_issue(f"{section}_unsupported", "veto", f"{what} {key} is not supported: {note}", conf, rid))
        return 0.0
    issues.append(_issue(f"{section}_unsupported", "risk", f"{what} {key} is probably not supported: {note}", conf, rid))
    return 0.2


def _audio_rank(track: Dict[str, Any], rule: Dict[str, Any]) -> Tuple[int, int, int]:
    """(decodable state, lossless decoded, channels): full decode 3 > core only 2 > unverified 1 > silent 0."""
    mode = rule["mode"]
    state = 3 if mode in ("decode", "decode_objects", "passthrough") else 2 if mode == "core_only" else 1 if mode == "unknown" else 0
    return state, 1 if (track.get("lossless") and mode in ("decode", "decode_objects")) else 0, track.get("channels") or 0


_STATE = {3: "decodable", 2: "decodable", 1: "unverified", 0: "silent"}


def _stream_order(position: int, track: Dict[str, Any]) -> Tuple[float, int]:
    """Sort key by stream index (a missing or odd index sorts last), then by position in the record."""
    idx = track.get("index")
    return (float(idx) if isinstance(idx, int) and not isinstance(idx, bool) else float("inf"), position)


def _pick_audio(tracks: List[Dict[str, Any]], rules: Dict[str, Dict[str, Any]], container: Optional[str],
                lang: str, selection: str = "best") -> Dict[str, Any]:
    """Choose the audio track the player would use: preferred language first, then decodability, lossless, channels.

    ``language`` in the result is ``None`` (fine), ``'absent'`` (no track is labelled with the language) or
    ``'undecodable'`` (the tracks in the language cannot be decoded here; a track in another language is used).

    ``selection='default'`` (``behaviour.audio_track_selection``, ruling R2): the player plays the track of the language
    that is flagged default (several flagged: the lowest stream index; none flagged: the first track of the language by
    stream index). The result then also holds ``default_choice``: ``{"default_track": candidate, "alternative":
    candidate or None}`` (a candidate is a dict with ``track``, ``rule`` and ``rule_id``); ``alternative`` is set only when
    the default track is silent and another track of the file decodes (an ``unknown`` rule is not decodable here).
    With no track in the wanted language the same rules run over ALL tracks of the file (ruling R2 amendment); the
    ``'absent'`` language problem is kept. ``default_choice`` is ``None`` when the default rule decides nothing (a silent
    default without a decodable alternative): the result is then exactly the ``best`` choice.
    """
    want = normalise_language(lang)
    cands = []
    for t in tracks:
        matched, rule = lookup_rule(rules, audio_key(t), container)
        rule = rule or _NO_RULE
        cands.append({"track": t, "rule": rule, "rule_id": f"audio.{matched}", "rank": _audio_rank(t, rule),
                      "lang": normalise_language(t.get("lang"))})
    in_language = [c for c in cands if want and c["lang"] == want]
    problem = None
    if want and not in_language and any(c["lang"] for c in cands):
        problem = "absent"
    best = max(in_language or cands, key=lambda c: c["rank"])
    if in_language and best["rank"][0] == 0:
        other = max(cands, key=lambda c: c["rank"])
        if other["rank"][0] > 0:
            best, problem = other, "undecodable"
    result = {"track": best["track"], "rule": best["rule"], "rule_id": best["rule_id"], "state": _STATE[best["rank"][0]],
              "language": problem, "all": cands}
    if selection != "default":
        return result
    result["default_choice"] = None
    # the pool is the wanted language's tracks; with none, ALL tracks of the file (ruling R2 amendment); the language
    # problem ("absent") stays what it was
    pool = in_language or cands
    language = None if in_language else problem
    order = sorted(range(len(cands)), key=lambda i: _stream_order(i, cands[i]["track"]))
    pool_ids = {id(c) for c in pool}
    ordered = [cands[i] for i in order if id(cands[i]) in pool_ids]
    flagged = [c for c in ordered if c["track"].get("default") is True]
    chosen = (flagged or ordered)[0]
    if chosen["rank"][0] > 0:                                           # the default track is played (even when it is not the best)
        result.update({"track": chosen["track"], "rule": chosen["rule"], "rule_id": chosen["rule_id"],
                       "state": _STATE[chosen["rank"][0]], "language": language,
                       "default_choice": {"default_track": chosen, "alternative": None}})
        return result
    others = [c for c in cands if c is not chosen and c["rank"][0] >= 2]
    if not others:
        return result                                                   # silent default, nothing to switch to: today's result
    alt = max(others, key=lambda c: (c["lang"] == want, c["rank"]))
    if in_language:
        language = None if alt["lang"] == want else "undecodable"
    result.update({"track": chosen["track"], "rule": chosen["rule"], "rule_id": chosen["rule_id"], "state": "silent",
                   "language": language, "default_choice": {"default_track": chosen, "alternative": alt}})
    return result


def _pick_subtitle(subs: List[Dict[str, Any]], rules: Dict[str, Dict[str, Any]], lang: str) -> Dict[str, Any]:
    """Best subtitle track in the preferred language (all tracks when none matches). ``usable``: supported or unverified."""
    want = normalise_language(lang)
    pool = [s for s in subs if want and normalise_language(s.get("lang")) == want] or subs
    scored = []
    for s in pool:
        rule = rules.get(s.get("format") or "") or _NO_RULE
        scored.append((0 if rule["mode"] in _UNUSABLE_SUBTITLES else 2 if rule["mode"] == "supported" else 1, s, rule))
    rank, best, rule = max(scored, key=lambda x: x[0])
    return {"track": best, "rule": rule, "rule_id": f"subtitles.{best.get('format')}", "usable": rank > 0,
            "formats": sorted({s.get("format") or "?" for s in pool}),
            "in_language": bool(want) and any(normalise_language(s.get("lang")) == want for s in subs)}


def evaluate(record: Dict[str, Any], profile: Dict[str, Any], player: Optional[Dict[str, Any]] = None,
             usb_filesystem: Optional[str] = None, lang: str = "eng") -> Dict[str, Any]:
    """Verdict, score (0-100) and range, evidence, effective HDR/audio, issues and hints for one file on one player."""
    player = player or get_player(profile)
    issues: List[Dict[str, str]] = []
    hints: List[str] = []
    used: List[Tuple[str, str]] = []          # (confidence, rule id) of every rule that shaped the result
    video = record.get("video") or {}
    container = record.get("container") or {}
    container_format = container.get("format")
    degraded = False

    if (record.get("source") or {}).get("probe_coverage") == "failed" or not video.get("codec"):
        issues.append(_issue("no_probe", "risk", "the file could not be probed, so nothing is known about it", "n/a"))

    source = record.get("source") or {}
    if source.get("partial"):
        issues.append(_issue("partial_probe", "info", "facts come from a partial download: " + "; ".join(source.get("caveats") or []), "n/a"))

    # video codec and container
    if video.get("codec"):
        crule = player["video_codecs"].get(video["codec"])
        codec_factor = _status_factor(crule, "video codec", video["codec"], "video_codecs", issues)
        used.append(((crule or _NO_RULE)["conf"], f"video_codecs.{video['codec']}"))
    else:
        codec_factor = 0.6
        used.append(("unknown", "video_codecs"))
    if container_format:
        krule = player["containers"].get(container_format)
        cont_factor = _status_factor(krule, "container", container_format, "containers", issues)
        used.append(((krule or _NO_RULE)["conf"], f"containers.{container_format}"))
    else:
        cont_factor = 0.6
        used.append(("unknown", "containers"))

    # guard limits (resolution, frame rate, HEVC level): risk only, never a veto; a limit is evidence only when it is exceeded
    limits = {**DEFAULT_LIMITS, **(player.get("limits") or {})}

    def limit_hit(key: str) -> Dict[str, Any]:
        used.append((limits[key]["conf"], f"limits.{key}"))
        return limits[key]

    def is_num(v: Any) -> bool:
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    width, height, fps, level = video.get("width"), video.get("height"), video.get("fps"), video.get("level")
    if is_num(width) and is_num(height):
        over_w = width > limits["max_width"]["value"]
        over_h = height > limits["max_height"]["value"]
        if over_w or over_h:
            key = "max_width" if over_w else "max_height"
            lim = limit_hit(key)
            issues.append(_issue("limit_resolution", "risk",
                                 f"the picture size {width}x{height} is above this player's limit "
                                 f"({limits['max_width']['value']}x{limits['max_height']['value']}): {lim['note']}",
                                 lim["conf"], f"limits.{key}"))
    if is_num(fps) and fps > limits["max_fps"]["value"] + 0.5:
        lim = limit_hit("max_fps")
        issues.append(_issue("limit_fps", "risk", f"{fps:g} fps is above this player's limit of {lim['value']:g} fps: {lim['note']}",
                             lim["conf"], "limits.max_fps"))
    if video.get("codec") == "hevc" and is_num(level) and level > limits["max_hevc_level"]["value"]:
        lim = limit_hit("max_hevc_level")
        issues.append(_issue("limit_hevc_level", "risk",
                             f"HEVC level {level / 30:.1f} is above this player's limit of level {lim['value'] / 30:.1f}: {lim['note']}",
                             lim["conf"], "limits.max_hevc_level"))

    # filesystem
    cap = player["filesystem"].get("fat32_max_bytes")
    size = container.get("size_bytes") or 0
    if cap and size > cap:
        if usb_filesystem == "fat32":
            issues.append(_issue("fat32_limit", "veto", "the file is over 4 GB and the USB drive is FAT32 (FAT32 cannot hold such a file)", "official", "filesystem"))
        elif usb_filesystem is None:
            issues.append(_issue("fat32_limit", "info", "the file is over 4 GB: the USB drive must be exFAT or NTFS (FAT32 cannot hold it); set the USB file system choice (under Playback conditions in Compare) to say which it is", "official", "filesystem"))

    # Dolby Vision state that could not be read
    if video.get("codec") == "hevc" and ((record.get("hdr") or {}).get("dolby_vision") or {}).get("status") == "unknown":
        issues.append(_issue("dv_unverified", "risk", "the Dolby Vision state could not be read; the file is treated as plain HDR10 or SDR", "unknown", "hdr.dolby_vision"))

    # HDR path
    key = hdr_key(record)
    matched, hrule = lookup_rule(player["hdr_map"], key, container_format)
    if hrule is None:
        raise ProfileError(f"{profile['id']}/{player['id']}: no hdr_map rule for {key!r}")
    hybrid = False
    formats = (record.get("hdr") or {}).get("formats") or []
    if key in _HYBRID_KEYS and hrule["out"] != "dolby_vision" and "hdr10plus" in formats:
        m2, plus = lookup_rule(player["hdr_map"], "hdr10plus", container_format)
        if plus is not None and plus["out"] != "wrong_colours" and float(plus["qoe"]) > float(hrule["qoe"]):
            matched, hrule, hybrid = m2, plus, True          # the player falls back: use the best fallback the file carries
    out, qoe = hrule["out"], float(hrule["qoe"])
    note = hrule["note"]
    used.append((hrule["conf"], f"hdr_map.{matched}"))
    rid = f"hdr_map.{matched}"
    display_has_dv = "dolby_vision" in (((profile.get("display") or {}).get("hdr")) or [])
    label = _OUT_LABEL[out]
    explained = False                                         # an issue already carries the rule's note
    if hrule["risk"] == "wont_open":
        label = "nothing: the file does not open"
    elif key in _DV_KEYS and out not in ("dolby_vision", "wrong_colours"):
        if hybrid:
            label = f"{_OUT_LABEL[out]} (Dolby Vision layer not used)"
        elif out == "hdr10":
            label = "HDR10 (Dolby Vision layer ignored)" if display_has_dv else "HDR10 (no Dolby Vision on this display)"
        if display_has_dv:
            degraded = True
            issues.append(_issue("hdr_downgrade", "warn", f"Dolby Vision is not used on this player: {label}. {note}".strip(), hrule["conf"], rid))
        else:
            issues.append(_issue("hdr_display_limit", "info", f"this display has no Dolby Vision; the file is shown as {label}, "
                                                               f"the best this display can do. {note}".strip(), hrule["conf"], rid))
        explained = True
    elif out == "tonemapped_sdr":
        issues.append(_issue("hdr_tonemapped", "info", f"{_SOURCE_LABEL.get(key, key)} is shown tone-mapped to SDR on this player. {note}".strip(), hrule["conf"], rid))
        explained = True
    if out == "wrong_colours":
        degraded = True
        issues.append(_issue("wrong_colours", "warn", f"wrong colours are expected: {note}".strip(), hrule["conf"], rid))
        explained = True
    if hrule["risk"] == "wont_open":
        issues.append(_issue("hdr_wont_open", "veto" if hrule["conf"] in VETO_CONFIDENCE else "risk", note or "this player does not open the file",
                             hrule["conf"], rid))
        explained = True
    if hrule["risk"] == "hang":
        issues.append(_issue("hang_risk", "risk", "playback may hang", hrule["conf"], rid))
    if not explained and hrule["conf"] in UNCERTAIN_CONFIDENCE:
        issues.append(_issue("hdr_uncertain", "info", f"the picture path rests on {hrule['conf']} evidence only: {note}".strip(), hrule["conf"], rid))
    if key in ("dv_p7_mel", "dv_p7_fel") and out != "dolby_vision":
        hints.append("dovi_tool mode 2 converts Dolby Vision profile 7 to profile 8.1 (the enhancement layer is dropped); a profile 8.1 or HDR10 release plays more predictably")
    if key == "dv_p5" and out != "dolby_vision":
        hints.append("profile 5 has no lossless conversion (different colour space); prefer an HDR10 or profile 8.1 release of the same film")
    peak = (profile.get("display") or {}).get("peak_nits") or [0, 0]
    cll = (record.get("hdr") or {}).get("max_cll")
    cll = cll if isinstance(cll, (int, float)) and not isinstance(cll, bool) else None        # a hand-edited value must not crash the evaluator
    if cll and peak[1] and cll > peak[1] * 1.5 and out not in ("sdr", "tonemapped_sdr", "wrong_colours"):
        issues.append(_issue("tone_mapping", "info", f"highlights up to {cll:.0f} nits will be tone-mapped on a display peaking near {peak[1]} nits", "reviewed", "display.peak_nits"))

    # audio path
    tracks = record.get("audio") or []
    effective_audio: Optional[str] = None
    audio_language: Optional[str] = None
    if not tracks:
        audio_score = 0.0
        degraded = True
        issues.append(_issue("no_audio_tracks", "warn", "the file has no audio track", "n/a"))
    else:
        srule = (player.get("behaviour") or {}).get("audio_track_selection")
        pick = _pick_audio(tracks, player["audio"], container_format, lang, srule["value"] if srule else "best")
        choice = pick.get("default_choice")                     # None unless an explicit "default" rule decided the track
        silent_default = bool(choice and choice["alternative"])
        if choice:
            used.append((srule["conf"], _SELECTION_RULE))       # an absent or "best" rule is never evidence
        if silent_default:                                      # the default track is silent; another track can be chosen
            used.append((pick["rule"]["conf"], pick["rule_id"]))
            alt = choice["alternative"]
            track, arule, state, rule_id = alt["track"], alt["rule"], "decodable", alt["rule_id"]
        else:
            track, arule, state, rule_id = pick["track"], pick["rule"], pick["state"], pick["rule_id"]
        used.append((arule["conf"], rule_id))
        audio_language = normalise_language(track.get("lang")) or None
        if pick["language"] == "absent":
            degraded = True
            issues.append(_issue("audio_language_mismatch", "warn", f"no audio track is labelled {normalise_language(lang)}; the best track in another language "
                                                                  f"({audio_language or 'unlabelled'}) is used", "n/a", "audio"))
        elif pick["language"] == "undecodable":
            degraded = True
            if silent_default:        # the wanted-language tracks may be only unverified, not known silent: do not overstate
                text = (f"the audio in the wanted language ({normalise_language(lang)}) is not confirmed to play; "
                        f"a track in another language ({audio_language or 'unlabelled'}) is used")
            else:
                text = (f"this player cannot decode the {normalise_language(lang)} audio; "
                        f"a track in another language ({audio_language or 'unlabelled'}) is used")
            issues.append(_issue("audio_language_mismatch", "warn", text, arule["conf"], rule_id))
        if state == "decodable":
            mode = arule["mode"]
            audio_score = 55.0 if mode == "core_only" else 60.0 + (20.0 if (track.get("channels") or 0) >= 6 else 0.0) + (20.0 if (track.get("lossless") and mode in ("decode", "decode_objects")) else 0.0)
            effective_audio = _audio_label(track, mode)
            if track.get("object_audio") == "atmos":
                if mode == "decode_objects":
                    effective_audio += " (Atmos objects)"
                    audio_score += ATMOS_OBJECTS_BONUS
                else:
                    effective_audio += " (Atmos bed only)"
            audio_score = min(100.0, audio_score)
            if mode == "core_only":
                degraded = True
                effective_audio += " (core only)"
            if silent_default:                                  # replaces only the silent-audio veto/risk of this file
                default_label = _audio_label(choice["default_track"]["track"], "decode")
                degraded = True
                audio_score = DEFAULT_SILENT_AUDIO_SCORE
                issues.append(_issue("default_audio_silent", "warn",
                                     f"this player starts with the default audio track ({default_label}), which it cannot decode, so "
                                     f"playback starts silent; {effective_audio} ({audio_language or 'unlabelled'}) plays after switching",
                                     max(srule["conf"], pick["rule"]["conf"], key=CONFIDENCE.index), _SELECTION_RULE))   # the weaker of the two
                hints.append(f"switch the audio track to {effective_audio}")
                effective_audio = f"silent by default; {effective_audio} after switching"
            elif any(c["track"] is not track and c["track"].get("lossless") and c["rule"]["mode"] not in ("decode", "decode_objects") for c in pick["all"]):
                issues.append(_issue("lossless_not_used", "info", "a lossless track is present but this player cannot use it; another track is used", arule["conf"], pick["rule_id"]))
        elif state == "unverified":
            audio_score = 40.0
            effective_audio = f"{_audio_label(track, 'decode')} (unverified)"
            issues.append(_issue("audio_unverified", "risk", f"whether this player decodes {audio_key(track)} is unverified; it may be silent", arule["conf"], pick["rule_id"]))
        else:
            audio_score = 20.0
            all_official = all(c["rule"]["conf"] in VETO_CONFIDENCE for c in pick["all"])
            names = ", ".join(sorted({audio_key(t) for t in tracks}))
            if all_official:
                weakest = max((c["rule"]["conf"] for c in pick["all"]), key=CONFIDENCE.index)      # an owner rule is reported as owner, not official
                issues.append(_issue("no_decodable_audio", "veto", f"this player cannot decode any audio track in the file ({names}); it would play silent", weakest, "audio"))
            else:
                issues.append(_issue("no_decodable_audio", "risk", f"this player probably cannot decode the audio ({names})", "reviewed", "audio"))

    # subtitles: unusable ones never lower the score or the verdict, they are only reported
    subs = record.get("subtitles") or []
    sub_score, sub_choice = 100.0, None
    if subs:
        sp = _pick_subtitle(subs, player["subtitles"], lang)
        if sp["usable"]:
            sub_choice = sp["track"].get("format")
            if sp["rule"]["mode"] == "supported":
                used.append((sp["rule"]["conf"], sp["rule_id"]))
            else:                                       # not tested: said, but it never lowers the score or widens its range
                issues.append(_issue("subtitles_unverified", "info", f"whether the embedded subtitles ({', '.join(sp['formats'])}) show on this "
                                                                     "player is not tested", sp["rule"]["conf"], sp["rule_id"]))
        else:
            issues.append(_issue("no_usable_subtitles", "warn" if sp["in_language"] else "info",
                                 f"the embedded subtitles ({', '.join(sp['formats'])}) will not show on this player", sp["rule"]["conf"], sp["rule_id"]))
            if "hdmv_pgs_subtitle" in sp["formats"]:
                hints.append("PGS (picture) subtitles: convert them to SRT (for example with Subtitle Edit's OCR) or use a player that shows PGS")
    max_tracks = (player.get("limits") or {}).get("max_subtitle_tracks")
    if max_tracks and len(subs) > max_tracks["value"]:
        issues.append(_issue("many_subtitle_tracks", "info",
                             f"the file has {len(subs)} subtitle tracks; more than {max_tracks['value']} may make this player slow to open it "
                             f"or hide some tracks: {max_tracks['note']}", max_tracks["conf"], "limits.max_subtitle_tracks"))

    # score, evidence and verdict
    w = player["weights"]
    parts = {"video": qoe * codec_factor, "audio": audio_score, "subtitles": sub_score, "container": 100.0 * cont_factor}
    total_w = sum(w.values()) or 1.0
    score = round(sum(w[k] * parts[k] for k in parts) / total_w, 1)
    weakest_conf, weakest_rule = max(used, key=lambda u: CONFIDENCE.index(u[0]))
    severities = {i["severity"] for i in issues}
    if "veto" in severities:
        verdict = "WONT_PLAY"
    elif "risk" in severities:
        verdict = "RISKY"
    elif degraded:
        verdict = "PLAYS_DEGRADED"
    else:
        verdict = "PLAYS_WELL"
    if verdict == "WONT_PLAY":                  # a block is as certain as the rule that blocks (the strongest veto), not the weakest rule in play
        vetoes = [i["confidence"] for i in issues if i["severity"] == "veto" and i.get("confidence") in CONFIDENCE]
        if vetoes:
            weakest_conf = min(vetoes, key=CONFIDENCE.index)
    uncertain = weakest_conf in UNCERTAIN_CONFIDENCE
    if uncertain:
        issues.append(_issue("unverified_path", "info", f"the least certain rule used is {weakest_rule} ({weakest_conf}), so the score is a range", weakest_conf, weakest_rule))
    rng = [max(0.0, round(score - _RANGE_PAD, 1)), min(100.0, round(score + _RANGE_PAD, 1))] if uncertain else [score, score]
    return {"device": profile["id"], "player": player["id"], "verdict": verdict, "score": score, "score_range": rng,
            "evidence": weakest_conf, "effective_hdr": label, "effective_hdr_class": _OUT_CLASS[out], "effective_audio": effective_audio,
            "audio_language": audio_language, "subtitle_choice": sub_choice, "issues": issues, "hints": hints}
