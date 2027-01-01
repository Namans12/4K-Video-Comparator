"""Test helper: build media records without ffprobe."""

from videosuite.record import FACTS_VERSION, new_record


def make_record(name="Film.2160p.mkv", codec="hevc", container="matroska", width=3840, height=2160, size_bytes=30_000_000_000,
                duration_s=7200.0, dv=None, formats=None, audio=None, subtitles=None, claims=None, max_cll=None):
    """Build a valid record.

    dv: None or a dict such as ``dict(profile=7, sub_profile='7 FEL', el_type='FEL', base_layer='hdr10')``; the status
        is ``ok`` unless the dict says otherwise.
    audio: list of ``(codec, channels, profile, lossless, object_audio)`` or the same plus a sixth item, the language
        (default ``eng``).
    subtitles: list of formats, or ``(format, language)`` tuples (default language ``eng``).
    """
    rec = new_record(name, size_bytes=size_bytes, mtime_ns=1)
    rec["facts_version"] = FACTS_VERSION
    rec["container"].update({"format": container, "duration_s": duration_s})
    rec["video"].update({"codec": codec, "width": width, "height": height, "fps": 23.976, "bit_depth": 10})
    block = {"status": "no_dv", "profile": None, "sub_profile": None, "base_layer": None, "el_present": None, "el_type": "unknown"}
    fmts = list(formats if formats is not None else ["hdr10"])
    if dv:
        block.update({"status": "ok", **dv})
        if "dolby_vision" not in fmts:
            fmts.insert(0, "dolby_vision")
    rec["hdr"]["dolby_vision"] = block
    rec["hdr"]["formats"] = fmts
    rec["hdr"]["max_cll"] = max_cll
    for i, spec in enumerate(audio if audio is not None else [("eac3", 6, "", False, "none")], 1):
        c, ch, prof, lossless, obj = spec[:5]
        rec["audio"].append({"index": i, "lang": spec[5] if len(spec) > 5 else "eng", "codec": c, "profile": prof, "channels": ch,
                             "bitrate_kbps": None, "lossless": lossless, "object_audio": obj, "default": i == 1, "measured": {}})
    for i, spec in enumerate(subtitles or [], 10):
        fmt, lang = (spec, "eng") if isinstance(spec, str) else spec
        rec["subtitles"].append({"index": i, "lang": lang, "format": fmt, "forced": False, "default": False})
    if claims:
        rec["claims"].update(claims)
    return rec
