"""Translate observed outcomes into validated compact device-profile rules."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from videosuite import device_profile as dp


QOE_ALLOWLIST: Tuple[str, ...] = (
    "QOE_EXCELLENT", "QOE_VERY_GOOD", "QOE_GOOD", "QOE_DECENT", "QOE_FALLBACK",
    "QOE_PLAIN", "QOE_LIMITED", "QOE_TONEMAPPED_HDR", "QOE_TONEMAPPED_DV", "QOE_BROKEN",
)


def outcome_to_rule(section: str, key: str, current: Optional[Dict[str, Any]], value: Any,
                    *, conf: str, note: str, src: str) -> List[Any]:
    """Return a compact rule; null observations cannot become rules.

    Source membership and permission to promote evidence belong to the caller.
    Here the profile validator checks the rule's value, key and evidence shape.
    ``KEEP`` requires a current quality value and never invents one.

    ``hdr_map`` confirmation (controller ruling B2): when the observed ``out`` equals the current rule's ``out``, the
    current ``qoe`` AND ``risk`` are kept unchanged (a confirmation changes only confidence, note and source); the
    outcome's named quality and its risk are used only when the observed ``out`` differs from the current one.
    One exception (owner decision, 2026-12-23): Dolby Vision profile 8.1 that was marked down only because nobody had
    seen it work in that container gets full marks once the owner has seen it on the TV.
    """
    if value is None:
        raise ValueError("a null outcome is stored only; it cannot become a rule")
    if section == "hdr_map":
        if not isinstance(value, dict) or set(value) != {"out", "risk", "qoe"}:
            raise ValueError("hdr_map outcome must contain exactly out, risk and qoe")
        quality, risk = value["qoe"], value["risk"]
        if quality == "KEEP":
            if not isinstance(current, dict) or "qoe" not in current:
                raise ValueError("qoe KEEP requires a current rule's qoe")
            quality = dp.QOE_EXCELLENT if current.get("risk") == "wont_open" else current["qoe"]     # it opened after all
        elif isinstance(quality, str) and quality in QOE_ALLOWLIST:
            quality = getattr(dp, quality)
        else:
            raise ValueError("qoe must be KEEP or a name in QOE_ALLOWLIST")
        if isinstance(current, dict) and current.get("out") == value["out"] and "qoe" in current and current.get("risk", "wont_open") != "wont_open":
            quality, risk = current["qoe"], current["risk"]          # a confirmation never changes the numbers ...
        if (key.split("@")[0] == "dv_p8_1" and value["out"] == "dolby_vision" and value["qoe"] == "KEEP" and risk == "none"):
            quality = dp.QOE_EXCELLENT                               # ... except a doubt that the owner's TV has settled
        compact = [value["out"], risk, quality, conf, note, src]
    else:
        compact = [value, conf, note, src]
    # The signature has no sources map: a supplied source id is checked for shape,
    # while its actual provenance is checked by the consumer when applying it.
    sources = {src: src} if isinstance(src, str) and src else {}
    _, errors = dp.expand_rule("calibration outcome", section, key, compact, sources)
    if errors:
        raise ValueError("; ".join(errors))
    return compact
