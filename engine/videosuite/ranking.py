"""Device-neutral quality ranking from Comparizer pair reports (win/tie is not enough: the margin matters)."""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

# The one definition of the picture result (basis and leader) shared with the engine and its reports.
from html_report_generator import (CLOSE_SCORE_GAP, KNOWN_BASES, NO_LEAD_BASES, PICTURE_BALANCED, PICTURE_SAME,
                                   PICTURE_UNCERTAIN, checks_won_text, lean_score_note, picture_view)

_TIE_CLASSES = ("equivalence", "tie")
_KNOWN_CLASSES = ("hard_win", "soft_preference", "equivalence", "tie")
_MODE_PRIORITY = {"accurate": 2, "fast": 1}
SOFT_BASE, SOFT_SPAN, SOFT_FULL_GAP = 0.05, 0.09, 20.0      # soft preference: 0.05 .. 0.14 away from 0.5
HARD_FLOOR = 0.15                                           # a hard win always moves at least this far
# Decision stages where the engine found no measured picture difference and a preference (container, bit depth, bitrate,
# the HDR format order, hybrid mux, audio) picked a file, or nothing did. Such a pair is a picture tie for the ranking.
TIE_BREAK_STAGES = ("tie_break", "audio_tie_break")
_EVEN_STAGES = TIE_BREAK_STAGES + ("equivalence_override",)
# The scale of ``quality_score`` (a ranking share) and ``preference_share``, for the screens that label them.
SHARE_SCALE = {
    "even": 50.0,
    "picture_tie_points": 0.0,
    "soft_preference_points": [round(100 * SOFT_BASE, 6), round(100 * (SOFT_BASE + SOFT_SPAN), 6)],
    "hard_win_points": [round(100 * HARD_FLOOR, 6), 50.0],
    "relative_to_this_set": True,
    "quality_score": ("Ranking share from 0 to 100: the average result of this file's comparisons in this set. 50 means every "
                      "comparison was even. A pair whose measured pictures show no overall lead (they measure the same, each file "
                      "measured better on some axes, or the frames could not be matched well enough) counts as even, whichever "
                      "file a preference picked. A measured preference moves a pair 5 to 14 points and a clear win or a format "
                      "rule 15 to 50 points. It is not a picture grade and cannot be compared between runs or between sets of files."),
    "preference_share": ("Among this file's comparisons whose measured pictures show no overall lead: 100 means a preference (for "
                         "example MKV over MP4) picked this file every time, 50 means no preference either way, 0 means the other "
                         "file every time. Empty when there is no such comparison."),
}

# How a row got its place (``order_basis``), in the words the screens show.
ORDER_MEASURED = "measured"
ORDER_RULE = "rule"
ORDER_SAME_PICTURE = "same picture: smaller file first"
ORDER_NO_CLEAR_PICK = "no clear pick: listed smaller first"

PairKey = Tuple[str, str]
Pairs = Dict[PairKey, Dict[str, Any]]


def _language(value: Any) -> str:
    from .playback import normalise_language
    return normalise_language(value)


def _num(v: Any) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


SHORTER_SECONDS = 60.0      # a file is "clearly shorter" from one minute on ...
SHORTER_SHARE = 0.05        # ... or from 5 % of the longer one (short clips)
LONGER_RULE = "LENGTH: LONGER > SHORTER"


def shorter_side(comparison: Dict[str, Any]) -> Optional[Tuple[str, float]]:
    """``("video1" or "video2", seconds missing)`` when one picture is clearly shorter than the other, else None.

    Two files with (nearly) the same number of frames are one length: the same film at 24 and 25 frames a second.
    """
    facts = comparison.get("picture_facts")
    facts = facts if isinstance(facts, dict) else {}
    seconds, frames = (facts.get(k) if isinstance(facts.get(k), list) and len(facts[k]) == 2 else [None, None] for k in ("seconds", "frames"))
    seconds, frames = [_num(v) for v in seconds], [_num(v) for v in frames]
    if None in seconds or min(seconds) <= 0:
        return None
    if None not in frames and max(frames) > 0 and abs(frames[0] - frames[1]) <= 0.005 * max(frames):
        return None
    gap = abs(seconds[0] - seconds[1])
    if gap < min(SHORTER_SECONDS, SHORTER_SHARE * max(seconds)):
        return None
    return ("video1" if seconds[0] < seconds[1] else "video2", round(gap, 1))


def pair_from_report(report: Dict[str, Any], mode: Optional[str] = None, lang: Optional[str] = None) -> Dict[str, Any]:
    """Normalise one Comparizer report the way the engine's GUI does (``_normalize_roundrobin_classification``).

    A non-tie winner is a ``hard_win`` when the decision came from the hard rules and a ``soft_preference`` otherwise
    (tie-break, a tie/equivalence/unknown class, or a margin decided by weighting); a tie winner is ``equivalence`` only
    when the report says so. ``mode`` ('fast', 'accurate' or None) is the caller's knowledge of how the report was made.
    ``lang``: a stored sound preference that was made in another language than the wanted one is not used.
    """
    c = (report or {}).get("comparison")
    c = c if isinstance(c, dict) else {}
    winner = c.get("winner") if c.get("winner") in ("video1", "video2", "tie") else "tie"
    s1, s2 = _num(c.get("video1_score")), _num(c.get("video2_score"))
    cls, stage = str(c.get("classification") or ""), str(c.get("decision_stage") or "")
    measured = s1 is not None and s2 is not None
    warning = None
    if winner != "tie" and not measured:
        winner, warning = "tie", "report has a winner but no usable scores; treated as a tie"
    # The picture result from the engine's own fields (never the confidence number), one definition with the reports.
    view = picture_view(c)
    equivalent = cls == "equivalence" or stage == "equivalence_override" or c.get("is_equivalent") is True
    # Without a stored basis, stored counts (or axis rows) or an equivalence, nothing says what the pictures measured.
    basis = view["basis"] if view["counts_known"] or c.get("confidence_basis") in KNOWN_BASES or equivalent else None
    # Even (0.5 whichever file a preference picked): a tie, an equivalence, a tie-break stage, or no overall picture lead
    # outside the format rules. The same picture only when every compared axis tied (picture_same, or stored zero-win counts).
    picture_even = measured and (winner == "tie" or cls == "equivalence" or stage in _EVEN_STAGES
                                 or (basis in NO_LEAD_BASES and stage != "hard_rules"))
    picture_tie = picture_even and basis == PICTURE_SAME
    preference = winner if picture_even and winner != "tie" else None
    preference_rule = None
    if preference:
        preference_rule = str(c.get("hard_rule_applied") or "").strip() or ("AUDIO_QUALITY" if stage == "audio_tie_break" else None)
    if preference and stage == "audio_tie_break" and lang:
        spoken = {_language((((report or {}).get(f"video{n}") or {}).get("enhanced") or {}).get("audio_language")) for n in (1, 2)}
        if any(s and s != _language(lang) for s in spoken):
            preference = preference_rule = None
    shorter = shorter_side(c)
    if shorter and picture_even:                       # of two equal pictures the complete film comes first, never the smaller part
        preference, preference_rule = ("video2" if shorter[0] == "video1" else "video1"), LONGER_RULE
    if winner == "tie":
        cls = "equivalence" if cls == "equivalence" else "tie"
    elif cls and cls not in _KNOWN_CLASSES:
        cls = "soft_preference"                        # a class string we do not know is never trusted as a hard win
    elif stage == "hard_rules":
        cls = "hard_win"
    elif stage == "tie_break" or cls in ("", "tie", "equivalence"):
        cls = "soft_preference"
    rule = hard_rule_family(c) if (stage == "hard_rules" and cls == "hard_win") else None
    m1, m2 = s1, s2
    if rule == "DV_QUALITY":                           # its video*_score is DV-implementation quality, not the picture
        m1, m2 = _num(c.get("axis_avg_score_v1")), _num(c.get("axis_avg_score_v2"))
    return {"classification": cls, "winner": winner, "score1": s1, "score2": s2, "warning": warning,
            "mode": mode if mode in _MODE_PRIORITY else None, "decision_stage": stage,
            "rule": rule, "measured1": m1, "measured2": m2,
            "picture_tie": picture_tie, "picture_even": picture_even, "preference": preference, "preference_rule": preference_rule,
            "shorter": shorter, "partly_matched": bool(c.get("match_warning")), "picture_basis": basis, "picture_leader": view["leader"] if basis else None,
            "picture_counts": (view["counts"]["v1"], view["counts"]["v2"], view["counts"]["ties"]) if view["counts_known"] else None,
            "rule_text": (str(c.get("hard_rule_applied") or "").strip() or rule) if stage == "hard_rules" and cls == "hard_win" else None}


_LEAN_OF_BASIS = {PICTURE_SAME: "same", PICTURE_BALANCED: "even", PICTURE_UNCERTAIN: "uncertain"}


def _picture_word(pair: Dict[str, Any]) -> Optional[str]:
    """'same', 'even' or 'uncertain' for a pair whose measured pictures show no overall lead, else None."""
    return _LEAN_OF_BASIS.get(pair.get("picture_basis"))


def _rule_entry(pair: Dict[str, Any], a: str, b: str) -> Optional[Dict[str, Any]]:
    """For a pair decided by a format hard rule: ``{"winner", "loser", "rule", "picture_lean", "score_gap", "picture_checks",
    "picture_scores"}`` (ids), else None.

    ``picture_lean`` repeats the result's own picture leader (the same answer its report gives): the id of the file the
    measured pictures favoured, ``"same"`` (every compared axis tied), ``"even"`` (each file measured better on some
    axes, no overall lead), ``"uncertain"`` (the frames could not be matched well enough) or None (not recorded).
    ``score_gap`` is how far apart the two measured picture scores are (None when one is missing); it is a separate
    fact, never the lean. ``picture_checks`` (``{"winner", "loser", "even"}``: picture checks, that is axes, won by the
    rule's winner, by its loser, and even) is the basis of the lean; ``picture_scores`` (``{"winner", "loser"}``, rounded
    to 4 places) are the two measured picture scores. Both are None when not recorded. A tie-break, an audio pick or a
    measured win is never a rule decision.
    """
    if pair.get("decision_stage") != "hard_rules" or pair.get("classification") != "hard_win" or pair.get("winner") not in ("video1", "video2"):
        return None
    m1 = pair["measured1"] if "measured1" in pair else pair.get("score1")
    m2 = pair["measured2"] if "measured2" in pair else pair.get("score2")
    leader = pair.get("picture_leader")
    lean: Optional[str] = a if leader == "video1" else b if leader == "video2" else _picture_word(pair)
    gap = round(abs(m1 - m2), 4) if m1 is not None and m2 is not None else None
    w, l = (a, b) if pair["winner"] == "video1" else (b, a)
    first = pair["winner"] == "video1"
    counts = pair.get("picture_counts")
    checks = ({"winner": counts[0] if first else counts[1], "loser": counts[1] if first else counts[0], "even": counts[2]}
              if counts else None)
    scores = ({"winner": round(m1 if first else m2, 4), "loser": round(m2 if first else m1, 4)}
              if m1 is not None and m2 is not None else None)
    return {"winner": w, "loser": l, "rule": pair.get("rule_text") or pair.get("rule") or "", "picture_lean": lean,
            "score_gap": gap, "picture_checks": checks, "picture_scores": scores}


_RULE_WORDS = {"DOLBY_VISION": "Dolby Vision", "HDR10_PLUS": "HDR10+", "HDR10PLUS": "HDR10+"}


def rule_words(rule: str) -> str:
    """'DYNAMIC_RANGE: DOLBY_VISION > SDR' -> 'Dolby Vision over SDR rule' (plain words for the screens and the text output)."""
    head, _, body = str(rule or "").partition(":")
    parts = [x.strip() for x in body.split(">")] if ">" in body else []
    if len(parts) == 2 and all(parts):
        pretty = [_RULE_WORDS.get(x.upper(), x.replace("_", " ")) for x in parts]
        return f"{pretty[0]} over {pretty[1]} rule"
    name = (head or "format").strip().replace("_", " ").lower()
    return f"{name} rule"


_LEAN_WORDS = {"same": "the pictures measure the same", "even": "the measured pictures showed no overall lead",
               "uncertain": "the frames could not be matched well enough to call a picture difference",
               None: "the measured picture result was not recorded"}


def rule_sentence(winner: str, loser: str, rule: str, lean: Optional[str], score_gap: Optional[float] = None,
                  checks: Optional[Dict[str, int]] = None, scores: Optional[Dict[str, float]] = None) -> str:
    """One plain sentence: who ranks above whom by which rule, and what the measured pictures said (labels in, text out).

    ``lean`` is a file label, ``"same"``, ``"even"``, ``"uncertain"`` or None (not recorded). A lean to a file names its
    basis, the picture checks won (``checks``: ``{"winner", "loser", "even"}``); when the measured picture scores
    (``scores``: ``{"winner", "loser"}``) are within DEMOTED_TIE_GAP or favour the file that won fewer checks, a separate
    clause says so. It never replaces the lean. Without ``scores`` only ``score_gap`` can say the scores are close.
    """
    head = f"{winner} ranks above {loser} by the {rule_words(rule)}"
    if lean in _LEAN_WORDS:
        text = f"{head}; {_LEAN_WORDS[lean]}"
        if score_gap is not None and score_gap < DEMOTED_TIE_GAP:          # as before FIX2, and as the Dashboard words it
            text += f"; the picture scores are within {DEMOTED_TIE_GAP:g} point of each other"
        return text
    other = loser if lean == winner else winner
    if checks:
        won = checks["winner"] if lean == winner else checks["loser"]
        lost = checks["loser"] if lean == winner else checks["winner"]
        basis = f" by picture checks won: {checks_won_text(lean, other, won, lost, checks['even'])}"
    else:
        basis = " (the picture check counts were not recorded)"
    text = (f"{head}; the measured pictures leaned to {winner} too{basis}" if lean == winner
            else f"{head}, although the measured pictures leaned to {lean}{basis}")
    if scores:
        sides = {"video1": scores["winner"], "video2": scores["loser"]}
        names = {"video1": winner, "video2": loser}
        note = lean_score_note("video1" if lean == winner else "video2", names, sides)
    elif score_gap is not None and score_gap < DEMOTED_TIE_GAP:
        note = f"the overall picture scores are within {DEMOTED_TIE_GAP:g} point of each other"
    else:
        note = ""
    return f"{text}; {note}" if note else text


def _is_tie(pair: Dict[str, Any]) -> bool:
    """The pair counts as even (0.5) in the ranking: a tie, an equivalence, or no overall picture lead a preference decided."""
    return (pair["winner"] == "tie" or pair["classification"] in _TIE_CLASSES or bool(pair.get("picture_tie"))
            or bool(pair.get("picture_even")))


def _is_even(pair: Dict[str, Any]) -> bool:
    """No overall picture lead (same, balanced or uncertain). A pair made without ``pair_from_report`` falls back to its tie fields."""
    if "picture_even" in pair:
        return bool(pair["picture_even"])
    return _is_picture_tie(pair)


def _is_picture_tie(pair: Dict[str, Any]) -> bool:
    """The pictures measured the same. A pair made without ``pair_from_report`` (no flag) falls back to its tie fields."""
    if "picture_tie" in pair:
        return bool(pair["picture_tie"])
    return pair["winner"] == "tie" or pair["classification"] in _TIE_CLASSES


def pair_outcome(pair: Dict[str, Any], scale: float = 10.0) -> float:
    """Outcome for the FIRST file of the pair, in [0, 1]: 0.5 is a tie.

    A pair with no overall picture lead is 0.5 whichever file a tie-break preference picked (the preference is kept apart,
    see ``rank_quality``).
    A soft preference moves 0.05 to 0.14 with the score gap; a hard win moves at least 0.15 and at most 0.5.
    """
    if _is_tie(pair):
        return 0.5
    gap = _winner_gap(pair)
    sign = 1.0 if pair["winner"] == "video1" else -1.0
    if pair["classification"] == "soft_preference":
        delta = SOFT_BASE + SOFT_SPAN * min(1.0, gap / SOFT_FULL_GAP)
    else:
        delta = max(HARD_FLOOR, 0.5 * min(1.0, gap / scale))
    return round(0.5 + sign * delta, 6)


def _gap(pair: Dict[str, Any]) -> float:
    return abs((pair.get("score1") or 0.0) - (pair.get("score2") or 0.0))


def _winner_gap(pair: Dict[str, Any]) -> float:
    """How many points the WINNER measured above the loser (0 when the measurement favours the loser or ties)."""
    s1, s2 = pair.get("score1") or 0.0, pair.get("score2") or 0.0
    signed = s1 - s2 if pair["winner"] == "video1" else s2 - s1
    return max(0.0, signed)


RULE_FAMILIES = ("SOURCE_CLASS", "DYNAMIC_RANGE", "DV_QUALITY", "BIT_DEPTH", "CODEC")


def hard_rule_family(comparison: Dict[str, Any]) -> Optional[str]:
    """The engine hard rule that decided a report (``DYNAMIC_RANGE`` ...), from ``hard_rule_applied``; None when unknown."""
    head = str((comparison or {}).get("hard_rule_applied") or "").split(":", 1)[0].strip().upper()
    if head in RULE_FAMILIES:
        return head
    reasons = (comparison or {}).get("decision_reasons")
    reasons = [str(r).upper() for r in reasons] if isinstance(reasons, list) else []
    for fam in ("DYNAMIC_RANGE", "SOURCE_CLASS", "BIT_DEPTH"):
        if fam in reasons:
            return fam
    return None


def merge_pairs(pairs: Union[Pairs, Iterable[Tuple[str, str, Dict[str, Any]]]]) -> Pairs:
    """One pair per UNORDERED pair of files.

    ``pairs`` is a ``{(a, b): pair}`` dict or an iterable of ``(a, b, pair)`` (several reports may exist for one pair,
    in either order). The winner is the report with the best mode (accurate, fast, unknown), then the newest ``mtime``
    field, then a fixed order, so the result never depends on input order. The kept pair keeps its own orientation.
    """
    items = [(a, b, p) for (a, b), p in pairs.items()] if isinstance(pairs, dict) else list(pairs)
    best: Dict[Tuple[str, str], Tuple[Tuple[Any, ...], PairKey, Dict[str, Any]]] = {}
    for a, b, pair in items:
        if a == b:
            continue
        rank = (_MODE_PRIORITY.get(pair.get("mode"), 0), _num(pair.get("mtime")) or 0.0, a < b)
        unordered = (a, b) if a < b else (b, a)
        if unordered not in best or rank > best[unordered][0]:
            best[unordered] = (rank, (a, b), pair)
    return {key: pair for _, key, pair in best.values()}


def rank_quality(ids: List[str], pairs: Pairs, sizes: Optional[Dict[str, int]] = None,
                 labels: Optional[Dict[str, str]] = None, scale: float = 10.0) -> List[Dict[str, Any]]:
    """Rank files by the mean outcome over their pairs (``quality_score`` is a ranking share, see ``SHARE_SCALE``).

    Sort key: files with no data last, higher share, more preferences won than lost among picture ties (for example MKV
    over MP4), larger signed score margin, smaller file, label, id. Preferences come before the margin: the margin adds
    score gaps measured in other pairs (other runs), which are not comparable grades.

    Each row also says which files measured the same picture as it (``same_picture_as``, ids sorted by label; every
    compared axis tied), how many such pairs it has (``picture_ties``), which other pairs were even without being the
    same picture (``even_with``: each file measured better on some axes, or the frames could not be matched well enough),
    the preferences that picked a file in any even pair (``preference_wins``, ``preference_losses``, ``preferences``)
    and ``preference_share`` (0 to 100, 50 = no preference; None without an even pair). A pair with missing scores counts
    as even but is never called the same picture. ``partly_matched`` (only when there are any) lists the files whose
    comparison with this one carries the engine's weak frame match warning; it changes nothing in the order.

    The file size never picks a winner by itself: rows that nothing but the size (or the name) separates share one
    ``rank`` (``shared_rank`` True), unless every pair between them measured the same picture. ``order_basis`` names how
    the row got its place next to its neighbour (the ``ORDER_*`` words; None for a file with no comparison).
    """
    sizes = sizes or {}
    labels = labels or {}
    outcomes: Dict[str, List[float]] = {i: [] for i in ids}
    margin: Dict[str, float] = {i: 0.0 for i in ids}
    same: Dict[str, List[str]] = {i: [] for i in ids}
    even: Dict[str, List[str]] = {i: [] for i in ids}
    prefs: Dict[str, List[Dict[str, Any]]] = {i: [] for i in ids}
    rule_w: Dict[str, List[Dict[str, Any]]] = {i: [] for i in ids}
    rule_l: Dict[str, List[Dict[str, Any]]] = {i: [] for i in ids}
    pref_points: Dict[str, List[float]] = {i: [] for i in ids}
    partly: Dict[str, List[str]] = {i: [] for i in ids}
    for (a, b), pair in merge_pairs(pairs).items():
        if a not in outcomes or b not in outcomes:
            continue
        o = pair_outcome(pair, scale)
        outcomes[a].append(o)
        outcomes[b].append(1.0 - o)
        signed = (o - 0.5) * 2 * _winner_gap(pair)
        margin[a] += signed
        margin[b] -= signed
        if pair.get("partly_matched"):
            partly[a].append(b)
            partly[b].append(a)
        ruled = _rule_entry(pair, a, b)
        if ruled:                                                  # a format rule decided: kept apart from measured wins
            entry = {k: ruled[k] for k in ("rule", "picture_lean", "score_gap", "picture_checks", "picture_scores")}
            rule_w[ruled["winner"]].append(dict(entry, other=ruled["loser"]))
            rule_l[ruled["loser"]].append(dict(entry, other=ruled["winner"]))
        if _is_even(pair):
            if _is_picture_tie(pair):
                same[a].append(b)
                same[b].append(a)
            else:
                even[a].append(b)
                even[b].append(a)
            picked = pair.get("preference")
            if picked in ("video1", "video2"):
                rule, stage = pair.get("preference_rule"), pair.get("decision_stage") or None
                word = "same" if _is_picture_tie(pair) else (_picture_word(pair) or "even")
                prefs[a].append({"other": b, "preferred": picked == "video1", "rule": rule, "stage": stage, "picture": word})
                prefs[b].append({"other": a, "preferred": picked == "video2", "rule": rule, "stage": stage, "picture": word})
                pref_points[a].append(1.0 if picked == "video1" else 0.0)
                pref_points[b].append(1.0 if picked == "video2" else 0.0)
            else:
                pref_points[a].append(0.5)
                pref_points[b].append(0.5)
    order = lambda x: (labels.get(x, x), x)                       # noqa: E731
    rows = []
    for i in ids:
        games = len(outcomes[i])
        won = sum(1 for p in prefs[i] if p["preferred"])
        rows.append({"id": i, "games": games, "margin": round(margin[i], 6),
                     "quality_score": round(100.0 * sum(outcomes[i]) / games, 4) if games else None,
                     "picture_ties": len(same[i]), "same_picture_as": sorted(same[i], key=order),
                     "even_with": sorted(even[i], key=order),
                     "preference_wins": won, "preference_losses": len(prefs[i]) - won,
                     "preference_share": round(100.0 * sum(pref_points[i]) / len(pref_points[i]), 4) if pref_points[i] else None,
                     "preferences": sorted(prefs[i], key=lambda p: order(p["other"])),
                     "rule_wins": sorted(rule_w[i], key=lambda p: order(p["other"])),
                     "rule_losses": sorted(rule_l[i], key=lambda p: order(p["other"]))})
        if partly[i]:
            rows[-1]["partly_matched"] = sorted(partly[i], key=order)
    rows.sort(key=lambda r: (r["quality_score"] is None, -(r["quality_score"] or 0.0),
                             -(r["preference_wins"] - r["preference_losses"]), -r["margin"],
                             sizes.get(r["id"], 0), labels.get(r["id"], r["id"]), r["id"]))
    _assign_places(rows, merge_pairs(pairs))
    return rows


def _place_key(row: Dict[str, Any]) -> Tuple[Any, ...]:
    """What may separate two files: the share, the preferences and the measured margin (never the size or the name)."""
    return (row["quality_score"], row["preference_wins"] - row["preference_losses"], row["margin"])


def _pair_between(pairs: Pairs, a: str, b: str) -> Optional[Dict[str, Any]]:
    return pairs.get((a, b)) or pairs.get((b, a))


def _assign_places(rows: List[Dict[str, Any]], pairs: Pairs) -> None:
    """Set ``rank``, ``shared_rank`` and ``order_basis`` on the sorted rows (see ``rank_quality``)."""
    start = 0
    while start < len(rows):
        end = start + 1
        if rows[start]["quality_score"] is not None:
            while end < len(rows) and _place_key(rows[end]) == _place_key(rows[start]):
                end += 1
        group = rows[start:end]
        between = [_pair_between(pairs, a["id"], b["id"]) for n, a in enumerate(group) for b in group[n + 1:]]
        same = all(p is not None and _is_picture_tie(p) for p in between)
        shared = len(group) > 1 and not same
        for n, r in enumerate(group):
            r["rank"] = start + 1 if shared else start + 1 + n
            r["shared_rank"] = shared
            r["order_basis"] = (ORDER_NO_CLEAR_PICK if shared else ORDER_SAME_PICTURE) if len(group) > 1 else None
        start = end
    for n, r in enumerate(rows):
        if r["order_basis"] is not None or r["quality_score"] is None:
            continue
        near = rows[n + 1] if n + 1 < len(rows) and rows[n + 1]["quality_score"] is not None else rows[n - 1] if n else None
        r["order_basis"] = _order_basis(r, near, pairs)


def _order_basis(row: Dict[str, Any], near: Optional[Dict[str, Any]], pairs: Pairs) -> str:
    """``rule`` when a format rule or a named preference (for example MKV over MP4) separates the row from its neighbour."""
    if near is None:
        return ORDER_MEASURED
    if _place_key(row)[0] == _place_key(near)[0]:
        return ORDER_RULE if _place_key(row)[1] != _place_key(near)[1] else ORDER_MEASURED
    pair = _pair_between(pairs, row["id"], near["id"])
    return ORDER_RULE if pair and _rule_entry(pair, row["id"], near["id"]) else ORDER_MEASURED


def no_clear_pick(rows: List[Dict[str, Any]], pairs: Union[Pairs, Iterable[Tuple[str, str, Dict[str, Any]]]],
                  place: str = "rank") -> Optional[Dict[str, Any]]:
    """``{"reason", "ids"}`` when the first place is shared, else None.

    ``reason`` is ``uncertain`` when a pair between the files could not be measured well enough (or was not measured),
    else ``balanced``. ``place`` is the key that holds the place (``device_rank`` for the rows of one device).
    """
    first = [r for r in rows if r.get("shared_rank") and r.get(place) == 1]
    if len(first) < 2:
        return None
    merged = merge_pairs(pairs)
    between = [_pair_between(merged, a["id"], b["id"]) for n, a in enumerate(first) for b in first[n + 1:]]
    unsure = any(p is None or p.get("picture_basis") == PICTURE_UNCERTAIN or p.get("score1") is None or p.get("score2") is None
                 for p in between)
    return {"reason": "uncertain" if unsure else "balanced", "ids": [r["id"] for r in first]}


FORMAT_RULES = ("DYNAMIC_RANGE", "DV_QUALITY")
DEMOTED_TIE_GAP = CLOSE_SCORE_GAP                   # 1.0: the closeness gap the reports use too
_SHOWN_ORDER = ("dolby_vision", "hdr10plus", "hdr10", "hlg", "sdr")           # best first; 'broken' and unknown classes are not in it


def demote_format_wins(pairs: Union[Pairs, Iterable[Tuple[str, str, Dict[str, Any]]]],
                       effective: Dict[str, Optional[str]]) -> Tuple[Pairs, List[Dict[str, Any]]]:
    """Per device: a format hard win whose advantage this player does not show (both files have a known, unbroken
    effective HDR class and the winner's class is not strictly above the loser's in dolby_vision > hdr10plus > hdr10 > hlg
    > sdr) becomes a soft preference decided by the measured scores, or a tie when they are within DEMOTED_TIE_GAP or missing.

    ``effective`` maps a file id to its ``effective_hdr_class`` on the player. DV_QUALITY is kept when both files are
    shown as Dolby Vision; 'broken' and unknown classes are never demoted. Returns (pairs, demoted) where demoted lists
    {"a", "b", "rule", "shown_as", "measured": [m1, m2], "winner": id or None} (ids; the CLI turns them into labels;
    ``shown_as`` is the winning file's class).
    """
    out: Pairs = {}
    demoted: List[Dict[str, Any]] = []
    for (a, b), pair in merge_pairs(pairs).items():
        ca, cb, rule = effective.get(a), effective.get(b), pair.get("rule")
        shown = ca in _SHOWN_ORDER and cb in _SHOWN_ORDER
        won, lost = (ca, cb) if pair.get("winner") == "video1" else (cb, ca)
        if not (pair.get("classification") == "hard_win" and rule in FORMAT_RULES and shown
                and (not _SHOWN_ORDER.index(won) < _SHOWN_ORDER.index(lost))
                and not (rule == "DV_QUALITY" and ca == cb == "dolby_vision")):
            out[(a, b)] = pair
            continue
        m1, m2 = pair.get("measured1"), pair.get("measured2")
        # Even on this player, but never called the same picture: the engine's decision did not say the pictures tied.
        new = dict(pair, demoted_from=rule, picture_tie=False, picture_even=False, preference=None, preference_rule=None)
        if m1 is None or m2 is None or abs(m1 - m2) < DEMOTED_TIE_GAP:
            new.update(winner="tie", classification="tie")
        else:
            new.update(winner="video1" if m1 > m2 else "video2", classification="soft_preference", score1=m1, score2=m2)
        out[(a, b)] = new
        demoted.append({"a": a, "b": b, "rule": rule, "shown_as": won, "measured": [m1, m2],
                        "winner": None if new["winner"] == "tie" else (a if new["winner"] == "video1" else b)})
    return out, demoted


def head_to_head_conflicts(rows: List[Dict[str, Any]], pairs: Union[Pairs, Iterable[Tuple[str, str, Dict[str, Any]]]]) -> List[Dict[str, str]]:
    """Pairs whose decided winner ranks BELOW the loser (quality scores are averages over all pairs of the set, R4)."""
    rank = {r["id"]: r["rank"] for r in rows}
    found = []
    for (a, b), pair in merge_pairs(pairs).items():
        if a not in rank or b not in rank:
            continue
        outcome = pair_outcome(pair)
        if outcome == 0.5:
            continue
        w, l = (a, b) if outcome > 0.5 else (b, a)
        if rank[w] > rank[l]:
            found.append({"winner": w, "ranked_above": l})
    found.sort(key=lambda c: (rank[c["ranked_above"]], rank[c["winner"]]))
    return found


def equivalence_classes(ids: List[str], pairs: Pairs) -> List[List[str]]:
    """Groups of files whose pictures measured the same as EVERY other member (greedy, deterministic: ids in sorted order).

    A pair a tie-break preference decided is in the group; a pair with missing scores is not (nothing was measured).

    A~B, B~C and A beating C gives [[A, B], [C]], never [A, B, C].
    """
    tied = set()
    for (a, b), pair in merge_pairs(pairs).items():
        if _is_picture_tie(pair):
            tied.add((a, b))
            tied.add((b, a))
    groups: List[List[str]] = []
    for i in sorted(set(ids)):
        for g in groups:
            if all((i, m) in tied for m in g):
                g.append(i)
                break
        else:
            groups.append([i])
    return sorted(sorted(g) for g in groups)
