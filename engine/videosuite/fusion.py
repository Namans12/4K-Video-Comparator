"""Per-device ranking = weighted quality + playback, with a broken-picture tier, vetoes and a plain-language 'why'."""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional

from .ranking import ORDER_NO_CLEAR_PICK, ORDER_SAME_PICTURE, rule_sentence

_VERDICT_RANK = {"PLAYS_WELL": 0, "PLAYS_DEGRADED": 1, "RISKY": 2}
_SEVERITY_RANK = {"veto": 0, "warn": 1, "risk": 2}
_REASONS = 3
BEST_PLAYER_MARGIN = 5.0
_SUBTITLE_CODES = ("no_usable_subtitles", "many_subtitle_tracks")      # subtitles never change score or verdict (spec 7.2): never a "why"
_SHARE_KEYS = ("picture_ties", "same_picture_as", "even_with", "preference_wins", "preference_losses", "preference_share",
               "preferences", "rule_wins", "rule_losses", "order_basis", "shared_rank", "partly_matched")
ORDER_PLAYBACK = "playback on this device"
_LEAN_WORDS = ("same", "even", "uncertain", None)


def _same_picture(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    return b["id"] in (a.get("same_picture_as") or []) or a["id"] in (b.get("same_picture_as") or [])


def _reasons(pb: Dict[str, Any], n: int = _REASONS) -> List[str]:
    """The top issue messages, most severe first (veto, warn, risk); each message once; subtitle issues are never listed."""
    issues = [i for i in pb.get("issues", []) if i.get("severity") in _SEVERITY_RANK and i.get("code") not in _SUBTITLE_CODES]
    out: List[str] = []
    for i in sorted(issues, key=lambda i: _SEVERITY_RANK[i["severity"]]):
        msg = str(i["message"]).rstrip(".")
        if msg not in out:
            out.append(msg)
    return out[:n]


def _tier(pb: Dict[str, Any]) -> int:
    """1 when the picture is broken (wrong colours, hang risk): such a file ranks below every healthy file."""
    broken = pb.get("effective_hdr") == "wrong colours" or any(i.get("code") == "hang_risk" for i in pb.get("issues", []))
    return 1 if broken else 0


def _playback_for_rank(pb: Dict[str, Any]) -> float:
    """A pessimistic playback value: an uncertain score counts a little less (half-way to the bottom of its range)."""
    score = float(pb["score"])
    low = (pb.get("score_range") or [score, score])[0]
    return score - 0.5 * (score - low)


def _row(q: Dict[str, Any], pb: Dict[str, Any], wq: float, wp: float, label: str) -> Dict[str, Any]:
    has_q = q["quality_score"] is not None
    qs = q["quality_score"] if has_q else None
    score = float(pb["score"])
    row = {"id": q["id"], "label": label, "quality_score": qs, "quality_rank": q["rank"], "games": q.get("games"),
           "playback_score": score, "score_range": list(pb.get("score_range") or [score, score]), "verdict": pb["verdict"],
           "evidence": pb.get("evidence"), "effective_hdr": pb.get("effective_hdr"), "effective_audio": pb.get("effective_audio"),
           "reasons": _reasons(pb), "issues": copy.deepcopy(pb.get("issues") or []), "why": None, "tier": _tier(pb)}
    for key in _SHARE_KEYS:                                              # picture tie and preference facts of the ranking
        if key in q:
            row[key] = copy.deepcopy(q[key])
    if has_q:
        row["device_score"] = round(wq * qs + wp * score, 1)
        row["ranking_score"] = round(wq * qs + wp * _playback_for_rank(pb), 4)
    else:
        row["device_score"] = None
        row["ranking_score"] = None
        row["quality_note"] = "no comparison data"
    return row


def _entry_sentence(top: Dict[str, Any], other_label: str, entry: Dict[str, Any], names: Dict[str, str]) -> str:
    lean = entry.get("picture_lean")
    lean = lean if lean in _LEAN_WORDS else names.get(lean, lean)
    return rule_sentence(top["label"], other_label, entry.get("rule") or "", lean, entry.get("score_gap"),
                         entry.get("picture_checks"), entry.get("picture_scores"))


def _rule_between(a: Dict[str, Any], b: Dict[str, Any]) -> Optional[str]:
    """The plain sentence when a format rule put one of the two files above the other, else None."""
    names = {a["id"]: a["label"], b["id"]: b["label"]}
    for top, low in ((a, b), (b, a)):
        for w in top.get("rule_wins") or []:
            if w.get("other") == low["id"]:
                return _entry_sentence(top, low["label"], w, names)
    return None


def _rule_notes(row: Dict[str, Any], labels: Dict[str, str]) -> List[str]:
    names = dict(labels, **{row["id"]: row["label"]})
    return [_entry_sentence(row, names.get(w["other"], w["other"]), w, names) for w in row.get("rule_wins") or []]


def _because(leader: Dict[str, Any], winner: Dict[str, Any]) -> str:
    """'<leader> leads in the comparisons (ranking share ...), but <winner> ranks higher on this device: playback P1 vs P2 (reason)'.

    The share is a ranking share of this set, not a picture grade; files whose pictures measured the same say so.
    """
    ql, qw = leader["quality_score"], winner["quality_score"]
    reason = f" ({leader['reasons'][0]})" if leader["reasons"] else ""
    tail = f"{winner['label']} ranks higher on this device: playback {winner['playback_score']:.0f} vs {leader['playback_score']:.0f}{reason}"
    ruled = _rule_between(leader, winner)
    if ruled:                                                          # the order of these two comes from a format rule
        return f"{ruled}. But {tail}"
    if _same_picture(leader, winner):
        return f"{leader['label']} and {winner['label']} measure the same picture, but {tail}"
    if round(ql) == round(qw):
        return f"{leader['label']} and {winner['label']} have the same ranking share ({ql:.0f}), but {tail}"
    return f"{leader['label']} leads in the comparisons (ranking share {ql:.0f} vs {qw:.0f}), but {tail}"


def _explain_reordering(ranking: List[Dict[str, Any]]) -> None:
    """Set ``why`` on every playable row whose device rank differs from its quality order among the playable rows."""
    by_quality = sorted(ranking, key=lambda r: r["quality_rank"])
    q_pos = {r["id"]: n for n, r in enumerate(by_quality)}
    for pos, r in enumerate(ranking):
        if q_pos[r["id"]] == pos:
            continue
        jumped = [x for x in ranking[pos + 1:] if q_pos[x["id"]] < q_pos[r["id"]]]         # better picture, worse device rank
        if jumped:
            r["why"] = _because(min(jumped, key=lambda x: q_pos[x["id"]]), r)
            continue
        passed = [x for x in ranking[:pos] if q_pos[x["id"]] > q_pos[r["id"]]]              # worse picture, better device rank
        if passed:
            r["why"] = _because(r, passed[0])


def _crossing(ranking: List[Dict[str, Any]], wq: float, wp: float) -> Dict[str, Any]:
    """The playback-score gap at which the first two rows would swap: ``wq / wp * (q_top - q_other)``."""
    if len(ranking) < 2 or wp <= 0 or ranking[0]["tier"] != ranking[1]["tier"]:
        return {"crossing": None, "crossing_note": None}
    top, other = ranking[0], ranking[1]
    gap = wq / wp * (top["quality_score"] - other["quality_score"])
    now = other["playback_score"] - top["playback_score"]
    playback = f"(playback {top['playback_score']:.0f} vs {other['playback_score']:.0f})"
    same = _same_picture(top, other)
    lead = "leads in the comparisons with the other files" if same else "leads in the comparisons"
    head = f"{top['label']} and {other['label']} measure the same picture; " if same else ""
    if top.get("shared_rank") and top["device_rank"] == other["device_rank"]:
        note = f"No clear pick between {top['label']} and {other['label']}: the same ranking share and the same playback score on this device."
    elif gap == 0 and (top["ranking_score"], top["verdict"]) == (other["ranking_score"], other["verdict"]):
        alike = "measure the same picture" if same else f"have the same ranking share ({top['quality_score']:.0f})"
        order = "the smaller file is listed first" if same and top.get("order_basis") == ORDER_SAME_PICTURE else "the comparisons decide the order"
        note = f"{top['label']} and {other['label']} {alike} and have the same playback score on this device, so {order}."
    elif gap == 0:
        note = (f"{top['label']} and {other['label']} measure the same picture, so playback decides on this device {playback}." if same else
                f"{top['label']} and {other['label']} have the same ranking share ({top['quality_score']:.0f}), "
                f"so playback decides on this device {playback}.")
    elif gap > 0:
        note = (f"{head}{top['label']} {lead} (ranking share {top['quality_score']:.0f} vs {other['quality_score']:.0f}); "
                f"{other['label']} would only move ahead if its playback score were {gap:.0f} points higher than {top['label']}'s (now {now:+.0f}).")
    else:
        note = (f"{head}{other['label']} {lead} (ranking share {other['quality_score']:.0f} vs {top['quality_score']:.0f}); "
                f"{top['label']} stays ahead only while its playback score is more than {-gap:.0f} points higher than {other['label']}'s "
                f"(now {-now:+.0f}).")
    ruled = _rule_between(top, other)
    if ruled:
        note = f"{ruled}. {note}"
    return {"crossing": round(gap, 1), "crossing_note": note}


def _place(ranking: List[Dict[str, Any]]) -> None:
    """Set ``device_rank``: files that share a place in the quality order share it here too, unless playback separates them.

    ``order_basis`` keeps the reason of the quality order, except where playback made the order: both neighbours of a pair
    that stands the other way round here, and files whose shared place playback split.
    """
    key = lambda r: (r["tier"], r["ranking_score"], r["verdict"], r["quality_rank"])                       # noqa: E731
    for n, r in enumerate(ranking):
        above = ranking[n - 1] if n else None
        r["device_rank"] = above["device_rank"] if above and r.get("shared_rank") and key(above) == key(r) else n + 1
    for r in ranking:
        if r.get("shared_rank"):
            r["shared_rank"] = sum(1 for x in ranking if x["device_rank"] == r["device_rank"]) > 1
            r["order_basis"] = ORDER_NO_CLEAR_PICK if r["shared_rank"] else ORDER_PLAYBACK
    for above, below in zip(ranking, ranking[1:]):
        if above["quality_rank"] > below["quality_rank"]:
            for r in (above, below):
                if not r.get("shared_rank"):                                # a shared place has no order to explain
                    r["order_basis"] = ORDER_PLAYBACK


def fuse(quality_rows: List[Dict[str, Any]], playback_by_id: Dict[str, Dict[str, Any]], wq: float = 0.5, wp: float = 0.5,
         labels: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """Combine device-neutral quality with one device/player's playback results.

    Order of ``ranking``: broken-picture files last, then ``ranking_score = wq*quality + wp*playback_for_rank`` (higher
    first), then verdict (well, degraded, risky), quality rank, label. Files with one shared quality place and equal playback
    share their ``device_rank``. ``will_not_play`` holds the vetoed files (each
    with a ``why``); ``not_compared`` holds playable files with no quality data, ordered by playback score then label.
    """
    labels = labels or {}
    rows = [_row(q, playback_by_id[q["id"]], wq, wp, labels.get(q["id"], q["id"])) for q in quality_rows]
    listed = {q["id"]: n if q.get("shared_rank") else 0 for n, q in enumerate(quality_rows)}      # a shared place keeps its listed order
    blocked = [r for r in rows if r["verdict"] == "WONT_PLAY"]
    playable = [r for r in rows if r["verdict"] != "WONT_PLAY"]
    ranking = [r for r in playable if r["quality_score"] is not None]
    not_compared = [r for r in playable if r["quality_score"] is None]
    ranking.sort(key=lambda r: (r["tier"], -r["ranking_score"], _VERDICT_RANK.get(r["verdict"], 3), r["quality_rank"],
                                listed[r["id"]], r["label"], r["id"]))
    not_compared.sort(key=lambda r: (-r["playback_score"], r["label"], r["id"]))
    blocked.sort(key=lambda r: (r["quality_rank"], r["label"], r["id"]))
    _place(ranking)
    _explain_reordering(ranking)
    for r in rows:
        r["rule_notes"] = _rule_notes(r, labels)
        if r["why"] is None and r["rule_notes"] and r in ranking:        # the order comes from a rule: say so in plain words
            r["why"] = "; ".join(r["rule_notes"])
    for r in blocked:
        r["why"] = f"{r['label']} will not play: {r['reasons'][0] if r['reasons'] else 'see the issues list'}"
    return {"ranking": ranking, "will_not_play": blocked, "not_compared": not_compared, **_crossing(ranking, wq, wp)}


_VERDICT_TEXT = {"PLAYS_WELL": "plays well", "PLAYS_DEGRADED": "plays with a loss", "RISKY": "may not play"}


def _weak(pb: Dict[str, Any]) -> str:
    """The weakest point of a result in words: its first reason (subtitle issues excluded), else an uncertainty message."""
    reasons = _reasons(pb, 1)
    if reasons:
        return reasons[0]
    for i in pb.get("issues", []):
        if i.get("code") in ("hdr_uncertain", "unverified_path"):
            return str(i["message"])
    return "see the issues list"


def best_player(results: Dict[str, Dict[str, Any]], default_player: str, player_labels: Dict[str, str]) -> Dict[str, Any]:
    """The player that suits one file best on one device: ``results`` maps player id to its playback result.

    Order: playable before ``WONT_PLAY``, healthy picture before a broken one, better verdict, higher pessimistic
    playback score, then the default player. The default is kept unless another player is in a better class or at
    least ``BEST_PLAYER_MARGIN`` ranking points better in the same class.
    """
    def key(pid: str):
        r = results[pid]
        return (r["verdict"] == "WONT_PLAY", _tier(r), _VERDICT_RANK.get(r["verdict"], 3), -_playback_for_rank(r), pid != default_player, pid)

    best = min(results, key=key)
    if best != default_player and default_player in results and key(best)[:3] == key(default_player)[:3] \
            and _playback_for_rank(results[best]) - _playback_for_rank(results[default_player]) < BEST_PLAYER_MARGIN:
        best = default_player
    if results[best]["verdict"] == "WONT_PLAY":                         # even the best player cannot play it: nothing to switch to
        best = default_player if default_player in results else best
        b = results[best]
        return {"player": best, "label": player_labels.get(best, best), "verdict": b["verdict"], "score": b["score"],
                "default_player": default_player, "switch": False,
                "reason": f"no player on this device will play it ({_weak(b)})"}
    b = results[best]
    label = player_labels.get(best, best)
    if best == default_player:
        reason = f"{label} (the default player): no other player is clearly better for this file"
    elif default_player not in results:
        reason = f"use {label}: the best of the players checked on this device"
    else:
        d = results[default_player]
        dlabel = player_labels.get(default_player, default_player)
        if d["verdict"] == "WONT_PLAY":
            reason = f"use {label}: the {dlabel} will not play it ({_weak(d)})"
        elif _tier(d) and not _tier(b):
            reason = f"use {label}: the {dlabel} shows a broken picture ({_weak(d)})"
        elif _VERDICT_RANK.get(b["verdict"], 3) < _VERDICT_RANK.get(d["verdict"], 3):
            reason = f"use {label}: it {_VERDICT_TEXT[b['verdict']]} while the {dlabel} {_VERDICT_TEXT[d['verdict']]} ({_weak(d)})"
        else:
            reason = f"use {label}: better playback score ({b['score']:.0f} vs {d['score']:.0f} on the {dlabel}; {_weak(d)})"
    return {"player": best, "label": label, "verdict": b["verdict"], "score": b["score"], "default_player": default_player,
            "switch": best != default_player, "reason": reason}
