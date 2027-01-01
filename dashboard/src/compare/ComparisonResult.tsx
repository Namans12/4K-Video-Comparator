import type { ReactNode } from "react";
import { RankResult } from "../suite/RankResult";
import { VerdictBadge } from "../suite/VerdictBadge";
import { estimateText } from "../suite/messages";
import {
  asideLines, bestHdrRank, bitrateLabel, blockingEvidence, checkBeforeKeeping, confidenceWord, EVIDENCE_LEGEND_TEXT, firstSentence, foldIssues, hdrBadge,
  hdrClaim, hdrPlain, hdrSeen, hdrWord, issueLine, losslessTracks, NOT_RELEVANT_TEXT, losslessVerified, objectAudioOf, ordinal, playbackLines, playerAudioBadge, sortIssues, playerLimits, plainLimitation,
  deviceUnclear, leanSummary, noBitrateText, orderCause, overallUnclear, partlyMatchedText, pictureBasis, pictureLevel, playbackDecided, playbackSplits, recordName, samePictureWhy, resolutionLabel, shownHdrRank, ruleLeanClause, ruleText, sameRate, sharedLimits, splitBlocked, unclearText, verdictLabel,
} from "../suite/verdict";
import type { PictureBasis, UnclearPick } from "../suite/verdict";
import { PairNotes } from "../suite/PairNotes";
import type { DevicesDocument, Issue, RankDevice, RankRow, RankShareFields, ScoreRecord } from "../suite/types";
import { Disclosure, Notice, languageName, plainReason, versionTitles } from "../ui";
import { shortNames } from "./names";
import { FactsTable } from "./FactsTable";
import { ReportPanel } from "./ReportPanel";
import { ShortAnswer } from "./ShortAnswer";
import { quickRows, realLossless, shortAnswer, soundEdge } from "./shortVerdict";
import { BestOfBoth } from "./BestOfBoth";
import type { ShortDevice } from "./shortVerdict";
import { deviceLabel, playerLabel } from "./types";
import type { QuickDocument, QuickGroup, QuickOrder, RankAnswer, RunResult } from "./types";

type Obj = Record<string, unknown>;
const isObj = (v: unknown): v is Obj => v !== null && typeof v === "object" && !Array.isArray(v);
/** Prototype-safe lookup: backend keys never reach Object.prototype. */
const own = (v: unknown, k: string): unknown => (isObj(v) && Object.prototype.hasOwnProperty.call(v, k) ? v[k] : undefined);
const str = (v: unknown): string | null => (typeof v === "string" ? v : null);
const num = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);

const STAGE_NAMES: Record<string, string> = {
  planning: "planning", selection: "file choice", facts: "reading facts", quick: "quick estimate", pixels: "picture comparison",
  rank: "ranking", report: "reports",
};
const STATUS_TEXT: Record<QuickGroup["status"], string> = { estimated: "estimate", tie: "tie", insufficient: "not enough information" };
const SETTINGS_TEXT = "The device answer was withheld because your settings or the device rules changed during the run. "
  + "Run it again to get the device answer with the new rules.";
const VERDICT_ORDER = ["PLAYS_WELL", "PLAYS_DEGRADED", "RISKY", "WONT_PLAY"];
/** Confidence words that come from the engine's own decision for the pair, never from the ranking-share gap, and what each means. */
const RULE_WORD = "decided by a format rule";
const NO_LEAD_WORD = "no measured picture lead";
const WORD_MEANING: Record<string, string> = {
  "same picture": "the measurements found no picture difference, so something other than the picture decided the order",
  [RULE_WORD]: "a format rule set the order, not a measured picture difference",
  [NO_LEAD_WORD]: "the measurements gave neither version an overall picture lead, so something other than the picture decided the order",
};

// ── names ─────────────────────────────────────────────────────────────────────

/** Short device word for sentences: "TV", "laptop", "tablet". */
function deviceWord(id: string | null): string {
  if (id === "sony_bravia_8_ii") return "TV";
  if (id === "vivobook_pro_16x") return "laptop";
  if (id === "galaxy_tab_s9_ultra") return "tablet";
  return deviceLabel(id);
}

/** "Just Player on the TV (ExoPlayer based)" becomes "Just Player". */
function shortPlayer(label: string): string {
  return label.replace(/\s*\([^)]*\)/g, "").replace(/\s+on the TV\b/i, "").trim() || label;
}

/** The saved audio route and language of the run: they feed the advice. */
interface Conditions { audioOutput: string | null; language: string | null }

interface Version { id: string | null; title: string; short: string; reason: string | null; readable: boolean }

const candidateSize = (result: RunResult, i: number): number | null => {
  const c = result.snapshot.candidates[i];
  return num(own(own(result.facts.find((f) => f.id === c.record_id), "container"), "size_bytes")) ?? c.size ?? null;
};

/** One entry per submitted version, in the order they were added, named with the shared name helpers. */
function versionsOf(result: RunResult): { list: Version[]; names: Map<string, string>; shorts: Map<string, string>; byFile: Map<string, string> } {
  const candidates = result.snapshot.candidates;
  const names = new Map<string, string>();
  const shorts = new Map<string, string>();
  // The one naming helper the Analyze screen uses too (QA round 4, B3).
  const titles = versionTitles(candidates.map((c) => c.kind === "file" ? { path: c.path ?? "", uri: null } : { path: null, uri: c.uri ?? "" }));
  const shortList = shortNames(titles);
  const byFile = new Map<string, string>();
  candidates.forEach((c, i) => { if (c.kind === "file" && c.path !== null) byFile.set(c.path.split(/[\\/]/).pop() ?? c.path, shortList[i]); });
  const list = candidates.map((c, i): Version => {
    const title = titles[i];
    const failure = result.failures.find((f) => f.candidate_id === c.candidate_id);
    if (c.record_id !== null) { names.set(c.record_id, title); shorts.set(c.record_id, shortList[i]); }
    return {
      id: c.record_id, title, short: shortList[i], readable: c.record_id !== null && c.status === "ready",
      reason: c.record_id !== null && c.status === "ready" ? null
        : plainReason(c.reason ?? failure?.message ?? "This version could not be read."),
    };
  });
  for (const f of result.facts) if (!names.has(f.id)) names.set(f.id, recordName(f as unknown as ScoreRecord));
  return { list, names, shorts, byFile };
}

// ── picking the answer ──────────────────────────────────────────────────────────

interface Choice {
  state: "winner" | "tie" | "none";
  ids: string[];
  /** id to the place shown for it ("2nd") and its number (for sorting). */
  places: Map<string, { text: string; n: number }>;
  confidence: string | null;
  noneReason: string | null;
  /** Why the winner leads, from file details (Quick only). */
  edge: string | null;
  /** True when the run finished and every readable version is blocked from playing (a final answer, not a missing one). */
  blocked?: boolean;
  /** The engine found no clear pick: the files share first place and only their size or name orders them. */
  unclear?: UnclearPick;
  /** The files that only playback on this device separates from the winner. */
  overByPlayback?: string[];
}

/** The place words of measured rows: files that share a place say so ("Tie for 2nd"). */
function sharedPlaces(places: Map<string, { text: string; n: number }>, unclear: UnclearPick | null): void {
  for (const id of unclear?.ids ?? []) places.set(id, { text: ordinal(1), n: 1 });
  const at = new Map<number, number>();
  for (const p of places.values()) at.set(p.n, (at.get(p.n) ?? 0) + 1);
  for (const [id, p] of places) if (p.n < 90 && (at.get(p.n) ?? 0) > 1) places.set(id, { ...p, text: `Tie for ${ordinal(p.n)}` });
}
const unclearChoice = (unclear: UnclearPick, places: Map<string, { text: string; n: number }>): Choice =>
  ({ state: "tie", ids: unclear.ids, places, confidence: null, noneReason: null, edge: null, unclear });

const place = (n: number | null | undefined, index: number): { text: string; n: number } => {
  const k = typeof n === "number" ? n : index + 1;
  return { text: ordinal(k), n: k };
};
const empty = (reason: string, places = new Map<string, { text: string; n: number }>()): Choice =>
  ({ state: "none", ids: [], places, confidence: null, noneReason: reason, edge: null });

/** Why no winner can be named from the coverage alone, or null when the readable versions can be ordered. */
function gateReason(result: RunResult, stageOk: boolean, needsPairs: boolean): string | null {
  const c = result.coverage;
  if (result.snapshot.stage === "cancelled") return "This run was cancelled before the versions were put in order.";
  if (c.readable === 0) return "None of the versions could be read.";
  if (c.readable < 2) return "Only one version could be read, so there is nothing to compare it with.";
  if (needsPairs && c.completed_pairs < (c.readable * (c.readable - 1)) / 2) {
    return `Only ${c.completed_pairs} of ${(c.readable * (c.readable - 1)) / 2} picture comparisons finished, so the versions that could be read are not fully in order.`;
  }
  if (!stageOk) return "This run stopped with a problem before the versions were put in order.";
  return null;
}

const observed = (basis: unknown, id: string): { o: unknown; k: unknown } => ({ o: own(own(basis, id), "observed"), k: own(own(basis, id), "known") });

/** What the first version has over the version next to it, from the file details a Quick estimate uses. The wording
 *  names who it is compared with. "Highest" is only said when it is true across every version, and two bitrates within
 *  2% of each other count as equal. HDR is compared by the best format, not by how many formats a file lists. */
function quickEdge(order: QuickOrder, winner: string, nameOf: (id: string) => string, recordOf: (id: string) => unknown): string | null {
  const top = order.groups.find((g) => g.ids.includes(winner));
  const next = order.groups.filter((g) => g.rank !== null && top !== undefined && g.rank > (top.rank ?? 0))
    .sort((a, b) => (a.rank ?? 0) - (b.rank ?? 0))[0];
  const other = next?.ids[0];
  if (top === undefined || other === undefined) return null;
  const a = observed(top.basis, winner), b = observed(next.basis, other);
  const both = (key: string) => own(a.k, key) === true && own(b.k, key) === true;
  const list = (v: unknown, key: string): unknown[] => { const x = own(v, key); return Array.isArray(x) ? x : []; };
  const than = joinNames(next.ids.map(nameOf));
  const phrases: string[] = [];
  // The picture the player really shows decides: a version shown as SDR has no HDR advantage, and a version that shows
  // the same picture or a weaker one is not better, whatever formats the files list. Not known: the files decide.
  const shownA = shownHdrRank(own(own(top.basis, winner), "playback")), shownB = shownHdrRank(own(own(next.basis, other), "playback"));
  const showsMore = shownA === null || shownA > Math.max(0, shownB ?? 0);
  if (both("hdr") && showsMore && bestHdrRank(list(a.o, "hdr")) > bestHdrRank(list(b.o, "hdr"))) phrases.push(`better HDR than ${than}`);
  const wa = num(own(a.o, "width")), wb = num(own(b.o, "width"));
  if (both("width") && wa !== null && wb !== null && wa > wb) phrases.push(`a higher resolution than ${than}`);
  const lossless = (v: unknown) => list(v, "lossless_audio").some((t) => t === true) && (v !== a.o || losslessTracks(recordOf(winner), languageName).length === 0 || realLossless(recordOf(winner)));
  if (both("lossless_audio") && lossless(a.o) && !lossless(b.o)) {
    const tracks = losslessTracks(recordOf(winner), languageName);
    phrases.push(`${losslessVerified(recordOf(winner)) ? "lossless audio" : "audio listed as lossless in the file header"}${tracks.length ? ` (${tracks.join("; ")})` : ""} that ${than} ${next.ids.length > 1 ? "do" : "does"} not have`);
  }
  const ba = num(own(a.o, "bitrate")), bb = num(own(b.o, "bitrate"));
  if (both("bitrate") && ba !== null && bb !== null && ba > bb && !sameRate(ba, bb)) {
    const rivals = order.groups.filter((g) => g !== top).flatMap((g) => g.ids.map((id) => ({ g, id })))
      .filter(({ g, id }) => own(observed(g.basis, id).k, "bitrate") === true && num(own(observed(g.basis, id).o, "bitrate")) !== null);
    const highest = rivals.every(({ g, id }) => { const v = num(own(observed(g.basis, id).o, "bitrate")) as number; return ba > v && !sameRate(ba, v); });
    const guess = [winner, ...next.ids, ...rivals.map((r) => r.id)].some((id) => bitrateLabel(recordOf(id))?.estimated === true);
    const word = guess ? "estimated bitrate" : "bitrate";
    phrases.push(highest ? `the highest ${word} of all the versions` : `a higher ${word} than ${than}`);
  }
  return phrases.length ? phrases.slice(0, 2).join(" and ") : null;
}

/** Why the first file of a Quick device order leads when playback on that device put it above the files in second place, from
 *  the stored playback of both; null when playback was level there and the file details decided. The engine orders by the
 *  verdict and the score with its range before it looks at the file details. */
function playbackLead(order: QuickOrder, winner: string, nameOf: (id: string) => string, word: string): string | null {
  const top = order.groups.find((g) => g.ids.includes(winner));
  const next = order.groups.filter((g) => g.rank !== null && top !== undefined && g.rank > (top.rank ?? 0))
    .sort((a, b) => (a.rank ?? 0) - (b.rank ?? 0))[0];
  if (top === undefined || next === undefined) return null;
  const mine = own(own(top.basis, winner), "playback");
  const theirs = next.ids.map((id) => own(own(next.basis, id), "playback"));
  const range = (p: unknown) => { const r = own(p, "score_range"); return Array.isArray(r) ? num(r[0]) : null; };
  // The value the engine orders by: an uncertain score counts half-way to the low end of its range; a broken picture comes last.
  const counted = (p: unknown) => { const s = num(own(p, "score")); return s === null ? null : s - 0.5 * (s - (range(p) ?? s)); };
  const broken = (p: unknown) => { const list = own(p, "issues"); return own(p, "effective_hdr") === "wrong colours" || (Array.isArray(list) && list.some((i) => own(i, "code") === "hang_risk")); };
  const level = (p: unknown) => own(p, "verdict") === own(mine, "verdict") && counted(p) === counted(mine) && broken(p) === broken(mine);
  if (!isObj(mine) || !theirs.every(isObj) || theirs.some(level)) return null;
  const others = joinNames(next.ids.map(nameOf));
  const shows = (p: unknown) => str(own(p, "effective_hdr")) ?? "";
  const converted = (p: unknown) => hdrPlain(shows(p)) === "SDR" && shows(p) !== "SDR";
  if (shows(mine) === "SDR" && theirs.every(converted)) return `it is SDR already, while ${others} ${next.ids.length > 1 ? "are" : "is"} converted from HDR`;
  return `it plays better on your ${word} than ${others}`;
}

/** The place shown for each group of a Quick order, in order. A group that cannot be ordered inside itself still
 *  has a known position when the engine says so (`places`) or when it fills exactly the gap between two ranked
 *  neighbours ("3rd or 4th"), so there is never an unexplained gap. `long` adds what is not known. */
interface GroupPlace { text: string; long: string; n: number }
function groupPlaces(order: QuickOrder): GroupPlace[] {
  const wontOf = (g: QuickGroup, id: string) => str(own(own(own(g.basis, id), "playback"), "verdict")) === "WONT_PLAY";
  let next = 1;
  // an inferred range is only safe when no earlier group is itself unresolved
  let earlierOpen = false;
  return order.groups.map((g, gi): GroupPlace => {
    if (g.ids.length > 0 && g.ids.every((id) => wontOf(g, id))) return { text: "Will not play", long: "will not play", n: 97 };
    if (g.status === "insufficient" || g.rank === null) {
      const size = g.ids.filter((id) => !wontOf(g, id)).length;
      const after = order.groups[gi + 1];
      const given = g.places !== undefined && Number.isInteger(g.places[0]) && Number.isInteger(g.places[1]) && g.places[0] >= 1 && g.places[1] >= g.places[0]
        ? g.places : null;
      const filled = !earlierOpen && size >= 2 && next > 1 && after !== undefined && after.rank !== null && after.status !== "insufficient" && after.rank === next + size ? [next, next + size - 1] as [number, number] : null;
      const range = given ?? filled;
      next += size;
      earlierOpen = true;
      if (range === null) return { text: "Not enough information", long: STATUS_TEXT.insufficient, n: 90 };
      const text = range[1] === range[0] ? ordinal(range[0]) : range[1] === range[0] + 1 ? `${ordinal(range[0])} or ${ordinal(range[1])}` : `${ordinal(range[0])} to ${ordinal(range[1])}`;
      return { text, long: `${text}, order between them not known`, n: range[0] };
    }
    next = g.rank + g.ids.length;
    const text = g.ids.length > 1 ? `Tie for ${ordinal(g.rank)}` : ordinal(g.rank);
    return { text, long: `${ordinal(g.rank)}, ${STATUS_TEXT[g.status] ?? g.status}${g.status === "tie" ? ` (${g.ids.length} versions)` : ""}`, n: g.rank };
  });
}

/** Quick: the winner among the readable versions is the single id of the rank 1 group, unless that group could not
 *  be ordered (insufficient) or holds a tie. `winner_ids` is empty whenever coverage is incomplete, so it is not used. */
function quickPick(order: QuickOrder | undefined, gate: string | null, word: string | null = null,
  ctx: { nameOf: (id: string) => string; recordOf: (id: string) => unknown } = { nameOf: (id) => id, recordOf: () => undefined }): Choice {
  if (order === undefined) return empty("The run did not make an estimate for this question.");
  const places = new Map<string, { text: string; n: number }>();
  const shown = groupPlaces(order);
  order.groups.forEach((g, gi) => {
    for (const id of g.ids) {
      const wont = str(own(own(own(g.basis, id), "playback"), "verdict")) === "WONT_PLAY";
      places.set(id, wont && (g.status === "insufficient" || g.rank === null) ? { text: "Will not play", n: 97 } : { text: shown[gi].text, n: shown[gi].n });
    }
  });
  const top = order.groups.find((g) => g.rank === 1);
  if (gate !== null) return empty(gate, places);
  if (top === undefined || top.status === "insufficient") {
    const ids = order.groups.flatMap((g) => g.ids);
    const nonePlay = word !== null && ids.length > 0 && !order.groups.some((g) => g.rank !== null)
      && ids.every((id) => str(own(own(own(order.groups.find((g) => g.ids.includes(id))?.basis, id), "playback"), "verdict")) === "WONT_PLAY");
    if (nonePlay) return { ...empty(`None of the versions that could be read will play on your ${word}.`, places), blocked: true };
    // Without a first place the exact places below it would only confuse.
    for (const [id, p] of places) if (p.n < 90) places.set(id, { text: "Not enough information", n: 90 });
    return empty("The file details are not enough to put the versions that could be read in order.", places);
  }
  const confidence = "estimate from file details";
  if (top.status === "tie" || top.ids.length > 1) return { state: "tie", ids: top.ids, places, confidence, noneReason: null, edge: null };
  return { state: "winner", ids: [top.ids[0]], places, confidence, noneReason: null, edge: quickEdge(order, top.ids[0], ctx.nameOf, ctx.recordOf) };
}

/** Plain words for a first place that did not win on picture: the same-picture group or a near tie, with the container rule when it applies.
 *  `why`: what the engine's stored basis says decided a same picture when no rule is named. `older`: the result has no stored
 *  basis; only then is the container rule read from the two files. */
function equalPictureText(confidence: string | null, otherName: string, winner: unknown, other: unknown, engineRule: string | null, basis: PictureBasis | null, why: string | null, older: boolean): string | null {
  if (basis === null && confidence !== "same picture" && confidence !== "near tie") return null;
  const fmt = (r: unknown) => (str(own(own(r, "container"), "format")) ?? "").toLowerCase();
  // A container preference is no reason to a viewer when the file also has the better sound.
  const sound = soundEdge(winner, other);
  const rule = engineRule !== null && /^CONTAINER/i.test(engineRule) && sound !== null ? `it has the better sound (${sound})` : engineRule !== null ? ruleText(engineRule) : older && fmt(winner).includes("matroska") && fmt(other).includes("mp4") ? "MKV is preferred over MP4" : null;
  // The engine's own basis wins over the ranking-share closeness: only a measured same picture says "same picture".
  if (basis === "even") return rule !== null ? `No overall picture lead over ${otherName}; ${rule}, which settles it` : `No overall picture lead over ${otherName}, so it was a close call`;
  if (basis === "uncertain") return rule !== null ? `The frames of ${otherName} could not be matched well enough to call a picture difference; ${rule}` : `The frames of ${otherName} could not be matched well enough to call a picture difference`;
  if (confidence === "same picture") return rule !== null ? `Same picture as ${otherName}; picked because ${rule}` : `Same picture as ${otherName}, so either is fine${why !== null ? `; ${why}` : ""}`;
  return rule !== null ? `Close to ${otherName} on the ranking share; ${rule}, which settles a close call` : `Close to ${otherName} on the ranking share, so it was a close call`;
}

const inGroup = (g: string[], row: { id: string; label: string }) => g.includes(row.label) || g.includes(row.id);

/** What to say of a first place that has company in the picture order: files with the same place, or with a measured same
 *  picture. It is never "the best picture". On a device it says what really put those files lower. Null without company. */
function levelReason(doc: RankAnswer | null, winner: string, device: { d: RankDevice; word: string } | null, nameOf: (id: string) => string): string | null {
  const top = doc?.quality.find((q) => q.id === winner);
  if (doc === null || top === undefined) return null;
  const rest = doc.quality.filter((q) => q.id !== winner);
  const shared = rest.filter((q) => pictureLevel(doc, winner, q.id));
  const same = rest.filter((q) => (doc.same_picture_groups ?? []).some((g) => g.length > 1 && inGroup(g, top) && inGroup(g, q)));
  const ids = (shared.length > 0 ? shared : same).map((q) => q.id);
  if (ids.length === 0) return null;
  const parts = [shared.length > 0 ? `the pictures did not decide between it and ${joinNames(ids.map(nameOf))}` : `its picture measured the same as ${joinNames(ids.map(nameOf))}`];
  if (device !== null) {
    const blocked = ids.filter((id) => (device.d.will_not_play ?? []).some((r) => r.id === id));
    const lower = playbackDecided(device.d, doc, winner).filter((id) => ids.includes(id));
    if (blocked.length > 0) parts.push(`but ${joinNames(blocked.map(nameOf))} will not play on your ${device.word}`);
    if (lower.length > 0) parts.push(`${blocked.length > 0 ? "and" : "but"} it plays better on your ${device.word} than ${joinNames(lower.map(nameOf))}`);
  }
  return parts.join(", ");
}

/** The format rule (for example Dolby Vision over SDR) that put the winner above the version in second place, or else above a
 *  version the measured pictures leaned to, from the engine's own rule rows (never from the ranking-share gap). The lean is the
 *  engine's picture leader for that pair. `second` says whether the rule decided first against second place. */
function formatRule(rows: ReadonlyArray<{ id: string; label: string } & RankShareFields> | undefined, winner: string, second: string | undefined,
  nameOf: (id: string) => string): { other: string; clause: string; second: boolean } | null {
  const top = rows?.find((r) => r.id === winner);
  if (rows === undefined || top === undefined) return null;
  const secondLabel = rows.find((r) => r.id === second)?.label;
  // Two files with exactly the same name have the same label, so a label alone may not say which one is meant.
  const twins = (label: unknown) => rows.filter((x) => x.label === label).length > 1;
  const isFile = (lean: unknown): lean is string => typeof lean === "string" && lean !== "" && pictureBasis(lean) === null;
  const wins = top.rule_wins ?? [];
  const w = wins.find((x) => secondLabel !== undefined && x.other === secondLabel) ?? wins.find((x) => isFile(x.picture_lean) && x.picture_lean !== top.label);
  if (w === undefined) return null;
  const short = (label: string) => { const r = rows.find((x) => x.label === label && x.id !== winner) ?? rows.find((x) => x.label === label); return r !== undefined ? nameOf(r.id) : label; };
  const lean = !isFile(w.picture_lean) ? w.picture_lean : twins(w.picture_lean) ? null
    : w.picture_lean === top.label ? nameOf(winner) : short(w.picture_lean);
  const facts = { loser: short(w.other), checks: w.picture_checks, scores: w.picture_scores };
  return { other: short(w.other), clause: ruleLeanClause(w.rule, lean, nameOf(winner), w.score_gap, facts), second: secondLabel !== undefined && w.other === secondLabel };
}

/** The engine's warning when the frames of the first file matched those of a file listed with it only partly. */
function partlyMatched(rows: ReadonlyArray<{ id: string; label: string } & RankShareFields> | undefined, winner: string, nameOf: (id: string) => string): string | null {
  const labels = rows?.find((r) => r.id === winner)?.partly_matched ?? [];
  const others = (rows ?? []).filter((r) => r.id !== winner && labels.includes(r.label));
  return others.length > 0 ? partlyMatchedText(nameOf(winner), joinNames(others.map((r) => nameOf(r.id)))) : null;
}

/** Full overall (device-neutral): first place by measured picture quality. */
function fullOverallPick(doc: RankAnswer, gate: string | null): Choice {
  const rows = [...doc.quality].sort((a, b) => a.rank - b.rank);
  const places = new Map<string, { text: string; n: number }>();
  rows.forEach((r, i) => places.set(r.id, r.quality_score === null ? { text: "Not compared", n: 95 } : place(r.rank, i)));
  const unclear = overallUnclear(doc);
  sharedPlaces(places, unclear);
  if (gate !== null) return empty(gate, places);
  if (unclear !== null) return unclearChoice(unclear, places);
  const top = rows.filter((r) => r.rank === 1 && r.quality_score !== null);
  if (top.length === 0) return empty("The measured order has no clear first place.", places);
  if (top.length > 1) return { state: "tie", ids: top.map((r) => r.id), places, confidence: null, noneReason: null, edge: null };
  const second = rows.find((r) => r.rank > 1 && r.quality_score !== null);
  const same = second !== undefined && (doc.same_picture_groups ?? []).some((g) => g.length > 1 && inGroup(g, top[0]) && inGroup(g, second));
  const confidence = same ? "same picture" : confidenceWord(top[0].quality_score, second?.quality_score ?? null);
  return { state: "winner", ids: [top[0].id], places, confidence, noneReason: null, edge: null };
}

/** Full for one player on the chosen device: first place by device ranking (picture and playback together). */
function fullDevicePick(d: RankDevice | undefined, doc: RankAnswer, gate: string | null, word: string): Choice {
  if (d === undefined) return empty("The run did not rank this device.");
  const rows = [...d.ranking].sort((a, b) => (a.device_rank ?? 99) - (b.device_rank ?? 99));
  const places = new Map<string, { text: string; n: number }>();
  rows.forEach((r, i) => places.set(r.id, place(r.device_rank, i)));
  const unclear = deviceUnclear(d, doc);
  sharedPlaces(places, unclear);
  for (const r of d.will_not_play ?? []) places.set(r.id, { text: "Will not play", n: 97 });
  for (const r of d.not_compared ?? []) places.set(r.id, { text: "Not compared", n: 95 });
  if (gate !== null) return empty(gate, places);
  if (rows.length === 0) {
    const none = empty(`None of the versions that could be read will play on your ${word}.`, places);
    return (d.will_not_play ?? []).length > 0 ? { ...none, blocked: true } : none;
  }
  if (unclear !== null) return unclearChoice(unclear, places);
  const top = rows.filter((r, i) => (r.device_rank ?? i + 1) === 1);
  if (top.length > 1) return { state: "tie", ids: top.map((r) => r.id), places, confidence: null, noneReason: null, edge: null };
  const second = rows.find((r, i) => (r.device_rank ?? i + 1) > 1 && r.quality_score != null);
  const first = top[0];
  const same = second !== undefined && (doc.same_picture_groups ?? []).some((g) => g.length > 1 && inGroup(g, first) && inGroup(g, second));
  const behind = first.quality_score != null && second?.quality_score != null && first.quality_score < second.quality_score;
  const over = second !== undefined ? playbackDecided(d, doc, first.id) : [];
  const overByPlayback = second !== undefined && over.includes(second.id) ? over : [];
  const confidence = same && overByPlayback.length === 0 ? "same picture" : behind || overByPlayback.length > 0 ? `better playback on your ${word}`
    : confidenceWord(first.quality_score ?? null, second?.quality_score ?? null);
  return { state: "winner", ids: [first.id], places, confidence, noneReason: null, edge: null, overByPlayback };
}

// ── players ──────────────────────────────────────────────────────────────────────

interface PRow { verdict: string; score: number | null; hdr: string | null; audio: string | null; issues: unknown; evidence: string | null; audioOutput: string | null }
interface PlayerView { key: string; label: string; rows: Map<string, PRow>; top: string[] }

function quickView(order: QuickOrder, key: string, label: string): PlayerView {
  const rows = new Map<string, PRow>();
  for (const g of order.groups) {
    for (const id of g.ids) {
      const pb = own(own(g.basis, id), "playback");
      if (!isObj(pb)) continue;
      rows.set(id, { verdict: str(pb.verdict) ?? "unknown", score: num(pb.score), hdr: str(pb.effective_hdr), audio: str(pb.effective_audio), issues: pb.issues, evidence: str(pb.evidence), audioOutput: str(pb.audio_output) });
    }
  }
  const top = order.groups.find((g) => g.rank === 1 && g.status !== "insufficient");
  return { key, label, rows, top: top?.ids ?? [] };
}

function fullView(d: RankDevice, key: string, label: string, doc: RankAnswer): PlayerView {
  const rows = new Map<string, PRow>();
  const all: RankRow[] = [...d.ranking, ...(d.will_not_play ?? []), ...(d.not_compared ?? [])];
  for (const r of all) rows.set(r.id, { verdict: String(r.verdict), score: num(r.playback_score), hdr: r.effective_hdr ?? null, audio: r.effective_audio ?? null, issues: r.issues, evidence: r.evidence ?? null, audioOutput: null });
  return { key, label, rows, top: deviceUnclear(d, doc)?.ids ?? d.ranking.filter((r, i) => (r.device_rank ?? i + 1) === 1).map((r) => r.id) };
}

/** "A", "A and B", "A, B and C". */
function joinNames(names: string[]): string {
  return names.length < 2 ? names.join("") : `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}`;
}

/** The cause when every version is blocked, from the blocking rules themselves (never from a message string). */
function blockedCause(rows: Map<string, PRow>): string {
  const blocked = [...rows.values()].filter((x) => x.verdict === "WONT_PLAY");
  const veto = (x: PRow) => sortIssues(Array.isArray(x.issues) ? x.issues as Issue[] : []).find((i) => i.severity === "veto");
  if (blocked.length === 0) return "";
  if (blocked.every((x) => veto(x)?.code === "fat32_limit")) {
    return "Every version is over 4 GB and your USB drive is FAT32, so no version will play from this drive.";
  }
  // one sentence per distinct blocking rule, so a second cause is never hidden behind the first
  const byCode = new Map<string, Issue>();
  for (const x of blocked) { const v = veto(x); if (v !== undefined && !byCode.has(v.code)) byCode.set(v.code, v); }
  return [...byCode.values()].map((i) => firstSentence(i.message.charAt(0).toUpperCase() + i.message.slice(1))).join(" ");
}

const verdictIndex = (v: string) => { const i = VERDICT_ORDER.indexOf(v); return i === -1 ? VERDICT_ORDER.length : i; };

/** One highlighted line when another player does better than the chosen one, or null. */
function betterPlayerLine(primary: PlayerView, alternatives: PlayerView[], winner: string, nameOf: (id: string) => string): string | null {
  let best: { gain: number; line: string } | null = null;
  for (const alt of alternatives) {
    const before = primary.rows.get(winner), after = alt.rows.get(winner);
    let gain = 0, why = "", instead = false;
    if (before !== undefined && after !== undefined) {
      const verdictGain = verdictIndex(before.verdict) - verdictIndex(after.verdict);
      const scoreGain = (after.score ?? 0) - (before.score ?? 0);
      if (verdictGain > 0 || (verdictGain === 0 && scoreGain >= 5)) {
        gain = verdictGain * 100 + scoreGain;
        const mine = shortPlayer(primary.label);
        const there = hdrClaim({ verdict: after.verdict, hdr: after.hdr, issues: after.issues });
        why = after.hdr !== null && before.hdr !== null && hdrPlain(after.hdr) !== hdrPlain(before.hdr)
          ? `${there.shown !== null && !there.confirmed ? `${there.shown} is expected there (not confirmed)` : `${hdrPlain(after.hdr)} plays there`}. ${mine} shows only ${hdrPlain(before.hdr)}.`
          : after.audio !== null && after.audio !== before.audio
            ? `${after.audio} sound plays there. ${mine} ${before.audio ? `plays ${before.audio} sound instead` : "does not play that sound"}.`
            : `It plays with fewer problems there. ${mine} has more problems with it.`;
      }
    }
    if (gain === 0 && alt.top.length === 1 && alt.top[0] !== winner) {
      gain = 1;
      instead = true;
      why = `${nameOf(alt.top[0])} comes first instead.`;
    }
    if (gain > 0 && (best === null || gain > best.gain)) best = { gain, line: instead ? `In ${shortPlayer(alt.label)}, ${why}` : `Even better in ${shortPlayer(alt.label)}: ${why}` };
  }
  return best?.line ?? null;
}

// ── answer card ──────────────────────────────────────────────────────────────────

interface CardModel {
  id: string;
  question: string;
  pick: Choice;
  label: string;
  headline: string;
  /** Full names under the short headline (only those that differ from it). */
  fullNames: string[];
  reason: string;
  /** The measured leans of the pair this answer is about; they decided nothing. */
  lean: string | null;
  /** The engine's warning that the frames behind this pick matched only partly. */
  hint: string | null;
  badges: string[];
  /** "Check before keeping" sentences from the chosen player (device card only): said once when every listed version
   *  has them, otherwise under the version they belong to. */
  limits: { shared: string[]; each: Array<{ name: string; limits: string[] }> };
  /** More than one version is listed (a tie). */
  tied: boolean;
  better: string | null;
  others: Array<{ key: string; name: string; short: string; readable: boolean; place: string; note: string; n: number }>;
  otherNote: string;
  word: string | null;
  pills: boolean;
  good: boolean;
}

function verdictBadge(verdict: string, word: string): string {
  if (verdict === "PLAYS_WELL") return `Plays well on your ${word}`;
  if (verdict === "PLAYS_DEGRADED") return `Plays with a loss on your ${word}`;
  if (verdict === "RISKY") return `May not play on your ${word}`;
  if (verdict === "WONT_PLAY") return `Will not play on your ${word}`;
  return `${verdictLabel(verdict)} on your ${word}`;
}

/** The claim and the caution come from one place (hdrClaim): a picture path that rests on weak evidence is said as
 *  "expected", never as "plays", so the card never says both "plays" and "not confirmed". */
function playSentence(row: PRow | undefined, word: string, player: string): string {
  if (row === undefined) return "";
  const { shown, confirmed } = hdrClaim({ verdict: row.verdict, hdr: row.hdr, issues: row.issues });
  if (row.verdict === "PLAYS_WELL") {
    if (shown === null) return `It plays well on your ${word} with ${player}`;
    return confirmed ? `${shown} plays on your ${word} with ${player}` : `Expected to show ${shown} on your ${word} with ${player} (not confirmed)`;
  }
  if (row.verdict === "PLAYS_DEGRADED") return `It plays on your ${word} with ${player}, but with some loss`;
  if (row.verdict === "RISKY") return `It may not play well on your ${word} with ${player}`;
  return `It will not play on your ${word} with ${player}`;
}

function detailsNote(record: unknown): string {
  const parts = [resolutionLabel(record), hdrBadge(record), ...objectAudioOf(record)].filter((x): x is string => x !== null && x !== "");
  return parts.length ? parts.join(", ") : "not known";
}

function QuickPlayback({ playback, record, conditions }: { playback: unknown; record: unknown; conditions: Conditions }) {
  const verdict = str(own(playback, "verdict")) ?? "unknown";
  const issues = own(playback, "issues");
  const { shown, aside } = splitBlocked(Array.isArray(issues) ? issues as Issue[] : [], verdict);
  const { issues: list, hdrNote } = foldIssues(shown);
  const asideList = asideLines(aside);
  const lines = playbackLines({ verdict, score: num(own(playback, "score")), score_range: Array.isArray(own(playback, "score_range")) ? own(playback, "score_range") as number[] : undefined,
    effective_hdr: str(own(playback, "effective_hdr")), effective_audio: str(own(playback, "effective_audio")), issues });
  const check = checkBeforeKeeping(playerLimits({ issues, verdict, effectiveAudio: str(own(playback, "effective_audio")), effectiveHdr: str(own(playback, "effective_hdr")), record,
    audioOutput: str(own(playback, "audio_output")) ?? conditions.audioOutput, language: conditions.language }));
  return <>
    <VerdictBadge verdict={verdict} evidence={blockingEvidence(verdict, str(own(playback, "evidence")), issues)} />
    <p>{lines.seen}</p>
    {lines.score !== null && <p>Playback rule score: {lines.score}</p>}
    {check !== null && <p>{check}</p>}
    {(list.length > 0 || hdrNote) && <ul className="suite-issues">
      {list.map((issue, i) => <li key={`${i}-${issue.code}`} data-severity={issue.severity}>{issueLine(issue)}</li>)}
      {hdrNote && <li data-severity="info">{hdrNote}</li>}
    </ul>}
    {asideList.length > 0 && <>
      <p className="suite-muted">{NOT_RELEVANT_TEXT}</p>
      <ul className="suite-issues suite-muted">{asideList.map((line, i) => <li key={i}>{line}</li>)}</ul>
    </>}
  </>;
}

/** The facts behind a Best overall order, in plain words. A fact that was not read says it is not known, never "false". */
function OverallFacts({ basis, record }: { basis: Obj | undefined; record: unknown }) {
  const known = own(basis, "known");
  const seen = own(basis, "observed");
  const k = (name: string) => own(known, name) === true;
  const width = num(own(seen, "width"));
  const bitrate = num(own(seen, "bitrate"));
  const hdr = own(seen, "hdr");
  const lossless = own(seen, "lossless_audio");
  const named = losslessTracks(record, languageName);
  const hasLossless = named.length > 0 || (Array.isArray(lossless) && lossless.some((t) => t === true));
  const parts = [
    k("width") && width !== null ? `${width} px wide` : "picture size could not be read",
    k("hdr") ? (Array.isArray(hdr) && hdr.length ? `HDR: ${hdr.map((h) => hdrWord(String(h))).join(", ")}` : "SDR") : "HDR type not confirmed",
    k("bitrate") && bitrate !== null ? (bitrateLabel(record, bitrate)?.text ?? noBitrateText(record)) : noBitrateText(record),
    k("lossless_audio") ? (hasLossless ? `lossless audio: ${named.length ? named.join(", ") : "yes"}` : "no lossless audio")
      : "not known whether any sound track is lossless",
  ];
  return <>{parts.join("; ")}</>;
}

/** What is not known, in plain words. A probe note ("only the start of the file was downloaded") belongs to the releases whose
 *  own record carries it, so one release never gets another release's history. Notes that no record carries stay with the group. */
function limitationLines(order: QuickOrder, name: (id: string) => string, recordOf: (id: string) => unknown): string[] {
  return order.groups.flatMap((g) => {
    const notesOf = (id: string): string[] => {
      const c = own(own(recordOf(id), "source"), "caveats");
      return Array.isArray(c) ? c.filter((x): x is string => typeof x === "string") : [];
    };
    const lines = new Map<string, string[]>();
    for (const raw of new Set(g.limitations)) {
      const holders = g.ids.filter((id) => notesOf(id).includes(raw));
      const owners = holders.length > 0 ? holders : g.ids;
      const text = plainLimitation(raw);
      lines.set(text, [...new Set([...(lines.get(text) ?? []), ...owners])]);
    }
    return [...lines.entries()].map(([text, ids]) => `${joinNames(ids.map(name))}: ${text}`);
  });
}

function QuickTable({ order, name, device, caption, recordOf, conditions }: {
  order: QuickOrder; name: (id: string) => string; device: boolean; caption: string; recordOf: (id: string) => unknown; conditions: Conditions;
}) {
  const shown = groupPlaces(order);
  const limitations = limitationLines(order, name, recordOf);
  return <>
    <div className="ui-table-wrap ui-table-fit-wrap">
      <table className="ui-table ui-table-fit" aria-label={caption}>
        <thead>
          <tr>
            <th scope="col">Version</th><th scope="col">Place</th>
            <th scope="col">{device ? "Playback on this player" : "Facts behind the order"}</th>
          </tr>
        </thead>
        <tbody>
          {order.groups.flatMap((g, gi) => g.ids.map((id) => <tr key={`${gi}-${id}`}>
            <td className="compare-name">{name(id)}</td>
            <td>{shown[gi].long}</td>
            <td>{device ? <QuickPlayback playback={own(own(g.basis, id), "playback")} record={recordOf(id)} conditions={conditions} />
              : <OverallFacts basis={own(g.basis, id) as Obj | undefined} record={recordOf(id)} />}</td>
          </tr>))}
        </tbody>
      </table>
    </div>
    {limitations.length > 0 && <ul className="compare-limits" aria-label={`Limits of ${caption}`}>
      {limitations.map((l, i) => <li key={i}>{l}</li>)}
    </ul>}
  </>;
}

function SettingsLine({ doc }: { doc: unknown }) {
  // Only whether owner settings were used; the nested settings file path is never shown.
  const settings = own(doc, "settings");
  if (!isObj(settings)) return null;
  const applied = num(settings.applied_count) ?? 0;
  return <p className="compare-muted">{settings.loaded === true
    ? `Your owner settings were used for this run${applied ? ` (${applied} rule change(s) applied)` : ""}.`
    : "No owner settings file was loaded, so the device's standard rules were used."}</p>;
}

/** The "Check before keeping" lines of an answer card. */
function limitLines(limits: CardModel["limits"], tied: boolean): string[] {
  const named = limits.each.filter((e) => e.limits.length > 0);
  const join = (l: string[]) => `${l.join(". ")}.`;
  if (limits.shared.length === 0 && named.length === 0) return [];
  if (!tied && named.length === 0) return [checkBeforeKeeping(limits.shared) as string];
  return [
    limits.shared.length > 0 ? `Check before keeping (every version listed): ${join(limits.shared)}` : "Check before keeping:",
    ...named.map((e) => `${e.name}: ${join(e.limits)}`),
  ];
}

function AnswerCard({ model, first }: { model: CardModel; first: boolean }) {
  const { pick } = model;
  const lines = limitLines(model.limits, model.tied);
  return <section className="compare-question" aria-label={model.question}>
    <p className="compare-question-title">{model.question}</p>
    <div className={`ui-card compare-card${model.good ? " compare-winner" : ""}`}>
      <div className="compare-kicker">{model.label}</div>
      <h2 className="ui-card-title compare-keep" id={first ? "compare-answer-title" : undefined} tabIndex={first ? -1 : undefined}>
        {model.headline}
      </h2>
      {model.fullNames.map((n) => <p key={n} className="compare-fullname">{n}</p>)}
      <p className="compare-reason">{model.reason}</p>
      {model.hint !== null && <Notice>{model.hint}</Notice>}
      {model.lean !== null && <p className="compare-muted">{model.lean}</p>}
      {model.word !== null && <p className="compare-confidence">Confidence: {model.word}{Object.hasOwn(WORD_MEANING, model.word) ? ` (${WORD_MEANING[model.word]})` : ""}</p>}
      {model.badges.length > 0 && <ul className="compare-pills compare-badges" aria-label="Facts about this version">
        {model.badges.map((b) => <li key={b} className="pill compare-badge">{b}</li>)}
      </ul>}
      {lines.length > 0 && <Notice>{lines.map((l, i) => <span key={i}>{i > 0 && <br />}{l}</span>)}</Notice>}
      {model.better !== null && <div className="compare-better">{model.better}</div>}
      {model.pills && <ul className="compare-pills compare-places" aria-label="Order of the other versions">
        {model.others.filter((o) => o.readable).map((o) => <li key={o.key} className="pill compare-badge"><strong>{o.place}</strong>{" "}{o.short}</li>)}
      </ul>}
      {model.others.length > 0 && <div className="ui-table-wrap ui-table-fit-wrap">
        <table className="ui-table ui-table-fit" aria-label={`${model.question}: other versions`}>
          <thead>
            <tr><th scope="col">{pick.state === "winner" ? "Other versions" : "Versions"}</th><th scope="col">Place</th>
              <th scope="col">{model.otherNote}</th></tr>
          </thead>
          <tbody>
            {model.others.map((o) => <tr key={o.key}>
              <td className="compare-name">{o.name}</td><td>{o.place}</td><td className="compare-note">{o.note}</td>
            </tr>)}
          </tbody>
        </table>
      </div>}
    </div>
  </section>;
}

/** The answer-first view of one backend RunResult. Quick is never cast as a rank document: the discriminator is
 *  the result's measurement. Only the requested answers appear. When only unreadable versions are missing, the best
 *  of the readable ones is named and labelled as such; a winner is never claimed when the readable ones cannot be ordered. */
export function ComparisonResult({ result, devices }: { result: RunResult; devices: DevicesDocument | null }) {
  const r = result.request;
  const quick = result.measurement === "metadata";
  const { list: versions, names, shorts, byFile } = versionsOf(result);
  const nameOf = (id: string) => shorts.get(id) ?? names.get(id) ?? id;
  const fullOf = (id: string) => names.get(id) ?? id;
  const cov = result.coverage;
  const settingsChanged = result.failures.some((f) => f.kind === "settings_changed");
  const onlySettingsChanged = result.snapshot.stage === "error" && result.failures.length > 0
    && result.failures.every((f) => f.kind === "settings_changed");
  // The app refused to start the picture comparison: nothing is broken and nothing is partial.
  const noSpace = result.failures.some((f) => f.kind === "disk_space" && f.candidate_id === null);
  const stageOk = result.snapshot.stage === "done" || onlySettingsChanged;
  const word = deviceWord(r.device);
  const player = playerLabel(devices, r.device, r.primary_player);
  const key = `${r.device}/${r.primary_player}`;
  const wantsOverall = r.results !== "device";
  const wantsDevice = r.results !== "overall";
  const quickDoc = quick && result.device !== null ? result.device as QuickDocument : null;
  const rankDevice = !quick && result.device !== null ? result.device as RankAnswer : null;
  const quickPrimary = quickDoc !== null ? own(quickDoc.devices, key) as QuickOrder | undefined : undefined;
  const rankPrimary = rankDevice !== null ? own(rankDevice.devices, key) as RankDevice | undefined : undefined;
  const factsById = new Map(result.facts.map((f) => [f.id, f as unknown]));
  const gate = gateReason(result, stageOk, !quick);
  const recordOf = (id: string) => factsById.get(id);
  const ctx = { nameOf, recordOf };
  const conditions: Conditions = { audioOutput: result.snapshot.conditions.audio_output ?? r.audio_output, language: languageName(result.snapshot.conditions.lang) };

  // Other players on the chosen device (for the "Even better in" line and the players list).
  const alternatives: PlayerView[] = [];
  let primaryView: PlayerView | null = null;
  if (quickDoc !== null) {
    if (quickPrimary !== undefined) primaryView = quickView(quickPrimary, key, player);
    for (const alt of quickDoc.alternatives) {
      if (alt.device === r.device && alt.player !== r.primary_player) {
        alternatives.push(quickView(alt.order, `${alt.device}/${alt.player}`, playerLabel(devices, alt.device, alt.player)));
      }
    }
  } else if (rankDevice !== null) {
    if (rankPrimary !== undefined) primaryView = fullView(rankPrimary, key, player, rankDevice);
    for (const [k, d] of Object.entries(rankDevice.devices)) {
      if (k !== key && k.startsWith(`${r.device}/`)) alternatives.push(fullView(d, k, playerLabel(devices, r.device, k.slice(k.indexOf("/") + 1)), rankDevice));
    }
  }

  function card(kind: "overall" | "device"): CardModel {
    const device = kind === "device";
    const question = device ? `Best for your ${word}` : "Best overall";
    const base = { id: kind, question, fullNames: [] as string[], others: [] as CardModel["others"], badges: [] as string[], limits: { shared: [], each: [] } as CardModel["limits"], tied: false, lean: null, hint: null, better: null, word: null, pills: false, good: false, otherNote: device ? `On your ${word}` : "Details" };
    const missing = device ? result.device === null : result.overall === null;
    if (missing) {
      return { ...base, pick: empty(result.snapshot.stage === "cancelled" ? "You cancelled this run." : "The run stopped before this answer was ready."), label: "No answer yet", headline: "No winner",
        reason: device && settingsChanged ? SETTINGS_TEXT : result.snapshot.stage === "cancelled" ? "You cancelled this run."
          : noSpace ? "There was not enough free space for this comparison, so it did not start." : "The run stopped before this answer was ready. Run it again to get one." };
    }
    let pick: Choice;
    if (!device) {
      pick = quick ? quickPick(result.overall as QuickOrder, gate, null, ctx) : fullOverallPick(result.overall as RankAnswer, gate);
    } else if (quickDoc !== null) {
      pick = quickPick(quickPrimary, gate, word, ctx);
    } else {
      pick = fullDevicePick(rankPrimary, rankDevice as RankAnswer, gate, word);
    }
    const view = device ? primaryView : null;
    const winner = pick.state === "winner" ? pick.ids[0] : null;
    const record = winner !== null ? factsById.get(winner) : undefined;
    const readableCount = cov.readable;
    const bestOf = cov.readable < cov.submitted;
    const blocked = device && pick.state === "none" && pick.blocked === true && stageOk;
    const label = pick.state === "winner" ? (bestOf ? `Best of the ${readableCount} versions that could be read` : "Keep this one")
      : pick.unclear !== undefined ? "The pictures did not decide" : pick.state === "tie" ? "No single winner" : blocked ? "No version will play" : "No answer yet";
    const headline = pick.state === "winner" ? nameOf(pick.ids[0])
      : pick.unclear !== undefined ? `No clear winner: ${joinNames(pick.ids.map(nameOf))}` : pick.state === "tie" ? `Tie: ${joinNames(pick.ids.map(nameOf))}` : blocked ? "No playable version" : "No winner";
    const fullNames = pick.state === "none" ? [] : pick.ids.filter((id) => fullOf(id) !== nameOf(id)).map(fullOf);

    // One reason sentence.
    let reason: string;
    if (pick.state === "none") reason = blocked ? `${pick.noneReason ?? ""} ${blockedCause(view?.rows ?? new Map())}`.trim() : pick.noneReason ?? "";
    else if (pick.unclear !== undefined) {
      const sizes = pick.ids.map((id) => num(own(own(factsById.get(id), "container"), "size_bytes")));
      reason = `${unclearText(pick.unclear, pick.ids.map(nameOf), sizes)}${device ? ` Playback on your ${word} does not separate them either.` : ""}`;
    } else if (pick.state === "tie") reason = device ? `These versions rank equally on your ${word}.` : "These versions rank equally, so any of them is fine.";
    else {
      const second = [...pick.places.entries()].find(([, p]) => p.n === 2)?.[0];
      const rankDoc = (device ? rankDevice : result.overall) as RankAnswer | null;
      const winnerRow = rankDoc?.quality?.find((q) => q.id === winner);
      const secondLabel = second !== undefined ? rankDoc?.quality?.find((q) => q.id === second)?.label : undefined;
      const enginePref = winnerRow?.preferences?.find((p) => p.preferred && p.other === secondLabel);
      const rows = device ? rankPrimary?.ranking : rankDoc?.quality;
      const [mine, theirs] = [rows?.find((x) => x.id === winner), rows?.find((x) => x.id === second)];
      // A preference is only named when it put the file first (orderCause, the same check the opened lists use).
      const split = device && !quick && playbackSplits(mine, theirs);
      const byPreference = rows !== undefined && mine !== undefined && theirs !== undefined && orderCause(rows, mine, theirs).by === "preference";
      const engineRule = byPreference ? enginePref?.rule ?? null : null;
      const evenWith = secondLabel !== undefined && (winnerRow?.even_with ?? []).includes(secondLabel);
      const basis: PictureBasis | null = pictureBasis(enginePref?.picture) ?? (evenWith ? "even" : null);
      const otherText = second !== undefined ? nameOf(second) : "the next one";
      // C1: the engine's own decision for the pair sets the confidence word and the picture clause, never the share gap alone.
      // A format rule (Dolby Vision over SDR) is named with what the measured pictures said; it is never "the best picture".
      const ruled = quick || winner === null ? null : formatRule(device ? rankPrimary?.ranking : rankDoc?.quality, winner, second, nameOf);
      if (!quick && ruled?.second) pick = { ...pick, confidence: RULE_WORD };
      else if (!quick && (basis === "even" || basis === "uncertain")) pick = { ...pick, confidence: NO_LEAD_WORD };
      else if (!quick && basis === "same") pick = { ...pick, confidence: "same picture" };
      const byPlayback = device && second !== undefined && ((split && (ruled?.second === true || pick.confidence !== "same picture"))
        || ((pick.overByPlayback ?? []).includes(second) && !ruled?.second));
      if (byPlayback) pick = { ...pick, confidence: `better playback on your ${word}` };
      const sizeOf = (id: string | null | undefined) => num(own(own(id != null ? factsById.get(id) : undefined, "container"), "size_bytes"));
      const why = quick || engineRule !== null ? null
        : samePictureWhy(mine, theirs, [sizeOf(winner), sizeOf(second)], device ? word : null);
      const equalText = quick || byPlayback || ruled?.second ? null : equalPictureText(pick.confidence, otherText, record, second !== undefined ? factsById.get(second) : undefined, engineRule, basis, why, mine?.order_basis === undefined);
      const ruleEdge = ruled !== null ? `it was chosen over ${ruled.other} ${ruled.clause}` : null;
      const onDevice = device && rankPrimary !== undefined ? { d: rankPrimary, word } : null;
      const level = quick || winner === null ? null : levelReason(rankDoc, winner, onDevice, nameOf);
      const betterHdr = pick.edge !== null && pick.edge.startsWith("better HDR");
      const lead = quick && device && quickPrimary !== undefined && winner !== null && !betterHdr ? playbackLead(quickPrimary, winner, nameOf, word) : null;
      const edge = quick ? lead ?? (pick.edge !== null ? `it has ${pick.edge}` : null)
        : ruled?.second && !byPlayback ? ruleEdge
        : byPlayback ? `playback on your ${word} decided between it and ${otherText}${pictureLevel(rankDevice as RankAnswer, pick.ids[0], second as string) ? ", because the pictures did not" : ""}`
        : equalText !== null ? (basis === "even" ? `it has no overall picture lead over ${otherText}` : basis === "uncertain" ? `it has a picture that could not be separated from ${otherText}`
          : pick.confidence === "same picture" ? `its picture is the same as ${otherText}${equalText.slice(`Same picture as ${otherText}`.length).replace(", so either is fine", "")}` : `it has a picture score close to ${otherText}`)
          : ruleEdge !== null ? ruleEdge
          : device && view !== null && rankPrimary?.ranking.find((x) => x.id === winner)?.quality_rank !== 1
            ? `it plays better on your ${word}` : level ?? "it has the best picture in the comparison";
      const play = device && view !== null ? playSentence(view.rows.get(pick.ids[0]), word, shortPlayer(player)) : "";
      if (play !== "") reason = `${play}${edge ? `, and ${edge}` : ""}.`;
      else if (quick) reason = edge ? `It ranks first on the file details: ${edge}.` : "It ranks first on the file details.";
      else if (ruled !== null && (ruled.second || equalText === null)) reason = `Chosen over ${ruled.other} ${ruled.clause}.`;
      else reason = equalText !== null ? `${equalText}.`
        : level !== null ? `${level.charAt(0).toUpperCase()}${level.slice(1)}.` : "It has the best picture in the measured comparison.";
      reason = firstSentence(reason);
    }

    const badges: string[] = [];
    let limits: CardModel["limits"] = { shared: [], each: [] };
    if (device && view !== null && (pick.state === "winner" || pick.state === "tie")) {
      limits = sharedLimits(pick.ids.flatMap((id) => {
        const r1 = view.rows.get(id);
        return r1 === undefined ? [] : [{ name: nameOf(id), limits: playerLimits({ issues: r1.issues, verdict: r1.verdict, effectiveAudio: r1.audio,
          effectiveHdr: r1.hdr, record: factsById.get(id), audioOutput: r1.audioOutput ?? conditions.audioOutput, language: conditions.language }) }];
      }));
    }
    if (record !== undefined) {
      const row = view?.rows.get(pick.ids[0]);
      if (row !== undefined) badges.push(verdictBadge(row.verdict, word));
      if (!device) {
        // Best overall: what the file contains
        const hdr = hdrBadge(record); if (hdr !== null) badges.push(hdr);
        badges.push(...objectAudioOf(record));
      } else if (row !== undefined && row.verdict !== "WONT_PLAY") {
        // Best for your device: what the chosen player will show, not what the file holds
        const seen = hdrSeen({ verdict: row.verdict, hdr: row.hdr, issues: row.issues }); if (seen !== null) badges.push(seen);
        const sound = playerAudioBadge(row.audio); if (sound !== null) badges.push(sound);
      }
      const res = resolutionLabel(record); if (res !== null) badges.push(res);
    }
    if (quick && pick.state === "winner") badges.push("Estimate from file details");

    // The other versions, in order.
    const winnerSet = new Set(pick.state === "none" ? [] : pick.ids);
    const others = versions.filter((v) => v.id === null || !winnerSet.has(v.id)).map((v, i) => {
      const p = v.id !== null ? pick.places.get(v.id) : undefined;
      const row = v.id !== null ? view?.rows.get(v.id) : undefined;
      const note = !v.readable ? (v.reason ?? "")
        : device ? (row !== undefined ? `${verdictLabel(row.verdict)}${row.hdr && row.verdict !== "WONT_PLAY" ? `, ${hdrSeen({ verdict: row.verdict, hdr: row.hdr, issues: row.issues }, true)}` : ""}` : "not known")
          : detailsNote(v.id !== null ? factsById.get(v.id) : undefined);
      return { key: `${v.id ?? "x"}-${i}`, name: v.title, short: v.short, readable: v.readable, place: v.readable ? (p?.text ?? "Not compared") : "Not compared", note, n: v.readable ? (p?.n ?? 95) : 99 };
    }).sort((a, b) => a.n - b.n);

    const better = device && winner !== null && view !== null ? betterPlayerLine(view, alternatives, winner, nameOf) : null;
    // The lean of the pair the answer is about: the winner and second place, or two files without a clear winner.
    const about = pick.state === "winner" ? [pick.ids[0], [...pick.places.entries()].find(([, p]) => p.n === 2)?.[0]] : pick.unclear !== undefined ? pick.ids : [];
    const note = (result.pair_notes ?? []).find((n) => n.ids !== null && about.length === 2 && n.ids.every((id) => about.includes(id)));
    const lean = note?.ids != null && !(device && wantsOverall) ? leanSummary(note, [nameOf(note.ids[0]), nameOf(note.ids[1])]) : null;
    const hint = quick || winner === null ? null : partlyMatched(device ? rankPrimary?.ranking : (result.overall as RankAnswer).quality, winner, nameOf);
    const word2 = pick.state === "winner" || pick.state === "tie" ? pick.confidence : null;
    return {
      ...base, pick, label, headline, fullNames, reason, lean, hint, badges, limits, tied: pick.state === "tie", better, others, word: word2,
      pills: pick.state === "winner" && others.filter((o) => o.readable).length >= 2,
      good: pick.state === "winner",
    };
  }

  const cards: CardModel[] = [];
  if (wantsOverall) cards.push(card("overall"));
  if (wantsDevice) cards.push(card("device"));

  // The short answer above the cards, from the same answers: the chosen device decides when there is one.
  const main = cards[cards.length - 1];
  const others = (result.other_devices ?? []).flatMap((o): ShortDevice[] => {
    const at = `${o.device}/${o.primary_player}`, answered = own(o.answer.devices, at);
    if (answered === undefined) return [];
    const w = deviceWord(o.device);
    return [quick ? { word: w, chosen: false, pick: quickPick(answered as QuickOrder, gate, w, ctx), rows: quickRows(answered as QuickOrder) }
      : { word: w, chosen: false, pick: fullDevicePick(answered as RankDevice, o.answer as RankAnswer, gate, w), rows: fullView(answered as RankDevice, at, "", o.answer as RankAnswer).rows }];
  });
  const chosen: ShortDevice[] = wantsDevice && primaryView !== null ? [{ word, chosen: true, pick: main.pick, rows: primaryView.rows }] : [];
  const DEVICE_ORDER = ["TV", "laptop", "tablet"];
  const short = result.overall === null && result.device === null ? null : shortAnswer({
    quick, forDevice: wantsDevice, magnets: r.input_kind === "magnets", recordOf, pick: main.pick, reason: main.reason, confidence: main.word, language: conditions.language,
    versions: versions.map((v, i) => ({ id: v.id, name: v.short, readable: v.readable, reason: v.reason, size: candidateSize(result, i) })),
    devices: [...chosen, ...others].sort((a, b) => DEVICE_ORDER.indexOf(a.word) - DEVICE_ORDER.indexOf(b.word)),
    players: alternatives.map((v) => ({ name: shortPlayer(v.label), top: v.top })),
    doc: quick ? null : (result.overall ?? result.device) as RankAnswer | null, areas: result.pair_areas ?? [], sizes: result.size_checks ?? [],
    shorter: result.shorter, subtitleFiles: result.subtitle_files, bestOfBoth: result.best_of_both,
    different: result.failures.flatMap((f) => (f.kind === "different_pictures" && f.ids !== undefined ? [f.ids] : [])),
  });

  // A card with another first file does not say "Keep this one" under an answer that keeps a different file, or none.
  if (short !== null) for (const m of cards) if (m.pick.state === "winner" && m.pick.ids[0] !== short.keep) m.label = "First for this question";

  // Problems that are not about one unreadable version (those sit in the card).
  const problems: ReactNode[] = [];
  if (result.snapshot.stage === "cancelled") problems.push("This run was cancelled; anything shown is partial.");
  const onlyDifferent = result.failures.length > 0 && result.failures.every((f) => f.kind === "different_pictures");
  if (result.snapshot.stage === "error" && !noSpace && !onlyDifferent) {
    problems.push(onlySettingsChanged && result.overall !== null
      ? "The Best overall answer is complete; only the device answer was withheld."
      : "This run stopped with a problem; anything shown is partial.");
  }
  const said = new Set<string>(versions.filter((v) => !v.readable).map((v) => v.reason ?? ""));
  for (const f of result.failures) {
    if (f.kind !== "settings_changed" && f.candidate_id === null) {
      // The same failure can be recorded at two stages (reading facts, then the quick estimate): say it once.
      const text = plainReason(f.message);
      if (said.has(text)) continue;
      said.add(text);
      problems.push(f.kind === "disk_space" || f.kind === "different_pictures" ? text : `${text} (${STAGE_NAMES[f.stage] ?? f.stage})`);
      continue;
    }
    if (f.kind === "settings_changed") problems.push("Your settings or the device rules changed during the run, so no device ranking was made. The finished picture comparisons were kept. Run it again to use the new rules.");
  }

  const p = result.provenance;
  const rules = Object.entries(p.rules_versions);
  const versionTitles = versions.map((v) => v.title);
  const scoreDoc = !quick ? (result.overall ?? result.device) as RankAnswer | null : null;
  const players = [primaryView, ...alternatives].filter((v): v is PlayerView => v !== null);

  return <div className="compare-result">
    {short !== null && <ShortAnswer model={short}>
      {result.best_of_both !== undefined && stageOk && <BestOfBoth runId={result.run_id} offer={result.best_of_both} language={conditions.language ?? ""}
        nameOf={(id) => versions.find((v) => v.id === id)?.short ?? "this version"} sizeOf={(id) => { const i = versions.findIndex((v) => v.id === id); return i < 0 ? null : candidateSize(result, i); }} />}
    </ShortAnswer>}
    <section className="compare-cards" aria-label="Answer">
      {cards.map((m, i) => <AnswerCard key={m.id} model={m} first={i === 0 && short === null} />)}
    </section>

    {problems.length > 0 && <section aria-label="What is missing" className="compare-problems-list">
      {problems.map((t, i) => <Notice key={i}>{t}</Notice>)}
    </section>}

    <div className="compare-details">
      <Disclosure summary="File details"><FactsTable records={result.facts as unknown as ScoreRecord[]} names={names} /></Disclosure>

      {wantsDevice && result.device !== null && <Disclosure summary={`Every player on your ${word}`}>
        {quickDoc !== null ? <>
          <SettingsLine doc={quickDoc} />
          {players.map((v, i) => {
            const order = i === 0 ? quickPrimary : quickDoc.alternatives.find((a) => `${a.device}/${a.player}` === v.key)?.order;
            return order === undefined ? null : <section key={v.key} aria-label={`${i === 0 ? "Your player" : "Alternative player"}: ${v.label}`} className="compare-player">
              <p className="compare-label">{i === 0 ? "Your player" : "Alternative player"}: {v.label}</p>
              <QuickTable order={order} name={nameOf} device caption={`Playback estimate for ${v.label}`} recordOf={recordOf} conditions={conditions} />
            </section>;
          })}
        </> : rankDevice !== null && <>
          <SettingsLine doc={rankDevice} />
          <RankResult doc={rankDevice} devices={devices} showOverall={false} showNotices={false} unified selectedPlayer={key} recordOf={recordOf} audioOutput={conditions.audioOutput} language={conditions.language} names={names} />
        </>}
      </Disclosure>}

      {(result.pair_notes ?? []).length > 0 && <Disclosure summary="More about the picture checks">
        <PairNotes notes={result.pair_notes ?? []} nameOf={nameOf} />
      </Disclosure>}

      <Disclosure summary="Reports"><ReportPanel reports={result.reports} versions={versionTitles} shortByFile={byFile} shortById={shorts} /></Disclosure>

      <Disclosure summary="How this answer was made">
        <ul className="compare-plain-list">
          <li>{quick ? "File details only. The picture was not measured." : "Measured picture comparison of every pair of the versions that could be read."}</li>
          <li>{cov.readable} of {cov.submitted} versions could be read.</li>
          <li>{cov.expected_pairs > 0 && cov.readable > 1 ? `${cov.completed_pairs} of ${(cov.readable * (cov.readable - 1)) / 2} pairs compared`
            : "No picture pairs were needed (Quick reads file details only)."}</li>
          <li>Stages finished: {result.completed_stages.join(", ") || "none"}</li>
          <li>Made with comparison engine version {p.tool_version ?? "unknown"} (picture engine {p.engine_tag ?? "unknown"}, facts version {p.facts_version ?? "unknown"})</li>
          <li>Device rules: {rules.length ? rules.map(([k, v]) => `${k}: ${v}`).join(", ") : "none used"}</li>
          {result.estimate !== null && <li>{estimateText(result.estimate)}</li>}
          <li>Facts digest: {p.records_digest ?? "none"}</li>
          <li>Settings digest: {p.settings_digest ?? "none (no owner settings file)"}</li>
          <li>App build: {p.build_id ?? "not recorded"}</li>
        </ul>
        <p className="compare-label">Evidence</p>
        <p className="compare-muted">{EVIDENCE_LEGEND_TEXT}</p>
        {quick && result.overall !== null && <>
          <p className="compare-label">Facts behind the Best overall order</p>
          <QuickTable order={result.overall as QuickOrder} name={nameOf} device={false} caption="Best overall estimate" recordOf={recordOf} conditions={conditions} />
        </>}
        {scoreDoc !== null && <>
          <p className="compare-label">Ranking shares</p>
          <p className="compare-muted">{scoreDoc.share_scale?.quality_score
            ?? "A ranking share is relative to this set of files (50 is even). It is not a picture grade and cannot be compared with another run."}</p>
          <RankResult doc={{ ...scoreDoc, devices: {} }} devices={devices} unified recordOf={recordOf} names={names} />
        </>}
      </Disclosure>
    </div>
  </div>;
}
