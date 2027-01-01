import {
  bestHdrRank, hasUnlabelledSound, hdrBadge, hdrClaim, hdrSeen, losslessTracks, losslessVerified, noLongDashes, objectAudioOf, subtitlesPartly, pictureBasis, resolutionLabel, trackLines,
} from "../suite/verdict";
import { languageName, sizeText } from "../ui";
import type { BestOfBothOffer, PairAreas, QuickOrder, RankAnswer, Shorter, SizeCheck } from "./types";

// The short answer on top of a result: what to keep, what to delete and what the difference is, in plain words. It decides
// nothing itself. The order, the "same picture" groups, the playback and the area scores are the ones the cards below show.

export interface ShortPick { state: "winner" | "tie" | "none"; ids: string[]; places: Map<string, { text: string; n: number }>; blocked?: boolean }
export interface PlayRow { verdict: string; score: number | null; hdr: string | null; issues: unknown }
export interface ShortVersion { id: string | null; name: string; readable: boolean; reason: string | null; size: number | null }
/** One device's own answer. `word` is "TV", "laptop" or "tablet". */
export interface ShortDevice { word: string; chosen: boolean; pick: ShortPick; rows: Map<string, PlayRow> }
export interface ShortInput {
  quick: boolean;
  /** A device was asked for (even when its answer is missing). */
  forDevice: boolean;
  magnets: boolean;
  versions: ShortVersion[];
  recordOf: (id: string) => unknown;
  /** The answer that decides what to keep: the chosen device's, or Best overall when no device was asked for. */
  pick: ShortPick;
  /** The reason sentence of that answer's card. */
  reason: string;
  confidence: string | null;
  /** The preferred sound language of the run, as a word. */
  language: string | null;
  /** In the fixed order TV, laptop, tablet; empty for a Best overall run. */
  devices: ShortDevice[];
  /** The other players of the chosen device: the short name and the files each one puts first. */
  players: Array<{ name: string; top: string[] }>;
  /** The measured picture order; null for an estimate. */
  doc: RankAnswer | null;
  areas: PairAreas[];
  sizes: SizeCheck[];
  /** Pairs that were refused because the two files share no picture (another film, or another cut). */
  different?: string[][];
  /** Which file is clearly shorter than which: another version of the film, or a part is missing. */
  shorter?: Shorter[];
  /** Subtitle files next to a film. */
  subtitleFiles?: Array<{ id: string; names: string[] }>;
  /** The best picture and a clearly better sound are in two files. */
  bestOfBoth?: BestOfBothOffer;
}

export type Tone = "keep" | "backup" | "delete" | "unsure";
export interface ShortRow { key: string; tone: Tone; badge: string; name: string; why: string; size: string }
export interface AreaBar { label: string; values: [number, number]; better: 0 | 1 | null; word: string }
export interface ShortAnswerModel {
  sure: boolean;
  /** The file the answer keeps; null when there is no single answer. */
  keep: string | null;
  headline: string;
  lead: string;
  note: string | null;
  /** Is the bigger file worth its size? Null when that was not checked. */
  size: string | null;
  /** Said when the kept file's own subtitles do not show on the chosen device. */
  subtitles: string | null;
  /** Facts that explain a measurement or warn about the kept file, one sentence each. */
  remarks: string[];
  /** The kept file and the ones with the same picture; drawn as one group when there is more than one. */
  same: ShortRow[];
  rows: ShortRow[];
  /** Two files side by side: [what, first, second, difference]. */
  pair: { names: [string, string]; rows: Array<{ what: string; cells: [string, string]; diff: string; tone: "good" | "same" | "warn" }> } | null;
  /** Three or more: which file is best for what. */
  best: Array<{ what: string; file: string; why: string }>;
  bars: Array<{ names: [string, string]; areas: AreaBar[] }>;
  foot: string[];
}

type Obj = Record<string, unknown>;
const isObj = (v: unknown): v is Obj => v !== null && typeof v === "object" && !Array.isArray(v);
const own = (v: unknown, k: string): unknown => (isObj(v) && Object.prototype.hasOwnProperty.call(v, k) ? v[k] : undefined);
const upper = (s: string): string => (s === "" ? s : s[0].toUpperCase() + s.slice(1));
const lower = (s: string): string => (s === "" ? s : s[0].toLowerCase() + s.slice(1));
const list = (words: string[], last = "and"): string => (words.length < 2 ? words.join("") : `${words.slice(0, -1).join(", ")} ${last} ${words[words.length - 1]}`);
const plural = (n: number, word: string): string => `${n} ${word}${n === 1 ? "" : "s"}`;

/** The picture areas of a report in everyday words. */
const AREA_WORDS: Record<string, string> = {
  compression_damage: "Compression marks", texture_preservation: "Fine texture", detail_preservation: "Fine detail",
  hdr_fidelity: "Light and dark areas", noise_handling: "Noise and grain", perceptual_quality: "Overall look",
  motion_integrity: "Motion", color_stability: "Colour strength", information_preservation: "Format (from labels)",
};
const areaWord = (key: string): string => (Object.hasOwn(AREA_WORDS, key) ? AREA_WORDS[key] : upper(key.replace(/_/g, " ")));

/** Name without its file type, unless two versions would then read the same. */
function plainNames(versions: ShortVersion[]): Map<string, string> {
  const bare = versions.map((v) => v.name.replace(/ \([A-Z0-9]{2,5}\)$/, ""));
  return new Map(versions.flatMap((v, i) => (v.id === null ? [] : [[v.id, bare.filter((b) => b.toLowerCase() === bare[i].toLowerCase()).length > 1 ? v.name : bare[i]] as [string, string]])));
}

// ── what the files hold ──────────────────────────────────────────────────────────

const isSdr = (record: unknown): boolean => hdrBadge(record) === "SDR";
const pictureText = (record: unknown): string => [resolutionLabel(record), hdrBadge(record)].filter(Boolean).join(", ") || "Not known";
const LAYOUT: Record<string, string> = { "1 channels": "mono", "2 channels": "stereo", "6 channels": "5.1", "7 channels": "6.1", "8 channels": "7.1" };

/** Lossless sound that is worth naming. A stereo lossless track next to a surround or lossy track in the same language is a copy
 * made from that one: bigger, but not better. */
export function realLossless(record: unknown): boolean {
  const tracks = own(record, "audio");
  if (!Array.isArray(tracks)) return false;
  const channels = (t: unknown): number => { const n = own(t, "channels"); return typeof n === "number" ? n : 0; };
  return tracks.some((t) => own(t, "lossless") === true && !(channels(t) > 0 && channels(t) <= 2
    && tracks.some((o) => o !== t && own(o, "lang") === own(t, "lang") && (own(o, "lossless") !== true || channels(o) > 2))));
}
/** What the first file's sound has that the other's does not, in words, or null. */
export function soundEdge(record: unknown, other: unknown): string | null {
  const [a, b] = [soundOf(record), soundOf(other)];
  if (a === null || b === null || (b.lossless && !a.lossless)) return null;
  const more = [a.lossless && !b.lossless ? a.losslessWord : "", list(a.object.filter((o) => !b.object.includes(o)))].filter(Boolean);
  return more.length > 0 ? list(more) : null;
}
/** The file was read and holds no sound track at all. */
const silent = (record: unknown): boolean => { const a = own(record, "audio"); return Array.isArray(a) && a.length === 0; };

interface Sound { types: string[]; langs: string[]; /** Some track has no language label. */ unlabelled: boolean; tracks: number; lossless: boolean; /** "lossless sound", or only listed as lossless when the whole file was not read. */ losslessWord: string; object: string[] }
function soundOf(record: unknown): Sound | null {
  const lines = trackLines(record, languageName);
  if (lines.length === 0) return null;
  const split = lines.map((t) => { const at = t.text.lastIndexOf(", "); return { type: t.text.slice(0, at).replace(/\d+ channels$/, (c) => LAYOUT[c] ?? c), lang: t.text.slice(at + 2) }; });
  return {
    types: [...new Set(split.map((s) => s.type))], langs: [...new Set(split.map((s) => s.lang))].filter((l) => l !== "language not labelled"), unlabelled: split.some((s) => s.lang === "language not labelled"),
    tracks: lines.reduce((n, t) => n + t.count, 0), lossless: losslessTracks(record, languageName).length > 0 && realLossless(record), losslessWord: losslessVerified(record) ? "lossless sound" : "sound listed as lossless", object: objectAudioOf(record),
  };
}
const typeText = (s: Sound): string => `${s.types.length > 2 ? `${s.types.slice(0, 2).join(", ")} and more` : list(s.types)}${s.object.length > 0 ? ` with ${list(s.object)}` : ""}`;
/** The tracks in one language, each with its bitrate: two files with the same list have the same sound for the owner. */
const tracksIn = (record: unknown, language: string | null): string[] => {
  const a = own(record, "audio");
  if (!Array.isArray(a) || language === null) return [];
  return a.filter((t) => { const l = own(t, "lang"); return typeof l === "string" && l !== "" && languageName(l) === language; })
    .map((t) => [own(t, "codec"), own(t, "profile"), own(t, "channels"), own(t, "bitrate_kbps")].join("|")).sort();
};
const soundText = (s: Sound | null): string => (s === null ? "Not known"
  : [typeText(s), plural(s.tracks, "track"), s.langs.length > 3 ? `${s.langs.length} languages` : list(s.langs)].filter(Boolean).join(", "));
const sameSet = (a: string[], b: string[]): boolean => a.length === b.length && a.every((x) => b.includes(x));
const subtitlesOf = (record: unknown): number | null => { const s = own(record, "subtitles"); return Array.isArray(s) ? s.length : null; };
const subtitlesHidden = (row: PlayRow | undefined): boolean => Array.isArray(row?.issues) && row.issues.some((i) => own(i, "code") === "no_usable_subtitles");

/** The device plays no sound track in the wanted language. */
const silentIn = (row: PlayRow | undefined): boolean => row !== undefined && row.verdict !== "WONT_PLAY" && Array.isArray(row.issues) && row.issues.some((i) => own(i, "code") === "audio_language_mismatch");

const PLAY_WORDS: Record<string, string> = { PLAYS_WELL: "Plays well", PLAYS_DEGRADED: "Plays with some loss", RISKY: "May not play well", WONT_PLAY: "Will not play" };
const VERDICTS = Object.keys(PLAY_WORDS);
const playText = (row: PlayRow | undefined, language: string | null, record: unknown): string => {
  if (row === undefined) return "Not known";
  const seen = row.verdict === "WONT_PLAY" ? null : hdrSeen(row);
  return [PLAY_WORDS[row.verdict] ?? "Not known", silentIn(row) ? (hasUnlabelledSound(record) ? `${language ?? "language"} not confirmed` : `no ${language ?? "matching"} sound track`) : "", seen].filter(Boolean).join(", ");
};

// ── how two files relate ──────────────────────────────────────────────────────────

type Relation = "cut" | "same" | "partly" | "uncertain" | "even" | "sdr" | "rule" | "clear" | "some" | "near" | "behind" | "format" | "unmeasured";
/** The two files are clearly not the same length: how many seconds `other` runs longer (negative: shorter) than `keep`. */
function cutOf(input: ShortInput, keep: string, other: string): number | null {
  const found = (input.shorter ?? []).find((s) => (s.id === keep && s.than === other) || (s.id === other && s.than === keep));
  return found === undefined ? null : found.id === keep ? found.seconds : -found.seconds;
}
const minutes = (seconds: number): string => (Math.abs(seconds) < 90 ? `${Math.round(Math.abs(seconds))} seconds` : plural(Math.round(Math.abs(seconds) / 60), "minute"));

/** The stored measured relation of the kept file to another one, in the engine's own terms. */
function relation(input: ShortInput, keep: string, other: string): Relation {
  if (cutOf(input, keep, other) !== null) return "cut";
  const { doc, recordOf } = input;
  const a = doc?.quality.find((q) => q.id === keep), b = doc?.quality.find((q) => q.id === other);
  if (doc === null || a === undefined || b === undefined || a.quality_score === null || b.quality_score === null) return "unmeasured";
  const pair = input.areas.find((p) => p.ids.includes(keep) && p.ids.includes(other));
  if (pair?.weak === true || (a.partly_matched ?? []).includes(b.label) || (b.partly_matched ?? []).includes(a.label)) return "partly";
  const holds = (g: string[], q: { id: string; label: string }) => g.includes(q.id) || g.includes(q.label);
  if ((doc.same_picture_groups ?? []).some((g) => g.length > 1 && holds(g, a) && holds(g, b)) || (a.same_picture_as ?? []).includes(b.label)) return "same";
  const stated = pictureBasis(a.preferences?.find((p) => p.other === b.label)?.picture);
  const unclear = doc.no_clear_pick;
  if (stated === "uncertain" || (unclear?.reason === "uncertain" && [a, b].every((q) => holds(unclear.ids, q)))) return "uncertain";
  if ((a.rule_wins ?? []).some((w) => w.other === b.label)) return isSdr(recordOf(other)) && !isSdr(recordOf(keep)) ? "sdr" : "rule";
  if ((b.rule_wins ?? []).some((w) => w.other === a.label)) return "format";
  if (stated === "even" || (a.even_with ?? []).includes(b.label)) return "even";
  const gap = a.quality_score - b.quality_score;
  // With three or more files the score is an average over all of them, so only the pair's own report can say "clearly".
  if (doc.quality.filter((q) => q.quality_score !== null).length > 2) {
    if (pair === undefined) return gap < 0 ? "behind" : "some";
    return pair.lead === null ? "even" : pair.ids[pair.lead] === other ? "behind" : pair.clear ? "clear" : "some";
  }
  return gap < 0 ? "behind" : gap > 40 ? "clear" : gap >= 15 ? "some" : "near";
}

/** The area scores of a pair with the first id first. */
function areasOf(areas: PairAreas[], a: string, b: string): AreaBar[] {
  const pair = areas.find((p) => p.ids.includes(a) && p.ids.includes(b));
  if (pair === undefined) return [];
  const swap = pair.ids[0] !== a;
  const bars = pair.areas.map((x): AreaBar => {
    const gap = Math.abs(x.values[0] - x.values[1]);
    return {
      label: areaWord(x.key), values: swap ? [x.values[1], x.values[0]] : [x.values[0], x.values[1]],
      better: x.better === null ? null : swap ? (x.better === 0 ? 1 : 0) : x.better,
      word: x.better === null ? (x.key === "color_stability" ? "No clear difference" : "Same") : gap >= 8 ? "Much better" : gap >= 4 ? "Better" : "A bit better",
    };
  });
  const gapOf = (x: AreaBar) => (x.better === null ? -1 : Math.abs(x.values[0] - x.values[1]));
  return bars.sort((x, y) => gapOf(y) - gapOf(x));
}
const wins = (bars: AreaBar[], side: 0 | 1): number => bars.filter((b) => b.better === side).length;

/** The files a device puts first. A same-picture file that plays there exactly as well shares the place. */
function firstOn(input: ShortInput, d: ShortDevice): string[] {
  if (d.pick.state !== "winner") return d.pick.state === "tie" ? d.pick.ids : [];
  const [top] = d.pick.ids;
  const row = d.rows.get(top);
  return [top, ...[...d.rows.keys()].filter((id) => {
    const r = d.rows.get(id);
    return id !== top && row !== undefined && r !== undefined && r.verdict === row.verdict && r.score === row.score && relation(input, top, id) === "same";
  })];
}

// ── is the bigger file worth its size ────────────────────────────────────────────

/** Tested with copies of known quality: 94 is where a careful copy stays even in its weakest moment (6 points are just
 * noticeable), below 88 the loss is plain in most scenes. Another look costs about 2 points by itself. */
type Worth = "enough" | "choice" | "look" | "worth";
const SCENES = 10;
const worthOf = (c: SizeCheck): Worth => (c.typical < (c.look === null ? 88 : 85) || c.worst < 75 ? "worth" : c.look !== null ? "look"
  : c.worst >= 94 && c.bands <= 1.5 && c.scenes >= SCENES - 1 ? "enough" : "choice");

/** The other picture is clearly bigger (1080p against 720p, 4K against 1080p). */
const biggerPicture = (other: unknown, than: unknown): boolean => {
  const size = (r: unknown, k: string): number => { const n = own(own(r, "video"), k); return typeof n === "number" && Number.isFinite(n) ? n : 0; };
  const [w, h] = [size(than, "width"), size(than, "height")];
  return w > 0 && h > 0 && size(other, "width") >= w * 1.25 && size(other, "height") >= h;
};
/** The checks that sharpening after the fact also raises. */
const SHARPNESS = [AREA_WORDS.texture_preservation, AREA_WORDS.detail_preservation];

/** The highest bitrate of a sound track, for two files with the same type of sound. */
const topRate = (record: unknown): number => { const a = own(record, "audio"); return Array.isArray(a) ? Math.max(0, ...a.map((t) => { const n = own(t, "bitrate_kbps"); return typeof n === "number" ? n : 0; })) : 0; };

// ── the answer ───────────────────────────────────────────────────────────────────

const ESTIMATE = "This is an estimate from file details. The pictures were not measured, so the app cannot say if two of them look the same.";

export function shortAnswer(input: ShortInput): ShortAnswerModel {
  const { quick, magnets, versions, recordOf, pick, devices, players, doc } = input;
  const names = plainNames(versions);
  const name = (id: string): string => names.get(id) ?? "this version";
  const readable = versions.filter((v): v is ShortVersion & { id: string } => v.readable && v.id !== null);
  const sizeOf = (id: string): number | null => versions.find((v) => v.id === id)?.size ?? null;
  const chosen = devices.find((d) => d.chosen);
  const tops = new Map(devices.map((d) => [d.word, firstOn(input, d)]));
  const deviceWords = (id: string, not: string): string[] => devices.filter((d) => !d.chosen && tops.get(d.word)?.includes(id) && !tops.get(d.word)?.includes(not)).map((d) => d.word);
  const row = (v: ShortVersion, tone: Tone, badge: string, why: string): ShortRow =>
    ({ key: `${v.id ?? ""}|${v.name}`, tone, badge, name: v.name, why, size: v.size === null ? "" : sizeText(v.size) });
  const unread = versions.filter((v) => !v.readable || v.id === null).map((v) => row(v, "unsure", "Not read", v.reason ?? "This version could not be read."));
  const facts = (id: string): string => `${pictureText(recordOf(id))}.`;
  const measured = [...(quick ? [] : ["Picture measured (Full)."]), ...(!input.forDevice && !magnets ? ["Playback on your devices was not part of this question."] : [])];
  const wanted = (id: string, than: string): string => {
    if (silent(recordOf(than)) && !silent(recordOf(id)) && soundOf(recordOf(id)) !== null) return `It has sound, and ${name(than)} has none.`;
    const [s, t] = [soundOf(recordOf(id)), soundOf(recordOf(than))], want = input.language;
    if (want !== null && s !== null && !(t?.langs.includes(want) ?? false) && (s.langs.includes(want) || (s.unlabelled && t?.unlabelled === false))) {
      return !s.langs.includes(want) ? `A sound track in it has no language label and could be ${want}, which ${name(than)} does not have.` : t === null || t.unlabelled ? `It has ${want} sound, and the app cannot tell if ${name(than)} does.` : `It has ${want} sound, and ${name(than)} does not.`;
    }
    const [here, there] = [chosen?.rows.get(id), chosen?.rows.get(than)];
    if (here !== undefined && there !== undefined && VERDICTS.indexOf(here.verdict) >= 0 && VERDICTS.indexOf(here.verdict) < 2) {
      if (VERDICTS.indexOf(there.verdict) > 1) return `It plays on your ${chosen?.word}, but ${name(than)} may not.`;
      if (silentIn(there) && !silentIn(here)) return `It plays ${want ?? "the wanted"} sound on your ${chosen?.word}, and ${name(than)} does not.`;
    }
    return "";
  };
  /** The smaller file misses something the owner needs: sound in the wanted language, or playing on the chosen device or the TV. */
  const unfit = (small: string, big: string): boolean => wanted(big, small) !== "" || devices.some((d) => (d.chosen || d.word === "TV")
    && VERDICTS.indexOf(d.rows.get(small)?.verdict ?? "") > 1 && VERDICTS.indexOf(d.rows.get(big)?.verdict ?? "") < 2);
  /** What else is lost with the bigger file. Not needed to watch the film, but then the smaller one is not simply "enough". */
  const losses = (small: string, big: string): string[] => {
    const [s, b] = [soundOf(recordOf(small)), soundOf(recordOf(big))], out: string[] = [];
    if (s !== null && b !== null) {
      const more = [b.lossless && !s.lossless ? b.losslessWord : "", list(b.object.filter((o) => !s.object.includes(o)))].filter(Boolean);
      if (more.length > 0) out.push(`Only ${name(big)} has ${list(more)}.`);
      const langs = b.langs.filter((l) => !s.langs.includes(l));
      if (langs.length > 0) out.push(`Only ${name(big)} has ${langs.length > 3 ? `${langs.length} more sound languages` : `${list(langs)} sound`}.`);
    }
    for (const d of devices) if (d.chosen || d.word === "TV") {
      const [x, y] = [VERDICTS.indexOf(d.rows.get(small)?.verdict ?? ""), VERDICTS.indexOf(d.rows.get(big)?.verdict ?? "")];
      if (y >= 0 && x > y) out.push(`${name(big)} plays better on your ${d.word}.`);
    }
    return out;
  };
  /** The check's result for this pair, or null when it was not made or the smaller file is no option at all. */
  const worthFor = (small: string, big: string): Worth | null => {
    const c = checkOf(small, big), w = c === undefined ? null : worthOf(c);
    return w === null || (w !== "worth" && unfit(small, big)) ? null : w === "enough" && losses(small, big).length > 0 ? "choice" : w;
  };
  const checkOf = (small: string, big: string) => input.sizes.find((c) => c.ids[0] === small && c.ids[1] === big);
  const worthText = (c: SizeCheck): string => {
    const [small, big] = [name(c.ids[0]), name(c.ids[1])], [a, b] = [sizeOf(c.ids[0]), sizeOf(c.ids[1])];
    const saved = a !== null && b !== null ? sizeText(b - a) : "space";
    const [ra, rb] = [topRate(recordOf(c.ids[0])), topRate(recordOf(c.ids[1]))];
    const less = losses(c.ids[0], c.ids[1]).join(" ");
    const sound = less !== "" ? ` ${less}` : ra > 0 && rb > ra * 1.2 ? ` ${big} also has sound with a higher bitrate (${rb} against ${ra} kbps).` : "";
    const kind = worthFor(c.ids[0], c.ids[1]) ?? "choice";
    if (kind === "enough") return `No, ${small} is enough. It looked the same in ${c.scenes < SCENES ? `the ${c.scenes} of ${SCENES} scenes that could be compared` : `all ${c.scenes} scenes that were checked`}, and it saves ${saved}.${sound}`;
    if (kind === "worth") return `Yes. In most scenes you would see that ${small} looks worse, so the extra ${saved} are well spent.${c.look !== null ? " The two also do not have the same look." : ""}${sound}`;
    if (kind === "choice" && c.worst >= 94 && c.bands <= 1.5) return `It is your choice. ${c.scenes < SCENES - 1 ? `The ${c.scenes} scenes that could be compared looked the same, but ${SCENES - c.scenes} others could not be compared.` : "They look the same."} ${small} saves ${saved}.${sound}`;
    if (kind === "choice") return `It is your choice. Most scenes look nearly the same, but in some you may see a small difference${c.bands > 1.5 ? ", such as bands in dark or smooth areas" : ""}. ${small} saves ${saved}.${sound}`;
    const change = c.look !== null && Math.abs(c.look) >= 3 ? `: ${big} is about ${Math.abs(c.look)}% ${c.look > 0 ? "brighter" : "darker"}` : " in colours or contrast in some scenes";
    return `It is your choice. The two do not have the same look${change}. The measurements can count that as a better picture. ${c.typical >= 90 && c.worst >= 82 && c.bands <= 1.5 ? "Apart from that, they look nearly the same." : `Apart from that, ${small} looks a bit worse in some scenes.`} Watch a scene in both: take ${big} if you like its look more, or ${small} to save ${saved}.${sound}`;
  };
  const deviceTitle = (word: string) => (word === "TV" ? "Sony TV" : upper(word));

  const sideBySide = (a: string, b: string, picture: { cells: [string, string]; diff: string; tone: "good" | "same" | "warn" }): NonNullable<ShortAnswerModel["pair"]> => {
    const rows: NonNullable<ShortAnswerModel["pair"]>["rows"] = [{ what: "Picture", ...picture }];
    const [sa, sb] = [soundOf(recordOf(a)), soundOf(recordOf(b))];
    const [ia, ib] = [tracksIn(recordOf(a), input.language), tracksIn(recordOf(b), input.language)];
    const sharedTrack = ia.length > 0 && sameSet(ia, ib) && !(sameSet(sa?.types ?? [], sb?.types ?? []) && sameSet(sa?.langs ?? [], sb?.langs ?? []));
    const none = [silent(recordOf(a)), silent(recordOf(b))];
    const sound = none[0] && none[1] ? "Both have no sound" : (none[0] && sb !== null) || (none[1] && sa !== null) ? `Only ${name(none[0] ? b : a)} has sound` : sa === null || sb === null ? "Not known"
      : sharedTrack ? `Same ${input.language} sound`
      : sa.lossless !== sb.lossless ? `${name(sa.lossless ? a : b)} has ${(sa.lossless ? sa : sb).losslessWord}`
        : !sameSet(sa.types, sb.types) || !sameSet(sa.object, sb.object) ? "Different type"
          : !sameSet(sa.langs, sb.langs) ? "Same type, different languages"
            : sa.tracks !== sb.tracks ? `Same type, ${plural(Math.abs(sa.tracks - sb.tracks), "extra track")}` : "Same type";
    rows.push({ what: "Sound", cells: [none[0] ? "No sound" : soundText(sa), none[1] ? "No sound" : soundText(sb)], diff: sound, tone: sharedTrack || (sound.startsWith("Same type") && !sound.endsWith("languages")) ? "same" : "warn" });
    const [ra, rb] = [chosen?.rows.get(a), chosen?.rows.get(b)];
    const [ta, tb] = [subtitlesOf(recordOf(a)), subtitlesOf(recordOf(b))];
    const hide = [subtitlesHidden(ra), subtitlesHidden(rb)];
    if (ta !== null && tb !== null && (ta > 0 || tb > 0) && (ta !== tb || hide[0] !== hide[1])) {
      const text = (n: number, hidden: boolean) => (n === 0 ? "None" : hidden ? `${n}, but they do not show in this player` : `${n}`);
      const split = hide[0] !== hide[1];
      rows.push({ what: "Subtitles", cells: [text(ta, hide[0]), text(tb, hide[1])], tone: split ? "warn" : "same",
        diff: split ? `${name(hide[0] ? b : a)} is better on your ${chosen?.word ?? "TV"}` : `${Math.abs(ta - tb)} more in ${name(ta > tb ? a : b)}` });
    }
    if (chosen !== undefined && ra !== undefined && rb !== undefined) {
      const order = VERDICTS.indexOf(rb.verdict) - VERDICTS.indexOf(ra.verdict) || (ra.score ?? 0) - (rb.score ?? 0);
      rows.push({ what: `On your ${chosen.word}`, cells: [playText(ra, input.language, recordOf(a)), playText(rb, input.language, recordOf(b))], diff: order === 0 ? "Same" : `${name(order > 0 ? a : b)} plays better`, tone: order === 0 ? "same" : "good" });
    }
    return { names: [name(a), name(b)], rows };
  };

  const best = (): ShortAnswerModel["best"] => {
    const out: ShortAnswerModel["best"] = [];
    const all = readable.map((v) => v.id);
    if (doc !== null) {
      const order = doc.quality.filter((q) => q.quality_score !== null).sort((x, y) => x.rank - y.rank);
      const top = order[0];
      const shared = doc.no_clear_pick?.ids ?? [];
      if (top !== undefined && shared.length > 1) out.push({ what: "Picture", file: "No clear winner", why: "The measurements found no overall lead" });
      else if (top !== undefined) {
        const ids = [top.id, ...all.filter((id) => id !== top.id && relation(input, top.id, id) === "same")];
        const next = order.find((q) => !ids.includes(q.id));
        const how = next === undefined ? "same" : relation(input, top.id, next.id);
        const checks = next === undefined ? undefined : top.rule_wins?.find((w) => w.other === next.label)?.picture_checks;
        out.push({ what: "Picture", file: next === undefined ? "No difference" : list(ids.map(name), "or"),
          why: next === undefined ? "All of them measured the same"
            : how === "sdr" ? `${firstFormat(hdrBadge(recordOf(top.id)))}. ${name(next.id)} is SDR${checks != null && checks.loser > checks.winner ? `, though it measured better in ${checks.loser} of ${checks.winner + checks.loser + checks.even} checks` : ""}`
              : how === "rule" ? "Better picture format" : how === "even" || how === "uncertain" || how === "partly" ? "Listed first, but with no clear picture lead" : "Best in the picture measurements" });
      }
    }
    const sounds = all.map((id) => ({ id, s: soundOf(recordOf(id)) }));
    if (sounds.every((x) => x.s !== null)) {
      const level = (s: Sound) => (s.lossless ? 2 : 0) + (s.object.length > 0 ? 1 : 0);
      const top = Math.max(...sounds.map((x) => level(x.s as Sound)));
      const first = sounds.filter((x) => level(x.s as Sound) === top);
      const what = [top >= 2 ? (first[0].s as Sound).losslessWord : "", top % 2 === 1 ? list((first[0].s as Sound).object) : ""].filter(Boolean).join(" and ");
      const better = input.bestOfBoth !== undefined && top < 2 ? sounds.find((x) => x.id === input.bestOfBoth?.sound) : undefined;
      if (better !== undefined) {
        out.push({ what: "Sound", file: name(better.id), why: `Clearly better ${input.language ?? ""} sound than ${name((input.bestOfBoth as BestOfBothOffer).picture)}`.replace("  ", " ") });
      } else if (first.length === sounds.length) {
        const same = sounds.every((x) => typeText(x.s as Sound) === typeText(first[0].s as Sound));
        out.push({ what: "Sound", file: "No difference", why: same ? `All have ${typeText(first[0].s as Sound)}` : what !== "" ? `All have ${what}` : "None has lossless sound or Atmos" });
      } else out.push({ what: "Sound", file: list(first.map((x) => name(x.id)), "or"), why: `${first.length === 1 ? "The only one with" : "They have"} ${what}` });
    }
    for (const d of devices) {
      const ids = tops.get(d.word) ?? [];
      const mine = d.rows.get(ids[0]);
      if (ids.length === 0 || mine === undefined) { out.push({ what: deviceTitle(d.word), file: d.pick.blocked ? "None" : "Not known", why: d.pick.blocked ? `None of them will play on your ${d.word}` : "The app could not put them in order" }); continue; }
      const seen = hdrSeen(mine) ?? "";
      const rest = [...d.rows].filter(([id]) => !ids.includes(id)).map(([, r]) => r);
      const converted = seen === "SDR" && mine.hdr === "SDR" && rest.length > 0 && rest.every((r) => r.hdr !== "SDR" && hdrSeen(r) === "SDR");
      const parts = [mine.verdict !== "PLAYS_WELL" ? PLAY_WORDS[mine.verdict] ?? "" : "", converted ? "already SDR, so nothing has to be converted" : seen,
        rest.length > 0 && rest.every((r) => r.verdict === mine.verdict && (r.score ?? 0) < (mine.score ?? 0)) && !converted ? "plays best there" : quick && !converted && rest.length > 0 ? "first on the file details" : ""];
      out.push({ what: deviceTitle(d.word), file: ids.length === all.length && ids.length > 1 ? "No difference" : list(ids.map(name), "or"), why: upper(parts.filter(Boolean).join(", ")) });
    }
    return out;
  };

  /** The kept file (or a file that shares first place) has subtitles, but they do not show on the chosen device. */
  const fileOf = (id: string): string | undefined => (input.subtitleFiles ?? []).find((s) => s.id === id)?.names[0];
  const shows = (id: string): boolean => { const issues = chosen?.rows.get(id)?.issues; return !subtitlesHidden(chosen?.rows.get(id)) && !(Array.isArray(issues) && issues.some((i) => own(i, "code") === "subtitles_unverified")); };
  const subtitleText = (...ids: string[]): string | null => {
    const hidden = ids.filter((id) => subtitlesHidden(chosen?.rows.get(id)) && (subtitlesOf(recordOf(id)) ?? 0) > 0);
    if (chosen === undefined || hidden.length === 0) return null;
    const shown = byPlace(readable).filter((v) => !hidden.includes(v.id) && (subtitlesOf(recordOf(v.id)) ?? 0) > 0 && chosen.rows.has(v.id) && shows(v.id)
      && VERDICTS.indexOf(chosen.rows.get(v.id)?.verdict ?? "") < 2);
    const partly = hidden.some((id) => subtitlesPartly(recordOf(id)));
    const beside = hidden.map(fileOf), ready = beside.every((f) => f !== undefined);
    return `${partly ? `The built-in ${input.language ?? "wanted"} subtitles of ${list(hidden.map(name))} may` : `The built-in subtitles of ${list(hidden.map(name))} will`} not show on your ${chosen.word}. ${ready
      ? `${beside.length > 1 ? "Separate subtitle files are" : "A separate subtitle file is"} already next to ${beside.length > 1 ? "them" : "it"}: ${list([...new Set(beside as string[])])}. Copy ${beside.length > 1 ? "them" : "it"} together with the film.` : `You ${partly ? "may" : "would"} need a separate subtitle file.`}${!ready && shown.length > 0 ? ` Those of ${list(shown.map((v) => name(v.id)))} do show.` : ""}`;
  };

  /** Facts about the kept file (and the one next to it) that a viewer should know before trusting the numbers. */
  const remarksFor = (keep: string | null, ids: string[]): string[] => {
    const out: string[] = [];
    if (keep !== null && silent(recordOf(keep))) out.push(`${name(keep)} has no sound track.`);
    const dim = ids.filter((id) => input.areas.some((p) => p.hdr?.[p.ids.indexOf(id)] === "fake"));
    if (dim.length > 0) out.push(`The HDR of ${list(dim.map(name))} adds no extra brightness.`);
    for (const p of input.areas) {
      const [a, b] = p.brightness ?? [0, 0], up: 0 | 1 = a > b ? 0 : 1, low = Math.min(a, b);
      if (keep === null || !p.ids.includes(keep) || !p.ids.every((id) => ids.includes(id)) || low <= 0 || isSdr(recordOf(p.ids[0])) !== isSdr(recordOf(p.ids[1]))) continue;
      const more = Math.round((Math.max(a, b) / low - 1) * 100);
      const gained = p.areas.filter((x) => x.better === up && ["texture_preservation", "detail_preservation"].includes(x.key)).map((x) => lower(areaWord(x.key)));
      if (more >= 10 && gained.length > 0) out.push(`${name(p.ids[up])} is about ${more}% brighter. A brighter picture measures higher in ${list(gained)}, so that lead may be smaller than it looks.`);
    }
    const blank = [...new Set(input.areas.filter((p) => p.ids.every((id) => ids.includes(id))).flatMap((p) => p.not_measured ?? []))];
    if (blank.length > 0) out.push(`Not measured: ${list(blank.map((k) => lower(areaWord(k))))}. The check gave no result, so it counts for neither file.`);
    return out;
  };

  /** Said when no file is kept: which of them are different versions of the film. */
  const cutRemarks = (ids: string[]): string[] => {
    const cuts = (input.shorter ?? []).filter((c) => ids.includes(c.id) && ids.includes(c.than));
    return [...new Set(cuts.map((c) => c.id))].map((id) => {
      const mine = cuts.filter((c) => c.id === id), most = mine.reduce((a, b) => (b.seconds > a.seconds ? b : a));
      const than = ids.length > 2 && mine.length === ids.length - 1 ? "all the others" : list(mine.map((c) => name(c.than)));
      return `${name(id)} is ${mine.some((c) => minutes(c.seconds) !== minutes(most.seconds)) ? "up to " : ""}${minutes(most.seconds)} shorter than ${than}: another version of the film, or a part is missing.`;
    });
  };

  const byPlace = (vs: typeof readable) => [...vs].sort((x, y) => (pick.places.get(x.id)?.n ?? 95) - (pick.places.get(y.id)?.n ?? 95));

  // Links that come out equal: the smaller download is the one to take, and the text says so. Files are never chosen this way.
  const equal = magnets && pick.state === "tie" && pick.ids.every((id) => sizeOf(id) !== null)
    ? [...pick.ids].sort((x, y) => (sizeOf(x) ?? 0) - (sizeOf(y) ?? 0)) : [];

  const apart = (a: string, b: string): boolean => (input.different ?? []).some((ids) => ids.includes(a) && ids.includes(b));
  if (readable.length === 2 && apart(readable[0].id, readable[1].id)) {
    return {
      sure: false, keep: null, headline: "These two do not show the same film. Do not delete anything because of this result.",
      lead: "The app looked for the same scenes in both files and found none, so it did not compare them.", size: null, subtitles: null, remarks: [],
      note: "They may be two different films, or very different cuts of one film. Check that you picked the right files.", same: [],
      rows: [...readable.map((v) => row(v, "unsure", "Not compared", facts(v.id))), ...unread], pair: null, best: [], bars: [], foot: [],
    };
  }

  // ── no single answer ──
  if (pick.state !== "winner" && equal.length === 0) {
    // Two files without a winner, very different in size, and nothing to see or to lose: then the smaller one is the answer.
    const even = pick.state === "tie" && readable.length === 2 && pick.ids.length === 2 ? input.sizes.find((c) => c.ids.every((id) => pick.ids.includes(id)) && worthFor(c.ids[0], c.ids[1]) === "enough" && cutOf(input, c.ids[0], c.ids[1]) === null) : undefined;
    if (even !== undefined) {
      const [small, big] = even.ids.map((id) => readable.find((v) => v.id === id) as ShortVersion & { id: string });
      return {
        sure: true, keep: small.id, headline: `${name(small.id)} is enough.`, lead: `The measurements found no clear winner, and the two look the same.`, note: null, size: worthText(even), subtitles: subtitleText(small.id), remarks: remarksFor(small.id, even.ids), same: [],
        rows: [row(small, "keep", "Enough", facts(small.id)), row(big, "unsure", "Your choice", `Looks the same, but is ${sizeText((big.size ?? 0) - (small.size ?? 0))} bigger.`), ...unread],
        pair: null, best: [], bars: [], foot: measured,
      };
    }
    const label = pick.state === "none" && pick.blocked ? `None of these will play on your ${chosen?.word ?? "device"}.` : pick.state === "none" ? "No answer yet." : "No clear winner.";
    return {
      sure: false, keep: null, headline: magnets ? label : `${label} Do not delete anything yet.`, lead: quick && pick.state === "tie" ? `${list(pick.ids.map(name))} come out equal${chosen !== undefined ? ` for your ${chosen.word}` : ""}.` : input.reason, note: quick ? ESTIMATE : null, size: null, subtitles: pick.state === "tie" ? subtitleText(...pick.ids) : null,
      remarks: [...cutRemarks(pick.state === "tie" ? pick.ids : readable.map((v) => v.id)), ...remarksFor(null, pick.state === "tie" ? pick.ids : [])], same: [],
      rows: [...byPlace(readable).map((v) => row(v, "unsure", "Not sure", facts(v.id))), ...unread],
      pair: null, best: readable.length > 2 && pick.state === "tie" ? best() : [], bars: [],
      foot: pick.state === "tie" && !quick ? ["Watch the same scene in both to decide.", ...measured] : pick.state === "tie" && !magnets ? ["Run Full to compare the pictures."] : measured,
    };
  }

  // ── one file to keep ──
  const keep = equal[0] ?? pick.ids[0];
  const mine = chosen?.rows.get(keep);
  /** First on a device that matters more than the chosen one (the TV comes before the laptop and the tablet). */
  const above = (id: string): ShortDevice | undefined => devices.slice(0, Math.max(0, devices.findIndex((d) => d.chosen))).find((d) => tops.get(d.word)?.includes(id) && !tops.get(d.word)?.includes(keep));
  const higher = (id: string): boolean => above(id) !== undefined;
  const others = byPlace(readable.filter((v) => v.id !== keep)).sort((x, y) => Number(higher(y.id)) - Number(higher(x.id)));

  /** What the other file still has that the kept one does not, so nothing useful is lost by surprise. */
  const extras = (id: string, than: string, playback = true): string[] => {
    const out: string[] = [];
    const apps = players.filter((p) => p.top.length === 1 && p.top[0] === id).map((p) => p.name);
    if (playback && apps.length > 0) out.push(`Best in ${list(apps)}.`);
    const on = deviceWords(id, than);
    if (playback && on.length > 0) out.push(`Best on your ${list(on)}.`);
    const [r, k] = [chosen?.rows.get(id), chosen?.rows.get(than)];
    if (playback && r !== undefined && k !== undefined && subtitlesHidden(k) && shows(id) && (subtitlesOf(recordOf(id)) ?? 0) > 0) out.push(`Its built-in subtitles show on your ${chosen?.word}.`);
    if (playback && r !== undefined && k !== undefined && subtitlesHidden(r) && !subtitlesHidden(k) && (subtitlesOf(recordOf(id)) ?? 0) > 0) out.push(`Its built-in subtitles do not show on your ${chosen?.word}.`);
    const [s, t] = [soundOf(recordOf(id)), soundOf(recordOf(than))];
    if (s !== null && t !== null) {
      if (s.lossless && !t.lossless) out.push(`It has ${s.losslessWord}.`);
      const object = s.object.filter((o) => !t.object.includes(o));
      if (object.length > 0) out.push(`It has ${list(object)} sound.`);
      const more = s.langs.filter((l) => !t.langs.includes(l));
      if (more.length > 0 && t.langs.length === 0) out.push(`Its sound is labelled ${more.length > 3 ? `in ${more.length} languages` : list(more)}; ${name(than)} has no label.`);
      else if (more.length > 0) out.push(more.length > 3 ? `It has ${more.length} more sound languages.` : `It also has ${list(more)} sound.`);
    }
    return out;
  };
  /** More sound tracks or subtitles than the kept file: too small to name, but then the size is not the only advantage. */
  const hasMore = (id: string, than: string): boolean => (soundOf(recordOf(id))?.tracks ?? 0) > (soundOf(recordOf(than))?.tracks ?? 0) || (subtitlesOf(recordOf(id)) ?? 0) > (subtitlesOf(recordOf(than)) ?? 0);
  const smaller = (id: string, than: string): string | null => {
    const [a, b] = [sizeOf(id), sizeOf(than)];
    return a !== null && b !== null && b - a >= 1e8 ? sizeText(b - a) : null;
  };

  const tv = devices.find((d) => d.word === "TV");
  /** Why a file must not be called Delete although `than` stays: something the owner needs may be only in this one. */
  const doubt = (id: string, than: string): string => wanted(id, than)
    || (chosen !== undefined && chosen.word !== "TV" && (tv === undefined || (tv.pick.state === "none" && tv.pick.blocked !== true)) ? "The app could not check which one plays better on your TV." : "");

  interface Decision { v: ShortVersion & { id: string }; tone: Tone; badge: string; why: string; how: Relation; twin: string | null; worth: Worth | null; sharpened?: boolean; finer?: boolean }
  const decided: Decision[] = [];
  for (const v of others) {
    const how = relation(input, keep, v.id);
    const add = (tone: Tone, badge: string, why: string[], twin: string | null = null) => {
      const stop = tone === "delete" && !quick ? doubt(v.id, twin ?? keep) : "";
      const said = stop.match(/^It has (.+) sound,/)?.[1];
      if (stop === "" && tone === "delete" && input.bestOfBoth?.sound === v.id && input.bestOfBoth.picture === keep && input.bestOfBoth.shorter === null) {
        [tone, badge] = ["backup", "Backup"];
        why = [...why, `It has the better ${input.language ?? ""} sound.`.replace("  ", " ")];
      }
      const text = stop === "" ? why : [why[0], stop, ...why.slice(1).filter((w) => w !== `It also has ${said} sound.`)];
      decided.push({ v, tone: stop === "" ? tone : "unsure", badge: stop === "" ? badge : "Not sure", why: text.filter(Boolean).join(" "), how, twin, worth: null });
    };
    const place = pick.places.get(v.id)?.n ?? 95;
    const theirs = chosen?.rows.get(v.id);
    const blocked = theirs?.verdict === "WONT_PLAY" ? `Will not play on your ${chosen?.word}.` : theirs?.verdict === "RISKY" ? `May not play well on your ${chosen?.word}.` : "";
    const plain = isSdr(recordOf(v.id)) && bestHdrRank(hdrFormats(recordOf(keep))) > 0 ? "SDR, no Dolby Vision or HDR." : "";
    const cut = cutOf(input, keep, v.id);
    if (cut !== null) {
      const said = `It runs ${minutes(cut)} ${cut > 0 ? "longer" : "shorter"} than ${name(keep)}: another version of the film, or a part is missing.`;
      add("unsure", "Other version", [said, blocked, plain, ...extras(v.id, keep)]);
      continue;
    }
    if (quick) {
      const level = equal.includes(v.id) || magnets && mine !== undefined && theirs !== undefined && theirs.verdict === mine.verdict && theirs.score === mine.score && theirs.hdr === mine.hdr
        && resolutionLabel(recordOf(v.id)) === resolutionLabel(recordOf(keep));
      const bigger = smaller(keep, v.id);
      const why = [blocked, plain, level ? `Plays the same as ${name(keep)}${bigger !== null ? `, but ${bigger} bigger` : ""}.` : "", blocked === "" && plain === "" && !level ? facts(v.id) : "", ...extras(v.id, keep)];
      if (!magnets) add("unsure", "Not sure", why);
      else add("delete", "Skip", why, level ? keep : null);
      continue;
    }
    if (apart(keep, v.id)) { add("unsure", "Not compared", [`It does not seem to show the same film or cut as ${name(keep)}.`]); continue; }
    // A file with the same picture as another one that is already kept as a backup is a duplicate of that one.
    const twin = how === "same" ? null : decided.find((d) => d.tone === "backup" && relation(input, d.v.id, v.id) === "same")?.v.id ?? null;
    const bars = areasOf(input.areas, keep, v.id);
    const loses = wins(bars, 0), gains = wins(bars, 1);
    const score = bars.length === 0 ? "" : `${gains > loses ? `Better in ${gains} of ${bars.length} picture checks, worse in ${loses || "none"}` : `Worse in ${loses || "none"} of ${bars.length} picture checks${gains > 0 ? `, better in ${gains}` : ""}`}.`;
    // The other file has the better picture and only playback put it lower: by the measurements, or by its format alone.
    const ahead = how === "behind" ? "Its picture is better." : how !== "format" ? ""
      : isSdr(recordOf(keep)) && !isSdr(recordOf(v.id)) ? `It has ${firstFormat(hdrBadge(recordOf(v.id)))}, and ${name(keep)} does not.` : "Better picture format.";
    // Much bigger, but would you see it? Then the smaller file is an option and never a plain Delete.
    const worth = ["clear", "some", "near", "even"].includes(how) && twin === null && blocked === "" && !higher(v.id) ? worthFor(v.id, keep) : null;
    // A smaller picture that wins by looking sharper may only have been sharpened: the numbers cannot tell, the eye can.
    if (["clear", "some", "near"].includes(how) && twin === null && blocked === "" && biggerPicture(recordOf(v.id), recordOf(keep)) && bars.some((b) => b.better === 0 && SHARPNESS.includes(b.label))) {
      add("unsure", "Look first", [`It has the bigger picture (${resolutionLabel(recordOf(v.id)) ?? "more pixels"}), but it measured less sharp.`, ...extras(v.id, keep)]);
      decided[decided.length - 1].sharpened = true;
      continue;
    }
    // A blurry bigger picture measures as clean and can win: more fine texture in the smaller one is the sign.
    if (["clear", "some", "near"].includes(how) && twin === null && blocked === "" && biggerPicture(recordOf(keep), recordOf(v.id)) && bars.some((b) => b.better === 1 && b.label === AREA_WORDS.texture_preservation)) {
      add("unsure", "Look first", [`It has the smaller picture (${resolutionLabel(recordOf(v.id)) ?? "fewer pixels"}), but it measured better in fine texture.`, ...extras(v.id, keep)]);
      decided[decided.length - 1].finer = true;
      continue;
    }
    const lower = how === "even" ? "The measurements found no clear lead" : how === "near" ? "Measured almost the same" : "Measured lower";
    if (worth !== null && worth !== "worth") {
      const stop = doubt(v.id, keep), saves = smaller(v.id, keep);
      if (stop !== "") add("unsure", "Not sure", [stop, ...extras(v.id, keep)]);
      else add(worth === "enough" ? "backup" : "unsure", worth === "enough" ? "Enough" : "Your choice", [
        worth === "enough" ? `${lower}, ${how === "even" || how === "near" ? "and" : "but"} it looks the same to the eye.` : worth === "look" ? `${lower}, ${how === "even" ? "and" : "but"} the two do not have the same look.` : `${lower}, ${how === "even" || how === "near" ? "and" : "but"} most scenes look nearly the same.`,
        saves !== null ? `Saves ${saves}.` : "", ...extras(v.id, keep)]);
      if (stop === "") decided[decided.length - 1].worth = worth;
      continue;
    }
    if (worth === "worth" && (how === "even" || how === "near")) {
      add("backup", "Backup", [`${lower}, but to the eye it looks worse.`, ...extras(v.id, keep)]);
      decided[decided.length - 1].worth = worth;
      continue;
    }
    if (how === "same" && higher(v.id)) add("unsure", "Not sure", ["Same picture.", ...extras(v.id, keep), `${name(keep)} ${above(v.id)?.rows.get(keep)?.verdict === "WONT_PLAY" ? "will not play" : "plays worse"} on your ${above(v.id)?.word}, so keep this one if you also watch on it.`]);
    else if (how === "same") add("delete", "Delete", ["Same picture.", blocked, ...extras(v.id, keep)]);
    else if (twin !== null) add("delete", "Delete", [`Same picture as ${name(twin)}.`, ...extras(v.id, twin)], twin);
    else if (how === "partly") add("unsure", "Not sure", ["Only part of the two films could be matched, so compare a scene yourself before you delete it.", ...extras(v.id, keep)]);
    else if (how === "unmeasured" || place >= 95 && blocked === "") add("unsure", "Not sure", ["Its picture was not compared.", ...extras(v.id, keep)]);
    else if (how === "uncertain") add("unsure", "Not sure", ["The two films could not be matched well enough to compare the picture.", ...extras(v.id, keep)]);
    else if (higher(v.id)) add("backup", "Backup", [ahead || plain, ...extras(v.id, keep)]);
    else if (ahead !== "") add("backup", "Backup", [chosen === undefined && how === "behind" ? `It did better than ${name(keep)} when the two were compared directly.` : ahead, blocked || (chosen === undefined ? "" : mine !== undefined && theirs !== undefined && (theirs.verdict !== mine.verdict || (theirs.score ?? 0) < (mine.score ?? 0)) ? `It plays worse on your ${chosen.word}.` : `It is placed lower for your ${chosen.word}.`), ...extras(v.id, keep)]);
    else if (how === "even") add("backup", "Backup", [`No overall picture difference from ${name(keep)}.`, ...extras(v.id, keep)]);
    else if (how === "sdr") add("delete", "Delete", [plain, gains > loses ? `It measured better in ${gains} of ${bars.length} picture checks, but HDR counts more.` : "", blocked, ...extras(v.id, keep, false), deviceWords(v.id, keep).length > 0 ? `Keep it only if you watch on your ${list(deviceWords(v.id, keep), "or")}.` : ""]);
    else if (how === "rule") add("backup", "Backup", ["Weaker picture format.", score, ...extras(v.id, keep)]);
    else if (how === "clear") {
      const more = extras(v.id, keep), less = smaller(v.id, keep);
      add("delete", "Delete", [score || "Clearly worse picture.", blocked, ...more, more.length === 0 && gains === 0 && less !== null && !hasMore(v.id, keep) ? "Its only advantage is the smaller size." : ""]);
    } else add("backup", "Backup", [how === "near" ? "Nearly the same picture." : worth === "worth" ? "Worse picture, and you would see it in most scenes." : "Slightly worse picture.", score, ...extras(v.id, keep)]);
  }
  // Magnets: the best placed link that is not just a bigger copy of the first one is the one to try next.
  if (magnets) {
    const usable = decided.filter((d) => chosen?.rows.get(d.v.id)?.verdict !== "WONT_PLAY" && pick.places.get(d.v.id) !== undefined && (pick.places.get(d.v.id)?.n ?? 95) < 90);
    const next = usable.find((d) => d.twin === null) ?? usable[0];
    const n = next === undefined ? null : pick.places.get(next.v.id)?.n;
    for (const d of usable) if (d === next || (d.twin === null && pick.places.get(d.v.id)?.n === n)) { d.tone = "backup"; d.badge = "Backup"; }
  }

  const byTone = (tone: Tone) => decided.filter((d) => d.tone === tone);
  const options = decided.filter((d) => d.worth !== null && d.worth !== "worth");
  const [gone, spare, open] = [byTone("delete"), byTone("backup").filter((d) => !options.includes(d)), byTone("unsure").filter((d) => !options.includes(d) && d.how !== "cut")];
  const twins = decided.filter((d) => d.how === "same"), cuts = decided.filter((d) => d.how === "cut");
  const only = decided.length === 1 ? decided[0] : null;
  const say = (ds: Decision[]) => (ds.length > 3 ? `${ds.length} files` : list(ds.map((d) => name(d.v.id))));
  const forDevice = chosen !== undefined ? ` for your ${chosen.word}` : "";
  const headline = magnets ? `Download ${name(keep)}.${cuts.length > 0 ? ` ${say(cuts)} ${cuts.length > 1 ? "are other versions" : "is another version"} of the film.` : ""}`
    : quick ? `Keep ${name(keep)}${forDevice} (estimate).`
      : only?.how === "same" ? `Same picture. Keep ${name(keep)}${forDevice}${only.tone === "delete" ? "" : `. Do not delete ${name(only.v.id)} yet`}.`
        : [options.length === 0 ? `Keep ${name(keep)}.` : `Keep ${name(keep)}, or ${list(options.map((d) => name(d.v.id)), "or")} to save ${options.length === 1 ? smaller(options[0].v.id, keep) ?? "space" : "space"}.`, spare.length > 0 ? `${say(spare)} ${spare.length > 1 ? "are backups" : "is a backup"}.` : "", gone.length > 0 ? `Delete ${say(gone)}.` : "",
          open.length > 0 ? `Do not delete ${say(open)} yet.` : "", cuts.length > 0 ? `${say(cuts)} ${cuts.length > 1 ? "are other versions" : "is another version"} of the film: keep ${cuts.length > 1 ? "them too" : "both"} if you want ${cuts.length > 1 ? "them" : "both"}.` : ""].filter(Boolean).map(upper).join(" ");

  const freed = gone.map((d) => sizeOf(d.v.id));
  const frees = !quick && gone.length > 0 && freed.every((s) => s !== null) ? `Deleting ${say(gone)} frees ${sizeText(freed.reduce((x: number, s) => x + (s ?? 0), 0))}.` : null;
  const claim = mine === undefined ? null : hdrClaim(mine);
  const shown = claim?.shown == null ? null : claim.confirmed ? claim.shown : `${claim.shown} expected`;
  const playsBetter = mine !== undefined && decided.some((d) => { const r = chosen?.rows.get(d.v.id); return d.how === "same" && r !== undefined && (r.verdict !== mine.verdict || (r.score ?? 0) < (mine.score ?? 0)); });
  const beaten = mine !== undefined && decided.some((d) => { const r = chosen?.rows.get(d.v.id); return r !== undefined && (VERDICTS.indexOf(r.verdict) > VERDICTS.indexOf(mine.verdict) || (r.verdict === mine.verdict && (r.score ?? 0) < (mine.score ?? 0))); });
  // What really settled it when picture and playback are level: better sound, else the smaller file.
  const rival = twins[0] ?? decided[0];
  const edge = rival === undefined ? null : soundEdge(recordOf(keep), recordOf(rival.v.id));
  const settled = edge !== null ? `, with better sound (${edge})` : rival !== undefined && smaller(keep, rival.v.id) !== null ? ", and the smaller file" : "";
  const onlyBars = only === null ? [] : areasOf(input.areas, keep, only.v.id);
  const top = doc?.quality.find((q) => q.id === keep)?.rank === 1;
  const keepWhy = quick ? `${chosen !== undefined ? `First for your ${chosen.word}` : "First"} on the file details${shown !== null ? `, ${shown}` : ""}.`
    : playsBetter ? `Plays better on your ${chosen?.word}${shown !== null ? `, ${shown}` : ""}.`
      : only !== null && onlyBars.length > 0 && only.how !== "same" && wins(onlyBars, 0) > wins(onlyBars, 1) ? `Better in ${wins(onlyBars, 0)} of ${onlyBars.length} picture checks, worse in ${wins(onlyBars, 1) || "none"}.`
        : top && twins.length > 0 && !decided.some((d) => ["clear", "some", "near", "sdr", "rule"].includes(d.how)) ? `Same picture as ${say(twins)}${settled !== "" ? settled : ", and listed first"}.`
        : `${top && twins.length > 0 ? `Best picture, the same as ${say(twins)}` : top && decided.every((d) => ["even", "partly", "uncertain", "unmeasured"].includes(d.how)) ? "Listed first, with no clear picture lead" : top ? "First for the picture"
          : beaten || mine === undefined ? `Plays best on your ${chosen?.word ?? "device"}` : twins.length > 0 ? `Same picture as ${say(twins)}${settled}` : `Plays as well on your ${chosen?.word ?? "device"} as the others${settled}`}${shown !== null ? `, ${shown}` : ""}.`;

  const leads: string[] = [];
  if (equal.length > 0) {
    const same = equal.slice(1).filter((id) => sizeOf(id) === sizeOf(keep));
    leads.push(`${chosen !== undefined ? `Best choice for your ${chosen.word}` : "Best choice on the file details"}${same.length === 0 ? `, and smaller than ${list(equal.slice(1).map(name))}, which ${equal.length > 2 ? "come" : "comes"} out equal` : `. ${list(equal.slice(1).map(name))} ${equal.length > 2 ? "come" : "comes"} out equal`}.`);
  } else if (quick) {
    leads.push(input.reason);
  } else if (only?.how === "same") leads.push(only.tone === "delete" ? "You need only one of these two." : "You need only one of these two, but check the note below first.", frees ?? "");
  else {
    if (twins.length > 0) leads.push(`${list([name(keep), ...twins.map((d) => name(d.v.id))])} have the same picture.`);
    const sdr = decided.filter((d) => d.how === "sdr");
    if (sdr.length > 0) leads.push(`${list(sdr.map((d) => name(d.v.id)))} ${sdr.length > 1 ? "have" : "has"} no Dolby Vision or HDR.`);
    const clear = decided.filter((d) => d.how === "clear" && d.worth === null);
    if (clear.length > 0) leads.push(`${name(keep)} has a clearly better picture${only === null ? ` than ${list(clear.map((d) => name(d.v.id)))}` : ""}.`);
    if (options.length > 0) {
      const ahead = options.filter((d) => d.how === "clear" || d.how === "some");
      leads.push(ahead.length > 0 ? `${name(keep)} measured better than ${list(ahead.map((d) => name(d.v.id)))}, but that does not settle it.` : "The measurements found no clear lead.");
    }
    if (leads.length === 0) leads.push(input.reason);
    if (only !== null) {
      const [a, b] = [soundOf(recordOf(keep)), soundOf(recordOf(only.v.id))];
      if (a !== null && b !== null && sameSet(a.types, b.types) && sameSet(a.object, b.object)) leads.push("The sound is the same type.");
    }
  }

  // Said only where the check decided something, or where it confirms the bigger file.
  const checked = decided.flatMap((d) => { const c = checkOf(d.v.id, keep); return c !== undefined && (d.worth !== null || (worthFor(d.v.id, keep) === "worth" && ["clear", "some"].includes(d.how) && d.tone !== "unsure")) ? [c] : []; });

  const finer = decided.filter((d) => d.finer);
  const lookFirst = [
    decided.some((d) => d.sharpened) ? `${name(keep)} may be artificially sharpened, which can measure better than it looks.` : "",
    finer.length > 1 ? `The smaller copies, ${say(finer)}, may look better.` : finer.length === 1 ? `The smaller copy, ${say(finer)}, may look better.` : "",
  ].filter(Boolean);
  const kept = readable.find((v) => v.id === keep) as ShortVersion;
  const keepRow = row(kept, "keep", magnets ? "Download" : "Keep", keepWhy);
  const toRow = (d: Decision) => row(d.v, d.tone, d.badge, d.why);
  let pair: ShortAnswerModel["pair"] = null;
  if (only !== null && unread.length === 0) {
    const ids: [string, string] = [keep, only.v.id];
    const good = (side: 0 | 1) => onlyBars.filter((b) => b.better === side && b.label !== AREA_WORDS.information_preservation).slice(0, 3).map((b) => lower(b.label));
    const cell = (side: 0 | 1) => `${pictureText(recordOf(ids[side]))}${good(side).length > 0 ? `. Better in ${list(good(side))}` : ""}`;
    const even = onlyBars.length > 0 && onlyBars.every((b) => b.better === null);
    const DIFF: Record<Relation, string> = {
      cut: "Different length", same: even ? `Same, all ${onlyBars.length} checks even` : "Same picture", partly: "Only partly compared", uncertain: "Not known", even: "No overall difference",
      sdr: "Dolby Vision or HDR against SDR", rule: "Different format", clear: "Clearly different", some: "Different", near: "Nearly the same", behind: `${name(ids[1])} is better`, format: `${name(ids[1])} has the better format`, unmeasured: "Not measured",
    };
    const tone = only.how === "same" || only.how === "near" || only.how === "even" ? "same" : ["clear", "some", "sdr", "rule"].includes(only.how) ? "good" : "warn";
    const seen = only.worth === null ? null : { enough: "Looks the same", choice: "Small difference", look: "Different look", worth: "Visible difference" }[only.worth];
    pair = sideBySide(ids[0], ids[1], { cells: [cell(0), cell(1)], diff: seen ?? DIFF[only.how], tone: seen === null ? tone : only.worth === "enough" ? "same" : "warn" });
  }
  return {
    sure: true, keep, headline, lead: noLongDashes(leads.filter(Boolean).join(" ")),
    note: lookFirst.length > 0 ? `${lookFirst.join(" ")} Look at ${decided.filter((d) => d.sharpened || d.finer).length > 1 ? "them" : "both"} before deleting.` : !quick ? null : magnets ? ESTIMATE : `${ESTIMATE} Run Full before you delete anything.`,
    size: checked.length > 1 ? checked.map((c) => `${name(c.ids[0])}: ${lower(worthText(c))}`).join(" ") : checked.map(worthText)[0] ?? null,
    subtitles: subtitleText(keep),
    remarks: remarksFor(keep, only === null ? [keep, ...decided.filter((d) => d.tone !== "delete").map((d) => d.v.id)] : [keep, only.v.id]).filter((r) => checked.every((c) => c.look === null) || !r.includes("% brighter")),
    same: [keepRow, ...twins.map(toRow)], rows: [...decided.filter((d) => !twins.includes(d)).map(toRow), ...unread], pair,
    best: readable.length > 2 ? best() : [],
    bars: quick ? [] : decided.filter((d) => d.how !== "same" && d.how !== "cut" && d.twin === null).map((d) => ({ names: [name(keep), name(d.v.id)] as [string, string], areas: areasOf(input.areas, keep, d.v.id) })).filter((b) => b.areas.length > 0),
    foot: [only?.how === "same" ? "" : frees ?? "", ...measured, !quick && options.length === 0 && input.confidence !== null && /^(clear win|slight edge|near tie|same picture)$/.test(input.confidence) ? `Confidence: ${input.confidence}.` : ""].filter(Boolean),
  };
}

const hdrFormats = (record: unknown): unknown[] => { const f = own(own(record, "hdr"), "formats"); return Array.isArray(f) ? f : []; };
/** "Dolby Vision, HDR10, HDR10+" leads with its first format. */
const firstFormat = (formats: string | null): string => (formats ?? "HDR").split(", ")[0];

/** The playback rows of one Quick order, for a device that was not the chosen one. */
export function quickRows(order: QuickOrder): Map<string, PlayRow> {
  const out = new Map<string, PlayRow>();
  for (const g of order.groups) for (const id of g.ids) {
    const p = own(own(g.basis, id), "playback");
    const [verdict, score, hdr] = [own(p, "verdict"), own(p, "score"), own(p, "effective_hdr")];
    if (isObj(p)) out.set(id, { verdict: typeof verdict === "string" ? verdict : "unknown", score: typeof score === "number" ? score : null, hdr: typeof hdr === "string" ? hdr : null, issues: p.issues });
  }
  return out;
}
