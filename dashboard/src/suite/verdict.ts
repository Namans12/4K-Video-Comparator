// src/suite/verdict.ts — how a suite result is put into words. Pure; no React.
import supportedDevicesJson from "../compare/supported-devices.json";
import { EVIDENCE_WORDS } from "./types";
import type { BestPlayer, DevicesDocument, EvidenceWord, FormatCreditRemoved, Issue, PairNote, PlaybackResult, QualityRow, RankDevice, RankDocument, RankRow, ScoreRecord } from "./types";

export const VERDICT_LABEL: Record<string, string> = {
  PLAYS_WELL: "Plays well", PLAYS_DEGRADED: "Plays with a loss", RISKY: "May not play", WONT_PLAY: "Will not play",
};
export function verdictLabel(v: string): string { return Object.hasOwn(VERDICT_LABEL, v) ? VERDICT_LABEL[v] : v; }

export const EVIDENCE_MEANING: Record<EvidenceWord, string> = {
  official: "the maker's documentation", owner: "tested by you", reviewed: "a professional review",
  forum: "user reports", inferred: "our deduction", unknown: "no information",
};
/** Verbatim VIDEOSUITE.md line 70 (= videosuite/cli.py EVIDENCE_LEGEND). */
export const EVIDENCE_LEGEND_TEXT =
  "Evidence (weakest rule used): official = the maker's documentation; owner = tested by you; reviewed = a professional review; forum = user reports; inferred = our deduction; unknown = no information. A score range (for example 69-99) means the result is uncertain.";

export function evidenceWord(e: unknown): EvidenceWord {
  return typeof e === "string" && (EVIDENCE_WORDS as readonly string[]).includes(e) ? (e as EvidenceWord) : "unknown";
}
export function evidenceLabel(e: unknown): string { return `evidence: ${evidenceWord(e)}`; }

const NOTICE: Partial<Record<EvidenceWord, string>> = {
  forum: "Unverified rules: this result rests on user reports (forum evidence). Confirm it with your own playback test.",
  inferred: "Unverified rules: this result rests on our deduction (inferred evidence). Confirm it with your own playback test.",
  unknown: "Unverified rules: at least one rule used has no information behind it (unknown evidence). Confirm it with your own playback test.",
};
export function unverifiedNotice(e: unknown): string | null {
  const word = evidenceWord(e);
  return Object.hasOwn(NOTICE, word) ? NOTICE[word] ?? null : null;
}

export const SEVERITY_ORDER = ["veto", "warn", "risk", "info"] as const;
function sevRank(s: string): number {
  const i = (SEVERITY_ORDER as readonly string[]).indexOf(s);
  return i === -1 ? SEVERITY_ORDER.length : i;
}
/** Fusion's order (veto, warn, risk, info), stable within a severity; unknown severities last. */
export function sortIssues(issues: Issue[]): Issue[] {
  return (Array.isArray(issues) ? issues : [])
    .map((issue, i) => [issue, i] as const)
    .sort((a, b) => sevRank(a[0].severity) - sevRank(b[0].severity) || a[1] - b[1])
    .map(([issue]) => issue);
}

export const HDR_NOT_VERIFIED = "HDR path not verified";
/** Sorted issues without the INFO-level hdr_uncertain lines; those become ONE note naming the weakest confidence.
 *  A higher-severity hdr_uncertain (none exists today, playback.py:284) stays in the list (R28). */
export function foldIssues(issues: Issue[]): { issues: Issue[]; hdrNote: string | null } {
  const sorted = sortIssues(issues);
  const isFoldable = (i: Issue) => i.code === "hdr_uncertain" && i.severity === "info";
  const folded = sorted.filter(isFoldable);
  const rest = sorted.filter((i) => !isFoldable(i));
  if (folded.length === 0) return { issues: rest, hdrNote: null };
  const weakest = folded
    .map((i) => evidenceWord(i.confidence))
    .sort((a, b) => EVIDENCE_WORDS.indexOf(b) - EVIDENCE_WORDS.indexOf(a))[0];
  return { issues: rest, hdrNote: `${HDR_NOT_VERIFIED} (${weakest})` };
}
/** The label above the notes of a row that will not play: they do not matter until the cause of the veto is gone. */
export const NOT_RELEVANT_TEXT = "Not relevant while it cannot play on this player:";
/** A row that will not play because of a veto lists only the veto lines as live; the other notes (for example a
 *  subtitle warning under a FAT32 veto) go apart, to be shown under NOT_RELEVANT_TEXT. Any other row keeps every note. */
export function splitBlocked(issues: Issue[], verdict: unknown): { shown: Issue[]; aside: Issue[] } {
  const list = Array.isArray(issues) ? issues : [];
  const vetoes = list.filter((i) => i.severity === "veto");
  if (verdict !== "WONT_PLAY" || vetoes.length === 0) return { shown: list, aside: [] };
  return { shown: vetoes, aside: list.filter((i) => i.severity !== "veto") };
}
/** The notes set apart by splitBlocked, as lines (the HDR note folded in as elsewhere). */
export function asideLines(aside: Issue[]): string[] {
  const { issues, hdrNote } = foldIssues(aside);
  return [...issues.map(issueLine), ...(hdrNote ? [hdrNote] : [])];
}
/** The CLI's own issue line format: "[severity/confidence] message". */
export function issueLine(i: Issue): string { return `[${i.severity}/${i.confidence}] ${i.message}`; }

export function scoreText(score: number, range: number[] | undefined): string {
  const s = Math.round(score);
  if (!Array.isArray(range) || range.length !== 2 || typeof range[0] !== "number" || typeof range[1] !== "number") return `${s}`;
  const lo = Math.round(range[0]);
  const hi = Math.round(range[1]);
  return lo === hi ? `${s}` : `${s} (range ${lo}-${hi})`;
}

export function bestPlayerHeadline(bp: BestPlayer): string {
  if (bp.verdict === "WONT_PLAY") return "No player on this device will play it";
  return bp.switch ? `Better player: ${bp.label}` : `Keep the default player: ${bp.label}`;
}

export const DEVICE_NAMES: Record<string, string> = {
  sony_bravia_8_ii: "Sony Bravia 8 II", galaxy_tab_s9_ultra: "Galaxy Tab S9 Ultra", vivobook_pro_16x: "Vivobook Pro 16X",
};
/** The fixed device order used everywhere: TV, laptop, tablet. Others come after, in their own order. */
const FIXED_DEVICES: readonly string[] = supportedDevicesJson.devices.map((d) => d.id);
export function deviceOrder(id: string): number {
  const i = FIXED_DEVICES.indexOf(id);
  return i === -1 ? FIXED_DEVICES.length : i;
}
export function deviceName(id: string): string { return Object.hasOwn(DEVICE_NAMES, id) ? DEVICE_NAMES[id] : id; }

export const SHOWN_AS: Record<string, string> = {
  dolby_vision: "Dolby Vision", hdr10plus: "HDR10+", hdr10: "HDR10", hlg: "HLG", sdr: "SDR", broken: "a broken picture",
};
export function formatCreditText(d: FormatCreditRemoved): string {
  const shown = Object.hasOwn(SHOWN_AS, d.shown_as) ? SHOWN_AS[d.shown_as] : String(d.shown_as);
  const [m1, m2] = Array.isArray(d.measured) ? d.measured : [null, null];
  const tail = typeof m1 !== "number" || typeof m2 !== "number"
    ? "no measured scores, so a tie"
    : d.winner == null
      ? `measured picture ${m1.toFixed(1)} vs ${m2.toFixed(1)}, a tie`
      : `measured picture ${m1.toFixed(1)} vs ${m2.toFixed(1)}, ${d.winner} is ahead`;
  return `Format credit not counted on this player: ${d.a} vs ${d.b} (${d.rule}; the winning format is shown as ${shown}; ${tail})`;
}

export const FS_NAMES: Record<string, string> = { fat32: "FAT32", exfat: "exFAT", ntfs: "NTFS" };
export const AUDIO_NAMES: Record<string, string> = { tv_speakers: "TV speakers", soundbar: "Soundbar", avr: "AV receiver" };

export function usbLine(r: PlaybackResult): string | null {
  if (!r.usb_filesystem) return null;
  const name = Object.hasOwn(FS_NAMES, r.usb_filesystem) ? FS_NAMES[r.usb_filesystem] : r.usb_filesystem;
  const from = r.usb_filesystem_source === "settings" ? " (from your settings)"
    : r.usb_filesystem_source === "cli" ? " (chosen for this run)" : "";
  return `USB file system: ${name}${from}`;
}

export const PARTIAL_TEXT = "Partial download: only part of the file was probed, so some facts are not verified.";

export function basename(path: string): string {
  const parts = String(path).split(/[\\/]/);
  return parts[parts.length - 1] || String(path);
}
export function recordName(rec: ScoreRecord): string {
  return rec.source?.real_name || (rec.source?.path ? basename(rec.source.path) : "") || rec.id;
}

export interface PlayerRow { key: string; playerId: string; playerLabel: string; isDefault: boolean; result: PlaybackResult; }
export interface DeviceGroup { deviceId: string; deviceLabel: string; players: PlayerRow[]; best: BestPlayer | null; }

/** Playback rows grouped per device: the fixed device order (TV, laptop, tablet), then the devices-document order (unknown devices/players after, in key order). */
export function groupPlayback(record: ScoreRecord, devices: DevicesDocument | null): DeviceGroup[] {
  const groups = new Map<string, DeviceGroup>();
  const order = (devices?.devices ?? []).map((d) => d.id);
  for (const [key, result] of Object.entries(record.playback ?? {})) {
    const cut = key.indexOf("/");
    const deviceId = cut === -1 ? key : key.slice(0, cut);
    const playerId = cut === -1 ? "" : key.slice(cut + 1);
    const dev = devices?.devices.find((d) => d.id === deviceId);
    const pl = dev?.players.find((p) => p.id === playerId);
    if (!groups.has(deviceId)) {
      groups.set(deviceId, { deviceId, deviceLabel: dev?.label ?? deviceName(deviceId), players: [],
                             best: record.best_player && Object.hasOwn(record.best_player, deviceId)
                               ? record.best_player[deviceId] ?? null : null });
    }
    groups.get(deviceId)!.players.push({ key, playerId, playerLabel: pl?.label ?? playerId, isDefault: pl?.default ?? false, result });
  }
  const rank = (id: string) => { const i = order.indexOf(id); return i === -1 ? order.length : i; };
  const out = [...groups.values()].sort((a, b) => deviceOrder(a.deviceId) - deviceOrder(b.deviceId) || rank(a.deviceId) - rank(b.deviceId));
  for (const g of out) {
    const pOrder = devices?.devices.find((d) => d.id === g.deviceId)?.players.map((p) => p.id) ?? [];
    const pr = (id: string) => { const i = pOrder.indexOf(id); return i === -1 ? pOrder.length : i; };
    g.players.sort((a, b) => pr(a.playerId) - pr(b.playerId));
  }
  return out;
}

// ── plain-language helpers for the answer card (Compare result) ────────────────────────────────────────────

export function ordinal(n: number): string {
  const tail = n % 100;
  if (tail >= 11 && tail <= 13) return `${n}th`;
  return `${n}${["th", "st", "nd", "rd"][n % 10 > 3 ? 0 : n % 10]}`;
}

/** The word for how far first place is ahead of second, from the two quality scores. For two versions the scores
 *  always add up to 100, so the numbers themselves are never a headline. */
export function confidenceWord(first: number | null, second: number | null): string | null {
  if (first === null || second === null) return null;
  const diff = first - second;
  if (diff < 15) return "near tie";
  if (diff <= 40) return "slight edge";
  return "clear win";
}

/** Dashes are never shown on screen: any long dash in backend text becomes a comma. */
export function noLongDashes(text: string): string {
  return text.replace(/\s*[\u2013\u2014]\s*/g, ", ");
}

/** The first sentence of a text, ending with a full stop. */
export function firstSentence(text: string): string {
  const clean = noLongDashes(String(text)).replace(/\s+/g, " ").trim();
  const cut = /^(.*?[a-z0-9)"'][.!?])(\s|$)/i.exec(clean);
  const one = (cut ? cut[1] : clean).trim();
  return /[.!?]$/.test(one) ? one : `${one}.`;
}

const HDR_WORDS: Record<string, string> = {
  dolbyvision: "Dolby Vision", hdr10plus: "HDR10+", hdr10: "HDR10", hlg: "HLG", sdr: "SDR",
};
/** "dolby_vision" or "HDR10+" as the name a person knows. Unknown words are shown as they came. */
export function hdrWord(value: string): string {
  const key = String(value).toLowerCase().replace(/\+/g, "plus").replace(/[^a-z0-9]/g, "");
  return Object.hasOwn(HDR_WORDS, key) ? HDR_WORDS[key] : String(value);
}

const tokensOf = (name: string): string[] => name.split(/[\s._-]+/).filter(Boolean);

/** The part of two names that tells them apart. Short names stay whole; long release names lose the words they
 *  share ("Obsession 2025 UHD ..."), keep the LAST distinguishing words (the release group, MULTi, the container sit
 *  at the end), and fall back to the whole name when nothing would be left or the two would read the same. */
export function distinguishingNames(a: string, b: string): [string, string] {
  const ta = tokensOf(a);
  const tb = tokensOf(b);
  if (ta.length < 4 || tb.length < 4) return [a, b];
  const seenA = new Set(ta.map((t) => t.toLowerCase()));
  const seenB = new Set(tb.map((t) => t.toLowerCase()));
  const restA = ta.filter((t) => !seenB.has(t.toLowerCase())).slice(-6);
  const restB = tb.filter((t) => !seenA.has(t.toLowerCase())).slice(-6);
  const x = restA.length ? restA.join(" ") : a;
  const y = restB.length ? restB.join(" ") : b;
  return x === y ? [a, b] : [x, y];
}

const alnum = (s: string): string => s.toLowerCase().replace(/[^a-z0-9]/g, "");
const dropExtension = (s: string): string => s.replace(/\.[A-Za-z0-9]{2,4}$/, "");

/** The visible title of a report from the two version names the report is about. Order is kept (the report's own
 *  VIDEO1 then VIDEO2), so "A vs B" and "B vs A" are never mixed up. */
export function pairTitle(pair: readonly [string, string]): string {
  const [x, y] = distinguishingNames(pair[0], pair[1]);
  return `${x} vs ${y}`;
}

/** A shortened report stem "start~end" or "start~middle~end" (engine f0cbfed0 and later) fits a version when its
 *  name starts with the start, ends with the end, and holds the middle in between (letters and digits only). */
function fitsShortStem(parts: string[], version: string): boolean {
  const name = alnum(dropExtension(version));
  const head = parts[0], tail = parts[parts.length - 1];
  if (head === "" || tail === "" || head.length + tail.length > name.length || !name.startsWith(head) || !name.endsWith(tail)) return false;
  let at = head.length;
  for (const mid of parts.slice(1, -1)) {
    const found = name.indexOf(mid, at);
    if (mid === "" || found < 0 || found + mid.length > name.length - tail.length) return false;
    at = found + mid.length;
  }
  return true;
}

/** The visible title of an older report that carries no pair. Files on disk are named
 *  "<one>_vs_<two>_<mode>_<id>.<ext>" from shortened names. Older engines cut every version of one movie to the same
 *  stem; newer ones keep the start and the end ("start~end", or "start~middle~end" when only the middle differs).
 *  This can only guess: it never maps both sides to the same version, and gives the plain stems (with " ... " for
 *  the cut, never the raw "~") when the guess is ambiguous. The file name itself never changes. */
export function reportTitle(fileName: string, versions: string[]): string {
  const m = /^(.+?)_vs_(.+)_(?:accurate|fast)_[0-9a-f]+\.[A-Za-z0-9]+$/.exec(fileName);
  if (!m) return fileName;
  const plain = (part: string): string => part.split("~").map((p) => p.replace(/_+/g, " ").trim()).filter((p) => p !== "").join(" ... ");
  const pool = versions.filter((v) => alnum(v) !== "");
  const matches = (part: string): string[] => {
    if (part.includes("~")) return pool.filter((v) => fitsShortStem(part.split("~").map(alnum), v));
    const p = alnum(part);
    const exact = pool.filter((v) => alnum(dropExtension(v)) === p || alnum(v) === p);
    if (exact.length > 0) return exact;
    return pool.filter((v) => p !== "" && (alnum(v).startsWith(p) || p.startsWith(alnum(dropExtension(v)))));
  };
  const first = matches(m[1]);
  const second = matches(m[2]);
  // a stem that fits several versions says nothing about which one this report is about
  if (first.length !== 1 || second.length !== 1 || first[0] === second[0]) return `${plain(m[1])} vs ${plain(m[2])}`;
  return pairTitle([first[0], second[0]]);
}

// ── facts read from one media record (used by the Compare result) ───────────────────────────────────────────
type Obj = Record<string, unknown>;
const isObj = (v: unknown): v is Obj => v !== null && typeof v === "object" && !Array.isArray(v);
const own = (v: unknown, k: string): unknown => (isObj(v) && Object.prototype.hasOwnProperty.call(v, k) ? v[k] : undefined);
const num = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);
const str = (v: unknown): string | null => (typeof v === "string" && v !== "" ? v : null);
const NOT_KNOWN = "not known";

export function partial(record: unknown): boolean {
  const coverage = own(own(record, "source"), "probe_coverage");
  return own(own(record, "source"), "partial") === true || (typeof coverage === "string" && coverage !== "full");
}

/** "3840 x 2160", or null when the size is not known. */
export function sizeLabel(record: unknown): string | null {
  const video = own(record, "video");
  const w = num(own(video, "width")), h = num(own(video, "height"));
  return w !== null && h !== null ? `${w} x ${h}` : null;
}

/** The name people use for a picture size ("4K", "1080p"), or null. */
export function resolutionLabel(record: unknown): string | null {
  const video = own(record, "video");
  const w = num(own(video, "width")), h = num(own(video, "height"));
  if (w === null && h === null) return null;
  if ((w ?? 0) >= 3400 || (h ?? 0) >= 2000) return "4K";
  if ((w ?? 0) >= 2400 || (h ?? 0) >= 1300) return "1440p";
  if ((w ?? 0) >= 1700 || (h ?? 0) >= 1000) return "1080p";
  if ((w ?? 0) >= 1200 || (h ?? 0) >= 700) return "720p";
  return sizeLabel(record);
}

/** HDR formats found in the file, as words ("Dolby Vision, HDR10"), or null when none were found. */
export function hdrFormatsOf(record: unknown): string | null {
  const formats = own(own(record, "hdr"), "formats");
  return Array.isArray(formats) && formats.length > 0 ? formats.map((f) => hdrWord(String(f))).join(", ") : null;
}

/** Transfer characteristics that mean standard dynamic range (the engine's list). One that was not actually read never counts. */
const SDR_TRANSFERS = new Set(["bt709", "smpte170m", "bt470m", "bt470bg", "smpte240m", "linear", "iec61966-2-1", "iec61966-2-4",
  "bt1361e", "bt2020-10", "bt2020-12", "gamma22", "gamma28"]);

/** Observed HDR: formats when found; SDR only when the whole file was read and nothing undecided remains. */
export function hdrSummary(record: unknown): string {
  const found = hdrFormatsOf(record);
  if (found !== null) return found;
  const hdr = own(record, "hdr");
  if (!Array.isArray(own(hdr, "formats"))) return NOT_KNOWN;
  if (partial(record)) return SDR_TRANSFERS.has(String(own(own(record, "video"), "color_transfer") ?? "").toLowerCase()) ? "SDR" : NOT_KNOWN;
  const codec = str(own(own(record, "video"), "codec"));
  const dv = str(own(own(hdr, "dolby_vision"), "status"));
  if ((codec === "hevc" || codec === "h265") && (dv === null || dv === "unknown")) return "no HDR found (Dolby Vision not checked)";
  return "SDR";
}

/** "SDR" or the HDR formats, for a badge; null when this is not known. */
export function hdrBadge(record: unknown): string | null {
  const text = hdrSummary(record);
  return text === NOT_KNOWN || text.startsWith("no HDR found") ? null : text;
}

const OBJECT_WORDS: Record<string, string> = { atmos: "Atmos", dtsx: "DTS:X" };

/** Atmos and DTS:X from the audio tracks' object_audio facts (or one on the record itself). */
export function objectAudioOf(record: unknown): string[] {
  const tracks = own(record, "audio");
  const values = [own(record, "object_audio"), ...(Array.isArray(tracks) ? tracks.map((t) => own(t, "object_audio")) : [])];
  const words = values.map((v) => (typeof v === "string" ? v.toLowerCase().replace(/[^a-z]/g, "") : ""))
    .filter((v) => Object.prototype.hasOwnProperty.call(OBJECT_WORDS, v)).map((v) => OBJECT_WORDS[v]);
  return [...new Set(words)];
}


// ── what a player will really give, and what to check before keeping (one source for every screen) ───────────

/** "HDR10 (Dolby Vision layer ignored)" becomes "HDR10": engine remarks in brackets are not for the screen. */
export function hdrPlain(v: string): string {
  return hdrWord(v.replace(/\s*\([^)]*\)/g, "").trim() || v);
}

/** The picture bitrate of a record, labelled by where the engine got it: read from the stream, estimated from the file
 *  size minus the sound, or a whole-file rate when the source is not stated. Null when no rate is known. */
export function bitrateLabel(record: unknown, kbps?: number | null): { text: string; estimated: boolean } | null {
  const v = own(record, "video");
  const value = kbps !== undefined ? kbps : own(v, "bitrate_kbps");
  if (typeof value !== "number" || !Number.isFinite(value) || value <= 0) return null;
  const n = Math.round(value).toLocaleString("en-US");
  const source = own(v, "bitrate_source");
  if (source === "stream") return { text: `${n} kb/s (from the video track)`, estimated: false };
  if (source === "container_minus_audio") return { text: `about ${n} kb/s (estimated: file total minus audio)`, estimated: true };
  return { text: `about ${n} kb/s (estimated, whole file)`, estimated: true };
}

/** The words for a missing picture bitrate. A part of a file cannot say what the whole file records. */
export function noBitrateText(record: unknown): string {
  return partial(record) || !isObj(record) ? "bitrate not known" : "bitrate not recorded in the file";
}

/** "variable frame rate (12.05 to 24.39 fps)", or null when the engine did not find a variable frame rate. */
export function frameRateText(record: unknown): string | null {
  const video = own(record, "video");
  if (own(video, "fps_mode") !== "vfr") return null;
  const low = num(own(video, "fps_min")), high = num(own(video, "fps_max"));
  return `variable frame rate${low !== null && high !== null ? ` (${low.toFixed(2)} to ${high.toFixed(2)} fps)` : ""}`;
}

/** HDR formats from best to weakest. A file is compared by its BEST format, never by how many formats it lists. */
const HDR_STRENGTH: Record<string, number> = { dolbyvision: 4, hdr10plus: 3, hdr10: 2, hlg: 1, sdr: 0 };
const hdrKey = (v: unknown): string => String(v).toLowerCase().replace(/\+/g, "plus").replace(/[^a-z0-9]/g, "");
/** The strength of the best HDR format in a list (-1 for an empty list), for comparing two files. */
export function bestHdrRank(formats: readonly unknown[]): number {
  return formats.reduce<number>((best, f) => Math.max(best, Object.hasOwn(HDR_STRENGTH, hdrKey(f)) ? HDR_STRENGTH[hdrKey(f)] : 1), -1);
}
/** The strength of the picture a player really shows for one file: 4 Dolby Vision, 3 HDR10+, 2 HDR10, 1 HLG, 0 SDR, -1 a
 *  broken picture; null when this is not known. The engine's class decides: its words carry remarks, such as
 *  "SDR (tone-mapped)", and are only read for older results that have no class. */
export function shownHdrRank(playback: unknown): number | null {
  const shown = own(playback, "effective_hdr_class") ?? own(playback, "effective_hdr");
  if (typeof shown !== "string") return null;
  const key = hdrKey(hdrPlain(shown));
  if (key === "broken" || key === "wrongcolours") return -1;
  return Object.hasOwn(HDR_STRENGTH, key) ? HDR_STRENGTH[key] : null;
}
/** Two rates within 2% of each other count as equal in every sentence the screens write. */
export function sameRate(a: number, b: number): boolean {
  return Math.abs(a - b) <= 0.02 * Math.max(Math.abs(a), Math.abs(b));
}

/** The sound word a player gives ("Atmos bed only" when it plays the Atmos track without its height sound), or null
 *  when the player gives no special sound. */
export function playerAudioBadge(effectiveAudio: string | null | undefined): string | null {
  const text = effectiveAudio ?? "";
  if (/silent by default/i.test(text)) return "Silent until you switch audio track";
  if (/atmos bed only/i.test(text)) return "Atmos bed only";
  if (/atmos/i.test(text)) return "Atmos";
  if (/dts[:\s-]?x/i.test(text)) return "DTS:X";
  return null;
}

const issuesOf = (v: unknown): Issue[] => (Array.isArray(v) ? v.filter((i): i is Issue => isObj(i) && typeof i.code === "string") : []);

const capital = (s: string): string => (s === "" ? s : s[0].toUpperCase() + s.slice(1));
const stripStop = (s: string): string => s.trim().replace(/[.!?]+$/, "");

/** What the saved audio route does to an Atmos bed: the sentence stays the same, the route says what you hear instead. */
const ATMOS_ROUTE: Record<string, string> = {
  tv_speakers: ", so your TV speakers get standard surround",
  soundbar: ", so your soundbar gets standard surround, not Atmos",
  avr: ", so your receiver gets standard surround, not Atmos",
};

/** Two things a person needs apart: what the player is expected to show, and whether that is in doubt. The picture is
 *  null when the file will not play or shows plain SDR; `confirmed` is false when the engine marked the picture path as
 *  resting on weak evidence (an INFO issue, so the verdict itself still reads "plays well"). */
export function hdrClaim(row: { verdict: string; hdr?: string | null; issues?: unknown }): { shown: string | null; confirmed: boolean } {
  if (row.verdict === "WONT_PLAY" || !row.hdr) return { shown: null, confirmed: true };
  const shown = hdrPlain(row.hdr);
  const unsure = issuesOf(row.issues).some((i) => i.code === "hdr_uncertain" || (i.code === "unverified_path" && String(i.rule ?? "").startsWith("hdr_map")));
  return shown === "SDR" ? { shown: null, confirmed: true } : { shown, confirmed: !unsure };
}

/** Picture subtitles next to text ones: only a part of them is certain not to show. */
export const subtitlesPartly = (record: unknown): boolean => {
  const s = own(record, "subtitles");
  const drawn = Array.isArray(s) ? s.map((t) => /pgs|dvd|vobsub|dvb/i.test(String(own(t, "format") ?? ""))) : [];
  return drawn.includes(true) && drawn.includes(false);
};

/** What to check before keeping a version, from what one player says about it (plain sentences, none dropped):
 *  storage limits, subtitles that will not show, the Atmos bed only, a silent start, HDR that is not confirmed and what
 *  the fallback would be. A file that will not play gets only the reason it is blocked: no sound, subtitle or picture
 *  advice for a file that cannot be opened. Full results that carry no issue list give only what the effective sound and
 *  picture words say. */
export function playerLimits(input: { issues?: unknown; effectiveAudio?: string | null; effectiveHdr?: string | null; record?: unknown;
  verdict?: string | null; audioOutput?: string | null; language?: string | null }): string[] {
  const issues = issuesOf(input.issues);
  const has = (code: string) => issues.find((i) => i.code === code);
  if (input.verdict === "WONT_PLAY") {
    const reasons = sortIssues(issues).filter((i) => i.severity === "veto");
    return [...new Set(reasons.map((i) => i.code === "fat32_limit"
      ? "The file is over 4 GB and the USB drive is FAT32, so it cannot be used from that drive"
      : capital(stripStop(noLongDashes(i.message)))))];
  }
  const subs = own(input.record, "subtitles");
  const count = Array.isArray(subs) ? subs.length : 0;
  const out: string[] = [];
  const fat = has("fat32_limit");
  if (fat !== undefined) {
    out.push(fat.severity === "veto" ? "The file is over 4 GB and the USB drive is FAT32, so it cannot be used from that drive"
      : "The file is over 4 GB and your USB drive format is not chosen, so it will play only from an exFAT or NTFS drive");
  }
  if (has("no_usable_subtitles") !== undefined) {
    const some = count > 0 && subtitlesPartly(input.record);
    if (some) out.push("Some of its built-in subtitles may not show on this player");
    else out.push(count > 0 ? `Its ${count} built-in subtitle track${count === 1 ? "" : "s"} will not show on this player`
      : "Its built-in subtitles will not show on this player");
  }
  if (/atmos bed only/i.test(input.effectiveAudio ?? "")) {
    out.push(`Atmos plays without its height sound${Object.hasOwn(ATMOS_ROUTE, input.audioOutput ?? "") ? ATMOS_ROUTE[input.audioOutput as string] : ""}`);
  }
  if (has("many_subtitle_tracks") !== undefined) {
    out.push(count > 0 ? `It has ${count} subtitle tracks, more than this player was tested with` : "It has more subtitle tracks than this player was tested with");
  }
  if (has("default_audio_silent") !== undefined || /silent by default/i.test(input.effectiveAudio ?? "")) {
    out.push("It starts silent on this player until you switch the audio track");
  }
  if (has("audio_language_mismatch") !== undefined) {
    if (hasUnlabelledSound(input.record)) out.push(`${input.language ?? "Your language"} is not confirmed: a sound track has no language label`);
    else out.push(input.language ? `No ${input.language} sound track plays on this player` : "No sound track in your language plays on this player");
  }
  const claim = hdrClaim({ verdict: input.verdict ?? "PLAYS_WELL", hdr: input.effectiveHdr, issues });
  if (claim.shown !== null && !claim.confirmed) {
    out.push(`Not confirmed that ${claim.shown} shows on this player`);
    const layers = own(own(input.record, "hdr"), "formats");
    const hasBase = Array.isArray(layers) && layers.some((f) => hdrKey(f) === "hdr10");
    if (hasBase && (claim.shown === "Dolby Vision" || claim.shown === "HDR10+")) out.push("If it does not, the HDR10 picture in the file shows instead");
  }
  return out;
}

/** The limits of several tied versions: a sentence every listed version has is said once, the rest stay under the
 *  version they belong to. One version keeps all its limits as its own shared line. */
export function sharedLimits(perVersion: ReadonlyArray<{ name: string; limits: readonly string[] }>): { shared: string[]; each: Array<{ name: string; limits: string[] }> } {
  if (perVersion.length === 0) return { shared: [], each: [] };
  if (perVersion.length === 1) return { shared: [...perVersion[0].limits], each: [] };
  const shared = perVersion[0].limits.filter((l) => perVersion.every((v) => v.limits.includes(l)));
  return { shared: [...new Set(shared)], each: perVersion.map((v) => ({ name: v.name, limits: v.limits.filter((l) => !shared.includes(l)) })) };
}

/** "Check before keeping: a. b." for the answer card and the player rows, or null when there is nothing to check. */
export function checkBeforeKeeping(limits: readonly string[]): string | null {
  return limits.length === 0 ? null : `Check before keeping: ${limits.join(". ")}.`;
}

/** The confidence word of the rule that blocks playback. A "Will not play" result rests on its blocking rule, not on
 *  the weakest rule used for the score, so the strongest veto's own confidence is shown. */
export function blockingEvidence(verdict: string, evidence: string | null | undefined, issues: unknown): string | null | undefined {
  if (verdict !== "WONT_PLAY") return evidence;
  const vetoes = issuesOf(issues).filter((i) => i.severity === "veto").map((i) => evidenceWord(i.confidence));
  if (vetoes.length === 0) return evidence;
  return vetoes.sort((a, b) => EVIDENCE_WORDS.indexOf(a) - EVIDENCE_WORDS.indexOf(b))[0];
}

/** The score and "You will see" lines of one player result. A file that will not play shows no score and no picture,
 *  only the reason it is blocked (the engine still computes both, but they would not be real). */
export function playbackLines(result: { verdict: string; score?: number | null; score_range?: number[]; effective_hdr?: string | null;
  effective_audio?: string | null; issues?: unknown }): { score: string | null; seen: string } {
  if (result.verdict === "WONT_PLAY") {
    const veto = sortIssues(issuesOf(result.issues)).find((i) => i.severity === "veto");
    return { score: null, seen: veto !== undefined ? `Nothing: it will not play (${noLongDashes(veto.message)})` : "Nothing: it will not play" };
  }
  const score = typeof result.score === "number" && Number.isFinite(result.score) ? scoreText(result.score, result.score_range) : null;
  // The same derivation as the caution (hdrClaim): a picture path resting on weak evidence is "expected", never "you will see".
  const claim = hdrClaim({ verdict: result.verdict, hdr: result.effective_hdr, issues: result.issues });
  const picture = claim.shown !== null && !claim.confirmed ? `You are expected to see: ${claim.shown} (not confirmed)`
    : `You will see: ${result.effective_hdr ?? "not known"}`;
  return { score, seen: `${picture}; audio: ${result.effective_audio ?? "none"}` };
}

/** The picture a player gives, for a badge, a table cell or a short note, from the same derivation as the caution
 *  (hdrClaim): "Dolby Vision expected" (short) or "Dolby Vision expected (not confirmed)" (long) when it is not
 *  confirmed, the plain picture word when it is. Null when there is no picture word. */
export function hdrSeen(row: { verdict: string; hdr?: string | null; issues?: unknown }, long = false): string | null {
  if (!row.hdr) return null;
  const claim = hdrClaim(row);
  if (claim.shown !== null && !claim.confirmed) return long ? `${claim.shown} expected (not confirmed)` : `${claim.shown} expected`;
  return hdrPlain(row.hdr);
}

// ── plain words for the facts behind a Quick order ─────────────────────────────────────────────────────────────

const UNKNOWN_FACT: Record<string, string> = {
  width: "picture size could not be read", hdr: "HDR type not confirmed", bitrate: "bitrate not known",
  lossless_audio: "not known whether any sound track is lossless",
};
/** One engine limitation ("unknown hdr") as a plain phrase; text that is already plain is kept. Never a raw key. */
export function plainLimitation(text: string): string {
  if (/^wont_play\b/i.test(text.trim())) return "will not play on this player, so it is left out of the order";
  const m = /^unknown\s+([a-z_]+)$/i.exec(text.trim());
  if (m === null) return noLongDashes(text.replace(/_/g, " "));
  const key = m[1].toLowerCase();
  return Object.hasOwn(UNKNOWN_FACT, key) ? UNKNOWN_FACT[key] : `${key.replace(/_/g, " ")} not known`;
}

const CODEC_WORDS: Record<string, string> = {
  truehd: "TrueHD", dtshdma: "DTS-HD MA", dtshd: "DTS-HD MA", dts: "DTS", flac: "FLAC", alac: "ALAC", eac3: "Dolby Digital Plus",
  ac3: "Dolby Digital", opus: "Opus", aac: "AAC",
};
/** The codec by name, with the verified profile where it matters: a DTS track is "DTS-HD MA" only when its profile says so. */
function codecWord(t: unknown): string {
  const raw = str(own(t, "codec"));
  if (raw === null) return "audio";
  const key = raw.toLowerCase().replace(/[^a-z0-9]/g, "");
  const profile = (str(own(t, "profile")) ?? "").toLowerCase();
  if (key === "dts" || key === "dtshd" || key === "dtshdma") {
    if (key === "dtshdma" || /\bma\b|master/.test(profile)) return "DTS-HD MA";
    if (/hra|high.?res/.test(profile)) return "DTS-HD HRA";
    return "DTS";
  }
  if (key.startsWith("pcm")) return "Uncompressed"; // "pcm_s16le" and its relatives
  return Object.hasOwn(CODEC_WORDS, key) ? CODEC_WORDS[key] : raw.toUpperCase();
}

/** The language a track is labelled with; "und" and an empty label are none. */
const labelOf = (t: unknown): string | null => { const l = str(own(t, "lang")); return l === null || /^(und|mul|zxx)$/i.test(l) ? null : l; };
export const hasUnlabelledSound = (record: unknown): boolean => { const a = own(record, "audio"); return Array.isArray(a) && a.some((t) => labelOf(t) === null); };

/** One sound track as words: codec and profile, channel layout, language ("language not labelled" when the file has none). */
function trackText(t: unknown, language: (code: string) => string): string {
  const channels = str(own(t, "channels_label")) ?? (num(own(t, "channels")) ? `${num(own(t, "channels"))} channels` : null);
  const lang = labelOf(t);
  return [`${codecWord(t)}${channels !== null ? ` ${channels}` : ""}`, lang !== null ? language(lang) : "language not labelled"].join(", ");
}

/** Whether the lossless flag of this record was checked against the whole file. A start-only read only shows what the file header lists. */
export const losslessVerified = (record: unknown): boolean => str(own(own(record, "source"), "probe_coverage")) === "full";

/** The sound tracks of a record, one line per distinct description (identical tracks are counted, not repeated). A lossless
 *  flag is worded as a fact only when the whole file was read; otherwise it is "listed as lossless in the file header". */
export function trackLines(record: unknown, language: (code: string) => string): Array<{ text: string; lossless: boolean; count: number; line: string }> {
  const tracks = own(record, "audio");
  if (!Array.isArray(tracks)) return [];
  const verified = losslessVerified(record);
  const seen = new Map<string, { text: string; lossless: boolean; count: number }>();
  for (const t of tracks) {
    const text = trackText(t, language);
    const lossless = own(t, "lossless") === true;
    const key = `${text}|${lossless}`;
    const hit = seen.get(key);
    if (hit !== undefined) hit.count += 1; else seen.set(key, { text, lossless, count: 1 });
  }
  return [...seen.values()].map((s) => ({
    ...s,
    line: `${s.text}${s.lossless ? (verified ? ", lossless" : ", listed as lossless in the file header (not verified)") : ""}${s.count > 1 ? ` (${s.count} tracks)` : ""}`,
  }));
}

/** "TrueHD 8 channels, English" for each distinct lossless sound track of a record, or [] when it has none. */
export function losslessTracks(record: unknown, language: (code: string) => string): string[] {
  return trackLines(record, language).filter((t) => t.lossless).map((t) => t.text);
}

/** How many frames were checked for Dolby Vision and HDR10+, from the sample sizes the engine records. A record made before
 *  the engine kept them says "not recorded". */
export function scanCoverage(record: unknown): string[] {
  const hdr = own(record, "hdr");
  const dv = own(hdr, "dolby_vision"), plus = own(hdr, "hdr10plus");
  const dvStop = str(own(dv, "stop_reason")), plusStop = str(own(plus, "stop_reason"));
  const frames = (v: unknown) => num(own(v, "frames_scanned"));
  const out: string[] = [];
  if (dvStop === null && plusStop === null) return ["Dolby Vision and HDR10+ sample sizes: not recorded"];
  if (dvStop !== null) {
    const n = frames(dv);
    out.push(dvStop === "signalling_only" ? "Dolby Vision: only the file's signalling was read, no picture frames were checked"
      : dvStop === "whole_file" ? `Dolby Vision: the whole file was read${n !== null ? ` (${n.toLocaleString("en-US")} frames)` : ""}`
        : dvStop === "not_hevc" ? "Dolby Vision: not looked for, the video is not HEVC"
          : dvStop === "not_read" ? "Dolby Vision: could not be read" : "Dolby Vision: sample size not recorded");
  } else out.push("Dolby Vision: sample size not recorded");
  if (plusStop !== null) {
    const n = frames(plus);
    out.push(plusStop === "first_frames_only" ? `HDR10+: only ${n !== null ? `the first ${n} frames` : "a few frames"} at the start were checked, not the whole film`
      : plusStop === "not_pq" ? "HDR10+: not looked for, the picture is not HDR10 style"
        : plusStop === "not_read" ? "HDR10+: the sample could not be read" : "HDR10+: sample size not recorded");
  } else out.push("HDR10+: sample size not recorded");
  return out;
}

/** A ranking rule from the engine ("CONTAINER: MKV > MP4", "AUDIO_QUALITY") as a plain clause: "MKV is preferred over MP4". */
export function ruleText(rule: string | null | undefined): string {
  if (rule === null || rule === undefined || rule === "") return "a preference rule applied";
  if (rule === "AUDIO_QUALITY") return "its sound is better";
  if (rule === "LENGTH: LONGER > SHORTER") return "it is the longer one";
  const m = /^([A-Z_]+):\s*(.+?)\s*>\s*(.+)$/.exec(rule);
  if (m === null) return noLongDashes(rule);
  const plain = (s: string) => s.replace(/_/g, " ").replace(/^DOLBY VISION$/, "Dolby Vision");
  // The engine's bitrate rule compares kb/s values.
  const kbps = (s: string) => (Number.isFinite(Number(s)) ? Math.round(Number(s)).toLocaleString("en-US") : s);
  return m[1] === "BITRATE" ? `it has the higher bitrate (${kbps(m[2])} over ${kbps(m[3])} kb/s)` : `${plain(m[2])} is preferred over ${plain(m[3])}`;
}

const RULE_WORDS: Record<string, string> = { DOLBY_VISION: "Dolby Vision", HDR10_PLUS: "HDR10+", HDR10PLUS: "HDR10+" };
/** A format rule by name, as the engine's rule_words says it: "DYNAMIC_RANGE: DOLBY_VISION > SDR" is "the Dolby Vision over SDR rule". */
export function ruleName(rule: string | null | undefined): string {
  const text = String(rule ?? "");
  const cut = text.indexOf(":");
  const head = cut === -1 ? text : text.slice(0, cut);
  const parts = cut === -1 ? [] : text.slice(cut + 1).split(">").map((p) => p.trim());
  if (parts.length === 2 && parts.every((p) => p !== "")) {
    const [a, b] = parts.map((p) => (Object.hasOwn(RULE_WORDS, p.toUpperCase()) ? RULE_WORDS[p.toUpperCase()] : p.replace(/_/g, " ")));
    return head.trim().toUpperCase() === "BITRATE" ? "the higher bitrate rule" : `the ${a} over ${b} rule`;
  }
  return `the ${(head.trim() || "format").replace(/_/g, " ").toLowerCase()} rule`;
}

/** "by the Dolby Vision over SDR rule, although the measured pictures leaned to B by picture checks won: ..." (or "; the
 *  measured pictures leaned to A too ..."): the rule and what the measured pictures said, joined the way the engine's
 *  rule_sentence (videosuite/ranking.py) joins them. */
export function ruleLeanClause(rule: string | null | undefined, lean: string | null | undefined, winner: string, scoreGap?: number | null,
  facts?: LeanFacts): string {
  const said = pictureLeanText(lean, winner, scoreGap, facts);
  return `by ${ruleName(rule)}${said.startsWith("although") ? ", " : "; "}${said}`;
}

/** Why a pair was even on picture, as the engine writes it: "same", "even" (balanced) or "uncertain". Anything else is unknown. */
export type PictureBasis = "same" | "even" | "uncertain";
export function pictureBasis(value: unknown): PictureBasis | null {
  return value === "same" || value === "even" || value === "uncertain" ? value : null;
}

/** Picture checks (axes) won by the rule's winner, by its loser, and even: the basis of the lean (engine rule entries). */
export interface PictureChecks { winner: number; loser: number; even: number }
/** The two overall picture scores, the rule winner's and the loser's (engine rule entries). */
export interface PictureScores { winner: number; loser: number }
/** What a rule entry adds to its lean: the other file's name and, from engine f0cbfed0 on, the counts and scores. */
export interface LeanFacts { loser?: string; checks?: PictureChecks | null; scores?: PictureScores | null }

/** The engine's DEMOTED_TIE_GAP / CLOSE_SCORE_GAP. */
const CLOSE_SCORE_GAP = 1;
const LEAN_WORDS: Record<string, string> = {
  same: "the pictures measure the same", even: "the measured pictures showed no overall lead",
  uncertain: "the frames could not be matched well enough to call a picture difference",
};
const WITHIN = `the overall picture scores are within ${CLOSE_SCORE_GAP} point of each other`;
const count = (v: unknown): number | null => (typeof v === "number" && Number.isInteger(v) && v >= 0 ? v : null);
const score = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);
/** Counts only when all three are whole numbers; a missing or broken count is never read as 0. */
function checksOf(v: unknown): PictureChecks | null {
  const w = count(own(v, "winner")), l = count(own(v, "loser")), e = count(own(v, "even"));
  return w !== null && l !== null && e !== null ? { winner: w, loser: l, even: e } : null;
}
function scoresOf(v: unknown): PictureScores | null {
  const w = score(own(v, "winner")), l = score(own(v, "loser"));
  return w !== null && l !== null ? { winner: w, loser: l } : null;
}
/** "ETHEL won 2 picture checks, BYNDR won none, 6 were even" (the engine's checks_won_text). */
export function checksWonText(leader: string, other: string, leaderWon: number, otherWon: number, even: number): string {
  return `${leader} won ${leaderWon} ${leaderWon === 1 ? "picture check" : "picture checks"}, ${other} won ${otherWon ? otherWon : "none"}, `
    + `${even} ${even === 1 ? "was" : "were"} even`;
}
/** What the overall picture scores say beside a lean by picture checks won (the engine's lean_score_note without
 *  averages): said only when they are within 1 point or favour the file that won fewer checks; each number names its file. */
function leanScoreNote(leader: string, leaderScore: number, other: string, otherScore: number): string {
  const close = Math.abs(leaderScore - otherScore) < CLOSE_SCORE_GAP;
  if (otherScore > leaderScore) {
    const head = close ? `${WITHIN} and slightly favour ${other}` : `the overall picture scores favour ${other}`;
    return `${head} (${otherScore.toFixed(2)} for ${other}, ${leaderScore.toFixed(2)} for ${leader})`;
  }
  return close ? WITHIN : "";
}

/** What the measured pictures said about a pair a format rule decided, in the engine's own words (rule_sentence).
 *  `lean` is a file label, or "same" / "even" / "uncertain" (null: not recorded). A lean to a file names its basis, the
 *  picture checks won; the overall picture scores are a separate clause when they are close or favour the other file.
 *  `scoreGap` (the weighted score gap) only says "close" when the scores themselves were not recorded. */
export function pictureLeanText(lean: string | null | undefined, winner: string, scoreGap?: number | null, facts: LeanFacts = {}): string {
  const gapClose = typeof scoreGap === "number" && Number.isFinite(scoreGap) && scoreGap < CLOSE_SCORE_GAP;
  if (lean === null || lean === undefined || lean === "" || Object.hasOwn(LEAN_WORDS, lean)) {
    const words = lean === null || lean === undefined || lean === "" ? "the measured picture result was not recorded" : LEAN_WORDS[lean];
    return `${words}${gapClose ? `; the picture scores are within ${CLOSE_SCORE_GAP} point of each other` : ""}`;
  }
  const leaderIsWinner = lean === winner;
  const other = leaderIsWinner ? (facts.loser ?? "the other file") : winner;
  const checks = checksOf(facts.checks);
  const basis = checks !== null
    ? ` by picture checks won: ${checksWonText(lean, other, leaderIsWinner ? checks.winner : checks.loser, leaderIsWinner ? checks.loser : checks.winner, checks.even)}`
    : " (the picture check counts were not recorded)";
  const text = leaderIsWinner ? `the measured pictures leaned to ${winner} too${basis}` : `although the measured pictures leaned to ${lean}${basis}`;
  const scores = scoresOf(facts.scores);
  const note = scores !== null
    ? leanScoreNote(lean, leaderIsWinner ? scores.winner : scores.loser, other, leaderIsWinner ? scores.loser : scores.winner)
    : gapClose ? WITHIN : "";
  return note ? `${text}; ${note}` : text;
}

/** The first sentence about a pair that a preference (not the pictures) ordered. An unknown basis never says "same picture". */
export function picturePreferenceText(label: string, other: string, basis: unknown): string {
  switch (pictureBasis(basis)) {
    case "same": return `${label} and ${other} measure the same picture.`;
    case "even": return `${label} and ${other} have no overall picture lead.`;
    case "uncertain": return `For ${label} and ${other} the frames could not be matched well enough to call a picture difference.`;
    default: return `${label} and ${other} are even on picture.`;
  }
}

/** The engine's warning about a pick on a weak frame match, for one file and the files it was compared with. */
export function partlyMatchedText(name: string, others: string): string {
  return `The frames of ${name} matched those of ${others} only partly, so treat this as a hint.`;
}

// ── no clear winner (QA round 4, P7) ──────────────────────────────────────────────────────────────────────────
// The engine decides; these only read what it decided. Nothing here ranks or scores.

/** The engine's order_basis when playback on this device changed the order (or separated files that share a place). */
export const ORDER_PLAYBACK = "playback on this device";

/** The engine's order_basis when nothing but the file size separated files that measured the same picture. */
export const ORDER_SAME_PICTURE = "same picture: smaller file first";

/** `reason` is the engine's "uncertain" or "balanced", or null for an older result that does not say. */
export interface UnclearPick { ids: string[]; reason: string | null }

type AnyRow = QualityRow | RankRow;
const sameOrder = (a: AnyRow, b: AnyRow): boolean => a.quality_score !== null && a.quality_score === b.quality_score
  && (a.preference_wins ?? 0) - (a.preference_losses ?? 0) === (b.preference_wins ?? 0) - (b.preference_losses ?? 0)
  && (a.even_with ?? []).includes(b.label) && !(a.same_picture_as ?? []).includes(b.label);

/** Older results gave such files the places 1 and 2 by file size alone. Their own numbers show it: the same share,
 *  preferences and margin, and the pair listed as even without the same picture. */
function olderPick(rows: readonly AnyRow[], quality: readonly QualityRow[], level: (a: AnyRow, b: AnyRow) => boolean): UnclearPick | null {
  if (rows.length < 2 || rows.some((r) => r.order_basis !== undefined || r.shared_rank !== undefined)) return null;
  const margin = (r: AnyRow) => quality.find((q) => q.id === r.id)?.margin ?? 0;
  const top = rows[0];
  const ids = rows.filter((r) => r === top || (sameOrder(top, r) && margin(top) === margin(r) && level(top, r))).map((r) => r.id);
  return ids.length > 1 ? { ids, reason: null } : null;
}

const firstOf = (pick: { reason: string; ids: string[] } | null | undefined): UnclearPick | null =>
  (pick && pick.ids.length > 1 ? { ids: pick.ids, reason: pick.reason } : null);

/** The files that share first place in the device-neutral order, or null when there is a first place. */
export function overallUnclear(doc: Pick<RankDocument, "quality" | "no_clear_pick">): UnclearPick | null {
  return firstOf(doc.no_clear_pick) ?? olderPick([...doc.quality].sort((a, b) => a.rank - b.rank), doc.quality, () => true);
}
/** The same for one device and player: playback there can separate files that share a place in the picture order. */
export function deviceUnclear(d: RankDevice, doc: Pick<RankDocument, "quality">): UnclearPick | null {
  return firstOf(d.no_clear_pick) ?? olderPick([...d.ranking].sort((a, b) => (a.device_rank ?? 99) - (b.device_rank ?? 99)), doc.quality, (a, b) => {
    const [x, y] = [a as RankRow, b as RankRow];
    return x.ranking_score === y.ranking_score && x.playback_score === y.playback_score && x.verdict === y.verdict && x.tier === y.tier;
  });
}
/** The files that playback on this device put below this one: they are level with it or ahead of it in the picture order
 *  (empty: playback did not decide this file's place). */
export function playbackDecided(d: RankDevice, doc: Pick<RankDocument, "quality" | "no_clear_pick">, id: string): string[] {
  const row = d.ranking.find((r) => r.id === id);
  if (row === undefined) return [];
  if (row.order_basis !== undefined) {
    return row.order_basis !== ORDER_PLAYBACK ? [] : d.ranking.filter((r) => r.id !== id && r.quality_rank != null && row.quality_rank != null
      && r.quality_rank <= row.quality_rank && (r.device_rank ?? 99) > (row.device_rank ?? 99)).map((r) => r.id);
  }
  const level = overallUnclear(doc)?.ids ?? [];
  const tied = deviceUnclear(d, doc)?.ids ?? [];
  return !level.includes(id) ? [] : d.ranking.filter((r) => r.id !== id && level.includes(r.id) && !tied.includes(r.id)
    && r.quality_score === row.quality_score).map((r) => r.id);
}

/** Whether playback on a device put one file above another: their picture scores are equal there and playback is not. */
export function playbackSplits(a: AnyRow | undefined, b: AnyRow | undefined): boolean {
  if (a === undefined || b === undefined || a.quality_score == null || a.quality_score !== b.quality_score) return false;
  const [x, y] = [a as RankRow, b as RankRow];
  return x.ranking_score !== y.ranking_score || x.verdict !== y.verdict || x.tier !== y.tier;
}

/** What put two files of one list (the overall order, or one player's) in their order, for a pair where a preference is named:
 *  playback on that player, the preference, or the comparisons with the other files. `above` is the higher file. The stored
 *  order_basis tells it for neighbours; other pairs are read from the numbers the engine sorts by. An older result without a
 *  basis keeps the preference. `by` is null when none of the three did it (a shared place, or the file size). */
export function orderCause(rows: readonly AnyRow[], row: AnyRow, other: AnyRow): { by: "playback" | "preference" | "comparisons" | null; above: AnyRow; below: AnyRow } {
  const place = (r: AnyRow) => ("device_rank" in r ? r.device_rank : "rank" in r ? r.rank : null) ?? rows.indexOf(r) + 1;
  const lower = place(row) > place(other) || (place(row) === place(other) && rows.indexOf(row) > rows.indexOf(other));
  const [above, below] = lower ? [other, row] : [row, other];
  const as = (by: "playback" | "preference" | "comparisons" | null) => ({ by, above, below });
  if (playbackSplits(row, other)) return as("playback");
  if (row.order_basis == null) return as("preference");
  const picture = (r: AnyRow) => ("quality_rank" in r ? r.quality_rank as number | null | undefined : null) ?? null;
  const [a, b] = [picture(above), picture(below)];
  if (a !== null && b !== null && a > b) return as("playback");
  // a preference never changes the picture score, so two different scores were made by the comparisons
  if (above.quality_score !== below.quality_score) return as("comparisons");
  const between = rows.some((r) => r !== row && r !== other && place(r) > place(above) && place(r) < place(below));
  if (!between && above.order_basis === "measured") return as("comparisons");
  if (!between && above.order_basis === "rule") return as(above === row ? "preference" : null);
  const net = (r: AnyRow) => (r.preference_wins ?? 0) - (r.preference_losses ?? 0);
  return as(above === row && net(above) > net(below) ? "preference" : null);
}

/** What put a file ahead of another one that measured the same picture, when no named rule did, from the engine's stored
 *  order_basis. `sizes` are the two file sizes: the file is only called smaller when both are known and it is. `word` is the
 *  device word on a device answer, where playback comes before every basis when it separates the two. Null when the stored
 *  result does not say: then no reason is given. */
export function samePictureWhy(winner: AnyRow | undefined, other: AnyRow | undefined, sizes: readonly [number | null, number | null], word: string | null): string | null {
  if (word !== null && playbackSplits(winner, other)) return `picked because it plays better on your ${word}`;
  const basis = winner?.order_basis;
  if (winner === undefined || other === undefined || basis == null || basis === ORDER_PLAYBACK) return null;
  if (winner.quality_score !== other.quality_score || basis === "measured") return "picked because it did better in the comparisons with the other files";
  if (basis === "rule") return "picked because of a file preference, not the picture";
  if (basis !== ORDER_SAME_PICTURE || other.order_basis !== ORDER_SAME_PICTURE) return null;
  if (sizes[0] === null || sizes[1] === null || sizes[0] > sizes[1]) return null;
  return sizes[0] === sizes[1] ? "the files are the same size, so it is listed first only by its name" : "picked because it is the smaller file";
}

/** Whether two files share one place in the picture order (then the pictures did not decide between them). */
export function pictureLevel(doc: Pick<RankDocument, "quality" | "no_clear_pick">, a: string, b: string): boolean {
  const rank = (id: string) => { const q = doc.quality.find((x) => x.id === id); return q?.shared_rank ? q.rank : null; };
  const older = overallUnclear(doc)?.ids ?? [];
  return (rank(a) !== null && rank(a) === rank(b)) || (older.includes(a) && older.includes(b));
}

/** Why there is no clear winner and what the listed order means, in plain words. `sizes` (when known) are the file sizes in
 *  the same order: the first file is only called the smaller one when all are known and it is. */
export function unclearText(pick: UnclearPick, names: readonly string[], sizes: ReadonlyArray<number | null> = []): string {
  const why = pick.reason === "uncertain" ? "The pictures could not be compared well enough to say which looks better."
    : pick.reason === "balanced" ? "The measured pictures show no overall lead between them."
      : "The pictures showed no overall lead, or could not be compared well enough to tell (this older result does not say which).";
  const [first, ...rest] = sizes;
  const known = first != null && rest.length > 0 && rest.every((s) => s != null && s >= first);
  if (!known) return `${why} The order they are listed in does not say that one is better.`;
  const smaller = rest.every((s) => (s as number) > first);
  return `${why} ${names[0]} is listed first only ${smaller ? `because it is the ${names.length > 2 ? "smallest" : "smaller"} file` : "by its name"}.`;
}

// ── measured leans (QA round 4, P8) ───────────────────────────────────────────────────────────────────────────

/** The engine's "why not trusted" with the two files' names in place of "Video 1" and "Video 2". */
export function leanWhy(note: PairNote, names: readonly [string, string] = note.names): string {
  return noLongDashes(note.leans?.why ?? "").replace(/\bVideo ([12])\b/g, (_, n: string) => names[Number(n) - 1]);
}

/** One line for the answer card: which file the picture checks leaned to, and that this decided nothing. */
export function leanSummary(note: PairNote, names: readonly [string, string] = note.names): string | null {
  const all = (note.leans?.checks ?? []).filter((c) => !c.even);
  const checks = all.some((c) => c.kind === "axis") ? all.filter((c) => c.kind === "axis") : all;
  if (checks.length === 0) return null;
  const said = ([0, 1] as const).map((side) => ({ side, labels: checks.filter((c) => c.better === side).map((c) => c.label) }))
    .filter((x) => x.labels.length > 0).map((x) => `${names[x.side]} measured better on ${x.labels.join(", ")}`);
  return `Measured leans, not trusted enough to decide: ${said.join("; ")}. Why not: ${leanWhy(note, names)}.`;
}
