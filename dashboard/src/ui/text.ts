import { SuiteApiError } from "../suite/api";

/** Dots that belong to the name: between digits ("7.1", "DDP5.1") and in H.264 / H.265. All other dots and underscores
 *  become spaces. */
const KEEP_DOT = /(?<=(?<!\d)\d)\.(?=\d{1,2}(?!\d))|(?<=\b[Hh])\.(?=26[45]\b)/g;

/** The name inside a magnet link (decoded dn=, never cut: the end of the name holds the release group), or null. */
export function magnetName(uri: string): string | null {
  const dn = /[?&]dn=([^&]*)/i.exec(uri)?.[1];
  if (dn) {
    let name = dn.replace(/\+/g, " ");
    try { name = decodeURIComponent(name); } catch { /* keep the raw text */ }
    name = name.replace(KEEP_DOT, "\uE000").replace(/[._]/g, " ").replace(/\uE000/g, ".").replace(/\s+/g, " ").trim();
    if (name) return name;
  }
  return null;
}

/** A magnet shown as its full name, else "Magnet N (first 8 hash chars)". Never the whole link. */
export function magnetTitle(uri: string, index: number): string {
  const name = magnetName(uri);
  if (name !== null) return name;
  const hash = /btih:([0-9a-z]+)/i.exec(uri)?.[1];
  return hash ? `Magnet ${index + 1} (${hash.slice(0, 8)})` : `Magnet ${index + 1}`;
}

/** A language code as its name ("eng" becomes "English"); the code itself when the name is not known. */
export function languageName(code: string): string {
  const parts = code.split(/[,\s]+/).filter(Boolean);
  if (parts.length === 0) return code;
  if (code === "auto") return "English, else Hindi";                       // the app's own choice for a run
  let names: Intl.DisplayNames | null = null;
  try { names = new Intl.DisplayNames(["en"], { type: "language" }); } catch { names = null; }
  return parts.map((part) => {
    if (/^(und|mul|zxx)$/i.test(part)) return "Language not labelled";      // the browser would call "und" "root"
    try { return names?.of(part) ?? part; } catch { return part; }
  }).join(", ");
}

const splitPath = (p: string): string[] => p.split(/[\\/]+/).filter(Boolean);

/** A file shown by its name; when another path has the same name (capitals do not count), add the nearest folder that
 *  differs, or the few folders that tell it apart together ("Movie.mkv (in One, F1)"), and
 *  a number when even those read the same. Never the whole path. The backend's display_names (comparison_reports.py) follows the same rule. */
export function fileTitle(path: string, allPaths: string[]): string {
  const { name, where } = placeOf(path, allPaths);
  const key = (p: string) => splitPath(p).join("/").toLowerCase();
  const read = (p: string) => { const x = placeOf(p, allPaths); return [x.name, ...x.where].join("/").toLowerCase(); };
  const mine = read(path);
  const twins = [...new Set(allPaths.filter((p) => read(p) === mine).map(key))];
  const extra = [...where, ...(twins.length > 1 ? [`version ${twins.indexOf(key(path)) + 1}`] : [])];
  return extra.length > 0 ? `${name} (${where.length > 0 ? "in " : ""}${extra.join(", ")})` : name;
}

/** The file name and the folders that tell it apart from the files with the same name, outermost first. */
function placeOf(path: string, allPaths: string[]): { name: string; where: string[] } {
  const parts = splitPath(path);
  const name = parts[parts.length - 1] ?? path;
  const low = parts.map((p) => p.toLowerCase());
  const same = allPaths.map((p) => splitPath(p).map((x) => x.toLowerCase()))
    .filter((o) => o[o.length - 1] === low[low.length - 1] && o.join("/") !== low.join("/"));
  if (same.length === 0) return { name, where: [] };
  const folder = (depth: number) => parts[parts.length - depth];
  const alike = (o: string[], depth: number) => o[o.length - depth] === low[low.length - depth];
  let left = same;
  const chosen: string[] = [];
  for (let depth = 2; depth <= parts.length; depth++) {
    if (!same.some((o) => alike(o, depth))) return { name, where: [folder(depth)] };
    const still = left.filter((o) => alike(o, depth));
    if (still.length < left.length) { chosen.unshift(folder(depth)); left = still; }
  }
  return { name, where: chosen };
}

/** File name to title, for `relabel`: text the engine wrote holds plain file names, and two names that differ only in
 *  capitals read the same. A name that several files have exactly alike cannot be told apart in such a text, so it stays.
 *  The unchanged names are listed too: they keep a longer name ("Best Movie.mkv") whole. Empty when no name changes. */
export function titlesByName(files: ReadonlyArray<{ name: string; title: string }>): Map<string, string> {
  const out = new Map(files.map((f) => [f.name, files.filter((x) => x.name === f.name).length === 1 ? f.title : f.name]));
  return [...out].some(([name, title]) => name !== title) ? out : new Map();
}

/** A text of the engine with those file names replaced by their titles. */
export function relabel(text: string, titles: ReadonlyMap<string, string>): string {
  if (titles.size === 0) return text;
  const names = [...titles.keys()].sort((a, b) => b.length - a.length).map((n) => n.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  return text.replace(new RegExp(`(?<![\\p{L}\\p{N}_.-])(?:${names.join("|")})(?![\\p{L}\\p{N}_])`, "gu"), (n) => titles.get(n) ?? n);
}

/** The one title of each version, on every screen (QA round 4, B3): a magnet by its torrent title (decoded dn=, else
 *  "Magnet N" with the first 8 hash characters, N counting the magnets only), a file by its name (with its folder when
 *  another file has the same name). Feed the result to `shortNames` for the short labels. */
export function versionTitles(versions: { path: string | null; uri: string | null }[]): string[] {
  const paths = versions.filter((v) => v.uri === null && v.path !== null).map((v) => v.path as string);
  let n = 0;
  return versions.map((v) => (v.uri !== null ? magnetTitle(v.uri, n++) : fileTitle(v.path ?? "", paths)));
}

/** The one size formatter: decimal units (1 GB = 1,000,000,000 bytes), one decimal for GB, whole MB. */
export function sizeText(bytes: number | null): string {
  if (bytes == null || !Number.isFinite(bytes) || bytes < 0) return "unknown size";
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(1)} GB`;
  return `${Math.round(bytes / 1e6)} MB`;
}

/** A size given in decimal GB (the backend's file_size_gb and size_gb), in the same words as sizeText. */
export function gbText(gb: number | null | undefined): string {
  return gb == null || !Number.isFinite(gb) || gb < 0 ? "unknown size" : sizeText(Math.round(gb * 1e9));
}

/** The exact byte count with thousands separators ("28,214,489,521 bytes"), for details only. */
export function exactBytesText(bytes: number): string {
  return `${Math.round(bytes).toLocaleString("en-US")} bytes`;
}

/** The backend's reason for a file that is not there: "path not found", or "path not found: Movie.mkv" with the file's name. */
const MISSING_FILE = /path not found(?:: (.+))?$/i;
/** What could not be found, by the file's own name when the backend sent it. Null for any other reason. */
export function missingFile(detail: string): { text: string; reason: string } | null {
  const hit = MISSING_FILE.exec(detail.trim());
  if (hit === null) return null;
  return hit[1] ? { text: `The file ${hit[1]} could not be found. Check the path and try again.`, reason: hit[0] }
    : { text: "One of the files could not be found. Check the paths and try again.", reason: hit[0] };
}

/** The backend's plain sentence about too little free space, found in a longer text. Null when it is not there. */
const LOW_SPACE = /Not enough free space on ([^.]+)\. A Full comparison needs ([\d.]+ GB) free, and there are ([\d.]+ GB)\. Free some space and try again\./;
export function lowSpaceText(text: string): string | null {
  return LOW_SPACE.exec(text)?.[0] ?? null;
}
/** The same in the words of the Suite screen, whose choices are Fast and Accurate and which has no Quick of its own. */
export function suiteLowSpaceText(text: string): string | null {
  const found = LOW_SPACE.exec(text);
  if (found === null) return null;
  const quick = text.includes("Quick still works for files.") ? " Quick on the Compare screen still works for files." : "";
  return `Fast and Accurate both need ${found[2]} free on ${found[1]}, and there are ${found[3]}. Free some space and try again.${quick}`;
}

export function friendlyError(err: unknown): { message: string; details: string | null } {
  const details = err instanceof Error ? err.message : typeof err === "string" ? err : null;
  const status = err instanceof SuiteApiError ? err.status : err instanceof TypeError ? 0 : -1;
  let message: string;
  switch (status) {
    case 0: message = "The app is not answering. Check that it is still running, then try again."; break;
    case 409: message = "The app is busy with another job. Wait for it to finish, then try again."; break;
    case 422:
    case 400: message = "Something in the request was not accepted. Check your choices and try again."; break;
    case 404:
      message = (err instanceof SuiteApiError ? missingFile(err.detail)?.text : undefined)
        ?? "That item is no longer available. Start a new comparison.";
      break;
    case 503: message = "The comparison engine is not available right now. Restart the app and try again."; break;
    default: message = "Something went wrong. Try again; if it keeps happening, open the app log.";
  }
  return { message, details: details || null };
}

/** Backend reasons for a version that could not be read, in the older and the newer wording, as one plain sentence. */
const REASONS: Record<string, string> = {
  "could not be read": "The app could not read this file.",
  "could not be probed": "The app could not read this file's details. It may be damaged or still downloading.",
};

const asKey = (reason: string) => reason.trim().replace(/\.$/, "").toLowerCase();

/** One plain sentence for a backend reason (a known one is replaced; anything else is shown as it is). */
export function plainReason(reason: string): string {
  const known = REASONS[asKey(reason)];
  return known ?? reason.trim();
}

/** The same, always starting with a capital letter and ending with a full stop (for a line that stands alone). */
export function reasonSentence(reason: string | null, fallback = "The app could not read this version."): string {
  const text = plainReason(reason && reason.trim() !== "" ? reason : fallback);
  const capital = text.charAt(0).toUpperCase() + text.slice(1);
  return /[.!?]$/.test(capital) ? capital : `${capital}.`;
}
