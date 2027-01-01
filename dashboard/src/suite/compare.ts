import type { CompareDocument, DeviceOptions, RankDocument } from "./types";
export const MAX_EVENTS_SHOWN = 50;
export function isCompareDocument(v: unknown): v is CompareDocument {
  return v !== null && typeof v === "object" && Array.isArray((v as CompareDocument).pairs) && typeof (v as CompareDocument).failed === "number";
}
export function isRankDocument(v: unknown): v is RankDocument {
  return v !== null && typeof v === "object" && Array.isArray((v as RankDocument).quality) && (v as RankDocument).devices !== null && typeof (v as RankDocument).devices === "object" && !Array.isArray((v as RankDocument).devices);
}
export function shouldRank(view: { status: string; errorKind: string | null; results: unknown }): boolean {
  return isCompareDocument(view.results) && (view.status === "done" || (view.status === "error" && view.errorKind === "failed_pairs"));
}
export interface LastRun { paths: string[]; outDir: string; mode: "fast" | "accurate"; top: number; options: DeviceOptions; }

/** The device, player, USB file system and language a Suite comparison was started with, kept on this computer by job id
 *  (only the latest run), so a reloaded tab ranks the attached run with its own choices (QA round 3, DFIX2 fix round 1). */
const RUN_CHOICES_KEY = "suite_compare_choices";
const FS_VALUES = ["fat32", "exfat", "ntfs"];
export function saveRunChoices(jobId: string, options: DeviceOptions): void {
  try { localStorage.setItem(RUN_CHOICES_KEY, JSON.stringify({ job_id: jobId, options })); } catch { /* storage unavailable: attach falls back to the screen's choices */ }
}
export function loadRunChoices(jobId: string): DeviceOptions | null {
  let saved: unknown;
  try { saved = JSON.parse(localStorage.getItem(RUN_CHOICES_KEY) ?? "null"); } catch { return null; }
  if (saved === null || typeof saved !== "object" || (saved as { job_id?: unknown }).job_id !== jobId) return null;
  return runChoicesOf((saved as { options?: unknown }).options);
}

/** Device choices read from storage or from the server (GET /suite/compare/state `options`), or null when unusable. */
export function runChoicesOf(o: unknown): DeviceOptions | null {
  if (o === null || typeof o !== "object" || Array.isArray(o)) return null;
  const { device, player, fs, lang } = o as Record<string, unknown>;
  const text = (v: unknown) => typeof v === "string" && v !== "" && v.length <= 64;
  if ((device !== undefined && !text(device)) || (player !== undefined && !text(player)) || (lang !== undefined && !text(lang))
    || (fs !== undefined && !FS_VALUES.includes(fs as string))) return null;
  return {
    ...(device !== undefined ? { device: device as string } : {}), ...(player !== undefined ? { player: player as string } : {}),
    ...(fs !== undefined ? { fs: fs as DeviceOptions["fs"] } : {}), ...(lang !== undefined ? { lang: lang as string } : {}),
  };
}

/** A fresh reports folder for one run inside the default folder: "<base>\20261217-153000" (local time). */
export function runFolder(base: string, at: Date): string {
  const sep = base.includes("/") && !base.includes("\\") ? "/" : "\\";
  const two = (n: number) => String(n).padStart(2, "0");
  const stamp = `${at.getFullYear()}${two(at.getMonth() + 1)}${two(at.getDate())}-${two(at.getHours())}${two(at.getMinutes())}${two(at.getSeconds())}`;
  return `${base.replace(/[\\/]+$/, "")}${sep}${stamp}`;
}
/** Whether a folder is one of the per-run folders made inside the default folder. */
export function isRunFolderOf(dir: string, base: string): boolean {
  const norm = (s: string) => s.replace(/\//g, "\\").replace(/\\+$/, "").toLowerCase();
  return /^\d{8}-\d{6}$/.test(norm(dir).slice(norm(base).length + 1)) && norm(dir).startsWith(norm(base) + "\\");
}
