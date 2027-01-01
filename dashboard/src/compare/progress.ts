import { parseProgressLine } from "../suite/messages";
import type { JobLike } from "../suite/messages";
import type { RunSnapshot } from "./types";

// The step inside a picture pair is one shared helper: the Suite progress shows it too (QA round 4, S1).
export { pairStepText } from "../suite/messages";

const LINK = /\blink\s+(\d+)\s*(?:of|\/)\s*(\d+)/i;
const FILE = /\bfile\s+(\d+)\s*(?:of|\/)\s*(\d+)/i;

/** The job's current step as one plain sentence, read from known engine lines and the run stage. Anything else is "Working". */
export function stepSentence(run: RunSnapshot, job: JobLike | null): string {
  // While checking, links are read side by side, so a single engine line would mislead.
  if (run.stage === "planning") {
    return run.request.input_kind === "magnets" ? "Reading the start of each link." : "Reading the file details.";
  }
  const last = job !== null && job.events.length > 0 ? job.events[job.events.length - 1].msg : "";
  const lines = [job?.current ?? "", last];
  for (const line of lines) {
    const pair = parseProgressLine(line);
    if (pair !== null && pair.kind !== "estimate" && pair.kind !== "pair_end") {
      return `Comparing pictures, pair ${pair.pair} of ${pair.pairs}.`;
    }
    const link = LINK.exec(line);
    if (link) return `Reading link ${link[1]} of ${link[2]}.`;
    const file = FILE.exec(line);
    if (file) return `Reading file ${file[1]} of ${file[2]}.`;
    if (/^\s*clean/i.test(line)) return "Cleaning up.";
    if (/^ranking/i.test(line.trim())) return "Putting the versions in order.";
  }
  // The newest line may be a heartbeat or noise: the pair number stays from the last pair line seen.
  if (job !== null && run.stage === "pixels") {
    const parsed = job.events.map((e) => parseProgressLine(e.msg));
    const finished = parsed.filter((p) => p !== null && p.kind === "pair_end" && p.ok).length;
    for (let i = parsed.length - 1; i >= 0; i -= 1) {
      const p = parsed[i];
      if (p === null || p.kind === "pair_end" || p.kind === "estimate") continue;
      const done = finished > 0 ? finished : p.pair - 1;
      return `Comparing pictures, pair ${p.pair} of ${p.pairs}${done > 0 ? ` (${done} done)` : ""}.`;
    }
  }
  if (run.stage === "pixels") return "Comparing pictures.";
  if (run.stage === "rank") return "Putting the versions in order.";
  return "Working.";
}

/** "Started less than a minute ago", "Started 1 minute ago", "Started 4 minutes ago". */
export function startedText(startedMs: number, nowMs: number): string {
  const minutes = Math.max(0, Math.floor((nowMs - startedMs) / 60000));
  if (minutes < 1) return "Started less than a minute ago.";
  return `Started ${minutes} ${minutes === 1 ? "minute" : "minutes"} ago.`;
}
