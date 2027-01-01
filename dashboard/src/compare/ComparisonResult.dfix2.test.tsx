// QA round 3, task DFIX2: the Compare answer words a rule-decided mixed pair as the engine does (basis and closeness,
// never "favoured X" beside a higher score for Y); a blocked player row labels the notes that no longer apply; the
// progress card names the current step and says how long it has been unchanged; a missing bitrate never wins.
import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { ComparisonResult } from "./ComparisonResult";
import { pairStepText } from "./progress";
import type { RunResult } from "./types";
import { localFullBoth, localQuickBoth } from "./testing/fixtures";
import type { Json } from "./testing/fixtures";
import { devicesDoc } from "../suite/testing/fixtures";
import { NOT_RELEVANT_TEXT } from "../suite/verdict";

const obj = (v: unknown) => v as Json;
const list = (v: unknown) => v as Json[];
const clone = (v: unknown): Json => JSON.parse(JSON.stringify(v)) as Json;
const A = "2e9929ac57d537af2a54a53d3c96d15af6fb4526";
const C = "7b744b6c607f349a50d8af4e976ef0ac7c0b3d49";
const KEY = "sony_bravia_8_ii/just_player";
const RULE = "DYNAMIC_RANGE: DOLBY_VISION > SDR";

const show = (result: unknown) => render(<ComparisonResult result={result as RunResult} devices={devicesDoc()} />);
const region = (name: string) => screen.getByRole("region", { name });
const full = (): Json => obj(clone(localFullBoth()).result);
const quick = (): Json => obj(clone(localQuickBoth()).result);
const devicesOf = (result: Json): Json[] => Object.values(obj(obj(result.device).devices)).map(obj);

/** The archived owner pair (BYNDR over ETHEL by the Dolby Vision over SDR rule) with plain names: ETHEL won 2 picture
 *  checks, BYNDR none, 6 even; the overall picture scores 56.8132 / 56.3718 slightly favour BYNDR. */
function mixedPair(): Json {
  const result = full();
  const snap = obj(result.snapshot);
  snap.candidates = list(snap.candidates).filter((c) => c.record_id !== C);
  result.facts = list(result.facts).filter((f) => f.id !== C);
  result.coverage = { ...obj(result.coverage), readable: 2, submitted: 2, expected_pairs: 1, completed_pairs: 1 };
  const entry = { rule: RULE, picture_lean: "B.mkv", score_gap: 0.4414, picture_checks: { winner: 0, loser: 2, even: 6 }, picture_scores: { winner: 56.8132, loser: 56.3718 } };
  const note = "A.mkv ranks above B.mkv by the Dolby Vision over SDR rule, although the measured pictures leaned to B.mkv by picture checks won: B.mkv won 2 picture checks, A.mkv won none, 6 were even; the overall picture scores are within 1 point of each other and slightly favour A.mkv (56.81 for A.mkv, 56.37 for B.mkv)";
  for (const key of ["overall", "device"]) {
    const doc = obj(result[key]);
    doc.quality = list(doc.quality).filter((q) => q.id !== C);
    doc.same_picture_groups = [["A.mkv"], ["B.mkv"]];
    const [a, b] = list(doc.quality);
    Object.assign(a, { quality_score: 65, rank: 1, rule_wins: [{ other: "B.mkv", ...entry }], rule_losses: [] });
    Object.assign(b, { quality_score: 35, rank: 2, rule_wins: [], rule_losses: [{ other: "A.mkv", ...entry }] });
  }
  for (const d of devicesOf(result)) {
    d.ranking = list(d.ranking).filter((r) => r.id !== C);
    const a = list(d.ranking).find((r) => r.id === A)!;
    const b = list(d.ranking).find((r) => r.id !== A)!;
    Object.assign(a, { quality_score: 65, quality_rank: 1, device_rank: 1, verdict: "PLAYS_WELL", effective_hdr: "Dolby Vision", issues: [],
      rule_wins: [{ other: "B.mkv", ...entry }], rule_losses: [], rule_notes: [note], why: note });
    Object.assign(b, { quality_score: 35, quality_rank: 2, device_rank: 2, effective_hdr: "SDR", rule_wins: [], rule_losses: [{ other: "A.mkv", ...entry }], rule_notes: [], why: null });
    d.crossing_note = null;
  }
  return result;
}

const LEAN = "although the measured pictures leaned to B.mkv by picture checks won: B.mkv won 2 picture checks, A.mkv won none, 6 were even; the overall picture scores are within 1 point of each other and slightly favour A.mkv (56.81 for A.mkv, 56.37 for B.mkv)";

describe("NEW-1 on the Compare answer: a rule-decided mixed pair names the basis and the closeness", () => {
  it("Best overall: the basis (picture checks won) and which file the overall scores favour", () => {
    show(mixedPair());
    const card = region("Best overall");
    expect(card).toHaveTextContent(`Chosen over B.mkv by the Dolby Vision over SDR rule, ${LEAN}.`);
    expect(card).not.toHaveTextContent(/favoured/);
  });
  it("Best for your TV says the same, and the details agree", () => {
    show(mixedPair());
    const card = region("Best for your TV");
    expect(card).toHaveTextContent(`it was chosen over B.mkv by the Dolby Vision over SDR rule, ${LEAN}`);
    expect(card).not.toHaveTextContent(/favoured/);
    const how = screen.getByText("How this answer was made").closest("details")!;
    expect(how).toHaveTextContent(`A.mkv ranks above B.mkv by the Dolby Vision over SDR rule, ${LEAN}.`);
    expect(how).not.toHaveTextContent(/favoured/);
  });
  it("an older result without the new fields says the counts were not recorded, never 'favoured'", () => {
    const result = mixedPair();
    for (const key of ["overall", "device"]) for (const q of list(obj(result[key]).quality)) {
      for (const w of list(q.rule_wins ?? [])) { delete w.picture_checks; delete w.picture_scores; }
    }
    show(result);
    const card = region("Best overall");
    expect(card).toHaveTextContent("Chosen over B.mkv by the Dolby Vision over SDR rule, although the measured pictures leaned to B.mkv (the picture check counts were not recorded); the overall picture scores are within 1 point of each other.");
    expect(card).not.toHaveTextContent(/favoured/);
  });
});

describe("LIVE-A1: a FAT32 veto labels the notes that no longer apply", () => {
  const FAT = { code: "fat32_limit", severity: "veto", message: "the file is over 4 GB and the USB drive is FAT32", confidence: "official", rule: "filesystem" };
  const SUBS = { code: "many_subtitle_tracks", severity: "warn", message: "the file has 38 subtitle tracks", confidence: "forum", rule: "limits.max_subtitle_tracks" };
  it("the subtitle warning is not listed as a live warning beside the veto", () => {
    const result = quick();
    const order = obj(obj(obj(result.device).devices)[KEY]);
    const groups = list(order.groups);
    const all = groups.flatMap((g) => g.ids as string[]);
    const basis: Json = {};
    for (const g of groups) Object.assign(basis, obj(g.basis));
    for (const id of all) Object.assign(obj(obj(basis[id]).playback), { verdict: "WONT_PLAY", issues: [FAT, SUBS] });
    order.groups = [{ ...groups[0], ids: all, rank: null, status: "insufficient", basis }];
    show(result);
    const players = screen.getByText("Every player on your TV").closest("details")!;
    const row = within(players).getAllByRole("row").find((r) => r.textContent?.includes("A.mkv"))!;
    const live = row.querySelector("ul.suite-issues")!;
    expect(live).toHaveTextContent("[veto/official] the file is over 4 GB and the USB drive is FAT32");
    expect(live).not.toHaveTextContent("38 subtitle tracks");
    expect(within(row).getByText(NOT_RELEVANT_TEXT).nextElementSibling).toHaveTextContent("[warn/forum] the file has 38 subtitle tracks");
  });
});

describe("Null facts never show as 0 or win", () => {
  it("a missing bitrate gives no bitrate claim on the Quick answer", () => {
    const result = quick();
    const order = obj(result.overall);
    for (const g of list(order.groups)) for (const id of g.ids as string[]) {
      const b = obj(obj(g.basis)[id]);
      Object.assign(obj(b.observed), { bitrate: id === A ? null : 10000 });
      Object.assign(obj(b.known), { bitrate: true });
    }
    show(result);
    expect(region("Best overall")).not.toHaveTextContent(/bitrate/i);
    expect(screen.queryByText(/\b0 (kb|Mb)\/s/)).toBeNull();
  });
});

describe("Progress gap: the progress card names the current step and how long it has been unchanged", () => {
  const P = "[1/1] BYNDR.mkv vs Ben The Men.mp4";
  const ev = (msg: string, ts: number) => ({ msg, ts });
  const job = (...events: { msg: string; ts: number }[]) => ({ current: events.length ? events[events.length - 1].msg : "", events });
  const t0 = 1_800_000_000;
  it("names the frame step while frames are checked", () => {
    expect(pairStepText(job(ev(`${P}: 49% Analyzed 40/97 frame pairs (streaming)... (8 min elapsed, about 9 min left)`, t0)), t0 * 1000 + 30_000))
      .toBe("Now: checked 40 of 97 frame pairs (49%).");
  });
  it("after the last frame pair says the pair is being finished, and counts the minutes with no new step", () => {
    const j = job(ev(`${P}: 85% Analyzed 97/97 frame pairs (streaming)... (13 min elapsed, about 2 min left)`, t0),
      ev(`${P}: still running (18 min elapsed)`, t0 + 300));
    expect(pairStepText(j, t0 * 1000 + 60_000)).toBe("Now: all 97 frame pairs are checked; finishing this pair (motion and grain checks, totals and the reports) (85%).");
    expect(pairStepText(j, t0 * 1000 + 9 * 60_000)).toBe("Now: all 97 frame pairs are checked; finishing this pair (motion and grain checks, totals and the reports) (85%). No new step for 9 minutes. Some steps give no update while they run; the app is still working.");
  });
  // Fix round 1 (review M2, M3)
  it("M2: the Dolby Vision step is named as such, not as reading the file details", () => {
    expect(pairStepText(job(ev(`${P}: 4% Analyzing Dolby Vision RPU metadata... (1 min elapsed)`, t0)), t0 * 1000)).toBe("Now: reading the Dolby Vision data (4%).");
    expect(pairStepText(job(ev(`${P}: 2% Extracting video metadata... (0 min elapsed)`, t0)), t0 * 1000)).toBe("Now: reading the file details (2%).");
  });
  it("M3: with no sign of life for a while it says plainly that no update has arrived", () => {
    const j = job(ev(`${P}: 85% Analyzed 97/97 frame pairs (streaming)... (13 min elapsed, about 2 min left)`, t0),
      ev(`${P}: still running (18 min elapsed)`, t0 + 300));
    expect(pairStepText(j, t0 * 1000 + 12 * 60_000)).toBe("Now: all 97 frame pairs are checked; finishing this pair (motion and grain checks, totals and the reports) (85%). No update has arrived for 7 minutes. You can keep waiting or press Cancel.");
    const silent = job(ev(`${P}: 85% Analyzed 97/97 frame pairs (streaming)... (13 min elapsed, about 2 min left)`, t0));
    expect(pairStepText(silent, t0 * 1000 + 8 * 60_000)).toMatch(/No update has arrived for 8 minutes\. You can keep waiting or press Cancel\.$/);
    expect(pairStepText(silent, t0 * 1000 + 8 * 60_000)).not.toMatch(/still working|print nothing/);
  });
  it("M3: past the recorded-lines cap the newest line (current) is read, with the time the screen saw it", () => {
    const capped = { current: `${P}: 90% Running axis-based degradation scoring... (20 min elapsed)`,
      events: [ev(`${P}: 49% Analyzed 40/97 frame pairs (streaming)... (8 min elapsed, about 9 min left)`, t0), ev("(further progress lines are not recorded)", t0 + 1)] };
    expect(pairStepText(capped, t0 * 1000 + 20 * 60_000, t0 * 1000 + 19 * 60_000)).toBe("Now: scoring the picture checks (90%).");
    expect(pairStepText(capped, t0 * 1000 + 30 * 60_000, t0 * 1000 + 19 * 60_000)).toBe("Now: scoring the picture checks (90%). No update has arrived for 11 minutes. You can keep waiting or press Cancel.");
  });
  it("says nothing without a pair line", () => {
    expect(pairStepText(job(ev("Ranking", t0)), t0 * 1000)).toBeNull();
    expect(pairStepText(null, t0 * 1000)).toBeNull();
  });
  it("an unknown engine message is never shown raw", () => {
    expect(pairStepText(job(ev(`${P}: 30% peer 10.0.0.1 something odd... (2 min elapsed, about 9 min left)`, t0)), t0 * 1000)).toBe("Now: working (30%).");
  });
});
