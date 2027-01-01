// QA round 3, task DF (dashboard review fixes): C1, a pair a format rule decided is never called "the best picture";
// I2 (M05), one derivation per player row for the picture a player is expected to show. Rows are built here from the
// real Full and Quick fixtures; the archived owner pair (Dolby Vision over SDR, the pictures favouring the SDR file,
// ranking shares 65 and 35) is rebuilt with plain A/B names.
import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { ComparisonResult } from "./ComparisonResult";
import type { RunResult } from "./types";
import { localFullBoth, localQuickBoth } from "./testing/fixtures";
import type { Json } from "./testing/fixtures";
import { devicesDoc } from "../suite/testing/fixtures";

const obj = (v: unknown) => v as Json;
const list = (v: unknown) => v as Json[];
const clone = (v: unknown): Json => JSON.parse(JSON.stringify(v)) as Json;
const A = "2e9929ac57d537af2a54a53d3c96d15af6fb4526";
const C = "7b744b6c607f349a50d8af4e976ef0ac7c0b3d49";
const KEY = "sony_bravia_8_ii/just_player";
const RULE = "DYNAMIC_RANGE: DOLBY_VISION > SDR";
const HDR_UNSURE = { code: "hdr_uncertain", severity: "info", message: "the picture path rests on forum evidence only", confidence: "forum", rule: "hdr_map.dv_p8_1" };

const show = (result: unknown) => render(<ComparisonResult result={result as RunResult} devices={devicesDoc()} />);
const region = (name: string) => screen.getByRole("region", { name });
const how = () => screen.getByText("How this answer was made").closest("details")!;
const full = (): Json => obj(clone(localFullBoth()).result);
const quick = (): Json => obj(clone(localQuickBoth()).result);
const devicesOf = (result: Json): Json[] => Object.values(obj(obj(result.device).devices)).map(obj);

/** The Full fixture with only A and B: a two-file run, so the ranking shares are the single pair's outcome. */
function twoFiles(): Json {
  const result = full();
  const snap = obj(result.snapshot);
  snap.candidates = list(snap.candidates).filter((c) => c.record_id !== C);
  result.facts = list(result.facts).filter((f) => f.id !== C);
  result.coverage = { ...obj(result.coverage), readable: 2, submitted: 2, expected_pairs: 1, completed_pairs: 1 };
  for (const key of ["overall", "device"]) {
    const doc = obj(result[key]);
    doc.quality = list(doc.quality).filter((q) => q.id !== C);
    doc.same_picture_groups = [["A.mkv"], ["B.mkv"]];
  }
  for (const d of devicesOf(result)) d.ranking = list(d.ranking).filter((r) => r.id !== C);
  return result;
}

/** BYNDR vs ETHEL in plain names: the Dolby Vision over SDR rule puts A first (65 vs 35); the measured pictures leaned to `lean`.
 *  An older result: no picture_checks / picture_scores, so the counts are "not recorded" (DFIX2 engine wording). */
function ruled(lean = "B.mkv"): Json {
  const result = twoFiles();
  const entry = { rule: RULE, picture_lean: lean, score_gap: 0.4114 };
  for (const key of ["overall", "device"]) {
    const [a, b] = list(obj(result[key]).quality);
    Object.assign(a, { quality_score: 65, rank: 1, rule_wins: [{ other: "B.mkv", ...entry }], rule_losses: [] });
    Object.assign(b, { quality_score: 35, rank: 2, rule_wins: [], rule_losses: [{ other: "A.mkv", ...entry }] });
  }
  const tail = lean === "A.mkv" ? "; the measured pictures leaned to A.mkv too (the picture check counts were not recorded)" : `, although the measured pictures leaned to ${lean} (the picture check counts were not recorded)`;
  const note = `A.mkv ranks above B.mkv by the Dolby Vision over SDR rule${tail}; the overall picture scores are within 1 point of each other`;
  for (const d of devicesOf(result)) {
    const rows = list(d.ranking);
    const a = rows.find((r) => r.id === A)!;
    const b = rows.find((r) => r.id !== A)!;
    Object.assign(a, { quality_score: 65, quality_rank: 1, device_rank: 1, verdict: "PLAYS_WELL", effective_hdr: "Dolby Vision", issues: [],
      rule_wins: [{ other: "B.mkv", ...entry }], rule_losses: [], rule_notes: [note], why: note });
    Object.assign(b, { quality_score: 35, quality_rank: 2, device_rank: 2, effective_hdr: "SDR", rule_wins: [], rule_losses: [{ other: "A.mkv", ...entry }], rule_notes: [], why: null });
    d.crossing_note = null;
  }
  return result;
}

describe("C1: a pair the Dolby Vision over SDR rule decided is never called the best picture", () => {
  it("Best overall names the rule and the measured lean, with a rule confidence, not 'slight edge'", () => {
    show(ruled());
    const card = region("Best overall");
    expect(card).toHaveTextContent("Keep this one");
    expect(card).not.toHaveTextContent(/best picture/i);
    expect(card).not.toHaveTextContent(/slight edge|clear win|near tie/);
    expect(card).toHaveTextContent("Chosen over B.mkv by the Dolby Vision over SDR rule, although the measured pictures leaned to B.mkv (the picture check counts were not recorded); the overall picture scores are within 1 point of each other.");
    expect(card).toHaveTextContent("Confidence: decided by a format rule (a format rule set the order, not a measured picture difference)");
  });

  it("Best for your TV says the same, and the details agree with both cards", () => {
    show(ruled());
    const card = region("Best for your TV");
    expect(card).not.toHaveTextContent(/best picture/i);
    expect(card).not.toHaveTextContent(/slight edge|clear win|near tie/);
    expect(card).toHaveTextContent("Dolby Vision plays on your TV with Just Player, and it was chosen over B.mkv by the Dolby Vision over SDR rule, although the measured pictures leaned to B.mkv (the picture check counts were not recorded); the overall picture scores are within 1 point of each other");
    expect(card).toHaveTextContent("Confidence: decided by a format rule");
    // the details of the same result say the same thing in the same words
    expect(how()).toHaveTextContent("A.mkv ranks above B.mkv by the Dolby Vision over SDR rule, although the measured pictures leaned to B.mkv (the picture check counts were not recorded); the overall picture scores are within 1 point of each other.");
    expect(how()).not.toHaveTextContent(/best picture/i);
  });

  it("when the pictures leaned to the chosen file too, the rule still decided and the card says so", () => {
    show(ruled("A.mkv"));
    const card = region("Best overall");
    expect(card).toHaveTextContent("Chosen over B.mkv by the Dolby Vision over SDR rule; the measured pictures leaned to A.mkv too (the picture check counts were not recorded); the overall picture scores are within 1 point of each other");
    expect(card).toHaveTextContent("Confidence: decided by a format rule");
  });

  it("a rule win over a lower place still stops a 'best picture' claim when the pictures leaned to that file", () => {
    const result = full();
    const [a] = list(obj(result.overall).quality);
    Object.assign(a, { quality_score: 75, rule_wins: [{ other: "C.mkv", rule: RULE, picture_lean: "C.mkv", score_gap: 2.5 }] });
    show(result);
    const card = region("Best overall");
    expect(card).not.toHaveTextContent(/best picture/i);
    expect(card).toHaveTextContent("Chosen over C.mkv by the Dolby Vision over SDR rule, although the measured pictures leaned to C.mkv (the picture check counts were not recorded).");
  });

  /** As the engine stores it: with one share the preference decides ("rule"), with two shares the comparisons did ("measured"). */
  const evenPair = (picture: string, shares: [number, number] = [57.5, 57.5]): Json => {
    const order_basis = shares[0] === shares[1] ? "rule" : "measured";
    const result = full();
    const [a, b, c] = list(obj(result.overall).quality);
    Object.assign(a, { quality_score: shares[0], rank: 1, order_basis, even_with: ["B.mkv"], preference_wins: 1, preference_losses: 0, preference_share: 100,
      preferences: [{ other: "B.mkv", preferred: true, rule: "CONTAINER: MKV > MP4", stage: "tie_break", picture }] });
    Object.assign(b, { quality_score: shares[1], rank: 2, order_basis, even_with: ["A.mkv"], preference_wins: 0, preference_losses: 1, preference_share: 0, preferences: [{ other: "A.mkv", preferred: false, rule: "CONTAINER: MKV > MP4", stage: "tie_break", picture }] });
    Object.assign(c, { quality_score: 35, rank: 3 });
    return result;
  };

  it.each<[string, [number, number], string]>([
    ["with one ranking share", [57.5, 57.5], "No overall picture lead over B.mkv; MKV is preferred over MP4, which settles it."],
    ["whose ranking shares are 15 or more apart", [65, 50], "No overall picture lead over B.mkv, so it was a close call."],
  ])("an even pair %s is not 'best picture' or 'slight edge'", (_what, shares, text) => {
    show(evenPair("even", shares));
    const card = region("Best overall");
    expect(card).not.toHaveTextContent(/best picture/i);
    expect(card).not.toHaveTextContent(/slight edge|clear win/);
    expect(card).toHaveTextContent(text);
    expect(card).toHaveTextContent("Confidence: no measured picture lead");
  });

  it("an uncertain pair says the frames could not be matched, with the same confidence", () => {
    show(evenPair("uncertain"));
    const card = region("Best overall");
    expect(card).not.toHaveTextContent(/best picture/i);
    expect(card).not.toHaveTextContent(/slight edge|clear win/);
    expect(card).toHaveTextContent("The frames of B.mkv could not be matched well enough to call a picture difference");
    expect(card).toHaveTextContent("Confidence: no measured picture lead");
  });

  it("a measured win with no rule keeps the plain picture sentence (old rows without the new fields too)", () => {
    const result = full();
    for (const row of list(obj(result.overall).quality)) { delete row.rule_wins; delete row.preferences; delete row.even_with; }
    Object.assign(list(obj(result.overall).quality)[0], { quality_score: 75 });
    show(result);
    expect(region("Best overall")).toHaveTextContent("Confidence: slight edge");
    expect(region("Best overall")).toHaveTextContent("It has the best picture in the measured comparison.");
  });
});

describe("I2 (M05): the picture a player is expected to show is never stated as a fact next to 'not confirmed'", () => {
  it("Quick player rows: 'expected (not confirmed)', never 'You will see: Dolby Vision'", () => {
    const result = quick();
    const order = obj(obj(obj(result.device).devices)[KEY]);
    Object.assign(obj(obj(obj(list(order.groups)[0].basis)[A]).playback), { verdict: "PLAYS_WELL", effective_hdr: "Dolby Vision", issues: [HDR_UNSURE] });
    show(result);
    const players = screen.getByText("Every player on your TV").closest("details")!;
    const row = within(players).getAllByRole("row").find((r) => r.textContent?.includes("A.mkv"))!;
    expect(row).not.toHaveTextContent("You will see: Dolby Vision");
    expect(row).toHaveTextContent("You are expected to see: Dolby Vision (not confirmed); audio:");
    expect(row).toHaveTextContent("Not confirmed that Dolby Vision shows on this player");
  });

  const fullUnsure = (): Json => {
    const result = full();
    const rows = list(obj(obj(obj(result.device).devices)[KEY]).ranking);
    Object.assign(rows.find((r) => r.id === A)!, { verdict: "PLAYS_WELL", effective_hdr: "Dolby Vision", issues: [HDR_UNSURE] });
    return result;
  };

  it("Full player rows: the 'You will see' cell says expected, not a plain Dolby Vision", () => {
    show(fullUnsure());
    const players = screen.getByText("Every player on your TV").closest("details")!;
    const mine = within(players).getByRole("region", { name: /^Your player/ });
    const row = within(mine).getAllByRole("row").find((r) => r.textContent?.includes("A.mkv"))!;
    const cells = within(row).getAllByRole("cell").map((c) => c.textContent);
    expect(cells).not.toContain("Dolby Vision");
    expect(cells).toContain("Dolby Vision expected (not confirmed)");
  });

  it("the device answer card's badge says expected, and the other-versions note does too", () => {
    show(fullUnsure());
    const card = region("Best for your TV");
    const badges = within(card).getByRole("list", { name: "Facts about this version" });
    const items = within(badges).getAllByRole("listitem").map((li) => li.textContent);
    expect(items).not.toContain("Dolby Vision");
    expect(items).toContain("Dolby Vision expected");
    expect(card).toHaveTextContent("Expected to show Dolby Vision on your TV");
  });

  it("a confirmed path keeps the plain words", () => {
    const result = full();
    const rows = list(obj(obj(obj(result.device).devices)[KEY]).ranking);
    Object.assign(rows.find((r) => r.id === A)!, { verdict: "PLAYS_WELL", effective_hdr: "Dolby Vision", issues: [] });
    show(result);
    const items = within(within(region("Best for your TV")).getByRole("list", { name: "Facts about this version" })).getAllByRole("listitem").map((li) => li.textContent);
    expect(items).toContain("Dolby Vision");
  });
});

describe("m8: when every version is blocked for different reasons, each reason is named", () => {
  it("names the FAT32 limit and the silent sound track, once each", () => {
    const FAT = { code: "fat32_limit", severity: "veto", message: "the file is over 4 GB and the USB drive is FAT32", confidence: "official", rule: "filesystem" };
    const AUDIO = { code: "audio_codec_unsupported", severity: "veto", message: "TrueHD audio is silent on this player", confidence: "official", rule: "audio.truehd" };
    const result = quick();
    const order = obj(obj(obj(result.device).devices)[KEY]);
    const groups = list(order.groups);
    const all = groups.flatMap((g) => g.ids as string[]);
    const basis: Json = {};
    for (const g of groups) Object.assign(basis, obj(g.basis));
    all.forEach((id, i) => Object.assign(obj(obj(basis[id]).playback), { verdict: "WONT_PLAY", issues: [i === 1 ? AUDIO : FAT] }));
    order.groups = [{ ...groups[0], ids: all, rank: null, status: "insufficient", basis }];
    show(result);
    const card = region("Best for your TV");
    expect(card).toHaveTextContent("No playable version");
    expect(card).toHaveTextContent("The file is over 4 GB and the USB drive is FAT32.");
    expect(card).toHaveTextContent("TrueHD audio is silent on this player.");
    expect((card.textContent ?? "").split("FAT32.")).toHaveLength(2);
  });
});
