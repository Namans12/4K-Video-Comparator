import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { ComparisonResult } from "./ComparisonResult";
import { ReportPanel } from "./ReportPanel";
import { asRunResult } from "./types";
import type { ReportRef, RunResult } from "./types";
import { localFullBoth, localQuickBoth } from "./testing/fixtures";
import type { Json } from "./testing/fixtures";
import { devicesDoc } from "../suite/testing/fixtures";

const obj = (v: unknown) => v as Json;
const list = (v: unknown) => v as Json[];
const clone = (v: unknown): Json => JSON.parse(JSON.stringify(v)) as Json;
const region = (name: string) => screen.getByRole("region", { name });
const show = (result: unknown) => render(<ComparisonResult result={result as RunResult} devices={devicesDoc()} />);
const FORBIDDEN = /\bKeep\b|\bBest of\b|\bWinner\b|1st|any of them is fine/;

/** The real Full run where A and B have no clear pick between them. `now`: the engine's own fields; without it an older result. */
function noPick(options: { now?: boolean; reason?: string; playback?: boolean } = {}): Json {
  const { now = true, reason = "uncertain", playback = false } = options;
  const result = obj(clone(localFullBoth()).result);
  const spread = (row: Json, i: number, place: number, key: string, shared: boolean, basis: string) => {
    Object.assign(row, { quality_score: 60, [key]: place, margin: 0, even_with: [i === 0 ? "B.mkv" : "A.mkv"], preferences: [], preference_wins: 0,
      preference_losses: 0, same_picture_as: [], rule_wins: [], rule_losses: [] });
    delete row.rule_notes; delete row.shared_rank; delete row.order_basis;
    if (now) Object.assign(row, { shared_rank: shared, order_basis: basis });
  };
  const listed = "no clear pick: listed smaller first";
  for (const doc of [obj(result.overall), obj(result.device)]) {
    const quality = ["A.mkv", "B.mkv", "C.mkv"].map((l) => list(doc.quality).find((q) => q.label === l)!);
    quality.slice(0, 2).forEach((q, i) => spread(q, i, now ? 1 : i + 1, "rank", true, listed));
    Object.assign(quality[2], { rank: 3, quality_score: 10, even_with: [] });
    if (!now) for (const q of quality) { delete q.shared_rank; delete q.order_basis; }
    doc.quality = quality;
    doc.same_picture_groups = [];
    const pick = { reason, ids: quality.slice(0, 2).map((q) => q.id), labels: ["A.mkv", "B.mkv"] };
    delete doc.no_clear_pick;
    if (now) doc.no_clear_pick = pick;
    for (const d of Object.values(obj(doc.devices)).map(obj)) {
      const all = [...list(d.ranking), ...list(d.will_not_play ?? []), ...list(d.not_compared ?? [])];
      const rows = quality.map((q, i): Json => ({ ...all[0], ...all.find((r) => r.id === q.id), id: q.id, label: q.label, quality_rank: q.rank,
        device_rank: i + 1, ranking_score: 80 - 10 * i, playback_score: 90 - 10 * i, verdict: "PLAYS_WELL", tier: 0, why: null }));
      rows.slice(0, 2).forEach((r, i) => {
        spread(r, i, now && !playback ? 1 : i + 1, "device_rank", !playback, playback ? "playback on this device" : listed);
        if (!playback) Object.assign(r, { ranking_score: 80, playback_score: 90 });
      });
      Object.assign(rows[2], { quality_score: 10, even_with: [] });
      Object.assign(d, { ranking: rows, will_not_play: [], not_compared: [], crossing_note: null });
      delete d.no_clear_pick;
      if (now) d.no_clear_pick = playback ? null : pick;
      if (!now) for (const r of rows) { delete r.shared_rank; delete r.order_basis; }
    }
  }
  return result;
}
const sizes = (result: Json, a: number, b: number) => list(result.facts).slice(0, 2).forEach((f, i) => { obj(f.container).size_bytes = [a, b][i]; });

describe("QA4 P7: no clear winner on the answer", () => {
  it.each([
    ["uncertain", "The pictures could not be compared well enough to say which looks better."],
    ["balanced", "The measured pictures show no overall lead between them."],
  ])("%s: both cards name no winner, say why and what the order means", (reason, text) => {
    const result = noPick({ reason });
    sizes(result, 100, 200);
    asRunResult(result);
    const { container } = show(result);
    for (const name of ["Best overall", "Best for your TV"]) {
      const card = region(name);
      expect(within(card).getByRole("heading", { level: 2 })).toHaveTextContent("No clear winner: A.mkv and B.mkv");
      expect(card).toHaveTextContent(text);
      expect(card).toHaveTextContent("A.mkv is listed first only because it is the smaller file.");
      expect(card).not.toHaveTextContent(FORBIDDEN);
      expect(card.querySelector(".compare-winner")).toBeNull();
      expect(within(card).getByRole("row", { name: /C\.mkv/ })).toHaveTextContent("3rd");
    }
    expect(region("Best for your TV")).toHaveTextContent("Playback on your TV does not separate them either.");
    expect(container.textContent).not.toMatch(/listed first because/);
  });
  it.each<[string, number | null, number | null]>([
    ["the first size is not known", null, 200], ["the second size is not known", 100, null], ["no size is known", null, null], ["the first file is larger", 300, 200],
  ])("the first file is not called smaller when %s", (_what, a, b) => {
    const result = noPick();
    list(result.facts).slice(0, 2).forEach((f, i) => { obj(f.container).size_bytes = [a, b][i]; });
    const { container } = show(result);
    expect(region("Best overall")).toHaveTextContent("The order they are listed in does not say that one is better.");
    expect(container).not.toHaveTextContent(/smaller file|by its name/);
  });
  it("two files of the same size are listed by name, not called smaller", () => {
    const result = noPick();
    sizes(result, 100, 100);
    show(result);
    expect(region("Best overall")).toHaveTextContent("A.mkv is listed first only by its name.");
    expect(region("Best overall")).not.toHaveTextContent("smaller");
  });
  it("a device where playback separates them has a pick and says playback decided", () => {
    show(noPick({ playback: true }));
    expect(within(region("Best overall")).getByRole("heading", { level: 2 })).toHaveTextContent("No clear winner");
    const device = region("Best for your TV");
    expect(within(device).getByRole("heading", { level: 2 })).toHaveTextContent("A.mkv");
    expect(device).toHaveTextContent("playback on your TV decided between it and B.mkv, because the pictures did not");
    expect(device).toHaveTextContent("Confidence: better playback on your TV");
    expect(device).not.toHaveTextContent(/best picture/i);
  });
  it("a same picture that playback turned round says playback decided, not the smaller file", () => {
    const result = noPick({ playback: true });
    const doc = obj(result.device);
    list(doc.quality).slice(0, 2).forEach((q, i) => Object.assign(q, { rank: 2 - i, shared_rank: false, order_basis: "same picture: smaller file first", even_with: [] }));
    doc.no_clear_pick = null; doc.same_picture_groups = [["A.mkv", "B.mkv"]];
    for (const d of Object.values(obj(doc.devices)).map(obj)) list(d.ranking).slice(0, 2).forEach((r, i) => Object.assign(r, { quality_rank: 2 - i, even_with: [] }));
    show(result);
    const device = region("Best for your TV");
    expect(within(device).getByRole("heading", { level: 2 })).toHaveTextContent("A.mkv");
    expect(device).toHaveTextContent("playback on your TV decided between it and B.mkv.");
    expect(device).toHaveTextContent("Confidence: better playback on your TV");
  });
  /** B will not play on the TV; C is a clear third or left out of the device list. */
  const blockB = (result: Json, keepC: boolean) => {
    for (const d of Object.values(obj(obj(result.device).devices)).map(obj)) {
      const [a, b, c] = list(d.ranking);
      Object.assign(a, { device_rank: 1, shared_rank: false, order_basis: "measured" });
      Object.assign(b, { verdict: "WONT_PLAY", device_rank: null });
      Object.assign(c, { device_rank: 2 });
      Object.assign(d, { ranking: keepC ? [a, c] : [a], will_not_play: keepC ? [b] : [b, c], no_clear_pick: null });
    }
    return result;
  };
  it.each([true, false])("I1: a shared picture place with a blocked rival never says best picture (third file plays: %s)", (keepC) => {
    show(blockB(noPick(), keepC));
    expect(within(region("Best overall")).getByRole("heading", { level: 2 })).toHaveTextContent("No clear winner");
    const device = region("Best for your TV");
    expect(within(device).getByRole("heading", { level: 2 })).toHaveTextContent("A.mkv");
    expect(device).toHaveTextContent("the pictures did not decide between it and B.mkv, but B.mkv will not play on your TV.");
    expect(device).not.toHaveTextContent(/best picture/i);
  });
  it("I1: a measured same picture with a blocked rival never says best picture", () => {
    const result = noPick();
    for (const doc of [obj(result.overall), obj(result.device)]) {
      list(doc.quality).slice(0, 2).forEach((q, i) => Object.assign(q, { rank: i + 1, shared_rank: false, order_basis: "same picture: smaller file first", even_with: [] }));
      doc.no_clear_pick = null; doc.same_picture_groups = [["A.mkv", "B.mkv"]];
    }
    show(blockB(result, false));
    const device = region("Best for your TV");
    expect(device).toHaveTextContent("its picture measured the same as B.mkv, but B.mkv will not play on your TV.");
    expect(device).not.toHaveTextContent(/best picture/i);
  });
  it("I1: a rival that plays but comes third on the TV is not hidden behind best picture", () => {
    const result = noPick({ playback: true });
    for (const d of Object.values(obj(obj(result.device).devices)).map(obj)) {
      const [a, b, c] = list(d.ranking);
      Object.assign(b, { device_rank: 3 }); Object.assign(c, { device_rank: 2 });
      d.ranking = [a, c, b];
    }
    show(result);
    expect(region("Best for your TV")).toHaveTextContent("the pictures did not decide between it and B.mkv, but it plays better on your TV than B.mkv.");
    expect(region("Best for your TV")).not.toHaveTextContent(/best picture/i);
  });
  it("I1: a real picture lead still says best picture", () => {
    const result = blockB(noPick(), false);
    for (const doc of [obj(result.overall), obj(result.device)]) {
      list(doc.quality).slice(0, 2).forEach((q, i) => Object.assign(q, { rank: i + 1, shared_rank: false, order_basis: "measured", even_with: [] }));
      doc.no_clear_pick = null;
    }
    show(result);
    expect(region("Best for your TV")).toHaveTextContent("it has the best picture in the comparison");
  });
  it("lower files that share a place say so", () => {
    const result = noPick();
    for (const doc of [obj(result.overall), obj(result.device)]) {
      const [a, b, c] = list(doc.quality);
      Object.assign(a, { rank: 1, quality_score: 90, shared_rank: false, order_basis: "measured", even_with: [] });
      Object.assign(b, { rank: 2, quality_score: 30 }); Object.assign(c, { rank: 2, quality_score: 30, shared_rank: true });
      doc.no_clear_pick = null;
    }
    show(result);
    const table = within(region("Best overall")).getByRole("table");
    for (const name of [/B\.mkv/, /C\.mkv/]) expect(within(table).getByRole("row", { name })).toHaveTextContent("Tie for 2nd");
  });
  it("an older result that ordered such files by size alone is read honestly", () => {
    const result = noPick({ now: false });
    asRunResult(result);
    show(result);
    for (const name of ["Best overall", "Best for your TV"]) {
      expect(within(region(name)).getByRole("heading", { level: 2 })).toHaveTextContent("No clear winner: A.mkv and B.mkv");
      expect(region(name)).toHaveTextContent("this older result does not say which");
      expect(region(name)).not.toHaveTextContent(FORBIDDEN);
    }
  });
  it("Quick: a tie names no winner", () => {
    const result = obj(clone(localQuickBoth()).result);
    const groups = list(obj(result.overall).groups);
    groups[0].ids = [...(groups[0].ids as string[]), ...(groups[1].ids as string[])]; groups[0].status = "tie";
    Object.assign(groups[0].basis as Json, groups[1].basis); groups.splice(1, 1);
    show(result);
    expect(region("Best overall")).toHaveTextContent("No single winner");
    expect(region("Best overall")).not.toHaveTextContent(/\bKeep\b/);
  });
});

describe("QA4 live: a same picture names what put the file first, on both cards", () => {
  const SMALLER = "same picture: smaller file first";
  /** A and B measure the same picture and no rule picked one; the engine's own basis says what did. */
  const samePair = (basis: string | undefined, change: (q: Json, i: number) => void = () => {}): Json => {
    const result = noPick();
    sizes(result, 100, 200);
    for (const doc of [obj(result.overall), obj(result.device)]) {
      const rows = [doc, ...Object.values(obj(doc.devices)).map(obj)].flatMap((d) => [list(d.quality ?? d.ranking)]);
      for (const set of rows) set.slice(0, 2).forEach((q, i) => {
        Object.assign(q, { shared_rank: false, order_basis: basis, even_with: [], same_picture_as: [i === 0 ? "B.mkv" : "A.mkv"] }, "rank" in q ? { rank: i + 1 } : { device_rank: i + 1, quality_rank: i + 1 });
        if (basis === undefined) { delete q.order_basis; delete q.shared_rank; }
        change(q, i);
      });
      doc.no_clear_pick = null; doc.same_picture_groups = [["A.mkv", "B.mkv"]];
      for (const d of Object.values(obj(doc.devices)).map(obj)) d.no_clear_pick = null;
    }
    return result;
  };
  const says = (overall: string, device: string) => {
    expect(within(region("Best overall")).getByRole("heading", { level: 2 })).toHaveTextContent("A.mkv");
    expect(region("Best overall")).toHaveTextContent(overall);
    expect(region("Best for your TV")).toHaveTextContent(device);
    expect(region("Best for your TV")).toHaveTextContent("Confidence: same picture");
  };
  it("the smaller file", () => {
    const result = samePair(SMALLER);
    asRunResult(result);
    show(result);
    says("Same picture as B.mkv, so either is fine; picked because it is the smaller file.", "its picture is the same as B.mkv; picked because it is the smaller file.");
  });
  it("files of one size are not called smaller", () => {
    const result = samePair(SMALLER);
    sizes(result, 100, 100);
    show(result);
    says("so either is fine; the files are the same size, so it is listed first only by its name.", "the files are the same size, so it is listed first only by its name.");
    expect(region("Best overall")).not.toHaveTextContent("smaller");
  });
  it("the comparisons with the other files", () => {
    show(samePair("measured", (q, i) => { q.quality_score = 60 - 5 * i; }));
    says("picked because it did better in the comparisons with the other files.", "picked because it did better in the comparisons with the other files.");
  });
  it("a preference that the pair itself does not name", () => {
    show(samePair("rule"));
    says("picked because of a file preference, not the picture.", "picked because of a file preference, not the picture.");
  });
  it("playback on the device, when only that separates them there", () => {
    show(samePair(SMALLER, (q, i) => { if ("playback_score" in q) Object.assign(q, { playback_score: 90 - 20 * i, ranking_score: 80 - 10 * i }); }));
    says("picked because it is the smaller file.", "its picture is the same as B.mkv; picked because it plays better on your TV.");
    expect(region("Best for your TV")).not.toHaveTextContent("smaller file");
  });
  it("a named rule stays named, now on the device card too", () => {
    show(samePair("rule", (q, i) => { q.preferences = [{ other: i === 0 ? "B.mkv" : "A.mkv", preferred: i === 0, rule: "CONTAINER: MKV > MP4", stage: "tie_break", picture: "same" }]; }));
    says("Same picture as B.mkv; picked because MKV is preferred over MP4.", "its picture is the same as B.mkv; picked because MKV is preferred over MP4.");
  });
  const mp4Second = (result: Json) => { obj(list(result.facts)[1].container).format = "mov,mp4,m4a,3gp,3g2,mj2"; return result; };
  const MKV = { rule: "CONTAINER: MKV > MP4", stage: "tie_break", picture: "same" };
  const named = (q: Json, i: number) => { q.preferences = [{ other: i === 0 ? "B.mkv" : "A.mkv", preferred: i === 0, ...MKV }]; };
  const plays = (q: Json, i: number) => { if ("playback_score" in q) Object.assign(q, { playback_score: 92 - 16 * i, ranking_score: 76 - 8 * i }); };

  it.each([
    ["the smaller file", SMALLER, "picked because it is the smaller file."],
    ["the measured comparisons", "measured", "picked because it did better in the comparisons with the other files."],
    ["an unnamed preference", "rule", "picked because of a file preference, not the picture."],
  ])("I1: MKV before MP4 is never guessed when the stored basis says %s", (_what, basis, words) => {
    show(mp4Second(samePair(basis)));
    says(words, words);
    expect(region("Best overall")).not.toHaveTextContent("MKV is preferred");
    expect(region("Best for your TV")).not.toHaveTextContent("MKV is preferred");
  });
  it("I1: a named rule is not the reason when the stored basis says the comparisons decided", () => {
    show(samePair("measured", (q, i) => { named(q, i); q.quality_score = 60 - 5 * i; }));
    says("picked because it did better in the comparisons with the other files.", "picked because it did better in the comparisons with the other files.");
    expect(region("Best overall")).not.toHaveTextContent("MKV is preferred");
  });
  it("I1: an even pair without a named rule gets no guessed one either", () => {
    show(mp4Second(samePair("measured", (q, i) => { q.quality_score = 60 - 5 * i; q.same_picture_as = []; q.even_with = [i === 0 ? "B.mkv" : "A.mkv"]; })));
    expect(region("Best overall")).toHaveTextContent("No overall picture lead over B.mkv, so it was a close call.");
  });
  it("I1: an older result without a basis keeps the container words", () => {
    show(mp4Second(samePair(undefined, (q) => { q.same_picture_as = ["A.mkv", "B.mkv"]; })));
    says("Same picture as B.mkv; picked because MKV is preferred over MP4.", "its picture is the same as B.mkv; picked because MKV is preferred over MP4.");
  });
  it.each<[string, string, (q: Json, i: number) => void]>([
    ["a named rule", "rule", named],
    ["an unnamed preference", "rule", () => {}],
    ["the smaller file", SMALLER, () => {}],
    ["equal comparisons", "measured", () => {}],
  ])("I2: on the device, playback comes before %s when the picture scores are equal", (_what, basis, change) => {
    const note = "A.mkv and B.mkv measure the same picture, so playback decides on this device (playback 92 vs 76).";
    const result = samePair(basis, (q, i) => { change(q, i); plays(q, i); });
    for (const d of Object.values(obj(obj(result.device).devices)).map(obj)) d.crossing_note = note;
    show(mp4Second(result));
    const tv = region("Best for your TV");
    expect(tv).toHaveTextContent("its picture is the same as B.mkv; picked because it plays better on your TV.");
    expect(tv).not.toHaveTextContent(/MKV is preferred|file preference|smaller file/);
    expect(region("Best overall")).not.toHaveTextContent("plays better");
    expect(screen.getByText("Every player on your TV").closest("details")).toHaveTextContent(note);
  });
  it("I2: the same for a format rule and for an even pair, where the picture is not the same", () => {
    const rule = { rule: "DYNAMIC_RANGE: DOLBY_VISION > SDR", picture_lean: "same" };
    const changes: ((q: Json, i: number) => void)[] = [
      (q, i) => { q.same_picture_as = []; if (i === 0) q.rule_wins = [{ ...rule, other: "B.mkv" }]; },
      (q, i) => { q.same_picture_as = []; q.even_with = [i === 0 ? "B.mkv" : "A.mkv"]; q.preferences = [{ other: i === 0 ? "B.mkv" : "A.mkv", preferred: i === 0, ...MKV, picture: "even" }]; },
    ];
    for (const change of changes) {
      const result = samePair("rule", (q, i) => { change(q, i); plays(q, i); });
      for (const doc of [obj(result.overall), obj(result.device)]) doc.same_picture_groups = [];
      const { unmount } = show(result);
      const tv = region("Best for your TV");
      expect(tv).toHaveTextContent("playback on your TV decided between it and B.mkv.");
      expect(tv).toHaveTextContent("Confidence: better playback on your TV");
      expect(tv).not.toHaveTextContent(/over SDR rule|MKV is preferred/);
      unmount();
    }
  });
  const LISTED = "A.mkv is listed first because MKV is preferred over MP4. This is a preference, not a measured difference.";
  const overallList = () => screen.getByText("How this answer was made").closest("details")!;
  const tvList = () => screen.getByText("Every player on your TV").closest("details")!;
  const noNotes = (result: Json) => { for (const d of Object.values(obj(obj(result.device).devices)).map(obj)) d.crossing_note = null; return result; };
  /** A named rule for the pair, with the device rows changed on their own. */
  const pairWith = (basis: string | undefined, device: (q: Json, i: number) => void = () => {}, both: (q: Json, i: number) => void = () => {}) =>
    samePair(basis, (q, i) => { named(q, i); both(q, i); if ("playback_score" in q) device(q, i); });

  it("the opened lists name a preference only in the list whose order it decided", () => {
    show(noNotes(pairWith("rule", plays)));
    expect(region("Best overall")).toHaveTextContent("picked because MKV is preferred over MP4.");
    expect(overallList()).toHaveTextContent(LISTED);
    expect(region("Best for your TV")).toHaveTextContent("picked because it plays better on your TV.");
    expect(tvList()).toHaveTextContent("A.mkv and B.mkv measure the same picture. Playback on this player put A.mkv above B.mkv.");
    expect(tvList()).not.toHaveTextContent("MKV is preferred");
  });
  it("the opened list says it once: not again under the engine's own note", () => {
    const result = pairWith("rule", plays);
    for (const d of Object.values(obj(obj(result.device).devices)).map(obj)) d.crossing_note = "A.mkv and B.mkv measure the same picture, so playback decides on this device (playback 92 vs 76).";
    show(result);
    expect(tvList()).toHaveTextContent("so playback decides on this device");
    expect(tvList()).not.toHaveTextContent(/MKV is preferred|Playback on this player put/);
  });
  it("a file that playback put first over the preferred one is never said to be second by preference", () => {
    show(noNotes(pairWith("rule", (q, i) => Object.assign(q, { order_basis: "playback on this device", device_rank: 2 - i, quality_rank: i + 1, playback_score: 76 + 16 * i, ranking_score: 68 + 8 * i }))));
    expect(overallList()).toHaveTextContent(LISTED);
    expect(tvList()).toHaveTextContent("Playback on this player put B.mkv above A.mkv.");
    expect(tvList()).not.toHaveTextContent("MKV is preferred");
  });
  it("where the comparisons with the other files decided, both lists say that", () => {
    show(pairWith("measured", undefined, (q, i) => { q.quality_score = 60 - 5 * i; }));
    for (const list of [overallList(), tvList()]) {
      expect(list).toHaveTextContent("A.mkv and B.mkv measure the same picture. A.mkv is listed above B.mkv because it did better in the comparisons with the other files.");
      expect(list).not.toHaveTextContent("MKV is preferred");
    }
  });
  it("N1: a rule against a file that playback moved away does not make the preference the reason", () => {
    // Shares A 57.5, C 46.35, B 46.15: "rule" on A is about C, its neighbour on picture. Playback puts C last on the device.
    const result = noNotes(pairWith("rule", (q, i) => { q.quality_rank = 1 + 2 * i; }, (q, i) => { q.quality_score = [57.5, 46.15][i]; }));
    for (const d of Object.values(obj(obj(result.device).devices)).map(obj)) {
      Object.assign(list(d.ranking)[2], { quality_score: 46.35, quality_rank: 2, device_rank: 3, order_basis: "playback on this device" });
    }
    show(result);
    expect(region("Best for your TV")).toHaveTextContent("picked because it did better in the comparisons with the other files.");
    expect(region("Best for your TV")).not.toHaveTextContent("MKV is preferred");
    expect(tvList()).toHaveTextContent("A.mkv is listed above B.mkv because it did better in the comparisons with the other files.");
    expect(tvList()).not.toHaveTextContent("MKV is preferred");
  });
  it("a preferred file that the comparisons put lower is not said to be listed first", () => {
    show(pairWith("measured", undefined, (q, i) => { q.quality_score = 60 - 5 * i; q.preferences = [{ other: i === 0 ? "B.mkv" : "A.mkv", preferred: i === 1, ...MKV }]; }));
    expect(overallList()).toHaveTextContent("A.mkv is listed above B.mkv because it did better in the comparisons with the other files.");
    expect(overallList()).not.toHaveTextContent("B.mkv is listed first");
  });
  it("where the preference decided, or an older result does not say, the lists keep their words", () => {
    for (const basis of ["rule", undefined]) {
      const { unmount } = show(pairWith(basis));
      expect(overallList()).toHaveTextContent(LISTED);
      expect(tvList()).toHaveTextContent(LISTED);
      unmount();
    }
  });
  it.each<[string, number | null, number | null]>([
    ["the first size is not known", null, 200], ["the second size is not known", 100, null], ["the first file is larger", 300, 200],
  ])("M3: not called the smaller file when %s", (_what, a, b) => {
    const result = samePair(SMALLER);
    list(result.facts).slice(0, 2).forEach((f, i) => { obj(f.container).size_bytes = [a, b][i]; });
    show(result);
    says("Same picture as B.mkv, so either is fine.", "its picture is the same as B.mkv.");
    expect(region("Best overall")).not.toHaveTextContent("smaller file");
  });
  it("an older result without a basis invents no reason", () => {
    show(samePair(undefined, (q) => { q.same_picture_as = ["A.mkv", "B.mkv"]; }));
    says("Same picture as B.mkv, so either is fine.", "its picture is the same as B.mkv.");
  });
});

describe("QA4 P8 and P3: measured leans on the answer", () => {
  const withNote = () => {
    const result = noPick({ reason: "balanced" });
    const [a, b] = list(obj(result.overall).quality);
    // the report has B as Video 1
    result.pair_notes = [{ names: ["B.mkv", "A.mkv"], ids: [b.id, a.id], measured_at: "The detail checks compared both pictures at 1920x800.", leans: {
      why: "the measurements were too mixed to call (Video 1 won 1 axis, Video 2 won 0 axes)",
      checks: [{ kind: "axis", label: "Detail", better: 0, values: [9.9, 8.6], percent: 14.1, even: false }] } }];
    return result;
  };
  it("says once, on the first card, what leaned where and that it decided nothing", () => {
    const result = withNote();
    asRunResult(result);
    show(result);
    expect(region("Best overall")).toHaveTextContent("Measured leans, not trusted enough to decide: B.mkv measured better on Detail. Why not: the measurements were too mixed to call (B.mkv won 1 axis, A.mkv won 0 axes).");
    expect(region("Best for your TV")).not.toHaveTextContent("Measured leans");
    const more = screen.getByText("More about the picture checks").closest("details")!;
    expect(more).not.toHaveAttribute("open");
    expect(more).toHaveTextContent("Detail: B.mkv measured better (9.90 against 8.60, 14.1% apart)");
    expect(more).toHaveTextContent("The detail checks compared both pictures at 1920x800.");
  });
  it("shows nothing for a result without the new fields, and refuses a broken one", () => {
    show(obj(clone(localFullBoth()).result));
    expect(screen.queryByText("More about the picture checks")).toBeNull();
    const broken = withNote();
    obj(list(broken.pair_notes)[0].leans).checks = [{ label: "x" }];
    expect(() => asRunResult(broken)).toThrow();
  });
});

describe("QA4 R1: two files with the same name in Compare", () => {
  it("are told apart by folder in the headline, the tables and the reports", () => {
    const result = noPick();
    const paths = ["D:\\Films\\Blu-ray\\Movie.mkv", "D:\\Films\\Web\\movie.mkv"];
    list(obj(result.snapshot).candidates).slice(0, 2).forEach((c, i) => { c.path = paths[i]; });
    const text = JSON.stringify(result).replaceAll('"A.mkv"', '"Movie.mkv"').replaceAll('"B.mkv"', '"movie.mkv"');
    const { container } = show(JSON.parse(text));
    expect(within(region("Best overall")).getByRole("heading", { level: 2 })).toHaveTextContent("No clear winner: Movie.mkv (in Blu-ray) and movie.mkv (in Web)");
    const how = screen.getByText("How this answer was made").closest("details")!;
    expect(how).toHaveTextContent("Movie.mkv (in Blu-ray)");
    expect(how).toHaveTextContent("movie.mkv (in Web)");
    expect(container.textContent).not.toContain("D:\\Films");
  });
  it("a report title uses the versions' own names by id", () => {
    const refs = [{ report_id: "r1", name: "x.json", kind: "json", url: "/u", sha256: "0", pair: ["Movie.mkv", "Movie.mkv"], pair_ids: ["1", "2"] }] as ReportRef[];
    render(<ReportPanel reports={refs} shortById={new Map([["1", "Movie.mkv (in One)"], ["2", "Movie.mkv (in Two)"]])} />);
    expect(screen.getByText("Movie.mkv (in One) vs Movie.mkv (in Two)")).toBeInTheDocument();
  });
});

describe("QA4 LOW-MATCH-WORDS: a pick on frames that matched only partly is called a hint", () => {
  const HINT = "The frames of A.mkv matched those of B.mkv only partly, so treat this as a hint.";
  /** The real Full run, where the engine marked the pair A and B. */
  const partly = (mark = true): Json => {
    const result = obj(clone(localFullBoth()).result);
    if (mark) for (const doc of [obj(result.overall), obj(result.device)]) {
      const rows = [...list(doc.quality), ...Object.values(obj(doc.devices)).flatMap((d) => list(obj(d).ranking))];
      for (const r of rows) if (r.label !== "C.mkv") r.partly_matched = [r.label === "A.mkv" ? "B.mkv" : "A.mkv"];
    }
    return result;
  };
  const winnerOf = (name: string) => within(region(name)).getByRole("heading", { level: 2 }).textContent;

  it("both cards and the opened sections say so once, the pick stays", () => {
    const { unmount } = show(partly(false));
    const before = ["Best overall", "Best for your TV"].map(winnerOf);
    expect(before[0]).toBe("A.mkv");
    expect(document.body.textContent).not.toContain("only partly");
    unmount();
    const result = partly();
    asRunResult(result);
    show(result);
    expect(["Best overall", "Best for your TV"].map(winnerOf)).toEqual(before);
    for (const name of ["Best overall", "Best for your TV"]) expect(within(region(name)).getAllByText(HINT)).toHaveLength(1);
    for (const summary of ["Every player on your TV", "How this answer was made"]) {
      const section = screen.getByText(summary).closest("details")!;
      const players = within(section).queryAllByRole("region").length || 1;
      expect(within(section).getAllByText(HINT)).toHaveLength(players);
    }
  });
  it("a pick whose own comparisons matched well says nothing on its card", () => {
    const result = partly(false);
    for (const q of list(obj(result.overall).quality)) if (q.label !== "A.mkv") q.partly_matched = [q.label === "B.mkv" ? "C.mkv" : "B.mkv"];
    show(result);
    expect(region("Best overall")).not.toHaveTextContent("only partly");
    expect(screen.getByText("How this answer was made").closest("details")).toHaveTextContent("only partly");
  });
});

describe("QA4 Q-laptop: a Quick device card says what put the first file first", () => {
  type Row = { hdr?: string; score?: number; verdict?: string; range?: number[] };
  /** A Quick laptop answer: the first file alone on top, the others together in second place. */
  const laptop = (first: Row, rest: Row[]): Json => {
    const result = obj(clone(localQuickBoth()).result);
    const doc = obj(result.device);
    const [key] = Object.keys(obj(doc.devices));
    const order = obj(obj(doc.devices)[key]);
    const all = list(order.groups).flatMap((g) => list(g.ids) as unknown as string[]);
    const template = obj(obj(list(order.groups)[0].basis)[all[0]]);
    const basis = (r: Row): Json => {
      const b = clone(template);
      const score = r.score ?? 80;
      Object.assign(obj(b.observed), { width: 3840, bitrate: 20000, hdr: [], lossless_audio: [] });
      Object.assign(obj(b.known), { width: true, hdr: true, bitrate: true, lossless_audio: true });
      Object.assign(obj(b.playback), { verdict: r.verdict ?? "PLAYS_WELL", score, score_range: r.range ?? [score, score], effective_hdr: r.hdr ?? "SDR", issues: [],
        effective_hdr_class: r.hdr === "wrong colours" ? "broken" : "sdr" });
      return b;
    };
    const ids = all.slice(1, 1 + rest.length);
    order.groups = [
      { rank: 1, status: "estimated", ids: [all[0]], limitations: [], basis: { [all[0]]: basis(first) } },
      { rank: 2, status: rest.length > 1 ? "tie" : "estimated", ids, limitations: [], basis: Object.fromEntries(ids.map((id, i) => [id, basis(rest[i])])) },
    ];
    order.winner_ids = [all[0]];
    doc.devices = { "laptop/vlc": order };
    Object.assign(obj(result.request), { device: "laptop", player: "vlc", primary_player: "vlc" });
    return result;
  };
  const reason = (result: Json) => { show(result); return region("Best for your laptop").querySelector(".compare-reason")!.textContent!; };
  const converted: Row = { hdr: "SDR (tone-mapped)", score: 76 };

  it("SDR already, while the others are converted from HDR", () => {
    expect(reason(laptop({ score: 82 }, [converted, converted]))).toMatch(/, and it is SDR already, while \S+ and \S+ are converted from HDR\.$/);
  });
  it("one other file reads in the singular", () => {
    expect(reason(laptop({ score: 82 }, [converted]))).toMatch(/, and it is SDR already, while \S+ is converted from HDR\.$/);
  });
  it.each<[string, Row, Row]>([
    ["score", { score: 82 }, { score: 70 }],
    ["verdict", { verdict: "PLAYS_WELL" }, { verdict: "PLAYS_DEGRADED" }],
    ["certainty", { range: [80, 80] }, { range: [60, 90] }],
  ])("playback decided by its %s", (_why, first, other) => {
    expect(reason(laptop(first, [other]))).toMatch(/, and it plays better on your laptop than \S+\.$/);
  });
  it("M4: a picture with wrong colours counts before the score, as in the engine", () => {
    expect(reason(laptop({}, [{ hdr: "wrong colours" }]))).toMatch(/, and it plays better on your laptop than \S+\.$/);
  });
  it.each<[string, Row, Row]>([
    ["equal scores", {}, {}],
    ["scores the engine counts as equal (M4: half-way to the low end of the range)", { score: 70, range: [70, 70] }, { score: 80, range: [60, 100] }],
  ])("playback that is level leaves the file details as the reason: %s", (_what, first, other) => {
    const result = laptop(first, [other]);
    const order = Object.values(obj(obj(result.device).devices)).map(obj)[0];
    const [top] = list(order.groups);
    obj(obj(Object.values(obj(top.basis))[0]).observed).bitrate = 40000;
    const text = reason(result);
    expect(text).toContain("bitrate");
    expect(text).not.toContain("plays better");
  });
});
