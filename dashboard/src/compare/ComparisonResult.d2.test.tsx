// QA round 3, task D2: coverage per release (M10), honest sample sizes (N07 Compare half), picture ties and
// ranking-share labels (A01, N01). Rows are built here, never read from the shared engine fixtures.
import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { ComparisonResult } from "./ComparisonResult";
import { FactsTable } from "./FactsTable";
import type { RunResult } from "./types";
import { localFullBoth, localQuickBoth } from "./testing/fixtures";
import type { Json } from "./testing/fixtures";
import { devicesDoc } from "../suite/testing/fixtures";
import type { ScoreRecord } from "../suite/types";

const obj = (v: unknown) => v as Json;
const list = (v: unknown) => v as Json[];
const clone = (v: unknown): Json => JSON.parse(JSON.stringify(v)) as Json;
const A = "2e9929ac57d537af2a54a53d3c96d15af6fb4526";
const B = "aa62d61172a26aa7aec6cfa47a3e4bcc892d06c9";
const C = "7b744b6c607f349a50d8af4e976ef0ac7c0b3d49";
const show = (result: unknown) => render(<ComparisonResult result={result as RunResult} devices={devicesDoc()} />);
const quick = (): Json => obj(clone(localQuickBoth()).result);
const full = (): Json => obj(clone(localFullBoth()).result);
const record = (result: Json, id: string): Json => list(result.facts).find((f) => f.id === id)!;
const HEAD_NOTE = "only the start of the file was downloaded and probed";
const TAIL_NOTE = "only the start and the end of the file were downloaded and probed";

describe("M10: one release never gets another release's probe history", () => {
  it("a Quick group of two releases lists each release's own note", () => {
    const result = quick();
    Object.assign(obj(record(result, A).source), { probe_coverage: "head", partial: true, caveats: [HEAD_NOTE] });
    Object.assign(obj(record(result, B).source), { probe_coverage: "head_tail", partial: true, caveats: [TAIL_NOTE] });
    const overall = obj(result.overall);
    const group = list(overall.groups)[0];
    group.ids = [A, B];
    group.basis = { [A]: obj(group.basis)[A], [B]: obj(group.basis)[A] };
    group.limitations = [HEAD_NOTE, TAIL_NOTE];
    show(result);
    const how = screen.getByText("How this answer was made").closest("details")!;
    const limits = within(how).getByLabelText(/^Limits of Best overall/);
    const items = within(limits).getAllByRole("listitem").map((li) => li.textContent);
    expect(items).toEqual([`A.mkv: ${HEAD_NOTE}`, `B.mkv: ${TAIL_NOTE}`]);
  });

  it("releases with the same history share one line that names them all", () => {
    const result = quick();
    for (const id of [A, B]) Object.assign(obj(record(result, id).source), { probe_coverage: "head", partial: true, caveats: [HEAD_NOTE] });
    const group = list(obj(result.overall).groups)[0];
    group.ids = [A, B];
    group.basis = { [A]: obj(group.basis)[A], [B]: obj(group.basis)[A] };
    group.limitations = [HEAD_NOTE];
    show(result);
    const how = screen.getByText("How this answer was made").closest("details")!;
    expect(within(within(how).getByLabelText(/^Limits of Best overall/)).getAllByRole("listitem").map((li) => li.textContent))
      .toEqual([`A.mkv and B.mkv: ${HEAD_NOTE}`]);
  });
});

describe("M10: lossless claims and grammar in the Quick reason", () => {
  const setup = (second: string[], coverage: string) => {
    const result = quick();
    Object.assign(obj(record(result, A).source), { probe_coverage: coverage });
    record(result, A).audio = [{ codec: "truehd", lang: "eng", channels: 8, lossless: true }];
    const overall = obj(result.overall);
    const template = obj(obj(list(overall.groups)[0].basis)[A]);
    const mk = (lossless: boolean[]) => { const b = clone(template); Object.assign(obj(b.observed), { width: 1920, bitrate: 10000, hdr: [], lossless_audio: lossless });
      Object.assign(obj(b.known), { width: true, hdr: true, bitrate: true, lossless_audio: true }); return b; };
    overall.groups = [
      { rank: 1, status: "estimated", ids: [A], limitations: [], basis: { [A]: mk([true]) } },
      { rank: 2, status: second.length > 1 ? "tie" : "estimated", ids: second, limitations: [], basis: Object.fromEntries(second.map((id) => [id, mk([false])])) },
    ];
    overall.winner_ids = [A];
    return result;
  };
  it("names every release it is compared with and uses the plural verb", () => {
    show(setup([B, C], "full"));
    const text = screen.getByRole("region", { name: "Best overall" }).textContent ?? "";
    expect(text).toContain("that B.mkv and C.mkv do not have");
    expect(text).not.toMatch(/does not have/);
    expect(text).not.toMatch(/[.,]{2}/);
  });
  it("describes the track by codec, layout and language", () => {
    show(setup([B], "full"));
    expect(screen.getByRole("region", { name: "Best overall" })).toHaveTextContent("lossless audio (TrueHD 8 channels, English) that B.mkv does not have");
  });
  it("does not claim lossless as a fact from a partial read", () => {
    show(setup([B], "head"));
    const text = screen.getByRole("region", { name: "Best overall" }).textContent ?? "";
    expect(text).toContain("audio listed as lossless in the file header");
    expect(text).not.toContain("lossless audio (");
  });
});

describe("FactsTable: coverage and sound per release", () => {
  const records = (): ScoreRecord[] => list(full().facts) as unknown as ScoreRecord[];
  it("says start only versus start and end, per release", () => {
    const r = records();
    Object.assign(obj(r[0].source), { probe_coverage: "head", partial: true });
    Object.assign(obj(r[1].source), { probe_coverage: "head_tail", partial: true });
    render(<FactsTable records={r} />);
    expect(screen.getByRole("rowheader", { name: "A.mkv" }).closest("tr")).toHaveTextContent("the start only");
    expect(screen.getByRole("rowheader", { name: "A.mkv" }).closest("tr")).not.toHaveTextContent("the start and the end");
    expect(screen.getByRole("rowheader", { name: "B.mkv" }).closest("tr")).toHaveTextContent("the start and the end");
  });
  it("states the bounded scan sizes from the engine's fields", () => {
    const r = records();
    Object.assign(obj((r[0] as unknown as Json).hdr), {
      dolby_vision: { status: "ok", frames_scanned: 0, stop_reason: "signalling_only" },
      hdr10plus: { status: "absent", frames_scanned: 3, slices_scanned: 1, stop_reason: "first_frames_only" },
    });
    Object.assign(obj((r[1] as unknown as Json).hdr), {
      dolby_vision: { status: "ok", frames_scanned: 143000, stop_reason: "whole_file" },
      hdr10plus: { status: "not_scanned", frames_scanned: null, slices_scanned: 0, stop_reason: "not_pq" },
    });
    render(<FactsTable records={r} />);
    const a = screen.getByRole("rowheader", { name: "A.mkv" }).closest("tr")!;
    expect(a).toHaveTextContent("Dolby Vision: only the file's signalling was read, no picture frames were checked");
    expect(a).toHaveTextContent("HDR10+: only the first 3 frames at the start were checked, not the whole film");
    const b = screen.getByRole("rowheader", { name: "B.mkv" }).closest("tr")!;
    expect(b).toHaveTextContent("Dolby Vision: the whole file was read (143,000 frames)");
    expect(b).toHaveTextContent("HDR10+: not looked for");
  });
  it("an old record without sample sizes says not recorded", () => {
    const old = records();
    // The regenerated engine fixture carries the sample sizes; an old saved record has none of them.
    for (const rec of old) {
      const hdr = obj((rec as unknown as Json).hdr);
      for (const part of [obj(hdr.dolby_vision), obj(hdr.hdr10plus)]) {
        for (const key of ["frames_scanned", "slices_scanned", "stop_reason"]) delete part[key];
      }
    }
    render(<FactsTable records={old} />);
    expect(screen.getByRole("rowheader", { name: "A.mkv" }).closest("tr")).toHaveTextContent("sample sizes: not recorded");
  });
  it("lists identical tracks once, with profile, layout and language, and no unverified lossless claim", () => {
    const r = records();
    Object.assign(obj(r[0].source), { probe_coverage: "head", partial: true });
    (r[0] as unknown as Json).audio = [
      { codec: "truehd", lang: "eng", channels: 8, lossless: true },
      ...[1, 2, 3].map(() => ({ codec: "dts", profile: "DTS-HD MA", lang: "", channels_label: "7.1", lossless: true })),
      { codec: "dts", profile: "DTS", lang: "fra", channels: 6, lossless: false },
    ];
    render(<FactsTable records={r} />);
    const row = screen.getByRole("rowheader", { name: "A.mkv" }).closest("tr")!;
    expect(row).toHaveTextContent("5 audio tracks");
    expect(row).toHaveTextContent("DTS-HD MA 7.1, language not labelled, listed as lossless in the file header (not verified) (3 tracks)");
    expect(row).toHaveTextContent("DTS 6 channels, French");
    expect(row.textContent).not.toMatch(/TrueHD, DTS, DTS/);
    expect(row.textContent).not.toMatch(/, lossless/);
  });
});

describe("A01 and N01: a picture tie and a preference are labelled apart from the ranking share", () => {
  const tied = (): Json => {
    const result = full();
    const overall = obj(result.overall);
    const [a, b] = list(overall.quality);
    Object.assign(a, { quality_score: 57.5, rank: 1, order_basis: "rule", picture_ties: 1, same_picture_as: ["B.mkv"], preference_wins: 1, preference_losses: 0, preference_share: 100,
      preferences: [{ other: "B.mkv", preferred: true, rule: "CONTAINER: MKV > MP4", stage: "tie_break", picture: "same" }] });
    Object.assign(b, { quality_score: 57.5, rank: 2, order_basis: "rule", picture_ties: 1, same_picture_as: ["A.mkv"], preference_wins: 0, preference_losses: 1, preference_share: 0,
      preferences: [{ other: "A.mkv", preferred: false, rule: "CONTAINER: MKV > MP4", stage: "tie_break", picture: "same" }] });
    overall.same_picture_groups = [["A.mkv", "B.mkv"], ["C.mkv"]];
    overall.share_scale = { even: 50, relative_to_this_set: true, quality_score: "SCALE SENTENCE: a share of this set, not a picture grade.",
      preference_share: "PREF SENTENCE: 0 to 100 over the picture-tied pairs only." };
    return result;
  };
  const how = () => screen.getByText("How this answer was made").closest("details")!;

  it("no longer says Raw picture scores; names ranking shares and gives the engine's scale", () => {
    show(tied());
    expect(how()).not.toHaveTextContent("Raw picture scores");
    expect(how()).toHaveTextContent("Ranking shares");
    expect(how()).toHaveTextContent("SCALE SENTENCE");
    expect(within(how()).getByText("Ranking share")).toBeInTheDocument();
  });
  it("says the pictures measure the same, names the preference and its rule, and shows the preference scale", () => {
    show(tied());
    expect(how()).toHaveTextContent("A.mkv and B.mkv measure the same picture. A.mkv is listed first because MKV is preferred over MP4. This is a preference, not a measured difference.");
    expect(how()).toHaveTextContent("PREF SENTENCE");
  });
  it("the answer card gives the engine's rule and explains what the confidence word means", () => {
    show(tied());
    const card = screen.getByRole("region", { name: "Best overall" });
    expect(card).toHaveTextContent("Confidence: same picture (the measurements found no picture difference");
    expect(card).toHaveTextContent("MKV is preferred over MP4");
  });
  it("a format rule is explained apart from the measured pictures (E4 rule_wins), and old rows without it still render", () => {
    const result = tied();
    const overall = obj(result.overall);
    Object.assign(list(overall.quality)[0], { rule_wins: [{ other: "C.mkv", rule: "DYNAMIC_RANGE: DOLBY_VISION > SDR", picture_lean: "same" }], rule_losses: [] });
    Object.assign(list(overall.quality)[2], { rule_losses: [{ other: "A.mkv", rule: "DYNAMIC_RANGE: DOLBY_VISION > SDR", picture_lean: "same" }] });
    show(result);
    // DF C1: the same words as the engine's own rule sentence (rule_notes) and the answer card
    expect(how()).toHaveTextContent("A.mkv ranks above C.mkv by the Dolby Vision over SDR rule; the pictures measure the same.");
    expect(how()).toHaveTextContent("the pictures measure the same");
  });
  it("an old result with none of the new fields shows the default scale and no preference lines", () => {
    const old = full();
    // The regenerated engine fixture carries the new rank fields; an old saved result has none of them.
    for (const key of ["overall", "device"]) {
      const doc = old[key] as Json | null;
      if (!doc) continue;
      delete doc.share_scale;
      for (const row of list(doc.quality)) {
        for (const f of ["picture_ties", "same_picture_as", "preference_wins", "preference_losses", "preference_share", "preferences", "rule_wins", "rule_losses"]) delete row[f];
      }
    }
    show(old);
    expect(how()).toHaveTextContent("It is not a picture grade and cannot be compared with another run.");
    expect(how()).not.toHaveTextContent("measure the same picture");
    expect(how().textContent).not.toMatch(/NaN|undefined/);
  });
});
