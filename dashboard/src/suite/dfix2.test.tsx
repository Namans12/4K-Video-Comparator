// QA round 3, task DFIX2: the Dashboard words a rule-decided pair the way the engine (f0cbfed0) does, reads the new
// report names, and keeps warnings that no longer apply apart under a playback veto.
// Expected sentences were produced by the engine's own videosuite.ranking.rule_sentence (see DFIX2-report.md).
import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { RankResult } from "./RankResult";
import { ScoreResults } from "./ScoreResults";
import { devicesDoc, rankDoc, scoreRecord, withPlayback } from "./testing/fixtures";
import { NOT_RELEVANT_TEXT, pictureLeanText, reportTitle, ruleLeanClause, splitBlocked } from "./verdict";
import type { Issue } from "./types";

const RULE = "DYNAMIC_RANGE: DOLBY_VISION > SDR";
const HEAD = (w: string, l: string) => `${w} ranks above ${l} `;

/** [winner, loser, lean, score_gap, picture_checks, picture_scores, the engine's sentence] */
const ENGINE: [string, string, string | null, number | null, { winner: number; loser: number; even: number } | null, { winner: number; loser: number } | null, string][] = [
  ["BYNDR.mkv", "ETHEL.mkv", "ETHEL.mkv", 0.4414, { winner: 0, loser: 2, even: 6 }, { winner: 56.8132, loser: 56.3718 },
    "BYNDR.mkv ranks above ETHEL.mkv by the Dolby Vision over SDR rule, although the measured pictures leaned to ETHEL.mkv by picture checks won: ETHEL.mkv won 2 picture checks, BYNDR.mkv won none, 6 were even; the overall picture scores are within 1 point of each other and slightly favour BYNDR.mkv (56.81 for BYNDR.mkv, 56.37 for ETHEL.mkv)"],
  ["BTM.mp4", "ETHEL.mkv", "ETHEL.mkv", 0.6572, { winner: 0, loser: 2, even: 6 }, { winner: 56.8533, loser: 56.1961 },
    "BTM.mp4 ranks above ETHEL.mkv by the Dolby Vision over SDR rule, although the measured pictures leaned to ETHEL.mkv by picture checks won: ETHEL.mkv won 2 picture checks, BTM.mp4 won none, 6 were even; the overall picture scores are within 1 point of each other and slightly favour BTM.mp4 (56.85 for BTM.mp4, 56.20 for ETHEL.mkv)"],
  ["A", "B", "A", 2.5, { winner: 3, loser: 1, even: 4 }, { winner: 50.0, loser: 52.5 },
    "A ranks above B by the Dolby Vision over SDR rule; the measured pictures leaned to A too by picture checks won: A won 3 picture checks, B won 1, 4 were even; the overall picture scores favour B (52.50 for B, 50.00 for A)"],
  ["A", "B", "A", 0.3, { winner: 1, loser: 0, even: 7 }, { winner: 50.3, loser: 50.0 },
    "A ranks above B by the Dolby Vision over SDR rule; the measured pictures leaned to A too by picture checks won: A won 1 picture check, B won none, 7 were even; the overall picture scores are within 1 point of each other"],
  ["A", "B", "B", 3.0, { winner: 0, loser: 1, even: 1 }, { winner: 55.0, loser: 52.0 },
    "A ranks above B by the Dolby Vision over SDR rule, although the measured pictures leaned to B by picture checks won: B won 1 picture check, A won none, 1 was even; the overall picture scores favour A (55.00 for A, 52.00 for B)"],
  ["A", "B", "B", 2.0, { winner: 0, loser: 2, even: 6 }, { winner: 52.0, loser: 54.0 },
    "A ranks above B by the Dolby Vision over SDR rule, although the measured pictures leaned to B by picture checks won: B won 2 picture checks, A won none, 6 were even"],
  // older results: no counts, no scores
  ["A", "B", "B", 0.4, null, null,
    "A ranks above B by the Dolby Vision over SDR rule, although the measured pictures leaned to B (the picture check counts were not recorded); the overall picture scores are within 1 point of each other"],
  ["A", "B", "B", null, null, null,
    "A ranks above B by the Dolby Vision over SDR rule, although the measured pictures leaned to B (the picture check counts were not recorded)"],
  // word leans keep the old closeness clause (engine M2)
  ["A", "B", "even", 0.4, null, null,
    "A ranks above B by the Dolby Vision over SDR rule; the measured pictures showed no overall lead; the picture scores are within 1 point of each other"],
  ["A", "B", null, 0.4, null, null,
    "A ranks above B by the Dolby Vision over SDR rule; the measured picture result was not recorded; the picture scores are within 1 point of each other"],
];

describe("NEW-1: a rule-decided pair is worded as the engine words it", () => {
  it.each(ENGINE)("%s over %s (lean %s)", (w, l, lean, gap, checks, scores, sentence) => {
    expect(HEAD(w, l) + ruleLeanClause(RULE, lean, w, gap, { loser: l, checks, scores })).toBe(sentence);
  });
  it("never says the pictures 'favoured' a file, and names the basis when a file leads", () => {
    for (const [w, l, lean, gap, checks, scores] of ENGINE) {
      const text = pictureLeanText(lean, w, gap, { loser: l, checks, scores });
      expect(text).not.toMatch(/favoured/);
      if (lean === w || lean === l) expect(text).toMatch(/by picture checks won|picture check counts were not recorded/);
    }
  });
  it("a missing or broken count or score is never read as 0", () => {
    const broken = pictureLeanText("B", "A", 0.4, { loser: "B", checks: { winner: null, loser: 2, even: 6 } as never, scores: { winner: null, loser: 50 } as never });
    expect(broken).toBe("although the measured pictures leaned to B (the picture check counts were not recorded); the overall picture scores are within 1 point of each other");
  });
  it("the Suite rank rows build the same sentence from the new fields when the engine sent no note", () => {
    const doc = rankDoc();
    const [a, b] = doc.quality;
    a.rule_wins = [{ other: b.label, rule: RULE, picture_lean: b.label, score_gap: 0.4414, picture_checks: { winner: 0, loser: 2, even: 6 }, picture_scores: { winner: 56.8132, loser: 56.3718 } }];
    render(<RankResult doc={doc} devices={null} />);
    const line = screen.getByText(new RegExp(`^${a.label} ranks above ${b.label} by the Dolby Vision over SDR rule`));
    expect(line).toHaveTextContent(`${a.label} ranks above ${b.label} by the Dolby Vision over SDR rule, although the measured pictures leaned to ${b.label} by picture checks won: ${b.label} won 2 picture checks, ${a.label} won none, 6 were even; the overall picture scores are within 1 point of each other and slightly favour ${a.label} (56.81 for ${a.label}, 56.37 for ${b.label}).`);
    expect(line).not.toHaveTextContent(/favoured/);
  });
});

describe("NEW-5: report titles from the new report names, old names still read", () => {
  const NAMES = [
    "Spider-Man.Brand.New.Day.2026.2160p.iT.WEB-DL.DDP5.1.Atmos.DV.HDR.H.265-BYNDR.mkv",
    "Spider-Man.Brand.New.Day.2026.2160p.iT.WEB-DL.DV.HDR10+[Ben The Men].mp4",
    "Spider-Man.Brand.New.Day.2026.2160p.WEB.h265-ETHEL.mkv",
  ];
  it.each([
    ["Spider-Man.Brand~H.265-BYNDR_vs_Spider-Man.Brand~[Ben The Men]_accurate_6c8c1c5209.json", 0, 1],
    ["Spider-Man.Brand~H.265-BYNDR_vs_Spider-Man~WEB.h265-ETHEL_accurate_0034199749.html", 0, 2],
    ["Spider-Man.Brand~[Ben The Men]_vs_Spider-Man~WEB.h265-ETHEL_fast_6e7b02fc45.txt", 1, 2],
  ])("%s names the two real versions", (file, i, j) => {
    const title = reportTitle(file, NAMES);
    const [x, y] = title.split(" vs ");
    expect(x).toContain(["BYNDR", "Ben The Men", "ETHEL"][i]);
    expect(y).toContain(["BYNDR", "Ben The Men", "ETHEL"][j]);
    expect(title).not.toContain("~");
  });
  it("a start~middle~end name picks the version with that middle", () => {
    const names = ["Spider-Man.Brand.New.Day.2026.1080p.WEB.h264-ETHEL.mkv", "Spider-Man.Brand.New.Day.2026.720p.WEB.h264-ETHEL.mkv"];
    const title = reportTitle("Spider~1080p~WEB.h264-ETHEL_vs_Spider~720p~WEB.h264-ETHEL_accurate_ab12cd34ef.json", names);
    const [x, y] = title.split(" vs ");
    expect(x).toContain("1080p");
    expect(y).toContain("720p");
    expect(title).not.toContain("~");
    expect(title).not.toContain(" ... ");
  });
  it("an unknown version never shows the raw ~", () => {
    expect(reportTitle("Spider-Man.Brand~H.265-BYNDR_vs_Spider-Man~WEB.h265-ETHEL_accurate_0034199749.json", [])).toBe("Spider-Man.Brand ... H.265-BYNDR vs Spider-Man ... WEB.h265-ETHEL");
  });
  it("old names keep working", () => {
    expect(reportTitle("BYNDR_vs_Ben_The_Men_accurate_f5fe396524.html", ["BYNDR.mkv", "Ben The Men.mp4"])).toBe("BYNDR.mkv vs Ben The Men.mp4");
    expect(reportTitle("A_vs_B_accurate_f5fe396524.json", [])).toBe("A vs B");
  });
});

describe("LIVE-A1: under a veto, the other notes are labelled as not relevant", () => {
  const FAT: Issue = { code: "fat32_limit", severity: "veto", message: "the file is over 4 GB and the USB drive is FAT32", confidence: "official" };
  const SUBS: Issue = { code: "many_subtitle_tracks", severity: "warn", message: "the file has 38 subtitle tracks", confidence: "forum" };
  it("splits a blocked row; a playable row keeps every note", () => {
    expect(splitBlocked([SUBS, FAT], "WONT_PLAY")).toEqual({ shown: [FAT], aside: [SUBS] });
    expect(splitBlocked([SUBS], "WONT_PLAY")).toEqual({ shown: [SUBS], aside: [] });
    expect(splitBlocked([SUBS, FAT], "PLAYS_WELL")).toEqual({ shown: [SUBS, FAT], aside: [] });
  });
  it("Suite device card: the subtitle warning sits under the 'not relevant' label", () => {
    const rec = withPlayback(scoreRecord(), "sony_bravia_8_ii/builtin_usb", { verdict: "WONT_PLAY", evidence: "official", issues: [SUBS, FAT] });
    render(<ScoreResults records={[rec]} devices={devicesDoc()} />);
    const row = screen.getByRole("article", { name: devicesDoc().devices.find(d => d.id === "sony_bravia_8_ii")!.label }).querySelector(".suite-player") as HTMLElement;
    const lists = row.querySelectorAll("ul.suite-issues");
    expect(lists[0]).toHaveTextContent("[veto/official] the file is over 4 GB and the USB drive is FAT32");
    expect(lists[0]).not.toHaveTextContent("38 subtitle tracks");
    const aside = within(row).getByText(NOT_RELEVANT_TEXT);
    expect(aside.nextElementSibling).toHaveTextContent("[warn/forum] the file has 38 subtitle tracks");
  });
});
