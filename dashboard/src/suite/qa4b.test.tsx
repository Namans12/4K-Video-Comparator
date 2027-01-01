import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { PairNotes } from "./PairNotes";
import { RankResult } from "./RankResult";
import { ScoreResults } from "./ScoreResults";
import { fileTitle, relabel, titlesByName } from "../ui";
import { devicesDoc, rankDoc, scoreDoc } from "./testing/fixtures";
import type { PairNote, RankDocument } from "./types";

const KEY = "sony_bravia_8_ii/builtin_usb";
/** The Suite ranking cut to two files on one player. `now` adds the engine's own no-clear-pick fields; without it the document is an older one. */
function two(now: boolean, playback = false): RankDocument {
  const doc = rankDoc();
  const [a, b] = doc.quality;
  doc.quality = [a, b];
  const device = doc.devices[KEY];
  doc.devices = { [KEY]: device };
  doc.same_picture_groups = [];
  const rows = [a, b].map((q) => ({ ...device.ranking[0], ...device.ranking.find((r) => r.id === q.id), id: q.id, label: q.label }));
  [a, b].forEach((q, i) => {
    const place = now ? 1 : i + 1;
    Object.assign(q, { quality_score: 50, rank: place, margin: 0, even_with: [[a, b][1 - i].label], preferences: [], preference_wins: 0, preference_losses: 0, same_picture_as: [] });
    Object.assign(rows[i], { quality_score: 50, quality_rank: place, even_with: q.even_with, preferences: [], preference_wins: 0, preference_losses: 0, same_picture_as: [], why: null,
      device_rank: now && !playback ? 1 : i + 1, ranking_score: 70 - (playback ? i : 0), playback_score: 90 - (playback ? 2 * i : 0), verdict: "PLAYS_WELL", tier: 0 });
    if (now) {
      Object.assign(q, { shared_rank: true, order_basis: "no clear pick: listed smaller first" });
      Object.assign(rows[i], { shared_rank: !playback, order_basis: playback ? "playback on this device" : "no clear pick: listed smaller first" });
    }
  });
  const pick = { reason: "uncertain", ids: [a.id, b.id], labels: [a.label, b.label] };
  if (now) doc.no_clear_pick = pick;
  Object.assign(device, { ranking: rows, will_not_play: [], not_compared: [], format_credit_removed: [], crossing_note: null, ...(now ? { no_clear_pick: playback ? null : pick } : {}) });
  return doc;
}
const places = (table: HTMLElement) => within(table).getAllByRole("row").slice(1).map((r) => r.children[0].textContent);

describe("QA4 P7: no clear winner in Suite", () => {
  it("shows the shared place, the reason and why one is listed first, for the files and for the player", () => {
    const { container } = render(<RankResult doc={two(true)} devices={devicesDoc()} />);
    for (const table of screen.getAllByRole("table")) expect(places(table)).toEqual(["1 (shared)", "1 (shared)"]);
    expect(screen.getAllByText(/^No clear winner:/)).toHaveLength(2);
    expect(container).toHaveTextContent("The pictures could not be compared well enough to say which looks better.");
    // The Suite ranking does not know the sizes, so it does not call one file smaller.
    expect(container).toHaveTextContent("The order they are listed in does not say that one is better.");
    expect(container).not.toHaveTextContent("smaller file");
    expect(container).toHaveTextContent("Playback on this player does not separate them either.");
    expect(container).not.toHaveTextContent(/\bKeep\b|\bBest\b/);
  });
  it("a player where playback separates them has a first place and says playback decided", () => {
    render(<RankResult doc={two(true, true)} devices={devicesDoc()} />);
    const [overall, device] = screen.getAllByRole("table");
    expect(places(overall)).toEqual(["1 (shared)", "1 (shared)"]);
    expect(places(device)).toEqual(["1", "2"]);
    expect(screen.getByText(/The pictures did not decide here/)).toHaveTextContent("Playback on this player put clip_a_crf18.mkv above clip_c_crf26.mp4.");
  });
  it("playback that turned the picture order round is named without saying the pictures did not decide", () => {
    const doc = two(true, true);
    doc.quality.forEach((q, i) => Object.assign(q, { rank: 2 - i, shared_rank: false, order_basis: "measured" }));
    doc.no_clear_pick = null;
    doc.devices[KEY].ranking.forEach((r, i) => { r.quality_rank = 2 - i; });
    render(<RankResult doc={doc} devices={devicesDoc()} />);
    expect(screen.getByText(/Playback on this player put clip_a_crf18.mkv above/)).toBeInTheDocument();
    expect(screen.queryByText(/The pictures did not decide/)).toBeNull();
  });
  it("an older result whose own numbers show the tie is read as no clear winner too", () => {
    const { container } = render(<RankResult doc={two(false)} devices={devicesDoc()} />);
    for (const table of screen.getAllByRole("table")) expect(places(table)).toEqual(["1 (shared)", "1 (shared)"]);
    expect(container).toHaveTextContent("this older result does not say which");
  });
  it("an older result with a same picture or a preference keeps its first place", () => {
    const same = two(false);
    same.quality.forEach((q, i) => { q.same_picture_as = [same.quality[1 - i].label]; });
    same.devices = {};
    const first = render(<RankResult doc={same} devices={devicesDoc()} />);
    expect(places(screen.getByRole("table"))).toEqual(["1", "2"]);
    first.unmount();
    const preferred = two(false);
    preferred.devices = {};
    Object.assign(preferred.quality[0], { preference_wins: 1 });
    render(<RankResult doc={preferred} devices={devicesDoc()} />);
    expect(places(screen.getByRole("table"))).toEqual(["1", "2"]);
  });
});

describe("QA4 R1: files with the same name in Suite", () => {
  it("uses the folder from names in the tables and the sentences, never a path", () => {
    const doc = two(true);
    const [a, b] = doc.quality;
    doc.names = { [a.id]: "Movie.mkv (in Blu-ray)", [b.id]: "movie.mkv (in Web)" };
    const old = [a.label, b.label], now = ["Movie.mkv", "movie.mkv"];
    const text = JSON.stringify(doc).replaceAll(`"${old[0]}"`, `"${now[0]}"`).replaceAll(`"${old[1]}"`, `"${now[1]}"`);
    const { container } = render(<RankResult doc={JSON.parse(text) as RankDocument} devices={devicesDoc()} />);
    for (const table of screen.getAllByRole("table")) {
      expect(within(table).getByRole("cell", { name: "Movie.mkv (in Blu-ray)" })).toBeInTheDocument();
      expect(within(table).getByRole("cell", { name: "movie.mkv (in Web)" })).toBeInTheDocument();
    }
    expect(container).toHaveTextContent("No clear winner: Movie.mkv (in Blu-ray), movie.mkv (in Web).");
    expect(container.textContent).not.toMatch(/[A-Z]:\\/);
  });
  it("device check headings get the folder too", () => {
    const doc = scoreDoc();
    const records = [doc.records[0], { ...doc.records[0], id: "second" }];
    records[0] = { ...records[0], source: { ...records[0].source, path: "D:\\Films\\One\\Movie.mkv" } };
    records[1] = { ...records[1], source: { ...records[1].source, path: "D:\\Films\\Two\\movie.mkv" } };
    render(<ScoreResults records={records} devices={devicesDoc()} />);
    expect(screen.getByRole("heading", { name: "Movie.mkv (in One)" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "movie.mkv (in Two)" })).toBeInTheDocument();
  });
  it("M4: every twin gets the folders that tell it apart (the same cases as TWINS in tests/test_qa4_dfix4b.py)", () => {
    const four = ["One\\F1", "One\\F2", "Two\\F1", "Two\\F2"].map((d) => `D:\\${d}\\Movie.mkv`);
    expect(four.map((p) => fileTitle(p, four))).toEqual(["Movie.mkv (in One, F1)", "Movie.mkv (in One, F2)", "Movie.mkv (in Two, F1)", "Movie.mkv (in Two, F2)"]);
    const three = ["D:\\One\\F1\\Movie.mkv", "D:\\One\\F2\\Movie.mkv", "D:\\Two\\F1\\movie.mkv"];
    expect(three.map((p) => fileTitle(p, three))).toEqual(["Movie.mkv (in One, F1)", "Movie.mkv (in F2)", "movie.mkv (in Two)"]);
    const odd = ["D:\\A\\B\\Movie.mkv", "D:\\B\\B\\Movie.mkv", "D:\\C\\C\\A\\Movie.mkv"];
    expect(odd.map((p) => fileTitle(p, odd))).toEqual(["Movie.mkv (in A, version 1)", "Movie.mkv (in B)", "Movie.mkv (in A, version 2)"]);
  });
  it("M3: a name inside a longer name is left alone", () => {
    const titles = titlesByName([{ name: "Movie.mkv", title: "Movie.mkv (in One)" }, { name: "movie.mkv", title: "movie.mkv (in Two)" },
      { name: "Best Movie.mkv", title: "Best Movie.mkv" }]);
    expect(relabel("Best Movie.mkv beats Movie.mkv and movie.mkv.", titles)).toBe("Best Movie.mkv beats Movie.mkv (in One) and movie.mkv (in Two).");
    expect(relabel("Old-Movie.mkv, Movie.mkv2 (Movie.mkv)", titles)).toBe("Old-Movie.mkv, Movie.mkv2 (Movie.mkv (in One))");
  });
  it("the title takes the nearest folder that differs, and engine text is renamed only where it is clear", () => {
    const paths = ["D:\\One\\Film\\Movie.mkv", "D:\\Two\\Film\\MOVIE.mkv", "D:\\Two\\Film\\Movie.mp4"];
    expect(paths.map((p) => fileTitle(p, paths))).toEqual(["Movie.mkv (in One)", "MOVIE.mkv (in Two)", "Movie.mp4"]);
    const titles = titlesByName([{ name: "Movie.mkv", title: "Movie.mkv (in One)" }, { name: "MOVIE.mkv", title: "MOVIE.mkv (in Two)" }]);
    expect(relabel("Movie.mkv beats MOVIE.mkv", titles)).toBe("Movie.mkv (in One) beats MOVIE.mkv (in Two)");
    expect(titlesByName([{ name: "M.mkv", title: "M.mkv (in A)" }, { name: "M.mkv", title: "M.mkv (in B)" }]).size).toBe(0);
  });
});

describe("QA4 P3, P4, P8: what the reports add", () => {
  const note: PairNote = {
    names: ["A.mkv", "B.mkv"], ids: null, measured_at: "The detail checks compared both pictures at 1920x800.",
    leans: { why: "the measurements were too mixed to call (Video 1 won 2 axes, Video 2 won 3 axes)", checks: [
      { kind: "axis", label: "Detail", better: 0, values: [7.75, 5.85], percent: 32.6, even: false },
      { kind: "metric", label: "Banding", better: 1, values: [1.001, 1.002], percent: 0.1, even: true },
    ] },
  };
  it("labels the leans as not trusted, with why, names, Even and the size note", () => {
    render(<PairNotes notes={[note]} />);
    const region = screen.getByRole("region", { name: "A.mkv and B.mkv" });
    expect(region).toHaveTextContent("Measured leans, not trusted enough to decide: the measurements were too mixed to call (A.mkv won 2 axes, B.mkv won 3 axes).");
    expect(region).toHaveTextContent("Detail: A.mkv measured better (7.75 against 5.85, 32.6% apart)");
    expect(within(region).getByText("Banding: Even")).toBeInTheDocument();
    expect(region).toHaveTextContent("The detail checks compared both pictures at 1920x800.");
  });
});

describe("QA4 LOW-MATCH-WORDS in the Suite result", () => {
  it("says it once for the pair, and nothing for a normal match", () => {
    const doc = two(false);
    const { unmount } = render(<RankResult doc={doc} devices={devicesDoc()} />);
    expect(document.body.textContent).not.toContain("only partly");
    unmount();
    const [a, b] = doc.quality;
    a.partly_matched = [b.label];
    b.partly_matched = [a.label];
    render(<RankResult doc={doc} devices={devicesDoc()} />);
    expect(screen.getAllByText(`The frames of ${a.label} matched those of ${b.label} only partly, so treat this as a hint.`)).toHaveLength(1);
  });
});
