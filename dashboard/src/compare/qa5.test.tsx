import { act } from "react";
import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { API } from "../suite/config";
import { installFetch, jsonResponse, unexpectedFetch } from "../suite/testing/fetchMock";
import { playerLimits } from "../suite/verdict";
import { languageName } from "../ui";
import { BestOfBoth } from "./BestOfBoth";
import { shortNames } from "./names";
import { realLossless, shortAnswer, soundEdge } from "./shortVerdict";
import type { PlayRow, ShortDevice, ShortInput, ShortPick } from "./shortVerdict";
import { localFullBoth } from "./testing/fixtures";
import { asRunDetail, asRunRequest, defaultForm, formProblem } from "./types";
import type { PairAreas, RankAnswer } from "./types";

// QA round 5: the owner's approved list for the next version.
const GB = 1e9;
const track = (over: object = {}) => ({ codec: "eac3", channels: 6, lang: "eng", lossless: false, bitrate_kbps: 768, ...over });
const rec = (id: string, over: object = {}) => ({
  id, source: { path: `${id}.mkv`, probe_coverage: "full" }, video: { width: 3840, height: 2160, codec: "hevc", color_transfer: "smpte2084" },
  hdr: { formats: ["hdr10"], dolby_vision: { status: "no_dv" } }, audio: [track()], subtitles: [{ lang: "eng", format: "subrip" }], ...over,
});
const row = (codes: string[] = [], score = 90, verdict = "PLAYS_WELL"): PlayRow => ({ verdict, score, hdr: "HDR10", issues: codes.map((code) => ({ code, severity: "info", confidence: "reviewed", message: code })) }) as unknown as PlayRow;
const pick: ShortPick = { state: "winner", ids: ["a"], places: new Map([["a", { text: "1st", n: 1 }], ["b", { text: "2nd", n: 2 }]]) };
const pair = (over: Partial<PairAreas> = {}): PairAreas => ({ ids: ["a", "b"], lead: 0, clear: false, weak: false, areas: [], ...over });
function answer(over: { records?: Record<string, unknown>; rows?: Record<string, PlayRow>; scores?: [number, number]; same?: boolean } & Partial<ShortInput> = {}) {
  const { records = {}, rows = {}, scores = [60, 40], same = false, ...rest } = over;
  const all: Record<string, unknown> = { a: rec("a"), b: rec("b"), ...records };
  const tv: ShortDevice = { word: "TV", chosen: true, pick, rows: new Map([["a", rows.a ?? row()], ["b", rows.b ?? row()]]) };
  const doc = { schema: "videosuite-rank/1", quality: [{ id: "a", label: "a.mkv", rank: 1, games: 1, quality_score: scores[0] }, { id: "b", label: "b.mkv", rank: same ? 1 : 2, games: 1, quality_score: scores[1] }],
    same_picture_groups: same ? [["a.mkv", "b.mkv"]] : [["a.mkv"], ["b.mkv"]], devices: {}, not_compared: [], missing_pairs: [] } as unknown as RankAnswer;
  return shortAnswer({
    quick: false, forDevice: true, magnets: false, recordOf: (id) => all[id], pick, reason: "Because.", confidence: null, language: "English",
    versions: [{ id: "a", name: "Alpha", size: 10 * GB, readable: true, reason: null }, { id: "b", name: "Beta", size: 5 * GB, readable: true, reason: null }],
    devices: [tv], players: [], doc, areas: [], sizes: [], ...rest,
  });
}
const rowOf = (m: ReturnType<typeof answer>, name: string) => [...m.same, ...m.rows].find((r) => r.name === name);

describe("different lengths of one film", () => {
  const shorter = [{ id: "b", than: "a", seconds: 1980 }];
  it("says how much is missing, keeps both and never says Delete or Same picture", () => {
    const m = answer({ shorter, scores: [95, 5] });
    expect(rowOf(m, "Beta")).toMatchObject({ badge: "Other version" });
    expect(rowOf(m, "Beta")?.why).toContain("It runs 33 minutes shorter than Alpha: another version of the film, or a part is missing.");
    expect(m.headline).toBe("Keep Alpha. Beta is another version of the film: keep both if you want both.");
    expect(JSON.stringify(answer({ shorter, same: true, scores: [50, 50] }))).not.toMatch(/Delete|Same picture/);
  });
  it("also says it in Quick", () => {
    expect(rowOf(answer({ shorter, quick: true, doc: null }), "Beta")?.why).toContain("33 minutes shorter");
  });
  it("says it when no file is kept", () => {
    expect(answer({ shorter, pick: { ...pick, state: "tie", ids: ["a", "b"] } }).remarks[0]).toContain("Beta is 33 minutes shorter than Alpha");
  });
  it("says it once for a version that is shorter than all the others", () => {
    const files = ["a", "b", "c"].map((id) => ({ id, name: id.toUpperCase(), size: GB, readable: true, reason: null }));
    const m = answer({ versions: files, records: { c: rec("c") }, shorter: [...shorter, { id: "b", than: "c", seconds: 1985 }], pick: { ...pick, state: "tie", ids: ["a", "b", "c"] } });
    expect(m.remarks).toEqual(["B is 33 minutes shorter than all the others: another version of the film, or a part is missing."]);
  });
});

describe("sound", () => {
  it("never deletes the only copy with sound, in any language", () => {
    for (const lang of ["fra", "und", null]) {
      const m = answer({ records: { a: rec("a", { audio: [] }), b: rec("b", { audio: [track({ lang })] }) }, scores: [95, 5] });
      expect(rowOf(m, "Beta")?.badge).not.toBe("Delete");
      expect(rowOf(m, "Beta")?.why).toContain("It has sound, and Alpha has none.");
      expect(m.remarks).toContain("Alpha has no sound track.");
      const sound = m.pair?.rows.find((r) => r.what === "Sound");
      expect(sound).toMatchObject({ diff: "Only Beta has sound", tone: "warn" });
      expect(sound?.cells[0]).toBe("No sound");
    }
  });
  it("gives no praise for lossless stereo made from a lossy track", () => {
    expect(realLossless({ audio: [track({ codec: "flac", channels: 2, lossless: true }), track()] })).toBe(false);
    expect(realLossless({ audio: [track({ codec: "truehd", channels: 8, lossless: true }), track()] })).toBe(true);
    expect(realLossless({ audio: [track({ codec: "flac", channels: 1, lossless: true })] })).toBe(true);
    const copy = rec("a", { audio: [track({ codec: "flac", channels: 2, lossless: true }), track()] });
    expect(soundEdge(copy, rec("b"))).toBeNull();
    expect(JSON.stringify(answer({ records: { a: copy } }))).not.toContain("lossless");
  });
  it("calls the same English track the same, whatever other languages are there", () => {
    const m = answer({ records: { b: rec("b", { audio: [track(), track({ codec: "aac", channels: 2, lang: "ita" })] }) } });
    expect(m.pair?.rows.find((r) => r.what === "Sound")).toMatchObject({ diff: "Same English sound", tone: "same" });
  });
  it("an unlabelled track is not confirmed, never missing", () => {
    const limits = playerLimits({ issues: [{ code: "no_matching_audio_language", severity: "warn", message: "x", confidence: "reviewed" }], effectiveAudio: null, effectiveHdr: null,
      record: rec("a", { audio: [track({ lang: "und" })] }), language: "English" } as unknown as Parameters<typeof playerLimits>[0]);
    expect(limits.join(" ")).not.toContain("No English");
  });
});

describe("the better sound of the other file", () => {
  const bestOfBoth = { picture: "a", sound: "b", shorter: null, seconds: null };
  const three = { versions: ["a", "b", "c"].map((id) => ({ id, name: id.toUpperCase(), size: GB, readable: true, reason: null })), records: { c: rec("c") } };
  it("is named in the table and that file is never a plain Delete", () => {
    expect(answer({ ...three, bestOfBoth }).best.find((b) => b.what === "Sound")).toEqual({ what: "Sound", file: "B", why: "Clearly better English sound than A" });
    expect(rowOf(answer({ bestOfBoth, scores: [95, 5] }), "Beta")).toMatchObject({ badge: "Backup" });
    expect(rowOf(answer({ bestOfBoth, scores: [95, 5] }), "Beta")?.why).toContain("It has the better English sound.");
  });
});

describe("true reasons", () => {
  it("does not say Plays best when nothing plays worse", () => {
    const kept = rowOf(answer({ same: true, scores: [50, 50], versions: [{ id: "a", name: "Alpha", size: 5 * GB, readable: true, reason: null }, { id: "b", name: "Beta", size: 10 * GB, readable: true, reason: null }] }), "Alpha");
    expect(kept?.why).not.toContain("Plays best");
    expect(kept?.why).toContain("the smaller file");
  });
  it("names a brighter picture, HDR without extra brightness and an area without a measurement", () => {
    const m = answer({ areas: [pair({ areas: [{ key: "detail_preservation", values: [30, 20], better: 0 }, { key: "color_stability", values: [50, 50], better: null }], brightness: [40, 30], hdr: ["fake", "genuine"], not_measured: ["perceptual_quality"] })] });
    expect(m.remarks.join(" ")).toContain("Alpha is about 33% brighter.");
    expect(m.remarks).toContain("The HDR of Alpha adds no extra brightness.");
    expect(m.remarks.join(" ")).toContain("Not measured:");
    expect(m.bars[0].areas.find((x) => x.label === "Colour strength")?.word).toBe("No clear difference");
    expect(JSON.stringify(m)).not.toMatch(/fake|[\u2013\u2014]/i);
  });
  it("says nothing about brightness when both are alike", () => {
    expect(answer({ areas: [pair({ areas: [{ key: "detail_preservation", values: [30, 20], better: 0 }], brightness: [31, 30] })] }).remarks).toEqual([]);
  });
});

describe("subtitles", () => {
  const pgs = { subtitles: [{ lang: "eng", format: "hdmv_pgs_subtitle" }] };
  it("names the subtitle file that is already next to the film", () => {
    const m = answer({ records: { a: rec("a", pgs) }, rows: { a: row(["no_usable_subtitles"]) }, subtitleFiles: [{ id: "a", names: ["a.srt"] }] });
    expect(m.subtitles).toContain("already next to it: a.srt");
    expect(m.subtitles).not.toContain("You would need");
  });
  it("does not promise untested subtitles", () => {
    const m = answer({ records: { a: rec("a", pgs) }, rows: { a: row(["no_usable_subtitles"]), b: row(["subtitles_unverified"]) } });
    expect(m.subtitles).toContain("You would need a separate subtitle file.");
    expect(m.subtitles).not.toContain("do show");
  });
});

describe("names, language and loading", () => {
  it("names a release after its site, not after its size", () => {
    const names = shortNames(["www.1TamilMV.fi - Movie (2025) Kan TRUE WEB-DL 1080p DD+5.1 768Kbps AAC 10GB ESub.mkv", "Movie.2025.1080p.WEB-DL.DDP5.1.H264-GRP.mkv"]);
    expect(names[0]).toContain("1TamilMV");
    expect(names[0]).not.toContain("10GB");
  });
  it("explains the automatic language and an unlabelled track", () => {
    expect(languageName("auto")).toBe("English, else Hindi");
    expect(languageName("und")).toBe("Language not labelled");
    expect(defaultForm("files", null).lang).toBe("auto");
  });
  it("accepts the automatic language and the new result facts, and refuses broken ones", () => {
    const run = structuredClone(localFullBoth()) as unknown as { run: { request: object }; result: Record<string, unknown> };
    expect(() => asRunRequest({ ...run.run.request, lang: "auto" }, "request")).not.toThrow();
    const more = { shorter: [{ id: "x", than: "y", seconds: 90 }], subtitle_files: [{ id: "x", names: ["a.srt"] }], best_of_both: { picture: "x", sound: "y", shorter: null, seconds: null } };
    expect(asRunDetail({ ...run, result: { ...run.result, ...more } }).result).toMatchObject(more);
    for (const bad of [{ shorter: [{ id: "x" }] }, { subtitle_files: [{ id: "x", names: [1] }] }, { best_of_both: { picture: "x" } }]) {
      expect(() => asRunDetail({ ...run, result: { ...run.result, ...bad } })).toThrow();
    }
  });
  it("says the devices are loading, not missing", () => {
    expect(formProblem({ ...defaultForm("files", null), pathsText: "D:\\a.mkv\nD:\\b.mkv" }, null)).toBe("Loading your devices. This takes a few seconds.");
  });
});

describe("Make best of both", () => {
  const URL_ = `${API}/comparison/runs/r1/best-of-both`;
  const plan = { picture: "a", sound: "b", name: "Movie (Best of both).mkv", bytes: 3.2 * GB, need_bytes: 3.4 * GB, free_bytes: 145 * GB, enough_space: true, track: { codec: "eac3", channels: 6 }, subtitles_from: "picture", job_id: null };
  const offer = { picture: "a", sound: "b", shorter: null, seconds: null };
  const show = (over: object = {}) => render(<BestOfBoth runId="r1" offer={{ ...offer, ...over }} language="English" nameOf={(id) => (id === "a" ? "Alpha" : "Beta")} sizeOf={(id) => (id === "a" ? 5.2 : 1.7) * GB} />);
  const advance = async (ms: number) => { await act(async () => { await vi.advanceTimersByTimeAsync(ms); }); };
  let job: object = {};
  let current: object = plan;
  const serve = () => installFetch((url, init) => {
    if (url === URL_) return jsonResponse(200, init?.method === "POST" ? { job_id: "j1" } : current);
    if (url === `${URL_}/show`) return jsonResponse(200, { ok: true });
    if (url === `${API}/job/j1`) return jsonResponse(200, { progress: "", current: "", total: 1, results: null, error: null, error_kind: null, events: [], kind: "best_of_both", ...job });
    return unexpectedFetch(url);
  });
  beforeEach(() => { vi.useFakeTimers(); vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true); current = plan; job = { status: "running", step: "copying", percent: 64, shift: 0.2 }; });
  afterEach(() => { vi.useRealTimers(); vi.restoreAllMocks(); });
  const press = async () => { show(); await advance(0); fireEvent.click(screen.getByRole("button", { name: "Make best of both file" })); await advance(20); await advance(20); };

  it("offers the file with its size, and shows the steps while it works", async () => {
    serve(); show(); await advance(0);
    expect(screen.getByText("From Beta: English, Dolby Digital Plus 5.1")).toBeInTheDocument();
    expect(screen.getByText("New file: about 3.2 GB. Free on this drive: 145.0 GB.", { exact: false })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Make best of both file" })); await advance(20); await advance(20);
    expect(screen.getByText(/It started 0\.2 seconds late, so the app corrects that\./)).toBeInTheDocument();
    expect(screen.getByText("64% copied. If you cancel, the unfinished file is removed.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Cancel" })).toBeEnabled();
  });
  it("says when it is ready and never offers to delete the originals", async () => {
    job = { status: "done", results: { name: plan.name, bytes: plan.bytes, shift: 0.2 } };
    serve(); await press();
    expect(screen.getByText("Your best of both file is ready")).toBeInTheDocument();
    expect(screen.getByText(/two originals \(6\.9 GB\)\. The app does not delete them\./)).toBeInTheDocument();
    expect(screen.getAllByRole("button").map((b) => b.textContent)).toEqual(["Show in folder"]);
  });
  it.each([["not_possible", "These two cannot be combined"], ["check_failed", "The new file did not pass the final check"]])("%s: only the reason, no button", async (error_kind, title) => {
    job = { status: "error", error: "The reason.", error_kind };
    serve(); await press();
    expect(screen.getByText(title)).toBeInTheDocument();
    expect(screen.getByText("The reason.")).toBeInTheDocument();
    expect(screen.queryByRole("button")).toBeNull();
  });
  it("different versions of the film: says so without asking the app", () => {
    const fetch = serve(); show({ shorter: "b", seconds: 1980 });
    expect(screen.getByText(/different versions of the film: Beta is 33 minutes shorter/)).toBeInTheDocument();
    expect(screen.queryByRole("button")).toBeNull();
    expect(fetch).not.toHaveBeenCalled();
  });
  it("not enough space: the button waits until there is", async () => {
    current = { ...plan, enough_space: false, free_bytes: 1 * GB };
    serve(); show(); await advance(0);
    expect(screen.getByRole("button", { name: "Make best of both file" })).toBeDisabled();
    expect(screen.getByText(/There is not enough free space on this drive/)).toBeInTheDocument();
    current = plan;
    fireEvent.click(screen.getByRole("button", { name: "Check space again" })); await advance(0);
    expect(screen.getByRole("button", { name: "Make best of both file" })).toBeEnabled();
  });
});
