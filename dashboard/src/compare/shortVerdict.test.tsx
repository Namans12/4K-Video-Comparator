import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { ComparisonResult } from "./ComparisonResult";
import { shortAnswer } from "./shortVerdict";
import type { PlayRow, ShortDevice, ShortInput, ShortPick } from "./shortVerdict";
import { ShortAnswer } from "./ShortAnswer";
import { localFullBoth, localQuickBoth, magnetQuickDevice } from "./testing/fixtures";
import { asRunDetail } from "./types";
import type { PairAreas, RankAnswer, RunResult, SizeCheck } from "./types";

// Shaped like the owner's real runs of round 4: BYNDR (MKV) and Ben The Men (MP4) measured the same picture, ETHEL is SDR.
const GB = 1e9;
const record = (id: string, hdr: string[], langs = ["eng"], extra: object = {}) => ({
  id, source: { path: `${id}.mkv`, probe_coverage: "full" }, video: { width: 3840, height: 2160, codec: "hevc", color_transfer: hdr.length ? "smpte2084" : "bt709" },
  hdr: { formats: hdr, dolby_vision: { status: hdr.length ? "dv" : "no_dv" } },
  audio: langs.map((lang) => ({ codec: "eac3", channels: 6, lang, lossless: false, object_audio: "atmos" })), subtitles: [{ lang: "eng" }], ...extra,
});
const RECORDS: Record<string, unknown> = { by: record("by", ["dolby_vision", "hdr10"]), btm: record("btm", ["dolby_vision", "hdr10"]), et: record("et", []) };
const quality = (id: string, rank: number, score: number, extra: object = {}) => ({ id, label: `${id}.mkv`, rank, games: 2, quality_score: score, ...extra });
const doc = (rows: object[], groups: string[][], extra: object = {}): RankAnswer =>
  ({ schema: "videosuite-rank/1", quality: rows, same_picture_groups: groups, devices: {}, not_compared: [], missing_pairs: [], ...extra }) as unknown as RankAnswer;
const RULE = [{ other: "et.mkv", rule: "DYNAMIC_RANGE: DOLBY_VISION > SDR", picture_checks: { winner: 0, loser: 2, even: 6 } }];
const FILMS = doc([quality("by", 1, 57.5, { rule_wins: RULE }), quality("btm", 2, 57.5, { rule_wins: RULE }), quality("et", 3, 35, { rule_losses: [] })], [["by.mkv", "btm.mkv"], ["et.mkv"]]);

const winner = (...ids: string[]): ShortPick => ({ state: "winner", ids: [ids[0]], places: new Map(ids.map((id, i) => [id, { text: `${i + 1}`, n: i + 1 }])) });
const play = (score: number, hdr: string, codes: string[] = [], verdict = "PLAYS_WELL") => ({ verdict, score, hdr, issues: codes.map((code) => ({ code, severity: "info", confidence: "reviewed", message: code })) });
const TV: ShortDevice = { word: "TV", chosen: true, pick: winner("btm", "by", "et"), rows: new Map([["btm", play(94, "Dolby Vision", ["hdr_uncertain", "no_usable_subtitles"])], ["by", play(84, "Dolby Vision", ["hdr_uncertain"])], ["et", play(82, "SDR")]]) };
const LAPTOP: ShortDevice = { word: "laptop", chosen: false, pick: winner("et", "by", "btm"), rows: new Map([["et", play(82, "SDR")], ["by", play(76, "SDR (tone-mapped)")], ["btm", play(76, "SDR (tone-mapped)")]]) };
const TABLET: ShortDevice = { word: "tablet", chosen: false, pick: winner("by", "btm", "et"), rows: new Map([["by", play(88, "HDR10")], ["btm", play(88, "HDR10")], ["et", play(82, "SDR")]]) };
const VERSIONS = [{ id: "et", name: "ETHEL (MKV)", size: 13.7 * GB }, { id: "by", name: "BYNDR (MKV)", size: 27.2 * GB }, { id: "btm", name: "Ben The Men (MP4)", size: 28.2 * GB }]
  .map((v) => ({ ...v, readable: true, reason: null }));
const input = (over: Partial<ShortInput> = {}): ShortInput => ({
  quick: false, forDevice: true, magnets: false, versions: VERSIONS, recordOf: (id) => RECORDS[id], pick: TV.pick, reason: "Because.", confidence: null, language: "English",
  devices: [TV, LAPTOP, TABLET], players: [{ name: "Kodi", top: ["by"] }], doc: FILMS, areas: [], sizes: [], ...over,
});
const only = (...ids: string[]) => VERSIONS.filter((v) => ids.includes(v.id));
const badges = (m: ReturnType<typeof shortAnswer>) => Object.fromEntries([...m.same, ...m.rows].map((r) => [r.name.split(" ")[0], r.badge]));
const why = (m: ReturnType<typeof shortAnswer>, name: string) => [...m.same, ...m.rows].find((r) => r.name.startsWith(name))?.why;

describe("the short answer, measured files", () => {
  it("three files: keeps the TV's best, deletes the same picture and the SDR file, and says when each is still useful", () => {
    const m = shortAnswer(input());
    expect(m.headline).toBe("Keep Ben The Men. Delete BYNDR and ETHEL.");
    expect(m.lead).toBe("Ben The Men and BYNDR have the same picture. ETHEL has no Dolby Vision or HDR.");
    expect(m.same.map((r) => r.badge)).toEqual(["Keep", "Delete"]);
    expect(why(m, "BYNDR")).toBe("Same picture. Best in Kodi. Its built-in subtitles show on your TV.");
    expect(why(m, "ETHEL")).toBe("SDR, no Dolby Vision or HDR. Keep it only if you watch on your laptop.");
    expect(m.foot[0]).toBe("Deleting BYNDR and ETHEL frees 40.9 GB.");
    expect(m.best.map((b) => [b.what, b.file])).toEqual([["Picture", "BYNDR or Ben The Men"], ["Sound", "No difference"], ["Sony TV", "Ben The Men"], ["Laptop", "ETHEL"], ["Tablet", "BYNDR or Ben The Men"]]);
    expect(m.best[0].why).toBe("Dolby Vision. ETHEL is SDR, though it measured better in 2 of 8 checks");
    expect(JSON.stringify(m)).not.toMatch(/[\u2013\u2014]/);
  });

  it("two files with the same picture: one is Delete, never Backup", () => {
    const m = shortAnswer(input({ versions: only("by", "btm") }));
    expect(m.headline).toBe("Same picture. Keep Ben The Men for your TV.");
    expect(m.lead).toBe("You need only one of these two. Deleting BYNDR frees 27.2 GB.");
    expect(badges(m)).toEqual({ Ben: "Keep", BYNDR: "Delete" });
    expect(m.pair?.rows.find((r) => r.what === "Subtitles")?.diff).toBe("BYNDR is better on your TV");
  });

  const measured = (a: number, b: number, areas: PairAreas["areas"] = [], extra: object = {}) => input({
    versions: only("by", "btm"), players: [], devices: [], pick: winner("btm", "by"), areas: [{ ids: ["by", "btm"], lead: 1, clear: a - b > 40, weak: false, areas }],
    doc: doc([quality("btm", 1, a, extra), quality("by", 2, b)], [["btm.mkv"], ["by.mkv"]]),
  });
  it("a clearly worse picture is Delete, with how much worse per area, in the kept file's order", () => {
    const m = shortAnswer(measured(71.4, 28.6, [{ key: "compression_damage", values: [17.4, 31.2], better: 1 }, { key: "motion_integrity", values: [70.8, 71.9], better: null }, { key: "detail_preservation", values: [15, 19.4], better: 1 }]));
    expect(m.headline).toBe("Keep Ben The Men. Delete BYNDR.");
    expect(why(m, "Ben")).toBe("Better in 2 of 3 picture checks, worse in none.");
    expect(m.bars[0].areas).toEqual([
      { label: "Compression marks", values: [31.2, 17.4], better: 0, word: "Much better" },
      { label: "Fine detail", values: [19.4, 15], better: 0, word: "Better" },
      { label: "Motion", values: [71.9, 70.8], better: null, word: "Same" }]);
    expect(m.pair?.rows[0].diff).toBe("Clearly different");
  });
  it.each([[60, 40, "Slightly worse picture."], [55, 45, "Nearly the same picture."]])("a small lead (%i to %i) is only a backup", (a, b, text) => {
    const m = shortAnswer(measured(a, b));
    expect(badges(m).BYNDR).toBe("Backup");
    expect(why(m, "BYNDR")).toContain(text);
    expect(m.headline).toBe("Keep Ben The Men. BYNDR is a backup.");
  });
  it.each([
    ["the frames matched only partly", { partly_matched: ["by.mkv"] }],
    ["the pictures could not be matched", { preferences: [{ other: "by.mkv", preferred: true, rule: null, picture: "uncertain" }] }],
  ])("never says Delete when %s", (_, extra) => {
    const m = shortAnswer(measured(90, 10, [], extra));
    expect(badges(m).BYNDR).toBe("Not sure");
    expect(m.headline).toBe("Keep Ben The Men. Do not delete BYNDR yet.");
  });
  it("a same picture that matched only partly is not deleted either", () => {
    const partly = doc([quality("btm", 1, 50, { partly_matched: ["by.mkv"] }), quality("by", 2, 50)], [["btm.mkv", "by.mkv"]]);
    expect(badges(shortAnswer(input({ versions: only("by", "btm"), doc: partly }))).BYNDR).toBe("Not sure");
  });
  it("a file that was not compared is never deleted", () => {
    const m = shortAnswer(input({ versions: only("by", "btm"), doc: doc([quality("btm", 1, 50), { ...quality("by", 2, 0), quality_score: null }], []) }));
    expect(badges(m).BYNDR).toBe("Not sure");
  });
  it("laptop chosen: the file that is best on the TV stays as a backup, and its duplicate goes", () => {
    const m = shortAnswer(input({ pick: LAPTOP.pick, devices: [{ ...TV, chosen: false }, { ...LAPTOP, chosen: true }, TABLET], players: [] }));
    expect(badges(m)).toEqual({ ETHEL: "Keep", Ben: "Backup", BYNDR: "Delete" });
    expect(why(m, "BYNDR")).toContain("Same picture as Ben The Men.");
    expect(why(m, "Ben")).toBe("It has Dolby Vision, and ETHEL does not. Best on your TV and tablet.");
  });
  it("says so when the deleted file has a sound language the kept one lacks", () => {
    const m = shortAnswer(input({ versions: only("by", "btm"), recordOf: (id) => (id === "by" ? record("by", ["dolby_vision"], ["eng", "hin"]) : RECORDS[id]) }));
    expect(why(m, "BYNDR")).toContain("It also has Hindi sound.");
  });
  it("no clear winner: nothing is deleted", () => {
    const m = shortAnswer(input({ versions: only("by", "btm"), pick: { ...TV.pick, state: "tie", ids: ["btm", "by"] }, reason: "No overall lead." }));
    expect(m).toMatchObject({ sure: false, headline: "No clear winner. Do not delete anything yet.", lead: "No overall lead.", pair: null });
    expect(Object.values(badges(m))).toEqual(["Not sure", "Not sure"]);
  });
  it("a version that could not be read is listed with its reason and is never deleted", () => {
    const m = shortAnswer(input({ versions: [...VERSIONS, { id: null, name: "Broken (MKV)", readable: false, reason: "It may be damaged.", size: null }] }));
    expect(m.rows[m.rows.length - 1]).toMatchObject({ badge: "Not read", why: "It may be damaged.", size: "" });
  });
});

// Every case here once said "Delete" (independent review, 2026-12-23).
describe("the short answer never says Delete when", () => {
  const two = (over: Partial<ShortInput> = {}) => input({ versions: only("by", "btm"), players: [], ...over });
  const rowOf = (m: ReturnType<typeof shortAnswer>, name: string) => [...m.same, ...m.rows].find((r) => r.name.startsWith(name));
  const kept = (m: ReturnType<typeof shortAnswer>, name: string) => {
    expect(rowOf(m, name)?.badge).toBe("Not sure");
    expect(m.headline).toContain(`Do not delete ${name} yet.`);
    expect(JSON.stringify(m)).not.toContain("frees");
  };
  const laptop = (tvRows: ShortDevice["rows"], tvPick = winner("btm", "by")): Partial<ShortInput> =>
    ({ pick: winner("by", "btm"), devices: [{ ...TV, chosen: false, pick: tvPick, rows: tvRows }, { ...LAPTOP, chosen: true, pick: winner("by", "btm") }] });

  it("the same picture is the only copy that plays on the TV", () => {
    const m = shortAnswer(two(laptop(new Map([["btm", play(94, "Dolby Vision")], ["by", play(0, "SDR", [], "WONT_PLAY")]]))));
    kept(m, "Ben The Men");
    expect(why(m, "Ben")).toContain("BYNDR will not play on your TV, so keep this one if you also watch on it.");
  });
  it("the same picture plays better on the TV", () => {
    kept(shortAnswer(two(laptop(new Map([["btm", play(94, "Dolby Vision")], ["by", play(84, "Dolby Vision")]])))), "Ben The Men");
  });
  it("the TV could not be checked", () => {
    const m = shortAnswer(two({ pick: winner("by", "btm"), devices: [{ ...LAPTOP, chosen: true, pick: winner("by", "btm") }] }));
    kept(m, "Ben The Men");
    expect(why(m, "Ben")).toContain("could not check which one plays better on your TV");
  });
  it.each([["another language", ["hin"], "It has English sound, and Ben The Men does not."], ["no label", [""], "the app cannot tell if Ben The Men does"]])(
    "only it has the wanted sound language (the kept file has %s)", (_, langs, text) => {
      const m = shortAnswer(two({ recordOf: (id) => record(id, ["dolby_vision"], id === "btm" ? langs : ["hin", "eng"]) }));
      kept(m, "BYNDR");
      expect(why(m, "BYNDR")).toContain(text);
      expect(why(m, "BYNDR")).not.toContain("It also has English");
    });
  it("the kept file has no English and the other has a sound track without a label", () => {
    const m = shortAnswer(two({ recordOf: (id) => record(id, ["dolby_vision"], id === "btm" ? ["hin"] : ["hin", ""]) }));
    kept(m, "BYNDR");
    expect(why(m, "BYNDR")).toContain("could be English, which Ben The Men does not have");
  });
  it.each([["may not play well", play(60, "Dolby Vision", [], "RISKY"), "It plays on your TV, but Ben The Men may not."],
    ["cannot play the wanted sound", play(70, "Dolby Vision", ["audio_language_mismatch"], "PLAYS_DEGRADED"), "It plays English sound on your TV, and Ben The Men does not."]])(
    "the kept file %s on the chosen device and the other plays", (_, keptRow, text) => {
      const m = shortAnswer(two({ devices: [{ ...TV, rows: new Map([["btm", keptRow], ["by", play(94, "Dolby Vision")]]) }],
        doc: doc([quality("btm", 1, 80), quality("by", 2, 20)], [["btm.mkv"], ["by.mkv"]]) }));
      kept(m, "BYNDR");
      expect(why(m, "BYNDR")).toContain(text);
    });
  const three = (areas: PairAreas[]) => input({ players: [], devices: [], forDevice: false, pick: winner("btm", "by", "et"), recordOf: (id) => record(id, ["hdr10"]), areas,
    doc: doc([quality("btm", 1, 80.2), quality("by", 2, 37.3), quality("et", 3, 20)], [["btm.mkv"], ["by.mkv"], ["et.mkv"]]) });
  const pair = (other: string, over: Partial<PairAreas> = {}): PairAreas => ({ ids: ["btm", other], lead: 0, clear: true, weak: false, areas: [], ...over });
  it("only the average over three files is far ahead, not the pair itself", () => {
    const m = shortAnswer(three([pair("by", { clear: false }), pair("et")]));
    expect(badges(m)).toEqual({ Ben: "Keep", BYNDR: "Backup", ETHEL: "Delete" });
    expect(badges(shortAnswer(three([])))).toEqual({ Ben: "Keep", BYNDR: "Backup", ETHEL: "Backup" });          // an older result
  });
  it("it beat the kept file when the two were compared", () => {
    expect(badges(shortAnswer(three([pair("by", { lead: 1 }), pair("et")]))).BYNDR).toBe("Backup");
  });
  it("does not talk about playback nobody asked for", () => {
    expect(why(shortAnswer(three([pair("by", { lead: 1 }), pair("et")])), "BYNDR")).toBe("It did better than Ben The Men when the two were compared directly.");
  });
  it("the frames matched badly or it may be another film, even when the pictures count as the same", () => {
    kept(shortAnswer(two({ areas: [{ ids: ["by", "btm"], lead: null, clear: false, weak: true, areas: [] }] })), "BYNDR");
    expect(badges(shortAnswer(three([pair("by", { weak: true }), pair("et")]))).BYNDR).toBe("Not sure");
  });
  it("the engine calls the pair uncertain", () => {
    const d = doc([quality("btm", 1, 50, { even_with: ["by.mkv"] }), quality("by", 1, 50, { even_with: ["btm.mkv"] })], [["btm.mkv"], ["by.mkv"]], { no_clear_pick: { reason: "uncertain", ids: ["btm.mkv", "by.mkv"] } });
    kept(shortAnswer(two({ doc: d })), "BYNDR");
  });
});

describe("is the bigger file worth its size", () => {
  // The owner's own case: 3.2 GB against 9.4 GB, the bigger one recoloured by its maker.
  const two = [{ id: "bunny", name: "BunnyJMB (MKV)", size: 3.169 * GB }, { id: "pun", name: "The PunisheR (MKV)", size: 9.414 * GB }].map((v) => ({ ...v, readable: true, reason: null }));
  const sdr = (id: string, kbps: number) => ({ ...record(id, []), audio: [{ codec: "eac3", channels: 6, lang: "hin", lossless: false, object_audio: null, bitrate_kbps: kbps }] });
  const scene = (check: Partial<SizeCheck> | null, over: Partial<ShortInput> = {}) => shortAnswer(input({
    versions: two, players: [], devices: [], forDevice: false, pick: winner("pun", "bunny"), recordOf: (id) => sdr(id, id === "pun" ? 640 : 384),
    doc: doc([quality("pun", 1, 71.4), quality("bunny", 2, 28.6)], [["pun.mkv"], ["bunny.mkv"]]),
    areas: [{ ids: ["bunny", "pun"], lead: 1, clear: true, weak: false, areas: [{ key: "detail_preservation", values: [15, 19.4], better: 1 }] }],
    sizes: check === null ? [] : [{ ids: ["bunny", "pun"], typical: 97.9, worst: 94.3, bands: 1.1, scenes: 10, look: null, ...check }], ...over }));

  it("another look: the owner's choice, never Delete, and says what differs", () => {
    const m = scene({ typical: 94.7, worst: 90.1, bands: 1, look: 18 });
    expect(m.headline).toBe("Keep The PunisheR, or BunnyJMB to save 6.2 GB.");
    expect(m.size).toBe("It is your choice. The two do not have the same look: The PunisheR is about 18% brighter. The measurements can count that as a better picture. Apart from that, they look nearly the same. Watch a scene in both: take The PunisheR if you like its look more, or BunnyJMB to save 6.2 GB. The PunisheR also has sound with a higher bitrate (640 against 384 kbps).");
    expect(m.rows[0]).toMatchObject({ badge: "Your choice", tone: "unsure" });
    expect(m.pair?.rows[0].diff).toBe("Different look");
    expect(JSON.stringify(m)).not.toMatch(/Delet|clearly better|frees/);
  });
  it("looks the same in every scene: the smaller file is enough", () => {
    const m = scene({});
    expect(m.size).toMatch(/^No, BunnyJMB is enough\. It looked the same in all 10 scenes/);
    expect(m.rows[0].badge).toBe("Enough");
  });
  it.each([["one weak scene", { worst: 93.9 }, "small difference."], ["bands", { bands: 2.3 }, "bands in dark or smooth areas"]])("%s: not enough, but the owner's choice", (_, check, text) => {
    const m = scene(check);
    expect(m.rows[0].badge).toBe("Your choice");
    expect(m.size).toContain(text);
  });
  it("a plain loss: worth it, and the smaller file is still Delete", () => {
    const m = scene({ typical: 82, worst: 71 });
    expect(m.size).toMatch(/^Yes\. In most scenes you would see that BunnyJMB looks worse/);
    expect(m.headline).toBe("Keep The PunisheR. Delete BunnyJMB.");
  });
  it("not checked: nothing is said and nothing changes", () => {
    const m = scene(null);
    expect(m.size).toBeNull();
    expect(m.headline).toBe("Keep The PunisheR. Delete BunnyJMB.");
  });
  it("the smaller file lacks nothing the owner needs, or it is not offered", () => {
    const langs = (id: string) => ({ ...sdr(id, 384), audio: [{ codec: "eac3", channels: 6, lang: id === "bunny" ? "eng" : "hin", lossless: false }] });
    expect(scene({}, { recordOf: langs }).rows[0].badge).toBe("Not sure");
    const tv: ShortDevice = { word: "TV", chosen: true, pick: winner("pun", "bunny"), rows: new Map([["pun", play(80, "SDR")], ["bunny", play(0, "SDR", [], "WONT_PLAY")]]) };
    const m = scene({}, { devices: [tv], forDevice: true });
    expect([m.rows[0].badge, m.size]).toEqual(["Delete", null]);
  });
  const sound = (lang: string, extra: object = {}) => [{ codec: "eac3", channels: 6, lang, lossless: false, object_audio: null, ...extra }];
  const tvRows = (pun: PlayRow, bunny: PlayRow, over: Partial<ShortDevice> = {}): ShortDevice => ({ word: "TV", chosen: true, pick: winner("pun", "bunny"), rows: new Map([["pun", pun], ["bunny", bunny]]), ...over });
  it.each<[string, Partial<ShortInput>]>([
    ["English sound", { recordOf: (id) => ({ ...sdr(id, 384), audio: sound(id === "pun" ? "eng" : "hin") }) }],
    ["playing the wanted sound on the TV", { forDevice: true, devices: [tvRows(play(90, "SDR"), play(70, "SDR", ["audio_language_mismatch"], "PLAYS_DEGRADED"))] }],
    ["playing on the TV at all, for a laptop run", { forDevice: true, devices: [tvRows(play(90, "SDR"), play(0, "SDR", [], "WONT_PLAY"), { chosen: false }), { ...tvRows(play(90, "SDR"), play(90, "SDR")), word: "laptop" }] }],
  ])("the smaller file is never offered when it lacks %s", (_, over) => {
    const m = scene({}, over);
    expect(m.headline).not.toContain("to save");
    expect(m.size).toBeNull();
    expect(["Enough", "Your choice"]).not.toContain(m.rows[0].badge);
  });
  it("names what else is lost, and then it is a choice and not enough", () => {
    const m = scene({}, { recordOf: (id) => ({ ...sdr(id, 384), audio: sound("eng", id === "pun" ? { object_audio: "atmos" } : {}) }) });
    expect(m.rows[0].badge).toBe("Your choice");
    expect(m.size).toContain("Only The PunisheR has Atmos.");
  });
  it("one very bad scene is a loss, also with another look", () => {
    expect(scene({ typical: 88.5, worst: 60 }).rows[0].badge).toBe("Delete");
    expect(scene({ typical: 78, worst: 62, look: 18 }).size).toMatch(/^Yes\..*do not have the same look/);
  });
  it("scenes that could not be compared are not passed over", () => {
    expect(scene({ scenes: 9 }).size).toContain("the 9 of 10 scenes that could be compared");
    const m = scene({ scenes: 7 });
    expect(m.rows[0].badge).toBe("Your choice");
    expect(m.size).toContain("3 others could not be compared");
  });
  const even = { doc: doc([quality("pun", 1, 50, { even_with: ["bunny.mkv"] }), quality("bunny", 2, 50, { even_with: ["pun.mkv"] })], [["pun.mkv"], ["bunny.mkv"]]) };
  it("does not say measured better when the measurements found no lead", () => {
    const m = scene({}, even);
    expect(m.lead).toContain("The measurements found no clear lead.");
    expect(m.rows[0].why).toContain("The measurements found no clear lead, and it looks the same to the eye.");
    const bad = scene({ typical: 80, worst: 76 }, even);
    expect(bad.rows[0]).toMatchObject({ badge: "Backup", why: "The measurements found no clear lead, but to the eye it looks worse." });
    expect(bad.pair?.rows[0].diff).toBe("Visible difference");
  });
  it("no winner: the smaller file is the answer only when it is enough", () => {
    const tie: Partial<ShortInput> = { ...even, pick: { ...winner("pun", "bunny"), state: "tie", ids: ["pun", "bunny"] } };
    const m = scene({}, tie);
    expect([m.headline, m.rows.map((r) => r.badge).join()]).toEqual(["BunnyJMB is enough.", "Enough,Your choice"]);
    for (const check of [{ typical: 80, worst: 70 }, { worst: 90 }, { look: 18 }]) {
      expect(scene(check, tie)).toMatchObject({ headline: "No clear winner. Do not delete anything yet.", size: null });
    }
  });
  it("is shown under the headline", () => {
    render(<ShortAnswer model={scene({ look: 18 })} />);
    expect(screen.getByText("Is the bigger file worth its size?").parentElement?.textContent).toContain("about 18% brighter");
  });
  it("refuses a broken check from the server", () => {
    const d = localFullBoth(); (d.result as Record<string, unknown>).size_checks = [{ ids: ["a"], typical: 1 }];
    expect(() => asRunDetail(d)).toThrow();
  });
});

describe("the short answer, true sentences", () => {
  it("names Atmos the kept file lacks, and then does not call the size its only advantage", () => {
    const plain = { ...record("btm", ["hdr10"]), audio: [{ codec: "eac3", channels: 6, lang: "eng", lossless: false, object_audio: null }] };
    const m = shortAnswer(input({ versions: only("by", "btm"), players: [], devices: [], forDevice: false, pick: winner("btm", "by"), recordOf: (id) => (id === "btm" ? plain : record(id, ["hdr10"])),
      doc: doc([quality("btm", 1, 80), quality("by", 2, 20)], [["btm.mkv"], ["by.mkv"]]) }));
    expect(why(m, "BYNDR")).toContain("Atmos sound.");
    expect(why(m, "BYNDR")).not.toContain("only advantage");
  });
  it("does not say First for the picture when the pictures are the same", () => {
    const m = shortAnswer(input({ versions: only("by", "btm"), players: [], devices: [], forDevice: false, pick: winner("by", "btm") }));
    expect(why(m, "BYNDR")).toBe("Same picture as Ben The Men, and the smaller file.");
  });
});

describe("the short answer, estimates", () => {
  it("local files: names the first one but deletes nothing until Full has run", () => {
    const m = shortAnswer(input({ quick: true, doc: null }));
    expect(m.headline).toBe("Keep Ben The Men for your TV (estimate).");
    expect(badges(m)).toEqual({ Ben: "Keep", BYNDR: "Not sure", ETHEL: "Not sure" });
    expect(m.note).toContain("Run Full before you delete anything.");
    expect(m.foot.join(" ")).not.toContain("frees");
  });
  const links = (pick: ShortPick) => input({ quick: true, magnets: true, doc: null, pick, players: [], devices: [{ ...TV, pick, rows: new Map([["btm", play(94, "Dolby Vision")], ["by", play(94, "Dolby Vision")], ["et", play(82, "SDR")]]) }] });
  it("magnets: Download, Backup and Skip, never Keep or Delete", () => {
    const m = shortAnswer(input({ quick: true, magnets: true, doc: null }));
    expect(m.headline).toBe("Download Ben The Men.");
    expect(badges(m)).toEqual({ Ben: "Download", BYNDR: "Backup", ETHEL: "Skip" });
  });
  it("equal magnets: takes the smaller one and says why; the bigger copy is skipped", () => {
    const places = new Map([["btm", { text: "Tie for 1st", n: 1 }], ["by", { text: "Tie for 1st", n: 1 }], ["et", { text: "3rd", n: 3 }]]);
    const m = shortAnswer(links({ state: "tie", ids: ["btm", "by"], places }));
    expect(m.lead).toBe("Best choice for your TV, and smaller than Ben The Men, which comes out equal.");
    expect(badges(m)).toEqual({ BYNDR: "Download", Ben: "Skip", ETHEL: "Backup" });
    expect(why(m, "Ben")).toContain("Plays the same as BYNDR, but 1.0 GB bigger.");
  });
});

describe("the short answer on the screen", () => {
  const result = (detail: Record<string, unknown>): RunResult => asRunDetail(detail).result as RunResult;
  it.each([["Full", localFullBoth], ["Quick", localQuickBoth], ["magnets", magnetQuickDevice]])("%s: is the first card, takes the focus, and every card stays below it", (_, detail) => {
    const { container } = render(<ComparisonResult result={result(detail())} devices={null} />);
    const short = screen.getByRole("region", { name: "The short answer" });
    expect(container.querySelector(".compare-result")?.firstElementChild).toBe(short);
    expect(within(short).getByRole("heading").id).toBe("compare-answer-title");
    expect(container.querySelectorAll("#compare-answer-title")).toHaveLength(1);
    expect(screen.getByRole("region", { name: "Answer" })).toBeTruthy();
    expect(screen.getByText("File details")).toBeTruthy();
    const kept = within(short).queryByText(/^(Keep|Download)$/)?.parentElement?.querySelector(".short-file-name")?.textContent;
    for (const card of container.querySelectorAll(".compare-card")) {
      if (card.querySelector(".compare-kicker")?.textContent === "Keep this one") expect(card.querySelector("h2")?.textContent).toBe(kept);
    }
  });
  it("no card says Keep this one while the short answer keeps nothing", () => {
    const d = localFullBoth(), r = d.result as Record<string, unknown>;
    r.device = null;
    const { container } = render(<ComparisonResult result={r as unknown as RunResult} devices={null} />);
    const short = screen.getByRole("region", { name: "The short answer" });
    if (/Do not delete anything yet/.test(short.textContent ?? "")) expect(container.querySelector(".compare-cards")?.textContent).not.toContain("Keep this one");
    expect(short.textContent).not.toContain("was not part of this question");
  });
  it("shows no short answer for a run that has no answer at all", () => {
    const r = result(localFullBoth());
    render(<ComparisonResult result={{ ...r, overall: null, device: null } as RunResult} devices={null} />);
    expect(screen.queryByRole("region", { name: "The short answer" })).toBeNull();
  });
  it("refuses a broken other-device or area block from the server", () => {
    const at = (key: string, value: unknown) => { const d = magnetQuickDevice(); (d.result as Record<string, unknown>)[key] = value; return d; };
    expect(() => asRunDetail(at("other_devices", [{ device: "sony_bravia_8_ii", primary_player: "x", answer: {} }]))).toThrow();
    expect(() => asRunDetail(at("pair_areas", [{ ids: ["a"], areas: [] }]))).toThrow();
  });
  it("draws the bars behind a closed section", () => {
    const m = shortAnswer(input({ areas: [{ ids: ["btm", "et"], lead: 0, clear: true, weak: false, areas: [{ key: "detail_preservation", values: [14, 15], better: 1 }] }] }));
    render(<ShortAnswer model={m} />);
    const summary = screen.getByText("What is different in the picture, and by how much?");
    expect((summary.closest("details") as HTMLDetailsElement).open).toBe(false);
    expect(screen.getByText("ETHEL: a bit better")).toBeTruthy();
  });
});

describe("what the owner must know before deleting", () => {
  const small = { ...record("btm", ["dolby_vision", "hdr10"]), video: { width: 1280, height: 536, codec: "hevc" } };
  const big = { ...record("by", ["dolby_vision", "hdr10"]), video: { width: 1920, height: 804, codec: "hevc" } };
  const duel = (areas: PairAreas["areas"], records: Record<string, unknown> = { btm: small, by: big }, over: Partial<ShortInput> = {}) => shortAnswer(input({
    versions: only("by", "btm"), players: [], devices: [], pick: winner("btm", "by"), recordOf: (id) => records[id], areas: [{ ids: ["btm", "by"], lead: 0, clear: true, weak: false, areas }],
    doc: doc([quality("btm", 1, 75), quality("by", 2, 25)], [["btm.mkv"], ["by.mkv"]]), ...over }));
  const SHARP: PairAreas["areas"] = [{ key: "texture_preservation", values: [40, 20], better: 0 }];

  it("a smaller picture that wins on sharpness keeps its place, but the bigger one is not Delete", () => {
    const m = duel(SHARP);
    expect(m.keep).toBe("btm");
    expect(m.headline).toBe("Keep Ben The Men. Do not delete BYNDR yet.");
    expect(m.note).toBe("Ben The Men may be artificially sharpened, which can measure better than it looks. Look at both before deleting.");
    expect(badges(m)).toEqual({ Ben: "Keep", BYNDR: "Look first" });
    expect(why(m, "BYNDR")).toBe("It has the bigger picture (1080p), but it measured less sharp.");
    expect(m.foot.join(" ")).not.toContain("frees");
  });
  it("no warning when the sizes are the same, or when the smaller picture won on something else", () => {
    for (const m of [duel(SHARP, { btm: big, by: big }), duel([{ key: "compression_damage", values: [40, 20], better: 0 }]), duel(SHARP, { btm: big, by: small })]) {
      expect(m.note).toBeNull();
      expect(badges(m)).toEqual({ Ben: "Keep", BYNDR: "Delete" });
    }
  });

  it("says it for a tie too: then the subtitles can decide", () => {
    const tie: ShortPick = { ...winner("by", "btm", "et"), state: "tie", ids: ["by", "btm"] };
    const m = shortAnswer(input({ quick: true, pick: tie, devices: [{ ...TV, pick: tie }] }));
    expect(m.keep).toBeNull();
    expect(m.subtitles).toBe("The built-in subtitles of Ben The Men will not show on your TV. You would need a separate subtitle file. Those of BYNDR and ETHEL do show.");
  });
  it("a bigger picture that wins although the smaller one has more fine texture: look at both", () => {
    const m = duel([{ key: "noise_handling", values: [70, 60], better: 0 }, { key: "texture_preservation", values: [12, 21], better: 1 }], { btm: big, by: small });
    expect(m.headline).toBe("Keep Ben The Men. Do not delete BYNDR yet.");
    expect(m.note).toBe("The smaller copy, BYNDR, may look better. Look at both before deleting.");
    expect(badges(m)).toEqual({ Ben: "Keep", BYNDR: "Look first" });
    expect(why(m, "BYNDR")).toBe("It has the smaller picture (720p), but it measured better in fine texture.");
    const other = duel([{ key: "noise_handling", values: [70, 60], better: 0 }, { key: "perceptual_quality", values: [12, 21], better: 1 }], { btm: big, by: small });
    expect(other.note).toBeNull();
    expect(badges(other)).toEqual({ Ben: "Keep", BYNDR: "Delete" });
  });

  it("says that the kept file's own subtitles do not show on the TV, and which file's do", () => {
    const m = shortAnswer(input());
    expect(m.subtitles).toBe("The built-in subtitles of Ben The Men will not show on your TV. You would need a separate subtitle file. Those of BYNDR and ETHEL do show.");
    render(<ShortAnswer model={m} />);
    expect(screen.getByText("Subtitles:").parentElement).toHaveTextContent(/^Subtitles: The built-in subtitles of Ben The Men will not show/);
    expect(shortAnswer(input({ pick: winner("by", "btm", "et") })).subtitles).toBeNull();
    expect(why(shortAnswer(input({ pick: winner("by", "btm", "et"), devices: [{ ...TV, pick: winner("by", "btm", "et") }] })), "Ben The Men")).toContain("Its built-in subtitles do not show on your TV.");
    expect(shortAnswer(input({ recordOf: (id) => ({ ...(RECORDS[id] as object), subtitles: [] }) })).subtitles).toBeNull();
  });

  it("two files that share no picture get no winner and no Delete", () => {
    const m = duel([], undefined, { different: [["by", "btm"]] });
    expect(m).toMatchObject({ sure: false, keep: null, headline: "These two do not show the same film. Do not delete anything because of this result." });
    expect(badges(m)).toEqual({ Ben: "Not compared", BYNDR: "Not compared" });
  });
  it("with three files only the odd one out is left alone", () => {
    const m = shortAnswer(input({ different: [["et", "btm"], ["et", "by"]] }));
    expect(m.headline).toBe("Keep Ben The Men. Delete BYNDR. Do not delete ETHEL yet.");
    expect(why(m, "ETHEL")).toBe("It does not seem to show the same film or cut as Ben The Men.");
  });
});
