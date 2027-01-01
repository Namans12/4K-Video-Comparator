// QA round 2026-12-14, task D2: the Compare answer says what the chosen player gives, shows its limits, and words
// every comparison plainly (A05, A08, M02, M06, M08, M10, D3, D4, D5, D8).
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
const B = "aa62d61172a26aa7aec6cfa47a3e4bcc892d06c9";
const C = "7b744b6c607f349a50d8af4e976ef0ac7c0b3d49";
const KEY = "sony_bravia_8_ii/just_player";

function show(result: unknown) {
  return render(<ComparisonResult result={result as RunResult} devices={devicesDoc()} />);
}
const region = (name: string | RegExp) => screen.getByRole("region", { name });
const quick = (): Json => obj(clone(localQuickBoth()).result);
const full = (): Json => obj(clone(localFullBoth()).result);
const record = (result: Json, id: string): Json => list(result.facts).find((f) => f.id === id)!;

type Spec = { ids: string[]; rank: number | null; status: string; observed?: Json; known?: Json; limitations?: string[]; places?: [number, number] };
const OBSERVED = { width: 1920, bitrate: 10000, hdr: [], lossless_audio: [] };
/** Replace the order of one document (overall or the Just Player device order) with the given groups, one basis per id. */
function setOrder(result: Json, which: "overall" | "device", specs: Spec[], per: Record<string, Json> = {}) {
  const order = which === "overall" ? obj(result.overall) : obj(obj(obj(result.device).devices)[KEY]);
  const template = obj(obj(list(order.groups)[0].basis)[A]);
  order.groups = specs.map((s) => ({
    rank: s.rank, status: s.status, ids: s.ids, limitations: s.limitations ?? [], ...(s.places ? { places: s.places } : {}),
    basis: Object.fromEntries(s.ids.map((id) => {
      const basis = clone(template);
      Object.assign(obj(basis.observed), OBSERVED, s.observed ?? {}, per[id] ?? {});
      Object.assign(obj(basis.known), { width: true, hdr: true, bitrate: true, lossless_audio: true }, s.known ?? {});
      return [id, basis];
    })),
  }));
  order.winner_ids = specs[0].status === "estimated" ? specs[0].ids : [];
}

const FILE_HDR = ["dolby_vision", "hdr10", "hdr10plus"];
const TRACK = { codec: "eac3", channels: 6, lang: "eng", object_audio: "atmos", lossless: false };
const issues = [
  { code: "no_usable_subtitles", severity: "warn", message: "the embedded subtitles (hdmv_pgs_subtitle) will not show on this player", confidence: "forum", rule: "subtitles.pgs" },
  { code: "many_subtitle_tracks", severity: "warn", message: "the file has 39 subtitle tracks", confidence: "forum", rule: "limits.max_subtitle_tracks" },
  { code: "hdr_uncertain", severity: "info", message: "the picture path rests on forum evidence only", confidence: "forum", rule: "hdr_map.dv_p8_1" },
];

describe("A05 and D3: the device card shows what the player gives, and its limits", () => {
  it("Quick: no file-content badges on the device card, a Check before keeping line, the overall card unchanged", () => {
    const result = quick();
    for (const id of [A, B, C]) {
      Object.assign(obj(record(result, id).hdr), { formats: FILE_HDR });
      record(result, id).audio = [TRACK];
      record(result, id).subtitles = Array.from({ length: 39 }, () => ({ format: "hdmv_pgs_subtitle", lang: "eng" }));
    }
    const order = obj(obj(obj(result.device).devices)[KEY]);
    const playback = obj(obj(list(order.groups)[0].basis)[A]).playback;
    Object.assign(obj(playback), { verdict: "PLAYS_WELL", effective_hdr: "Dolby Vision", effective_audio: "EAC3 6ch (Atmos bed only)", issues });
    show(result);
    const device = region("Best for your TV");
    const badges = within(device).getByLabelText("Facts about this version");
    expect(badges).not.toHaveTextContent("Dolby Vision, HDR10, HDR10+");
    expect(within(badges).queryByText("Atmos")).toBeNull();
    expect(badges).toHaveTextContent("Atmos bed only");
    expect(badges).toHaveTextContent("Plays well on your TV");
    expect(device).toHaveTextContent("Check before keeping:");
    expect(device).toHaveTextContent("Its 39 built-in subtitle tracks will not show on this player");
    expect(device).toHaveTextContent("Atmos plays without its height sound");
    expect(device).toHaveTextContent("Not confirmed that Dolby Vision shows on this player");
    expect(region("Best overall")).toHaveTextContent("Dolby Vision, HDR10, HDR10+");
    expect(region("Best overall")).not.toHaveTextContent("Check before keeping");
  });

  it("Full: the same badges and limits on the device card, and the same limits in every player row", () => {
    const result = full();
    for (const id of [A, B, C]) {
      Object.assign(obj(record(result, id).hdr), { formats: FILE_HDR });
      record(result, id).audio = [TRACK];
      record(result, id).subtitles = Array.from({ length: 39 }, () => ({ format: "hdmv_pgs_subtitle" }));
    }
    for (const row of list(obj(obj(obj(result.device).devices)[KEY]).ranking)) {
      Object.assign(row, { verdict: "PLAYS_WELL", effective_hdr: "Dolby Vision", effective_audio: "EAC3 6ch (Atmos bed only)", issues });
    }
    show(result);
    const device = region("Best for your TV");
    expect(within(device).getByLabelText("Facts about this version")).not.toHaveTextContent("HDR10+");
    expect(within(device).getByLabelText("Facts about this version")).toHaveTextContent("Atmos bed only");
    expect(device).toHaveTextContent("Its 39 built-in subtitle tracks will not show on this player");
    const players = screen.getByText("Every player on your TV").closest("details")!;
    const mine = within(players).getByRole("region", { name: /^Your player/ });
    expect(mine).toHaveTextContent("Check before keeping: Its 39 built-in subtitle tracks will not show on this player");
    expect(mine).toHaveTextContent("Atmos plays without its height sound");
  });

  it("storage limits are in the line: a FAT32 drive and a file over 4 GB", () => {
    const result = quick();
    const order = obj(obj(obj(result.device).devices)[KEY]);
    const playback = obj(obj(list(order.groups)[0].basis)[A]).playback;
    Object.assign(obj(playback), { verdict: "PLAYS_WELL", effective_hdr: "SDR", issues: [
      { code: "fat32_limit", severity: "info", message: "the file is over 4 GB", confidence: "official", rule: "filesystem" }] });
    show(result);
    expect(region("Best for your TV")).toHaveTextContent("The file is over 4 GB and your USB drive format is not chosen, so it will play only from an exFAT or NTFS drive");
  });
});

describe("A08 and D4: a file that will not play shows no score and no picture", () => {
  it("Quick player table: reason only, and the blocking rule's own confidence", () => {
    const result = quick();
    const order = obj(obj(obj(result.device).devices)[KEY]);
    const playback = obj(obj(list(order.groups)[0].basis)[A]).playback;
    Object.assign(obj(playback), { verdict: "WONT_PLAY", score: 84, effective_hdr: "Dolby Vision", evidence: "inferred", issues: [
      { code: "fat32_limit", severity: "veto", message: "the file is over 4 GB and the USB drive is FAT32", confidence: "official", rule: "filesystem" },
      { code: "unverified_path", severity: "info", message: "least certain rule", confidence: "inferred", rule: "hdr_map.dv_p8_1" }] });
    show(result);
    const players = screen.getByText("Every player on your TV").closest("details")!;
    const row = within(players).getAllByRole("row").find((r) => r.textContent?.includes("A.mkv"))!;
    expect(row).toHaveTextContent("Nothing: it will not play (the file is over 4 GB and the USB drive is FAT32)");
    expect(row).not.toHaveTextContent("Playback rule score");
    expect(row).not.toHaveTextContent("You will see");
    expect(row).toHaveTextContent("evidence: official");
    expect(within(row).queryByRole("note")).toBeNull();
  });
});

describe("M02 and D5: the comparison group is named, 'highest' is only said when true", () => {
  const A_OVER = (a: number, b: number, c: number) => {
    const result = quick();
    setOrder(result, "overall", [{ ids: [A], rank: 1, status: "estimated" }, { ids: [B], rank: 2, status: "estimated" }, { ids: [C], rank: 3, status: "estimated" }],
      { [A]: { bitrate: a }, [B]: { bitrate: b }, [C]: { bitrate: c } });
    return result;
  };
  it("rates within 2% are equal: no bitrate claim at all", () => {
    show(A_OVER(24211, 24200, 12000));
    const text = region("Best overall").textContent ?? "";
    expect(text).not.toMatch(/highest/i);
    expect(text).not.toMatch(/bitrate/i);
  });
  it("a higher rate than the next version, but not than every version, names that version", () => {
    show(A_OVER(30000, 24200, 31000));
    const text = region("Best overall").textContent ?? "";
    expect(text).toContain("a higher bitrate than B.mkv");
    expect(text).not.toMatch(/highest/i);
  });
  it("highest across all versions is said only then", () => {
    show(A_OVER(40000, 24200, 12000));
    expect(region("Best overall")).toHaveTextContent("the highest bitrate of all the versions");
  });
  it("D5: HDR is compared by its best format, not by how many formats a file lists", () => {
    const a = quick();
    setOrder(a, "overall", [{ ids: [A], rank: 1, status: "estimated" }, { ids: [B], rank: 2, status: "estimated" }, { ids: [C], rank: 3, status: "estimated" }],
      { [A]: { hdr: ["dolby_vision"] }, [B]: { hdr: ["hdr10", "hdr10plus"] }, [C]: { hdr: ["hdr10"] } });
    show(a);
    expect(region("Best overall")).toHaveTextContent("better HDR than B.mkv");
  });
  it("D5: two HDR formats do not beat Dolby Vision alone", () => {
    const b = quick();
    setOrder(b, "overall", [{ ids: [A], rank: 1, status: "estimated" }, { ids: [B], rank: 2, status: "estimated" }, { ids: [C], rank: 3, status: "estimated" }],
      { [A]: { hdr: ["hdr10", "hdr10plus"] }, [B]: { hdr: ["dolby_vision"] }, [C]: { hdr: [] } });
    show(b);
    expect(region("Best overall")).not.toHaveTextContent("better HDR");
  });
  it("names the lossless track of the winner (codec and language)", () => {
    const result = quick();
    record(result, A).audio = [{ codec: "truehd", lang: "eng", lossless: true }];
    setOrder(result, "overall", [{ ids: [A], rank: 1, status: "estimated" }, { ids: [B], rank: 2, status: "estimated" }, { ids: [C], rank: 3, status: "estimated" }],
      { [A]: { lossless_audio: [true] } });
    show(result);
    expect(region("Best overall")).toHaveTextContent("lossless audio (TrueHD, English) that B.mkv does not have");
  });
});

describe("M06: shared or unresolved places read like 3rd or 4th", () => {
  const EXTRA = "ddddddddddddddddddddddddddddddddddddddd1";
  it("places given by the engine are shown as a range, in the card pills and in the table", () => {
    const result = quick();
    setOrder(result, "overall", [{ ids: [A], rank: 1, status: "estimated" }, { ids: [B, C], rank: null, status: "insufficient", places: [2, 3] }]);
    show(result);
    expect(region("Best overall")).toHaveTextContent("2nd or 3rd");
    expect(region("Best overall")).not.toHaveTextContent("Not enough information");
  });
  it("a group that fills exactly the gap between ranked neighbours is placed without help from the engine", () => {
    const result = quick();
    setOrder(result, "overall", [{ ids: [A], rank: 1, status: "estimated" }, { ids: [B, C], rank: null, status: "insufficient" }, { ids: [EXTRA], rank: 4, status: "estimated" }]);
    show(result);
    const how = screen.getByText("How this answer was made").closest("details")!;
    const rows = within(how).getAllByRole("row");
    expect(rows.find((r) => r.textContent?.includes("B.mkv"))).toHaveTextContent("2nd or 3rd, order between them not known");
    expect(rows.find((r) => r.textContent?.includes("C.mkv"))).toHaveTextContent("2nd or 3rd");
    expect(region("Best overall")).not.toHaveTextContent("Not enough information");
  });
  it("a single unresolved version, or a gap that does not fit, still says it is not known", () => {
    const result = quick();
    setOrder(result, "overall", [{ ids: [A], rank: 1, status: "estimated" }, { ids: [B], rank: null, status: "insufficient" }, { ids: [C], rank: 3, status: "estimated" }]);
    show(result);
    expect(region("Best overall")).toHaveTextContent("Not enough information");
  });
});

describe("M08: two versions never look identical in the answer", () => {
  it("keeps the release group and what sets a shared group apart", () => {
    const result = quick();
    const base = "C:\\x\\Spider-Man.Brand.New.Day.2026.2160p";
    const paths = [`${base}.iT.WEB-DL.DDP5.1.Atmos.DV.HDR10+.MP4-BTM.mp4`, `${base}.MULTi.iT.WEB-DL.DDP5.1.Atmos.DV.HDR10+.MP4-BTM.mp4`, `${base}.WEB.h265-ETHEL.mkv`];
    list(obj(result.snapshot).candidates).forEach((c, i) => { c.path = paths[i]; });
    show(result);
    const overall = region("Best overall");
    expect(within(overall).getByRole("heading", { level: 2 })).toHaveTextContent(/^BTM \(MP4\)$/);
    const pills = within(overall).getByRole("list", { name: "Order of the other versions" });
    expect(pills).toHaveTextContent("BTM MULTi (MP4)");
    expect(pills).toHaveTextContent("ETHEL (MKV)");
  });
});

describe("M10 and D8: plain words, never raw keys or true/false lists", () => {
  it("names the lossless track, says no lossless audio, and never prints unknown as false", () => {
    const result = quick();
    record(result, A).audio = [{ codec: "truehd", lang: "eng", lossless: true }, { codec: "ac3", lang: "fra", lossless: false }];
    record(result, B).audio = [{ codec: "ac3", lang: "eng", lossless: false }, { codec: "ac3", lang: "fra", lossless: false }];
    setOrder(result, "overall", [
      { ids: [A], rank: 1, status: "estimated", observed: { lossless_audio: [true, false] } },
      { ids: [B], rank: 2, status: "estimated", observed: { lossless_audio: [false, false] } },
      { ids: [C], rank: 3, status: "estimated", known: { lossless_audio: false, hdr: false }, limitations: ["unknown lossless_audio", "unknown hdr"] },
    ]);
    show(result);
    const how = screen.getByText("How this answer was made").closest("details")!;
    const rows = within(how).getAllByRole("row");
    expect(rows.find((r) => r.textContent?.includes("A.mkv"))).toHaveTextContent("lossless audio: TrueHD, English");
    expect(rows.find((r) => r.textContent?.includes("B.mkv"))).toHaveTextContent("no lossless audio");
    expect(rows.find((r) => r.textContent?.includes("C.mkv"))).toHaveTextContent("not known whether any sound track is lossless");
    const text = how.textContent ?? "";
    expect(text).not.toMatch(/lossless_audio|unknown hdr|unknown lossless|true, false|false, false/);
    expect(within(how).getByLabelText(/^Limits of/)).toHaveTextContent("C.mkv: HDR type not confirmed");
    expect(within(how).getByLabelText(/^Limits of/)).toHaveTextContent("C.mkv: not known whether any sound track is lossless");
  });
});

describe("FD: review M-1 and M-3 on the answer", () => {
  const EXTRA = "ddddddddddddddddddddddddddddddddddddddd1";
  const FIVE = "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee1";
  it("M-1: the facts line marks an estimated bitrate, and the edge says estimated", () => {
    const result = quick();
    Object.assign(obj(record(result, A).video), { bitrate_kbps: 30000, bitrate_source: "container_minus_audio" });
    Object.assign(obj(record(result, B).video), { bitrate_kbps: 20000, bitrate_source: "stream" });
    setOrder(result, "overall", [
      { ids: [A], rank: 1, status: "estimated", observed: { bitrate: 30000 } },
      { ids: [B], rank: 2, status: "estimated", observed: { bitrate: 20000 } },
      { ids: [C], rank: 3, status: "estimated", observed: { bitrate: 10000 } },
    ]);
    show(result);
    const how = screen.getByText("How this answer was made").closest("details")!;
    const rows = within(how).getAllByRole("row");
    expect(rows.find((r) => r.textContent?.includes("A.mkv"))).toHaveTextContent("about 30,000 kb/s (estimated: file total minus audio)");
    expect(rows.find((r) => r.textContent?.includes("B.mkv"))).toHaveTextContent("20,000 kb/s");
    expect(rows.find((r) => r.textContent?.includes("B.mkv"))).not.toHaveTextContent("estimated");
    expect(region("Best overall")).toHaveTextContent("estimated bitrate");
  });
  it("M-3: no range is invented when an earlier group is also unresolved", () => {
    const result = quick();
    setOrder(result, "overall", [
      { ids: [A], rank: 1, status: "estimated" },
      { ids: [B, C], rank: null, status: "insufficient" },
      { ids: [EXTRA, FIVE], rank: null, status: "insufficient" },
      { ids: ["ffffffffffffffffffffffffffffffffffffffff"], rank: 6, status: "estimated" },
    ]);
    show(result);
    const how = screen.getByText("How this answer was made").closest("details")!;
    const text = how.textContent ?? "";
    expect(text).not.toMatch(/4th or 5th/);
    expect(region("Best overall")).toHaveTextContent("Not enough information");
  });
});

// QA round 3 (2026-12-16), task D1: A05 ties and truncation, M05 claim versus caution, A08 blocked files.
describe("R3 A05: a tie lists each tied version's limits, and nothing is dropped", () => {
  it("Full tie: both versions' subtitle counts and the unconfirmed Dolby Vision are on the card; shared lines only when shared", () => {
    const result = full();
    for (const id of [A, B, C]) {
      Object.assign(obj(record(result, id).hdr), { formats: FILE_HDR });
      record(result, id).audio = [TRACK];
    }
    record(result, A).subtitles = Array.from({ length: 39 }, () => ({ format: "hdmv_pgs_subtitle" }));
    record(result, B).subtitles = Array.from({ length: 44 }, () => ({ format: "hdmv_pgs_subtitle" }));
    const rows = list(obj(obj(obj(result.device).devices)[KEY]).ranking);
    rows.forEach((row, i) => {
      Object.assign(row, { device_rank: i < 2 ? 1 : 3, verdict: "PLAYS_WELL", effective_hdr: "Dolby Vision",
        effective_audio: "EAC3 6ch (Atmos bed only)", issues });
    });
    show(result);
    const device = region("Best for your TV");
    expect(device).toHaveTextContent("No single winner");
    expect(device).toHaveTextContent("Check before keeping");
    expect(device).toHaveTextContent("Not confirmed that Dolby Vision");
    expect(device).toHaveTextContent("Its 39 built-in subtitle tracks will not show on this player");
    expect(device).toHaveTextContent("Its 44 built-in subtitle tracks will not show on this player");
    expect(device).toHaveTextContent("It has 39 subtitle tracks");
    expect(device).toHaveTextContent("It has 44 subtitle tracks");
    // the sentence both versions have is said once, as a shared line
    expect((device.textContent ?? "").split("Not confirmed that Dolby Vision")).toHaveLength(2);
    expect((device.textContent ?? "").split("Atmos plays without its height sound")).toHaveLength(2);
  });
});

describe("R3 M05: the reason line never promises what the same card says is not confirmed", () => {
  const playing = (extra: Json) => {
    const result = quick();
    const order = obj(obj(obj(result.device).devices)[KEY]);
    const playback = obj(obj(list(order.groups)[0].basis)[A]).playback;
    Object.assign(obj(playback), { verdict: "PLAYS_WELL", effective_hdr: "Dolby Vision", ...extra });
    return result;
  };
  it("an unconfirmed Dolby Vision path is worded as expected, not as a fact", () => {
    show(playing({ issues: [issues[2]] }));
    const card = region("Best for your TV");
    expect(card).not.toHaveTextContent(/Dolby Vision plays on your TV/);
    expect(card).toHaveTextContent(/Expected to show Dolby Vision on your TV/);
    expect(card).toHaveTextContent("Not confirmed that Dolby Vision shows on this player");
  });
  it("a path with no doubt keeps the plain wording", () => {
    show(playing({ evidence: "owner", issues: [] }));
    const card = region("Best for your TV");
    expect(card).toHaveTextContent(/Dolby Vision plays on your TV/);
    expect(card).not.toHaveTextContent("Not confirmed");
  });
});

describe("R3 A08: a storage veto is final", () => {
  const FAT = { code: "fat32_limit", severity: "veto", message: "the file is over 4 GB and the USB drive is FAT32", confidence: "official", rule: "filesystem" };
  const blockAll = (result: Json) => {
    const order = obj(obj(obj(result.device).devices)[KEY]);
    const groups = list(order.groups);
    const all = groups.flatMap((g) => g.ids as string[]);
    const basis: Json = {};
    for (const g of groups) Object.assign(basis, obj(g.basis));
    for (const id of all) {
      Object.assign(obj(obj(basis[id]).playback), { verdict: "WONT_PLAY", effective_hdr: "Dolby Vision", effective_audio: "EAC3 6ch (Atmos bed only)",
        issues: [FAT, issues[0], issues[1]] });
    }
    order.groups = [{ ...groups[0], ids: all, rank: null, status: "insufficient", basis }];
  };
  it("all blocked: a final no playable version outcome with the cause, not 'No answer yet'", () => {
    const result = quick();
    blockAll(result);
    show(result);
    const card = region("Best for your TV");
    expect(card).not.toHaveTextContent("No answer yet");
    expect(card).toHaveTextContent("No version will play");
    expect(card).toHaveTextContent("No playable version");
    expect(card).toHaveTextContent("None of the versions that could be read will play on your TV.");
    expect(card).toHaveTextContent("over 4 GB");
    expect(card).toHaveTextContent("FAT32");
    expect(card).not.toHaveTextContent(/height sound|slow to open|subtitle tracks will not show/);
  });
  it("one blocked file gets only its storage reason in the player table", () => {
    const result = quick();
    const order = obj(obj(obj(result.device).devices)[KEY]);
    const playback = obj(obj(list(order.groups)[0].basis)[A]).playback;
    Object.assign(obj(playback), { verdict: "WONT_PLAY", effective_hdr: "Dolby Vision", effective_audio: "EAC3 6ch (Atmos bed only)", issues: [FAT, issues[0], issues[1]] });
    record(result, A).subtitles = Array.from({ length: 39 }, () => ({ format: "hdmv_pgs_subtitle" }));
    show(result);
    const players = screen.getByText("Every player on your TV").closest("details")!;
    const row = within(players).getAllByRole("row").find((r) => r.textContent?.includes("A.mkv"))!;
    expect(row).toHaveTextContent("cannot be used from that drive");
    expect(row).not.toHaveTextContent(/height sound|slow to open|built-in subtitle/);
  });
});
