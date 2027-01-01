import { describe, expect, it } from "vitest";
import { shortNames } from "./names";

describe("shortNames", () => {
  it("keeps the part that tells local files apart and the file type", () => {
    expect(shortNames([
      "Spider-Man.Brand.New.Day.2026.2160p.WEB-DL.Ben.The.Men.mp4",
      "Spider-Man.Brand.New.Day.2026.2160p.WEB-DL.BYNDR.mkv",
    ])).toEqual(["Ben The Men (MP4)", "BYNDR (MKV)"]);
  });
  it("shows the release group of a magnet", () => {
    expect(shortNames(["Obsession 2025 UHD BluRay Remux BTM", "Obsession 2025 UHD BluRay Remux TRB"])).toEqual(["BTM", "TRB"]);
  });
  it("uses the release group of files", () => {
    expect(shortNames([
      "Spider-Man.Brand.New.Day.2026.2160p.iT.WEB-DL.DDP5.1.Atmos.DV.HDR.H.265-BYNDR.mkv",
      "Spider-Man.Brand.New.Day.2026.2160p.iT.WEB-DL.DV.HDR10+[Ben The Men].mp4",
      "Spider-Man.Brand.New.Day.2026.2160p.WEB.h265-ETHEL.mkv",
    ])).toEqual(["BYNDR (MKV)", "Ben The Men (MP4)", "ETHEL (MKV)"]);
  });
  it("uses the release group of magnet titles", () => {
    expect(shortNames([
      "Obsession 2025 2026 2160p UHD BluRay Remux DV P7 HDR MULTi TrueHD Atmos H265-BTM",
      "Obsession 2025 iNTERNAL UHD BluRay 2160p TrueHD Atmos 7.1 DV HDR10 x265-TRB",
      "Obsesja / Obsession (2026) [MULTi] [2160p] [DV] [HDR10] [WEB-DL] [H.265-KiT]",
    ])).toEqual(["BTM", "TRB", "KiT"]);
  });
  it("keeps a shared release group and adds what sets each version apart (M08)", () => {
    const out = shortNames(["Obsession 2025 UHD Remux DV H265-BTM", "Obsession 2025 UHD WEB HDR10 x265-BTM"]);
    expect(out).toEqual(["BTM Remux DV H265", "BTM WEB HDR10 x265"]);
  });
  it("M08: the six untruncated magnet names give six different short names that keep the end of the name", () => {
    const base = "Spider-Man Brand New Day 2026 2160p";
    const six = [
      `${base} iT WEB-DL DDP5.1 Atmos DV HDR H.265-BYNDR`,
      `${base} WEB h265-ETHEL`,
      `${base} UHD BluRay Remux TrueHD Atmos 7.1 DV HDR10 H.265-TGA`,
      `${base} WEB-DL DDP5.1 Atmos H.265 DV HDR10+ H265-XEBEC`,
      `${base} iT WEB-DL DDP5.1 Atmos DV HDR10+ H265 MP4-BTM`,
      `${base} MULTi iT WEB-DL DDP5.1 Atmos DV HDR10+ H265 MP4-BTM`,
    ];
    const out = shortNames(six);
    expect(new Set(out).size).toBe(6);
    expect(out[0]).toContain("BYNDR");
    expect(out[1]).toContain("ETHEL");
    expect(out[2]).toContain("TGA");
    expect(out[3]).toContain("XEBEC");
    expect(out[4]).toBe("BTM");
    expect(out[5]).toBe("BTM MULTi");
    expect(out.join(" ")).not.toMatch(/Spider|Brand|2160p/);
  });
  it("M08: with no release group the LAST distinguishing words are kept, not the first", () => {
    const out = shortNames(["Film Title 2021 1080p WEB DL AAC x264 Extended Cut", "Film Title 2021 1080p WEB DL AAC x264 Directors Edition"]);
    expect(out[0]).toMatch(/Extended Cut$/);
    expect(out[1]).toMatch(/Directors Edition$/);
  });
  it("keeps short names and a single name whole", () => {
    expect(shortNames(["A.mkv", "B.mkv"])).toEqual(["A.mkv", "B.mkv"]);
    expect(shortNames(["Spider-Man.Brand.New.Day.2026.mkv"])).toEqual(["Spider-Man.Brand.New.Day.2026.mkv"]);
  });
  it("falls back to the full name with a number when nothing tells the names apart", () => {
    const same = "Same Long Name Here Again";
    expect(shortNames([same, same])).toEqual([`${same} (version 1)`, `${same} (version 2)`]);
  });
  it("QA4 R1: names that differ only in capitals are told apart by folder, and by file type when that differs", () => {
    expect(shortNames(["Movie.mkv (in Blu-ray)", "movie.mkv (in Web)"])).toEqual(["Movie.mkv (in Blu-ray)", "movie.mkv (in Web)"]);
    expect(shortNames(["Movie.mkv", "movie.mp4"])).toEqual(["Movie.mkv", "movie.mp4"]);
    const long = "Some.Long.Name.2026.2160p.WEB.h265-GRP";
    expect(shortNames([`${long}.mkv (in One)`, `${long.toLowerCase()}.mkv (in Two)`, `${long}.mp4`]).map((x) => x.toLowerCase()))
      .toEqual(["grp (mkv) (in one)", "grp (mkv) (in two)", "grp (mp4)"]);
  });
  it("never takes a source or format tag as a release group", () => {
    expect(shortNames([
      "Movie.Name.2160p.WEB-DL.mkv", "Movie.Name.2160p.BluRay.Remux.mkv",
    ])).toEqual(["WEB DL (MKV)", "BluRay Remux (MKV)"]);
    expect(shortNames(["Film.Title.2021.1080p.BD-Rip.mkv", "Film.Title.2021.1080p.WEB.mkv"]).join("|")).not.toMatch(/^Rip|\|Rip/);
  });
  it("SHORT-NAMES: a hyphen or a bracket around the sound list does not hide the release group", () => {
    expect(shortNames([
      "Scene.2026.ColorGrade.1080p.10bit.DS4K.NF.WEBRip.[DDP5.1-Hindi+DDP5.1-Tamil].ESub.HEVC-The.PunisheR.mkv",
      "Scene (2026) 1080p 10bit DS4K NF WEBRip x265 HEVC [Hindi DDP 5.1 + Tamil DDP 5.1] ESub - BunnyJMB.mkv",
    ])).toEqual(["The PunisheR (MKV)", "BunnyJMB (MKV)"]);
  });
  it.each([
    ["Film.2026.1080p.WEB.Hindi.x264.mkv", "Film.2026.1080p.WEB.Tamil.x264.mkv"],
    ["Film.2026.1080p.WEB-DL.x264.mkv", "Film.2026.720p.WEB-DL.x265.mkv"],
    ["Film.2026.1080p.WEB.x265.[Hindi + English].mkv", "Film.2026.1080p.WEB.x265.[Dual Audio].mkv"],
    ["Film.2026.1080p.WEB.[AAC-Hindi].mkv", "Film.2026.1080p.WEB.[DDP 5.1].mkv"],
    ["Film.2026.1080p.BluRay.DTS-X.7.1.mkv", "Film.2026.1080p.BluRay.TrueHD.Atmos.mkv"],
    ["Film.2026.1080p.WEB.x265-Tamil.mkv", "Film.2026.1080p.WEB.x265 - Dual Audio.mkv"],
  ])("SHORT-NAMES: only a language, codec, resolution or sound is no short name: %s", (a, b) => {
    expect(shortNames([a, b])).toEqual([a, b]);
  });
  it("SHORT-NAMES: never half a bracket", () => {
    expect(shortNames(["Film 2026 (Hindi 5.1 Remastered Print) 1080p.mkv", "Film 2026 (Hindi 5.1 Old) 1080p.mkv"]))
      .toEqual(["Remastered Print (MKV)", "Old (MKV)"]);
    expect(shortNames(["Film 2026 1080p [Hindi + Tamil Old Cut] AAA BBB CCC.mkv", "Film 2026 1080p Other.mkv"])[0]).toBe("Tamil Old Cut AAA BBB CCC (MKV)");
    expect(shortNames(["Film 2026 1080p [MULTi] Old.mkv", "Film 2026 1080p Other.mkv"])[0]).toBe("[MULTi] Old (MKV)");
  });
  it("SHORT-NAMES: words after a hyphen in the title are not a release group", () => {
    expect(shortNames(["The.Amazing.New.Spider-Man.Extended.mkv", "The.Amazing.New.Spider-Man.Theatrical.mkv"])).toEqual(["Extended (MKV)", "Theatrical (MKV)"]);
    expect(shortNames(["Film Title 2021 - Directors Cut 1080p.mkv", "Film Title 2021 - Extended 1080p.mkv"])).toEqual(["Directors Cut (MKV)", "Extended (MKV)"]);
  });
  it.each([
    ["X-Men.mkv", "X-Men.Extended.mkv"],
    ["Ex-Machina.mkv", "Ex-Machina.Extended.mkv"],
  ])("M1: a short hyphenated title keeps its full name: %s", (a, b) => {
    expect(shortNames([a, b])).toEqual([a, b]);
  });
  it("M1: a longer hyphenated title reads as it did before", () => {
    expect(shortNames(["X-Men.First.Class.mkv", "X-Men.mkv"])).toEqual(["First Class (MKV)", "X-Men.mkv"]);
    expect(shortNames(["X-Men.First.Class.mkv", "Other.mkv"])).toEqual(["X Men First Class (MKV)", "Other.mkv"]);
  });
  it("M1: a title word like X before the hyphen is no format word, however long the title", () => {
    expect(shortNames(["The.New.Epic.X-Men.Extended.mkv", "The.New.Epic.X-Men.Theatrical.mkv"])).toEqual(["Extended (MKV)", "Theatrical (MKV)"]);
  });
  it.each([
    ["Film.2026.1080p.WEB.H-264.mkv", "Film.2026.1080p.WEB.H-265.mkv"],
    ["Film.2026.1080p.WEB.x265.10-bit.mkv", "Film.2026.1080p.WEB.x265.8-bit.mkv"],
    ["Film.2026.BluRay.x265.1920x1080.mkv", "Film.2026.BluRay.x265.3840x2160.mkv"],
    ["Film.2026.1080p.BluRay.VC-1.mkv", "Film.2026.1080p.BluRay.AVC.mkv"],
    ["Film.2026.1080p.WEB.E-AC-3.mkv", "Film.2026.1080p.WEB.AAC.mkv"],
    ["Film.2026.1080p.WEB.English.Subbed.mkv", "Film.2026.1080p.WEB.Hindi.640Kbps.mkv"],
    ["Film.2026.1080p.WEB.Deutsch.mkv", "Film.2026.1080p.WEB.Fran\u00e7ais.mkv"],
  ])("M2: these say only what is in the file, so they are no short name: %s", (a, b) => {
    expect(shortNames([a, b])).toEqual([a, b]);
  });
  it("never takes the second half of a hyphenated title word as a release group", () => {
    const out = shortNames(["Spider-Man.mkv", "Spider-Man.Extended.mkv"]);
    expect(out).toEqual(["Spider-Man.mkv", "Spider-Man.Extended.mkv"]);
    expect(out.some((n) => n.startsWith("Man"))).toBe(false);
  });
});

describe("names of the owner's own files (2026-12-28)", () => {
  const troy = [
    "1. Troy- 2004 Directors Cut.mkv",
    "2. Troy - Director's Cut (2004) UpScaled 2160p H265 10 bit DV HDR10+ ita eng AC3 5.1 sub ita eng NUita-Licdom.mkv",
    "5. Troy.Director's.Cut.2004.Bluray.1080P.AV1.OPUS.5.1-DECK.mkv",
  ];
  const heat = [
    "Heat (1995) (2160p BluRay x265 10bit HDR Tigole).mkv",
    "Heat 1995 REPACK Directors Definitive Edition 4K REMASTERED 1080p BluRay x265-YAWNTiC.mkv",
    "Heat (1995) (1080p BluRay x265 10bit Tigole).mkv",
    "Heat 1995 Directors Cut Remastered BluRay 1080p HEVC x265 5.1 BONE.mkv",
  ];
  it("shows a short numbered name as it is", () => {
    expect(shortNames(troy.slice(0, 2))).toEqual(["1. Troy- 2004 Directors Cut.mkv", "Licdom (MKV)"]);
    expect(shortNames(troy)).toEqual(["1. Troy- 2004 Directors Cut.mkv", "Licdom (MKV)", "DECK (MKV)"]);
  });
  it("takes the maker out of a closing bracket", () => {
    expect(shortNames(heat.slice(0, 2))).toEqual(["Tigole (MKV)", "YAWNTiC (MKV)"]);
    expect(shortNames(heat)).toEqual(["Tigole 2160p HDR (MKV)", "YAWNTiC (MKV)", "Tigole 1080p (MKV)", "Remastered 1080p HEVC 5.1 BONE (MKV)"]);
  });
  it("does not take a film version or a language for a maker", () => {
    expect(shortNames(["Film (2020) (1080p BluRay x265 Hindi).mkv", "Film (2020) (2160p BluRay x265 Extended).mkv"]).join(" ")).not.toMatch(/^Hindi \(MKV\)/);
    expect(shortNames(["Film (2020) (1080p BluRay x265 Extended).mkv", "Film (2020) (2160p BluRay x265 Extended).mkv"])[0]).toContain("1080p");
  });

  it("keeps an episode range and Blu-ray whole", () => {
    expect(shortNames(["The.Office.US.S03E01-E02.mkv", "The.Office.US.S03E02.mkv"])).toEqual(["S03E01-E02 (MKV)", "S03E02 (MKV)"]);
    expect(shortNames(["Sholay (1975) Hindi Blu-ray.mkv", "Sholay (1975) Hindi WEB-DL.mkv"])).toEqual(["Blu-ray (MKV)", "WEB DL (MKV)"]);
    expect(shortNames(["Twin.Peaks.S01E01-E02.1080p.WEB.H264-NTb.mkv", "Twin.Peaks.S01E01-E02.720p.WEB.H264-KiT.mkv"])).toEqual(["NTb (MKV)", "KiT (MKV)"]);
  });

  it("shows a made file without a second pair of brackets", () => {
    expect(shortNames(["Troy - Director's Cut (2004) (Best of both).mkv", "5. Troy.Director's.Cut.2004.Bluray.1080P.AV1.OPUS.5.1-DECK.mkv"]))
      .toEqual(["Best of both (MKV)", "DECK (MKV)"]);
  });
});
