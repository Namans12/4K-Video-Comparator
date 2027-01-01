import { describe, expect, it } from "vitest";
import type { Issue } from "./types";
import { devicesDoc, scorePartialDoc, scoreRecord } from "./testing/fixtures";
import {
  AUDIO_NAMES, EVIDENCE_LEGEND_TEXT, EVIDENCE_MEANING, FS_NAMES, HDR_NOT_VERIFIED, PARTIAL_TEXT,
  basename, bestPlayerHeadline, deviceName, evidenceLabel, evidenceWord, foldIssues,
  formatCreditText, groupPlayback, issueLine, recordName, scoreText, sortIssues,
  confidenceWord, distinguishingNames, firstSentence, hdrWord, noLongDashes, ordinal, reportTitle,
  unverifiedNotice, usbLine, verdictLabel,
  bestHdrRank, bitrateLabel, blockingEvidence, checkBeforeKeeping, hdrBadge, hdrSummary, losslessTracks, losslessVerified, playbackLines, playerAudioBadge, playerLimits, plainLimitation, pictureLeanText, ruleText, sameRate, scanCoverage, sharedLimits, trackLines, hdrClaim,
} from "./verdict";

const issue = (code: string, severity: string, confidence = "official"): Issue => ({
  code, severity, confidence, message: code,
});

describe.each(["constructor", "toString", "__proto__", "hasOwnProperty"])("prototype-property input %s", (value) => {
  it("preserves an unknown verdict", () => {
    expect(verdictLabel(value)).toBe(value);
  });

  it("preserves an unknown device name", () => {
    expect(deviceName(value)).toBe(value);
  });

  it("preserves an unknown shown-as format", () => {
    expect(formatCreditText({ a: "A", b: "B", rule: "DYNAMIC_RANGE", shown_as: value,
      measured: [null, null], winner: null })).toBe(
      `Format credit not counted on this player: A vs B (DYNAMIC_RANGE; the winning format is shown as ${value}; no measured scores, so a tie)`,
    );
  });

  it("preserves an unknown USB file system", () => {
    const row = scoreRecord(0).playback["sony_bravia_8_ii/builtin_usb"];
    expect(usbLine({ ...row, usb_filesystem: value, usb_filesystem_source: null }))
      .toBe(`USB file system: ${value}`);
  });

  it("normalizes evidence before looking up the notice", () => {
    expect(evidenceWord(value)).toBe("unknown");
    expect(evidenceLabel(value)).toBe("evidence: unknown");
    expect(unverifiedNotice(value)).toBe("Unverified rules: at least one rule used has no information behind it (unknown evidence). Confirm it with your own playback test.");
  });

  it("does not inherit a best player for an unknown device", () => {
    const row = scoreRecord(0).playback["sony_bravia_8_ii/builtin_usb"];
    const record = { ...scoreRecord(0), playback: { [`${value}/player`]: row }, best_player: {} };
    const groups = groupPlayback(record, null);
    expect(groups[0].best).toBeNull();
    expect(groups[0].deviceLabel).toBe(value);
    expect(groups[0].players[0].playerLabel).toBe("player");
  });
});

describe("issue ordering and HDR folding", () => {
  it("uses fusion severity order, preserves ties and leaves the input untouched", () => {
    const input = [issue("a", "info"), issue("b", "odd"), issue("c", "veto"),
      issue("d", "risk"), issue("e", "warn"), issue("f", "info"), issue("g", "odd")];
    const before = [...input];
    expect(sortIssues(input).map((i) => i.code)).toEqual(["c", "e", "d", "a", "f", "b", "g"]);
    expect(input).toEqual(before);
    expect(sortIssues([])).toEqual([]);
  });

  it("folds the real Kodi HDR notes while retaining the other sorted issues", () => {
    const input = scoreRecord(0).playback["sony_bravia_8_ii/kodi"].issues;
    const before = structuredClone(input);
    const folded = foldIssues(input);
    expect(folded.hdrNote).toBe("HDR path not verified (inferred)");
    expect(folded.issues.map((i) => `${i.severity}:${i.code}`)).toEqual([
      "warn:no_audio_tracks", "info:video_codec_note", "info:container_note", "info:unverified_path",
    ]);
    expect(input).toEqual(before);
    expect(foldIssues(scoreRecord(0).playback["sony_bravia_8_ii/builtin_usb"].issues).hdrNote).toBeNull();
  });

  it("uses the weakest folded confidence and treats n/a as unknown", () => {
    expect(foldIssues([issue("hdr_uncertain", "info", "forum"),
      issue("hdr_uncertain", "info", "n/a")]).hdrNote).toBe("HDR path not verified (unknown)");
    expect(HDR_NOT_VERIFIED).toBe("HDR path not verified");
    expect(foldIssues([])).toEqual({ issues: [], hdrNote: null });
  });

  it("keeps higher-severity HDR issues and folds only info", () => {
    const warn = issue("hdr_uncertain", "warn", "forum");
    expect(foldIssues([warn, issue("hdr_uncertain", "info", "inferred")])).toEqual({
      issues: [warn], hdrNote: "HDR path not verified (inferred)",
    });
    expect(foldIssues([warn])).toEqual({ issues: [warn], hdrNote: null });
  });

  it("keeps n/a confidence in the CLI issue line", () => {
    expect(issueLine({ severity: "warn", confidence: "n/a", message: "the file has no audio track", code: "x" }))
      .toBe("[warn/n/a] the file has no audio track");
  });
});

describe("verdict and evidence wording", () => {
  it.each([
    ["PLAYS_WELL", "Plays well"], ["PLAYS_DEGRADED", "Plays with a loss"],
    ["RISKY", "May not play"], ["WONT_PLAY", "Will not play"], ["ODD", "ODD"],
  ])("labels verdict %s", (value, label) => expect(verdictLabel(value)).toBe(label));

  it.each(["official", "owner", "reviewed", "forum", "inferred", "unknown"])("preserves evidence %s", (word) => {
    expect(evidenceWord(word)).toBe(word);
    expect(evidenceLabel(word)).toBe(`evidence: ${word}`);
  });

  it.each([null, undefined, "rumour", 42, {}])("normalizes unknown evidence %j", (value) => {
    expect(evidenceWord(value)).toBe("unknown");
    expect(evidenceLabel(value)).toBe("evidence: unknown");
    expect(unverifiedNotice(value)).toBe("Unverified rules: at least one rule used has no information behind it (unknown evidence). Confirm it with your own playback test.");
  });

  it.each(["official", "owner", "reviewed"])("has no unverified notice for %s", (word) => {
    expect(unverifiedNotice(word)).toBeNull();
  });

  it.each([
    ["forum", "Unverified rules: this result rests on user reports (forum evidence). Confirm it with your own playback test."],
    ["inferred", "Unverified rules: this result rests on our deduction (inferred evidence). Confirm it with your own playback test."],
    ["unknown", "Unverified rules: at least one rule used has no information behind it (unknown evidence). Confirm it with your own playback test."],
  ])("shows the exact unverified notice for %s", (word, notice) => expect(unverifiedNotice(word)).toBe(notice));

  it("exports the verbatim evidence legend and meanings", () => {
    expect(EVIDENCE_LEGEND_TEXT).toBe("Evidence (weakest rule used): official = the maker's documentation; owner = tested by you; reviewed = a professional review; forum = user reports; inferred = our deduction; unknown = no information. A score range (for example 69-99) means the result is uncertain.");
    expect(EVIDENCE_MEANING).toEqual({ official: "the maker's documentation", owner: "tested by you",
      reviewed: "a professional review", forum: "user reports", inferred: "our deduction", unknown: "no information" });
  });
});

describe("score and format credit wording", () => {
  it.each([
    [58.0, [58, 58], "58"], [84.4, [69.2, 99], "84 (range 69-99)"],
    [70, undefined, "70"], [58.3, [58.1, 58.4], "58"], [70, [], "70"], [70, [1], "70"],
  ])("formats score %s with range %j", (score, range, text) => expect(scoreText(score, range)).toBe(text));

  it.each([
    [{ a: "A.mkv", b: "B.mkv", rule: "DYNAMIC_RANGE", shown_as: "hdr10", measured: [60, 70], winner: "B.mkv" },
      "Format credit not counted on this player: A.mkv vs B.mkv (DYNAMIC_RANGE; the winning format is shown as HDR10; measured picture 60.0 vs 70.0, B.mkv is ahead)"],
    [{ a: "A.mkv", b: "B.mkv", rule: "DYNAMIC_RANGE", shown_as: "hdr10", measured: [60, 60.6], winner: null },
      "Format credit not counted on this player: A.mkv vs B.mkv (DYNAMIC_RANGE; the winning format is shown as HDR10; measured picture 60.0 vs 60.6, a tie)"],
    [{ a: "A.mkv", b: "B.mkv", rule: "DV_QUALITY", shown_as: "sdr", measured: [null, 61], winner: null },
      "Format credit not counted on this player: A.mkv vs B.mkv (DV_QUALITY; the winning format is shown as SDR; no measured scores, so a tie)"],
  ])("explains removed format credit %j", (detail, text) => expect(formatCreditText(detail)).toBe(text));
});

describe("player, file and USB wording", () => {
  it("describes keeping, switching and having no playable player", () => {
    const best = scoreRecord(0).best_player!.sony_bravia_8_ii;
    expect(bestPlayerHeadline(best)).toBe("Keep the default player: Sony USB media player (built-in)");
    expect(bestPlayerHeadline({ ...best, switch: true, label: "Kodi on the TV (Dolby Vision compatibility mode on)" }))
      .toBe("Better player: Kodi on the TV (Dolby Vision compatibility mode on)");
    expect(bestPlayerHeadline({ ...best, verdict: "WONT_PLAY", switch: true })).toBe("No player on this device will play it");
    expect(deviceName("sony_bravia_8_ii")).toBe("Sony Bravia 8 II");
    expect(deviceName("x")).toBe("x");
  });

  it("describes the USB filesystem and its source", () => {
    const row = scoreRecord(0).playback["sony_bravia_8_ii/builtin_usb"];
    expect(usbLine({ ...row, usb_filesystem: null })).toBeNull();
    expect(usbLine({ ...row, usb_filesystem: "exfat", usb_filesystem_source: "settings" })).toBe("USB file system: exFAT (from your settings)");
    expect(usbLine({ ...row, usb_filesystem: "ntfs", usb_filesystem_source: "cli" })).toBe("USB file system: NTFS (chosen for this run)");
    expect(usbLine({ ...row, usb_filesystem: "odd", usb_filesystem_source: null })).toBe("USB file system: odd");
    expect(FS_NAMES).toEqual({ fat32: "FAT32", exfat: "exFAT", ntfs: "NTFS" });
    expect(AUDIO_NAMES).toEqual({ tv_speakers: "TV speakers", soundbar: "Soundbar", avr: "AV receiver" });
  });

  it("uses real names, Windows or POSIX basenames, and finally the record id", () => {
    expect(recordName(scoreRecord(0))).toBe("clip_a_crf18.mkv");
    expect(recordName(scorePartialDoc().records[0])).toBe("Movie.2160p.WEB-DL.DDP5.1.mkv");
    expect(basename("D:/a/b.mkv")).toBe("b.mkv");
    expect(basename("D:\\a\\b.mkv")).toBe("b.mkv");
    expect(recordName({ ...scoreRecord(0), source: { path: "" } })).toBe(scoreRecord(0).id);
    expect(PARTIAL_TEXT).toBe("Partial download: only part of the file was probed, so some facts are not verified.");
  });
});

describe("playback grouping", () => {
  const ids = ["sony_bravia_8_ii", "vivobook_pro_16x", "galaxy_tab_s9_ultra"];

  it("uses the fixed order (TV, laptop, tablet), labels, defaults and the best player", () => {
    const devices = devicesDoc();
    const groups = groupPlayback(scoreRecord(0), devices);
    expect(groups.map((g) => g.deviceId)).toEqual(ids);
    const sony = groups.find((g) => g.deviceId === "sony_bravia_8_ii")!;
    expect(sony.players.map((p) => p.playerId)).toEqual(["builtin_usb", "kodi", "just_player"]);
    expect(sony.players.map((p) => p.playerLabel)).toEqual(devices.devices.find((d) => d.id === sony.deviceId)!.players.map((p) => p.label));
    expect(sony.players.map((p) => p.isDefault)).toEqual([true, false, false]);
    expect(sony.best?.player).toBe("builtin_usb");
    expect(sony.players.map((p) => p.key)).toEqual(["sony_bravia_8_ii/builtin_usb", "sony_bravia_8_ii/kodi", "sony_bravia_8_ii/just_player"]);
  });

  it("uses key order and static device names without a devices document", () => {
    const groups = groupPlayback(scoreRecord(0), null);
    expect(groups.map((g) => g.deviceId)).toEqual(ids);
    const sony = groups.find((g) => g.deviceId === "sony_bravia_8_ii")!;
    expect(sony.deviceLabel).toBe("Sony Bravia 8 II");
    expect(sony.players[0].playerLabel).toBe("builtin_usb");
    expect(sony.players.every((p) => !p.isDefault)).toBe(true);
  });

  it("accepts empty or missing best_player", () => {
    const record = scoreRecord(0);
    record.best_player = {};
    expect(groupPlayback(record, devicesDoc()).every((g) => g.best === null)).toBe(true);
    delete record.best_player;
    expect(groupPlayback(record, devicesDoc()).every((g) => g.best === null)).toBe(true);
  });
});

describe("answer card wording", () => {
  it("turns the gap between first and second into a word, never a number", () => {
    expect(confidenceWord(55.9, 44.1)).toBe("near tie");
    expect(confidenceWord(57, 43)).toBe("near tie");
    expect(confidenceWord(57.5, 42.5)).toBe("slight edge");
    expect(confidenceWord(70, 30)).toBe("slight edge");
    expect(confidenceWord(70.5, 29.5)).toBe("clear win");
    expect(confidenceWord(75, null)).toBeNull();
  });
  it("writes places, HDR names and one plain sentence", () => {
    expect([1, 2, 3, 4, 11, 12, 13, 21, 22].map(ordinal)).toEqual(["1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "22nd"]);
    expect(hdrWord("dolby_vision")).toBe("Dolby Vision");
    expect(hdrWord("HDR10+")).toBe("HDR10+");
    expect(hdrWord("hdr10")).toBe("HDR10");
    expect(hdrWord("weird")).toBe("weird");
    expect(firstSentence("It plays well. It has more. Third.")).toBe("It plays well.");
    expect(firstSentence("No full stop here")).toBe("No full stop here.");
    expect(firstSentence("It is good \u2014 really good.")).toBe("It is good, really good.");
    expect(noLongDashes("a \u2013 b")).toBe("a, b");
  });
  it("shortens two long release names to what tells them apart and keeps short names whole", () => {
    expect(distinguishingNames("BYNDR.mkv", "Ben The Men.mp4")).toEqual(["BYNDR.mkv", "Ben The Men.mp4"]);
    expect(distinguishingNames("Obsession 2025 UHD BluRay Remux BTM", "Obsession 2025 UHD BluRay Remux TRB")).toEqual(["BTM", "TRB"]);
    expect(distinguishingNames("Same Long Name Here", "Same Long Name Here")).toEqual(["Same Long Name Here", "Same Long Name Here"]);
  });
  it("builds a report title from the version names and leaves other names alone", () => {
    expect(reportTitle("BYNDR_vs_Ben_The_Men_accurate_f5fe396524.html", ["BYNDR.mkv", "Ben The Men.mp4"])).toBe("BYNDR.mkv vs Ben The Men.mp4");
    expect(reportTitle("A_vs_B_accurate_f5fe396524.json", [])).toBe("A vs B");
    expect(reportTitle("summary.json", ["A.mkv"])).toBe("summary.json");
  });
});

describe("A02: a report title never maps both sides to one version", () => {
  const NAMES = [
    "Spider-Man.Brand.New.Day.2026.2160p.iT.WEB-DL.DDP5.1.Atmos.DV.HDR.H.265-BYNDR.mkv",
    "Spider-Man.Brand.New.Day.2026.2160p.iT.WEB-DL.DV.HDR10+[Ben The Men].mp4",
    "Spider-Man.Brand.New.Day.2026.2160p.WEB.h265-ETHEL.mkv",
  ];
  it("the shared 30 character stem is ambiguous, so the plain stems are shown, not the same version twice", () => {
    const title = reportTitle("Spider-Man.Brand.New.Day.2026_vs_Spider-Man.Brand.New.Day.2026_accurate_ab12cd34ef.json", NAMES);
    const [x, y] = title.split(" vs ");
    expect(x).toBeTruthy();
    expect(title).not.toContain("BYNDR vs BYNDR");
    expect(x === y).toBe(true);                    // honest: the old report only knows the stem; the pair field carries the real names
    expect(title).not.toContain(NAMES[0]);
  });
  it("keeps the report's own order when the names are told apart", () => {
    expect(reportTitle("BYNDR_vs_Ben_The_Men_accurate_f5fe396524.json", ["BYNDR.mkv", "Ben The Men.mp4"])).toBe("BYNDR.mkv vs Ben The Men.mp4");
    expect(reportTitle("Ben_The_Men_vs_BYNDR_accurate_f5fe396524.json", ["BYNDR.mkv", "Ben The Men.mp4"])).toBe("Ben The Men.mp4 vs BYNDR.mkv");
  });
  it("keeps the END of long names (the release group), not the start", () => {
    const [x, y] = distinguishingNames(NAMES[0], NAMES[2]);
    expect(x).toContain("BYNDR");
    expect(y).toContain("ETHEL");
  });
});

describe("A05 and D3: what a player limits (one shared helper)", () => {
  const record = { subtitles: Array.from({ length: 39 }, () => ({ format: "pgs" })) };
  const issue = (code: string, severity = "warn", rule = "") => ({ code, severity, message: "x", confidence: "forum", rule });
  it("lists subtitles, the Atmos bed, unverified HDR and storage in plain sentences", () => {
    const limits = playerLimits({
      issues: [issue("fat32_limit", "info", "filesystem"), issue("no_usable_subtitles"), issue("many_subtitle_tracks"), issue("hdr_uncertain", "info", "hdr_map.dv_p8_1")],
      effectiveAudio: "EAC3 6ch (Atmos bed only)", effectiveHdr: "Dolby Vision", record,
    });
    expect(limits).toEqual([
      "The file is over 4 GB and your USB drive format is not chosen, so it will play only from an exFAT or NTFS drive",
      "Its 39 built-in subtitle tracks will not show on this player",
      "Atmos plays without its height sound",
      "It has 39 subtitle tracks, more than this player was tested with",
      "Not confirmed that Dolby Vision shows on this player",
    ]);
    expect(checkBeforeKeeping(limits.slice(1, 3))).toBe("Check before keeping: Its 39 built-in subtitle tracks will not show on this player. Atmos plays without its height sound.");
  });
  it("says HDR is not confirmed, never for SDR, and nothing when there is nothing to check", () => {
    expect(playerLimits({ issues: [issue("hdr_uncertain", "info")], effectiveHdr: "HDR10 (Dolby Vision layer ignored)" })).toEqual(["Not confirmed that HDR10 shows on this player"]);
    expect(playerLimits({ issues: [issue("unverified_path", "info", "hdr_map.sdr")], effectiveHdr: "SDR" })).toEqual([]);
    expect(playerLimits({ issues: [issue("unverified_path", "info", "video_codecs.h264")], effectiveHdr: "Dolby Vision" })).toEqual([]);
    expect(playerLimits({})).toEqual([]);
    expect(checkBeforeKeeping([])).toBeNull();
  });
  it("a Full row without an issue list still reports the Atmos bed from its sound words", () => {
    expect(playerLimits({ effectiveAudio: "EAC3 6ch (Atmos bed only)" })).toEqual(["Atmos plays without its height sound"]);
  });
  it("shows the sound a player gives, not the one the file holds", () => {
    expect(playerAudioBadge("EAC3 6ch (Atmos bed only)")).toBe("Atmos bed only");
    expect(playerAudioBadge("EAC3 Atmos 6ch")).toBe("Atmos");
    expect(playerAudioBadge("AC3 6ch")).toBeNull();
    expect(playerAudioBadge(null)).toBeNull();
  });
});

describe("A08 and D4: a blocked file", () => {
  const veto = { code: "fat32_limit", severity: "veto", message: "the file is over 4 GB and the USB drive is FAT32", confidence: "official" };
  it("has no score and no picture, only the reason", () => {
    expect(playbackLines({ verdict: "WONT_PLAY", score: 84, effective_hdr: "Dolby Vision", issues: [veto] }))
      .toEqual({ score: null, seen: "Nothing: it will not play (the file is over 4 GB and the USB drive is FAT32)" });
    expect(playbackLines({ verdict: "WONT_PLAY", score: 84 })).toEqual({ score: null, seen: "Nothing: it will not play" });
    expect(playbackLines({ verdict: "PLAYS_WELL", score: 94, effective_hdr: "Dolby Vision", effective_audio: null }))
      .toEqual({ score: "94", seen: "You will see: Dolby Vision; audio: none" });
  });
  it("shows the confidence of the blocking rule, and the weakest-rule evidence for everything else", () => {
    expect(blockingEvidence("WONT_PLAY", "inferred", [veto, { code: "x", severity: "info", message: "m", confidence: "inferred" }])).toBe("official");
    expect(blockingEvidence("WONT_PLAY", "inferred", [])).toBe("inferred");
    expect(blockingEvidence("PLAYS_WELL", "inferred", [veto])).toBe("inferred");
  });
});

describe("M02, D5 and M10: plain comparisons", () => {
  it("treats rates within 2% as equal", () => {
    expect(sameRate(24211, 24200)).toBe(true);
    expect(sameRate(30000, 24200)).toBe(false);
    expect(sameRate(100, 102)).toBe(true);
    expect(sameRate(100, 103)).toBe(false);
  });
  it("ranks HDR by its best format", () => {
    expect(bestHdrRank(["dolby_vision"])).toBeGreaterThan(bestHdrRank(["hdr10", "hdr10plus"]));
    expect(bestHdrRank(["hdr10", "hdr10plus"])).toBeGreaterThan(bestHdrRank(["hdr10"]));
    expect(bestHdrRank([])).toBe(-1);
  });
  it("turns engine codes into plain phrases, never a raw key", () => {
    expect(plainLimitation("unknown lossless_audio")).toBe("not known whether any sound track is lossless");
    expect(plainLimitation("unknown hdr")).toBe("HDR type not confirmed");
    expect(plainLimitation("unknown width")).toBe("picture size could not be read");
    expect(plainLimitation("unknown bitrate")).toBe("bitrate not known");
    expect(plainLimitation("unknown some_new_key")).toBe("some new key not known");
    expect(plainLimitation("Partial read")).toBe("Partial read");
  });
  it("names lossless tracks by codec and language", () => {
    const named = losslessTracks({ audio: [{ codec: "truehd", lang: "eng", lossless: true }, { codec: "ac3", lang: "fra", lossless: false }] }, (c) => (c === "eng" ? "English" : c));
    expect(named).toEqual(["TrueHD, English"]);
    expect(losslessTracks({ audio: [{ codec: "ac3", lossless: false }] }, (c) => c)).toEqual([]);
  });
  it("calls PCM sound uncompressed, not by its raw name", () => {
    const lines = trackLines({ audio: [{ codec: "pcm_s16le", lang: "eng", channels: 6, channels_label: "5.1", lossless: true }] }, () => "English");
    expect(lines.map((l) => l.text)).toEqual(["Uncompressed 5.1, English"]);
  });
});

describe("FD review fixes: bitrate source, partial SDR, engine codes", () => {
  it("M-1: a bitrate is labelled by where the engine got it", () => {
    const rec = (source: string | undefined) => ({ video: { bitrate_kbps: 24208, ...(source ? { bitrate_source: source } : {}) } });
    expect(bitrateLabel(rec("stream"))).toEqual({ text: "24,208 kb/s (from the video track)", estimated: false });
    expect(bitrateLabel(rec("container_minus_audio"))).toEqual({ text: "about 24,208 kb/s (estimated: file total minus audio)", estimated: true });
    expect(bitrateLabel(rec(undefined))?.estimated).toBe(true);
    expect(bitrateLabel({ video: { bitrate_kbps: null, bitrate_source: "unknown" } })).toBeNull();
  });
  it("M-2: a partial file read as SDR is SDR; an unread or unknown transfer stays not known", () => {
    const partialRec = (transfer?: string) => ({
      source: { partial: true, probe_coverage: "head" }, hdr: { formats: [] },
      video: { codec: "h264", ...(transfer ? { color_transfer: transfer } : {}) },
    });
    expect(hdrSummary(partialRec("bt709"))).toBe("SDR");
    expect(hdrBadge(partialRec("bt709"))).toBe("SDR");
    expect(hdrSummary(partialRec("unknown"))).toBe("not known");
    expect(hdrSummary(partialRec())).toBe("not known");
    expect(hdrSummary({ ...partialRec("smpte2084") })).toBe("not known");
  });
  it("L-5: the engine's will-not-play note is plain words", () => {
    expect(plainLimitation("WONT_PLAY: excluded from playable recommendations")).toBe("will not play on this player, so it is left out of the order");
  });
});

describe("R3 A05, M05, A08: one derivation for the limits of a player", () => {
  const record = { subtitles: Array.from({ length: 39 }, () => ({ format: "pgs" })) };
  const issue = (code: string, severity = "warn", rule = "") => ({ code, severity, message: "the drive is FAT32", confidence: "forum", rule });
  const four = [issue("fat32_limit", "info", "filesystem"), issue("no_usable_subtitles"), issue("many_subtitle_tracks"), issue("hdr_uncertain", "info", "hdr_map.dv_p8_1")];

  it("playerLimits never drops the unverified HDR sentence", () => {
    const limits = playerLimits({ issues: four, effectiveAudio: "EAC3 6ch (Atmos bed only)", effectiveHdr: "Dolby Vision", record });
    expect(limits).toHaveLength(5);
    expect(limits).toContain("Not confirmed that Dolby Vision shows on this player");
  });
  it("explains the HDR10 fallback only when the file carries an HDR10 layer", () => {
    const withBase = playerLimits({ issues: four, effectiveHdr: "Dolby Vision", record: { hdr: { formats: ["dolby_vision", "hdr10"] } } });
    expect(withBase).toContain("If it does not, the HDR10 picture in the file shows instead");
    const without = playerLimits({ issues: four, effectiveHdr: "Dolby Vision", record: { hdr: { formats: ["dolby_vision"] } } });
    expect(without.join(" ")).not.toContain("HDR10 picture");
  });
  it("the audio route changes the Atmos advice", () => {
    const base = { effectiveAudio: "EAC3 6ch (Atmos bed only)" };
    const tv = playerLimits({ ...base, audioOutput: "tv_speakers" });
    const bar = playerLimits({ ...base, audioOutput: "soundbar" });
    expect(tv).toHaveLength(1);
    expect(bar).toHaveLength(1);
    expect(tv[0]).not.toBe(bar[0]);
    expect(tv[0]).toMatch(/TV speakers/);
    expect(bar[0]).toMatch(/soundbar/);
  });
  it("the language you chose is named in the missing-language advice", () => {
    expect(playerLimits({ issues: [issue("audio_language_mismatch")], language: "French" })).toEqual(["No French sound track plays on this player"]);
  });
  it("a blocked file lists only its blocking reason", () => {
    const limits = playerLimits({
      verdict: "WONT_PLAY", issues: [issue("fat32_limit", "veto", "filesystem"), issue("no_usable_subtitles"), issue("many_subtitle_tracks")],
      effectiveAudio: "EAC3 6ch (Atmos bed only)", effectiveHdr: "Dolby Vision", record,
    });
    expect(limits).toEqual(["The file is over 4 GB and the USB drive is FAT32, so it cannot be used from that drive"]);
  });
  it("sharedLimits puts a sentence in the shared line only when every version has it", () => {
    const out = sharedLimits([
      { name: "A", limits: ["Same", "Its 39 subtitles", "Only A"] },
      { name: "B", limits: ["Same", "Its 44 subtitles"] },
    ]);
    expect(out.shared).toEqual(["Same"]);
    expect(out.each).toEqual([{ name: "A", limits: ["Its 39 subtitles", "Only A"] }, { name: "B", limits: ["Its 44 subtitles"] }]);
    expect(sharedLimits([{ name: "A", limits: ["x"] }])).toEqual({ shared: ["x"], each: [] });
    expect(sharedLimits([{ name: "A", limits: ["x"] }, { name: "B", limits: [] }]).shared).toEqual([]);
  });
  it("hdrClaim is firm only when nothing about the picture path is in doubt", () => {
    expect(hdrClaim({ verdict: "PLAYS_WELL", hdr: "Dolby Vision", issues: [] })).toEqual({ shown: "Dolby Vision", confirmed: true });
    expect(hdrClaim({ verdict: "PLAYS_WELL", hdr: "Dolby Vision", issues: [issue("hdr_uncertain", "info", "hdr_map.dv_p8_1")] })).toEqual({ shown: "Dolby Vision", confirmed: false });
    expect(hdrClaim({ verdict: "PLAYS_WELL", hdr: "SDR", issues: [] })).toEqual({ shown: null, confirmed: true });
    expect(hdrClaim({ verdict: "WONT_PLAY", hdr: "Dolby Vision", issues: [] })).toEqual({ shown: null, confirmed: true });
  });
});

describe("QA3 D2: sound tracks, sample sizes and rule words", () => {
  const lang = (c: string) => (c === "eng" ? "English" : c);
  it("describes tracks by codec and profile, layout and language, and counts identical ones", () => {
    const record = { source: { probe_coverage: "full" }, audio: [
      { codec: "truehd", lang: "eng", channels: 8, lossless: true },
      ...[1, 2, 3].map(() => ({ codec: "dts", profile: "DTS-HD MA", lang: "", channels_label: "7.1", lossless: true })),
      { codec: "dts", profile: "DTS", lang: "eng", channels: 6, lossless: false },
    ] };
    expect(trackLines(record, lang).map((t) => t.line)).toEqual([
      "TrueHD 8 channels, English, lossless", "DTS-HD MA 7.1, language not labelled, lossless (3 tracks)", "DTS 6 channels, English",
    ]);
    expect(losslessTracks(record, lang)).toEqual(["TrueHD 8 channels, English", "DTS-HD MA 7.1, language not labelled"]);
  });
  it("words a lossless flag as a fact only when the whole file was read", () => {
    const audio = [{ codec: "truehd", lang: "eng", lossless: true }];
    expect(losslessVerified({ source: { probe_coverage: "full" }, audio })).toBe(true);
    expect(losslessVerified({ source: { probe_coverage: "head" }, audio })).toBe(false);
    expect(trackLines({ source: { probe_coverage: "head_tail" }, audio }, lang)[0].line).toBe("TrueHD, English, listed as lossless in the file header (not verified)");
  });
  it("reads the sample sizes, and says not recorded for an older record", () => {
    expect(scanCoverage({ hdr: {} })).toEqual(["Dolby Vision and HDR10+ sample sizes: not recorded"]);
    expect(scanCoverage({ hdr: { dolby_vision: { stop_reason: "not_read", frames_scanned: null }, hdr10plus: { stop_reason: "first_frames_only", frames_scanned: null } } }))
      .toEqual(["Dolby Vision: could not be read", "HDR10+: only a few frames at the start were checked, not the whole film"]);
  });
  it("turns the engine's rule and picture lean into plain words", () => {
    expect(ruleText("CONTAINER: MKV > MP4")).toBe("MKV is preferred over MP4");
    expect(ruleText("BIT_DEPTH: 10-bit > 8-bit")).toBe("10-bit is preferred over 8-bit");
    expect(ruleText("BITRATE: 9000 > 7000")).toBe("it has the higher bitrate (9,000 over 7,000 kb/s)");
    expect(ruleText("AUDIO_QUALITY")).toBe("its sound is better");
    expect(ruleText("LENGTH: LONGER > SHORTER")).toBe("it is the longer one");
    expect(ruleText(null)).toBe("a preference rule applied");
    expect(pictureLeanText("same", "A")).toBe("the pictures measure the same");
    expect(pictureLeanText("B", "A")).toBe("although the measured pictures leaned to B (the picture check counts were not recorded)");
    expect(pictureLeanText(undefined, "A")).toBe("the measured picture result was not recorded");
  });
});
