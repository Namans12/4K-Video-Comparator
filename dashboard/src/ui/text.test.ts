import { describe, expect, it } from "vitest";
import { SuiteApiError } from "../suite/api";
import { calibrationError } from "../suite/calibration/messages";
import { friendlyApiSentence } from "../suite/messages";
import { exactBytesText, fileTitle, friendlyError, gbText, languageName, magnetTitle, plainReason, reasonSentence, sizeText } from "./text";

describe("magnetTitle", () => {
  it("uses the decoded dn name", () => {
    expect(magnetTitle("magnet:?xt=urn:btih:ABCDEF1234567890&dn=My.Movie_2020%201080p&tr=x", 0)).toBe("My Movie 2020 1080p");
  });
  it("M08: never cuts a long name, so the release group at the end stays", () => {
    const dn = "Spider-Man.Brand.New.Day.2026.2160p.iT.WEB-DL.DDP5.1.Atmos.H265.DV.HDR10+.MULTi.MP4-BTM";
    const t = magnetTitle(`magnet:?xt=urn:btih:abc&dn=${dn}`, 0);
    expect(t.length).toBeGreaterThan(80);
    expect(t.endsWith("MP4-BTM")).toBe(true);
    expect(t).not.toContain("\u2026");
    expect(magnetTitle(`magnet:?xt=urn:btih:abc&dn=${"a".repeat(200)}`, 0)).toBe("a".repeat(200));
  });
  it("keeps the dots in 7.1, H.265 and DDP5.1 but not the ones between words or in 2026.2160p", () => {
    const t = magnetTitle("magnet:?xt=urn:btih:abc&dn=Spider-Man.Brand.New.Day.2026.2160p.WEB-DL.DDP5.1.H.265-BTM", 0);
    expect(t).toContain("DDP5.1");
    expect(t).toContain("H.265");
    expect(t).toContain("Brand New Day 2026 2160p");
    expect(magnetTitle("magnet:?xt=urn:btih:abc&dn=Film.TrueHD.7.1.Atmos", 0)).toBe("Film TrueHD 7.1 Atmos");
  });
  it("falls back to Magnet N and the first 8 hash characters, never the link", () => {
    const t = magnetTitle("magnet:?xt=urn:btih:0123456789abcdef0123", 2);
    expect(t).toBe("Magnet 3 (01234567)");
    expect(t).not.toContain("magnet:");
  });
  it("copes with no hash", () => {
    expect(magnetTitle("magnet:?foo=bar", 0)).toBe("Magnet 1");
  });
});

describe("languageName", () => {
  it("turns a language code into its name and keeps unknown codes", () => {
    expect(languageName("eng")).toBe("English");
    expect(languageName("en")).toBe("English");
    expect(languageName("zz-not-a-code-at-all")).toBe("zz-not-a-code-at-all");
    expect(languageName("")).toBe("");
  });
});

describe("fileTitle", () => {
  it("shows just the file name", () => {
    expect(fileTitle("D:\\Films\\a.mkv", ["D:\\Films\\a.mkv", "D:\\Films\\b.mkv"])).toBe("a.mkv");
  });
  it("adds the parent folder when two names match", () => {
    const all = ["D:\\Films\\one\\a.mkv", "D:\\Films\\two\\a.mkv"];
    expect(fileTitle(all[0], all)).toBe("a.mkv (in one)");
    expect(fileTitle(all[1], all)).toBe("a.mkv (in two)");
  });
});

describe("sizeText", () => {
  it("A09: formats decimal GB, MB and unknown", () => {
    expect(sizeText(28_214_489_521)).toBe("28.2 GB");
    expect(sizeText(640_000_000)).toBe("640 MB");
    expect(sizeText(null)).toBe("unknown size");
  });
  it("A09: the same file reads the same in Compare and Analyze (decimal GB from the backend)", () => {
    expect(gbText(28.214489521)).toBe(sizeText(28_214_489_521));
    expect(gbText(13.687435930)).toBe("13.7 GB");
    expect(gbText(undefined)).toBe("unknown size");
  });
  it("A09: the exact bytes are written out for the details", () => {
    expect(exactBytesText(28_214_489_521)).toBe("28,214,489,521 bytes");
  });
});

describe("friendlyError", () => {
  const msg = (e: unknown) => friendlyError(e).message;
  it("maps statuses to plain sentences", () => {
    expect(msg(new SuiteApiError(0, ""))).toMatch(/not answering/);
    expect(msg(new TypeError("Failed to fetch"))).toMatch(/not answering/);
    expect(msg(new SuiteApiError(409, "x"))).toMatch(/busy/);
    expect(msg(new SuiteApiError(422, "x"))).toMatch(/not accepted/);
    expect(msg(new SuiteApiError(400, "x"))).toMatch(/not accepted/);
    expect(msg(new SuiteApiError(404, "x"))).toMatch(/no longer available/);
    expect(msg(new SuiteApiError(503, "x"))).toMatch(/not available right now/);
    expect(msg(new SuiteApiError(500, "x"))).toMatch(/Something went wrong/);
    expect(msg("weird")).toMatch(/Something went wrong/);
  });
  it("keeps the raw text in details only", () => {
    const r = friendlyError(new SuiteApiError(422, "field x"));
    expect(r.message).not.toContain("422");
    expect(r.details).toContain("HTTP 422");
    expect(friendlyError(null).details).toBeNull();
  });
});

describe("friendlyError for a typed path that does not exist", () => {
  it("names the missing file case plainly and keeps other 404s as they are", () => {
    expect(friendlyError(new SuiteApiError(404, "path not found")).message)
      .toBe("One of the files could not be found. Check the paths and try again.");
    expect(friendlyError(new SuiteApiError(404, "Path not found")).message)
      .toBe("One of the files could not be found. Check the paths and try again.");
    expect(friendlyError(new SuiteApiError(404, "run not found")).message)
      .toBe("That item is no longer available. Start a new comparison.");
    expect(friendlyError(new SuiteApiError(404, "")).message)
      .toBe("That item is no longer available. Start a new comparison.");
  });
});

describe("plainReason and reasonSentence", () => {
  it("replaces the old and handles the new backend wording", () => {
    expect(reasonSentence("could not be read")).toBe("The app could not read this file.");
    expect(reasonSentence("could not be probed")).toBe("The app could not read this file's details. It may be damaged or still downloading.");
    expect(reasonSentence("The app could not read this file.")).toBe("The app could not read this file.");
    expect(reasonSentence("The file changed while it was being read.")).toBe("The file changed while it was being read.");
    expect(plainReason("could not be read.")).toBe("The app could not read this file.");
  });
  it("makes any other reason one proper sentence", () => {
    expect(reasonSentence("no one is sharing this torrent")).toBe("No one is sharing this torrent.");
    expect(reasonSentence("Already a sentence.")).toBe("Already a sentence.");
    expect(reasonSentence(null)).toBe("The app could not read this version.");
    expect(reasonSentence("  ")).toBe("The app could not read this version.");
  });
});

describe("QA4: a missing file is named", () => {
  const NAMED = "The file Movie: B.mkv could not be found. Check the path and try again.";
  it("by its name when the app sent it, never by its folder", () => {
    expect(friendlyError(new SuiteApiError(404, "path not found: Movie: B.mkv")).message).toBe(NAMED);
    expect(friendlyApiSentence("Not found: path not found: Movie: B.mkv").message).toBe(NAMED);
    expect(friendlyApiSentence("Not found: path not found").message).toBe("One of the files could not be found. Check the paths and try again.");
  });
  it("calibration keeps its advice about the drive", () => {
    expect(calibrationError("Not found: path not found: B.mkv").message)
      .toBe("The file B.mkv could not be found. Please connect the drive that holds these files, then try again.");
    expect(calibrationError("Not found: path not found").message)
      .toBe("One of the files could not be found. Please connect the drive that holds these files, then try again.");
  });
});
