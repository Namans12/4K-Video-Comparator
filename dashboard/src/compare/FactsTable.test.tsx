import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { FactsTable } from "./FactsTable";
import { asRunDetail } from "./types";
import { localFullBoth, magnetQuickOverall } from "./testing/fixtures";
import type { ScoreRecord } from "../suite/types";

const factsOf = (detail: unknown) => asRunDetail(detail).result!.facts as unknown as ScoreRecord[];

describe("FactsTable", () => {
  it("puts the frozen facts of every version in one row each, without scores", () => {
    const records = factsOf(localFullBoth());
    (records[0] as unknown as { video: Record<string, unknown> }).video.bitrate_source = "stream";
    render(<FactsTable records={records} />);
    const table = screen.getByRole("table", { name: "File details of every version" });
    const headers = within(table).getAllByRole("columnheader").map((h) => h.textContent);
    expect(headers).toEqual(["Version", "Picture", "Sound", "Size and length", "How much was read", "File checks"]);
    expect(within(table).getAllByRole("rowheader").map((h) => h.textContent)).toEqual(["A.mkv", "B.mkv", "C.mkv"]);
    const row = within(table).getByRole("rowheader", { name: "A.mkv" }).closest("tr")!;
    expect(row).toHaveTextContent("1920 x 1080");
    expect(row).toHaveTextContent("h264");
    expect(row).toHaveTextContent("10,000 kb/s");
    expect(row).toHaveTextContent("SDR");
    expect(row).toHaveTextContent("none found");
    expect(row).toHaveTextContent("0 MB");
    expect(row).toHaveTextContent("whole file");
    expect(row).toHaveTextContent("0 MB (4,096 bytes)");
    for (const header of within(table).getAllByRole("columnheader")) expect(header.textContent).not.toMatch(/quality|score/i);
    expect(table).toHaveClass("ui-table");
  });

  it("names Atmos and DTS:X from object_audio and counts the audio tracks", () => {
    const records = factsOf(localFullBoth());
    (records[0] as unknown as { audio: unknown[] }).audio = [
      { codec: "truehd", channels: 8, object_audio: "atmos" }, { codec: "ac3", channels: 6, object_audio: "none" },
    ];
    (records[1] as unknown as { audio: unknown[] }).audio = [{ codec: "dts", channels: 6, object_audio: "dtsx" }];
    render(<FactsTable records={records} />);
    const first = screen.getByRole("rowheader", { name: "A.mkv" }).closest("tr")!;
    expect(first).toHaveTextContent("2 audio tracks");
    expect(first).toHaveTextContent("Atmos");
    expect(first).not.toHaveTextContent("DTS:X");
    const second = screen.getByRole("rowheader", { name: "B.mkv" }).closest("tr")!;
    expect(second).toHaveTextContent("1 audio track");
    expect(second).toHaveTextContent("DTS:X");
    expect(screen.getByRole("rowheader", { name: "C.mkv" }).closest("tr")).toHaveTextContent("none found");
  });

  it("M7: shows lossless and the language per track, and says not known when the engine says unknown", () => {
    const records = factsOf(localFullBoth());
    (records[0] as unknown as { audio: unknown[] }).audio = [
      { codec: "truehd", channels: 8, lossless: true, lang: "eng", object_audio: "unknown" }, { codec: "ac3", channels: 6, lossless: false, object_audio: "none" },
    ];
    render(<FactsTable records={records} />);
    const row = screen.getByRole("rowheader", { name: "A.mkv" }).closest("tr")!;
    expect(row).toHaveTextContent("TrueHD 8 channels, English");
    expect(row).toHaveTextContent("lossless");
    expect(row).toHaveTextContent("English");
    expect(row).toHaveTextContent("Atmos / DTS:X: not known");
    expect(row).not.toHaveTextContent("Atmos / DTS:X: not found");
  });

  it("marks partial magnet facts and unknown values instead of guessing", () => {
    const records = factsOf(magnetQuickOverall());
    // review M-2: the engine read bt709 from the stream, so this partial file is SDR; with no transfer read it is not known
    const video = (r: ScoreRecord) => (r as unknown as { video: Record<string, unknown> }).video;
    expect(video(records[0]).color_transfer).toBe("bt709");
    delete video(records[0]).color_transfer;
    render(<FactsTable records={records} />);
    const table = screen.getByRole("table", { name: "File details of every version" });
    const row = within(table).getAllByRole("row")[1];
    expect(row).toHaveTextContent("only part of the file");
    expect(row).toHaveTextContent("not known");
    expect(within(table).getAllByRole("row")[2]).toHaveTextContent("SDR");
    expect(screen.getAllByText("only the start of the file was downloaded and probed").length).toBeGreaterThan(0);
    expect(table.textContent).not.toMatch(/unknown/);
  });

  it("shows a plain sentence when there are no facts", () => {
    render(<FactsTable records={[]} />);
    expect(screen.getByText("No file facts were recorded for this run.")).toBeInTheDocument();
  });

  it("A09: the size is decimal GB with the exact bytes in the same cell", () => {
    const records = factsOf(localFullBoth());
    (records[0] as unknown as { container: { size_bytes: number } }).container.size_bytes = 28_214_489_521;
    render(<FactsTable records={records} />);
    expect(screen.getByRole("rowheader", { name: "A.mkv" }).closest("tr")).toHaveTextContent("28.2 GB (28,214,489,521 bytes)");
  });
});

describe("FactsTable bitrate labels (review M-1)", () => {
  it("shows a stream rate plainly and marks an estimate or a whole-file rate", () => {
    const records = factsOf(localFullBoth());
    const video = (i: number) => (records[i] as unknown as { video: Record<string, unknown> }).video;
    Object.assign(video(0), { bitrate_kbps: 24200, bitrate_source: "stream" });
    Object.assign(video(1), { bitrate_kbps: 24208, bitrate_source: "container_minus_audio" });
    delete video(2).bitrate_source;
    Object.assign(video(2), { bitrate_kbps: 30000 });
    render(<FactsTable records={records} />);
    const row = (name: string) => screen.getByRole("rowheader", { name }).closest("tr")!;
    expect(row("A.mkv")).toHaveTextContent("24,200 kb/s");
    expect(row("A.mkv")).not.toHaveTextContent("estimated");
    expect(row("B.mkv")).toHaveTextContent("about 24,208 kb/s (estimated: file total minus audio)");
    expect(row("C.mkv")).toHaveTextContent("about 30,000 kb/s (estimated, whole file)");
  });
  it("shows no rate when the engine has none", () => {
    const records = factsOf(localFullBoth());
    Object.assign((records[0] as unknown as { video: Record<string, unknown> }).video, { bitrate_kbps: null, bitrate_source: "unknown" });
    render(<FactsTable records={records} />);
    expect(screen.getByRole("rowheader", { name: "A.mkv" }).closest("tr")).not.toHaveTextContent("kb/s");
    expect(screen.getByRole("rowheader", { name: "A.mkv" }).closest("tr")).toHaveTextContent("bitrate not recorded in the file");
  });
  it("QA4 P5: a missing rate of a partly read file is not known, never not recorded", () => {
    const records = factsOf(localFullBoth());
    const r = records[0] as unknown as { video: Record<string, unknown>; source: Record<string, unknown> };
    Object.assign(r.video, { bitrate_kbps: null, bitrate_source: "unknown" });
    Object.assign(r.source, { partial: true });
    render(<FactsTable records={records} />);
    const row = screen.getByRole("rowheader", { name: "A.mkv" }).closest("tr")!;
    expect(row).toHaveTextContent("bitrate not known");
    expect(row).not.toHaveTextContent("not recorded");
  });
  it("QA4 N09: a variable frame rate is shown with its range, a constant one is not called variable", () => {
    const records = factsOf(localFullBoth());
    const video = (i: number) => (records[i] as unknown as { video: Record<string, unknown> }).video;
    Object.assign(video(0), { fps_mode: "vfr", fps_min: 12.051, fps_max: 24.39 });
    Object.assign(video(1), { fps_mode: "cfr" });
    render(<FactsTable records={records} />);
    const row = (name: string) => screen.getByRole("rowheader", { name }).closest("tr")!;
    expect(row("A.mkv")).toHaveTextContent("variable frame rate (12.05 to 24.39 fps)");
    expect(row("B.mkv")).not.toHaveTextContent("variable");
    expect(row("C.mkv")).not.toHaveTextContent("variable");
  });
});
