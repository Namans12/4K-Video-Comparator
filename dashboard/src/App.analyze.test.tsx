import { act } from "react";
import { fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { callsTo, installFetch, jsonResponse, unexpectedFetch } from "./suite/testing/fetchMock";
import { legacyVideo } from "./suite/testing/fixtures";

const API = "";
const advance = async (ms: number) => { await act(async () => { await vi.advanceTimersByTimeAsync(ms); }); };
const scrollSpy = vi.fn();

beforeEach(() => {
  vi.useFakeTimers();
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  localStorage.clear();
  localStorage.setItem("active_tab", "analyze");
  sessionStorage.setItem("welcome_seen", "1");
  scrollSpy.mockReset();
  Element.prototype.scrollIntoView = scrollSpy;
});
afterEach(() => { vi.restoreAllMocks(); });

const video = (file: string, extra: Record<string, unknown> = {}) => ({ ...legacyVideo(`D:\\Media\\${file}`), ...extra });

describe("Analyze screen QA fixes", () => {
  it("A17: the quick ranking lists P8.4 before P5, like the expanded hierarchy, and keeps them equal", () => {
    installFetch(unexpectedFetch);
    const { container } = render(<App />);
    const quick = [...container.querySelectorAll(".quick-ranking .rank")].map((n) => n.textContent);
    expect(quick.indexOf("P8.4")).toBeGreaterThan(-1);
    expect(quick.indexOf("P8.4")).toBeLessThan(quick.indexOf("P5"));
    const nodes = [...container.querySelectorAll(".quick-ranking > *")].map((n) => n.textContent);
    expect(nodes[nodes.indexOf("P5") - 1]).toBe("≈");
    const expanded = [...container.querySelectorAll(".hierarchy-list li .hierarchy-item-head span:first-child")].map((n) => n.textContent);
    expect(expanded.indexOf("Profile 8.4")).toBeLessThan(expanded.indexOf("Profile 5"));
    // the same relative order in both lists
    const short = (l: string) => l.replace("Profile ", "P");
    const order = expanded.filter((l) => quick.includes(short(l ?? ""))).map((l) => short(l ?? ""));
    expect(order).toEqual(quick.filter((q) => order.includes(q ?? "")));
  });

  it("A22: shows the file, the stage and the elapsed time at once, and scrolls the box into view", async () => {
    installFetch((url) => {
      if (url.startsWith(`${API}/analyze-path/?path=`)) return jsonResponse(200, { job_id: "j1" });
      if (url === `${API}/job/j1`) return jsonResponse(200, { status: "running", progress: "0/1", current: "", results: [], error: null, events: [] });
      return unexpectedFetch(url);
    });
    render(<App />);
    fireEvent.change(document.getElementById("video-path")!, { target: { value: '"D:\\Media\\Movie.2160p.mkv"' } });
    fireEvent.click(screen.getByRole("button", { name: "Analyze Path" }));
    const box = screen.getByRole("status");
    expect(box).toHaveTextContent("Analyzing Movie.2160p.mkv");
    expect(box).toHaveTextContent("Stage: reading the file details");
    expect(box).toHaveTextContent("Elapsed: 0 s");
    expect(scrollSpy).toHaveBeenCalledTimes(1);
    expect(scrollSpy).toHaveBeenCalledWith({ block: "nearest", behavior: "smooth" });
    await advance(3000);
    expect(screen.getByRole("status")).toHaveTextContent(/Elapsed: [23] s/);
    expect(box.className).toContain("analyze-progress");
    // L-4: the counting seconds are not read out again every second
    expect(box.querySelector('[aria-hidden="true"]')).toHaveTextContent(/^Elapsed: [23] s\.$/);
  });

  it("A22: the box has room for the footer", async () => {
    const { readFileSync } = await vi.importActual<{ readFileSync: (path: string, encoding: "utf8") => string }>("node:fs");
    const css = readFileSync("src/App.css", "utf8");
    const rule = /\.analyze-progress \{[^}]*\}/.exec(css)![0];
    expect(rule).toMatch(/scroll-margin-bottom:\s*(\d+)px/);
    expect(Number(/scroll-margin-bottom:\s*(\d+)px/.exec(rule)![1])).toBeGreaterThanOrEqual(72);
  });

  it("M09: tells the owner the comparison is done, and Show the result scrolls to it", async () => {
    const release = (i: number) => ({ name: `rel${i}`, magnet_uri: null, analysis: video(`rel${i}.mkv`), intel: {}, verification: { flags: [], summary: "ok", trust_score: 50 }, badges: [] });
    const comparison = {
      releases: [release(0), release(1)],
      winner: { winner_index: 0, winner_name: "rel0", reasons: [] },
      comparison_matrix: { columns: [0, 1].map((i) => ({ name: `rel${i}`, magnet_uri: null, composite_score: 50, badges: [], error_count: 0, warn_count: 0 })), rows: [] },
    };
    installFetch((url) => {
      if (url.startsWith(`${API}/compare-magnets/?`)) return jsonResponse(200, { job_id: "c1" });
      if (url === `${API}/job/c1`) return jsonResponse(200, { status: "done", progress: "2/2", error: null, per_magnet: [{ magnet: "magnet:?xt=urn:btih:a", status: "done", torrent: { name: "rel0" } }, { magnet: "magnet:?xt=urn:btih:b", status: "done", torrent: { name: "rel1" } }], comparison });
      return unexpectedFetch(url);
    });
    render(<App />);
    fireEvent.change(document.getElementById("magnet-chip-input")!, { target: { value: "magnet:?xt=urn:btih:a magnet:?xt=urn:btih:b" } });
    fireEvent.click(screen.getByRole("button", { name: "Compare 2 Magnets" }));
    await advance(0); await advance(10);
    const compare = document.getElementById("compare")!;
    vi.spyOn(compare, "getBoundingClientRect").mockReturnValue({ top: 1400 } as DOMRect);
    await advance(10);
    const note = screen.getByText("Done: 2 magnets compared. The result is below.");
    expect(note.closest('[role="status"]')).not.toBeNull();
    // the per-magnet list stays after the job ends
    expect(document.querySelector(".compare-status-list")).not.toBeNull();
    scrollSpy.mockClear();
    fireEvent.click(within(note.closest('[role="status"]') as HTMLElement).getByRole("button", { name: "Show the result" }));
    expect(scrollSpy).toHaveBeenCalledWith({ block: "start", behavior: "smooth" });
    expect(scrollSpy.mock.contexts.at(-1)).toBe(compare);
  });

  const doneRun = () => {
    installFetch((url) => {
      if (url.startsWith(`${API}/analyze-path/?path=`)) return jsonResponse(200, { job_id: "j1" });
      if (url === `${API}/job/j1`) return jsonResponse(200, { status: "done", progress: "1/1", current: "", results: [video("a.mkv")], error: null, events: [] });
      return unexpectedFetch(url);
    });
    render(<App />);
    fireEvent.change(document.getElementById("video-path")!, { target: { value: "D:\\Media\\a.mkv" } });
    fireEvent.click(screen.getByRole("button", { name: "Analyze Path" }));
  };

  it("M09: after a run the page scrolls to the completion note, not past it", async () => {
    doneRun();
    scrollSpy.mockClear();
    await advance(10); await advance(10);
    const note = document.getElementById("analyze-done")!;
    expect(note).toHaveClass("analyze-done");
    expect(scrollSpy.mock.contexts).toContain(note);
    expect(scrollSpy.mock.contexts).not.toContain(document.getElementById("dashboard"));
  });

  it("M09: reduced motion scrolls without animation, and Show the result moves keyboard focus to the result", async () => {
    vi.stubGlobal("matchMedia", (q: string) => ({ matches: q.includes("reduce"), media: q, addEventListener() {}, removeEventListener() {}, addListener() {}, removeListener() {}, onchange: null, dispatchEvent: () => false }));
    doneRun();
    scrollSpy.mockClear();
    await advance(10); await advance(10);
    expect(scrollSpy).toHaveBeenCalledWith({ block: "start", behavior: "auto" });
    expect(scrollSpy).not.toHaveBeenCalledWith({ block: "start", behavior: "smooth" });
    fireEvent.click(screen.getByRole("button", { name: "Show the result" }));
    expect(scrollSpy.mock.contexts.at(-1)).toBe(document.getElementById("dashboard"));
    expect(document.getElementById("dashboard")).toHaveFocus();
    vi.unstubAllGlobals();
  });

  it("M09: the nav height variable follows the real top bar, and the note keeps a margin for the bar and footer", async () => {
    vi.stubGlobal("ResizeObserver", undefined);
    vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(function (this: HTMLElement) {
      return { top: 0, bottom: 0, left: 0, right: 0, width: 0, x: 0, y: 0, height: this.classList.contains("top-nav") ? 94 : 0, toJSON() {} } as DOMRect;
    });
    installFetch(unexpectedFetch);
    render(<App />);
    expect((document.querySelector(".app-shell") as HTMLElement).style.getPropertyValue("--nav-h")).toBe("94px");
    const { readFileSync } = await vi.importActual<{ readFileSync: (path: string, encoding: "utf8") => string }>("node:fs");
    const rule = /\.analyze-done \{[^}]*\}/.exec(readFileSync("src/App.css", "utf8"))![0];
    expect(rule).toMatch(/scroll-margin-top:\s*calc\(var\(--nav-h/);
    expect(rule).toMatch(/scroll-margin-bottom:\s*calc\(var\(--app-footer-height/);
  });

  it("DF m1: a note that sits under the real (taller) top bar counts as hidden and is scrolled into view", async () => {
    vi.stubGlobal("ResizeObserver", undefined);
    vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(function (this: HTMLElement) {
      const top = this.id === "analyze-done" ? 80 : 0;
      return { top, bottom: top, left: 0, right: 0, width: 0, x: 0, y: top, height: this.classList.contains("top-nav") ? 94 : 0, toJSON() {} } as DOMRect;
    });
    doneRun();
    scrollSpy.mockClear();
    await advance(10); await advance(10);
    // the bar measures 94 px, so a note whose top is at 80 px is partly under it
    expect(scrollSpy.mock.contexts).toContain(document.getElementById("analyze-done"));
    vi.unstubAllGlobals();
  });

  it("M09: no forced scroll while the owner is typing in a field", async () => {
    installFetch((url) => {
      if (url.startsWith(`${API}/analyze-path/?path=`)) return jsonResponse(200, { job_id: "j1" });
      if (url === `${API}/job/j1`) return jsonResponse(200, { status: "done", progress: "1/1", current: "", results: [video("a.mkv")], error: null, events: [] });
      return unexpectedFetch(url);
    });
    render(<App />);
    const pathInput = document.getElementById("video-path") as HTMLInputElement;
    fireEvent.change(pathInput, { target: { value: "D:\\Media\\a.mkv" } });
    fireEvent.click(screen.getByRole("button", { name: "Analyze Path" }));
    pathInput.focus();
    scrollSpy.mockClear();
    await advance(10);
    vi.spyOn(document.getElementById("dashboard")!, "getBoundingClientRect").mockReturnValue({ top: 1400 } as DOMRect);
    await advance(10);
    expect(screen.getByText(/Done: 1 file analyzed/)).toBeVisible();
    expect(scrollSpy).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "Show the result" })).toBeVisible();
  });

  it("D1: an estimated bitrate is marked, a measured one is not", () => {
    localStorage.setItem("last_results", JSON.stringify([video("a.mkv", { bitrate_mbps: 11.72, bitrate_estimated: true }), video("b.mkv", { bitrate_mbps: 24.2 })]));
    const { container } = render(<App />);
    const tags = [...container.querySelectorAll(".tag-bitrate")].map((n) => n.textContent);
    expect(tags).toEqual(["about 11.72 Mbps (estimated)", "24.20 Mbps"]);
    expect(container.querySelector(".bitrate-chart")!.textContent).toContain("about 11.72 Mbps (estimated)");
  });

  it("D1: HDR10+ not applicable reads as no check needed, a failure shows its text", () => {
    localStorage.setItem("last_results", JSON.stringify([
      video("a.mkv", { hdr10_plus_status: "not_applicable", tool_reports: [{ name: "HDR10+", status: "not_applicable", headline: "No HDR10+ check needed: this video is SDR.", details: [] }] }),
      video("b.mkv", { hdr10_plus_status: "error", hdr10_plus_headline: "The scan stopped early." }),
    ]));
    render(<App />);
    expect(screen.getByText("HDR10+: not applicable (SDR video)")).toBeVisible();
    expect(screen.getByText("HDR10+: The scan stopped early.")).toBeVisible();
    expect(screen.getByText("Not needed")).toBeVisible();
  });

  it("M08: chart labels keep the end of each name so two versions are never identical", () => {
    const a = "Spider-Man.Brand.New.Day.2026.2160p.iT.WEB-DL.DDP5.1.Atmos.DV.HDR.H.265-BYNDR.mkv";
    const b = "Spider-Man.Brand.New.Day.2026.2160p.iT.WEB-DL.DDP5.1.Atmos.DV.HDR.H.265-ETHEL.mkv";
    localStorage.setItem("last_results", JSON.stringify([video(a), video(b)]));
    const { container } = render(<App />);
    const legend = [...container.querySelectorAll(".legend-name")].map((n) => n.textContent ?? "");
    expect(new Set(legend).size).toBe(2);
    expect(legend[0]).toContain("BYNDR");
    expect(legend[1]).toContain("ETHEL");
    const bars = [...container.querySelectorAll(".bc-label")].map((n) => n.textContent ?? "");
    expect(new Set(bars).size).toBe(2);
    expect(bars.join(" ")).toMatch(/BYNDR/);
    const tv = [...container.querySelectorAll(".tv-sc-file")].map((n) => n.textContent ?? "");
    expect(new Set(tv).size).toBe(2);
  });

  it("A11: radar shapes are filled with a theme colour mix, not a hex suffix", () => {
    localStorage.setItem("last_results", JSON.stringify([video("a.mkv"), video("b.mkv")]));
    const { container } = render(<App />);
    const fills = [...container.querySelectorAll("svg polygon")].map((p) => p.getAttribute("fill") ?? "").filter((f) => f.includes("--series"));
    expect(fills.length).toBe(2);
    for (const f of fills) expect(f).toMatch(/^color-mix\(in srgb, var\(--series-\d\) \d+%, transparent\)$/);
    expect(callsTo(installFetch(unexpectedFetch), "/job")).toHaveLength(0);
  });
});
