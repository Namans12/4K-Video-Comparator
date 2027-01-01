import { act } from "react";
import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { installFetch, jsonResponse, unexpectedFetch } from "./suite/testing/fetchMock";
import { legacyVideo } from "./suite/testing/fixtures";

// QA round 3, task D3: Analyze keeps no stale results (N06), says how much was read (N07),
// and no longer promises Dolby Vision for the TV (M05 legacy text).

const advance = async (ms: number) => { await act(async () => { await vi.advanceTimersByTimeAsync(ms); }); };
const MAG_A = "magnet:?xt=urn:btih:aaaaaaaa";
const MAG_B = "magnet:?xt=urn:btih:bbbbbbbb";
const MAG_C = "magnet:?xt=urn:btih:cccccccc";

beforeEach(() => {
  vi.useFakeTimers();
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  localStorage.clear();
  localStorage.setItem("active_tab", "analyze");
  sessionStorage.setItem("welcome_seen", "1");
  Element.prototype.scrollIntoView = vi.fn();
});
afterEach(() => { vi.restoreAllMocks(); });

const video = (file: string, extra: Record<string, unknown> = {}) => ({ ...legacyVideo(`D:\\Media\\${file}`), ...extra });

const release = (i: number) => ({
  name: `rel${i}`, magnet_uri: null, analysis: video(`rel${i}.mkv`), intel: {},
  verification: { flags: [], summary: "ok", trust_score: 50 }, badges: [],
});
const comparison = {
  releases: [release(0), release(1)],
  winner: { winner_index: 0, winner_name: "rel0", reasons: [] },
  comparison_matrix: {
    columns: [0, 1].map((i) => ({ name: `rel${i}`, magnet_uri: null, composite_score: 50, badges: [], error_count: 0, warn_count: 0 })),
    rows: [],
  },
};
const perMagnet = [
  { magnet: MAG_A, status: "done", torrent: { name: "rel0" } },
  { magnet: MAG_B, status: "done", torrent: { name: "rel1" } },
];

/** Complete a two-magnet comparison, so the screen holds results, status rows and a finished note. */
async function completeTwoMagnetRun() {
  fireEvent.change(document.getElementById("magnet-chip-input")!, { target: { value: `${MAG_A} ${MAG_B}` } });
  fireEvent.click(screen.getByRole("button", { name: "Compare 2 Magnets" }));
  await advance(0); await advance(10);
  expect(screen.getByText("Done: 2 magnets compared. The result is below.")).toBeVisible();
}

const twoMagnetRoutes = (url: string) => {
  if (url.startsWith("/compare-magnets/?")) return jsonResponse(200, { job_id: "c1" });
  if (url === "/job/c1") return jsonResponse(200, { status: "done", progress: "2/2", error: null, per_magnet: perMagnet, comparison });
  return null;
};

describe("N06: no stale Analyze results", () => {
  it("two magnets, remove both, type one link: the old completion state is gone", async () => {
    installFetch((url) => twoMagnetRoutes(url) ?? unexpectedFetch(url));
    render(<App />);
    await completeTwoMagnetRun();
    expect(document.querySelector(".compare-status-list")).not.toBeNull();
    expect(screen.getByRole("heading", { name: "Comparing 2 Files" })).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Remove Magnet 1" }));
    fireEvent.click(screen.getByRole("button", { name: "Remove Magnet 1" }));
    fireEvent.change(document.getElementById("magnet-uri")!, { target: { value: MAG_C } });

    expect(screen.queryByText(/Done: 2 magnets compared/)).toBeNull();
    expect(screen.queryByRole("button", { name: "Show the result" })).toBeNull();
    expect(document.querySelector(".compare-status-list")).toBeNull();
    expect(screen.queryByRole("heading", { name: "Comparing 2 Files" })).toBeNull();
    expect(document.getElementById("compare")).toBeNull();
    expect(screen.getByRole("button", { name: "Analyze Magnet" })).toBeEnabled();
  });

  it("removing one chip also clears the results that came from both", async () => {
    installFetch((url) => twoMagnetRoutes(url) ?? unexpectedFetch(url));
    render(<App />);
    await completeTwoMagnetRun();
    fireEvent.click(screen.getByRole("button", { name: "Remove Magnet 2" }));
    expect(screen.queryByText(/Done: 2 magnets compared/)).toBeNull();
    expect(screen.queryByRole("heading", { name: "Comparing 2 Files" })).toBeNull();
  });

  it("a single-link run does not keep the old dashboard while it fetches", async () => {
    installFetch((url) => {
      if (url === "/magnet/?fast=true&hdr10plus=false") return jsonResponse(200, { job_id: "m1" });
      if (url === "/job/m1") return jsonResponse(200, { status: "running", progress: "0/1", current: "", results: [], error: null, events: [], magnet_files: [], magnet_torrent: null });
      return twoMagnetRoutes(url) ?? unexpectedFetch(url);
    });
    render(<App />);
    await completeTwoMagnetRun();
    // Typing the single link already clears; go on and start it.
    fireEvent.change(document.getElementById("magnet-uri")!, { target: { value: MAG_C } });
    fireEvent.click(screen.getByRole("button", { name: "Analyze Magnet" }));
    await advance(0);
    expect(screen.queryByRole("heading", { name: "Comparing 2 Files" })).toBeNull();
    expect(screen.queryByText(/Done: 2 magnets compared/)).toBeNull();
  });

  it("a new local run clears the old result while it works, and cancel leaves nothing behind", async () => {
    let second = false;
    installFetch((url) => {
      if (url.startsWith("/analyze-path/?path=")) return jsonResponse(200, { job_id: second ? "j2" : "j1" });
      if (url === "/job/j1") return jsonResponse(200, { status: "done", progress: "1/1", current: "", results: [video("old.mkv")], error: null, events: [] });
      if (url === "/job/j2") return jsonResponse(200, { status: "running", progress: "0/1", current: "", results: [], error: null, events: [] });
      return unexpectedFetch(url);
    });
    render(<App />);
    fireEvent.change(document.getElementById("video-path")!, { target: { value: "D:\\Media\\old.mkv" } });
    fireEvent.click(screen.getByRole("button", { name: "Analyze Path" }));
    await advance(0); await advance(10);
    expect(screen.getByRole("heading", { name: "Analysis Result" })).toBeInTheDocument();

    second = true;
    fireEvent.click(screen.getByRole("button", { name: "Analyze Path" }));
    await advance(0);
    expect(screen.queryByRole("heading", { name: "Analysis Result" })).toBeNull();
    expect(screen.queryByText(/Done: 1 file analyzed/)).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    await advance(1000);
    expect(screen.queryByRole("heading", { name: "Analysis Result" })).toBeNull();
    expect(screen.queryByText(/Done: 1 file analyzed/)).toBeNull();
    expect(screen.getByText("Cancelled")).toHaveClass("error-box");
  });

  it("switching to a magnet link clears the finished local result", async () => {
    installFetch((url) => {
      if (url.startsWith("/analyze-path/?path=")) return jsonResponse(200, { job_id: "j1" });
      if (url === "/job/j1") return jsonResponse(200, { status: "done", progress: "1/1", current: "", results: [video("old.mkv")], error: null, events: [] });
      return unexpectedFetch(url);
    });
    render(<App />);
    fireEvent.change(document.getElementById("video-path")!, { target: { value: "D:\\Media\\old.mkv" } });
    fireEvent.click(screen.getByRole("button", { name: "Analyze Path" }));
    await advance(0); await advance(10);
    expect(screen.getByText(/Done: 1 file analyzed/)).toBeVisible();
    fireEvent.change(document.getElementById("magnet-uri")!, { target: { value: MAG_A } });
    expect(screen.queryByText(/Done: 1 file analyzed/)).toBeNull();
    expect(screen.queryByRole("heading", { name: "Analysis Result" })).toBeNull();
  });

  it("a late answer from a cancelled run does not overwrite the new run", async () => {
    let jobA = "running";
    installFetch((url, init) => {
      if (url === "/magnet/?fast=true&hdr10plus=false") {
        const body = JSON.parse(String(init?.body ?? "{}")) as { magnet: string };
        return jsonResponse(200, { job_id: body.magnet === MAG_A ? "mA" : "mB" });
      }
      if (url === "/magnet/mA/cancel") return jsonResponse(200, {});
      if (url === "/job/mA") {
        return jsonResponse(200, jobA === "running"
          ? { status: "running", progress: "0/1", current: "", results: [], error: null, events: [], magnet_files: [], magnet_torrent: null }
          : { status: "done", progress: "1/1", current: "", results: [video("late.mkv")], error: null, events: [], magnet_files: [], magnet_torrent: { name: "late", info_hash: "aa" } });
      }
      if (url === "/job/mB") return jsonResponse(200, { status: "running", progress: "0/1", current: "", results: [], error: null, events: [], magnet_files: [], magnet_torrent: null });
      return unexpectedFetch(url);
    });
    render(<App />);
    const input = () => document.getElementById("magnet-uri")!;
    fireEvent.change(input(), { target: { value: MAG_A } });
    fireEvent.click(screen.getByRole("button", { name: "Analyze Magnet" }));
    await advance(0);
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    fireEvent.change(input(), { target: { value: MAG_B } });
    fireEvent.click(screen.getByRole("button", { name: "Analyze Magnet" }));
    await advance(0);
    jobA = "done";
    await advance(2000);
    expect(screen.queryByText(/Done: the magnet was analyzed/)).toBeNull();
    expect(screen.queryByRole("heading", { name: "Analysis Result" })).toBeNull();
    // the second run still owns the screen: it is still working and can still be cancelled
    expect(screen.getByRole("button", { name: "Cancel" })).toBeInTheDocument();
  });

  it("D4 carry-over: editing the link while a run works stops that run and its late answer never lands", async () => {
    let jobA = "running";
    const calls: string[] = [];
    installFetch((url) => {
      calls.push(url);
      if (url === "/magnet/?fast=true&hdr10plus=false") return jsonResponse(200, { job_id: "mA" });
      if (url === "/magnet/mA/cancel") return jsonResponse(200, {});
      if (url === "/job/mA") {
        return jsonResponse(200, jobA === "running"
          ? { status: "running", progress: "0/1", current: "", results: [], error: null, events: [], magnet_files: [], magnet_torrent: null }
          : { status: "done", progress: "1/1", current: "", results: [video("late.mkv")], error: null, events: [], magnet_files: [], magnet_torrent: { name: "late", info_hash: "aa" } });
      }
      return unexpectedFetch(url);
    });
    render(<App />);
    fireEvent.change(document.getElementById("magnet-uri")!, { target: { value: MAG_A } });
    fireEvent.click(screen.getByRole("button", { name: "Analyze Magnet" }));
    await advance(0);
    expect(screen.getByRole("button", { name: "Cancel" })).toBeInTheDocument();
    // edit the link in the middle of the run
    fireEvent.change(document.getElementById("magnet-uri")!, { target: { value: MAG_B } });
    expect(screen.queryByRole("button", { name: "Cancel" })).toBeNull();
    expect(screen.getByRole("button", { name: "Analyze Magnet" })).toBeEnabled();
    jobA = "done";
    await advance(2000);
    expect(screen.queryByText(/Done: the magnet was analyzed/)).toBeNull();
    expect(screen.queryByRole("heading", { name: "Analysis Result" })).toBeNull();
    expect(calls).toContain("/magnet/mA/cancel");
  });

  it("a cancelled run cannot switch off the loading state of the next run", async () => {
    installFetch((url, init) => {
      if (url === "/magnet/?fast=true&hdr10plus=false") {
        const body = JSON.parse(String(init?.body ?? "{}")) as { magnet: string };
        return jsonResponse(200, { job_id: body.magnet === MAG_A ? "mA" : "mB" });
      }
      if (url === "/magnet/mA/cancel") return jsonResponse(200, {});
      if (url === "/job/mA" || url === "/job/mB") return jsonResponse(200, { status: "running", progress: "0/1", current: "", results: [], error: null, events: [], magnet_files: [], magnet_torrent: null });
      return unexpectedFetch(url);
    });
    render(<App />);
    fireEvent.change(document.getElementById("magnet-uri")!, { target: { value: MAG_A } });
    fireEvent.click(screen.getByRole("button", { name: "Analyze Magnet" }));
    await advance(0);
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    fireEvent.change(document.getElementById("magnet-uri")!, { target: { value: MAG_B } });
    fireEvent.click(screen.getByRole("button", { name: "Analyze Magnet" }));
    await advance(0);
    await advance(3000);   // the old run's loop ends here; the new run must still be loading
    expect(screen.getByRole("button", { name: "Cancel" })).toBeInTheDocument();
    expect(screen.queryByText("Cancelled")).toBeNull();
  });
});

describe("N07: Analyze says how much of the film was read", () => {
  const magnetJob = (extra: Record<string, unknown>) => ({
    status: "done", progress: "1/1", current: "", error: null, events: [],
    magnet_torrent: { name: "Movie", info_hash: "abcdef" },
    magnet_files: [{ index: 0, name: "Movie.mkv", size_bytes: 30e9, size_gb: 30, ext: ".mkv", verdict: "good", reasons: [], ffprobe_ok: true, analysis_path: "x" }],
    results: [video("Movie.mkv", extra)],
  });
  const withReports = {
    tool_reports: [
      { name: "dovi_tool", status: "partial", headline: "Partial DV RPU scan completed on the first 30 frames.", details: ["Stopped after 30 frames by design."] },
      { name: "hdr10plus_tool", status: "ok", headline: "HDR10+ confirmed by hdr10plus_tool (500 frames).", details: ["Found HDR10+ across 500 frame(s) in slice 'head'."] },
    ],
    dv_scan_status: "partial", dv_scan_frames: 30,
    hdr10_plus_status: "confirmed", hdr10_plus_confirmed: true, hdr10_plus_frames: 500,
    hdr10_plus_slices_scanned: 1, hdr10_plus_slices_planned: 1, hdr10_plus_stop_reason: "first_match",
  };

  async function runMagnet(job: Record<string, unknown>) {
    installFetch((url) => {
      if (url === "/magnet/?fast=true&hdr10plus=false") return jsonResponse(200, { job_id: "m1" });
      if (url === "/job/m1") return jsonResponse(200, job);
      return unexpectedFetch(url);
    });
    render(<App />);
    fireEvent.change(document.getElementById("magnet-uri")!, { target: { value: MAG_A } });
    fireEvent.click(screen.getByRole("button", { name: "Analyze Magnet" }));
    await advance(0); await advance(10);
  }

  it("the magnet overview states the limited sample and never says full analysis", async () => {
    await runMagnet(magnetJob(withReports));
    const section = document.getElementById("magnet-results")!;
    const text = section.textContent ?? "";
    expect(text).not.toMatch(/full DV \/ HDR analysis/i);
    expect(text).toContain("first 30 frames");
    expect(text).toContain("500");
    expect(text).toMatch(/rest of the film was not scanned/i);
    expect(text).toMatch(/MaxCLL/);
    expect(text).toMatch(/different measurements/i);
  });

  it("an old saved result without the new fields still gets the honest overview", async () => {
    const old = { tool_reports: withReports.tool_reports, hdr10_plus_status: "confirmed", hdr10_plus_confirmed: true, hdr10_plus_frames: 500 };
    await runMagnet(magnetJob(old));
    const text = document.getElementById("magnet-results")!.textContent ?? "";
    expect(text).toContain("first 30 frames");
    expect(text).not.toMatch(/NaN|undefined/);
  });

  it("the file card says the HDR10+ finding covers only the part scanned", async () => {
    localStorage.setItem("last_results", JSON.stringify([video("a.mkv", withReports), video("b.mkv", { hdr10_plus_status: "negative", hdr10_plus_confirmed: false })]));
    installFetch(unexpectedFetch);
    render(<App />);
    expect(screen.getByText("HDR10+: found in the first 500 frames, not checked across the whole film")).toBeVisible();
    expect(screen.getByText("HDR10+: none found in the part scanned")).toBeVisible();
  });

  it("a video bitrate that could not be read is not shown as 0 Mbps", () => {
    localStorage.setItem("last_results", JSON.stringify([video("a.mkv", { bitrate_mbps: 0, bitrate_unknown: true }), video("b.mkv", { bitrate_mbps: 24.2 })]));
    installFetch(unexpectedFetch);
    const { container } = render(<App />);
    const tags = [...container.querySelectorAll(".tag-bitrate")].map((n) => n.textContent);
    expect(tags).toEqual(["video bitrate not read", "24.20 Mbps"]);
  });
});

describe("M05: the legacy reference text does not promise Dolby Vision", () => {
  it("the Dolby Vision hierarchy and profile list split file facts from what the TV does", () => {
    localStorage.setItem("last_results", JSON.stringify([video("a.mkv"), video("b.mkv")]));
    installFetch(unexpectedFetch);
    const { container } = render(<App />);
    const text = container.textContent ?? "";
    expect(text).not.toContain("100% utilized");
    expect(text).not.toContain("Best native target");
    expect(text).not.toContain("excellent");
    expect(text).toMatch(/not confirmed/i);
    expect(text).toMatch(/HDR10 base layer/);
  });
});
