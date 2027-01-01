import { act } from "react";
import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { installFetch, jsonResponse, unexpectedFetch } from "./suite/testing/fetchMock";
import { legacyVideo } from "./suite/testing/fixtures";

// QA round 3, FIX3: B4 (one polite completion phrase), B5 (sample confidence label), B9 (one verdict source).

const advance = async (ms: number) => { await act(async () => { await vi.advanceTimersByTimeAsync(ms); }); };
const MAG_A = "magnet:?xt=urn:btih:aaaaaaaa";
const MAG_B = "magnet:?xt=urn:btih:bbbbbbbb";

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
const engineOk = { status: "ok", partial: true, tool_version: "x", record: {}, best_player: { sony_bravia_8_ii: { player: "just_player", label: "Just Player", verdict: "PLAYS_WELL", reason: "ok" } } };

describe("B4: completion is announced politely, with one phrase", () => {
  it("single and two-magnet completion both start with Done: and sit in a polite status region", async () => {
    const release = (i: number) => ({ name: `rel${i}`, magnet_uri: null, analysis: video(`rel${i}.mkv`), intel: {}, verification: { flags: [], summary: "ok", trust_score: 50 }, badges: [] });
    const comparison = {
      releases: [release(0), release(1)], winner: { winner_index: 0, winner_name: "rel0", reasons: [] },
      comparison_matrix: { columns: [0, 1].map((i) => ({ name: `rel${i}`, magnet_uri: null, composite_score: 50, badges: [], error_count: 0, warn_count: 0 })), rows: [] },
    };
    installFetch((url) => {
      if (url.startsWith("/compare-magnets/?")) return jsonResponse(200, { job_id: "c1" });
      if (url === "/job/c1") return jsonResponse(200, { status: "done", progress: "2/2", error: null, per_magnet: [{ magnet: MAG_A, status: "done", torrent: { name: "rel0" } }, { magnet: MAG_B, status: "done", torrent: { name: "rel1" } }], comparison });
      return unexpectedFetch(url);
    });
    render(<App />);
    fireEvent.change(document.getElementById("magnet-chip-input")!, { target: { value: `${MAG_A} ${MAG_B}` } });
    fireEvent.click(screen.getByRole("button", { name: "Compare 2 Magnets" }));
    await advance(0); await advance(10);
    const note = document.getElementById("analyze-done")!;
    expect(note).toHaveAttribute("role", "status");
    expect(note).toHaveAttribute("aria-live", "polite");
    expect(note.textContent).toMatch(/^Done: 2 magnets compared\. The result is below\./);
  });
});

describe("B5 and B9: Analyze card", () => {
  const show = (extra: Record<string, unknown>) => {
    localStorage.setItem("last_results", JSON.stringify([video("a.mkv", extra)]));
    return render(<App />);
  };
  it("B5: a sample-only result says so and never shows Very High", () => {
    const { container } = show({ confidence_score: 69, confidence_label: "Medium", confidence_basis: "sample" });
    expect(container.textContent).toContain("Medium, from a sample");
    expect(container.textContent).toContain("Conf. 69/100 (sample)");
    expect(container.textContent).not.toContain("Very High");
  });
  it("B9: with an engine verdict the old panel is labelled and says no BEST CHOICE", () => {
    const { container } = show({ tv_score: 31, suite: engineOk });
    expect(container.textContent).not.toContain("BEST CHOICE");
    expect(container.textContent).toContain("Old Bravia-only measure, not the engine verdict");
    expect(container.textContent).toContain("SEE COMPARISON ENGINE");
  });
  it("B9: without an engine verdict the old verdict is unchanged", () => {
    localStorage.setItem("last_results", JSON.stringify([video("a.mkv", { tv_score: 31 }), video("b.mkv", { tv_score: 20 })]));
    const { container } = render(<App />);
    expect(container.textContent).toContain("BEST CHOICE");
    expect(container.textContent).not.toContain("Old Bravia-only measure");
  });
  it("QA round 5: a single file is not called the best choice", () => {
    expect(show({ tv_score: 31 }).container.textContent).not.toContain("BEST CHOICE");
  });
});
