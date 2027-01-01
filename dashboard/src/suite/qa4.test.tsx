// QA round 4, DFIX4-A: S1 (the Suite progress names the step after the last frame pair, as Compare does), M4 (the run's
// choices come from the server, in any browser), M5 (the server ranks once; tabs only follow), M6 (a comparison that
// finished while the page was closed is offered on return).
import { act } from "react";
import { fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { ComparePanel } from "./ComparePanel";
import { SuiteScreen } from "./SuiteScreen";
import { API } from "./config";
import { bodyOf, callsTo, installFetch, jsonResponse, unexpectedFetch } from "./testing/fetchMock";
import { compareDoc, devicesDoc, jobOf, rankDoc, suiteSettings, versionInfo } from "./testing/fixtures";
import { UNREACHABLE_TEXT, summarizeCompareEvents } from "./messages";

const tick = async (ms = 0) => {
  await act(async () => { await vi.advanceTimersByTimeAsync(ms); });
  for (let i = 0; i < 5; i++) await act(async () => { await vi.advanceTimersByTimeAsync(0); });
};
const DEFAULT = "C:\\Users\\me\\AppData\\Local\\VideoComparator\\app\\suite-reports";
const PATHS = ["D:\\Movies\\a.mkv", "D:\\Movies\\b.mkv"];
const OPTIONS = { device: "sony_bravia_8_ii", fs: "exfat", lang: "eng" };
const RUNNING = { job_id: "c9", paths: PATHS, out_dir: "D:\\Reports\\earlier", mode: "accurate", top: 3, options: OPTIONS, rank_job_id: null };
const LAST = { ...RUNNING, rank_job_id: "r9", status: "done" };
const FINISHING = "  [1/1] a.mkv vs b.mkv: 85% Analyzed 97/97 frame pairs (11 min elapsed)";
const nowSec = () => Date.now() / 1000;

beforeEach(() => {
  vi.useFakeTimers(); vi.setSystemTime(new Date(2026, 11, 22, 10, 0, 0)); vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  localStorage.clear();
});

function suiteFetch(state: unknown, jobs: Record<string, () => Response | Promise<Response>>) {
  return installFetch(url => {
    if (url === API + "/suite/version") return jsonResponse(200, versionInfo());
    if (url === API + "/suite/devices") return jsonResponse(200, devicesDoc());
    if (url === API + "/suite/settings") return jsonResponse(200, suiteSettings());
    if (url === API + "/suite/compare/state") return jsonResponse(200, state);
    for (const [path, answer] of Object.entries(jobs)) if (url === API + path) return answer();
    return unexpectedFetch(url);
  });
}

describe("S1: the Suite progress names the step inside the pair", () => {
  it("QA4 live: does not say the app is still working while contact with it is lost", async () => {
    let lost = false;
    const at = nowSec() - 180;
    suiteFetch({ job: RUNNING, last: null, default_out_dir: DEFAULT }, { "/job/c9": () => {
      if (lost) throw new TypeError("Failed to fetch");
      return jsonResponse(200, jobOf({ kind: "suite_compare", current: FINISHING, events: [{ msg: FINISHING, ts: at }] }));
    } });
    render(<SuiteScreen />); await tick(); await tick(10);
    expect(screen.getByText(/the app is still working/)).toBeInTheDocument();
    lost = true; await tick(3000); await tick(3000);
    expect(screen.getByText(UNREACHABLE_TEXT)).toBeInTheDocument();
    expect(screen.queryByText(/still working|keeps working/)).toBeNull();
  });
  it("after the last frame pair it says the pair is finishing, in Compare's words", async () => {
    suiteFetch({ job: RUNNING, last: null, default_out_dir: DEFAULT }, {
      "/job/c9": () => jsonResponse(200, jobOf({ kind: "suite_compare", current: FINISHING, events: [{ msg: FINISHING, ts: nowSec() }] })),
    });
    render(<SuiteScreen />); await tick(); await tick(10);
    expect(screen.getByText(/Pair 1 of 1: a.mkv vs b.mkv: 85%/)).toBeVisible();
    expect(screen.getByText("Now: all 97 frame pairs are checked; finishing this pair (motion and grain checks, totals and the reports) (85%).")).toBeVisible();
  });
  it("the progress summary still reads the pair line", () => {
    expect(summarizeCompareEvents([{ msg: FINISHING, ts: 1 }]).current).toMatchObject({ pair: 1, pairs: 1, percent: 85 });
  });
});

describe("M4: the run's choices come from the server", () => {
  it("a new browser (nothing saved on this computer) restores the running comparison's device, file system and language", async () => {
    suiteFetch({ job: RUNNING, last: null, default_out_dir: DEFAULT }, {
      "/job/c9": () => jsonResponse(200, jobOf({ kind: "suite_compare", current: FINISHING, events: [{ msg: FINISHING, ts: nowSec() }] })),
    });
    render(<SuiteScreen />); await tick(); await tick(10);
    expect(screen.getByLabelText("Device")).toHaveValue("sony_bravia_8_ii");
    expect(screen.getByLabelText("USB file system")).toHaveValue("exfat");
  });
  it("a new comparison sends its choices with it, so the server can keep them", async () => {
    const fetch = installFetch(url => {
      if (url === API + "/suite/compare") return jsonResponse(200, { job_id: "c1" });
      if (url === API + "/job/c1") return jsonResponse(200, jobOf());
      return unexpectedFetch(url);
    });
    render(<ComparePanel paths={PATHS} options={OPTIONS as never} disabledReason={null} devices={devicesDoc()} onSettingsBlock={vi.fn()} defaultOutDir={DEFAULT} />);
    fireEvent.click(screen.getByRole("button", { name: "Compare and rank" })); await tick(10);
    expect(bodyOf(fetch, "/suite/compare")).toMatchObject({ rank: OPTIONS });
  });
});

describe("M5: one ranking, started by the server", () => {
  it("two open tabs on one finished comparison start no ranking of their own and both show the server's", async () => {
    const fetch = installFetch(url => {
      if (url === API + "/job/c9") return jsonResponse(200, jobOf({ kind: "suite_compare", status: "done", results: compareDoc(), rank_job_id: "r9" }));
      if (url === API + "/job/r9") return jsonResponse(200, jobOf({ kind: "suite_rank", status: "done", results: rankDoc() }));
      return unexpectedFetch(url);
    });
    const one = { paths: PATHS, options: OPTIONS as never, disabledReason: null, devices: devicesDoc(), onSettingsBlock: vi.fn(), defaultOutDir: DEFAULT, attach: RUNNING as never };
    render(<><ComparePanel {...one} /><ComparePanel {...one} /></>);
    await tick(); await tick(1500); await tick(1500);
    expect(callsTo(fetch, "/suite/rank")).toHaveLength(0);
    expect(screen.getAllByText("Ranking share (device-neutral)")).toHaveLength(2);
  });
  it("when the server could not start the ranking (busy), Retry asks the server, not a second ranking route", async () => {
    let ranks = 0;
    const fetch = installFetch(url => {
      if (url === API + "/job/c9") return jsonResponse(200, jobOf({ kind: "suite_compare", status: "done", results: compareDoc(), rank_error: "too many suite jobs are running", rank_error_kind: "busy" }));
      if (url === API + "/suite/compare/c9/rank") { ranks += 1; return jsonResponse(200, { job_id: "r9" }); }
      if (url === API + "/job/r9") return jsonResponse(200, jobOf({ kind: "suite_rank", status: "done", results: rankDoc() }));
      return unexpectedFetch(url);
    });
    render(<ComparePanel paths={PATHS} options={OPTIONS as never} disabledReason={null} devices={devicesDoc()} onSettingsBlock={vi.fn()} defaultOutDir={DEFAULT} attach={RUNNING as never} />);
    await tick(); await tick(1500);
    expect(screen.getByRole("alert")).toHaveTextContent("The app is busy with another job");
    expect(callsTo(fetch, "/suite/rank")).toHaveLength(0);
    fireEvent.click(screen.getByRole("button", { name: "Retry ranking" })); await tick(10); await tick(1500);
    expect(ranks).toBe(1);
    expect(screen.getByText("Ranking share (device-neutral)")).toBeVisible();
  });
});

describe("M6: a comparison that finished while the page was closed", () => {
  it("is offered on return, with its ranking and its own choices", async () => {
    const fetch = suiteFetch({ job: null, last: LAST, default_out_dir: DEFAULT }, {
      "/job/c9": () => jsonResponse(200, jobOf({ kind: "suite_compare", status: "done", results: compareDoc(), rank_job_id: "r9" })),
      "/job/r9": () => jsonResponse(200, jobOf({ kind: "suite_rank", status: "done", results: rankDoc() })),
    });
    render(<SuiteScreen />); await tick(); await tick(10); await tick(1500);
    expect(screen.getByText("Your last comparison has finished. Here is its answer.")).toBeVisible();
    expect(screen.getByText("Ranking share (device-neutral)")).toBeVisible();
    expect(screen.getByLabelText(/Video files on/)).toHaveValue(PATHS.join("\n"));
    expect(screen.getByLabelText("Device")).toHaveValue("sony_bravia_8_ii");
    expect(screen.queryByText(/earlier comparison is out of date/)).toBeNull();
    expect(callsTo(fetch, "/suite/rank")).toHaveLength(0);
    expect(callsTo(fetch, "/suite/compare")).toHaveLength(0);
  });
  it("the notice is announced: it sits in a status region", async () => {
    suiteFetch({ job: null, last: LAST, default_out_dir: DEFAULT }, {
      "/job/c9": () => jsonResponse(200, jobOf({ kind: "suite_compare", status: "done", results: compareDoc(), rank_job_id: "r9" })),
      "/job/r9": () => jsonResponse(200, jobOf({ kind: "suite_rank", status: "done", results: rankDoc() })),
    });
    render(<SuiteScreen />); await tick(); await tick(10); await tick(1500);
    expect(screen.getByText("Your last comparison has finished. Here is its answer.").closest('[role="status"]')).not.toBeNull();
  });
  it.each(["error", "cancelled", "gone"])("a ranking that ended as %s offers Retry and never says here is the answer", async (ending) => {
    let ranks = 0;
    const fetch = suiteFetch({ job: null, last: LAST, default_out_dir: DEFAULT }, {
      "/job/c9": () => jsonResponse(200, jobOf({ kind: "suite_compare", status: "done", results: compareDoc(), rank_job_id: "r9" })),
      "/job/r9": () => ending === "gone" ? jsonResponse(404, { detail: "job not found" })
        : jsonResponse(200, jobOf({ kind: "suite_rank", status: ending as "error", error: "x", error_kind: "failed" })),
      "/suite/compare/c9/rank": () => { ranks += 1; return jsonResponse(200, { job_id: "r10" }); },
      "/job/r10": () => jsonResponse(200, jobOf({ kind: "suite_rank", status: "done", results: rankDoc() })),
    });
    render(<SuiteScreen />); await tick(); await tick(10); await tick(1500);
    expect(screen.queryByText(/Here is its answer/)).toBeNull();
    expect(screen.getByText("Your last comparison has finished, but its ranking did not. Press Retry ranking to get the answer.")).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "Retry ranking" })); await tick(10); await tick(1500);
    expect(ranks).toBe(1);
    expect(screen.getByText("Ranking share (device-neutral)")).toBeVisible();
    expect(screen.getByText("Your last comparison has finished. Here is its answer.")).toBeVisible();
    expect(screen.queryByRole("button", { name: "Retry ranking" })).toBeNull();
    expect(callsTo(fetch, "/suite/compare")).toHaveLength(0);
  });
  it("nothing finished: no notice", async () => {
    suiteFetch({ job: null, last: null, default_out_dir: DEFAULT }, {});
    render(<SuiteScreen />); await tick(); await tick(10);
    expect(screen.queryByText(/Your last comparison/)).toBeNull();
  });
});
