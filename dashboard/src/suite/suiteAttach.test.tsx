// QA round 3, task DFIX2 (NEW-7): a Suite comparison that is already running is shown again after a reload (its files,
// progress and Cancel), and the reports folder starts filled with a folder inside the app's data folder.
import { act } from "react";
import { fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { ComparePanel } from "./ComparePanel";
import { SuiteScreen } from "./SuiteScreen";
import { API } from "./config";
import { bodyOf, callsTo, installFetch, jsonResponse, unexpectedFetch } from "./testing/fetchMock";
import { compareDoc, devicesDoc, jobOf, rankDoc, suiteSettings, versionInfo } from "./testing/fixtures";
import { loadRunChoices, saveRunChoices } from "./compare";

const tick = async (ms = 0) => {
  await act(async () => { await vi.advanceTimersByTimeAsync(ms); });
  for (let i = 0; i < 5; i++) await act(async () => { await vi.advanceTimersByTimeAsync(0); });
};
const DEFAULT = "C:\\Users\\me\\AppData\\Local\\VideoComparator\\app\\suite-reports";
const RUNNING = { job_id: "c9", paths: ["D:\\Movies\\a.mkv", "D:\\Movies\\b.mkv"], out_dir: "D:\\Reports\\earlier", mode: "accurate", top: 3 };
const line = "  [1/1] a.mkv vs b.mkv: 49% Analyzed 40/97 frame pairs (streaming)... (8 min elapsed, about 9 min left)";
beforeEach(() => {
  vi.useFakeTimers(); vi.setSystemTime(new Date(2026, 11, 17, 15, 30, 5)); vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true); localStorage.clear();
});
const HELP = /Each comparison gets a new folder inside the app's data folder/;
const panel = (extra: Partial<Parameters<typeof ComparePanel>[0]> = {}) =>
  <ComparePanel paths={RUNNING.paths} options={{ lang: "eng" }} disabledReason={null} devices={devicesDoc()} onSettingsBlock={vi.fn()} defaultOutDir={DEFAULT} {...extra} />;

describe("NEW-7 (b): a default reports folder", () => {
  it("fix round 1 (M1): each run gets a fresh folder inside the default, shown in the field; two runs never share one", async () => {
    let n = 0;
    const fetch = installFetch(url => {
      if (url === API + "/suite/compare") return jsonResponse(200, { job_id: `c${++n}` });
      if (url === API + "/job/c1" || url === API + "/job/c2") return jsonResponse(200, jobOf({ status: "cancelled" }));
      return unexpectedFetch(url);
    });
    render(panel());
    const folder = screen.getByLabelText("Folder for the comparison reports");
    expect(folder).toHaveValue(DEFAULT);
    expect(screen.getByText(HELP)).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "Compare and rank" })); await tick(10);
    expect(bodyOf(fetch, "/suite/compare")).toMatchObject({ out_dir: `${DEFAULT}\\20261217-153005` });
    expect(folder).toHaveValue(`${DEFAULT}\\20261217-153005`);
    expect(screen.getByText(HELP)).toBeVisible();
    vi.setSystemTime(new Date(2026, 11, 17, 15, 42, 0));
    fireEvent.click(screen.getByRole("button", { name: "Compare and rank" })); await tick(10);
    expect(bodyOf(fetch, "/suite/compare", 1)).toMatchObject({ out_dir: `${DEFAULT}\\20261217-154200` });
    expect(callsTo(fetch, "/suite/compare")).toHaveLength(2);
    expect(loadRunChoices("c2")).toEqual({ lang: "eng" });            // the run's choices are kept for a reload (M4)
    expect(loadRunChoices("c1")).toBeNull();                          // only the latest run is kept
  });
  it("fix round 1 (M1, M7): a folder the owner types is used as it is, and the default help line goes away", async () => {
    const fetch = installFetch(url => {
      if (url === API + "/suite/compare") return jsonResponse(200, { job_id: "c1" });
      if (url === API + "/job/c1") return jsonResponse(200, jobOf());
      return unexpectedFetch(url);
    });
    render(panel());
    fireEvent.change(screen.getByLabelText("Folder for the comparison reports"), { target: { value: "D:\\Reports\\mine" } });
    expect(screen.queryByText(HELP)).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Compare and rank" })); await tick();
    expect(bodyOf(fetch, "/suite/compare")).toMatchObject({ out_dir: "D:\\Reports\\mine" });
  });
  it("fix round 1 (M7): no default (older app), no help line", () => {
    installFetch(unexpectedFetch);
    render(panel({ defaultOutDir: null }));
    expect(screen.queryByText(HELP)).toBeNull();
  });
  it("an emptied field is still checked, not refilled", () => {
    installFetch(unexpectedFetch);
    render(panel());
    const folder = screen.getByLabelText("Folder for the comparison reports");
    fireEvent.change(folder, { target: { value: "" } });
    expect(folder).toHaveValue("");
    fireEvent.click(screen.getByRole("button", { name: "Compare and rank" }));
    expect(screen.getByRole("alert")).toHaveTextContent("Enter the folder for the comparison reports.");
  });
});

describe("NEW-7 (a): attach to a running Suite comparison after a reload", () => {
  it("shows its files, its progress and a working Cancel", async () => {
    let cancelled = false;
    const fetch = installFetch(url => {
      if (url === API + "/suite/version") return jsonResponse(200, versionInfo());
      if (url === API + "/suite/devices") return jsonResponse(200, devicesDoc());
      if (url === API + "/suite/settings") return jsonResponse(200, suiteSettings());
      if (url === API + "/suite/compare/state") return jsonResponse(200, { job: RUNNING, default_out_dir: DEFAULT });
      if (url === API + "/job/c9") return jsonResponse(200, jobOf({ status: cancelled ? "cancelled" : "running", current: line, events: [{ msg: line, ts: 1 }] }));
      if (url === API + "/job/c9/cancel") { cancelled = true; return jsonResponse(200, {}); }
      return unexpectedFetch(url);
    });
    render(<SuiteScreen />); await tick(); await tick(10);
    expect(screen.getByLabelText(/Video files on/)).toHaveValue(RUNNING.paths.join("\n"));
    expect(screen.getByLabelText("Folder for the comparison reports")).toHaveValue(RUNNING.out_dir);
    expect(screen.queryByText(HELP)).toBeNull();                       // an owner-chosen folder, not the default
    expect(screen.getByLabelText("Comparison mode")).toHaveValue("accurate");
    expect(screen.getByText(/A comparison started earlier is still running/)).toBeVisible();
    expect(screen.getByText(/Pair 1 of 1: a.mkv vs b.mkv: 49%/)).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "Cancel comparison" })); await tick(10);
    expect(callsTo(fetch, "/job/c9/cancel")).toHaveLength(1);
    expect(callsTo(fetch, "/suite/compare")).toHaveLength(0);
  });
  it("with nothing running, the screen only fills the default folder", async () => {
    installFetch(url => {
      if (url === API + "/suite/version") return jsonResponse(200, versionInfo());
      if (url === API + "/suite/devices") return jsonResponse(200, devicesDoc());
      if (url === API + "/suite/settings") return jsonResponse(200, suiteSettings());
      if (url === API + "/suite/compare/state") return jsonResponse(200, { job: null, default_out_dir: DEFAULT });
      return unexpectedFetch(url);
    });
    render(<SuiteScreen />); await tick(); await tick(10);
    expect(screen.getByLabelText("Folder for the comparison reports")).toHaveValue(DEFAULT);
    expect(screen.queryByText(/still running/)).toBeNull();
    expect(screen.getByLabelText(/Video files on/)).toHaveValue("");
  });
  it("an app that cannot tell (older backend) keeps the empty folder field", async () => {
    installFetch(url => {
      if (url === API + "/suite/version") return jsonResponse(200, versionInfo());
      if (url === API + "/suite/devices") return jsonResponse(200, devicesDoc());
      if (url === API + "/suite/settings") return jsonResponse(200, suiteSettings());
      if (url === API + "/suite/compare/state") return jsonResponse(404, { detail: "Not Found" });
      return unexpectedFetch(url);
    });
    render(<SuiteScreen />); await tick(); await tick(10);
    expect(screen.getByLabelText("Folder for the comparison reports")).toHaveValue("");
  });
});

describe("Fix round 1 (M4, M7): an attached run finishes and ranks with its own choices", () => {
  it("restores device, file system and language, ranks into the run's folder, and the answer is not out of date", async () => {
    saveRunChoices("c9", { device: "sony_bravia_8_ii", fs: "exfat", lang: "eng" });
    let done = false;
    const fetch = installFetch(url => {
      if (url === API + "/suite/version") return jsonResponse(200, versionInfo());
      if (url === API + "/suite/devices") return jsonResponse(200, devicesDoc());
      if (url === API + "/suite/settings") return jsonResponse(200, suiteSettings());
      if (url === API + "/suite/compare/state") return jsonResponse(200, { job: RUNNING, default_out_dir: DEFAULT });
      if (url === API + "/job/c9") return jsonResponse(200, done ? jobOf({ status: "done", results: compareDoc() }) : jobOf({ current: line, events: [{ msg: line, ts: 1 }] }));
      if (url === API + "/suite/rank") return jsonResponse(200, { job_id: "r9" });
      if (url === API + "/job/r9") return jsonResponse(200, jobOf({ status: "done", results: rankDoc() }));
      return unexpectedFetch(url);
    });
    render(<SuiteScreen />); await tick(); await tick(10);
    expect(screen.getByLabelText("Device")).toHaveValue("sony_bravia_8_ii");
    expect(screen.getByLabelText("USB file system")).toHaveValue("exfat");
    done = true; await tick(1500); await tick(1500);
    expect(callsTo(fetch, "/suite/rank")).toHaveLength(1);
    expect(bodyOf(fetch, "/suite/rank")).toEqual({ paths: RUNNING.paths, reports_dir: RUNNING.out_dir, device: "sony_bravia_8_ii", fs: "exfat", lang: "eng" });
    expect(screen.queryByText(/earlier comparison is out of date/)).toBeNull();
    expect(callsTo(fetch, "/suite/compare")).toHaveLength(0);
  });
  it("without saved choices it ranks with the screen's choices (nothing is invented)", async () => {
    let done = false;
    const fetch = installFetch(url => {
      if (url === API + "/suite/version") return jsonResponse(200, versionInfo());
      if (url === API + "/suite/devices") return jsonResponse(200, devicesDoc());
      if (url === API + "/suite/settings") return jsonResponse(200, suiteSettings());
      if (url === API + "/suite/compare/state") return jsonResponse(200, { job: RUNNING, default_out_dir: DEFAULT });
      if (url === API + "/job/c9") return jsonResponse(200, done ? jobOf({ status: "done", results: compareDoc() }) : jobOf({ current: line, events: [{ msg: line, ts: 1 }] }));
      if (url === API + "/suite/rank") return jsonResponse(200, { job_id: "r9" });
      if (url === API + "/job/r9") return jsonResponse(200, jobOf({ status: "done", results: rankDoc() }));
      return unexpectedFetch(url);
    });
    render(<SuiteScreen />); await tick(); await tick(10);
    expect(screen.getByLabelText("Device")).toHaveValue("all");
    done = true; await tick(1500); await tick(1500);
    expect(bodyOf(fetch, "/suite/rank")).toEqual({ paths: RUNNING.paths, reports_dir: RUNNING.out_dir, lang: "eng" });
  });
});
