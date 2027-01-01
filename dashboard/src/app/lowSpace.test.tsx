// QA round 4, LOW-SPACE: too little free space is named with the drive, the need and what is free, on every screen.
// @ts-expect-error Node APIs are used only by the test emitter, outside browser types.
import { mkdtempSync } from "node:fs";
// @ts-expect-error Node APIs are used only by the test emitter, outside browser types.
import { resolve } from "node:path";
// @ts-expect-error Node APIs are used only by the test emitter, outside browser types.
import { execFileSync } from "node:child_process";
// @ts-expect-error Node APIs are used only by the test emitter, outside browser types.
import process from "node:process";
import { act } from "react";
import { render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AppConnection, AppControls } from "./AppControls";
import { parseAppStatus } from "./api";
import type { AppStatus } from "./api";
import { lowSpaceNotice, publishAppStatus } from "./status";
import { CompareScreen } from "../compare/CompareScreen";
import { ComparisonResult } from "../compare/ComparisonResult";
import type { RunResult } from "../compare/types";
import { localFullBoth, publicSnapshotsHttp } from "../compare/testing/fixtures";
import type { Json } from "../compare/testing/fixtures";
import { JobMessage } from "../suite/JobMessage";
import { ComparePanel } from "../suite/ComparePanel";
import { API } from "../suite/config";
import { installFetch, jsonResponse, unexpectedFetch } from "../suite/testing/fetchMock";
import { devicesDoc, versionInfo07 } from "../suite/testing/fixtures";

// The rows come from the real preflight: 15.6 billion bytes free (14.5 GB as Windows Explorer counts), 20 GB needed, and (with no release there) every other check failing.
const root = mkdtempSync(resolve(process.env.VIDEOLYZER_DATA_ROOT!, "../low-space-"));
const code = "import sys,json,types;from pathlib import Path;import app_preflight as p;"
  + "p.shutil.disk_usage=lambda _:types.SimpleNamespace(free=15_600_000_000);"
  + "print(json.dumps(p.preflight(Path(sys.argv[1]),{'required_free_bytes':20*2**30},Path(sys.argv[1])/'data')))";
const failing = JSON.parse(execFileSync(process.env.VIDEOLYZER_TEST_PYTHON || resolve(".venv/Scripts/python.exe"),
  ["-B", "-c", code, root], { encoding: "utf8", windowsHide: true })) as AppStatus["checks"];
const okBut = (...bad: string[]) => failing.map((c) => bad.includes(c.id) ? c : { ...c, status: "ok" as const, message: "fine" });
const ALONE = okBut("space"), BESIDE = okBut("space", "models"), MAGNETS = okBut("space", "magnet_runtime");

const drive = /drive ([A-Z])\./.exec(failing.find((c) => c.id === "space")!.message)![1];
const SPACE = `Not enough free space on drive ${drive}. A Full comparison needs 20 GB free, and there are 14.5 GB. Free some space and try again.`;
const QUICK = " Quick still works for files.";
const SUITE = `Fast and Accurate both need 20 GB free on drive ${drive}, and there are 14.5 GB. Free some space and try again.`;
const SUITE_QUICK = " Quick on the Compare screen still works for files.";
const BROKEN = "One part of the app is not working. Open More, then Details, for the technical text.";
const status = (checks: AppStatus["checks"], jobs: AppStatus["active_jobs"] = []): AppStatus => parseAppStatus({
  schema: "videosuite-app-status/1", build_id: "b", install_id: "i", session_id: "s", origin: "http://127.0.0.1:8000",
  ready: true, quit_pending: false, checks, active_jobs: jobs });
const tick = (ms = 0) => act(async () => { await vi.advanceTimersByTimeAsync(ms); });

beforeEach(() => { vi.useFakeTimers(); vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true); });
afterEach(() => { act(() => publishAppStatus(null)); vi.useRealTimers(); vi.unstubAllGlobals(); });

describe("the notice at the bottom", () => {
  const strip = (checks: AppStatus["checks"], jobs?: AppStatus["active_jobs"]) => {
    vi.stubGlobal("fetch", vi.fn(async () => jsonResponse(200, { status: "running" })));
    render(<AppControls status={status(checks, jobs)} onReconnect={vi.fn()} />);
    return [...document.querySelectorAll(".app-strip-alerts .ui-notice")].map((n) => n.textContent);
  };
  it("space is the only problem: only that is said", () => { expect(strip(ALONE)).toEqual([SPACE + QUICK]); });
  it("another problem beside it keeps its words", () => { expect(strip(BESIDE)).toEqual([BROKEN, SPACE]); });
  it("a problem with magnet links does not stop Quick for files", () => { expect(strip(MAGNETS)).toEqual([BROKEN, SPACE + QUICK]); });
  it("nothing about space without that problem", () => { expect(strip(okBut("models"))).toEqual([BROKEN]); });
  it("a space check that could not run is an ordinary problem", () => {
    expect(strip(ALONE.map((c) => c.id === "space" ? { ...c, message: "invalid required free space" } : c))).toEqual([BROKEN]);
  });
  it("is quiet while a comparison is already running", () => {
    expect(strip(ALONE, [{ job_id: "1", kind: "comparison_run", status: "running", current: "" }])).toEqual([]);
  });
});

describe("Compare", () => {
  async function planned(depth: "full" | "quick") {
    const job = publicSnapshotsHttp().plan_job as Json;
    const run = { ...(job.run as Json), request: { ...((job.run as Json).request as Json), depth } };
    let checks = ALONE;
    installFetch((url, init) => {
      if (url === `${API}/app/status`) return jsonResponse(200, status(checks));
      if (url === `${API}/suite/version`) return jsonResponse(200, versionInfo07());
      if (url === `${API}/suite/devices`) return jsonResponse(200, devicesDoc());
      if (url === `${API}/comparison/runs` && init?.method !== "POST") return jsonResponse(200, { runs: [run] });
      if (url === `${API}/comparison/runs/run-0001`) return jsonResponse(200, { run, result: null });
      if (url.startsWith(`${API}/job/`)) return jsonResponse(200, { ...job, run });
      return unexpectedFetch(url);
    });
    render(<><CompareScreen /><AppConnection enabled /></>);
    for (let i = 0; i < 3; i += 1) await tick(10);
    return (next: AppStatus["checks"]) => { checks = next; };
  }
  const card = () => screen.getByRole("heading", { name: /can be compared/ }).closest("section")!;
  it("the plan of a Full run says it before Start, and stops saying it once space is freed", async () => {
    const answer = await planned("full");
    expect(card()).toHaveTextContent(SPACE + QUICK);
    expect(screen.getByRole("button", { name: "Start" })).toBeInTheDocument();
    answer(okBut());
    await tick(2100);
    expect(document.body).not.toHaveTextContent("Not enough free space");
  });
  it("the plan of a Quick run does not", async () => {
    await planned("quick");
    expect(card()).not.toHaveTextContent("Not enough free space");
  });

  function refused(kind: string, message: string) {
    const result = JSON.parse(JSON.stringify(localFullBoth().result)) as Json;
    Object.assign(result, { overall: null, device: null, reports: [], pair_notes: [], completed_stages: ["planning", "facts"],
      failures: [{ candidate_id: null, stage: "pixels", kind, message }] });
    (result.snapshot as Json).stage = "error";
    render(<ComparisonResult result={result as unknown as RunResult} devices={devicesDoc()} />);
    const missing = screen.getByRole("region", { name: "What is missing" });
    return { notices: [...missing.querySelectorAll(".ui-notice")].map((n) => n.textContent),
      card: screen.getByRole("region", { name: "Best overall" }).textContent };
  }
  it("a refused run says why, and does not only advise to run it again", () => {
    const shown = refused("disk_space", SPACE + QUICK);
    expect(shown.notices).toEqual([SPACE + QUICK]);
    expect(shown.card).toContain("There was not enough free space for this comparison, so it did not start.");
    expect(shown.card).not.toContain("Run it again");
  });
  it("with another problem the earlier words stay and the space is added", () => {
    const shown = refused("unavailable", `The comparison could not finish. ${SPACE}`);
    expect(shown.notices).toEqual(["This run stopped with a problem; anything shown is partial.", `The comparison could not finish. ${SPACE} (picture comparison)`]);
    expect(shown.card).toContain("Run it again");
  });
});

describe("Suite", () => {
  const job = { status: "error", current: "", errorDetail: null, unreachable: false, cancelRequested: false, cancelFailed: false } as const;
  it("a refused comparison says why, without the engine or a repair", () => {
    render(<JobMessage label="Comparison" job={{ ...job, errorKind: "disk_space", error: SPACE + QUICK }} />);
    expect(screen.getByRole("alert").textContent).toBe(SUITE + SUITE_QUICK);
  });
  it("with another problem both are said, and the raw text stays under Details", () => {
    const raw = `Full comparison is unavailable: models. Repair the matching offline installation. Metadata analysis is still available. ${SPACE}`;
    render(<JobMessage label="Comparison" job={{ ...job, errorKind: "unavailable", error: raw }} />);
    expect(screen.getByRole("alert").querySelector("p")!.textContent).toBe(`The comparison engine is not installed or cannot be started. ${SUITE}`);
    expect(screen.getByText(raw).closest("details")).not.toBeNull();
  });
  it.each([["alone", ALONE, SUITE + SUITE_QUICK], ["beside another problem", BESIDE, SUITE]])("says it before Compare and rank is pressed, %s", (_, checks, said) => {
    act(() => publishAppStatus(status(checks)));
    render(<ComparePanel paths={["D:\\a.mkv", "D:\\b.mkv"]} options={{}} disabledReason={null} devices={devicesDoc()} onSettingsBlock={vi.fn()} />);
    expect(screen.getByText(said)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Compare and rank" })).toBeEnabled();
  });
});

it("no status yet means nothing to say", () => { expect(lowSpaceNotice(null)).toBeNull(); });
