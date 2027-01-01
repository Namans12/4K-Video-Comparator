import { act } from "react";
import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import { API } from "../suite/config";
import { installFetch, jsonResponse, unexpectedFetch } from "../suite/testing/fetchMock";
import { devicesDoc, suiteSettings, versionInfo } from "../suite/testing/fixtures";

vi.mock("../app/AppControls", () => ({ AppConnection: () => <div aria-label="App connection" /> }));
afterEach(() => { vi.unstubAllEnvs(); vi.restoreAllMocks(); });
beforeEach(() => { vi.stubEnv("PROD", true); vi.useFakeTimers(); vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true); sessionStorage.setItem("welcome_seen", "1"); });

const tick = async () => { for (let i = 0; i < 6; i++) await act(async () => { await vi.advanceTimersByTimeAsync(0); }); };
const FOCUSABLE = "a[href], button, input, select, textarea, [tabindex], [contenteditable], audio[controls], video[controls], summary, details";

/** N16: a summary is the only focusable thing in its own row. It holds no button, link or field, and is never hidden from assistive tech. */
function problems(root: ParentNode): string[] {
  const out: string[] = [];
  root.querySelectorAll("summary").forEach((s) => {
    const inner = s.querySelectorAll(FOCUSABLE);
    if (inner.length > 0) out.push(`interactive descendant in summary "${s.textContent}"`);
    if (s.hasAttribute("tabindex")) out.push(`tabindex on summary "${s.textContent}"`);
    if (s.getAttribute("aria-hidden") === "true") out.push(`aria-hidden summary "${s.textContent}"`);
  });
  return out;
}

describe("N16: no interactive element inside a summary", () => {
  function setup() {
    return installFetch((url, init) => {
      if (url === API + "/suite/version") return jsonResponse(200, versionInfo());
      if (url === API + "/suite/devices") return jsonResponse(200, devicesDoc());
      if (url === API + "/suite/settings") return jsonResponse(200, suiteSettings());
      if (url === API + "/suite/compare/state") return jsonResponse(404, { detail: "Not Found" }); // an app without this read (DFIX2 attach tests: suiteAttach.test.tsx)
      if (url === API + "/comparison/runs" && init?.method !== "POST") return jsonResponse(200, { runs: [] });
      return unexpectedFetch(url);
    });
  }
  it("Compare, Advanced > Analyze and Advanced > Suite have none", async () => {
    setup(); render(<App />); await tick();
    expect(problems(document.body)).toEqual([]);
    fireEvent.click(screen.getByRole("tab", { name: "Advanced" })); await tick();
    expect(document.querySelectorAll("summary").length).toBeGreaterThan(0);
    expect(problems(document.body)).toEqual([]);
    fireEvent.click(screen.getByRole("tab", { name: "Suite (all devices)" })); await tick();
    expect(problems(document.body)).toEqual([]);
  });
  it("the checker itself catches a button in a summary", () => {
    const { container } = render(<details><summary>Title <button type="button">x</button></summary>body</details>);
    expect(problems(container)).toHaveLength(1);
  });
});
