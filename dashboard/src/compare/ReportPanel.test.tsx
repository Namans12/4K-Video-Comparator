import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { ReportPanel } from "./ReportPanel";
import { asRunDetail } from "./types";
import type { ReportRef } from "./types";
import { localFullBoth } from "./testing/fixtures";
import { API } from "../suite/config";
import { callsTo, installFetch, jsonResponse, unexpectedFetch } from "../suite/testing/fetchMock";

const reportsOf = () => asRunDetail(localFullBoth()).result!.reports;
async function sha256(text: string): Promise<string> {
  const { createHash } = await vi.importActual<{ createHash: (a: string) => { update: (t: string) => { digest: (e: string) => string } } }>("node:crypto");
  return createHash("sha256").update(text).digest("hex");
}

describe("ReportPanel", () => {
  it("lists only the run's registry reports with relative view and export links", () => {
    installFetch(unexpectedFetch);
    render(<ReportPanel reports={reportsOf()} />);
    const list = screen.getByRole("list", { name: "Reports" });
    const items = within(list).getAllByRole("listitem");
    // the visible title comes from the two version names; the file on disk keeps its own name
    expect(items.map((i) => i.querySelector(".compare-path")?.textContent)).toEqual(["A.mkv vs B.mkv", "A.mkv vs C.mkv", "B.mkv vs C.mkv"]);
    expect(items).toHaveLength(3);
    for (const link of within(list).getAllByRole("link", { name: /Export/ })) {
      expect(link.getAttribute("href")).toMatch(/^\/comparison\/runs\/run-0002\/reports\/[0-9a-f]+\?download=1$/);
      expect(link).toHaveAttribute("download", expect.stringMatching(/^[A-C]_vs_[A-C]_accurate_[0-9a-f]+\.json$/));
    }
    expect(document.body.innerHTML).not.toMatch(/file:|[A-Za-z]:\\/);
  });

  it("N16: a file name or version name that looks like markup is shown as plain text", () => {
    installFetch(unexpectedFetch);
    const evil = 'Film <img src=x onerror=alert(1)> & "q".mkv';
    const reports = reportsOf().map((r, i) => i === 0 ? { ...r, pair: [evil, "B.mkv"] as [string, string] } : r);
    render(<ReportPanel reports={reports} versions={[evil, "B.mkv", "C.mkv"]} />);
    expect(document.querySelector("img")).toBeNull();
    expect(document.querySelector("[onerror]")).toBeNull();
    expect(document.body.textContent).toContain("<img src=x onerror=alert(1)>");
  });

  it("shows a JSON report as text after checking its hash, and refuses changed bytes", async () => {
    const [first, second] = reportsOf();
    const body = JSON.stringify({ verdict: "<script>alert(1)</script>", winner: "A.mkv" });
    const good: ReportRef = { ...first, sha256: await sha256(body) };      // test-only: hash of the bytes served below
    const fetch = installFetch((url) => {
      if (url === `${API}${good.url}` || url === `${API}${second.url}`) return jsonResponse(200, body);
      return unexpectedFetch(url);
    });
    render(<ReportPanel reports={[good, second]} />);
    fireEvent.click(screen.getByRole("button", { name: "View report A.mkv vs B.mkv" }));
    const viewer = await screen.findByRole("region", { name: "Report A.mkv vs B.mkv" });
    expect(await within(viewer).findByText(/"verdict": "<script>alert\(1\)<\/script>"/)).toBeInTheDocument();
    expect(viewer.querySelector("script")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "View report A.mkv vs C.mkv" }));
    const refused = await screen.findByRole("region", { name: "Report A.mkv vs C.mkv" });
    await waitFor(() => expect(refused).toHaveTextContent("This report changed after the run, so it is not shown."));
    expect(refused).not.toHaveTextContent("winner");
    expect(callsTo(fetch, good.url)).toHaveLength(1);
  });

  it("opens an HTML report only in a sandboxed frame without scripts", () => {
    installFetch(unexpectedFetch);
    const html: ReportRef = { ...reportsOf()[0], kind: "html", name: "A_vs_B_accurate_f5fe396524.html" };
    render(<ReportPanel reports={[html]} />);
    fireEvent.click(screen.getByRole("button", { name: "View report A.mkv vs B.mkv" }));
    const frame = screen.getByTitle("Report A.mkv vs B.mkv");
    expect(frame.tagName).toBe("IFRAME");
    expect(frame.getAttribute("sandbox")).toBe("");
    expect(frame.getAttribute("src")).toBe(`${API}${html.url}?download=0&theme=dark`);
    expect(frame).not.toHaveAttribute("srcdoc");
  });

  it("U2 A10 asks for the report in the app theme and reloads it when the theme changes", async () => {
    installFetch(unexpectedFetch);
    const html: ReportRef = { ...reportsOf()[0], kind: "html", name: "A_vs_B_accurate_f5fe396524.html" };
    try {
      document.documentElement.setAttribute("data-theme", "light");
      render(<ReportPanel reports={[html]} />);
      fireEvent.click(screen.getByRole("button", { name: "View report A.mkv vs B.mkv" }));
      expect(screen.getByTitle("Report A.mkv vs B.mkv").getAttribute("src")).toBe(`${API}${html.url}?download=0&theme=light`);
      expect(screen.getByTitle("Report A.mkv vs B.mkv").getAttribute("sandbox")).toBe("");
      document.documentElement.removeAttribute("data-theme");
      await waitFor(() => expect(screen.getByTitle("Report A.mkv vs B.mkv").getAttribute("src")).toBe(`${API}${html.url}?download=0&theme=dark`));
      // Export keeps the original bytes: no theme in its link.
      expect(screen.getByRole("link", { name: "Export report A.mkv vs B.mkv" }).getAttribute("href")).toBe(`${API}${html.url}?download=1`);
    } finally { document.documentElement.removeAttribute("data-theme"); }
  });

  it("builds the title from the distinguishing part of the two version names", () => {
    const ref: ReportRef = { ...reportsOf()[0], pair: undefined, kind: "html", name: "BYNDR_vs_Ben_The_Men_accurate_f5fe396524.html" };
    render(<ReportPanel reports={[ref]} versions={["BYNDR.mkv", "Ben The Men.mp4"]} />);
    expect(screen.getByText("BYNDR.mkv vs Ben The Men.mp4")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Export report BYNDR.mkv vs Ben The Men.mp4" })).toHaveAttribute("download", ref.name);
    expect(screen.queryByText(ref.name)).toBeNull();
  });

  it("gives two reports of the same pair different button names", () => {
    const first = reportsOf()[0];
    const web: ReportRef = { ...first, report_id: "r-web", kind: "html", name: "A_vs_B_accurate_f5fe396524.html" };
    const text: ReportRef = { ...first, report_id: "r-text", kind: "text", name: "A_vs_B_accurate_f5fe396524.txt" };
    render(<ReportPanel reports={[web, text]} />);
    expect(screen.getByRole("button", { name: "View report A.mkv vs B.mkv (web report)" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "View report A.mkv vs B.mkv (text report)" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Export report A.mkv vs B.mkv (web report)" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Export report A.mkv vs B.mkv (text report)" })).toBeInTheDocument();
  });

  it("says plainly when a run has no reports", () => {
    render(<ReportPanel reports={[]} />);
    expect(screen.getByText("This run produced no report files.")).toBeInTheDocument();
  });

  it("L-8: a version keeps the short name the answer gave it, even when another version has no report", () => {
    installFetch(unexpectedFetch);
    const base = "Movie.2026.2160p.WEB-DL";
    const refs = reportsOf().slice(0, 1).map((r) => ({ ...r, pair: [`${base}.DV.mkv`, `${base}.HDR.mkv`] as [string, string] }));
    const shortByFile = new Map([[`${base}.DV.mkv`, "DV (MKV)"], [`${base}.HDR.mkv`, "HDR (MKV)"]]);
    render(<ReportPanel reports={refs} shortByFile={shortByFile} />);
    expect(screen.getByText("DV (MKV) vs HDR (MKV)")).toBeInTheDocument();
  });

  it("A02, X4, X5: each report shows its own pair in its own order, never X vs X, and the list is sorted by pair", () => {
    const first = reportsOf()[0];
    const NAMES = {
      byndr: "Spider-Man.Brand.New.Day.2026.2160p.iT.WEB-DL.DDP5.1.Atmos.DV.HDR.H.265-BYNDR.mkv",
      ben: "Spider-Man.Brand.New.Day.2026.2160p.iT.WEB-DL.DV.HDR10+[Ben The Men].mp4",
      ethel: "Spider-Man.Brand.New.Day.2026.2160p.WEB.h265-ETHEL.mkv",
    };
    const stem = "Spider-Man.Brand.New.Day.2026_vs_Spider-Man.Brand.New.Day.2026_accurate";
    const mk = (id: string, hash: string, kind: ReportRef["kind"], pair: [string, string]): ReportRef => ({
      ...first, report_id: id, kind, name: `${stem}_${hash}.${kind === "json" ? "json" : "txt"}`, pair,
    });
    const refs = [
      mk("r3", "cc", "json", [NAMES.ben, NAMES.ethel]),
      mk("r1", "aa", "json", [NAMES.ethel, NAMES.byndr]),                    // the report's own order is ETHEL first
      mk("r2", "bb", "json", [NAMES.byndr, NAMES.ben]),
      mk("r1t", "aa", "text", [NAMES.ethel, NAMES.byndr]),
    ];
    render(<ReportPanel reports={refs} />);
    const titles = within(screen.getByRole("list", { name: "Reports" })).getAllByRole("listitem")
      .map((i) => i.querySelector(".compare-path")?.textContent);
    expect(new Set(titles).size).toBe(3);
    expect(titles).toEqual([...titles].sort((a, b) => (a ?? "").localeCompare(b ?? "")));
    expect(titles).toContain("ETHEL (MKV) vs BYNDR (MKV)");
    expect(titles).not.toContain("BYNDR (MKV) vs ETHEL (MKV)");
    for (const t of titles) { const [x, y] = (t ?? "").split(" vs "); expect(x).not.toBe(y); }
    // the accessible names keep the orientation too
    expect(screen.getByRole("button", { name: "View report ETHEL (MKV) vs BYNDR (MKV) (comparison data)" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Export report ETHEL (MKV) vs BYNDR (MKV) (text report)" })).toBeInTheDocument();
  });
});
