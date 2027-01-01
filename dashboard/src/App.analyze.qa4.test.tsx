import { act } from "react";
import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { installFetch, jsonResponse, unexpectedFetch } from "./suite/testing/fetchMock";
import { legacyVideo } from "./suite/testing/fixtures";
import { shortNames } from "./compare/names";
import { versionTitles } from "./ui";

// QA round 4, DFIX4-A: B2 (Deep HDR10+ says what it read), B3 (one name per release on both screens), B8 (no live
// magnet link, copy only), B9b (no "Top score" badge next to the engine verdict). Synthetic names and links only.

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
const show = (items: unknown[]) => {
  localStorage.setItem("last_results", JSON.stringify(items));
  installFetch(unexpectedFetch);
  return render(<App />);
};

// Three synthetic releases of one film: two from the same group, one with a bracketed group in its file name.
const dn = (name: string) => `&dn=${encodeURIComponent(name)}`;
const LINKS = [
  "magnet:?xt=urn:btih:" + "1".repeat(40) + dn("Some.Film.2026.2160p.WEB-DL.DDP5.1.Atmos.DV.HDR.H.265-GRPA"),
  "magnet:?xt=urn:btih:" + "2".repeat(40) + dn("Some.Film.2026.2160p.WEB-DL.DV.HDR10Plus-GRPB"),
  "magnet:?xt=urn:btih:" + "3".repeat(40) + dn("Some.Film.2026.2160p.WEB.h265-GRPC"),
];
const FILES = ["Some.Film.2026.2160p.WEB-DL.DDP5.1.Atmos.DV.HDR.H.265-GRPA.mkv", "Some.Film.2026.2160p.WEB-DL.DV.HDR10+[Group B Team].mp4",
  "Some.Film.2026.2160p.WEB.h265-GRPC.mkv"];

describe("B3: Analyze names a magnet release as Compare does", () => {
  it("the legend shows the same short names Compare builds from the same links", () => {
    const { container } = show(FILES.map((f, i) => video(f, { magnet_uri: LINKS[i] })));
    const compareShorts = shortNames(versionTitles(LINKS.map((uri) => ({ path: null, uri }))));
    const legend = [...container.querySelectorAll(".legend-name")].map((n) => n.textContent);
    expect(legend).toEqual(compareShorts);
    expect(legend[1]).toBe("GRPB");
    expect(container.textContent).not.toContain("Group B Team (MP4)");
  });
  it("the card heading is the release title and the file inside the torrent stays on the next line", () => {
    const { container } = show(FILES.map((f, i) => video(f, { magnet_uri: LINKS[i] })));
    const headings = [...container.querySelectorAll(".result-file")].map((n) => n.textContent);
    expect(headings[0]).toBe("Some Film 2026 2160p WEB-DL DDP5.1 Atmos DV HDR H.265-GRPA");
    expect([...container.querySelectorAll(".result-path")].map((n) => n.textContent)).toEqual(FILES.map((f) => `D:\\Media\\${f}`));
  });
  it("several files of one torrent keep their own file names", () => {
    const { container } = show([video("Show.S01E01.mkv", { magnet_uri: LINKS[0] }), video("Show.S01E02.mkv", { magnet_uri: LINKS[0] })]);
    const legend = [...container.querySelectorAll(".legend-name")].map((n) => n.textContent);
    expect(legend[0]).not.toBe(legend[1]);
  });
  it("a link without a name keeps its file name: its number would not match the pasted order", () => {
    const { container } = show([1, 2].map((n) => video(`Film.${n}.mkv`, { magnet_uri: "magnet:?xt=urn:btih:" + `${n}`.repeat(40) })));
    expect([...container.querySelectorAll(".result-file")].map((n) => n.textContent)).toEqual(["Film.1.mkv", "Film.2.mkv"]);
    expect(container.textContent).not.toMatch(/Magnet \d \(/);
  });
  it("one helper names versions for both screens: magnets by title, files by name", () => {
    expect(versionTitles([{ path: "D:\\a\\Movie.mkv", uri: null }, { path: "D:\\b\\Movie.mkv", uri: null }]))
      .toEqual(["Movie.mkv (in a)", "Movie.mkv (in b)"]);
    expect(versionTitles([{ path: null, uri: "magnet:?xt=urn:btih:" + "a".repeat(40) }])).toEqual(["Magnet 1 (aaaaaaaa)"]);
  });
});

describe("B8: a magnet is copied, never opened", () => {
  it("no element on the Analyze screen links to a magnet: address", () => {
    const { container } = show(FILES.map((f, i) => video(f, { magnet_uri: LINKS[i] })));
    expect(container.querySelectorAll('a[href^="magnet:"]')).toHaveLength(0);
    expect(container.textContent).not.toContain("Open Magnet");
  });
  it("pressing Copy link puts the link on the clipboard and says so", async () => {
    const writeText = vi.fn(() => Promise.resolve());
    Object.defineProperty(navigator, "clipboard", { value: { writeText }, configurable: true });
    show([video(FILES[0], { magnet_uri: LINKS[0] })]);
    const buttons = screen.getAllByRole("button", { name: /^Copy the link of / });
    fireEvent.click(buttons[0]);
    await act(async () => { await vi.advanceTimersByTimeAsync(0); });
    expect(writeText).toHaveBeenCalledWith(LINKS[0]);
    expect(screen.getAllByText("Link copied.")[0]).toBeVisible();
  });
});

describe("review m2, m3, m8: copy buttons", () => {
  it.each([["refused", { writeText: () => Promise.reject(new Error("no")) }], ["missing", undefined]])("a %s clipboard is said", async (_what, clipboard) => {
    Object.defineProperty(navigator, "clipboard", { value: clipboard, configurable: true });
    show([video(FILES[0], { magnet_uri: LINKS[0] })]);
    fireEvent.click(screen.getAllByRole("button", { name: /^Copy the link of / })[0]);
    await act(async () => { await vi.advanceTimersByTimeAsync(0); });
    expect(screen.getAllByText("Could not copy the link.")[0]).toBeVisible();
    expect(screen.queryByText("Link copied.")).toBeNull();
  });
  it("every copy button in the source says what it copies, and no link is cut into the text", async () => {
    const source = (await import("./App.tsx?raw")).default as string;
    const uses = [...source.matchAll(/<MagnetLink\b[\s\S]*?\/>/g)].map((m) => m[0]);
    expect(uses.length).toBeGreaterThan(10);
    expect(uses.filter((u) => !/\bname=/.test(u))).toEqual([]);
    expect(source).not.toMatch(/magnet\w*\.slice\(/i);
  });
});

describe("B9b: no Top score badge next to the engine verdict", () => {
  it("with engine verdicts there is no badge and no best styling", () => {
    const { container } = show([video("a.mkv", { suite: engineOk }), video("b.mkv", { suite: engineOk })]);
    expect(container.textContent).not.toContain("Top score in this batch");
    expect(container.querySelector(".lb-best")).toBeNull();
    expect(container.querySelector(".result-card-best")).toBeNull();
    expect(container.textContent).toContain("SEE COMPARISON ENGINE");
  });
  it("without engine verdicts the old badge still shows", () => {
    const { container } = show([video("a.mkv"), video("b.mkv")]);
    expect(container.textContent).toContain("Top score in this batch");
    expect(container.querySelector(".lb-best")).not.toBeNull();
  });
});

describe("B2: the HDR10+ line says which places were read", () => {
  const hdr = (extra: Record<string, unknown>) => video("a.mkv", { hdr: "HDR10+", ...extra });
  it("a Deep scan names the places, and how many had HDR10+", () => {
    show([hdr({ hdr10_plus_status: "confirmed", hdr10_plus_frames: 1000, hdr10_plus_places_checked: ["head", "mid-1", "tail"],
      hdr10_plus_places_found: ["head", "tail"], hdr10_plus_deep: "all_places" })]);
    expect(screen.getByText("HDR10+: found in 2 of 3 places checked (start, middle, end), up to 500 frames each, not the whole film")).toBeVisible();
  });
  it("only the start read: the same sample words Compare uses", () => {
    show([hdr({ hdr10_plus_status: "confirmed", hdr10_plus_frames: 500, hdr10_plus_places_checked: ["head"], hdr10_plus_places_found: ["head"] })]);
    expect(screen.getByText("HDR10+: found; only the start was checked (up to 500 frames), not the whole film")).toBeVisible();
  });
  it("Deep on a file that gets no extra piece says so, without a size limit", () => {
    const { container } = show([hdr({ hdr10_plus_status: "negative", hdr10_plus_places_planned: ["head"], hdr10_plus_places_checked: ["head"], hdr10_plus_places_found: [], hdr10_plus_deep: "all_places" })]);
    expect(screen.getByText("HDR10+: none found; only the start was checked (up to 500 frames), not the whole film")).toBeVisible();
    expect(screen.getByText("Deep scan: this file is not large enough for an extra piece from the middle, so nothing extra was checked.")).toBeVisible();
    expect(container.textContent).not.toContain("15 GB");
  });
  it("places that could not be read are named", () => {
    show([
      hdr({ hdr10_plus_status: "confirmed", hdr10_plus_places_planned: ["head", "mid-1"], hdr10_plus_places_checked: ["head"], hdr10_plus_places_found: ["head"], hdr10_plus_deep: "some_places" }),
      { ...video("b.mp4"), hdr10_plus_status: "negative", hdr10_plus_places_planned: ["head", "mid-1", "mid-2", "tail"], hdr10_plus_places_checked: ["head", "mid-1"], hdr10_plus_places_found: [], hdr10_plus_deep: "some_places" },
    ]);
    expect(screen.getByText("Deep scan: the middle could not be read, so HDR10+ was not checked there.")).toBeVisible();
    expect(screen.getByText("Deep scan: 1 of 2 places in the middle and the end could not be read, so HDR10+ was not checked there.")).toBeVisible();
  });
  it("every planned place read: nothing is added to the line", () => {
    const { container } = show([hdr({ hdr10_plus_status: "confirmed", hdr10_plus_places_planned: ["head", "mid-1"], hdr10_plus_places_checked: ["head", "mid-1"], hdr10_plus_places_found: ["head", "mid-1"], hdr10_plus_deep: "all_places" })]);
    expect(screen.getByText("HDR10+: found in 2 of 2 places checked (start, middle), up to 500 frames each, not the whole film")).toBeVisible();
    expect(container.textContent).not.toContain("Deep scan:");
  });
  it("the Deep toggle no longer promises the whole runtime", () => {
    show([]);
    const toggle = screen.getByText("Deep HDR10+ scan").closest("label") as HTMLElement;
    expect(toggle.title).toBe("For large files, also downloads one or more small pieces from the middle of the film and tries to check HDR10+ there. Smaller files get no extra check. Only HDR10+ TVs use HDR10+; your Sony does not.");
  });
});

// LOW-SPACE: the backend's sentence is shown as it is, without a second, different cause in front of it.
describe("adding files with too little free space", () => {
  const SAID = "Not enough free space on drive C. Files added here are copied there first, which needs 20 GB free, and there are 14.5 GB. "
    + "Paste the file's path instead: that makes no copy. Or free some space and try again.";
  const answer = async (status: number, detail: string, act1: (c: HTMLElement) => void) => {
    installFetch((url) => /\/(analysis|analyze-multiple|analyze-path)\//.test(url) ? jsonResponse(status, { detail }) : unexpectedFetch(url));
    const { container } = render(<App />);
    act1(container);
    fireEvent.click(screen.getByRole("button", { name: /^Analyze (File|\d+ Files|Path)/ }));
    await act(async () => { await vi.advanceTimersByTimeAsync(50); });
    return container.querySelector(".error-box")?.textContent;
  };
  const files = (n: number) => (c: HTMLElement) => {
    fireEvent.change(c.querySelector('input[type="file"]')!, { target: { files: Array.from({ length: n }, (_, i) => new File(["x"], `film${i}.mkv`)) } });
  };
  it.each([1, 2])("%i file(s)", async (n) => { expect(await answer(507, SAID, files(n))).toBe(SAID); });
  it("another error that happens to hold 507 is not called a full disk", async () => {
    const path = (c: HTMLElement) => { fireEvent.change(c.querySelector("#video-path")!, { target: { value: "D:\\Film 507.mkv" } }); };
    expect(await answer(404, "File not found: Film 507.mkv", path)).toBe("File not found: Film 507.mkv");
  });
});
