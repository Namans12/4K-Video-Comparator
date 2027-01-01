import { describe, expect, it } from "vitest";
import { render, screen } from "@testing-library/react";
import { Disclosure, ErrorBox, Notice } from "./index";
// @ts-expect-error Node APIs are used only by this test, outside browser types.
import { readFileSync } from "node:fs";
// @ts-expect-error Node APIs are used only by this test, outside browser types.
import { join } from "node:path";
// @ts-expect-error Node APIs are used only by this test, outside browser types.
import process from "node:process";

const cssText = (f: string): string => readFileSync(join(process.cwd(), "src", f), "utf8") as string;
const indexCss = cssText("index.css");
const uiCss = cssText("ui/ui.css");

describe("ErrorBox", () => {
  it("is an alert with one sentence and closed details", () => {
    const { container } = render(<ErrorBox message="Nope." details="HTTP 500: boom" />);
    expect(screen.getByRole("alert").className).toContain("error-box");
    expect(screen.getByText("Nope.")).toBeTruthy();
    const d = container.querySelector("details")!;
    expect(d.open).toBe(false);
    expect(d.textContent).toContain("HTTP 500: boom");
  });
  it("has no details area without details", () => {
    const { container } = render(<ErrorBox message="Nope." />);
    expect(container.querySelector("details")).toBeNull();
  });
});

describe("Notice", () => {
  it("shows the text and a closed Why? only when given more", () => {
    const { container, rerender } = render(<Notice>Careful.</Notice>);
    expect(container.querySelector(".ui-notice")).toBeTruthy();
    expect(container.querySelector("details")).toBeNull();
    rerender(<Notice more="Long reason.">Careful.</Notice>);
    expect(screen.getByText("Why?")).toBeTruthy();
    expect((container.querySelector("details") as HTMLDetailsElement).open).toBe(false);
  });
});

describe("Disclosure", () => {
  it("is closed by default and open on request", () => {
    const { container, rerender } = render(<Disclosure summary="More">Body</Disclosure>);
    const d = () => container.querySelector("details.ui-disclosure") as HTMLDetailsElement;
    expect(d().open).toBe(false);
    rerender(<Disclosure summary="More" open>Body</Disclosure>);
    expect(d().open).toBe(true);
  });
});

describe("U1 layout and focus contracts", () => {
  it("A12: focus scrolling leaves room for the fixed footer and the pill input covers its pill", () => {
    const m = /scroll-padding-bottom:\s*(\d+)px/.exec(indexCss);
    expect(m).not.toBeNull();
    expect(Number(m![1])).toBeGreaterThanOrEqual(48);
    const rule = /\.ui-choice input\s*\{([^}]*)\}/.exec(uiCss)![1];
    expect(rule).toMatch(/inset:\s*0/);
    expect(rule).toMatch(/width:\s*100%/);
  });
  it("A16: fit tables can shrink inside a card", () => {
    expect(uiCss).toMatch(/\.ui-table-fit-wrap\s*\{\s*min-width:\s*0/);
    expect(uiCss).toMatch(/\.ui-table-fit th:first-child[^{]*\{\s*min-width:\s*0/);
  });
  it("TABLE-WRAP: only the file name column may break inside a word; the other words stay whole", () => {
    const anywhere = [...uiCss.matchAll(/([^{}]*\.ui-table-fit[^{}]*)\{[^}]*overflow-wrap:\s*anywhere/g)].map((m) => m[1].replace(/\/\*[\s\S]*?\*\//g, "").trim());
    expect(anywhere).toEqual([".ui-table-fit td:first-child"]);
    // a long place ("Not enough information") wraps between its words, it does not squeeze the file name
    expect(uiCss).not.toMatch(/\.ui-table-fit td:nth-child\(2\)[^{]*\{\s*white-space:\s*nowrap/);
  });
  it("A16: the Place column header never breaks mid-word", () => {
    expect(uiCss).toMatch(/\.ui-table-fit th:nth-child\(2\)[^{]*\{\s*white-space:\s*nowrap/);
  });
  it("A06/N16: a hidden summary is display none, not focusable under aria-hidden, and the section stays open", () => {
    const { container } = render(<Disclosure summary="Hidden" summaryHidden>body</Disclosure>);
    const summary = container.querySelector("summary")!;
    expect(summary.hasAttribute("hidden")).toBe(true);
    expect(summary.hasAttribute("tabindex")).toBe(false);
    expect(container.querySelector("[aria-hidden]")).toBeNull();
    expect(container.querySelector("details")).toHaveAttribute("open");
    expect(uiCss).toMatch(/\.ui-disclosure > summary\[hidden\]\s*\{\s*display:\s*none/);
  });
  it("N16: a normal summary keeps native keyboard activation (a real summary, no tabindex override)", () => {
    const { container } = render(<Disclosure summary="More">body</Disclosure>);
    const summary = container.querySelector("summary")!;
    expect(summary.hasAttribute("tabindex")).toBe(false);
    expect(summary.closest("details")).not.toBeNull();
  });
});
