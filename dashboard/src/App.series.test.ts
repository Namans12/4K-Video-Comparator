import { beforeAll, describe, expect, it, vi } from "vitest";
import appSource from "./App.tsx?raw";

let css = "";
beforeAll(async () => {
  const { readFileSync } = await vi.importActual<{ readFileSync: (path: string, encoding: "utf8") => string }>("node:fs");
  css = readFileSync("src/App.css", "utf8").replace(/\r\n/g, "\n");
});

// A11/R03: every series colour is used as small text, so it must reach WCAG AA (4.5:1) on the surfaces it sits on.
function luminance(hex: string): number {
  const [r, g, b] = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255)
    .map((v) => (v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4)));
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}
export function contrast(a: string, b: string): number {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (hi + 0.05) / (lo + 0.05);
}

function block(start: RegExp): string {
  const i = css.search(start);
  expect(i).toBeGreaterThanOrEqual(0);
  return css.slice(i, css.indexOf("}", i));
}
const seriesOf = (text: string) => [1, 2, 3, 4, 5].map((n) => {
  const m = new RegExp(`--series-${n}:\\s*(#[0-9a-fA-F]{6})`).exec(text);
  expect(m, `--series-${n}`).not.toBeNull();
  return (m as RegExpExecArray)[1];
});
const token = (text: string, name: string) => (new RegExp(`${name}:\\s*(#[0-9a-fA-F]{6})`).exec(text) as RegExpExecArray)[1];

describe("series colours (A11, R03)", () => {
  const dark = () => block(/^\.app-shell \{/m);
  const light = () => block(/^\.app-shell\.theme-light,/m);

  it("light theme: every series reaches 4.5:1 on white and on the page grey", () => {
    const pageGrey = token(light(), "--page-bg");
    for (const c of seriesOf(light())) {
      expect(contrast(c, "#ffffff"), c).toBeGreaterThanOrEqual(4.5);
      expect(contrast(c, pageGrey), c).toBeGreaterThanOrEqual(4.5);
    }
  });

  it("dark theme: every series reaches 4.5:1 on the page and the card", () => {
    for (const c of seriesOf(dark())) {
      expect(contrast(c, token(dark(), "--page-bg")), c).toBeGreaterThanOrEqual(4.5);
      expect(contrast(c, "#1d1d1f"), c).toBeGreaterThanOrEqual(4.5);
    }
  });

  it("the gold is not the light theme's series colour", () => {
    expect(seriesOf(light())[0].toLowerCase()).not.toBe("#ffd700");
  });

  it("the screen reads the theme tokens, not fixed hex colours", () => {
    expect(appSource).not.toMatch(/FILE_COLORS = \["#/);
    expect(appSource.toLowerCase()).not.toContain("#ffd700");
    expect(css).not.toMatch(/\.hierarchy-list li:nth-child\(1\) \{[^}]*#ffd700/i);
    expect(css).not.toMatch(/\.quick-ranking \.r1\s*\{[^}]*#ffd700/i);
  });

  it("L-1: no hex alpha is glued onto a theme variable", () => {
    expect(appSource).not.toMatch(/color \+ "[0-9a-fA-F]{2}"/);
    expect(appSource).toContain("color-mix(in srgb, ${color} 27%, transparent)");
  });

  it("the contrast helper itself is right (gold on white is 1.4)", () => {
    expect(contrast("#ffd700", "#ffffff")).toBeCloseTo(1.4, 1);
    expect(contrast("#000000", "#ffffff")).toBeCloseTo(21, 0);
  });
});

// A11 remainder: the result card's score and tag text, measured on the surfaces they really sit on.
type RGB = [number, number, number];
const toRgb = (hex: string): RGB => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16)) as RGB;
const over = (fg: RGB, alpha: number, bg: RGB): RGB => fg.map((v, i) => v * alpha + bg[i] * (1 - alpha)) as RGB;
const hexOf = (c: RGB) => `#${c.map((v) => Math.round(v).toString(16).padStart(2, "0")).join("")}`;

describe("result card colours (A11 remainder)", () => {
  const light = () => block(/^\.app-shell\.theme-light,/m);
  const dark = () => block(/^\.app-shell \{/m);
  const WHITE = toRgb("#ffffff");

  it("the Quality score colours are theme tokens, not fixed hex", () => {
    expect(appSource).not.toMatch(/return "#[0-9a-fA-F]{6}"/);
    expect(appSource).toContain('"var(--score-high)"');
    expect(appSource).not.toMatch(/verdict === "good" \? "#/);
  });

  it("light theme: every score colour reaches 4.5:1 on the white card and on the blue score panel", () => {
    const panel = over(toRgb("#2266e3"), 0.08, WHITE);
    for (const name of ["--score-high", "--score-mid", "--score-low"]) {
      const c = token(light(), name);
      expect(contrast(c, "#ffffff"), `${name} on card`).toBeGreaterThanOrEqual(4.5);
      expect(contrast(c, hexOf(panel)), `${name} on panel`).toBeGreaterThanOrEqual(4.5);
      expect(contrast(c, token(light(), "--page-bg")), `${name} on page`).toBeGreaterThanOrEqual(4.5);
    }
  });

  it("dark theme: every score colour reaches 4.5:1 on the card and on the page", () => {
    for (const name of ["--score-high", "--score-mid", "--score-low"]) {
      expect(contrast(token(dark(), name), "#1d1d1f"), name).toBeGreaterThanOrEqual(4.5);
      expect(contrast(token(dark(), name), token(dark(), "--page-bg")), name).toBeGreaterThanOrEqual(4.5);
    }
  });

  it("light theme: the small labels in the card reach 4.5:1 on their own surfaces", () => {
    const panel = hexOf(over(toRgb("#2266e3"), 0.08, WHITE));
    const okTag = hexOf(over(toRgb("#30d158"), 0.14, WHITE));
    const badTag = hexOf(over(toRgb("#ff453a"), 0.14, WHITE));
    const warnBlock = over(toRgb("#ff9f0a"), 0.07, WHITE);
    const cmd = hexOf(over([0, 0, 0], 0.06, warnBlock));
    const soft = token(light(), "--soft-text");
    expect(contrast(soft, "#ffffff"), "soft text on card").toBeGreaterThanOrEqual(4.5);
    expect(contrast(soft, panel), "label on score panel").toBeGreaterThanOrEqual(4.5);
    expect(contrast(token(light(), "--good-text"), okTag), "USB ok tag").toBeGreaterThanOrEqual(4.5);
    expect(contrast(token(light(), "--bad-text"), badTag), "USB fail tag").toBeGreaterThanOrEqual(4.5);
    expect(contrast(token(light(), "--warn-text"), cmd), "conversion command").toBeGreaterThanOrEqual(4.5);
  });
});

describe("small hints, chips and selected tabs (QA4 A11Y-contrast)", () => {
  const read = async (file: string) => {
    const { readFileSync } = await vi.importActual<{ readFileSync: (path: string, encoding: "utf8") => string }>("node:fs");
    return readFileSync(file, "utf8").replace(/\r\n/g, "\n");
  };
  const themes = () => ({ dark: block(/^\.app-shell \{/m), light: block(/^\.app-shell\.theme-light,/m) });
  /** The body of the last rule with exactly this selector. */
  const rule = (source: string, selector: string) => {
    const text = source.replace(/ {2,}/g, " ");
    const at = text.lastIndexOf(`\n${selector} {`);
    expect(at, selector).toBeGreaterThanOrEqual(0);
    return text.slice(at, text.indexOf("}", at));
  };

  it("a selected tab has the white text of the other blue buttons, in both themes", () => {
    const tab = rule(css, ".app-tab-active");
    expect(tab).toMatch(/[^-]color: #fff;/);
    expect(contrast("#ffffff", token(themes().dark, "--tab-active-bg"))).toBeGreaterThanOrEqual(4.5);
    expect(contrast("#ffffff", token(themes().light, "--accent"))).toBeGreaterThanOrEqual(4.5);
  });

  it("the hint inside a selected choice is as readable as the choice itself", async () => {
    expect(rule(await read("src/ui/ui.css"), ".ui-choice input:checked + .ui-choice-face .ui-choice-hint")).toMatch(/[^-]color: #fff;/);
    for (const theme of Object.values(themes())) expect(contrast("#ffffff", token(theme, "--accent"))).toBeGreaterThanOrEqual(4.5);
  });

  it("a chip that counts nothing is quieter by its text colour, never by fading it", async () => {
    const chip = rule(await read("src/compare/compare.css"), ".devices-chip-zero");
    expect(chip).not.toContain("opacity");
    expect(chip).toContain("color: var(--soft-text)");
    expect(contrast(token(themes().light, "--soft-text"), "#ffffff")).toBeGreaterThanOrEqual(4.5);
    const soft = Number(/--soft-text:\s*rgba\(255,255,255,([\d.]+)\)/.exec(themes().dark)?.[1]);
    expect(contrast(hexOf(over([255, 255, 255], soft, toRgb("#1d1d1f"))), "#1d1d1f")).toBeGreaterThanOrEqual(4.5);
  });

  it("the ranking pills and signs reach 4.5:1 in the light theme", () => {
    const share = Number(/var\(--rank-tint\) (\d+)%, #fff\)/.exec(rule(css, ".theme-light .quick-ranking .rank"))?.[1]) / 100;
    for (const n of [1, 2, 3, 5, 6, 7, 9, 10]) {
      const tint = /--rank-tint: (#[0-9a-f]{6})/.exec(rule(css, `.quick-ranking .r${n}`))?.[1] ?? token(themes().light, `--rank-${n}`);
      const pill = hexOf(over(toRgb(tint), share, [255, 255, 255]));
      expect(contrast(token(themes().light, `--rank-${n}`), pill), `pill r${n}`).toBeGreaterThanOrEqual(4.5);
    }
    expect(rule(css, ".approx")).not.toContain("opacity");
    expect(contrast(token(themes().light, "--accent-bright"), token(themes().light, "--page-bg"))).toBeGreaterThanOrEqual(4.5);
  });

  it("the word for the lowest rank is not faded, in either theme", () => {
    expect(rule(css, ".r11")).not.toContain("opacity");
    expect(contrast(token(themes().dark, "--rank-11"), "#1d1d1f")).toBeGreaterThanOrEqual(4.5);
    expect(contrast(token(themes().light, "--rank-11"), "#ffffff")).toBeGreaterThanOrEqual(4.5);
  });
});
