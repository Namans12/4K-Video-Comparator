import { describe, expect, it } from "vitest";
const sources = import.meta.glob("/src/**/*.{ts,tsx}", { query: "?raw", import: "default", eager: true }) as Record<string, string>;
describe("frontend security rules", () => {
  it("never renders HTML from strings, evaluates code or calls a non-loopback host", () => {
    const offenders: string[] = [];
    for (const [file, text] of Object.entries(sources)) {
      if (file.endsWith("security.test.ts") || /\.test\.tsx?$/.test(file)) continue;
      if (/dangerouslySetInnerHTML|\.innerHTML\s*=|outerHTML\s*=|\beval\(|new Function\(/.test(text)) offenders.push(file);
      for (const m of text.matchAll(/https?:\/\/[^\s"'`)]+/g)) {
        if (!/^http:\/\/www\.w3\.org\//.test(m[0])) offenders.push(`${file}: ${m[0]}`);
      }
    }
    expect(offenders).toEqual([]);
  });
  it("renders backend text and reports without executable HTML", () => {
    const offenders: string[] = [];
    let frames = 0;
    for (const [file, text] of Object.entries(sources)) {
      if (/\.test\.tsx?$/.test(file)) continue;
      if (/srcDoc|srcdoc|allow-scripts|allow-same-origin|window\.open\(|createContextualFragment|insertAdjacentHTML|document\.write/.test(text)) {
        offenders.push(file);
      }
      for (const m of text.matchAll(/<iframe\b[^>]*>/g)) {
        frames += 1;
        if (!/\ssandbox=""/.test(m[0])) offenders.push(`${file}: ${m[0]}`);
      }
    }
    expect(offenders).toEqual([]);
    expect(frames).toBe(1);                       // the one in-app HTML report viewer, always fully sandboxed
    // unified reports are reached only through the run's opaque registry URLs, never a local path or file URL
    const panel = sources["/src/compare/ReportPanel.tsx"];
    expect(panel).toBeDefined();
    expect(panel).not.toMatch(/file:|\.path\b/);
  });
  it("never makes a magnet a live link (QA round 4, B8: opening one starts a full download in the torrent app)", () => {
    // Every link target is a place on the page ("#...") or the one expression listed here. A magnet can hide behind any
    // variable name (`href={uri}` did), so a new expression has to be looked at and added by hand.
    const allowed = new Set(['withQuery(ref.url, "1")']);                       // a report of this run, served by the app
    const bad = (text: string) => [
      ...[...text.matchAll(/href=(?:\{([^}]*)\}|"([^"]*)"|'([^']*)')/g)]
        .filter((m) => m[1] !== undefined ? !allowed.has(m[1].trim()) : !(m[2] ?? m[3]).startsWith("#")).map((m) => m[0]),
      ...[...text.matchAll(/(?:\.href\s*=(?!=)|location\.(?:assign|replace)\(|\bhref\s*:)/g)].map((m) => m[0]),
    ];
    expect(bad("<a href={uri}>")).toHaveLength(1);                              // the original bug
    expect(bad("<a href={item.magnet_uri}>")).toHaveLength(1);
    const offenders = Object.entries(sources).filter(([file]) => !/\.test\.tsx?$/.test(file))
      .flatMap(([file, text]) => bad(text).map((m) => `${file}: ${m}`));
    expect(offenders).toEqual([]);
  });
});
