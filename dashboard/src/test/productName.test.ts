import { describe, expect, it } from "vitest";
import indexHtml from "../../index.html?raw";
import mainSource from "../main.tsx?raw";
import welcomeSource from "../welcome/Welcome.tsx?raw";

describe("N12: one product name", () => {
  it("the browser tab, the page script and the logo all say 4K Video Comparator", () => {
    expect(indexHtml).toMatch(/<title>4K Video Comparator<\/title>/);
    expect(mainSource).toContain("document.title = '4K Video Comparator'");
    expect(welcomeSource).toContain("4K Video Comparator");
    expect(welcomeSource).toContain("Videolyzer");
    expect(welcomeSource).not.toContain("Video Comparizer");
  });
});
