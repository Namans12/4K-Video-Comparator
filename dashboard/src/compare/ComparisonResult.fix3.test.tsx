// QA round 3, FIX3 B7: the "better HDR" reason is never said for a file the player shows as SDR.
import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { ComparisonResult } from "./ComparisonResult";
import type { RunResult } from "./types";
import { localQuickBoth } from "./testing/fixtures";
import type { Json } from "./testing/fixtures";
import { devicesDoc } from "../suite/testing/fixtures";

const obj = (v: unknown) => v as Json;
const list = (v: unknown) => v as Json[];
const clone = (v: unknown): Json => JSON.parse(JSON.stringify(v)) as Json;
const A = "2e9929ac57d537af2a54a53d3c96d15af6fb4526";
const B = "aa62d61172a26aa7aec6cfa47a3e4bcc892d06c9";
const KEY = "sony_bravia_8_ii/just_player";

/** The words the engine writes for each picture a player can show, with the class it gives them (playback.py). */
const ENGINE: Record<string, string> = {
  "Dolby Vision": "dolby_vision", "HDR10+": "hdr10plus", "HDR10": "hdr10", "HLG": "hlg", "SDR": "sdr", "SDR (tone-mapped)": "sdr", "wrong colours": "broken",
  "HDR10 (Dolby Vision layer ignored)": "hdr10", "HDR10 (no Dolby Vision on this display)": "hdr10", "HDR10+ (Dolby Vision layer not used)": "hdr10plus",
};
/** A device order where A (Dolby Vision in the file) leads B (HDR10 in the file), with the given effective picture on this player.
 *  `classes` false: an older result, which has the words only. */
function deviceResult(effA: string, effB: string, classes = true, filesB: string[] = ["hdr10"]): Json {
  const result = obj(clone(localQuickBoth()).result);
  const order = obj(obj(obj(result.device).devices)[KEY]);
  const template = obj(obj(list(order.groups)[0].basis)[A]);
  const basis = (hdr: string[], eff: string): Json => {
    const b = clone(template);
    Object.assign(obj(b.observed), { width: 3840, bitrate: 20000, hdr, lossless_audio: [] });
    Object.assign(obj(b.known), { width: true, hdr: true, bitrate: true, lossless_audio: true });
    Object.assign(obj(b.playback), { verdict: "PLAYS_WELL", effective_hdr: eff, score: 82 });
    if (classes) obj(b.playback).effective_hdr_class = ENGINE[eff]; else delete obj(b.playback).effective_hdr_class;
    return b;
  };
  order.groups = [
    { rank: 1, status: "estimated", ids: [A], limitations: [], basis: { [A]: basis(["dolby_vision"], effA) } },
    { rank: 2, status: "estimated", ids: [B], limitations: [], basis: { [B]: basis(filesB, effB) } },
  ];
  order.winner_ids = [A];
  return result;
}
const text = (result: Json) => {
  render(<ComparisonResult result={result as unknown as RunResult} devices={devicesDoc()} />);
  return screen.getByRole("region", { name: "Best for your TV" }).textContent ?? "";
};

describe("B7: no HDR advantage for a picture the player shows as SDR", () => {
  it("both shown as SDR: no 'better HDR'", () => {
    expect(text(deviceResult("SDR", "SDR"))).not.toMatch(/better HDR/);
  });
  it("the leader is shown as SDR: no 'better HDR'", () => {
    expect(text(deviceResult("SDR", "HDR10"))).not.toMatch(/better HDR/);
  });
  it("both shown with the same picture: no 'better HDR'", () => {
    expect(text(deviceResult("HDR10", "HDR10"))).not.toMatch(/better HDR/);
  });
  it("the leader really shows more HDR than the next one: the reason stays", () => {
    expect(text(deviceResult("Dolby Vision", "SDR"))).toMatch(/better HDR/);
  });
});

// QA round 4, LIVE4-C B7-LAPTOP-HDR: the engine writes "SDR (tone-mapped)", not "SDR", for a converted picture.
describe.each([["with the engine's class", true], ["an older result without a class", false]])("B7-LAPTOP-HDR: what the player shows decides, %s", (_when, classes) => {
  it.each(["SDR", "SDR (tone-mapped)", "wrong colours"])("the leader is shown as %s: never 'better HDR'", (mine) => {
    for (const other of Object.keys(ENGINE)) {
      const { unmount } = render(<ComparisonResult result={deviceResult(mine, other, classes) as unknown as RunResult} devices={devicesDoc()} />);
      expect(screen.getByRole("region", { name: "Best for your TV" })).not.toHaveTextContent(/better HDR/);
      unmount();
    }
  });
  it.each([
    ["HDR10 (Dolby Vision layer ignored)", "HDR10"],
    ["HDR10 (no Dolby Vision on this display)", "HDR10"],
    ["HDR10+ (Dolby Vision layer not used)", "HDR10+"],
    ["Dolby Vision", "Dolby Vision"],
    ["HLG", "HLG"],
  ])("%s and %s are the same picture: no 'better HDR'", (mine, other) => {
    expect(text(deviceResult(mine, other, classes))).not.toMatch(/better HDR/);
  });
  it("the leader is shown with weaker HDR than the next one: no 'better HDR'", () => {
    expect(text(deviceResult("HDR10 (Dolby Vision layer ignored)", "HDR10+", classes, ["hdr10", "hdr10plus"]))).not.toMatch(/better HDR/);
  });
  it.each([
    ["Dolby Vision", "HDR10+"], ["Dolby Vision", "HDR10"], ["HDR10+ (Dolby Vision layer not used)", "HDR10"], ["HDR10", "HLG"],
    ["HDR10 (Dolby Vision layer ignored)", "SDR (tone-mapped)"], ["HLG", "SDR (tone-mapped)"], ["HLG", "wrong colours"],
  ])("%s over %s stays 'better HDR'", (mine, other) => {
    expect(text(deviceResult(mine, other, classes))).toMatch(/better HDR than/);
  });
});
it("B7-LAPTOP-HDR: the class is believed over the words", () => {
  const result = deviceResult("Dolby Vision", "HDR10");
  const order = obj(obj(obj(result.device).devices)[KEY]);
  obj(obj(obj(list(order.groups)[0].basis)[A]).playback).effective_hdr_class = "sdr";
  expect(text(result)).not.toMatch(/better HDR/);
});
