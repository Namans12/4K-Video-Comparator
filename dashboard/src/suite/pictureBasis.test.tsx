// QA round 3, EF alignment: the three picture bases (same, balanced, uncertain) are worded apart and an
// unknown or missing basis never claims "same picture". Wording follows the engine's own sentences.
import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { RankResult } from "./RankResult";
import { rankDoc } from "./testing/fixtures";
import { pictureLeanText, picturePreferenceText } from "./verdict";

const SAME = "the pictures measure the same";
const EVEN = "the measured pictures showed no overall lead";
const UNSURE = "the frames could not be matched well enough to call a picture difference";

describe("pictureLeanText: one sentence per basis", () => {
  it.each([["same", SAME], ["even", EVEN], ["uncertain", UNSURE]])("%s", (lean, text) => {
    expect(pictureLeanText(lean, "A")).toBe(text);
  });
  // DFIX2: a file lean names its basis (picture checks won) in the engine's words (videosuite/ranking.py rule_sentence).
  it("still names a file label, and says not recorded when nothing is recorded", () => {
    expect(pictureLeanText("B", "A")).toBe("although the measured pictures leaned to B (the picture check counts were not recorded)");
    expect(pictureLeanText("A", "A")).toBe("the measured pictures leaned to A too (the picture check counts were not recorded)");
    expect(pictureLeanText(null, "A")).toBe("the measured picture result was not recorded");
  });
  it("adds the score closeness as its own clause, never as the lean", () => {
    expect(pictureLeanText("B", "A", 0.4114)).toBe("although the measured pictures leaned to B (the picture check counts were not recorded); the overall picture scores are within 1 point of each other");
    expect(pictureLeanText("even", "A", 0.6)).toBe(`${EVEN}; the picture scores are within 1 point of each other`);
    expect(pictureLeanText("B", "A", 3)).toBe("although the measured pictures leaned to B (the picture check counts were not recorded)");
    expect(pictureLeanText("B", "A", null)).toBe("although the measured pictures leaned to B (the picture check counts were not recorded)");
  });
});

describe("picturePreferenceText: a preference between two even pictures", () => {
  it("same: the pictures measure the same", () => {
    expect(picturePreferenceText("A", "B", "same")).toBe("A and B measure the same picture.");
  });
  it("even: no overall picture lead, never the same picture", () => {
    const t = picturePreferenceText("A", "B", "even");
    expect(t).toBe("A and B have no overall picture lead.");
    expect(t).not.toMatch(/same picture/);
  });
  it("uncertain: the frames could not be matched", () => {
    const t = picturePreferenceText("A", "B", "uncertain");
    expect(t).toBe("For A and B the frames could not be matched well enough to call a picture difference.");
    expect(t).not.toMatch(/same picture/);
  });
  it.each([undefined, null, "", "picture_tie", "something_new", 7])("an unknown or missing basis (%s) stays neutral", (basis) => {
    const t = picturePreferenceText("A", "B", basis as never);
    expect(t).toBe("A and B are even on picture.");
    expect(t).not.toMatch(/same picture/);
  });
});

describe("RankResult wording per basis", () => {
  const withPref = (picture: unknown) => {
    const doc = rankDoc();
    const [a, b] = doc.quality;
    Object.assign(a, { preferences: [{ other: b.label, preferred: true, rule: "CONTAINER: MKV > MP4", stage: "tie_break", picture }] });
    return { doc, a, b };
  };
  it("balanced pairs are never called the same picture", () => {
    const { doc, a, b } = withPref("even");
    render(<RankResult doc={doc} devices={null} />);
    expect(screen.getByText(`${a.label} and ${b.label} have no overall picture lead. ${a.label} is listed first because MKV is preferred over MP4. This is a preference, not a measured difference.`)).toBeInTheDocument();
    expect(screen.queryByText(/measure the same picture/)).toBeNull();
  });
  it("uncertain pairs say the frames could not be matched", () => {
    const { doc, a, b } = withPref("uncertain");
    render(<RankResult doc={doc} devices={null} />);
    expect(screen.getByText(`For ${a.label} and ${b.label} the frames could not be matched well enough to call a picture difference. ${a.label} is listed first because MKV is preferred over MP4. This is a preference, not a measured difference.`)).toBeInTheDocument();
    expect(screen.queryByText(/measure the same picture/)).toBeNull();
  });
  it("a missing or unknown basis is neutral", () => {
    for (const picture of [undefined, "wat"]) {
      const { doc, a, b } = withPref(picture);
      const view = render(<RankResult doc={doc} devices={null} />);
      expect(screen.getByText(`${a.label} and ${b.label} are even on picture. ${a.label} is listed first because MKV is preferred over MP4. This is a preference, not a measured difference.`)).toBeInTheDocument();
      expect(screen.queryByText(/measure the same picture/)).toBeNull();
      view.unmount();
    }
  });
  it("same pairs keep the same-picture sentence", () => {
    const { doc, a, b } = withPref("same");
    render(<RankResult doc={doc} devices={null} />);
    expect(screen.getByText(`${a.label} and ${b.label} measure the same picture. ${a.label} is listed first because MKV is preferred over MP4. This is a preference, not a measured difference.`)).toBeInTheDocument();
  });
  it("a rule win says even or uncertain in the engine's words and adds the score closeness", () => {
    const doc = rankDoc();
    const [a, , c] = doc.quality;
    Object.assign(a, { rule_wins: [{ other: c.label, rule: "DYNAMIC_RANGE: DOLBY_VISION > SDR", picture_lean: "even", score_gap: 0.4 }] });
    render(<RankResult doc={doc} devices={null} />);
    expect(screen.getByText(`${a.label} ranks above ${c.label} by the Dolby Vision over SDR rule; ${EVEN}; the picture scores are within 1 point of each other.`)).toBeInTheDocument();
  });
});
