import { act, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Disclosure } from "./Disclosure";

const rect = (top: number, bottom: number) => ({ top, bottom, left: 0, right: 0, width: 0, height: bottom - top, x: 0, y: top, toJSON: () => ({}) });

describe("Disclosure scrolling", () => {
  let scroll: ReturnType<typeof vi.fn>;
  beforeEach(() => {
    vi.useFakeTimers();
    scroll = vi.fn();
    Element.prototype.scrollIntoView = scroll as unknown as typeof Element.prototype.scrollIntoView;
    Object.defineProperty(window, "innerHeight", { value: 800, configurable: true });
  });
  afterEach(() => { vi.useRealTimers(); });

  const open = (box: ReturnType<typeof rect>) => {
    render(<Disclosure summary="More"><p>Hello</p></Disclosure>);
    const details = document.querySelector("details")!;
    details.getBoundingClientRect = () => box as DOMRect;
    fireEvent.click(screen.getByText("More"));
    details.open = true;
    act(() => { vi.runAllTimers(); });
    return details;
  };

  it("scrolls the opened section to the top when it runs past the screen", () => {
    open(rect(600, 1200));
    expect(scroll).toHaveBeenCalledTimes(1);
    expect(scroll).toHaveBeenCalledWith({ block: "start", behavior: "smooth" });
  });

  it("does nothing when the opened section already fits", () => {
    open(rect(200, 500));
    expect(scroll).not.toHaveBeenCalled();
  });

  it("does nothing when the section is closed again", () => {
    render(<Disclosure summary="More" open><p>Hello</p></Disclosure>);
    const details = document.querySelector("details")!;
    details.getBoundingClientRect = () => rect(600, 1200) as DOMRect;
    fireEvent.click(screen.getByText("More"));
    act(() => { vi.runAllTimers(); });
    expect(scroll).not.toHaveBeenCalled();
  });
});
