import type { MouseEvent, ReactNode } from "react";

/** The CSS length held by a custom property (for example --nav-h), as pixels; `fallback` when it is not set. */
const pixels = (el: Element, name: string, fallback: number): number => {
  const n = parseFloat(getComputedStyle(el).getPropertyValue(name));
  return Number.isFinite(n) ? n : fallback;
};

/** After the user opens a section: if it does not fully fit on screen, scroll so it starts just under the fixed top bar. */
function revealIfCut(details: HTMLDetailsElement): void {
  if (!details.open) return;
  const rect = details.getBoundingClientRect();
  const top = pixels(details, "--nav-h", 72);
  const bottom = window.innerHeight - pixels(details, "--app-footer-height", 0);
  if (rect.top >= top && rect.bottom <= bottom) return;
  const calm = typeof window.matchMedia === "function" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  details.scrollIntoView({ block: "start", behavior: calm ? "auto" : "smooth" });
}

/** Summary click: only an opening click (the section is still closed) scrolls; closing does nothing. */
function onSummaryClick(e: MouseEvent<HTMLElement>): void {
  const details = e.currentTarget.parentElement;
  if (!(details instanceof HTMLDetailsElement) || details.open) return;
  // The browser opens the section after this handler, so look at it on the next tick.
  setTimeout(() => revealIfCut(details), 0);
}

/** A native details element that keeps its opened content on screen. */
export function RevealDetails({ className, summary, summaryClassName, children, open, summaryHidden }: {
  className?: string;
  summary: ReactNode;
  summaryClassName?: string;
  children: ReactNode;
  open?: boolean;
  /** The summary is only there for the markup: it is hidden (display none), so it takes no focus and cannot close the section. */
  summaryHidden?: boolean;
}) {
  // A hidden summary uses the `hidden` attribute (display none): it takes no focus and is not read out, so it needs no
  // tabindex or aria-hidden (a focusable element under aria-hidden is what browsers flag). The section stays open.
  return (
    <details className={className} open={summaryHidden ? true : open}>
      {summaryHidden
        ? <summary className={summaryClassName} hidden>{summary}</summary>
        : <summary className={summaryClassName} onClick={onSummaryClick}>{summary}</summary>}
      {children}
    </details>
  );
}

export function Disclosure({ summary, children, open, className, summaryClassName, summaryHidden }: {
  summary: ReactNode;
  children: ReactNode;
  open?: boolean;
  className?: string;
  summaryClassName?: string;
  summaryHidden?: boolean;
}) {
  return (
    <RevealDetails className={className ? `ui-disclosure ${className}` : "ui-disclosure"} open={open}
                   summary={summary} summaryClassName={summaryClassName} summaryHidden={summaryHidden}>
      <div>{children}</div>
    </RevealDetails>
  );
}
