import { useSyncExternalStore } from "react";
import { lowSpaceText } from "../ui";
import type { AppStatus } from "./api";

// The status the bar at the bottom reads every 2 seconds, shared with the screens so none of them asks again.
let latest: AppStatus | null = null;
const listeners = new Set<() => void>();
export function publishAppStatus(status: AppStatus | null): void {
  latest = status;
  listeners.forEach((l) => l());
}
const subscribe = (listener: () => void) => { listeners.add(listener); return () => { listeners.delete(listener); }; };
export function useAppStatus(): AppStatus | null { return useSyncExternalStore(subscribe, () => latest); }

export function isLowSpace(c: AppStatus["checks"][number]): boolean {
  return c.id === "space" && c.status !== "ok" && lowSpaceText(c.message) !== null;
}
/** The sentence about too little free space for a Full comparison, or null when there is enough (or nothing is known).
 *  "Quick still works for files" is only said when nothing that Quick may need is broken too. */
export function lowSpaceNotice(status: AppStatus | null): string | null {
  const low = status?.checks.find(isLowSpace);
  if (status === null || low === undefined) return null;
  const broken = status.checks.some((c) => c !== low && c.status !== "ok" && ["full", "suite", "files"].includes(c.capability));
  return `${lowSpaceText(low.message)}${broken ? "" : " Quick still works for files."}`;
}
