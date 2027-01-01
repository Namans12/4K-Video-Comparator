import type { LeanCheck, PairNote } from "./types";
import { leanWhy } from "./verdict";

/** "Detail Preservation: A measured better (7.75 against 5.85, 32.6% apart)", or "Banding: Even" when both read the same. */
function checkLine(c: LeanCheck, names: readonly [string, string]): string {
  if (c.even) return `${c.label}: Even`;
  const [mine, other] = [c.values[c.better], c.values[1 - c.better]];
  const parts = [mine !== null && other !== null ? `${mine.toFixed(2)} against ${other.toFixed(2)}` : null,
    c.percent !== null ? `${c.percent.toFixed(1)}% apart` : null].filter((x) => x !== null);
  return `${c.label}: ${names[c.better]} measured better${parts.length ? ` (${parts.join(", ")})` : ""}`;
}

/** What the reports of the compared pairs add to the answer: the measured leans that decided nothing, and the size the
 *  detail checks used when the two pictures differ in size. `nameOf` gives a version's own name by its id. */
export function PairNotes({ notes, nameOf }: { notes: readonly PairNote[]; nameOf?: (id: string) => string }) {
  return <>{notes.map((note, i) => {
    const names: readonly [string, string] = note.ids !== null && nameOf !== undefined ? [nameOf(note.ids[0]), nameOf(note.ids[1])] : note.names;
    return <section key={i} aria-label={`${names[0]} and ${names[1]}`}>
      <p className="compare-label">{names[0]} and {names[1]}</p>
      {note.leans !== null && <>
        <p>Measured leans, not trusted enough to decide: {leanWhy(note, names)}.</p>
        <ul className="compare-limits">{note.leans.checks.map((c, j) => <li key={j}>{checkLine(c, names)}</li>)}</ul>
      </>}
      {note.measured_at !== null && <p>{note.measured_at}</p>}
    </section>;
  })}</>;
}
