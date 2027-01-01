import type { ReactElement } from "react";
import type { DevicesDocument, QualityRow, RankDocument, RankRow } from "./types";
import { relabel, titlesByName } from "../ui";
import { blockingEvidence, checkBeforeKeeping, deviceOrder, deviceUnclear, orderCause, overallUnclear, pictureLevel, playbackDecided, unclearText, formatCreditText, hdrClaim, noLongDashes, partlyMatchedText, picturePreferenceText, playerLimits, ruleLeanClause, ruleText, scoreText } from "./verdict";
import type { UnclearPick } from "./verdict";
import { VerdictBadge } from "./VerdictBadge";

const DEFAULT_SCALE = "A ranking share is relative to this set of files (50 is even). It is not a picture grade and cannot be compared with another run.";

/** The names this document's files are shown by. The engine's labels are plain file names; when two of them are the same
 *  (capitals do not count) `names` (record id to title, with the folder) tells them apart. */
function namesOf(doc: RankDocument, names: ReadonlyMap<string, string> | undefined) {
  const rows = doc.quality;
  const clash = (label: string) => rows.filter((r) => r.label.toLowerCase() === label.toLowerCase()).length > 1;
  const title = (id: string, label: string) => (clash(label) ? names?.get(id) ?? doc.names?.[id] ?? label : label);
  const titles = titlesByName(rows.map((r) => ({ name: r.label, title: title(r.id, r.label) })));
  const text = (t: string) => relabel(t, titles);
  /** Another file named by its label in the row of file `id`: never the file itself. */
  const other = (id: string, label: string) => {
    const fits = rows.filter((r) => r.label === label && r.id !== id);
    return fits.length === 1 ? title(fits[0].id, label) : label;
  };
  /** A list of labels; a label listed as often as there are files with it stands for all of them. */
  const group = (labels: string[]) => labels.map((label, i) => {
    const fits = rows.filter((r) => r.label === label);
    return fits.length === labels.filter((x) => x === label).length ? title(fits[labels.slice(0, i).filter((x) => x === label).length].id, label) : label;
  });
  return { title, text, other, group };
}
type Names = ReturnType<typeof namesOf>;

type ShareRow = QualityRow | RankRow;
/** A pair a preference is named for: the preference is only given as the reason for the order where it is (orderCause, the
 *  same check the answer card uses). `noted`: the engine's own note already says that playback decided this pair. */
function preferenceLines(row: ShareRow, rows: readonly ShareRow[], names: Names, shared: boolean, noted: (a: ShareRow, b: ShareRow) => boolean): string[] {
  const me = names.title(row.id, row.label);
  return (row.preferences ?? []).filter((p) => p.preferred).flatMap((p) => {
    const fits = rows.filter((r) => r.label === p.other && r.id !== row.id);
    const older = row.order_basis == null;
    if (fits.length === 0 && !older) return [];                      // not in this list (it will not play here): no order to explain
    const cause = fits.length === 1 ? orderCause(rows, row, fits[0]) : null;
    const even = picturePreferenceText(me, names.other(row.id, p.other), p.picture);
    if (cause?.by === "playback" || cause?.by === "comparisons") {
      const [above, below] = [cause.above, cause.below].map((r) => names.title(r.id, r.label));
      if (cause.by === "comparisons") return [`${even} ${above} is listed above ${below} because it did better in the comparisons with the other files.`];
      return noted(row, fits[0]) ? [] : [`${even} Playback on this player put ${above} above ${below}.`];
    }
    const first = !shared && (cause === null ? older : cause.by === "preference");
    return [`${even} ${me} is ${first ? "listed first" : "preferred"} because ${ruleText(p.rule)}. This is a preference, not a measured difference.`];
  });
}

/** Where a pair was decided by a preference or a format rule, not by a measured picture difference. Plain sentences, one per pair.
 *  A rule sentence is the engine's own (rule_notes) or built in the engine's words; one already shown as the row's "Why" is not repeated. */
function decisionLines(row: ShareRow, rows: readonly ShareRow[], names: Names, shared: boolean, shown: ReadonlySet<string> = new Set(),
  noted: (a: ShareRow, b: ShareRow) => boolean = () => false): string[] {
  const out = preferenceLines(row, rows, names, shared, noted);
  const me = names.title(row.id, row.label);
  for (const w of row.rule_notes?.length ? [] : row.rule_wins ?? []) {
    const other = names.other(row.id, w.other);
    const lean = w.picture_lean == null ? w.picture_lean : w.picture_lean !== row.label ? names.other(row.id, w.picture_lean) : w.other === row.label ? null : me;
    out.push(`${me} ranks above ${other} ${ruleLeanClause(w.rule, lean, me, w.score_gap, { loser: other, checks: w.picture_checks, scores: w.picture_scores })}.`);
  }
  for (const n of row.rule_notes ?? []) if (!shown.has(n)) out.push(`${names.text(noLongDashes(n))}.`);
  return out;
}

/** The engine's warning for each pair whose frames matched only partly, once per pair. */
function partlyLines(rows: ReadonlyArray<Pick<QualityRow, "id" | "label" | "partly_matched">>, names: Names): string[] {
  const said = new Set<string>();
  return rows.flatMap((row) => (row.partly_matched ?? []).filter((label) => rows.some((r) => r.label === label && r.id !== row.id)).flatMap((label) => {
    const me = names.title(row.id, row.label), other = names.other(row.id, label);
    if (said.has(`${other}|${me}`)) return [];
    said.add(`${me}|${other}`);
    return [partlyMatchedText(me, other)];
  }));
}

/** The "You will see" cell: the engine's picture words, or "expected (not confirmed)" when the path rests on weak evidence
 *  (the same derivation as the "Not confirmed" caution under the table). */
function seenCell(row: RankRow): string {
  const claim = hdrClaim({ verdict: String(row.verdict), hdr: row.effective_hdr, issues: row.issues });
  return claim.shown !== null && !claim.confirmed ? `${claim.shown} expected (not confirmed)` : row.effective_hdr ?? "-";
}

/** A real videosuite-rank/1 document. Defaults are the Advanced (all devices) view. In the unified result,
 *  `showOverall={false}` hides the neutral quality table (shown in its own Best overall panel), and
 *  `selectedPlayer` ("device/player" or a player id) puts the owner's chosen player first and labels the others as
 *  alternatives. Document-level notices (same picture, conflicts, stale/legacy/missing reports) always stay visible. */
export function RankResult({ doc, devices, showOverall = true, selectedPlayer, unified = false, showNotices = true, recordOf, audioOutput = null, language = null, names }: {
  doc: RankDocument;
  devices: DevicesDocument | null;
  showOverall?: boolean;
  selectedPlayer?: string;
  /** The Compare screen's look: kit tables with the file name first. Off (Advanced) keeps the classic tables. */
  unified?: boolean;
  /** Document-level notices (same picture, conflicts, stale/legacy/missing reports). Always on in Advanced. */
  showNotices?: boolean;
  /** The facts record of a version, to count its subtitle tracks in the "Check before keeping" lines. */
  recordOf?: (id: string) => unknown;
  /** The run's saved audio route and language: they feed the advice. */
  audioOutput?: string | null;
  language?: string | null;
  /** Record id to the version's title, used when two files have the same name. */
  names?: ReadonlyMap<string, string>;
}) {
  const named = namesOf(doc, names);
  const unclear = overallUnclear(doc);
  const sizeOf = (id: string): number | null => {
    const size = (recordOf?.(id) as { container?: { size_bytes?: unknown } } | undefined)?.container?.size_bytes;
    return typeof size === "number" ? size : null;
  };
  const placeText = (row: QualityRow | RankRow, rank: number | null | undefined, pick: UnclearPick | null) =>
    (pick?.ids.includes(row.id) ? "1 (shared)" : row.shared_rank ? `${rank} (shared)` : rank);
  const unclearLine = (pick: UnclearPick, rows: ReadonlyArray<{ id: string; label: string }>, more = "") => {
    const list = pick.ids.map((id) => named.title(id, rows.find((r) => r.id === id)?.label ?? id));
    return <p><strong>No clear winner: {list.join(", ")}.</strong> {unclearText(pick, list, pick.ids.map(sizeOf))}{more}</p>;
  };
  const table = unified ? "ui-table" : "suite-table";
  const wrap = (rows: ReactElement) => (unified ? <div className="ui-table-wrap">{rows}</div> : rows);
  const order = (devices?.devices ?? []).flatMap(d => d.players.map(p => `${d.id}/${p.id}`));
  const isSelected = (key: string) => selectedPlayer !== undefined
    && (key === selectedPlayer || (!selectedPlayer.includes("/") && key.endsWith(`/${selectedPlayer}`)));
  const keys = Object.keys(doc.devices).sort((a, b) => {
    if (isSelected(a) !== isSelected(b)) return isSelected(a) ? -1 : 1;
    const ai = order.indexOf(a);
    const bi = order.indexOf(b);
    return deviceOrder(a.split("/")[0]) - deviceOrder(b.split("/")[0])
      || (ai < 0 ? order.length : ai) - (bi < 0 ? order.length : bi) || a.localeCompare(b);
  });
  return <div>
    {showOverall && <>
      <h3 className="suite-heading">Ranking share (device-neutral)</h3>
      <p className="compare-muted">{doc.share_scale?.quality_score ?? DEFAULT_SCALE}</p>
      {wrap(<table className={table}>
        <thead>
          <tr>
            {(unified ? ["File", "#", "Ranking share", "Pairs compared"] : ["#", "File", "Ranking share", "Pairs compared"]).map(h => <th key={h}>{h}</th>)}
          </tr>
        </thead>

        <tbody>
          {doc.quality.map(row => <tr key={row.id}>
            {unified ? <><td>{named.title(row.id, row.label)}</td><td>{placeText(row, row.rank, unclear)}</td></>
              : <><td>{placeText(row, row.rank, unclear)}</td><td>{named.title(row.id, row.label)}</td></>}
            <td>{row.quality_score?.toFixed(1) ?? "not compared"}</td>
            <td>{row.games}</td>
          </tr>)}
        </tbody>
      </table>)}
      {unclear !== null && unclearLine(unclear, doc.quality)}
    </>}

    {showNotices && <>
    {doc.same_picture_groups?.filter(g => g.length > 1).map((g, i) => <p key={i}>
      Same picture: {named.group(g).join(" = ")}
    </p>)}

    {doc.quality.flatMap((row) => decisionLines(row, doc.quality, named, row.shared_rank === true || unclear?.ids.includes(row.id) === true).map((line) => <p key={`${row.id}-${line}`}>{line}</p>))}
    {partlyLines(doc.quality, named).map((line) => <p key={line}>{line}</p>)}
    {doc.quality.some((q) => q.preference_share != null) && <p className="compare-muted">{doc.share_scale?.preference_share
      ?? "A preference share runs from 0 to 100 over the pairs that were even on picture only. It is a different scale from the ranking share."}</p>}

    {doc.head_to_head_conflicts?.map((c, i) => <p key={i}>
      Note: {named.text(c.winner)} beat {named.text(c.ranked_above)} head to head but ranks below it overall
      (quality scores are averages over all pairs of this set).
    </p>)}

    {!!doc.stale_reports?.length
      && <p>
        Ignored {doc.stale_reports.length} stale report(s) (made from files that have changed since,
        or by an older comparison engine): {doc.stale_reports.map(
          r => `${named.text(r.name1)} vs ${named.text(r.name2)} (${noLongDashes(r.reason)})`
        ).join(", ")}
      </p>}

    {!!doc.legacy_reports?.length
      && <p>
        {doc.legacy_reports.length} older report(s) could not be checked against the current files: {doc.legacy_reports.map(
          r => `${named.text(r.name1)} vs ${named.text(r.name2)}`
        ).join(", ")}
      </p>}

    {!!doc.missing_pairs?.length
      && <p>
        {doc.missing_pairs.length} pair(s) have no comparison report yet.</p>}
    </>}

    {keys.map(key => {
      const d = doc.devices[key];
      const [deviceId, playerId] = key.split("/");
      const device = devices?.devices.find(v => v.id === deviceId);
      const player = device?.players.find(v => v.id === playerId);
      const name = device && player ? `${device.label} - ${player.label}` : key;
      const heading = selectedPlayer === undefined ? name : `${isSelected(key) ? "Your player" : "Alternative player"}: ${name}`;
      const pick = deviceUnclear(d, doc);
      const byPlayback = d.ranking.length > 1 && playbackDecided(d, doc, d.ranking[0].id).includes(d.ranking[1].id);
      // the engine's crossing note, or the line about playback above it, already says what decided between the first two
      const noted = (a: ShareRow, b: ShareRow) => (byPlayback || (Boolean(d.crossing_note) && pick === null))
        && [a, b].every((r) => d.ranking.slice(0, 2).some((x) => x.id === r.id));
      const whys = [...new Set(d.ranking.map(r => r.why).filter((v): v is string => v != null))];
      return <section className="suite-rank" aria-label={heading} key={key}>
        <h4 className="suite-heading">{heading}</h4>

        <p>
          {d.quality_basis === "device"
            ? "Quality basis: adjusted for this player (format credit it cannot show was removed)."
            : "Quality basis: device-neutral."}</p>
        <p className="compare-muted">The device score combines the ranking share with the playback score for this player.</p>

        {wrap(<table className={table}>
          <thead>
            <tr>
              {(unified ? ["File", "#", "Device score", "Ranking share", "Playback", "Verdict", "You will see"]
                : ["#", "File", "Device score", "Ranking share", "Playback", "Verdict", "You will see"]).map(h => <th key={h}>
                {h}
              </th>)}
            </tr>
          </thead>
          <tbody>
            {d.ranking.map(row => <tr key={row.id}>
              {unified ? <><td>{named.title(row.id, row.label)}</td><td>{placeText(row, row.device_rank, pick)}</td></>
                : <><td>{placeText(row, row.device_rank, pick)}</td><td>{named.title(row.id, row.label)}</td></>}
              <td>{row.device_score?.toFixed(1) ?? "-"}</td>
              <td>{row.quality_score?.toFixed(1) ?? "not compared"}</td>
              <td>{scoreText(row.playback_score, row.score_range)}</td>
              <td>
                <VerdictBadge verdict={row.verdict} evidence={row.evidence} />
              </td>
              <td>{seenCell(row)}</td>
            </tr>)}
          </tbody>
        </table>)}
        {pick !== null && unclearLine(pick, d.ranking, " Playback on this player does not separate them either.")}
        {byPlayback && <p>{pictureLevel(doc, d.ranking[0].id, d.ranking[1].id) && "The pictures did not decide here. "}Playback on this player put {
          named.title(d.ranking[0].id, d.ranking[0].label)} above {named.title(d.ranking[1].id, d.ranking[1].label)}.</p>}
        {d.ranking.map(row => {
          const check = checkBeforeKeeping(playerLimits({
            issues: row.issues, verdict: String(row.verdict), effectiveAudio: row.effective_audio, effectiveHdr: row.effective_hdr, record: recordOf?.(row.id),
            audioOutput, language,
          }));
          return check === null ? null : <p key={`check-${row.id}`}>{named.title(row.id, row.label)}: {check}</p>;
        })}
        {whys.map(why => <p key={why}>Why: {named.text(noLongDashes(why))}</p>)}
        {!showOverall && d.ranking.flatMap((row: RankRow) => decisionLines(row, d.ranking, named, row.shared_rank === true || pick?.ids.includes(row.id) === true, new Set(whys), noted).map(line => <p key={`${row.id}-${line}`}>{line}</p>))}
        {!showOverall && partlyLines(d.ranking, named).map(line => <p key={line}>{line}</p>)}

        {d.will_not_play.map(row => <p key={row.id}>
          Will not play: {named.title(row.id, row.label)}: {
            noLongDashes((Array.isArray(row.reasons) ? row.reasons[0] : undefined) ?? "see the issues list")
          } <VerdictBadge verdict={row.verdict} evidence={blockingEvidence(row.verdict, row.evidence, row.issues)} />
        </p>)}

        {d.format_credit_removed?.map((v, i) => <p key={`${i}-${v.a}-${v.b}`}>{named.text(formatCreditText(v))}</p>)}

        {d.crossing_note && pick === null && <p>Crossing point: {named.text(noLongDashes(d.crossing_note))}</p>}

        {d.not_compared.map(row => <p key={row.id}>
          Not compared (no picture data): {named.title(row.id, row.label)} (playback {
            Math.round(row.playback_score)
          }) <VerdictBadge verdict={row.verdict} evidence={row.evidence} />
        </p>)}
      </section>;
    })}
  </div>;
}
