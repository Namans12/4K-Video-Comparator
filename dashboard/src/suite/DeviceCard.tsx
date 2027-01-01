import type { DeviceGroup } from "./verdict";
import { asideLines, blockingEvidence, checkBeforeKeeping, foldIssues, issueLine, NOT_RELEVANT_TEXT, playbackLines, playerLimits, splitBlocked, usbLine } from "./verdict";
import { BestPlayerHint } from "./BestPlayerHint";
import { VerdictBadge } from "./VerdictBadge";

export function DeviceCard({ group, record }: { group: DeviceGroup; record?: unknown }) {
  return <article className="suite-device-card" aria-label={group.deviceLabel}>
    <h4 className="suite-heading">{group.deviceLabel}</h4>

    {group.best
      && <BestPlayerHint
        best={group.best}
        evidence={group.players.find(row => row.playerId === group.best?.player)?.result.evidence ?? null}
      />}

    {group.players.map(row => {
      const { result } = row;
      const { shown, aside } = splitBlocked(result.issues, result.verdict);
      const { issues, hdrNote } = foldIssues(shown);
      const asideList = asideLines(aside);
      const usb = usbLine(result);
      const lines = playbackLines(result);
      const check = checkBeforeKeeping(playerLimits({ issues: result.issues, verdict: result.verdict, effectiveAudio: result.effective_audio, effectiveHdr: result.effective_hdr, record,
        audioOutput: result.audio_output }));
      return <section className="suite-player" key={row.key}>
        <h5 className="suite-heading">
          {row.playerLabel}
          {row.isDefault ? " (default player)" : ""}
        </h5>

        <p className="suite-text">
          <VerdictBadge verdict={result.verdict} evidence={blockingEvidence(result.verdict, result.evidence, result.issues)} />
          {lines.score !== null && <> Score: {lines.score}</>}</p>

        <p className="suite-text">{lines.seen}</p>
        {check !== null && <p className="suite-text">{check}</p>}
        {usb && <p className="suite-text">{usb}</p>}

        {issues.length || hdrNote
          ? <ul className="suite-issues">
            {issues.map((issue, index) => <li
              key={`${index}-${issue.code}`}
              data-severity={issue.severity}
            >
              {issueLine(issue)}
            </li>)}
            {hdrNote && <li data-severity="info">{hdrNote}</li>}
          </ul>
          : <p className="suite-text suite-muted">No issues reported.</p>}
        {asideList.length > 0 && <>
          <p className="suite-text suite-muted">{NOT_RELEVANT_TEXT}</p>
          <ul className="suite-issues suite-muted">{asideList.map((line, index) => <li key={index}>{line}</li>)}</ul>
        </>}

        {result.hints.length > 0
          && <ul>
            {result.hints.map((hint, index) => <li key={index}>Hint: {hint}</li>)}
          </ul>}
      </section>;
    })}
  </article>;
}
