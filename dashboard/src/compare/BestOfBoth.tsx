import { useEffect, useState } from "react";
import { errorSentence } from "../suite/api";
import { useJob } from "../suite/useJob";
import { Notice, sizeText } from "../ui";
import { bestOfBoth, showBestOfBoth, startBestOfBoth } from "./api";
import type { BestOfBothPlan } from "./api";
import type { BestOfBothOffer } from "./types";

const CODECS: Record<string, string> = { eac3: "Dolby Digital Plus", ac3: "Dolby Digital", aac: "AAC", opus: "Opus", vorbis: "Vorbis", dts: "DTS" };
const LAYOUTS: Record<number, string> = { 1: "mono", 2: "stereo", 6: "5.1", 7: "6.1", 8: "7.1" };
const soundWords = (track: { codec: string; channels: number }): string =>
  `${CODECS[track.codec] ?? (track.codec.startsWith("pcm") ? "uncompressed" : track.codec.toUpperCase())} ${LAYOUTS[track.channels] ?? `${track.channels} channels`}`;

const STEPS = ["length", "timing", "copying", "checking", "done"];

function NotPossible({ title, text, more }: { title: string; text: string; more?: string }) {
  return <div className="best-box" data-tone="no"><h3>{title}</h3><p>{text}</p>{more !== undefined && <p className="short-soft">{more}</p>}</div>;
}

/** Offers one new file with the better picture and the better sound, makes it and says when it is ready. Shown only when the
 *  best picture and a clearly better sound are in two different files. */
export function BestOfBoth({ runId, offer, nameOf, sizeOf, language }: {
  runId: string; offer: BestOfBothOffer; nameOf: (id: string) => string; sizeOf: (id: string) => number | null; language: string;
}) {
  const [plan, setPlan] = useState<BestOfBothPlan | null>(null);
  const [jobId, setJobId] = useState<string | null>(null);
  const [asked, setAsked] = useState(0);
  const [problem, setProblem] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);
  const job = useJob(jobId);
  const possible = offer.shorter === null;

  useEffect(() => {
    if (!possible) return;
    const ctrl = new AbortController();
    bestOfBoth(runId, ctrl.signal).then((p) => {
      if (ctrl.signal.aborted) return;
      setPlan(p);
      if (asked === 0) setJobId(p.job_id);                    // a reloaded page finds the file it was making
    }).catch(() => { if (!ctrl.signal.aborted) setPlan(null); });   // a file is gone: nothing to offer
    return () => ctrl.abort();
  }, [runId, possible, asked]);

  if (offer.shorter !== null) {
    const minutes = Math.max(1, Math.round((offer.seconds ?? 0) / 60));
    return <NotPossible title="These two cannot be combined"
      text={`${nameOf(offer.picture)} has the better picture and ${nameOf(offer.sound)} the better sound, but they are different versions of the film: ${nameOf(offer.shorter)} is ${minutes} minute${minutes === 1 ? "" : "s"} shorter. The sound would not fit the picture.`}
      more="Keep both if you want both versions." />;
  }

  const again = () => { setJobId(null); setProblem(null); setAsked((n) => n + 1); };
  if (job.status === "running") {
    const at = Math.max(0, STEPS.indexOf(job.step ?? "length"));
    const shift = job.shift ?? 0;
    const fits = Math.abs(shift) < 0.015 ? "The sound fits the picture at the start, middle and end."
      : `The sound fits the picture at the start, middle and end. It started ${Math.abs(shift).toFixed(Math.abs(shift) < 0.1 ? 2 : 1)} seconds ${shift > 0 ? "late" : "early"}, so the app corrects that.`;
    const lines = [at > 0 ? "Both files are the same version of the film" : "Checking that both files are the same version of the film",
      at > 1 ? fits : "Checking that the sound fits the picture", "Copying picture, sound and subtitles", "Final check of the new file"];
    return <div className="best-box">
      <h3>Making the best of both file</h3>
      <ul className="best-steps">{lines.map((text, i) => <li key={i} data-state={i < at ? "ok" : i === at ? "now" : "later"}>
        <span aria-hidden="true">{i < at ? "\u2713" : i === at ? "\u25CF" : "\u25CB"}</span><span>{text}</span></li>)}</ul>
      {at === 2 && <progress className="best-track" max={100} value={job.percent ?? 0} aria-label="Copied" />}
      {job.unreachable && <Notice>Lost contact with the app; retrying…</Notice>}
      <div className="best-row">
        <button type="button" className="secondary-button" onClick={() => void job.cancel()} disabled={job.cancelRequested}>{job.cancelRequested ? "Cancelling…" : "Cancel"}</button>
        <span className="short-soft">{at === 2 ? `${job.percent ?? 0}% copied. ` : ""}If you cancel, the unfinished file is removed.</span>
      </div>
    </div>;
  }
  const made = job.status === "done" ? job.results as { name?: unknown; bytes?: unknown } | null : null;
  if (made !== null && typeof made.name === "string" && typeof made.bytes === "number") {
    const [a, b] = [sizeOf(offer.picture), sizeOf(offer.sound)];
    return <div className="best-box" data-tone="good">
      <h3>Your best of both file is ready</h3>
      <div><div className="best-file">{made.name}</div><p className="short-soft">{sizeText(made.bytes)}, in the same folder as {nameOf(offer.picture)}</p></div>
      <ul className="best-steps">{["Picture and sound are exact copies of the originals", "The sound is in time from start to end"].map((text) => <li key={text} data-state="ok"><span aria-hidden="true">{"\u2713"}</span><span>{text}</span></li>)}</ul>
      <div className="best-row"><button type="button" className="primary-button" onClick={() => { showBestOfBoth(runId).then(() => setProblem(null), (e: unknown) => setProblem(errorSentence(e))); }}>Show in folder</button></div>
      {problem !== null && <Notice>{problem}</Notice>}
      <p><strong>Play it on your TV first.</strong> If it is fine, you no longer need the two originals{a !== null && b !== null ? ` (${sizeText(a + b)})` : ""}. The app does not delete them.</p>
    </div>;
  }
  if (job.status === "error" && job.errorKind === "not_possible") return <NotPossible title="These two cannot be combined" text={job.error ?? ""} />;
  if (job.status === "error" && job.errorKind === "check_failed") return <NotPossible title="The new file did not pass the final check" text={job.error ?? ""} />;
  if (job.status === "error") {
    return <div className="best-box" data-tone="no"><h3>The new file was not made</h3><p>{job.error}</p>
      <div className="best-row"><button type="button" className="secondary-button" onClick={again}>Try again</button></div></div>;
  }
  if (plan === null) return null;

  const start = () => {
    setStarting(true);
    startBestOfBoth(runId).then((id) => { setProblem(null); setAsked((n) => n + 1); setJobId(id); }, (e: unknown) => setProblem(errorSentence(e))).finally(() => setStarting(false));
  };
  return <div className="best-box">
    <h3>You can have the best of both</h3>
    <p>The app can put the better picture and the better sound into one new file.</p>
    <ul className="best-parts">
      <li><strong>Picture</strong><span>From {nameOf(plan.picture)}</span></li>
      <li><strong>Sound</strong><span>From {nameOf(plan.sound)}: {language}, {soundWords(plan.track)}</span></li>
      <li><strong>Subtitles</strong><span>{plan.subtitles_from === null ? `None: neither file has ${language} subtitles that can be taken over` : `From ${nameOf(plan.subtitles_from === "picture" ? plan.picture : plan.sound)}: ${language}`}</span></li>
    </ul>
    <div className="best-row">
      <button type="button" className="primary-button" onClick={start} disabled={starting || !plan.enough_space}>Make best of both file</button>
      {plan.enough_space ? <span className="short-soft">New file: about {sizeText(plan.bytes)}. Free on this drive: {sizeText(plan.free_bytes)}.</span>
        : <button type="button" className="secondary-button" onClick={again}>Check space again</button>}
    </div>
    {!plan.enough_space && <Notice>There is not enough free space on this drive. The new file needs about {sizeText(plan.need_bytes)}, and {sizeText(plan.free_bytes)} is free.</Notice>}
    {job.status === "cancelled" && <p className="short-soft">Cancelled. The unfinished file was removed.</p>}
    {problem !== null && <Notice>{problem}</Notice>}
    <p className="short-soft">Nothing is re-compressed, so no quality is lost. Your two files are not changed.</p>
  </div>;
}
