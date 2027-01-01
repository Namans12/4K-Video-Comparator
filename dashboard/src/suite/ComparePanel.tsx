import { useCallback, useEffect, useRef, useState } from "react";
import { errorSentence, postCompare, postCompareRank, postRank } from "./api";
import { isCompareDocument, isRankDocument, isRunFolderOf, loadRunChoices, MAX_EVENTS_SHOWN, runFolder, saveRunChoices, shouldRank } from "./compare";
import type { LastRun } from "./compare";
import { checkFolder } from "./paths";
import type { DevicesDocument, DeviceOptions, JobEvent, JobStarted, RunningCompare, SettingsBlock } from "./types";
import {
  apiErrorSentence,
  compareRunText,
  estimateText,
  friendlyApiSentence,
  LOG_SUMMARY_TEXT,
  pairProgressText,
  pairStepText,
  pairsDoneText,
  SATURATED_TEXT,
  summarizeCompareEvents
} from "./messages";
import { useJob } from "./useJob";
import { JobMessage } from "./JobMessage";
import { PairNotes } from "./PairNotes";
import { RankResult } from "./RankResult";
import { Disclosure, ErrorBox, Notice, fileTitle, relabel, suiteLowSpaceText, titlesByName } from "../ui";
import { noLongDashes } from "./verdict";
import { lowSpaceNotice, useAppStatus } from "../app/status";

export const LAST_FINISHED_TEXT = "Your last comparison has finished. Here is its answer.";
export const LAST_NOT_RANKED_TEXT = "Your last comparison has finished, but its ranking did not. Press Retry ranking to get the answer.";

/** The step inside the current pair, in the same words and with the same 15 s clock as Compare (QA round 4, S1). */
function PairStep({ current, events, unreachable }: { current: string; events: JobEvent[]; unreachable: boolean }) {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), 15000);
    return () => clearInterval(t);
  }, []);
  // When the newest line last changed, as this card saw it: past the recorded-lines cap it has no time of its own.
  const [seen, setSeen] = useState(() => ({ line: current, at: Date.now() }));
  if (seen.line !== current) setSeen({ line: current, at: now });
  // Without contact nobody knows whether the app still works, so this line may not say that it does.
  const text = unreachable ? null : pairStepText({ current, events }, now, seen.at);
  return text === null ? null : <p className="suite-text">{text}</p>;
}

export function ComparePanel({ paths, options, disabledReason, devices, onSettingsBlock, defaultOutDir = null, attach = null }: {
  paths: string[];
  options: DeviceOptions;
  disabledReason: string | null;
  devices: DevicesDocument | null;
  onSettingsBlock: (block: SettingsBlock, key: string) => void;
  /** The default reports folder (inside the app's data folder): until the owner types a folder, each run gets a fresh
   *  subfolder of it, made when Compare and rank is pressed. A folder the owner types is used as it is. */
  defaultOutDir?: string | null;
  /** A comparison this app started that is still running (after a reload): shown again with its progress and Cancel.
   *  One that finished (it has a `status`) is shown with its answer and the server's ranking (QA round 4, M6). */
  attach?: RunningCompare | null
}) {
  const [mode, setMode] = useState<"fast" | "accurate">("fast");
  const [top, setTop] = useState(4);
  const [out, setOut] = useState(defaultOutDir ?? "");
  const [outTouched, setOutTouched] = useState(false);
  const [usingDefault, setUsingDefault] = useState(defaultOutDir !== null);
  const [attachedId, setAttachedId] = useState<string | null>(null);
  const [attachedDone, setAttachedDone] = useState(false);
  const [compareJobId, setCompareJobId] = useState<string | null>(null);
  const [rankJobId, setRankJobId] = useState<string | null>(null);
  const [lastRun, setLastRun] = useState<LastRun | null>(null);
  // N10: a message belongs to the folder, list and Top it was made for; once any of them is corrected it is no longer shown.
  const [shown, setShown] = useState<{ key: string; items: string[] }>({ key: "", items: [] });
  const [startError, setStartError] = useState<string | null>(null);
  const [rankStartError, setRankStartError] = useState<string | null>(null);
  const [startingCompare, setStartingCompare] = useState(false);
  const [startingRank, setStartingRank] = useState(false);
  const startingRef = useRef(false);
  const startingRankRef = useRef(false);
  const genRef = useRef(0);
  const mountedRef = useRef(false);
  const rankedForRef = useRef<string | null>(null);
  const publishedRef = useRef(new Set<string>());
  const lowSpace = suiteLowSpaceText(lowSpaceNotice(useAppStatus()) ?? "");
  const compare = useJob(compareJobId);
  const rank = useJob(rankJobId);
  const rankDue = shouldRank(compare);
  // The server ranks a comparison started with its choices (M5): the tab follows that ranking and never starts one,
  // unless the comparison carries no word from the server (an older app), when the tab ranks it as before.
  const serverRanks = compare.rankJobId !== null || compare.rankError !== null;
  const compareSettings = compareJobId !== null && isCompareDocument(compare.results)
    && compare.status !== "running"
    ? compare.results.settings ?? null
    : null;
  const rankSettings = rankJobId !== null && rank.status === "done" && isRankDocument(rank.results)
    ? rank.results.settings ?? null
    : null;
  const handoff = rankDue && rankJobId === null && rankStartError === null;
  const busy = startingCompare || startingRank || compare.status === "running" || rank.status === "running"
    || handoff;
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);
  const startRank = useCallback((run: LastRun, forCompare: string, server = false) => {
    if (startingRankRef.current) return;
    startingRankRef.current = true;
    rankedForRef.current = forCompare;
    const gen = genRef.current;
    setStartingRank(true);
    setRankStartError(null);
    setRankJobId(null);
    const post: Promise<JobStarted> = server ? postCompareRank(forCompare)
      : postRank({ paths: run.paths, reports_dir: run.outDir, ...run.options });
    post
      .then(r => {
        if (mountedRef.current && gen === genRef.current) setRankJobId(r.job_id);
      })
      .catch((err: unknown) => {
        if (mountedRef.current && gen === genRef.current) setRankStartError(errorSentence(err));
      })
      .finally(() => {
        startingRankRef.current = false;
        if (mountedRef.current && gen === genRef.current) setStartingRank(false);
      });
  }, []);
  useEffect(() => {
    if (!rankDue || lastRun === null || compareJobId === null || rankJobId !== null
      || rankStartError !== null
      || rankedForRef.current === compareJobId) return;
    const serverRank = compare.rankJobId, serverError = compare.rankError, kind = compare.rankErrorKind;
    const t = setTimeout(() => {
      if (rankedForRef.current === compareJobId) return;
      if (serverRank !== null) {
        rankedForRef.current = compareJobId;
        setRankJobId(serverRank);
      } else if (serverError !== null) {
        rankedForRef.current = compareJobId;
        setRankStartError(apiErrorSentence(kind === "busy" ? 409 : kind === "not_found" ? 404 : 500, serverError));
      } else startRank(lastRun, compareJobId);
    }, 0);
    return () => clearTimeout(t);
  }, [rankDue, compareJobId, lastRun, rankJobId, rankStartError, startRank, compare.rankJobId, compare.rankError, compare.rankErrorKind]);
  useEffect(() => {
    if (compareJobId === null || compareSettings === null) return;
    const key = `compare:${compareJobId}`;
    if (publishedRef.current.has(key)) return;
    const t = setTimeout(() => {
      if (publishedRef.current.has(key)) return;
      publishedRef.current.add(key);
      onSettingsBlock(compareSettings, key);
    }, 0);
    return () => clearTimeout(t);
  }, [compareJobId, compareSettings, onSettingsBlock]);
  useEffect(() => {
    if (rankJobId === null || rankSettings === null) return;
    const key = `rank:${rankJobId}`;
    if (publishedRef.current.has(key)) return;
    const t = setTimeout(() => {
      if (publishedRef.current.has(key)) return;
      publishedRef.current.add(key);
      onSettingsBlock(rankSettings, key);
    }, 0);
    return () => clearTimeout(t);
  }, [rankJobId, rankSettings, onSettingsBlock]);
  // The default folder may arrive after the first render; it never replaces what the owner typed (or emptied).
  useEffect(() => {
    if (defaultOutDir === null || outTouched || out !== "") return;
    const t = setTimeout(() => { setOut(defaultOutDir); setUsingDefault(true); }, 0);
    return () => clearTimeout(t);
  }, [defaultOutDir, outTouched, out]);
  // Show a running comparison again after a reload: its folder, mode and Top, its progress and its Cancel.
  useEffect(() => {
    if (attach === null || attachedId === attach.job_id || compareJobId !== null || startingRef.current) return;
    const t = setTimeout(() => {
      const top = attach.top ?? 4;
      setAttachedId(attach.job_id);
      setMode(attach.mode);
      setTop(top);
      setOut(attach.out_dir);
      setOutTouched(true);
      // A run folder made inside the default keeps the default in use: the next run gets a fresh one again.
      setUsingDefault(defaultOutDir !== null && isRunFolderOf(attach.out_dir, defaultOutDir));
      // The run's own device, player, file system and language, kept by the server (M4); else saved on this computer.
      setLastRun({ paths: [...attach.paths], outDir: attach.out_dir, mode: attach.mode, top,
        options: attach.options ?? loadRunChoices(attach.job_id) ?? { ...options } });
      setAttachedDone(attach.status !== undefined);
      if (attach.rank_job_id) {
        // The ranking the server started (or started again on a Retry in another tab): follow it.
        rankedForRef.current = attach.job_id;
        setRankJobId(attach.rank_job_id);
      }
      setCompareJobId(attach.job_id);
    }, 0);
    return () => clearTimeout(t);
  }, [attach, attachedId, compareJobId, options, defaultOutDir]);
  const inputKey = JSON.stringify([out, top, paths]);
  const problems = shown.key === inputKey ? shown.items : [];
  const start = (saved?: LastRun) => {
    if (startingRef.current || busy || disabledReason !== null) return;
    // The default in use: a fresh folder for this run inside it, shown in the field.
    const fresh = !saved && usingDefault && defaultOutDir !== null && checkFolder(defaultOutDir).problem === null
      ? runFolder(defaultOutDir, new Date(Date.now())) : null;
    const checked = checkFolder(saved?.outDir ?? fresh ?? out);
    const k = saved?.top ?? top;
    const files = saved?.paths ?? paths;
    const invalid = [
      ...(files.length < 2 ? ["Choose at least two video files to compare."] : []),
      ...(checked.problem ? [checked.problem] : []),
      ...(!Number.isInteger(k) || k < 1 || k > 6 ? ["Top must be a whole number from 1 to 6."] : [])
    ];
    setShown({ key: inputKey, items: invalid });
    if (checked.problem && !saved) document.getElementById("suite-out")?.focus();
    else if (!Number.isInteger(k) || k < 1 || k > 6) document.getElementById("suite-top")?.focus();
    if (invalid.length || checked.folder === null) return;
    startingRef.current = true;
    const gen = ++genRef.current;
    const run: LastRun = {
      paths: [...files],
      outDir: checked.folder,
      mode: saved?.mode ?? mode,
      top: k,
      options: { ...(saved?.options ?? options) }
    };
    if (fresh !== null) setOut(fresh);
    setStartingCompare(true);
    setStartError(null);
    setRankStartError(null);
    setRankJobId(null);
    setCompareJobId(null);
    setLastRun(run);
    postCompare({ paths: run.paths, out_dir: run.outDir, mode: run.mode, top: run.top, rank: run.options })
      .then(r => {
        saveRunChoices(r.job_id, run.options);
        if (mountedRef.current && gen === genRef.current) setCompareJobId(r.job_id);
      })
      .catch((err: unknown) => {
        if (mountedRef.current && gen === genRef.current) setStartError(errorSentence(err));
      })
      .finally(() => {
        if (mountedRef.current && gen === genRef.current) {
          startingRef.current = false;
          setStartingCompare(false);
        }
      });
  };
  const sum = summarizeCompareEvents(compare.events);
  const runKey = (r: { paths: string[]; mode: string; top: number; options: DeviceOptions }) =>
    JSON.stringify({ paths: r.paths, mode: r.mode, top: r.top, options: r.options });
  // The engine names files by file name only; names that read the same get their folder here too.
  const runFiles = (lastRun?.paths ?? paths).map((p, _, all) => ({ name: p.split(/[\\/]/).pop() ?? p, title: fileTitle(p, all) }));
  const runTitles = titlesByName(runFiles);
  const named = (text: string) => relabel(text, runTitles);
  const twins = (a: string, b: string): [string, string] => {
    const same = a === b ? runFiles.filter((f) => f.name === a) : [];
    return same.length === 2 ? [same[0].title, same[1].title] : [named(a), named(b)];
  };
  const pairNotes = compareJobId !== null && isCompareDocument(compare.results) ? compare.results.pair_notes ?? [] : [];
  const stale = lastRun !== null && compareJobId !== null && runKey(lastRun) !== runKey({ paths, mode, top, options });
  const showAnswers = !stale;
  // A ranking that ended in an error, was cancelled or is no longer known can be started again (QA round 4, review I3).
  const rankEnded = rankJobId !== null && (rank.status === "error" || rank.status === "cancelled" || rank.status === "gone");
  const canRetryRank = lastRun !== null && compareJobId !== null && compare.status !== "running"
    && (rankStartError !== null || (rankEnded && !stale));
  const returned = attachedDone && attachedId !== null && attachedId === compareJobId && compare.status !== "running" && !stale;
  return <div className="suite-compare">
    <label className="suite-label" htmlFor="suite-mode">Comparison mode</label>
    <select
      id="suite-mode"
      className="ui-select suite-field"
      value={mode}
      onChange={e => setMode(e.target.value as "fast" | "accurate")}
    >
      <option value="fast">Fast</option>
      <option value="accurate">Accurate (much slower)</option>
    </select>

    <label className="suite-label" htmlFor="suite-top">Files kept per list (top K, 1-6)</label>
    <input
      id="suite-top"
      className="ui-input suite-field"
      type="number"
      min={1}
      max={6}
      value={top}
      onChange={e => setTop(Number(e.target.value))}
    />

    <label className="suite-label" htmlFor="suite-out">Folder for the comparison reports</label>
    <input id="suite-out" className="ui-input suite-field" value={out} onChange={e => { setOut(e.target.value); setOutTouched(true); setUsingDefault(false); }} />
    {usingDefault && defaultOutDir !== null
      && <p className="suite-text suite-muted">Each comparison gets a new folder inside the app's data folder, made when you press Compare and rank. Type another folder to use that one as it is.</p>}

    <p className="suite-text">{compareRunText(paths.length, top)}</p>
    {disabledReason && <Notice>{disabledReason}</Notice>}
    {lowSpace !== null && compare.status !== "running" && compare.errorKind !== "disk_space" && <Notice>{lowSpace}</Notice>}

    {problems.length > 0
      && <ul className="suite-problems" role="alert">
        {problems.map(p => <li key={p}>{p}</li>)}
      </ul>}

    <button
      type="button"
      className="primary-button suite-btn"
      disabled={disabledReason !== null || busy}
      onClick={() => start()}
    >
      {startingCompare ? "Starting the comparison…" : "Compare and rank"}
    </button>

    {startError && <ErrorBox {...friendlyApiSentence(startError)} />}
    {startingRank && <p className="suite-text">Starting the ranking…</p>}

    <JobMessage label="Comparison" job={compare} />

    {compare.status === "running"
      && <>
        {attachedId !== null && attachedId === compareJobId
          && <p className="suite-text">A comparison started earlier is still running. It is shown here again; you can follow it or cancel it.</p>}
        {sum.estimate && <p className="suite-text">{estimateText(sum.estimate, sum.estimate.mode)}</p>}

        {sum.saturated
          ? <p className="suite-text">{SATURATED_TEXT}</p>
          : sum.current
          && <>
            <p className="suite-text">{named(pairProgressText(sum.current))}</p>
            <PairStep current={compare.current} events={compare.events} unreachable={compare.unreachable} />
            {sum.current.percent !== null
              && <progress
                max={100}
                value={sum.current.percent}
                aria-label="Current pair progress"
              />}
          </>}

        <p className="suite-text">At least {pairsDoneText(sum)}</p>
        <button type="button" className="secondary-button suite-btn" disabled={compare.cancelRequested} onClick={() => void compare.cancel()}>Cancel comparison</button>

        <details className="suite-log">
          <summary>{LOG_SUMMARY_TEXT}</summary>
          <pre>
            {compare.events.slice(-MAX_EVENTS_SHOWN).map(e => e.msg).join("\n")}
          </pre>
        </details>
      </>}

    {compare.status === "cancelled" && lastRun
      && <button
        type="button"
        className="secondary-button suite-btn"
        disabled={busy || disabledReason !== null}
        onClick={() => start(lastRun)}
      >Run the comparison again</button>}

    <div role="status">
      {returned && rank.status === "done" && isRankDocument(rank.results) && <Notice>{LAST_FINISHED_TEXT}</Notice>}
      {returned && canRetryRank && <Notice>{LAST_NOT_RANKED_TEXT}</Notice>}
    </div>

    {stale && compare.status !== "running" && !busy
      && <Notice>You changed the files or the choices, so the earlier comparison is out of date and hidden. Press Compare and rank to run it again.</Notice>}

    {showAnswers && compare.status !== "running" && isCompareDocument(compare.results)
      && <>
        <p className="suite-text">{estimateText(compare.results.estimate, compare.results.mode)}</p>

        <ul>
          {compare.results.pairs.map((p, i) => p.report === null && <li key={`${i}-${p.a}-${p.b}`}>
            Failed pair: {twins(p.a, p.b).join(" vs ")}
          </li>)}
          {compare.results.dropped.map((d, i) => <li key={i}>Not compared: {named(d.file)}: {noLongDashes(d.reason)}</li>)}
        </ul>
      </>}

    {rankStartError && <ErrorBox {...friendlyApiSentence(rankStartError)} />}
    <JobMessage label="Ranking" job={rank} />
    {canRetryRank
      && <button
        type="button"
        className="secondary-button suite-btn"
        disabled={startingRank}
        onClick={() => startRank(lastRun, compareJobId, serverRanks)}
      >Retry ranking</button>}
    {rank.status === "running"
      && <button type="button" className="secondary-button suite-btn" disabled={rank.cancelRequested} onClick={() => void rank.cancel()}>Cancel ranking</button>}

    {showAnswers && rank.status === "done" && isRankDocument(rank.results)
      && <RankResult doc={rank.results} devices={devices} />}
    {showAnswers && compare.status !== "running" && pairNotes.length > 0
      && <Disclosure summary="More about the picture checks"><PairNotes notes={pairNotes} /></Disclosure>}
  </div>;
}
