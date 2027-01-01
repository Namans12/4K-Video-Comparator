import type { ReactNode } from "react";
import { Disclosure, Notice } from "../ui";
import type { AreaBar, ShortAnswerModel, ShortRow } from "./shortVerdict";

function FileRow({ row }: { row: ShortRow }) {
  return <li className="short-file">
    <span className="short-badge" data-tone={row.tone}>{row.badge}</span>
    <div className="short-file-text"><div className="short-file-name">{row.name}</div><div className="short-soft">{row.why}</div></div>
    <span className="short-size">{row.size}</span>
  </li>;
}

function Bars({ names, areas }: { names: [string, string]; areas: AreaBar[] }) {
  return <ul className="short-areas" aria-label={`${names[0]} and ${names[1]}, picture areas`}>
    {areas.map((a) => <li key={a.label} className="short-area">
      <strong>{a.label}</strong>
      <div>{([0, 1] as const).map((i) => <div key={i} className="short-bar" data-better={a.better === i}>
        <span>{names[i]}</span>
        <svg viewBox="0 0 100 8" preserveAspectRatio="none" aria-hidden="true"><rect className="short-bar-track" width="100" height="8" /><rect className="short-bar-fill" width={Math.max(0, Math.min(100, a.values[i]))} height="8" /></svg>
        <span>{a.values[i].toFixed(0)}</span>
      </div>)}</div>
      <span className="short-diff" data-tone={a.better === null ? "same" : "good"}>{a.better === null ? a.word : `${names[a.better]}: ${a.word.toLowerCase()}`}</span>
    </li>)}
  </ul>;
}

/** The first thing on a result: what to keep and what to delete, before every other card. */
export function ShortAnswer({ model, children }: { model: ShortAnswerModel; children?: ReactNode }) {
  return <section className="short-answer" aria-label="The short answer">
    <p className="compare-question-title">The short answer</p>
    <div className={`ui-card short-card${model.sure ? " compare-winner" : " short-unsure"}`}>
      <h2 className="ui-card-title compare-keep" id="compare-answer-title" tabIndex={-1}>{model.headline}</h2>
      {model.lead !== "" && <p className="compare-reason">{model.lead}</p>}
      {model.size !== null && <p className="compare-reason short-worth"><strong>Is the bigger file worth its size?</strong> {model.size}</p>}
      {model.subtitles !== null && <p className="compare-reason short-worth"><strong>Subtitles:</strong> {model.subtitles}</p>}
      {model.remarks.map((r) => <p key={r} className="compare-reason">{r}</p>)}
      {model.note !== null && <Notice>{model.note}</Notice>}
      {model.same.length > 1
        ? <div className="short-group"><p className="short-group-title">Same picture: you need only one of these</p><ul className="short-files">{model.same.map((r) => <FileRow key={r.key} row={r} />)}</ul></div>
        : null}
      {(model.same.length === 1 || model.rows.length > 0) && <ul className="short-files">
        {(model.same.length === 1 ? [...model.same, ...model.rows] : model.rows).map((r) => <FileRow key={r.key} row={r} />)}
      </ul>}
      {children}
      {model.pair !== null && <div className="ui-table-wrap ui-table-fit-wrap"><table className="ui-table ui-table-fit short-table" aria-label="The two versions side by side">
        <thead><tr><th scope="col">What</th><th scope="col">{model.pair.names[0]}</th><th scope="col">{model.pair.names[1]}</th><th scope="col">Difference</th></tr></thead>
        <tbody>{model.pair.rows.map((r) => <tr key={r.what}><th scope="row">{r.what}</th><td data-label={model.pair?.names[0]}>{r.cells[0]}</td><td data-label={model.pair?.names[1]}>{r.cells[1]}</td><td data-label="Difference" className="short-diff" data-tone={r.tone}>{r.diff}</td></tr>)}</tbody>
      </table></div>}
      {model.best.length > 0 && <div className="ui-table-wrap ui-table-fit-wrap"><table className="ui-table ui-table-fit short-table" aria-label="Which version is best for what">
        <thead><tr><th scope="col">Best for</th><th scope="col">File</th><th scope="col">Why</th></tr></thead>
        <tbody>{model.best.map((r) => <tr key={r.what}><th scope="row">{r.what}</th><td data-label="File">{r.file}</td><td data-label="Why">{r.why}</td></tr>)}</tbody>
      </table></div>}
      {model.bars.length > 0 && <Disclosure summary="What is different in the picture, and by how much?">
        {model.bars.map((b) => <Bars key={b.names.join("|")} names={b.names} areas={b.areas} />)}
        <p className="short-soft">Longer is better. These numbers only compare the two files next to each other.</p>
      </Disclosure>}
      {model.foot.length > 0 && <p className="short-soft">{model.foot.join(" ")}</p>}
    </div>
  </section>;
}
