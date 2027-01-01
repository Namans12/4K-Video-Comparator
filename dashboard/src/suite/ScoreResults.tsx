import type { DevicesDocument, ScoreRecord } from "./types";
import { NO_RECORDS_TEXT } from "./messages";
import { groupPlayback, PARTIAL_TEXT, recordName } from "./verdict";
import { DeviceCard } from "./DeviceCard";
import { Disclosure, versionTitles } from "../ui";

export function ScoreResults({ records, devices }: { records: ScoreRecord[]; devices: DevicesDocument | null }) {
  if (records.length === 0) return <p className="suite-text">{NO_RECORDS_TEXT}</p>;
  const titles = versionTitles(records.map(r => ({ path: r.source.path, uri: null })));
  return <div>{records.map((rec, i) => <section className="suite-record" key={rec.id}><h3 className="suite-heading">{rec.source.real_name || !rec.source.path ? recordName(rec) : titles[i]}</h3><Disclosure summary="Details"><p className="suite-text suite-muted">{rec.source.path}</p></Disclosure>
    {rec.source.partial && <><p className="suite-text suite-partial">{PARTIAL_TEXT}</p><ul>{(rec.source.caveats ?? []).map((text, index) => <li key={index}>{text}</li>)}</ul></>}
    {groupPlayback(rec, devices).map(group => <DeviceCard key={group.deviceId} group={group} record={rec} />)}
  </section>)}</div>;
}
