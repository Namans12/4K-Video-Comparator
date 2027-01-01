import supportedDevicesJson from "../compare/supported-devices.json";
import { EvidenceLegend } from "../suite/EvidenceLegend";
import type { DevicesDocument } from "../suite/types";
import { EVIDENCE_WORDS } from "../suite/types";
import { FS_NAMES, AUDIO_NAMES } from "../suite/verdict";
import "../suite/suite.css";
import "../compare/compare.css";

const own = (v: unknown, k: string): unknown =>
  v !== null && typeof v === "object" && Object.prototype.hasOwnProperty.call(v, k) ? (v as Record<string, unknown>)[k] : undefined;

/** Read-only information about the fixed supported devices (release order), from the live catalogue. */
export function DevicesInfo({ devices }: { devices: DevicesDocument | null }) {
  const found = devices === null || !Array.isArray(devices.devices) ? [] : supportedDevicesJson.devices
    .map((fixed) => ({ fixed, device: devices.devices.find((d) => d.id === fixed.id) ?? null }))
    .filter((x) => x.device !== null);
  return <div className="devices-info">
    <p className="compare-help">
      Fixed list: TV first, then laptop, then tablet. Calibration (TV) is where your own playback tests improve the
      TV's rules.
    </p>
    {devices === null && <p role="status" className="compare-help">
      The device list is not available. Check that the comparison engine is installed.</p>}
    {found.map(({ fixed, device }) => {
      const d = device!;
      const fs = own(d.settings, "usb_filesystem");
      const audio = own(d.settings, "audio_output");
      return <article key={fixed.id} data-device={fixed.id} className="devices-item" aria-labelledby={`device-${fixed.id}`}>
        <h3 id={`device-${fixed.id}`} className="devices-name">{fixed.label}</h3>
        <p className="devices-model">{d.label}</p>
        <dl className="devices-facts">
          <dt>Rules version</dt><dd>{typeof d.rules_version === "number" ? d.rules_version : "unknown"}</dd>
          <dt>Your own tests</dt><dd>{d.verified_by_owner || d.players.some((p) => (p.overrides ?? []).length > 0) ? "Some rules are confirmed by your own tests"
            : "Not yet confirmed by your own tests"}</dd>
          <dt>USB file system</dt>
          <dd>{typeof fs === "string" && Object.hasOwn(FS_NAMES, fs) ? `${FS_NAMES[fs]} (from your settings)` : "Not set"}</dd>
          <dt>Audio output</dt>
          <dd>{typeof audio === "string" && Object.hasOwn(AUDIO_NAMES, audio) ? `${AUDIO_NAMES[audio]} (from your settings)` : "Not set"}</dd>
        </dl>
        <h4 className="devices-sub">Players</h4>
        <ul className="devices-players">
          {(Array.isArray(d.players) ? d.players : []).map((p) => <li key={p.id} className="devices-player">
            <span className="devices-player-head">
              <strong>{p.label}</strong>{p.default && <span className="devices-badge">Default</span>}
            </span>
            <span className="devices-chips">
              <span className="devices-chips-lead">Rules from:</span>
              {EVIDENCE_WORDS.map((w) => {
                const n = own(p.rule_counts, w);
                const count = typeof n === "number" ? n : 0;
                return <span key={w} className={count === 0 ? "devices-chip devices-chip-zero" : "devices-chip"}>
                  {`${w.charAt(0).toUpperCase()}${w.slice(1)} ${count}`}
                </span>;
              })}
            </span>
          </li>)}
        </ul>
      </article>;
    })}
    <EvidenceLegend />
  </div>;
}
