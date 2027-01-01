// What the Suite UI reads from the Dashboard (videosuite 0.4.0 contract, fixtures in tests/fixtures/suite).
// The contract is additive: unknown extra keys are tolerated and never required.

export type Verdict = "PLAYS_WELL" | "PLAYS_DEGRADED" | "RISKY" | "WONT_PLAY";
export const VERDICTS: readonly Verdict[] = ["PLAYS_WELL", "PLAYS_DEGRADED", "RISKY", "WONT_PLAY"];

export type EvidenceWord = "official" | "owner" | "reviewed" | "forum" | "inferred" | "unknown";
export const EVIDENCE_WORDS: readonly EvidenceWord[] = ["official", "owner", "reviewed", "forum", "inferred", "unknown"];

export type VersionStatus = "ok" | "too_old" | "unavailable" | "error" | "unchecked";

export interface SettingsBlock {
  path: string | null;
  loaded: boolean;
  errors: string[];
  applied_count: number;
}

/** GET /suite/version (always HTTP 200). */
export interface VersionInfo {
  status: VersionStatus | string;
  tool_version: string | null;
  minimum: string;
  capabilities: string[];
  schemas: Record<string, string>;
  engine_tag: string | null;
  message: string;
  checked_at: number;
}

export interface OverrideInfo { rule: string; source: string; reason: string; confidence: string; }

export interface PlayerInfo {
  id: string;
  label: string;
  default: boolean;
  rule_counts: Record<string, number>;
  overrides?: OverrideInfo[];
}

export interface DeviceInfo {
  id: string;
  label: string;
  rules_version?: number;
  verified_by_owner?: boolean;
  players: PlayerInfo[];
  settings?: { usb_filesystem: string | null; audio_output: string | null };
}

/** GET /suite/devices: the CLI's devices document. */
export interface DevicesDocument {
  schema: string;
  tool_version: string;
  devices: DeviceInfo[];
  settings?: SettingsBlock;
}

/** GET /suite/settings (T15). */
export interface SettingsOverride {
  player: string | null;
  rule: string | null;
  source: string | null;
  reason: string | null;
  confidence: string | null;
}
export interface DeviceSettings {
  label: string;
  usb_filesystem: string | null;
  audio_output: string | null;
  overrides: SettingsOverride[];
}
export interface SuiteSettings {
  tool_version: string | null;
  supported: boolean;
  path: string | null;
  loaded: boolean;
  errors: string[];
  applied_count: number;
  devices: Record<string, DeviceSettings>;
}

export interface Issue {
  code: string;
  severity: string;      // veto | warn | risk | info (unknown values tolerated)
  message: string;
  confidence: string;    // one of the six words, or "n/a"
  rule?: string;
}

/** records[].playback["<device>/<player>"] */
export interface PlaybackResult {
  device: string;
  player: string;
  verdict: Verdict | string;
  score: number;
  score_range: number[];
  evidence: string;
  effective_hdr: string;
  effective_hdr_class?: string;
  effective_audio: string | null;
  issues: Issue[];
  hints: string[];
  usb_filesystem?: string | null;
  usb_filesystem_source?: string | null;
  audio_output?: string | null;
}

/** records[].best_player["<device>"] */
export interface BestPlayer {
  player: string;
  label: string;
  verdict: Verdict | string;
  score: number;
  default_player: string;
  switch: boolean;
  reason: string;
}

export interface RecordSource {
  path: string;
  magnet?: string | null;
  probe_coverage?: string;
  partial?: boolean;
  probed_bytes?: number;
  real_name?: string;
  caveats?: string[];
}

export interface ScoreRecord {
  id: string;
  source: RecordSource;
  playback: Record<string, PlaybackResult>;
  best_player?: Record<string, BestPlayer>;
}

export interface ScoreDocument {
  schema: string;
  tool_version: string;
  records: ScoreRecord[];
  settings?: SettingsBlock;
}

/** Picture-tie and preference fields of a rank row (additive; older results lack all of them). */
export interface RankShareFields {
  /** How many of this file's pairs measured the same picture. */
  picture_ties?: number;
  /** Labels of the files that measured the same picture as this one (only pairs the engine calls the same picture). */
  same_picture_as?: string[];
  /** Labels of the files that are even with this one on picture without measuring the same (balanced, uncertain or no counts). */
  even_with?: string[];
  preference_wins?: number;
  preference_losses?: number;
  /** 0 to 100 over the picture-tied pairs only; null when no pair measured the same picture. A different scale from quality_score. */
  preference_share?: number | null;
  /** One entry per picture-tied pair that a preference (not the pictures) decided. */
  preferences?: { other: string; preferred: boolean; rule: string | null; stage?: string; /** Why the pair was even: "same", "even" or "uncertain". Missing or unknown reads as plainly even. */ picture?: string }[];
  /** Pairs a format rule decided (for example Dolby Vision over SDR), with the file the measured pictures leaned to by picture checks won ("same", "even" or "uncertain" for neither). */
  rule_wins?: RuleResult[];
  rule_losses?: RuleResult[];
  /** Device rows only: the engine's own sentence for each rule win (the row's `why` may carry it even when the order is unchanged). */
  rule_notes?: string[];
  /** True when this file shares its place: only the size or the name put it above or below the other one (QA round 4, P7). */
  shared_rank?: boolean;
  /** Labels of the files whose frames matched this one only partly: the engine's own warning about that comparison. */
  partly_matched?: string[];
  /** What put the row in its place, in the engine's words ("measured", "rule", "no clear pick: ...", ORDER_PLAYBACK on a device). */
  order_basis?: string | null;
}
/** The files that share first place, and why; null when there is a first place. Absent on older results. */
export interface NoClearPick { reason: string; ids: string[]; labels?: string[] }

/** One check of a pair that leaned to a file: `better` is 0 or 1, the file in `names`; `even` when the two read the same. */
export interface LeanCheck { kind: "axis" | "metric"; label: string; better: 0 | 1; values: (number | null)[]; percent: number | null; even: boolean }
/** What a pair's report adds (the Dashboard passes it on from the report): the measured leans that decided nothing, and
 *  the size note of the detail checks when the two pictures differ in size. */
export interface PairNote {
  names: [string, string]; ids: [string, string] | null;
  leans: { why: string; checks: LeanCheck[] } | null; measured_at: string | null;
}
/** picture_lean: a file label, or "same" / "even" / "uncertain"; score_gap: the weighted score gap, a separate fact.
 *  From engine f0cbfed0: picture_checks (picture checks won by the rule's winner, by its loser, and even: the basis of the
 *  lean) and picture_scores (the two overall picture scores); null or absent when not recorded. */
export interface RuleResult {
  other: string; rule: string | null; picture_lean?: string | null; score_gap?: number | null;
  picture_checks?: { winner: number; loser: number; even: number } | null;
  picture_scores?: { winner: number; loser: number } | null;
}

export interface QualityRow extends RankShareFields {
  id: string;
  label: string;
  rank: number;
  games: number;
  quality_score: number | null;
  margin?: number;
}

export interface RankRow extends RankShareFields {
  id: string;
  label: string;
  quality_score: number | null;
  quality_rank: number;
  playback_score: number;
  score_range?: number[];
  verdict: Verdict | string;
  evidence: string | null;
  effective_hdr: string | null;
  effective_audio: string | null;
  reasons: string[];
  /** The player's issues for this version (the same list a Quick player row carries); absent on older answers. */
  issues?: Issue[];
  why: string | null;
  tier?: number;
  device_score?: number | null;
  ranking_score?: number | null;
  device_rank?: number;
  neutral_quality_score?: number | null;
  neutral_quality_rank?: number;
  quality_note?: string;
}

export interface FormatCreditRemoved {
  a: string;
  b: string;
  rule: string;
  shown_as: string;
  measured: (number | null)[];
  winner: string | null;
}

export interface RankDevice {
  ranking: RankRow[];
  will_not_play: RankRow[];
  not_compared: RankRow[];
  crossing?: number | null;
  crossing_note: string | null;
  quality_basis?: string;
  format_credit_removed?: FormatCreditRemoved[];
  no_clear_pick?: NoClearPick | null;
}

export interface RankDocument {
  schema: string;
  tool_version: string;
  quality: QualityRow[];
  same_picture_groups: string[][];
  not_compared: string[];
  missing_pairs: string[][];
  weights: { quality: number; playback: number };
  devices: Record<string, RankDevice>;
  stale_reports?: { name1: string; name2: string; mode?: string; reason: string }[];
  legacy_reports?: { name1: string; name2: string }[];
  head_to_head_conflicts?: { winner: string; ranked_above: string }[];
  settings?: SettingsBlock;
  no_clear_pick?: NoClearPick | null;
  /** Record id to display name, sent only when two of the files have the same name (they get their folder). */
  names?: Record<string, string>;
  /** What the ranking share and the preference share mean (the engine's own sentences); absent on older results. */
  share_scale?: { quality_score?: string; preference_share?: string; relative_to_this_set?: boolean };
}

export interface CompareDocument {
  schema: string;
  tool_version: string;
  mode: string;
  estimate: { pairs: number; minutes: number };
  shortlist: string[];
  dropped: { file: string; reason: string }[];
  pairs: { a: string; b: string; report: string | null }[];
  failed: number;
  settings?: SettingsBlock;
  pair_notes?: PairNote[];
}

export interface JobEvent { msg: string; ts: number; }

/** GET /job/{id}. `status` is running | done | error | cancelled. Suite jobs put the CLI document in `results`. */
export interface Job {
  status: string;
  progress: string;
  current: string;
  total: number;
  results: unknown;
  error: string | null;
  error_kind: string | null;
  events: JobEvent[];
  kind: string;
  error_detail?: string;
  exit_code?: number;
  /** A Suite comparison started with ranking choices: the ranking the server started when it ended (QA round 4, M5),
   *  or why none could start (`rank_error_kind` "busy" when two score/rank jobs already run). */
  rank_job_id?: string;
  rank_error?: string;
  rank_error_kind?: string;
  /** Make best of both: the step it is at, how much is copied and how far the sound was moved. */
  step?: string;
  percent?: number | null;
  shift?: number | null;
}

export interface JobStarted { job_id: string; }

/** analysis.suite on a magnet analysis (magnet_suite.py). */
export type MagnetSuiteResult =
  | { status: "ok"; tool_version?: string; partial?: boolean; record?: ScoreRecord; best_player?: Record<string, BestPlayer> }
  | { status: "unavailable"; message?: string; tool_version?: string | null }
  | { status: "error"; error_kind?: string; message?: string }
  | { status: "skipped"; message?: string };

export interface DeviceOptions {
  device?: string;
  player?: string;
  fs?: "fat32" | "exfat" | "ntfs";
  lang?: string;
}
export interface ScoreRequest extends DeviceOptions { paths: string[]; }
export interface RankRequest extends DeviceOptions { paths: string[]; reports_dir: string; }
/** `rank`: the run's device choices; the server keeps them and ranks the comparison itself when it ends (QA round 4). */
export interface CompareRequest { paths: string[]; out_dir: string; mode: "fast" | "accurate"; top: number; rank?: DeviceOptions; }
/** GET /suite/compare/state: the Suite comparison this app started that is still running (`job`), the newest finished
 *  one while the app runs (`last`, with its `status`), and the default reports folder. `options` and `rank_job_id` are
 *  missing from an older app. */
export interface RunningCompare {
  job_id: string; paths: string[]; out_dir: string; mode: "fast" | "accurate"; top: number | null;
  options?: DeviceOptions | null; rank_job_id?: string | null; status?: string;
}
export interface CompareState { job: RunningCompare | null; last?: RunningCompare | null; default_out_dir: string }
