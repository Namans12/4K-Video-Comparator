# Adding a device later (guide for a future agent)

Written 2026-11-16. Not part of the final ship plan: the app supports exactly three devices today, in this fixed order: Sony Bravia 8 II (TV), ASUS Vivobook Pro 16X (laptop), Galaxy Tab S9 Ultra (tablet). Use this only when the owner asks for a new device. It is a small job (one data file plus about six one-line edits); do not build a device editor.

## 1. What a device is

One JSON file in `D:\Video Comparizer\videosuite\devices\`. Every `*.json` there is loaded and validated by `videosuite/device_profile.py` (`load_profiles`, `load_profile`). The file name does not matter; the `id` inside must be unique. Copy the closest existing profile and edit it:

- `sony_bravia_8_ii.json` for a TV (has USB file system limits and three players),
- `vivobook_pro_16x.json` for a Windows PC,
- `galaxy_tab_s9_ultra.json` for an Android tablet or phone.

## 2. The profile format (validated; a wrong file stops the suite with a clear error)

Top level: `id` (lower case, underscores), `label` (shown to the owner), `rules_version` (start at 1; raise it by 1 on every later change), `verified_by_owner` (false until the owner has tested on the real device), `display` (`type`, `width`, `height`, `hdr` list, `peak_nits` as `[low, high]` ascending), `players` (at least one; exactly one has `"default": true`).

Each player: `id`, `label`, `default`, `sources` (short name to URL), then the rule sections `video_codecs`, `containers`, `hdr_map`, `audio`, `subtitles`, plus `filesystem` (`fat32_max_bytes` or null, `note`) and `weights` (`video`, `audio`, `subtitles`, `container`; copy from a sibling profile). An optional `behaviour` section exists on the Bravia profile.

Rule rows are short lists:

- `video_codecs`, `containers`: `[value, evidence, reason, source]`, value `ok` or `risky` (see a sibling for the other values).
- `audio`: `[value, evidence, reason, source]`, value such as `decode`, `unknown`.
- `subtitles`: `[value, evidence, reason, source]`, value such as `supported`, `unknown`.
- `hdr_map`: `[what_you_see, dolby_vision_mode, score, evidence, reason, source]`, one row per input format: `dv_p5 dv_p7_mel dv_p7_fel dv_p8_1 dv_p8_4 dv_other hdr10plus hdr10 hlg sdr`. A key may carry a container suffix (`dv_p8_1@matroska`, `dts@mp4`) in `hdr_map` and `audio`.

Evidence is one of: `official`, `owner`, `reviewed`, `forum`, `inferred`, `unknown`. Rules of honesty the validator enforces: evidence `unknown` may only carry the cautious value (`risky` or `unknown`); a `source` must be a key of `sources`, or `inference`, or empty for unknown. Never write `owner` evidence by hand: it comes only from the owner's own tests (settings file or the calibration flow).

## 3. Steps

1. Research the device and its player apps; write the profile with a source for every non-inferred row. When unsure, use `risky`/`unknown` with evidence `unknown`. Do not guess in the device's favour.
2. Check it loads: `& "python" -m videosuite devices --json` (run in `D:\Video Comparizer`). The new id must appear with its players.
3. Tests in the Comparizer repo: add the new id wherever the three ids are listed in `tests/` (search for `galaxy_tab_s9_ultra`), then run the suite tests with the same interpreter (`-m pytest`). The frozen score fixture `tests/unit/fixtures/videosuite_scores_before_plan4a.json` must not change: a new device adds rows, it never changes existing ones.
4. Dashboard (`D:\Videolyzer\videolyzer-dashboard`), the places that list devices by hand:
   - `comparison_contracts.py:27` `SUPPORTED_DEVICES` (order = priority order),
   - `src/compare/supported-devices.json` (id + short label, same order),
   - `src/suite/verdict.ts:77` `DEVICE_NAMES`,
   - `src/suite/calibration/messages.ts:24-25` `DEVICE_NAMES` (and the player labels just above it if the device has a new player),
   - fixtures: `tests/fixtures/suite/devices.json` is a real capture of `devices --json`; regenerate it as described in Dashboard `docs/TESTING.md` ("Regenerating suite fixtures"), then fix any test that counts devices.
   Search both repos once more for an existing id (for example `vivobook_pro_16x`) to catch anything added after this guide was written.
5. Calibration (TV) is Bravia-only by design (`videosuite/calibration/catalogue.py:15`, `src/suite/calibration/CalibrationScreen.tsx:132`). A new device does not get a calibration kit unless the owner asks for one; that would be a separate, larger job.
6. Version and release: bump the suite version (`videosuite/__init__.py`), update `VIDEOSUITE.md` (section "Supported devices" near line 114) and the Dashboard README device list, then one normal release (see `docs/superpowers/START-HERE.md`, "Release").

## 4. Owner settings

The owner's personal corrections live in `%LOCALAPPDATA%\VideoComparator\suite\settings.json` (never edit it for them; show the change and let them apply it). Example structure: `videosuite/settings.example.json`. A new device works without any settings entry.

## 5. Done when

`devices --json` lists the device; Compare shows it as a fourth device pill in the agreed place in the order; a Quick comparison for that device gives verdicts with evidence words; all tests pass; the frozen fixture hash is unchanged.
