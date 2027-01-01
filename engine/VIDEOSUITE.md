# VideoSuite user guide

VideoSuite 0.7.0 combines file facts, measured picture quality, device playback rules and TV calibration. Run it from the repository with `python -m videosuite`, or on Windows with `setup\run_suite.bat`, followed by a command. Quote file paths containing spaces or shell characters.

## All-selected comparisons and immutable facts

`compare A.mkv B.mkv C.mkv --all-candidates --results overall --plan --out reports --json`
emits `videosuite-compare-plan/1` without creating the output folder or writing the
record cache. `--out` is still required. `--plan` requires `--all-candidates`.
All-selected work always uses accurate pixels, every readable input and every
unordered pair, including unplayable formats, verification warnings and files of
equal size/duration. Unreadable inputs remain in `candidates` and `failures`.
The estimate comes from the suite's pair cost estimate; it is not a guarantee.

`--results` accepts overall, device or both (legacy default both). Overall skips
device profiles, settings and playback. Remove `--plan` to execute. Legacy compare
without `--all-candidates` retains its playback shortlist and fast pixel default.
Capabilities `compare_all`, `compare_plan`, `neutral_only`, `record_snapshot` are
additive; the engine tag and facts version are unchanged.

Save the plan's exact records and candidates as `videosuite-record-snapshot/1`
with facts_version and records_digest, then pass `--records FILE` to reuse those
facts without probing again (`--records`). The digest is SHA256 of canonical UTF-8 JSON of
{facts_version,records,candidates}, sorted keys, compact separators, Unicode intact.
The suite rejects changed source stats, mismatched IDs, duplicate names, invalid
records, partial Full inputs and snapshots over 20 MiB before a worker starts.
`--audio-output` accepts tv_speakers, soundbar or avr as a per-run condition.

`rank --records FILE --reports reports --results overall --json` reuses the same
snapshot and real pair reports. Overall does not load profiles/settings and emits
`devices: {}` with the unchanged neutral `quality` rows, stale/legacy warnings,
equivalence groups and missing comparisons. Incomplete evidence does not establish
a whole-set winner. Device/Both retain neutral quality internally for the existing
device quality adjustment and 0.5/0.5 quality/playback fusion defaults.

For compare, plan and rank, `--primary-player` identifies the chosen player while
`--player all` evaluates every player of the specified `--device`. For example,
`--device sony_bravia_8_ii --primary-player just_player --player all` preserves
Just Player as primary while evaluating USB and Kodi alternatives. With alternatives
disabled, use `--player just_player`. Contradictory or foreign primary selections
are rejected before work. Omitting the new flag preserves legacy defaults.
The output adds `selected` and `evaluated_players` when a primary is supplied.
The per-run audio output is applied to a copy of parsed settings before calibration
condition enforcement; it never writes settings or manufactures owner evidence.

## Quick metadata recommendations

Source 0.7.0 also provides `quick --records FILE --results overall --json`.
`quick` accepts overall, device or both, with the same `--device`, `--player`,
`--primary-player`, `--fs`, `--lang` and `--audio-output` selection/conditions as Full.
Capability `quick_recommendations` advertises schema `videosuite-quick/1`.
Quick is a metadata estimate, never fast pixels or measured quality. It calls the
unchanged picture prior (width, HDR, bitrate, lossless audio) and groups exact ties;
filenames cannot break a tie. Known SDR is distinct from unknown HDR. An unknown
earlier discriminating fact makes a comparison insufficient; missing partial
audio or bitrate is unknown, not absence/zero. Inadequate coverage has no winner.

Device estimates first separate WONT_PLAY, healthy/broken picture, playback verdict
and the existing uncertainty-discounted playback value, then the metadata prior.
Each group retains observed fields, known masks, evidence, issues, score ranges,
effective HDR/audio and verification/partial caveats. Quick never calls fusion,
loads pixel/model modules, probes temporary partial paths or writes caches.
Detached `mark_partial` records use the same snapshot transport; their retained
temporary paths never count as full-file evidence. `overall` is null for Device,
`devices` is empty for Overall, and the chosen primary stays selected even if an
alternative is better. `alternatives` contains each evaluated non-primary player
in catalogue order as `{device, player, order}` with its complete QuickOrder.
No `quality_score` or `device_score` is fabricated. Version remains 0.7.0.

## One-screen Compare app (Part 2)

The packaged app opens on **Compare**, beside **Calibration (TV)**, a read-only
**Devices info** page and **Advanced**. The flow is: choose what you compare
(**Downloaded files** or **Magnet links**), add the versions, choose the results
(**Best overall**, **Best for my device** or **Both**), choose the depth
(**Quick (metadata)** or **Full (picture comparison)**), press **Check files and
estimate**, read the plan, press **Start**, then read the answer. A fresh screen
starts at Both, the TV with its default player, Full for downloaded files and Quick
for magnet links. Nothing is carried over from an earlier run, and a finished run
keeps showing the choices it was made with.

Add versions of one movie/title only. If you mixed titles or episodes, remove them and start a separate run for each title.
The app adds no title detection, episode matching, season handling or grouping.
Downloaded files take 2-50 distinct video files (**Choose files** opens the Windows
dialog without uploading or copying; pasted full paths work too). Repeated paths and
duplicate file names are refused before any work, because pair reports are matched
by file name. Magnet links take 2-8 links. Checking them fetches limited pieces of
each movie and may exchange data with other peers; it is not a full download. A
link with several videos asks you to pick one file; nothing is picked for you. Full
is disabled for magnet links: "Download the files first, then choose Downloaded files."

| Mode | Work performed | Work skipped and the answer shown |
| --- | --- | --- |
| Quick + Overall | file facts (partial facts for magnets), then `quick --results overall`: the unchanged picture prior | device rules, fusion, deep Dolby Vision, pixels and models; "Metadata estimate — picture not measured" |
| Quick + Device | file facts, then `quick --results device` with the chosen device, primary player and evaluated players | pixels, deep Dolby Vision, measured quality and fusion; "Best playback estimate for [device/player] — picture not measured", with the other players as alternatives |
| Quick + Both | one facts pass, then both estimates | the same expensive stages; both labels, shown separately |
| Full + Overall | `compare --all-candidates --plan`, the accurate all-candidates compare, then the neutral `rank --results overall` | device profiles, settings, playback and fusion; the measured neutral order, same-picture groups and gaps |
| Full + Device | the same pixel pass, then `rank --results device` for the chosen device and players | unrelated devices and the separate Best overall panel; the device ranking with reasons and evidence |
| Full + Both | one pixel pass, the neutral rank and the device rank | pixels are never repeated; both orders, shown separately |

Full always uses accurate pixels on every readable submitted version and every
unordered pair: no playback shortlist and no same-size/duration deduplication.
Before work the plan shows VideoSuite's own pair count and rough estimate; the app
invents no percentage or finishing time. A large set can take a very long time:
remove versions and check again, or choose Quick; nothing is trimmed automatically.
The fast shortlist stays only under Advanced, as explicitly limited evidence.

Quick is a metadata estimate, never a measured picture score. A magnet probe reads
only the start (and for MP4/M2TS the end) of a file, so its facts are partial: an
unknown fact stays unknown, a missing bitrate is not zero and equal facts are a tie.
Every submitted version stays listed. An unreadable version, a failed pair or a
failed link makes coverage incomplete, and then there is no whole-set winner.

Supported devices are fixed, in this order:

1. `sony_bravia_8_ii` — Sony Bravia 8 II (TV), starting with its built-in USB player;
2. `vivobook_pro_16x` — ASUS Vivobook Pro 16X (laptop);
3. `galaxy_tab_s9_ultra` — Galaxy Tab S9 Ultra (tablet).

Players, labels and rules come from `devices --json`; a profile outside this list is
not offered. This release has no add, remove, restore or reorder controls and no
personal device list; Devices info only shows the profiles, players and evidence.
Evidence words stay official / owner / reviewed / forum / inferred / unknown, where
owner = tested by Naman (never a software guess); unverified notices and score
ranges stay visible.

Device/Both runs freeze an exact copy of the effective settings and the device rule
versions. If the settings or rules change before ranking or publication (for
example after a Calibration apply or undo), the run ends `settings_changed`: no new
device ranking is made, the verified pair reports stay viewable, and you run it
again to use the new rules. Earlier results keep the basis they were made with.
Calibration changes playback rules only, never the measured neutral picture scores.
Cancel stops at the next stage boundary. A stopped run is not resumed halfway through
a pair; a new run recomputes its pairs. Closing the browser never stops a run;
reopening the shortcut reconnects to it.

Each result lists its reports. JSON, text and log reports open inside the app as
plain text after their checksum is compared with the run result; an HTML report
opens only in a fully sandboxed frame without scripts; **Export** downloads the
original bytes. Reports are reached only through the run's opaque report links,
never through a local file path.

Fallbacks stay installed: **Advanced** holds the legacy Analyze view (Bravia-only)
and Suite (all devices) with the fast shortlist; the Tk GUI (`setup\run_gui.bat`)
keeps the VMAF reference comparison and presets; `setup\run_cli.bat` keeps the remux
plan; `setup\run_suite.bat` runs this CLI. Owner settings, calibration, observations,
reports and app data are preserved by updates and uninstall. The packaged app has
no runtime downloads and never fetches anything on first run. After the owner
commits both repositories, the installer is rebuilt and the installed app refreshed
as separate release steps; real-TV playback tests stay with the owner.

## Offline app launch and rollback

Part 1 packages VideoSuite 0.6.0 with `offline_payload` for Windows and the current
RTX 3050 Ti Laptop GPU, existing driver and approved CUDA 12.6 OpenCV build.
It does not promise the later 0.7.0 unified comparison features. `<I>` means the
install root, normally `D:\VideoComparatorPro`. The primary Start Menu/desktop
shortcut targets `<I>\python\pythonw.exe` plus stable `setup\launch_app.pyw`.
Subprocess windows stay hidden. The launcher binds 127.0.0.1:8000 or an OS-assigned
port, opens the actual origin and reuses only an authenticated same-user instance.

You can close this tab. Reopen the shortcut to return. Use Quit to stop the app.
Closing the browser leaves work running. **Keep running** withdraws a pending
**Quit when finished**, which blocks new jobs and waits for owned work to finish.
**Stop jobs and quit** starts cancellation, waits up to 10 seconds, forces owned
children, then waits up to 5 seconds; server graceful shutdown is bounded to
3 seconds. Stop cannot be withdrawn. A surviving worker is shown as an error;
Quit is not reported as complete while it survives. Job Object assignment
failure is logged and leaves crash cleanup best effort. No service/login startup.

Code lives in `<I>\app\releases\<build_id>\suite` and `dashboard`, with models/tools
inside that release and a hash-checked `release.json`. Private Python is 3.11.9;
venvs are constructed at final `<I>\runtimes\<lock_sha256>\suite` and
`<I>\runtimes\<lock_sha256>\dashboard` paths. A legacy `<I>\.venv` is reused only
after exact lock/provenance verification and is never modified. Each pointer
`<I>\app\current.json` / `previous.json` records its relative release/runtime
locations and manifest hash; never edit those JSON files by hand.

First-run status checks private package closures, required models, CUDA, explicit
ffmpeg/ffprobe/libvmaf, dovi_tool, MediaInfo and private magnet support. Any failed
required Full-engine check refuses Full before a pixel worker starts, including
missing/corrupt models, unavailable required CUDA and missing tools. Quick and
metadata paths stay available within their own tool requirements. There is no
silent CPU profile or metric substitution. Repair with the matching verified
offline installer; do not patch the runtime with a package manager.
The packaged cp311 libtorrent binary is required for release verification. The
approved wheel installs it as the package file
`Lib\site-packages\libtorrent\__init__.cp311-win_amd64.pyd` of the private Dashboard
runtime (a flat `libtorrent.cp311-win_amd64.pyd` is the only other accepted layout).
It is loaded in a disposable private cp311 process with restricted DLL directories. The existing
System32 OpenSSL 1.1 files are checked, never bundled/installed. If absent:
“Magnet links are unavailable on this PC (OpenSSL 1.1 files not found); file comparison still works”.
This magnet-only prerequisite does not block file comparison. All preflight
children are owned/cancellable and cannot start after Stop begins.

The source-to-install sequence uses already approved local inputs; no runtime npm,
first-run acquisition or build-time downloads. Only the plan's finite L1 inventory
`installer/acquisitions.json` authorizes acquisition, in that separate task.

1. Build/test the current two source checkouts with existing dependencies. Comparizer
   uses `python -m pytest tests/unit -q -k videosuite`
   and `-m pytest -q`; Dashboard uses its `.venv\Scripts\python.exe -m pytest -q`,
   `npm test`, `npm run lint`, and `npm run build`. Tests require fresh isolated
   settings/calibration/app/model/cache paths; never owner data or media. Node.js
   22.22.2 or a compatible supported newer version is a source-build requirement.
2. Capture the exact current Dashboard source snapshot with the plan's snapshot
   harness. Export from the Dashboard checkout using existing node_modules:
   `powershell -NoProfile -File scripts/build-app-payload.ps1 -Destination ABS_ARTIFACT_DIR -BuildId BUILD -Revision FULL_DASHBOARD_REVISION -SnapshotManifest ABS_SNAPSHOT_JSON`.
   Use `-RequireCommitted` for production. It emits `dashboard-BUILD.zip`, its
   `.manifest.json` and `.sha256`; backend/frontend/source/locks must agree.
3. From the Comparizer checkout run
   `powershell -NoProfile -File installer/build_installer.ps1 -DashboardArtifact ABS_DASHBOARD_ZIP -Acquisitions ABS_ACQUISITIONS_JSON -BuildId BUILD`.
   Exact installed Inno Setup 6.7.3 is required. Missing or unlisted payloads stop;
   no resolver/download fallback. Production requires the owner-committed clean
   source pair. Explicit `-Channel qa -QARoot ABS_OWNED_QA_ROOT -AllowDirty`
   emits visibly QA-only output with a separate uninstall identity; dirtiness
   never selects the channel. Release mode rejects both QA roots and AllowDirty.
   Release extraction uses normal per-user temporary storage and provisioning
   measures the actual install volume, without a QA ledger or assumed QA drive.
4. Installed QA is a separately authorized V-L3 task: clean/upgrade/rollback,
   native CUDA/models, controlled synthetic inputs and private torrent fixtures.
   Before any production refresh the owner must preserve dated backups of the
   entire protected `%LOCALAPPDATA%\VideoComparator\suite` and app data plus the
   existing install, and measure both inventories. Real-TV validation is owner-only.
   Run only the verified resulting installer, then the primary shortcut. Build
   success alone does not establish installed health or real-TV behavior.

Quit before upgrade or rollback. Maintenance holds the per-user launcher lease
and Calibration's write lock through release verification and atomic activation.
Failure restores prior pointers, stable launchers/tools and shortcuts; old code,
venvs and backups are never deleted to fit. D: base peak remains 40.5 GiB reuse /
48.5 GiB replacement (raising measured components as needed), C: 3 GiB margin.
Only a fresh owned QA root (named plan4b-qa-ID at the QA drive root)
holds QA/extraction, on a verified fixed local disk: actual expansion + 24 GiB
QA + 3 GiB margin. Retained simultaneous copies raise budgets; already materialized
bytes receive credit once. Recheck before copy/env/backup/switch; no space waiver.
Do not inspect other E: folders or owner media. Remove only this scratch root after
the later QA tasks finish. App data/IPC remains on NTFS, since the QA disk is exFAT.
The QA channel never executes the Python installer: prepare a verified QA-owned
Python 3.11.9 copy and pass `/QAPythonDir=ABS_QA_PYTHON_COPY` to the QA EXE.
QA copies it into its private target, uses separate QA shortcuts and refuses
targets outside its owned root. Supply isolated settings/calibration/app overrides
before QA. This validates the EXE/provision path but not Python's installer step.
Release keeps AppId `{7D3A6C52-5B1E-4F0A-9C77-2E41B8A0D6F3}`; QA never shares it.

Rollback uses installed `tools\activate_app_release.py` and the currently selected
Dashboard runtime (read its relative location from current.json). Replace the
values below with those verified in current.json / previous.json; run in PowerShell:

```powershell
$savedDataRoot = $env:VIDEOLYZER_DATA_ROOT
$verificationRoot = Join-Path ([Environment]::GetFolderPath('LocalApplicationData')) ('VideoComparator-rollback-' + [guid]::NewGuid().ToString('N'))
$createdVerificationRoot = $false
try {
    New-Item -ItemType Directory -Path $verificationRoot -ErrorAction Stop | Out-Null
    $createdVerificationRoot = $true
    $env:VIDEOLYZER_DATA_ROOT = $verificationRoot
    & 'D:\VideoComparatorPro\runtimes\CURRENT_DASHBOARD_LOCK\dashboard\Scripts\python.exe' 'D:\VideoComparatorPro\tools\activate_app_release.py' --install-root 'D:\VideoComparatorPro' --release-id PREVIOUS_BUILD --expected-previous CURRENT_BUILD
    if ($LASTEXITCODE -ne 0) { throw 'Rollback verification failed; current release retained' }
} finally {
    $env:VIDEOLYZER_DATA_ROOT = $savedDataRoot
    if ($createdVerificationRoot -and (Test-Path -LiteralPath $verificationRoot)) { Remove-Item -LiteralPath $verificationRoot -Recurse -Force }
}
```

Use a per-user NTFS local-app-data volume for this fresh verification directory.
The standalone entry also allocates and cleans owned temporary verification state
when no override is supplied; it never smokes against persistent owner app data.

The expected-current build protects against a raced switch; refusal leaves it
unchanged. Repair/rollback helpers verify the target before switching. Do not
copy a venv to another path or rerun online setup against it.

Open log opens `%LOCALAPPDATA%\VideoComparator\app\logs\backend.log` (or the
`VIDEOLYZER_DATA_ROOT` override); launcher logs are alongside it. Installer startup
and early refusal details are `<I>\install-bootstrap-*.log`, later provision is
`<I>\install_log.txt`. Owner settings/calibration/observations and app uploads/
reports are preserved by uninstall. Existing migration installs retain hidden
root CLI/Tk fallbacks `setup\run_suite.bat`, `run_cli.bat`, `run_gui.bat`; new clean
installs can use the selected suite runtime with its release's `-m videosuite`
or `gui.py` from the release suite directory and the manifest's tool directories
on PATH. These are manual fallbacks, not primary shortcuts or automatic repair.

The packaged Windows app advertises `offline_payload`. With `VIDEOSUITE_OFFLINE=1`,
the suite checks each required model's size and SHA256 before a pixel worker starts.
Missing or corrupt assets refuse Full comparison with a named asset error; there are
no runtime downloads and no substitute metrics. Repair the packaged release to restore
Full comparison. Metadata commands remain available. Source CLI defaults are unchanged.
The external wrapper preserves the engine's arguments, working directory and exit code;
the engine is `f0e29493`, with `FACTS_VERSION = 3`. The 2026-12-14 QA round changed scoring where findings proved it wrong
(motion and noise bursts, picture pairing by presentation time, the near-tie confidence cap, Quick
rate tolerances: 2%, 10% when a rate is an estimate; the HDR axis now uses its real name `hdr_fidelity` in the decision weights, so it carries weight 0.15, halved unless both files are HDR); the locked score snapshot is unchanged.
The 2026-12-16 QA round moved the engine to `6704a771`: an axis that is not compared (HDR fidelity when HDR meets SDR)
counts nowhere, a picture tie exports confidence 0 with the deciding rule named, and the reports read the result's own
decision fields. In `rank`, a pair decided by a tie-break (container, bit depth, bitrate, format order, audio) is a
picture tie: it counts as even and the preference is reported apart (`same_picture_as`, `preference_share`, `share_scale`).
Records also keep how much the HDR10+ and Dolby Vision checks read (`frames_scanned`, `slices_scanned`, `stop_reason`).
A result with no overall picture lead says which kind it is (`confidence_basis`: `picture_same`, every compared axis tied;
`picture_balanced`, each file measured better on some axes; `picture_uncertain`, the frames could not be matched well
enough), and only `picture_same` pairs are grouped as the same picture in `rank`. Format-rule wins name the file the
measured pictures favoured from the result's own `picture_leader`; saved results record the engine that measured them (`provenance`).
The 2026-12-17 follow-up moved the engine to `f0cbfed0` (wording, offline charts and report names only; no score changed).
The 2026-12-22 QA round moved the engine to `7af31859`: when two pictures differ in size, the detail checks enlarge the smaller
one to the larger one's size (`measured_at` names the size; pairs of one size measure exactly as before), the chosen alignment is
checked frame by frame around it (right within one frame: more trust, `fingerprint_verified`; low trust and a better place up to
12 frames away: moved there, `fingerprint_corrected`), and a file with no stream bitrate shows the file total minus audio or "not recorded",
never the whole-file rate. In `rank`, files that only the file size separates share one `rank` (`shared_rank`, `order_basis`,
`no_clear_pick`) unless they measured the same picture. The follow-up of the same day moved the engine to `26efa2c0`
(wording only: a tie says that nothing decided it, and why; a pick on frames that matched only partly says so in the reports and in
`match_warning`, and `rank` names those files in `partly_matched`; no score, winner or order changed).
The 2026-12-26 version moved the engine to `abb8dce7`: files that start at different points are matched on the pictures themselves
(the key pictures of a part of one file are looked for in the other, then the start difference is checked frame by frame at eight
places: `frame_search`; `frame_search_partly` keeps the trust under 0.75), and two files that share no picture are refused
(`no_shared_picture`; `compare --json` gives that pair `reason: "different_pictures"`). Files that start together measure exactly as
before. Dolby Vision profile 8.1 that the owner has seen working in a container gets full marks there. With `VIDEOSUITE_TOOLS_DIR` set (or `VIDEOSUITE_OFFLINE=1`), ffmpeg,
ffprobe, dovi_tool and mediainfo come from that folder, then PATH, and never from another fixed folder on the PC.
The 2026-12-27 fix moved the engine to `c9087dfd`: black bars are found at full size, and a file with bars is cut to exactly the
size of the cropped file next to it (`letterbox.match_areas`). Before, it could be cut a few rows too small and stretched back,
which blurred it and made the other file look better in texture and sharpness. The outermost rows next to removed bars are not
measured in either file (`letterbox.inner_areas`): that line is a hard edge, not detail. Pairs without black bars measure as before.
The 2026-12-28 version moved the engine to `43cb002a`. In HDR against SDR pairs both pictures get the same brightness and contrast
before the detail checks. A smaller picture can win motion, and noise when its detail is not clearly lower. The 720p codec rule applies
only when both files are 720p, so renaming or swapping files never changes a result. The start difference that was checked frame by
frame is the one used. AV1 files are lined up through ffmpeg (faster; the measured frames are read as before). Reports also give the
average brightness of both pictures (`picture_facts`), and an area without a measurement says so.

A second change the same day moved it to `5648e658`: lining two files up uses the black bars of the whole film. The bars were
looked for in every single frame, and the dark side of a dark scene was taken for a bar and cut off in the darker file, so two
copies of one film matched only partly. Pairs that matched before still match; no score formula changed.

The 2026-12-31 QA round moved it to `361bf250`: copies of one film at different frame rates (24 and 25) are lined up by time,
two different films are refused at different frame rates too, a black pause in both files no longer counts as a match, and
the second content check also uses the black bars of the whole film. No score formula changed.

The 2027-01-01 Avatar check moved it to `6661bb8f`. Scoring changed, with the owner's yes: a file name that only says "re-encoded from
disc", or nothing about the source, no longer costs points on noise, motion and information (it was 20, 5 or 10 %); WEBRip, HDTV,
DVDRip and CAM names keep their lower trust. Files with a few oddly timed frames are paired by the picture itself, so they are no
longer compared one frame apart.

The 2027-01-02 fix moved it to `f0e29493`: a picture rate written in the file that is clearly above the rate of the whole file is a
wrong label (left over from another file) and is no longer used; the rate is then the file total minus the sound. No score formula
changed.

The payload includes OpenCV BRISQUE model/range data, the default NIMA weights,
timm inception_resnet_v2.tf_in1k at revision
`836b07d7d599da247de92f148c7a07fda18afced` (resolved HF blob, snapshot and main ref),
CLIP ViT-B/32 weights and the CLIP BPE vocabulary from the approved openai-clip wheel.
The installed CLIP package's vocabulary is checked too. Packaged `TORCH_HOME`, `HF_HOME`,
HF hub cache and `CLIP_CACHE_DIR` point to release assets; HF/Transformers offline flags
and a process-wide socket denial prevent library fetches, including IPv6 and UDP.
BRISQUE data is also placed at `suite/models`, the unchanged engine's lookup location.

## Commands

| Command | Purpose | Example arguments after `python -m videosuite` |
|---|---|---|
| `facts` | Probe file metadata and release-name claims | `facts "movie.mkv" --json` |
| `score` | Evaluate picture presentation, audio and subtitles on devices | `score "movie.mkv" --device sony_bravia_8_ii --player all` |
| `rank` | Use existing pair reports for neutral quality and device rankings | `rank "a.mkv" "b.mkv" --reports "pair-results"` |
| `compare` | Shortlist files and run the pixel engine | `compare "a.mkv" "b.mkv" --out "pair-results" --mode fast` |
| `devices` | List profile and player IDs, rules and applied settings | `devices --json` |
| `version` | Report suite version, schemas, capabilities and engine tag | `version --json` |
| `calibrate` | Plan, build, record and apply TV playback calibration | `calibrate plan --json` or `calibrate build --out "calibration-kit" --yes` |

`devices` and `version` need no video files, ffprobe or record cache. Use `--help` on any command for usage.

`calibrate plan [paths…]` accepts optional source files or `--list FILE`; without
sources it plans invented clips and the manual test. Missing or offline sources
are shown as `needs_real_file`. Repeat `--player P` to choose players; the built-in
player is always included, and Kodi/Just Player are included only when their
observable prediction differs. Predictions show their evidence word.
`--deep-dv` verifies Dolby Vision 7 FEL/MEL in the current run; without verified
layer facts that test is informational. `--no-cache` and `--cache-dir DIR` control
the record cache; deep discovery always probes afresh.

`calibrate build --out DIR [paths…]` supports the same source options and
`--tests` (for example `T01,T04`) to select tests. It prints an estimated total size to stderr and
requires `--yes`. `--json` emits `videosuite-calibrate-plan/1` or
`videosuite-calibrate-build/1`; build progress goes to stderr. The output folder
cannot contain `&` or `%`, overlap a source folder, package or repository, have a
symlink/junction ancestor, or contain a planned filename. Builds reserve free
space, serialize on `.build.lock`, verify media privately, and publish `kit.json`
last with frozen predictions and media hashes. Failed or normally interrupted
builds are cleaned up. On Windows a force-killed build leaves its staging folder
and any already-published media until the next build into that folder cleans it.
Recovery removes abandoned publications only when journal hashes match; a
completed kit is preserved, and a retry refuses its existing planned names.
T16 is a manual test of your own file over 4 GB on exFAT; no large file is built.

### Known limits

T02's prediction is unknown by design: hearing sound does not prove how the
player chose the audio track. Its successful-sound answer is stored only.
Building a kit directly onto an exFAT/FAT drive is supported on Windows only;
POSIX publication uses hard-link creation, which those filesystems do not support.

For example, run `calibrate plan "D:\Movies\Movie.mkv" --json`, then
`calibrate build "D:\Movies\Movie.mkv" --out "D:\TV-kit" --yes --json`.
Plan prints the tests, source availability and predictions. Build prints the kit
ID, folder, descriptor path, size and unavailable tests. The kit contains short
invented clips, verified excerpts and `kit.json` with instructions and predictions.
Excerpts of your own movies are cut without re-encoding. Your movie files are
never changed. Copy the whole kit folder to the USB stick, then test on the TV.

### Record and apply calibration

After building, copy the kit folder to USB and play each test on the named player.
Use the instruction and question in `kit.json`; record what you observe, including
`unsure` or `skipped` when appropriate. These answers never become owner evidence.
Predictions and their evidence are frozen at build time. This workflow measures
playback only, not a quality ranking; a TV format banner never increases picture quality scores.

T01 needs TV speakers. Apply and preview skip an answer recorded under another
output, even if the settings and session agree with each other. For example:
"this test needs TV speakers; your session says avr — change the settings, confirm the conditions again, answer again".
Changing the session alone does not repair an old answer: repeat the test and record
a fresh answer under the required output.

T10 (DTS-HD MA) and T11 (PGS subtitles) name the exact source stream in the frozen
instructions and descriptor. Select that track by its ordinal among audio or
subtitle tracks (counting from 1), language, title when available, and codec/profile.
Record Not sure if you cannot select that track. T10 accepts Matroska sources only,
so its DTS-HD rule and prediction describe the tested container. All tracks stay
in the excerpt; hearing another track or seeing SRT subtitles does not test DTS-HD or PGS.
Older T10/T11 descriptors without a selected stream are skipped at apply time;
rebuild the kit and answer again using its track instructions.

1. `calibrate session --kit-file "D:\TV-kit\kit.json" --tv-software "YOUR-TV-VERSION" --audio-output tv_speakers --usb-fs exfat --json` confirms the conditions and prints the kit ID and saved session. Replace the version with the one shown by your TV. `--kit-file` names the descriptor, `--tv-software` records the TV software, `--audio-output` accepts `tv_speakers`, `soundbar` or `avr`, and `--usb-fs` accepts `fat32`, `exfat` or `ntfs`. Omitted output/filesystem conditions remain unknown and cannot support an override that requires them.
2. `calibrate record --kit K --test T01 --player builtin_usb --outcome O --note "Observed on my TV" --json` records one answer. Use the kit ID (`--kit`), test ID (`--test`), player (`--player`) and outcome ID (`--outcome`) from the descriptor; `--note` is optional. A confirmed session is required, and each answer retains its conditions. Re-record after TV software changes.
3. `calibrate status --kit K --json` reads the descriptors, session, answers and progress. Omit `--kit` to inspect the latest kit.
4. `calibrate apply --kit K --preview --json` shows proposed changes, skips, conflicts and a revision without writing. For example, `calibrate apply --kit K --revision REV --json` applies that preview and prints the changes and whether anything was written. Vetoes (`silent` or `unsupported`) also require a separate confirmation: `calibrate apply --kit K --revision REV --confirm-veto "T08:builtin_usb:audio.opus" --json`. Use the actual change ID from your preview; change IDs have the form `test:player:rule`. Changed answers, settings or conditions require a fresh preview.
5. `calibrate apply --undo K --json` removes only entries still equal to what that kit wrote and restores replaced entries where safe. Later manual edits are left and reported.
6. `calibrate report --kit K "movie.mkv" --json` shows playback verdict, score, evidence, audio/HDR and best-player changes before/after the applied kit. It accepts `--list`, `--device`, `--player`, `--fs` and `--lang` as for scoring. `--no-cache` and `--cache-dir` are accepted but ignored: report never reads or writes the record cache. An undone or superseded kit says `kit not active`.

In these examples, replace K with your kit ID, O with the chosen outcome ID and
REV with the preview revision. Record prints the saved answer, its match with the
prediction and progress. You can also record answers in the Dashboard's
"Calibration (TV)" tab. Undo prints removed or preserved entries and whether
settings changed. Each successful command exits 0, including a preview with
skips or a read-only command reporting `recovery_required`. Errors use the exit
codes below. Without `--json`, commands print a readable summary instead.

Apply uses `--preview` for inspection, `--revision` for the current preview token,
`--confirm-veto` for the veto change IDs, and `--undo` for a kit to undo.
Every calibration subcommand accepts `--json` with `tool_version` and its own schema:
`videosuite-calibrate-plan/1`, `videosuite-calibrate-build/1`,
`videosuite-calibrate-session/1`, `videosuite-calibrate-record/1`,
`videosuite-calibrate-status/1`, `videosuite-calibrate-apply/1`, and
`videosuite-calibrate-report/1`.

The store defaults to `calibration.json` beside the settings file;
`VIDEOSUITE_CALIBRATION` overrides its full path. Apply/undo use an OS lock beside
settings and an embedded transaction journal. Settings retain other entries and
their order, with an exact original-byte `settings.json.bak` before writes.
No backup is needed when the settings file did not exist. Formatting may change.
The lock file is `calibration.lock` in the settings folder. Session and record
write `calibration.json`; apply/undo also keep their history there and write
`rule_overrides` entries in `settings.json` with `kit`, `applied_at` and `when`.
The store has its own `calibration.json.bak`. Build uses a hidden
`.staging-<buildid>` folder with `journal.json` and `.build.lock` inside the kit
folder, before publishing the media and `kit.json`.
Malformed settings are refused by apply/undo/report. A damaged or wrongly
hand-edited `calibration.json` makes session, record, status, apply and report
refuse until repaired; they leave it and its backup alone. Plan/build do not read
that store and can still run. Read-only status, report and preview
never recover by writing: `recovery_required` means a pending transaction needs
recovery by a mutation. If settings match neither recorded transaction state,
mutation refuses and preserves the evidence for manual investigation.

Apply and undo re-check the settings file just before writing. A detected change
stops the settings write. This narrows but cannot close the window for another
program editing at the same instant. The lock coordinates calibration mutations;
it cannot stop your editor. Avoid editing settings during apply/undo.
`settings.json.bak` always holds the exact validated original bytes, even if
another program edits after the re-check.

Only decisive, unambiguous answers with known matching conditions can apply as
`owner` evidence with `owner_statement: true` and source `owner_test`; an override
never claims `official`. Informational tests and conflicting answers cannot apply;
resolve a conflict by re-recording one as `skipped`. Verified excerpts outrank
invented clips. Only answers you confirmed and then applied become "tested by you"
(`owner`) evidence. An entry counts as written by a kit only if it passes the
settings validator and exactly matches a committed, still-applied kit's history.
Hand-written, hand-edited or invalid entries are never replaced or removed,
even if they carry a `kit` key. Apply reports "manual entry present".
Several entries for one rule and scope (device, player and conditions) make apply
skip with "several entries for this rule and scope exist; remove the duplicates by hand".
When audio output or USB filesystem
changes, incompatible overrides are skipped as "measured under other settings";
test again under the new conditions.

What to do when a command stops:

- "settings changed while applying": close the settings editor, preview again
  with `calibrate apply --kit K --preview --json`, then run apply again with the new revision.
- Recovery pending: run the mutating command again, for example
  `calibrate apply --undo K --json`. It finishes or discards the pending change
  when settings match a recorded state. A third, different state needs manual
  investigation; repeating read-only status/report/preview cannot repair it.
- "needs a real file" (`needs_real_file`): connect the drive holding your movies
  and retry, for example `calibrate plan "D:\Movies\Movie.mkv" --json`.
  The test has no suitable source if it still shows this status.

`version --json` advertises the `calibration` capability. The Dashboard calibration
tab requires it; an older suite keeps the core Suite screen working and shows
"update VideoSuite to 0.5.0" in the calibration tab. Reinstall the suite before
using calibration through an installed Dashboard.

Options shared by `facts`, `score`, `rank` and `compare`:

| Option | Meaning |
|---|---|
| `--list` | UTF-8 text file with one path per line; adds to positional paths |
| `--json` | Emit one JSON object with schema and tool version |
| `--deep-dv` | Read the Dolby Vision RPU for FEL/MEL evidence; can take minutes per large file |
| `--no-cache` | Skip reading and writing cached per-file records |
| `--cache-dir` | Choose the record cache directory |

Device options for `score`, `rank` and `compare`: `--device` selects an ID or `all` (default); `--player` selects a player or `all` (default). A specific player requires a specific device. `--fs` accepts `fat32`, `exfat` or `ntfs` and overrides that device's settings file value. `--lang` selects the preferred audio/subtitle language (default `eng`).

For `score`, `--verbose` affects text only: it lists every info-level `hdr_uncertain` rule note instead of the summary. JSON already includes the issues. Text also shows subtitle results, useful player hints and the USB file-system note; when the file system is unknown, file-size suitability is uncertain.

For `rank`, `--reports` is required; `--wq` and `--wp` weight quality and playback (both default 0.5). For `compare`, `--out` is required; `--top` is shortlist size K (default 4, up to 2K files compared); `--mode` is `fast` or `accurate`. Fast mode compares the shortlist only; it does not refine anything itself and prints the hint `(then compare --mode accurate on the top two)`, so run `compare --mode accurate` on the top two files as a second step. Rank and compare require distinct paths and distinct file names because pair reports are matched by file name. Partial options `--real-size`, `--real-name`, `--coverage` belong to `facts` and `score` only; see Partial downloads.

Exit codes keep these meanings:

| Code | Meaning |
|---|---|
| 0 | OK |
| 1 | A pixel comparison failed; calibration safety refusals (damaged store, unresolved recovery, lock timeout, settings unreadable or wrong schema), plan/build I/O errors or a cancelled build |
| 2 | Bad usage or bad profile; unsafe calibration output folder; other calibration argument errors and generic I/O errors in session/record/status/apply/report |
| 3 | No readable file |
| 4 | ffprobe missing |

## Device-aware quality

The top-level `quality` list in `rank` stays device-neutral. A format hard win can count there even when a particular display cannot show its advantage. Device rankings combine playback with the quality that the device/player can show. Their `quality_basis` is `device` if any format win was demoted, otherwise `neutral`. `format_credit_removed` lists affected pairs, rules, shown classes, measured scores and the resulting winner (or a tie). Each device row's `quality_score` is the quality used in its ranking; `neutral_quality_score` and `neutral_quality_rank` retain the neutral comparison.

Dolby Vision/HDR10+ format credit is removed when the player cannot show the rule winner's advantage, including the DV-vs-HDR10+ ruling. Demotion requires a known format rule family and known effective HDR classes; broken/unknown classes and older reports missing this evidence retain their previous ranking. `DV_QUALITY` uses pixel-axis averages and retains its hard win when both files are shown as Dolby Vision. Demoted pairs prefer higher measured quality; a gap below 1 point or missing measurements becomes a tie. Unequal-class demotion text lists the two shown classes in a/b order without naming the winner.

The engine already demotes a `DYNAMIC_RANGE` rule unless the pixels support it, so the realistic effect is smaller than the review scenario: with Dolby Vision measured 70 versus 66, the neutral list is 70/30 and the tablet is 56.8/43.2. Dolby Vision stays ahead; do not expect the order to flip.

Quality scores average all pairs in the current set. Adding a third file can change the relative order of two files even if one beat the other head to head. `head_to_head_conflicts` reports that situation and is computed only for the neutral list; it does not promise device-specific conflict detection. Compare rankings across the same candidate set.

## Players and best_player

Use `devices` for current IDs. Sony BRAVIA 8 II includes its default built-in player, Kodi and Just Player. Galaxy Tab S9 Ultra and Vivobook Pro 16X have their own player profiles. Rules carry evidence, and new Just Player findings remain forum/inferred until owner playback tests.

`best_player` is reported per device when at least two players were evaluated. It recommends switching from the default when another player has a better playback class (playable, correct colours, better verdict), or scores at least 5 ranking points better in the same class. Subtitle warnings do not supply ranking reasons or best-player hints.

Dolby Vision 8.1 falls back to its HDR10 base on a display without Dolby Vision, with the same QoE as plain HDR10 on that player; this alone does not mean `PLAYS_DEGRADED`. On a DV display, losing DV can still mean degraded playback. A DV+HDR10+ hybrid can use a player's HDR10+ path. Installed Store extensions establish codec availability; they do not establish successful playback of every audio/HDR combination.

## Guard rules

Resolution, frame rate, HEVC level and subtitle-count limits produce risk/warn issues, never a veto, even for official limits. A portrait/rotated video can trip `max_height`; this is RISKY only, never a veto. Sony's HEVC level 5.2 guard is inferred-only. The built-in Sony subtitle-count limit of 20 is inferred and warns. Unusable preferred-language subtitles warn without changing score or verdict.

Only official/owner evidence may veto under the normal playback rules. Guard warnings are practical cautions rather than confirmed playback failures. Known deferred cases include DV 8.2 mapping, throughput/bitrate ceilings and Windows HDR detection; confirm uncertain rules with owner playback tests.

## Evidence legend

Evidence (weakest rule used): official = the maker's documentation; owner = tested by you; reviewed = a professional review; forum = user reports; inferred = our deduction; unknown = no information. A score range (for example 69-99) means the result is uncertain.

## Settings

The settings file is `%LOCALAPPDATA%\VideoComparator\suite\settings.json` on Windows. Elsewhere it is `$XDG_DATA_HOME/VideoComparator/suite/settings.json`, or `~/.local/share/VideoComparator/suite/settings.json` when XDG_DATA_HOME is unset. `VIDEOSUITE_SETTINGS` overrides this with a full file path. The loader also uses the POSIX fallback when LOCALAPPDATA is absent.

Copy and adapt `videosuite/settings.example.json` yourself; it is never copied automatically and intentionally is not installed as package data. Its full example is:

```json
{
 "schema": "videosuite-settings/1",
 "devices": {
  "sony_bravia_8_ii": {"usb_filesystem": "exfat", "audio_output": "tv_speakers"},
  "vivobook_pro_16x": {"players": {"windows_player": {"store_extensions": {"hevc": true, "av1": true}}}}
 },
 "rule_overrides": []
}
```

`schema` identifies the settings format. `devices` maps device IDs to owner facts. `usb_filesystem` accepts `fat32`, `exfat`, `ntfs`; a command's `--fs` takes precedence. `audio_output` accepts `tv_speakers`, `soundbar`, `avr`. Bundled audio rules describe TV speakers; soundbar/AVR substitutes rules only where a player declares that output (currently Kodi AVR). `players` maps player IDs; `store_extensions` records declared codec extensions with Boolean flags. A true flag supplies an owner codec-availability fact with source `owner_settings` and can only say OK, never veto.

With the sample settings, the Windows player on the Vivobook stays RISKY for E-AC-3 files until the owner tests E-AC-3 playback and records a tested `audio.eac3` override. Installing HEVC/AV1 extensions does not verify E-AC-3 audio.

`rule_overrides` is the durable home for calibration results and survives reinstalls because settings live outside the package/repository. Each entry needs `device`, `player`, `rule` (`section.key`), `value`, and a non-empty `reason`; `owner_statement` is a deliberate Boolean assertion of testing. Sections are `video_codecs`, `containers`, `hdr_map`, `audio`, `subtitles`, `limits`, `behaviour`. Values are ordered arrays: codecs/containers use `[status, conf, note, src]`; HDR uses `[out, risk, qoe, conf, note, src]`; audio/subtitles use `[mode, conf, note, src]`; limits use `[value, conf, note, src]`; behaviour uses `[value, conf, note, src]`. Use profile rules shown by `devices --json` for allowed values and source IDs.

The optional `behaviour` section's `audio_track_selection` rule accepts `best`
(choose the best usable track in the preferred language; also the default when
the rule is absent) or `default` (choose that language's flagged default track,
or its first track if none is flagged). If that default is silent while another
track can play, `default_audio_silent` warns of degraded playback and suggests
switching tracks. Audio mode `decode_objects` means the player renders Atmos
objects: an Atmos track is labelled `(Atmos objects)` and receives a +10 audio
score bonus, capped at 100. Plain `decode` keeps the `(Atmos bed only)` label.

Calibration entries may include `when`, for example
`"when": {"audio_output": "tv_speakers", "usb_filesystem": "exfat"}`.
Only the conditions needed by the test are stored. Hand-written entries may use
the same keys; a missing `when` imposes no condition. An entry applies only when
every listed condition is known and matches the current settings (`--fs` takes
precedence for USB filesystem). Changing conditions makes that entry inactive
until you restore them or test again under the new conditions.

R19: an override cannot claim `official`. Confidence `owner` requires `"owner_statement": true` and `src` of `owner_test` or `owner_settings`. Replacing an existing official/owner rule also requires confidence owner, that flag and one of those sources; weaker evidence cannot erase its veto. Reviewed/forum/inferred/unknown overrides cannot veto, and must not claim an owner statement. Every applied override is listed with its confidence and reason. Later overrides of the same rule win. Duplicate JSON keys are also last-wins and are not detected.

Missing settings are normal. Malformed, BOM-prefixed or half-edited settings never crash a command: UTF-8 BOM is accepted; invalid entries warn and are dropped while valid ones remain. Warnings go to stderr as `videosuite: settings: ...` and to JSON `settings.errors`, with exit codes unchanged. Read failures such as OSError can show the owner's own settings path in the warning; consider that when sharing logs. Files over 1 MB are ignored. The JSON settings block includes `path`, `loaded`, `errors`, `applied_count`; `devices --json` also exposes applied changes.

Score, rank, compare and devices also list valid entries measured under other
conditions in JSON `settings.inactive`, as `{rule, device, player, reason}`.
For example, `score "movie.mkv" --device sony_bravia_8_ii --fs fat32 --json`
lists an exFAT-only entry there. Inactive entries are not errors and print nothing
on stderr. An entry that is both invalid and out of condition is still reported
as an error. `version --json` keeps the four settings keys above without `inactive`.

## Partial downloads

Use one partial path per `facts`/`score` call. For example:

```powershell
python -m videosuite score "partial.mkv" --real-size 21474836480 --real-name "Movie.mkv" --coverage head --json
```

`--real-size` is the complete size in bytes (1 through 2**50, at least the file's on-disk logical size). `--real-name` is the complete file name, defaulting to the partial path's name; it must be a plain name of at most 255 characters, without folders, controls or forbidden directional/line separator characters. For a leading dash use `--real-name=-Movie.mkv`. `--coverage` accepts `head` (default) or `head_tail`; name and coverage require real size. `--probed-bytes` is how many bytes were really downloaded (0 through the real size; it requires real size too). `--deep-dv` is refused for partial files, and partial records are never cached.

The size and name refer to the complete release, while `source.partial`, `probed_bytes`, `probe_coverage` and `caveats` disclose the limited evidence. `probed_bytes` is the `--probed-bytes` value, or without it the partial path's logical size from the file system. Without the option a sparse `head_tail` file may therefore report the full logical size even though only head/tail blocks are downloaded; it is not a count of downloaded, allocated or actually inspected bytes.

Duration and bitrate come from container headers and are unverified; HDR10+ and DV signalling come from first frames only. A transport-stream head has estimated duration and unknown bitrate. A failed probe stays `failed`. Missing MP4 tail metadata or absent streams can prevent a useful score. Results predict compatibility from the available evidence; they do not validate the complete download.

## Progress lines

`compare` prints shortlist estimates and per-pair started/done/FAILED lines. During a pair it relays engine percentages, messages, elapsed minutes and a rough ETA after 5 percent. If no progress arrives it prints `still running` heartbeats. Under `--json`, progress uses stderr so stdout remains one JSON object. Progress/ETA does not guarantee a finish time.

## Engine tag and stale reports

`version` reports the content-based `engine_tag`: SHA-1 over the 33 engine import-closure files and `videosuite/facts.py`, normalising CRLF to LF. Identical code after a reinstall or on another machine gives the same tag. VideoSuite 0.5.0 keeps the previous engine tag and facts version; calibration alone does not invalidate pixel reports. An engine change makes reports with sidecars stale (`engine changed`); the next `compare` recomputes them, fast first. Legacy reports without valid sidecars are unaffected. Changed input path, size or modification time can also make a report stale; `rank` ignores stale reports.

## Schema rule

R8: additive keys retain `videosuite-<cmd>/1`; removing a key or changing its meaning requires a schema-number bump. Per-device `quality_score` continues to mean quality used in that device's ranking, now device-adjusted. Consumers should accept extra keys. `version --json` advertises schemas and capabilities, including `score_partial`, rather than requiring consumers to guess feature support from a version string.

## Opt-in tests

Normal tests use temporary files, fake builders and isolated settings/cache paths. `VIDEOSUITE_E2E=1` enables the real suite smoke test in `tests/unit/test_videosuite_e2e.py`; it creates temporary synthetic clips with available ffmpeg and runs the real engine/CLI. It never uses owner media or settings. No torrent is started. Without opt-in this test is skipped.

```powershell
$CPY = "D:\VideoComparatorPro\.venv\Scripts\python.exe"
& $CPY -m pytest tests/unit -k videosuite -q
& $CPY -m pytest -q
```

Part D can use the working-tree suite without reinstalling. Reinstall before using the Dashboard features for real; owner playback tests and later calibration remain necessary for uncertain device rules.
