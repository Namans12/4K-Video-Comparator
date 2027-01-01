# 4K Video Comparator

> Technical notes for developers, written while the app was being built. The introduction is in the [main README](../README.md).

Source VideoSuite 0.7.0 adds `compare --all-candidates --results overall --plan`
for read-only facts/estimates and `--records FILE` for immutable facts transport.
All-selected execution compares every readable pair in accurate mode; legacy
compare defaults remain unchanged. See [VIDEOSUITE.md](VIDEOSUITE.md).

`quick --records FILE --results overall --json` returns metadata estimates with
honest ties/unknowns. Device/Both preserve a chosen `--primary-player` while
`--player all` evaluates alternatives; Quick never runs pixels or invents measured
quality scores. Full uses accurate pixels for all selected readable candidates.

Decide, from the **decoded video stream alone**, which of two (or more) encodes of the same content is objectively better - one trustworthy verdict instead of trusting file names, container metadata, bitrates or other tools. The main target is 4K / 2160p, with full support for 1440p, 1080p and 720p, SDR, HDR10, HDR10+ and Dolby Vision, 8-bit and 10-bit sources. It ships as a command-line tool, a Tkinter GUI (pairwise and round-robin N-way comparison), a best-of-breed remux planner and an optional FastAPI / torrent-streaming server.

Repository: <https://github.com/Namans12/4K-Video-Comparator> (this folder: `engine/`).

## Packaged Part 1 app

The primary Windows entry is the Start Menu/desktop shortcut: private
`<I>\python\pythonw.exe` runs stable `setup\launch_app.pyw` (`<I>` defaults to
`D:\VideoComparatorPro`). It opens one local browser app. Reopen the shortcut to
return to that instance. You can close this tab. Reopen the shortcut to return. Use Quit to stop the app.
**Keep running** cancels a pending **Quit when finished**; **Stop jobs and quit**
cancels owned work and waits for cleanup. Job Object assignment failure makes
crash cleanup best effort; a surviving worker is reported instead of claiming Quit.

Part 1 ships VideoSuite 0.6.0 / `offline_payload`, private Python 3.11.9 and the
fixed RTX 3050 Ti / CUDA 12.6 profile. Required models, sealed wheels and tools
are bundled; no runtime downloads or runtime npm. Any failed required Full-engine
check refuses pixels before the worker starts. Quick/metadata remains available;
missing optional magnet support is reported separately. No silent model/CPU substitution.

Immutable code is under `<I>\app\releases\<build_id>`; `release.json` verifies it.
Atomic `current.json` / `previous.json` pointers select code and final lock-keyed
private runtimes. Quit before an upgrade. Preserve the whole owner suite/app data
and dated install backups before production refresh; uninstall preserves owner
settings, calibration, observations, uploads and reports. Real-TV validation is
owner-only. [VIDEOSUITE.md](VIDEOSUITE.md#offline-app-launch-and-rollback) gives
the build→test→artifact→installer→install sequence, rollback command, logs and
legacy CLI/Tk fallback paths. Current artifacts are QA builds pending independent
installed validation and the owner's committed release; source setup below is a
separate developer workflow which can access the network.

Build channel is explicit: release preserves the production uninstall AppId and
uses per-user temporary extraction with actual install-volume budgets. QA requires
an owned root, uses a distinct AppId and QA shortcuts, and copies an explicitly
prepared private Python instead of running the Python registration installer.
Rollback supplies a fresh `VIDEOLYZER_DATA_ROOT`; see the runnable guide example.

## Packaged Part 2 Compare app

Part 2 (VideoSuite 0.7.0) makes **Compare** the app's home screen, beside
**Calibration (TV)**, a read-only **Devices info** page and **Advanced** (the older
Analyze and Suite views). Each run compares versions of one title; the app shows:
"Add versions of one movie/title only. If you mixed titles or episodes, remove them
and start a separate run for each title." Choose **Best overall**, **Best for my
device** or **Both**, and **Quick (metadata)** or **Full (picture comparison)**:
Quick + Overall, Quick + Device, Quick + Both, Full + Overall, Full + Device and
Full + Both. Quick is a labelled metadata estimate and never a measured picture
score; Full compares every readable file pair in accurate mode, and missing coverage
never names a whole-set winner. The supported devices are fixed, in the order
sony_bravia_8_ii → vivobook_pro_16x → galaxy_tab_s9_ultra (TV, laptop, tablet), with
no device-list controls. The six-mode work/skip table, reports, rerun-after-change
and fallback rules are in [VIDEOSUITE.md](VIDEOSUITE.md#one-screen-compare-app-part-2).

## Table of contents

- [How it judges](#how-it-judges)
- [Quick start](#quick-start)
- [Requirements and prerequisites](#requirements-and-prerequisites)
- [Installation from scratch](#installation-from-scratch)
- [Moving to a new machine](#moving-to-a-new-machine)
- [OpenCV CUDA build](#opencv-cuda-build)
- [Verifying your install](#verifying-your-install)
- [Usage](#usage)
- [Troubleshooting](#troubleshooting)
- [Project structure](#project-structure)
- [Testing and CI](#testing-and-ci)
- [What changed in this release](#what-changed-in-this-release)
- [Accuracy validation (E2E)](#accuracy-validation-e2e)
- [Known limitations and roadmap](#known-limitations-and-roadmap)
- [License and credits](#license-and-credits)

---

## How it judges

1. **Decode and align.** Frames are sampled (scene-aware by default) at *aligned timestamps* in both files, decoded through the FFmpeg backend, and compared at a **common analysis resolution** chosen per pair, so a 4K file is never "sharper" than a 1080p file just because it has more pixels.
2. **Measure.** Objective metrics are computed per frame pair: sharpness and detail, noise versus film grain, banding, blocking and compression artifacts, halos, colour difference (CIEDE2000), HDR implementation quality and Dolby Vision metadata sanity, temporal integrity (motion smoothness, judder, frame blending, frame-rate conversion) measured on **bursts of consecutive frames**, VMAF (through ffmpeg `libvmaf`), and optional neural no-reference scores (NIMA / CLIP-IQA / MS-SSIM through PyTorch).
3. **Score.** Metrics are grouped into weighted *degradation axes* (information preservation, noise handling, motion integrity, texture preservation, HDR fidelity, compression damage). Each video gets a 0-100 score per axis.
4. **Decide.** A hierarchical decision engine applies hard rules first (source class, dynamic range, bit depth, Dolby Vision quality), then weighted axis scoring, then tie-break rules, and reports a **confidence** together with the decision stage and the reasons.

Guarantees that are enforced in code and covered by regression tests:

| Guarantee | Meaning | Test |
|-----------|---------|------|
| Order independent | Comparing A with B gives the mirror image of B with A (same scores, swapped) | `test_fix_halo_determinism.py`, `test_tiebreak_order.py`, `tests/e2e/test_accuracy.py` |
| Container and filename blind | `.mkv` versus `.mp4` of the same stream is not a quality difference; the only filename input is the explicit *source-class prior* (REMUX, WEB-DL, encode, CAM, ...), and a container preference can only act as a tie-break *policy* with confidence 0 | `test_bias_source_container.py`, `test_tiebreak_order.py` |
| Backend independent | CPU and CUDA code paths use identical definitions and give identical numbers (4K sharpness relative difference 1.25e-8, noise identical) | `test_gpu_accelerator_consistency.py` |
| NaN means unavailable | A metric that could not be computed is dropped from the comparison; it is never scored as a win, a perfect score or the worst score | `test_core_enhanced_robustness.py`, `test_sweep_axis_scoring.py` |
| Metadata cannot force a tie | Matching codec, resolution, HDR flavour and similar bitrate do **not** declare equivalence. Only a truly bit-identical video stream (equal size and identical packet md5 from `ffmpeg -f streamhash`) can. Perceptual hashing is only used to *warn* about different content | `test_fix_equivalence.py` |

### HDR, Dolby Vision and SDR: judged on measurements, not labels

When one file is HDR10 / HDR10+ / Dolby Vision / HLG and the other is SDR, the two pictures cannot be measured as they come: an HDR frame holds PQ (or HLG) code values and an SDR frame gamma code values, so sharpness, noise, texture and compression metrics would compare *encodings*, not pictures (an HDR file looked "flat" and lost detail axes for that reason alone). The comparator therefore does three separate things:

1. **One brightness domain.** Both pictures are mapped to what an **SDR display** shows before the pixel metrics run (BT.2408 reference white of 203 nits = SDR white, smooth highlight roll-off, BT.1886 gamma; `hdr_tonemap.py`). Same-curve pairs (SDR/SDR, HDR10/HDR10+, DV/HDR10, ...) are not touched. A Dolby Vision file is mapped with the curve of its **base layer** read from the RPU (8.1 = PQ, 8.4 = HLG); profile 5 (no standard base layer) cannot be interpreted, so no judgement is made for it.
2. **Is the HDR real?** Peak luminance is measured in absolute nits on the *raw* HDR frames (highlights above SDR white, colour volume), together with the grade's own peak from the file (the Dolby Vision RPU's L1 **MaxCLL**; the mastering display is only a ceiling). Verdict per HDR file: **genuine** (real headroom: some frame above 400 nits, a sustained peak above 250 nits, or an RPU peak above 400 nits that the frames corroborate), **limited** (real HDR with modest headroom, a dark or restrained grade) or **fake** (nothing meaningfully above SDR white: an SDR master in an HDR container; a high claim in metadata is not believed when the frames never show it).
3. **Who may decide.** A *genuine / limited* HDR file is credited for it: the filename-derived source class (WEB-DL, WEBRip, ...) is set aside and the dynamic-range rule applies, but it is **overturned if the SDR picture is clearly better** when both are measured on an SDR display (net lead of two axes or more, with decisive margins). A *fake* HDR gets no credit from its label, not even as a tie-break. The HDR/Tonemap axis is not compared across such a pair (an SDR picture has no HDR implementation to grade); HDR delivery is reported in its own **HDR ASSESSMENT** section of the text / HTML / JSON reports (`hdr_assessment`), including how the question was settled.

Known approximations: the mapping is per channel through an 8-bit table (no gamut mapping and no scene-adaptive tone curve), reference white is assumed to be 203 nits, and an SDR release is its own grade, not a mapping of the HDR one - so for an HDR-versus-SDR pair the margins carry less weight than for a same-format pair (the report says so and lowers the confidence by 5 %).

---

## Quick start

For the impatient. Everything below is explained in detail further down. All commands run from the project root in a **normal terminal (not a conda-activated one)** on Windows 10/11.

For the packaged app, use the verified offline installer and shortcut described
above and in VIDEOSUITE.md. The following steps are **legacy source development**,
can download packages/models, and must never repair a packaged runtime.

**1. Install the prerequisites** (Python 3.11 x64 with tcl/tk, an ffmpeg build with `libvmaf`; for the GPU profile also an NVIDIA driver). See [Requirements and prerequisites](#requirements-and-prerequisites).

**2. Run the one-shot installer** - it builds `.\.venv` (pip only), installs the chosen profile, forces exactly one OpenCV, and runs the verification. Pick one profile:

```bat
setup\setup_windows.bat                              :: CPU only (core)
setup\setup_windows.bat -Gpu                         :: + PyTorch CUDA 12.6 + CuPy
setup\setup_windows.bat -Gpu -Neural -Server -Dev    :: everything (the reference setup)
```

**3. Launch.**

```bat
setup\run_gui.bat
setup\run_cli.bat "D:\movies\a.mkv" "D:\movies\b.mkv" --fast
```

**4. Verify.**

```bat
.venv\Scripts\python.exe check_installation.py
.venv\Scripts\python.exe setup\verify_env.py --gpu --neural --server
```

Use only the flags that match the profile you installed in `verify_env.py` (CPU core: no flags). Re-running the installer is always safe (idempotent). Use `-DryRun` to see what it would do.

---

## Requirements and prerequisites

This table describes legacy source/developer profiles. The supported offline
app is the fixed current-PC profile above; its measured per-drive ledger replaces
the old source-installer minimums below. Packaged preflight checks explicit bundled
tool paths, not a developer machine's PATH, and missing required CUDA support
refuses Full rather than selecting another profile.

| # | Component | Needed for | Version and notes | Where to get it |
|---|-----------|------------|-------------------|-----------------|
| 1 | Windows 10/11 x64 | everything | PowerShell 5.1+ (built in). Scripts are Windows-only; the CPU core also runs on Linux (CI covers it) but is unsupported by the installer | - |
| 2 | **Python 3.11 (64-bit)** with tcl/tk | everything | The only verified version (the lock file is `cp311`). 3.10 and 3.12 are tolerated with a warning. During installation tick **tcl/tk and IDLE** (the GUI needs it). Do not use the Microsoft Store build | <https://www.python.org/downloads/release/python-3119/> or `winget install -e --id Python.Python.3.11` |
| 3 | **ffmpeg and ffprobe, full build with `libvmaf`** | VMAF, decoding, remux plans | Needs the `libvmaf` filter; for GPU decode also `cuda` in `-hwaccels`. "Essentials" builds and conda's ffmpeg **lack libvmaf**. Check: `ffmpeg -hide_banner -filters \| findstr libvmaf` and `ffmpeg -hide_banner -hwaccels` | Reference build: BtbN **gpl-shared** (libvmaf + CUDA/NVDEC) from <https://github.com/BtbN/FFmpeg-Builds/releases> (`ffmpeg-master-latest-win64-gpl-shared.zip`), extract to `C:\ffmpeg-master-latest-win64-gpl-shared`. Alternative: gyan.dev *full* build <https://www.gyan.dev/ffmpeg/builds/> or `winget install -e --id Gyan.FFmpeg`. Put its `bin` folder on `PATH` |
| 4 | NVIDIA driver | GPU / Neural profiles only | Must report CUDA 12.6 or newer in `nvidia-smi` (driver 560 or newer). The installer's `-Gpu` refuses to run without `nvidia-smi` | <https://www.nvidia.com/Download/index.aspx> |
| 5 | CUDA Toolkit 12.6 | CuPy (NVRTC / cuBLAS); building OpenCV | PyTorch does **not** need it (its wheel bundles the CUDA runtime and cuDNN). Without it CuPy-based paths fall back to PyTorch / CPU | <https://developer.nvidia.com/cuda-12-6-0-download-archive> |
| 6 | cuDNN 9 (for CUDA 12) | the OpenCV CUDA wheel / build only | PyTorch wheels bundle their own cuDNN | <https://developer.nvidia.com/cudnn-downloads> |
| 7 | MediaInfo CLI | optional | `pymediainfo` already ships its own `MediaInfo.dll`; the CLI is a convenience that `check_installation.py` looks for | <https://mediaarea.net/en/MediaInfo/Download/Windows> |
| 8 | Visual Studio 2022 Build Tools (C++ workload), CMake, Git | **only** to *build* OpenCV with CUDA | Not needed to use the prebuilt wheel | <https://visualstudio.microsoft.com/downloads/> |
| 9 | Free disk space | installer | **>= 9 GB** for the GPU profile (installer minimum; ~12 GB comfortable: torch+CUDA is ~5 GB installed, pip unpacks the 2.5 GB torch wheel into `%TEMP%` and caches it, plus model downloads). **~2 GB** for the CPU profile. Rebuilding OpenCV needs ~35-40 GB | - |
| 10 | Windows long paths | recommended | Avoids "No such file" errors on deep `site-packages` paths. Admin PowerShell: `New-ItemProperty -Path 'HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem' -Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force`, then reboot | - |

GPU memory: the reference machine is an RTX 3050 Ti Laptop with **4 GB** VRAM and it works; out-of-memory situations fall back to the CPU automatically (see [Troubleshooting](#troubleshooting)).

The installer checks all of this and prints an actionable message for anything missing. Missing ffmpeg, MediaInfo or long paths are **warnings** (pip still installs); a missing Python 3.11, a missing NVIDIA driver with `-Gpu`, a conda-forge-numpy interpreter or too little disk space **stop** the run.

The app finds ffmpeg by looking in (in this order) `C:\ffmpeg-master-latest-win64-gpl-shared\bin`, `C:\ffmpeg\bin`, `C:\Program Files\ffmpeg\bin`, `C:\Program Files (x86)\ffmpeg\bin`, then `PATH`, and scores each candidate by whether it has `libvmaf` and CUDA hwaccel - so a stripped ffmpeg earlier on `PATH` does not win over a full build installed in one of those folders.

---

## Installation from scratch

### Install profiles

| Profile | Installer flags | Files installed | Result |
|---------|-----------------|-----------------|--------|
| **Core (CPU)** | *(none)* | `requirements.txt` | CLI and GUI on the CPU: opencv-contrib, numpy, scipy, scikit-image, pillow, imagehash, pyyaml, pymediainfo, requests. No torch: neural metrics, MS-SSIM and CuPy paths are skipped gracefully. This is the profile for a machine without an NVIDIA GPU |
| **GPU** | `-Gpu` | core + `requirements-gpu.txt` | + torch / torchvision `2.11.0+cu126` / `0.26.0+cu126` (pinned) and `cupy-cuda12x` |
| **GPU + Neural** (reference setup) | `-Gpu -Neural` (or just `-Neural`, which implies `-Gpu`) | core + gpu + `requirements-neural.txt` | + `pyiqa` (NIMA and friends), `pytorch-msssim`, `openai-clip` (CLIP-IQA), `ftfy`, `regex` and ~60 transitive packages |
| **Server** (optional) | `-Server` | `requirements-server.txt` | fastapi, uvicorn, pydantic, python-multipart, requests, libtorrent (Windows, Python < 3.13) |
| **Dev** (optional) | `-Dev` | `requirements-dev.txt` | pytest, pytest-cov, httpx, pefile - and the installer runs the whole test suite at the end |

Deliberately **not** dependencies: `matplotlib` and `seaborn` (never imported) and `colormath` (replaced by scikit-image CIEDE2000).

### Single-file installer (offline Part 1)

Use the uniquely named `VideoComparator-Setup-<build_id>-<stamp>.exe` emitted by
the explicit-artifact build. It uses only the approved offline payload, with
hidden subprocesses and installer progress; it never calls online setup defaults.
Default install root is `D:\VideoComparatorPro`. See the authoritative sequence
and remaining-space rules in VIDEOSUITE.md and installer/INSTALL_INFO.txt.

| Step | What the installer does |
|------|-------------------------|
| 1 | Verify manifest, finite acquisition hashes and per-drive remaining peak; refuse an active app or calibration writer |
| 2 | Use bundled signed private Python 3.11.9, create both venvs at final lock-keyed paths with sealed offline wheels, or reuse a proven unchanged suite env without modifying it |
| 3 | Verify all required models/tools, CUDA and private cp311 libtorrent before switching |
| 4 | Atomically activate pointers and stable launchers/shortcuts; restore old pointers and bytes on failure |

Bootstrap errors are in `<I>\install-bootstrap-*.log`; runtime provision details
are in `<I>\install_log.txt`. The E: scratch extraction guard is measured expansion
+ 24 GiB QA + 3 GiB margin; C: keeps 3 GiB, D: retains its build/runtime/backup
budgets. Never delete a rollback payload, backup or owner data to fit.

No service or login startup is installed. Uninstall removes program-owned releases,
runtimes, pointers and fixed shortcuts; owner data/reports remain by default.

The approved CUDA OpenCV wheel is bundled, not rebuilt during installation.
The following historical new-PC/source notes are not the packaged installer
contract; no other-PC or CPU-only Part 1 release is supported.

**What a new PC needs, and what the installer does about it** (checked by running the installed environment with `CUDA_PATH` unset and a `PATH` of only `C:\Windows\System32`: PyTorch, the CUDA OpenCV and CuPy all worked):

| Needed | Handled by the installer? | System `PATH` / environment variable edit? |
|--------|---------------------------|---------------------------------------------|
| Python 3.11 | Yes, a private copy in `<install>\python` | No |
| All Python packages, incl. the CUDA / cuDNN runtime libraries (they ship inside the PyTorch / CuPy / OpenCV wheels) | Yes | No. **No CUDA Toolkit, no cuDNN, no `CUDA_PATH` needed** |
| NVIDIA driver 560+ (for the GPU profile) | **No: install it once yourself** | No |
| ffmpeg with libvmaf | Yes, `<install>\ffmpeg\bin`, unless a suitable one is already installed | No: the launchers add it to `PATH` for the run, and the program also looks in its own folder, so it is found even without the launcher |
| dovi_tool (Dolby Vision RPU) | Yes, `<install>\tools\bin` (same lookup) | No |
| OpenCV with CUDA | Yes, the bundled wheel on GPUs of compute capability 8.6+ | No |
| `hdr10plus_tool` | No. Only the end-to-end tests / `tools\make_hdr_format_clips.py` need it (to build HDR10+ test clips); the program itself does not | Put it on `PATH` only for those tests |
| MediaInfo command-line tool | No. Optional: the `pymediainfo` package carries its own library | No |
| CUDA Toolkit + cuDNN + Visual Studio 2022 | No. Needed only to **rebuild OpenCV** (`tools\opencv_cuda\README_OPENCV_CUDA.md`) | Only for that build |
| Neural model weights (NIMA, CLIP, ...) | Source-only legacy behavior: may download on first use; packaged Part 1 instead verifies bundled required assets before pixels | Source only |

The installer changes no system or user environment variable. Folders such as `C:\ffmpeg`, `C:\dovi_tool`, `C:\hdr10plustool`, `C:\opencv_build`, a CUDA Toolkit or an old conda environment were left behind by earlier, manual setups; an installer-built program does not depend on any of them (it simply uses them if they are already there).

**Rebuilding the current installer:** follow VIDEOSUITE.md with the already
installed exact Inno Setup 6.7.3, explicit tested Dashboard artifact and sealed
acquisitions.json. Example (replace paths/ID with the tested values):

```powershell
powershell -NoProfile -File installer\build_installer.ps1 -DashboardArtifact "D:\release-input\dashboard-BUILD.zip" -Acquisitions "D:\Video Comparizer\installer\acquisitions.json" -BuildId BUILD
```

Build refuses missing/unlisted inputs and dirty production source pairs; it never
acquires files. `-AllowDirty` is QA-only, uses the owned E: scratch output and
must not be presented as a release. Owner source commits and installed validation
precede a fresh release build.

### Scripted install (for an existing Python 3.11 / developers)

Run from the project root in a normal terminal. `setup\setup_windows.bat` is a wrapper that calls `setup\setup_windows.ps1` with the execution policy bypassed for that run only.

```bat
setup\setup_windows.bat                                  :: CPU core
setup\setup_windows.bat -Gpu                             :: + torch cu126 + cupy
setup\setup_windows.bat -Gpu -Neural -Server -Dev        :: everything (reference setup)
setup\setup_windows.bat -Gpu -Neural -OpenCVWheel C:\opencv_build\wheelhouse\opencv_cuda-4.10.0+cu126.sm86-cp311-cp311-win_amd64.whl
setup\setup_windows.bat -DryRun -Gpu -Neural             :: checks only, prints what would run
```

Without the wrapper: `powershell -ExecutionPolicy Bypass -File setup\setup_windows.ps1 -Gpu -Neural`.

| Parameter | Meaning |
|-----------|---------|
| `-EnvPath <dir>` | Where to create the virtual environment. Default `.\.venv` |
| `-CondaEnvName <name>` | Use (or create, python-only) a *named conda* env instead of a venv. Packages still come from pip |
| `-Python <python.exe>` | Python 3.11 x64 interpreter used as the venv base. Default: auto-discover (`py -3.11`, standard install folders, `PATH`, finally a clean python-only conda interpreter) |
| `-Gpu` | Install torch / torchvision (CUDA 12.6 wheels) and `cupy-cuda12x` |
| `-Neural` | Also install pyiqa, pytorch-msssim, openai-clip (implies `-Gpu`) |
| `-Server` | Also install the HTTP / torrent server dependencies |
| `-Dev` | Also install pytest and run the tests at the end |
| `-OpenCVWheel <whl>` | Use the custom CUDA OpenCV wheel instead of `opencv-contrib-python`. If the file does not exist the script stops *before* touching anything. The path is remembered for later re-runs |
| `-Recreate` | Delete and rebuild the environment from scratch |
| `-DryRun` | Run the read-only checks, print every command that would run, change nothing |

What it does, in order:

1. **Prerequisite checks** - PowerShell 5.1+, 64-bit OS, project files, long paths, Python 3.11 x64 (+ tcl/tk), `nvidia-smi` (with `-Gpu`), ffmpeg with `libvmaf` and CUDA hwaccel, MediaInfo, free disk space (>= 9 GB with `-Gpu`, 2 GB otherwise). It **refuses** an interpreter or environment that contains conda-forge numpy / MKL, and strips an active conda env from `PATH` for the run.
2. **Create the environment** (pip only) and upgrade pip, setuptools, wheel.
3. **Install core**, then the extras **in the right order**: GPU, then Neural, then Server, then Dev. The GPU file must come before the Neural file, otherwise pip resolves torch to the CPU build from PyPI.
4. **Enforce exactly one OpenCV.** `pyiqa` and `facexlib` pull in `opencv-python(-headless)` and silently overwrite `cv2`; the script removes every OpenCV distribution and reinstalls the wanted one (`opencv-contrib-python`, or your CUDA wheel) with `--no-deps --force-reinstall`. It does this on *every* run.
5. **Verify** - `setup\verify_env.py`, `pip check` (filtered), `check_installation.py`, and `pytest tests -q` when `-Dev` is given. pip downloads are retried up to 3 times.
6. **Summary** with warnings and the commands to launch the app. It also writes `setup\env.path` (machine-specific, git-ignored) so the launchers find the environment.

### Manual install (pip only, no script)

This is exactly what the script does. The order matters.

```bat
:: 0. interpreter: python.org 3.11 (or a python-only conda env)
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel

:: 1. core
.venv\Scripts\python.exe -m pip install -r requirements.txt

:: 2. GPU stack (CUDA 12.6 wheels from the PyTorch index; versions are pinned)
.venv\Scripts\python.exe -m pip install -r requirements-gpu.txt

:: 3. neural stack (pyiqa REPLACES cv2 with opencv-python-headless -> step 4 is mandatory)
.venv\Scripts\python.exe -m pip install -r requirements-neural.txt

:: 4. enforce exactly ONE OpenCV (contrib build)
.venv\Scripts\python.exe -m pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python-headless opencv-contrib-python
.venv\Scripts\python.exe -m pip install --no-deps --force-reinstall "opencv-contrib-python>=4.8.0,<5"
::    ...or the CUDA build instead:
::    .venv\Scripts\python.exe -m pip install --no-deps --force-reinstall C:\opencv_build\wheelhouse\opencv_cuda-4.10.0+cu126.sm86-cp311-cp311-win_amd64.whl

:: 5. optional
.venv\Scripts\python.exe -m pip install -r requirements-server.txt
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt

:: 6. verify
.venv\Scripts\python.exe setup\verify_env.py --gpu --neural --server
.venv\Scripts\python.exe check_installation.py
.venv\Scripts\python.exe -m pytest tests -q
```

A venv needs no activation: call `.venv\Scripts\python.exe` directly. `pip install -e .` also works (`pyproject.toml` lists every top-level module plus the `server` and `rl` packages) but is not required; the app runs from the checkout. The pip extras (`.[gpu]`, `.[neural]`, `.[server]`, `.[dev]`) mirror the requirement files, but extras cannot carry the CUDA index URL, so use the `requirements-*.txt` files for GPU on Windows.

### Exact reproduction (lock file)

`requirements-lock-py311-win.txt` is the exact `pip freeze` (123 pins) of the verified GPU + Neural + Server + Dev environment (Windows, CPython 3.11, CUDA 12.6 wheels). It must be installed with `--no-deps`, otherwise pip adds `opencv-python(-headless)` next to the locked contrib build:

```bat
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip wheel "setuptools>=61,<82"
.venv\Scripts\python.exe -m pip install --no-deps -r requirements-lock-py311-win.txt
.venv\Scripts\python.exe setup\verify_env.py --gpu --neural --server
```

Installing it into an empty venv reproduces the identical `pip freeze`. Use the ranged `requirements*.txt` files (or the installer) for normal installs and the lock for "identical to the reference machine". For the CUDA OpenCV: install the lock, then `pip uninstall -y opencv-contrib-python` and `pip install --no-deps <opencv_cuda wheel>`.

### The one-OpenCV rule

`opencv-python`, `opencv-python-headless`, `opencv-contrib-python`, `opencv-contrib-python-headless` and the custom CUDA wheel all install the same top-level `cv2/` folder. Installing a second one silently overwrites files of the first; uninstalling one deletes files the other still needs, leaving a half-broken `cv2`.

* Check with `.venv\Scripts\python.exe -m pip list | findstr /i opencv` - there must be **exactly one** line.
* The app needs the **contrib** modules: BRISQUE and SSIM live in `cv2.quality`. Plain `opencv-python(-headless)` breaks them.
* Always reinstall OpenCV **last** and always with `--no-deps`.
* Never `conda install opencv` into the same environment.
* `pip check` will always complain that `pyiqa` wants `opencv-python-headless` and `facexlib` wants `opencv-python`. This is expected and harmless; the installer filters exactly those lines.

### Why pip-only

On Windows, `import numpy; import torch` (or `cv2` / `scipy` before `torch`) can fail with `OSError: [WinError 127] ... torch\lib\shm.dll`. conda-forge's numpy is built on **MKL** and drops `libiomp5md.dll` (and conda's cuDNN 9 DLLs) into `<env>\Library\bin`; the pip `torch` wheel ships its *own* `libiomp5md.dll` and cuDNN in `torch\lib`. Windows keeps one `libiomp5md.dll` per process: whichever copy loads first wins, and torch only works if its own copy loads first. On the old reference environment this silently disabled **every** torch feature (NIMA / PyIQA, CLIP-IQA, MS-SSIM, the torch GPU path).

The fix is twofold: the environment is a plain `python -m venv` where *every* package is a pip wheel (the pip numpy wheel bundles OpenBLAS, so no second `libiomp5md.dll` exists and import order stops mattering), and `runtime_bootstrap.py` is imported first by every entry point, preloading torch before numpy / cv2 / scipy and registering CUDA / cuDNN DLL folders. Conda may supply the Python *interpreter* only: `conda create -n vc python=3.11` (nothing else), then pip-install everything and run through `setup\run_gui.bat`. More detail in [ENVIRONMENT_SETUP.md](ENVIRONMENT_SETUP.md).

---

## Moving to a new machine

Historical source migration guidance follows. It is not authorization to use the
fixed current-PC Part 1 installer on another machine, change its approved pins,
download more assets or mutate its private runtimes.

### On the old PC, before wiping it

| What | Where | Size | Needed? |
|------|-------|------|---------|
| The repository | this folder. **Commit and push everything** (`git status` must show no modified or untracked files you care about - the new `setup\`, `requirements-*.txt`, `runtime_bootstrap.py`, `tools\`, and the tests are new files), then `git push origin Updated-main`. If unsure, copy the whole folder instead | small | **Yes** |
| The OpenCV CUDA wheel | `C:\opencv_build\wheelhouse\opencv_cuda-4.10.0+cu126.sm86-cp311-cp311-win_amd64.whl` | 100 MB | Only if the new PC has an NVIDIA GPU of compute capability 8.6 or newer **and** you want `cv2.cuda` (see [OpenCV CUDA build](#opencv-cuda-build) - optional). **It cannot be recreated without a 1-2 hour build, so copy it anyway** |
| PyTorch / pyiqa model caches | `%USERPROFILE%\.cache\torch` (or `%TORCH_HOME%`; pyiqa weights live in `hub\pyiqa`) | ~210 MB | Optional - saves the first-run downloads |
| CLIP model cache | `%USERPROFILE%\.cache\clip` (or `%CLIP_CACHE_DIR%`) | ~340 MB | Optional |
| Your reports | wherever you wrote `comparison_report.*` (default: the folder you ran the CLI from; the GUI and server use `reports\`) | small | Optional |
| The ffmpeg build | `C:\ffmpeg-master-latest-win64-gpl-shared` | ~200-500 MB | Optional - or download it again |
| `config\reference_tuning.json` | inside the repo | tiny | Comes with the repo |

### On the new PC

**Shortcut: copy `VideoComparator-Setup.exe` to the new PC and run it** (see [Single-file installer](#single-file-installer-easiest-one-exe-installs-everything)); it replaces steps 1-5 below and already bundles the OpenCV CUDA wheel. Keep a copy of that `.exe` (it is a build output, not in git). The manual steps follow.

1. Install the prerequisites from [Requirements and prerequisites](#requirements-and-prerequisites): Python 3.11 x64 (with tcl/tk), the ffmpeg build with libvmaf, the NVIDIA driver (GPU only), MediaInfo (optional). Reboot or open a **new** terminal so `PATH` changes are visible.
2. Check the ffmpeg build:
   ```bat
   ffmpeg -hide_banner -filters | findstr libvmaf
   ffmpeg -hide_banner -hwaccels
   ```
   The first must print a `libvmaf` line; the second should list `cuda` on an NVIDIA machine.
3. Get the code: `git clone https://github.com/Namans12/4K-Video-Comparator.git`, then `cd 4K-Video-Comparator/engine`.
4. Optional: copy the model caches into `%USERPROFILE%\.cache\torch` and `%USERPROFILE%\.cache\clip`.
5. Run the installer:
   * NVIDIA GPU (any, 4 GB VRAM is enough): `setup\setup_windows.bat -Gpu -Neural -Server -Dev`
   * with the CUDA OpenCV wheel (GPU of compute capability >= 8.6): add `-OpenCVWheel <path-to-the-wheel>`
   * no NVIDIA GPU: `setup\setup_windows.bat -Dev` (CPU core; the neural metrics need the GPU profile)
6. Verify (see [Verifying your install](#verifying-your-install)), then launch with `setup\run_gui.bat`.
7. First run only: neural models download on first use (see [Troubleshooting](#troubleshooting)).

A different NVIDIA GPU works with the standard installer as long as the driver supports CUDA 12.6 (driver 560+); the pinned torch wheels are `cu126` builds (verified only on the RTX 3050 Ti, compute capability 8.6). Only the optional OpenCV CUDA wheel is GPU-generation specific.

> **Caution - RTX 50-series (Blackwell, compute capability 12.0) [unverified].** PyTorch `cu126` wheels do not contain kernels for Blackwell GPUs; torch will report `no kernel image is available for execution on the device`. Such a machine needs the CUDA 12.8 builds of torch / torchvision (index `https://download.pytorch.org/whl/cu128`): change the `--extra-index-url` line and the two `+cu126` pins in `requirements-gpu.txt` to matching `cu128` versions, then re-run the installer. Until you do, use the CPU profile (or accept that neural metrics fall back to the CPU).

### The CUDA wheel: copy it back, or rebuild?

**Short answer: copy the wheel off the old PC and bring it back; do not rebuild.** A rebuild takes 1-2 hours and about 35 GB, and the result is the same file you already have. **And you do not need it to run the app at all**: the standard install uses `opencv-contrib-python` (CPU) and gives identical results (CPU and CUDA code paths are proven to agree to 1e-8; see [Guarantees](#how-it-judges)). The wheel is an optional extra whose speed benefit is marginal ([OpenCV CUDA build](#opencv-cuda-build)).

| Your situation on the new PC | Do this |
|---|---|
| NVIDIA GPU with compute capability **8.6 or newer** (RTX 3050 and up, RTX 40-series, RTX 50-series), Python **3.11**, driver reporting CUDA 12.6+ | **Copy the wheel back** (steps below). About 5 minutes. No rebuild. |
| NVIDIA GPU **older than 8.6** (GTX 10/16-series, **RTX 20-series**, V100, A100), a Python version other than 3.11, or you want NVDEC video decode (`cv2.cudacodec`) | The wheel will not work for you. **Rebuild** with `tools\opencv_cuda\build_opencv_cuda.ps1` (below). |
| No NVIDIA GPU, or you just want it to work | **Skip the wheel entirely.** Use the normal install. Nothing is lost except a small speed-up. |

Not sure about your GPU? `nvidia-smi --query-gpu=name,compute_cap --format=csv` prints its compute capability.

**Recommendation:** copy the wheel anyway (100 MB, one minute). It is insurance: it cannot be recreated without the long build. But install the app *without* it first, check that everything works, and only then switch to it if you want to.

#### Step 1 - Copy it off the old PC (before wiping)

1. File: `C:\opencv_build\wheelhouse\opencv_cuda-4.10.0+cu126.sm86-cp311-cp311-win_amd64.whl` (100,405,260 bytes).
2. **Keep the exact file name.** pip reads the Python and platform tags from it.
3. **Do not commit it to git.** It is 95.8 MiB, just under GitHub's 100 MiB hard limit, and a file this size bloats the repository history permanently. `*.whl` is in `.gitignore` so it cannot be added by accident. Copy it instead to a USB drive or a cloud drive, or upload it as a GitHub release asset (limit 2 GB per file):
   ```bat
   gh release create cuda-wheel-4.10.0 "C:\opencv_build\wheelhouse\opencv_cuda-4.10.0+cu126.sm86-cp311-cp311-win_amd64.whl" --title "OpenCV 4.10.0 CUDA 12.6 wheel (sm_86, Python 3.11)" --notes "Prebuilt wheel for the 4K Video Comparator."
   ```
   and on the new PC: `gh release download cuda-wheel-4.10.0`.
4. Record its checksum, so you can tell the copy is intact:
   ```bat
   certutil -hashfile "C:\opencv_build\wheelhouse\opencv_cuda-4.10.0+cu126.sm86-cp311-cp311-win_amd64.whl" SHA256
   ```
   Expected: `5d8aad700b181bf43aae05747b1657a9775a151f53e39e2558ed429997efca68`.

#### Step 2 - Use it on the new PC

1. **Install the app normally first** ([Installation from scratch](#installation-from-scratch)) and run `python check_installation.py`. On a CPU-OpenCV install it warns that OpenCV is CPU-only (CUDA device count 0); that is expected until the wheel is in.
2. Check the copy: run the same `certutil -hashfile ... SHA256` command on the new PC; the hash must match the one above.
3. Make sure the machine has what the wheel needs on top of the normal install: NVIDIA driver 560+ (`nvidia-smi` shows CUDA 12.6 or newer), the **CUDA Toolkit 12.x** (any 12.x; 13.x does not work), **cuDNN 9 for CUDA 12**, and the Visual C++ 2015-2022 x64 redistributable. Without the toolkit, `pip install nvidia-cublas-cu12 nvidia-cufft-cu12 nvidia-npp-cu12 nvidia-cudnn-cu12` also works. Details: [OpenCV CUDA build](#opencv-cuda-build).
4. Install the wheel by re-running the installer with the same profile flags plus `-OpenCVWheel` (it is idempotent: it swaps the CPU OpenCV for the wheel and re-checks that exactly one OpenCV remains):
   ```bat
   setup\setup_windows.bat -Gpu -Neural -Server -Dev -OpenCVWheel "D:\path\to\opencv_cuda-4.10.0+cu126.sm86-cp311-cp311-win_amd64.whl"
   ```
   The installer remembers the wheel path inside the environment, so later re-runs keep the CUDA build instead of overwriting it.
5. Verify it:
   ```bat
   .venv\Scripts\python.exe tools\opencv_cuda\verify_opencv_cuda.py
   ```
   You want `RESULT: OK` and one CUDA device. Two NVDEC warnings are expected (the video-decode module is not compiled in; the app uses CPU/ffmpeg decode).
6. **To go back to the normal CPU OpenCV** at any time: `.venv\Scripts\python.exe -m pip uninstall -y opencv-cuda`, then re-run the installer without `-OpenCVWheel`.

> **Never `pip install opencv-python`, `opencv-python-headless` or `opencv-contrib-python` into an environment that has the CUDA wheel.** All of them install the same `cv2` package and silently overwrite it; so does `pip install pyiqa`. If the CUDA build disappears after a pip command, re-run step 4.

#### Rebuilding instead (only if the table above says so)

Needs Visual Studio 2022 Build Tools (C++ workload), CMake 3.26+, the CUDA Toolkit 12.x, cuDNN 9, git and about 40 GB free. The script checks all of that and detects your GPU's architecture itself:

```powershell
# 1. dry run: checks prerequisites and prints the plan, builds nothing
powershell -ExecutionPolicy Bypass -File tools\opencv_cuda\build_opencv_cuda.ps1 -PythonExe C:\path\to\python.exe -DryRun
# 2. the real build (1-2 hours), then it packages a wheel for you
powershell -ExecutionPolicy Bypass -File tools\opencv_cuda\build_opencv_cuda.ps1 -PythonExe C:\path\to\python.exe
```

Then install the resulting wheel with step 2.4 above. For NVDEC support you must also install the NVIDIA Video Codec SDK first; see `tools\opencv_cuda\README_OPENCV_CUDA.md` (Path B).

---

## OpenCV CUDA build

*(The runtime warning "An NVIDIA GPU was detected ... but OpenCV is CPU-only" points here.)*

**What it is.** The default install uses the standard `opencv-contrib-python` wheel, which is CPU-only. The repository also supports a custom build of OpenCV 4.10.0 + contrib with CUDA 12.6 and cuDNN (arch `sm_86`) that exposes `cv2.cuda`. The earlier version of this README said it "requires manually built CUDA for best performance"; that is no longer true.

### Is it worth it? The honest answer: marginal

Measured on the reference machine (Ryzen 9 5900HX, RTX 3050 Ti Laptop 4 GB), median ms per frame, GPU times *include* upload and download, using exactly what `gpu_accelerator.py` does:

| Resolution | Operation | CPU ms | GPU ms | GPU speedup |
|------------|-----------|--------|--------|-------------|
| 4K | sharpness (app per-frame path) | 79.0 | 69.2 | 1.14x |
| 4K | noise | 10.3 | 21.7 | 0.48x |
| 4K | Gaussian 5x5 | 6.0 | 21.3 | 0.28x |
| 1440p | sharpness | 41.1 | 35.1 | 1.17x |
| 1440p | noise | 5.0 | 10.0 | 0.50x |
| 1080p | sharpness | 17.6 | 30.7 | 0.57x |
| 720p | sharpness | 15.8 | 16.8 | 0.94x |
| 720p | noise | 1.1 | 8.3 | 0.14x |

* The app's CUDA path is roughly **break-even for sharpness at 1440p and 4K (about 1.1x) and slower everywhere else (0.1-0.9x)**. The per-frame filters are tiny and memory-bound; the cost is PCIe transfer, per-call allocation and NumPy post-processing, not arithmetic.
* The heavy work does not use OpenCV at all: decoding goes through ffmpeg (`-hwaccel cuda`), VMAF through ffmpeg `libvmaf`, and the neural metrics through PyTorch on CUDA. None of these need a custom OpenCV.
* NVDEC (`cv2.cudacodec`) is **not compiled into the existing wheel** (no NVIDIA Video Codec SDK at build time), so the app decodes on the CPU / ffmpeg either way.
* Results do not depend on it: the CPU and CUDA code paths use the same definitions and agree to numerical precision (verified on real CUDA hardware).
* Costs: a 100 MB wheel that only works with a matching driver / CUDA 12 runtime / cuDNN 9, the pip "clobbering" trap (see [Troubleshooting](#troubleshooting)), and a 1-2 hour, ~35 GB rebuild when anything changes.

**Verdict: not worth building for speed.** Install the wheel only if you already have it and the new GPU matches the matrix below, or if you want `cv2.cuda` available for your own experiments. Otherwise live with the harmless startup warning - the app falls back to the CPU automatically. (Benchmark numbers were taken before the CPU / CUDA parity fix; the full table and a GPU-resident-rewrite analysis are in [tools/opencv_cuda/README_OPENCV_CUDA.md](tools/opencv_cuda/README_OPENCV_CUDA.md).)

### Compatibility matrix of the existing wheel

| Item | Works | Does not work |
|------|-------|---------------|
| Python | CPython 3.11, x64 | 3.10, 3.12, 3.13 (wheel is `cp311`; rebuild) |
| OS | Windows 10/11 x64 | Linux, macOS, 32-bit |
| GPU compute capability | **>= 8.6**: RTX 3050-3090, RTX 4000 (8.9), RTX 5000 (12.0), RTX A-series (8.6), H100 (9.0). Native code on 8.6; newer GPUs JIT-compile the embedded `compute_86` PTX (one-time delay, cached) | **< 8.6**: GTX 10xx / 16xx, RTX 20xx (7.5), V100, **A100 (8.0)** - rebuild with `-CudaArch` |
| Driver | reports CUDA >= 12.6 (560+) | older drivers |
| CUDA runtime DLLs | any CUDA 12.x | CUDA 11.x, CUDA 13.x |
| cuDNN | 9.x built for CUDA 12 | 8.x, cuDNN-for-CUDA-13 |
| NumPy | >= 1.26 | < 1.26 |
| VC++ | Microsoft Visual C++ 2015-2022 x64 redistributable | - |
| NVDEC reader | - | not compiled in |

Only the RTX 3050 Ti (8.6) has been tested.

### Install the wheel

```bat
setup\setup_windows.bat -Gpu -Neural -OpenCVWheel C:\opencv_build\wheelhouse\opencv_cuda-4.10.0+cu126.sm86-cp311-cp311-win_amd64.whl
```

The installer removes every other OpenCV, installs the wheel with `--no-deps`, remembers its path in `<env>\video_comparator_opencv_wheel.txt` and reuses it on later runs. Re-running the installer *without* `-OpenCVWheel` keeps an installed CUDA build and only removes stray standard OpenCV wheels. By hand, always last:

```bat
.venv\Scripts\python.exe -m pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless
.venv\Scripts\python.exe -m pip install --force-reinstall --no-deps "C:\opencv_build\wheelhouse\opencv_cuda-4.10.0+cu126.sm86-cp311-cp311-win_amd64.whl"
```

The wheel is relocatable: its loader adds `%CUDA_PATH%\bin`, the cuDNN `bin\12.*` folder, `site-packages\nvidia\*\bin` and `%OPENCV_CUDA_DLL_DIRS%` to the DLL search path. No CUDA Toolkit? `pip install nvidia-cublas-cu12 nvidia-cufft-cu12 nvidia-npp-cu12 nvidia-cudnn-cu12` also works.

### Rebuild it (only for a GPU older than 8.6, another Python version, or NVDEC)

Prerequisites: Visual Studio 2022 "Desktop development with C++", CMake >= 3.26, Git, CUDA Toolkit 12.6 (12.x; **not** 13.x), cuDNN 9 (optional for this app), a python.org Python with `pip install numpy` (not a conda env), ~40 GB free disk, 1-2 hours. Always run the dry run first - it checks everything and changes nothing:

```powershell
.\tools\opencv_cuda\build_opencv_cuda.ps1 -PythonExe C:\Python311\python.exe -DryRun   # check only
.\tools\opencv_cuda\build_opencv_cuda.ps1 -PythonExe C:\Python311\python.exe           # real build; GPU arch auto-detected via nvidia-smi
.\tools\opencv_cuda\build_opencv_cuda.ps1 -PythonExe C:\Python311\python.exe -CudaArch "7.5;8.6" -VideoCodecSdk C:\NVIDIA\Video_Codec_SDK_12.2.72   # several GPU generations + NVDEC (elevated shell)
```

Parameters: `-OpenCVVersion` (4.10.0), `-WorkDir` (`C:\opencv_build`), `-PythonExe` (required), `-CudaArch`, `-Jobs`, `-CudaPath`, `-CudnnRoot`, `-VideoCodecSdk`, `-RequireCudnn`, `-RequireNvdec`, `-CleanBuild`, `-SkipWheel`, `-MinFreeGB`, `-AllowUnsupportedCompiler`, `-ExtraCMakeArgs`, `-Force`. The wheel lands in `<WorkDir>\wheelhouse\opencv_cuda-<ver>+cu<CUDA>.sm<arch>-cp3XX-cp3XX-win_amd64.whl`; the log is `<WorkDir>\build_opencv_cuda.log`. `tools\opencv_cuda\package_wheel.py` is the helper that turns a finished build tree into the wheel.

**NVDEC / Video Codec SDK.** `cv2.cudacodec` (NVDEC decode, NVENC encode) is compiled only if you unpack the [NVIDIA Video Codec SDK](https://developer.nvidia.com/video-codec-sdk) and pass `-VideoCodecSdk`. The app does not need it: it never relies on `cudacodec` and decodes through ffmpeg.

### Verify it

```bat
.venv\Scripts\python.exe tools\opencv_cuda\verify_opencv_cuda.py
.venv\Scripts\python.exe tools\opencv_cuda\verify_opencv_cuda.py --bench
```

It fails loudly if a pip `opencv-python*` package clobbered the build, imports `cv2`, checks the CUDA device count, compares GPU against CPU results on a 4K frame, and tests NVDEC (a warning only, unless `--require-nvdec`). Other options: `--skip-nvdec`, `--allow-pip-opencv`, `--json FILE`. `--bench` adds the CPU-versus-GPU table; run it on an idle machine. Exit code 0 = passed, 1 = failed, 2 = `cv2` could not be imported. Set `OPENCV_CUDA_DEBUG=1` to see which DLL folders the loader used.

---

## Verifying your install

### `check_installation.py`

```bat
.venv\Scripts\python.exe check_installation.py
.venv\Scripts\python.exe check_installation.py --json
```

Prints the core packages (OpenCV, NumPy, pymediainfo, scikit-image, SciPy, Pillow), the external tools (`ffmpeg`, `ffprobe`, `mediainfo`) and a full **runtime report**: Python, PyTorch (version, CUDA available, GPU name and VRAM), NumPy, OpenCV (version, file, CUDA device count, `cv2.cuda`, NVDEC, OpenCL, installed OpenCV distributions), CuPy, the optional modules (pyiqa, clip, open_clip, pytorch_msssim, imagehash, pymediainfo, skimage, scipy, PIL), the GPU, and a **Warnings** section. `--json` prints the same report as JSON. The exit code is 0 when the core packages import, 1 otherwise. Warning marks in the table are informational (for example "CUDA devices (cv2) 0" on the standard CPU OpenCV build).

### `setup\verify_env.py`

```bat
.venv\Scripts\python.exe setup\verify_env.py --gpu --neural --server
```

Checks Python and tkinter, the core imports plus CIEDE2000, that **exactly one OpenCV distribution** is installed and that it has `cv2.quality`, **both import orders with torch** (`numpy -> cv2 -> scipy -> torch` and `torch -> ...`, each in a fresh subprocess), `torch.cuda.is_available()`, a CuPy kernel, pyiqa / pytorch-msssim / clip, and the server packages. Exit code 0 = everything requested passed. The flags `--gpu`, `--neural` (implies `--gpu`) and `--server` select which optional stacks to check.

### Test suite

```bat
.venv\Scripts\python.exe -m pytest tests -q
```

646 tests pass on the reference machine (plus 82 opt-in end-to-end tests and one CUDA-OpenCV-only test, which skip by default). Tests that need torch, CUDA, ffmpeg with libvmaf, Tk, the server packages or the opt-in E2E suite **skip** instead of failing, so the suite is green on every profile (core-only environment: 389 passed, 46 skipped).

### Opt-in end-to-end accuracy suite

Slow (it encodes synthetic clips with ffmpeg and runs the real CLI); requires ffmpeg with `libx265`. Disabled unless `VC_RUN_E2E=1`.

```bat
set VC_RUN_E2E=1
.venv\Scripts\python.exe -m pytest tests\e2e -q -rA
```

PowerShell: `$env:VC_RUN_E2E = "1"` first. Tuning variables: `VC_E2E_CLIP_DIR`, `VC_E2E_RESOLUTIONS` (default `720,1080,1440,2160`), `VC_E2E_DURATION`, `VC_E2E_DURATION_2160`, `VC_E2E_VARIANTS`, `VC_E2E_FULL=1`, `VC_E2E_CLI_TIMEOUT`, `VC_E2E_JOBS`, `VC_E2E_WORK_DIR`, `VC_E2E_REUSE=1`, `VC_E2E_FFMPEG`. The clips are produced by `tools\make_test_clips.py` (reference, mild, heavy, soft, banded, frame-drop, low-resolution and HDR10 variants with a known quality ordering).

Two further opt-in suites cover HDR formats with **genuine** streams, built with `dovi_tool` and `hdr10plus_tool` by `tools\make_hdr_format_clips.py` (both tools must be on `PATH`):

```bat
set VC_RUN_E2E=1
.venv\Scripts\python.exe -m pytest tests\e2e	est_hdr_formats.py -q -rA   :: DV 8.1 / HDR10+ / HDR10: same-format quality, cross-format, damaged metadata (~30 min)
.venv\Scripts\python.exe -m pytest tests\e2e	est_dv_profiles.py -q -rA   :: DV profiles 5 / 8.1 / 8.4 (+ signalled 7): classification, rewards, stripped RPU, report (~8 min)
```

`VC_HDRFMT_DV84=1` and `VC_HDRFMT_2160=1` add the HLG / DV 8.4 pair and a 2160p DV pair to the first suite.

### What the startup warnings mean

The CLI and GUI print degraded-but-working conditions once at startup (they come from `runtime_bootstrap.py`):

| Warning | Meaning | Action |
|---------|---------|--------|
| "PyTorch is installed but failed to load (...)" | Neural IQA, MS-SSIM and the torch GPU path are disabled, usually the DLL clash | [Troubleshooting](#troubleshooting) -> `shm.dll` row; rebuild as a pip-only env |
| "An NVIDIA GPU was detected (...) but OpenCV is CPU-only" | Standard OpenCV in use; frame operations run on the CPU | Harmless; see [OpenCV CUDA build](#opencv-cuda-build) |
| "Multiple OpenCV distributions are installed (...)" | Several packages overwrite each other's `cv2` files | Re-run the installer, or the manual step 4 |
| "pip package X is installed, but cv2 is loaded from (a non-pip build)" | A pip OpenCV is shadowed by another `cv2` on `sys.path` | Uninstall the pip OpenCV or fix `PYTHONPATH` |
| "runtime_bootstrap was imported after numpy, ..." | Some entry point imported numpy / cv2 before the bootstrap | Only relevant when you write your own scripts: import `runtime_bootstrap` first |
| "ffmpeg found, but libvmaf filter not detected" (preflight) | VMAF unavailable | Install a full ffmpeg build |
| "GPU enabled, but CUDA hwaccel not detected. CPU fallback will be used." (preflight) | ffmpeg without CUDA / NVDEC | Not fatal; use the BtbN gpl-shared build for GPU decode |

---

## Usage

### Command line

VideoSuite commands are documented in [VIDEOSUITE.md](VIDEOSUITE.md). Use `score --verbose` to list every info-level `hdr_uncertain` note in text output.

```bat
setup\run_cli.bat VIDEO1 VIDEO2 [options]
:: or, with the environment's interpreter directly:
.venv\Scripts\python.exe video_comparator.py VIDEO1 VIDEO2 [options]
```

`run_cli.bat` runs from your **current directory**, so relative paths and the default `comparison_report.*` outputs resolve there.

| Option | Meaning |
|--------|---------|
| `video1`, `video2` | Paths of the two files to compare (required) |
| `--output-json OUTPUT_JSON` | JSON report path (default `comparison_report.json`) |
| `--output-text OUTPUT_TEXT` | Text report path (default `comparison_report.txt`) |
| `--output-html OUTPUT_HTML` | HTML report path (default: next to `--output-json`, same name with `.html`) |
| `--fast` | Reduced sampling (15 frame pairs; the default is 30) |
| `--accurate` | Increased sampling (60 frame pairs) |
| `--no-cache` | Disable the frame cache |
| `--verbose` | Verbose output (already the default) |
| `--quiet` | Minimal output |
| `--no-smart-sampling` | Uniform sampling instead of scene-aware sampling |
| `--no-alignment` | Disable video alignment detection |
| `--skip-intro SKIP_INTRO` | Seconds to skip at the start (default 120) |
| `--skip-credits SKIP_CREDITS` | Seconds to skip at the end (default 120) |
| `--no-remux-plan` | Skip the audio comparison and the best-of-breed remux plan (it decodes audio to measure it, adding ~1-2 min) |
| `--audio-languages AUDIO_LANGUAGES` | Comma-separated languages for the remux plan, best first (default `eng`) |

Examples:

```bat
:: two videos, default settings
python video_comparator.py "D:\movies\a.mkv" "D:\movies\b.mkv"

:: quick look / thorough run
python video_comparator.py a.mkv b.mkv --fast
python video_comparator.py a.mkv b.mkv --accurate

:: do not skip the first and last two minutes (short clips, trailers)
python video_comparator.py a.mkv b.mkv --skip-intro 0 --skip-credits 0

:: reports into a chosen folder (the HTML report follows --output-json)
python video_comparator.py a.mkv b.mkv --output-json C:\reports\run1.json --output-text C:\reports\run1.txt

:: explicit HTML path
python video_comparator.py a.mkv b.mkv --output-html C:\reports\run1_view.html

:: remux plan: prefer Japanese audio, then English
python video_comparator.py a.mkv b.mkv --audio-languages jpn,eng

:: no remux plan, quiet
python video_comparator.py a.mkv b.mkv --no-remux-plan --quiet
```

Exit codes: 0 success, 1 error (invalid or corrupt video, codec not supported, MediaInfo missing, disk full, unexpected error), 130 interrupted with Ctrl+C. Paths with spaces, `&`, `%`, apostrophes and non-ASCII characters are supported; quote them as you normally would for your shell.

Skipping the intro and credits is honoured for every clip length. **Clips shorter than about 4 minutes** (shorter than the two skip margins plus a sliver) fall back to the central 80 % of the clip instead.

### The remux plan

Unless `--no-remux-plan` is given, after the verdict the tool measures the audio of both files (EBU R128 loudness, true peak, spectral cutoff, clipping, upmix detection) and proposes the **best-of-breed remux**: the winning video stream plus the best audio track per language, as `ffmpeg -c copy` and `mkvmerge` commands. The plan is only marked SAFE when duration, frame rate and frame count agree between the sources; otherwise it explains why it refuses. Commands are generated as argument lists and quoted correctly for both PowerShell and cmd (tested with `Tom & Jerry ^ 100% (2024)!\vidéo 'final'.mkv`). Missing frame counts are measured (this can take minutes on a 4K MKV); a start-time offset becomes `-itsoffset` or the plan is refused. The plan appears in the JSON (`remux_plan`), the text report and the GUI results.

### GUI

```bat
setup\run_gui.bat
```

(or `.venv\Scripts\python.exe video_comparator_gui.py`). `run_gui.bat` resolves the environment from `%VC_ENV%`, then `setup\env.path`, then `.venv`.

* **Pairwise comparison** - pick two files, choose the analysis options (GPU acceleration, Precision mode, Generate HTML report, frame-sample slider 15-60), press Compare. Progress and the results panel (including the remux plan) update live; the dark/light theme can be toggled.
* **Stop** - a real cancellation: it propagates through the pipeline to the running worker and aborts a pair in progress.
* **N-Way (round-robin)** - add three or more encodes; every pair is compared with exactly the same parameters as a pairwise run (one shared configuration builder), and a ranking is produced. Pair results are cached under a key made from the files' signatures and the configuration, so re-encoding a file invalidates its cached verdicts.
* **VMAF** dialog - compare several encodes against a reference with VMAF (requires ffmpeg with `libvmaf`; otherwise the dialog shows "VMAF Not Available").
* **Magnet** dialog - compare two torrents through the optional server (API URL, API key, two magnet links).

The GUI shows the startup runtime warnings in its log. The **Analysis mode** cards at the top of the Options panel (Ultra Fast, Fast, Balanced, Accurate, Same Source) select a preset; choosing one moves the *Frame Samples* slider to the preset's own value (Accurate = 60, Same Source = 40, the others 30) and you can still adjust the slider and the checkboxes afterwards (a checkbox you change by hand beats the preset).

### Reports and how to read the verdict

Each run writes three reports with the same content: JSON (machine readable, strictly valid - unavailable values are `null`, never `NaN`), a plain-text report and a self-contained HTML report.

Key fields of the `comparison` object in the JSON:

| Field | Meaning |
|-------|---------|
| `winner` | `video1`, `video2` or `tie` |
| `confidence`, `confidence_score` | Label (low / medium / high) and 0-100 number. This is the **analytical** confidence in a *quality* difference. A tie-break preference carries confidence 0 |
| `classification` | `hard_win`, `soft_preference`, `equivalence` or `tie`. **`soft_preference` means a policy preference, not a measured quality win** - for example a tie-break rule recommending a file for compatibility |
| `decision_stage` | `hard_rules`, `weighted_scoring`, `tie_break` or `equivalence` - where in the hierarchy the decision was made |
| `hard_rule_applied`, `decision_reasons`, `decision_confidence_reason` | Which rule fired and why (for example "DYNAMIC_RANGE: DOLBY_VISION > SDR") |
| `is_equivalent`, `equivalence_reason` | True only for bit-identical video streams |
| `video1_score`, `video2_score`, `axis_results`, `category_winners`, `category_scores` | The numbers behind the verdict |
| `strengths_v1`, `strengths_v2`, `tradeoffs`, `hdr_warnings` | Human-readable findings; trade-offs are the places where the loser is better |
| `sample_adequacy`, `alignment_confidence`, `confidence_notes` | How trustworthy the sample was (for example capped when too few dark frames were sampled, or the two files could not be aligned well) |
| `denoise_finding` | Whether one encode looks denoised / grain-stripped; cleanliness-metric wins explained by that are flagged as suspect |
| `dv_report` | Present when either file claims Dolby Vision. Per file: `status` (`ok` = genuine, `rpu_missing` = claims DV but has no RPU, `unknown` = could not be checked, `no_dv` / `not_dv`), the full profile label (`8.1`, `8.4`, `5`, `7 FEL`), level, base layer (HDR10 / HLG / SDR / none), RPU frame count, scene count, dynamic or static metadata, mastering display, DV quality score, and `effective_hdr_format` (what the file is judged as). Also the DV-versus-DV `comparison` and `warnings` |
| `dv_comparison` | The DV-versus-DV comparison (verdict, both quality scores, `base_layer_mismatch`) when both files are genuine Dolby Vision |

The text report has a **DOLBY VISION** section and the HTML report a **Dolby Vision** section with the same facts (profile, base layer, RPU status, warnings).

Reading it: first look at `classification` and `decision_stage`. A `hard_win` from `weighted_scoring` with high confidence is a measured quality difference. A `soft_preference` from `tie_break` means the files are measured as equal and a policy rule only expresses a preference. Treat low `sample_adequacy` or `alignment_confidence` as a reason to re-run with `--accurate`. Reports are written to the current directory (CLI) or `reports\` (GUI / server).

### Regenerating reports

```bat
.venv\Scripts\python.exe report_regenerator.py
.venv\Scripts\python.exe report_regenerator.py --json C:\reports\run1.json --reports-dir C:\reports\html
```

Rebuilds the HTML and text reports from an existing `comparison_report.json` (default: `reports\comparison_report.json`, falling back to the project folder) without re-analysing the videos. The report structure is validated first and a clear error is raised for a malformed file.

### Reference suite and weight tuning (advanced)

`REFERENCE.md` / `REFERENCE.json` / `CHECK_REFERENCE.md` define real-world cases with a human-established right answer. `python reference_runner.py` runs them (`--cases`, `--sample-count`, `--no-tuning`, `--use-cache`, `--reference`, `--output-json`, `--output-md`, `--tuning`); `python validation_runner.py --reference` runs the validation harness; `python rl\train_reference_policy.py` learns axis weights that are saved in `config\reference_tuning.json` and picked up automatically. These are developer tools and need the original reference videos. The runners now exit non-zero when every case errored.

### Optional server

A FastAPI service that compares two torrents by streaming them (`server/app.py`, `server/torrent_stream.py`). Install the Server profile (`-Server`; torrent support needs `libtorrent`, Windows and Python < 3.13) and run from the project root:

```bat
set VIDEO_COMPARE_API_KEY=choose-a-long-random-secret
set VIDEO_COMPARATOR_STREAM_BASE_URL=http://127.0.0.1:8000
set VIDEO_COMPARATOR_REPORTS_DIR=D:\comparator-reports
.venv\Scripts\python.exe -m uvicorn server.app:app --host 127.0.0.1 --port 8000
```

Endpoints: `GET /health`, `POST /compare`, `POST /compare_upload`, `POST /compare_stream`, `GET /stream/{job_id}/{which}` (HTTP Range supported). Send the key in the `X-API-Key` header (compared in constant time); if `VIDEO_COMPARE_API_KEY` is empty the server is unauthenticated, so keep it on localhost. Set `VIDEO_COMPARATOR_STREAM_BASE_URL` to the URL the server is *really* listening on (ffmpeg reads the torrent back through it; the default is port 8000).

### Environment variables

| Variable | Used by | Purpose |
|----------|---------|---------|
| `VIDEO_COMPARE_API_KEY` | `server/app.py`, GUI magnet dialog | API key the server requires in `X-API-Key`; the GUI uses it to pre-fill the key field |
| `VIDEO_COMPARATOR_STREAM_BASE_URL` | `server/app.py` | Base URL ffmpeg uses to stream torrent data from the server (default `http://127.0.0.1:8000`) |
| `VIDEO_COMPARATOR_REPORTS_DIR` | `config.py`, `server/app.py` | Where reports are written by default (default `<project>\reports`) |
| `VIDEO_COMPARATOR_DLL_DIRS` | `runtime_bootstrap.py` | Extra DLL search folders (`;`-separated), added before torch loads. `CUDA_PATH\bin` and `%ProgramFiles%\NVIDIA\CUDNN\*\bin` are added automatically |
| `OPENCV_CUDA_DLL_DIRS` | the CUDA OpenCV wheel's loader | Folder(s) with `cublas64_12.dll` / `cudnn64_9.dll` |
| `OPENCV_CUDA_DEBUG=1` | the CUDA OpenCV wheel's loader | Print which DLL folders were used |
| `OPENCV_CUDA_NO_JIT_CACHE_TUNING=1` | the CUDA OpenCV wheel's loader | Do not raise `CUDA_CACHE_MAXSIZE` to 4 GB |
| `TORCH_HOME` | torch / `neural_iqa.py` | Where torch and pyiqa weights are cached (default `~/.cache/torch`) |
| `CLIP_CACHE_DIR` | `neural_iqa.py` | Where OpenAI CLIP weights are cached (default `~/.cache/clip`) |
| `VC_ENV` | `setup\*.bat/.ps1` launchers | Environment directory to use instead of `setup\env.path` / `.venv` |
| `VC_RUN_E2E`, `VC_E2E_*` | `tests\e2e`, `tools\make_test_clips.py` | See [Verifying your install](#verifying-your-install) |
| `TORRENT_RANGE_WAIT_S`, `TORRENT_RANGE_BUFFER_MB`, `TORRENT_PIECE_DEADLINE_MS`, `TORRENT_PREFETCH_SEGMENT_MB`, `TORRENT_PREFETCH_SEGMENTS` | `server/` | Torrent streaming tuning (defaults 1800 s, 128 MB, 500 ms, 512 MB, 3) |
| `VIDEO_STREAM_READ_RETRIES`, `VIDEO_STREAM_READ_DELAY_S`, `FFMPEG_STREAMING_ANALYSIS`, `TEMPORAL_DOWNSCALE_W`, `TEMPORAL_DOWNSCALE_H` | `streaming_processor.py`, `enhanced_comparator.py` | Streaming-analysis tuning, set automatically by the torrent path (defaults 6, 0.6 s, off, 1280, 720) |
| `KMP_DUPLICATE_LIB_OK` | entry points | Set to `TRUE` by default as a stop-gap against OpenMP duplicate-runtime aborts; the pip-only environment makes it unnecessary |
| `OPENCV_LOG_LEVEL`, `OPENCV_FFMPEG_LOGLEVEL`, `OPENCV_FFMPEG_READ_ATTEMPTS`, `OPENCV_OPENCL_*`, `OPENCV_VIDEOIO_DEBUG` | entry points | Set by the app to quiet OpenCV / FFmpeg logging |
| `PYTHONUTF8`, `PYTHONIOENCODING`, `PYTHONNOUSERSITE` | launchers | Set by `setup\run_*` to avoid console-encoding errors and user-site package leakage |
| `CONDA_PKGS_DIRS` | installer | Set automatically by the installer when it creates a python-only conda env (read-only shared cache workaround) |

---

## Troubleshooting

Every known breaking point, grouped. Fix the cause, then re-run `setup\setup_windows.bat` (it is idempotent).

### Python, PyTorch and CUDA

| Symptom | Cause | Fix |
|---------|-------|-----|
| `OSError: [WinError 127] ... torch\lib\shm.dll` on `import torch`; the log says neural metrics / MS-SSIM are disabled | conda-forge numpy (MKL `libiomp5md.dll`) or conda's cuDNN DLLs were loaded before torch's own copies | Use the pip-only venv (see [Why pip-only](#why-pip-only)): `setup\setup_windows.bat -Recreate -Gpu`. Workaround in a broken env: import `runtime_bootstrap` (or torch) before numpy / cv2 / scipy |
| Running a conda env's `python.exe` directly: **exit code 127 with no message**, `import cv2` dies silently, or "DLL load failed" for ssl / tkinter / numpy | A conda Python that was not `conda activate`d cannot find its `Library\bin` DLLs | Use the venv (no activation needed), or `conda activate <env>`, or `conda run -n <env> --no-capture-output python ...`, or the `setup\run_*` launchers |
| `no kernel image is available for execution on the device` from **torch** on a brand-new GPU (RTX 50-series) | The pinned `cu126` torch wheels have no kernels for that architecture (unverified) | Install the `cu128` torch / torchvision wheels (see the Blackwell caution in [Moving to a new machine](#moving-to-a-new-machine)) |
| `import torch` works but `torch.cuda.is_available()` is `False` | CPU torch wheel from PyPI (no `+cu126` in `torch.__version__`), or the driver is too old | `pip install -r requirements-gpu.txt --force-reinstall --no-deps torch torchvision`; `python -c "import torch;print(torch.__version__)"` must show `+cu126`; `nvidia-smi` must show CUDA >= 12.6 |
| pip resolves `torch` to the CPU build when `pyiqa` is installed first | torch was not preinstalled, so pip took it from PyPI | Always install `requirements-gpu.txt` **before** `requirements-neural.txt` (the neural file includes the GPU file) |
| `No matching distribution for torch==2.11.0+cu126` / nothing fetched | PyTorch index unreachable (proxy / firewall), or Python is not 3.11 x64 | `pip download torch==2.11.0+cu126 --index-url https://download.pytorch.org/whl/cu126` to test; check `python --version` and bitness |
| 4 GB VRAM: CUDA out of memory in neural scoring or GPU filters | A 4K frame batch does not fit on a small card | Automatic: the code frees GPU memory and retries on the CPU, so the run completes (slower). Close other GPU programs, lower the GUI frame-sample slider, or untick GPU acceleration |
| `ImportError: DLL load failed ... cupy`, `CUDA_PATH is not set`, NVRTC errors | No CUDA 12.x toolkit for CuPy | Install CUDA Toolkit 12.6 and open a new terminal; or `pip install "cupy-cuda12x[ctk]"` (unverified); CuPy paths are optional and fall back |
| `UserWarning: pkg_resources is deprecated` when importing `clip` | `openai-clip` uses `pkg_resources` | Harmless. Keep `setuptools<82` (pinned in `requirements-neural.txt`; setuptools 82 removes `pkg_resources` and breaks `import clip`) |
| `ModuleNotFoundError: No module named 'clip'` | `openai-clip` missing, or the unrelated PyPI package `clip` installed | `pip install openai-clip` (the code also accepts `open-clip-torch>=2.24,<4`; install only one) |
| `ModuleNotFoundError: pytorch_msssim` | Neural extra not installed | `pip install -r requirements-neural.txt`, then re-enforce OpenCV |
| `pip install libtorrent` finds no distribution | No wheel for this Python / platform (PyPI ships Windows cp3.9-3.12 only) | Skip it: the server works without torrent streaming. `requirements-server.txt` restricts it to Windows and Python < 3.13 |
| First run is slow / seems to hang; "downloading" in the log | Neural models are downloaded on first use: NIMA weights through pyiqa (~200 MB), CLIP ViT-B/32 (~340 MB) | Wait once; they are cached in `~/.cache/torch` and `~/.cache/clip` (`TORCH_HOME`, `CLIP_CACHE_DIR`). Offline PC: copy the caches from another machine. BRISQUE models ship in `models\` |

### OpenCV

| Symptom | Cause | Fix |
|---------|-------|-----|
| `cv2` is suddenly **CPU-only** after installing or upgrading something; `cv2.cuda.getCudaEnabledDeviceCount()` is 0; "GPU not available" | Some package re-installed `opencv-python(-headless)` / `-contrib-`, which owns the same `cv2/` folder and overwrote the CUDA build | `pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless`, then `pip install --force-reinstall --no-deps <wheel>`; or re-run the installer with `-OpenCVWheel`. `verify_opencv_cuda.py` reports it as `CONFLICTING pip package` |
| **`pip install pyiqa` clobbers `cv2`**; `AttributeError: module 'cv2' has no attribute 'quality'`; BRISQUE / SSIM skipped | `pyiqa` (and `facexlib`) depend on `opencv-python-headless` / `opencv-python`, replacing contrib or the CUDA build | Re-enforce OpenCV after any neural install: the installer does it on every run, or manual step 4. Install such packages with `--no-deps` where possible |
| `pip list` shows 2-4 `opencv-*` packages; weird `ImportError: cannot import name ... from cv2` | Several OpenCV distributions overwrote each other (the old environment had conda OpenCV 4.13 + `opencv-python` + `opencv-python-headless` shadowing the CUDA build) | Uninstall all, reinstall one with `--no-deps --force-reinstall` ([one-OpenCV rule](#the-one-opencv-rule)) |
| `cv2.cuda.getCudaEnabledDeviceCount()` is 0 with the default install | Standard OpenCV is CPU-only | Expected. See [OpenCV CUDA build](#opencv-cuda-build) (optional) |
| `ImportError: DLL load failed while importing cv2` with the **CUDA wheel** | A dependent DLL is missing: CUDA 12 runtime, cuDNN 9 or the VC++ redistributable; or a pip OpenCV overwrote files of the wheel | `set OPENCV_CUDA_DEBUG=1` and run `tools\opencv_cuda\verify_opencv_cuda.py` - it prints the folders searched and what is missing. Point `OPENCV_CUDA_DLL_DIRS` at the folder with `cublas64_12.dll` / `cudnn64_9.dll`; install CUDA 12.x and cuDNN 9 |
| After re-running setup the CUDA `cv2` is broken (`module 'cv2' has no attribute '__version__'`) | pip installed `opencv-python(-headless)` over the CUDA `cv2/` and the cleanup deleted its files | Re-run with `-OpenCVWheel <wheel>`; the installer remembers the path in `<env>\video_comparator_opencv_wheel.txt` and reuses it on later runs |
| `no kernel image is available for execution on the device`, or device count 0 on a good GPU | GPU older than compute capability 8.6 | Rebuild with `-CudaArch` (see [Rebuild it](#rebuild-it-only-for-a-gpu-older-than-86-another-python-version-or-nvdec)) or use the standard OpenCV |
| Very slow first CUDA call, then fast | One-time PTX JIT on a GPU newer than 8.6 | Wait once; cached in `%APPDATA%\NVIDIA\ComputeCache` |
| `createVideoReader ... disabled for current build` | NVDEC is not compiled into the wheel | Expected; the app decodes through ffmpeg |
| `OMP: Error #15 ... libiomp5md.dll already initialized` | Two OpenMP runtimes in one process (conda MKL numpy + torch) | Use the pip-only environment. The app sets `KMP_DUPLICATE_LIB_OK=TRUE` as a stop-gap |
| `nvcc fatal: unsupported Microsoft Visual Studio version` (rebuilding) | Visual Studio newer than the CUDA toolkit supports | `-AllowUnsupportedCompiler`, or install the supported MSVC toolset |
| `pip check` prints `pyiqa requires opencv-python-headless` / `facexlib requires opencv-python` | Intentional: `cv2` comes from contrib or the CUDA wheel | Ignore (the installer does) |

### ffmpeg, VMAF and decoding

| Symptom | Cause | Fix |
|---------|-------|-----|
| "VMAF Not Available", VMAF missing from the report, `ffmpeg -filters` has no `libvmaf` | Essentials / minimal ffmpeg, or conda's ffmpeg, ahead of the full build on `PATH` | Install the BtbN gpl-shared or gyan.dev *full* build and put its `bin` first on `PATH` (the app also probes `C:\ffmpeg-master-latest-win64-gpl-shared\bin`, `C:\ffmpeg\bin`, `C:\Program Files\ffmpeg\bin`). Check: `ffmpeg -hide_banner -filters \| findstr libvmaf`. Open a **new** terminal after editing `PATH` |
| GPU decode not used; `hwaccel cuda` missing | ffmpeg without CUDA / NVDEC | Use the BtbN gpl-shared build. Not fatal (CPU decode) |
| `ffmpeg` on `PATH` is suddenly a different one | The CUDA wheel's loader prepends conda's `Library\bin` (when used as a last resort) to `PATH` | Prefer NVIDIA's installers for CUDA / cuDNN; the app picks the best ffmpeg itself |
| Short clip (under ~4 minutes) analysed from the middle only | The default 120 s intro + 120 s credits skips leave nothing, so the sampler uses the central 80 % of the clip | Expected. Pass `--skip-intro 0 --skip-credits 0` to use the whole clip |
| Paths with spaces, `&`, `%`, `'`, `^`, `!` or non-ASCII (for example `Tom & Jerry (2024)\vidéo 'final'.mkv`) | Shell quoting, not the tool: file handling is Unicode-safe and the remux commands are generated as argument lists | Quote the path (`"..."` in cmd / PowerShell). Prefer running through `setup\run_cli.bat` or the GUI |
| `UnicodeEncodeError` printing check marks in `check_installation.py` | Legacy cp1252 console | `set PYTHONUTF8=1` (the launchers and installer set it) |

### Installer, conda and disk

| Symptom | Cause | Fix |
|---------|-------|-----|
| `ERROR: ... [WinError 32] The process cannot access the file ... pip-unpack-*torch*.whl` (misleading!) | Either antivirus real-time scanning locks the multi-GB torch wheel while pip unpacks it, **or the drive is full** - disk-full surfaces as this error | Check free space first (`>= 9 GB` for `-Gpu`). Then retry (the script retries 3 times and the pip cache makes retries cheap) or exclude `%TEMP%` and the env folder from Defender scanning |
| `ERROR: Could not install packages due to an OSError: [Errno 28] No space left on device` | System drive full: pip unpacks the ~2.5 GB torch wheel into `%TEMP%` and caches it | Free space, or `set TEMP=D:\tmp`, `set TMP=D:\tmp`, `set PIP_CACHE_DIR=D:\pipcache` and pass `-EnvPath D:\vc\.venv`. The installer checks free space first and stops with this advice |
| `PermissionError: ... miniconda3\pkgs\cache\*.tmp` during `conda create` | Machine-wide Miniconda; its shared package cache is read-only for your user | `set CONDA_PKGS_DIRS=%LOCALAPPDATA%\VideoComparator\conda-pkgs` (the installer does this automatically) |
| `conda create` fails with `CondaValueError ... non-default solver backend (libmamba) but it was not recognized` | `CONDA_NO_PLUGINS=true` is set while conda's config selects libmamba | Do not set `CONDA_NO_PLUGINS` |
| Installer refuses: "conda-forge numpy/MKL" | The chosen interpreter / env is a conda env that has numpy installed | Use python.org 3.11, or a python-only conda env (`conda create -p <dir> python=3.11` and nothing else) |
| `No such file or directory` on a very long path during install | Windows MAX_PATH | Enable long paths (prerequisites row 10) or use a short `-EnvPath` such as `C:\vc\.venv` |
| "execution of scripts is disabled" | PowerShell ExecutionPolicy | Use `setup\setup_windows.bat` (bypasses it for that run only) or `powershell -ExecutionPolicy Bypass -File ...` |
| `.bat` launcher: "Python environment not found" | `setup\env.path` missing or stale (env moved or deleted) | Re-run `setup\setup_windows.bat`, or set `VC_ENV=<env dir>` |
| New terminal still does not find ffmpeg after editing `PATH` | `PATH` is read at process start | Open a **new** terminal |
| `ModuleNotFoundError: No module named 'tkinter'`; the GUI will not start | Python installed without tcl/tk, or the Microsoft Store build | Re-run the python.org installer -> Modify -> tick **tcl/tk and IDLE** |
| `_tkinter.TclError: Can't find a usable init.tcl` | Raw `python.exe` of an installer-packaged Python without `TCL_LIBRARY` / `TK_LIBRARY` | Use `setup\run_gui.bat`, or set `TCL_LIBRARY=<python>\tcl\tcl8.6` and `TK_LIBRARY=<python>\tcl\tk8.6` |
| pytest: tests importing `video_comparator_gui` are skipped on a headless box | No Tk | Expected (`importorskip`); install tcl/tk to run them |
| `FileNotFoundError` on `comparison_report.json` right after a successful analysis (old builds) | The `reports\` folder did not exist on a fresh install | Fixed: output folders are created automatically. If a custom path fails, check it is writable |

---

## Project structure

Everything lives at the repository root (a flat set of modules, no `src/` layout).

### Entry points and orchestration

| File | Role |
|------|------|
| `video_comparator.py` | CLI entry point; also defines the report writers (JSON / text / HTML) and the remux-plan hook (`MovieVideoComparator`) |
| `video_comparator_gui.py` | Tkinter GUI: pairwise, round-robin N-way, VMAF dialog, magnet dialog, live progress, Stop |
| `enhanced_comparator.py` | Core analysis engine (`EnhancedVideoComparator`): metadata, sampling and alignment, per-frame-pair metrics, aggregation, denoise detection, equivalence and confidence handling |
| `fast_comparator.py` | Fast matched-frame comparator, used when smart sampling is off (`--no-smart-sampling`, GUI ultra-fast preset) or when the enhanced comparator is unavailable |
| `nway_runtime.py` | In-memory helpers for N-way round-robin (canonical ids, per-pair cache) |
| `sync_viewer.py` | Synchronised side-by-side playback viewer, opened from the GUI |
| `streaming_processor.py` | Frame processor for streamed (torrent) inputs |
| `report_regenerator.py` | Rebuild HTML / text reports from an existing JSON |
| `reference_runner.py`, `validation_runner.py` | Developer harnesses for `REFERENCE.json` and calibration |
| `preflight.py` | Pre-run checks (ffmpeg, libvmaf, CUDA hwaccel, modules, writable output) plus runtime warnings |
| `check_installation.py` | Install check with the full runtime report (`--json`) |
| `runtime_bootstrap.py` | Imported first by every entry point: preloads torch, registers CUDA / cuDNN DLL folders, builds the runtime report and degradation warnings |
| `check.py`, `axis_math_smoke.py`, `test_libtorrent.py` | Developer helpers (DLL-import inspector, axis-math smoke script, libtorrent import test) |

### Scoring and decision

| File | Role |
|------|------|
| `axis_scoring.py` | Maps metrics onto weighted degradation axes; per-axis 0-100 scores; release-name source classification |
| `decision_engine.py` | Hierarchical decision: hard rules, weighted axis scoring, tie-break rules; analytical confidence versus policy preference |
| `config.py`, `config_manager.py`, `config.yaml` | Analysis configuration and presets (fast / accurate / ultra-fast), YAML-driven constants |
| `brightness_bands.py` | Single source of truth for luma brightness bands |
| `exceptions.py`, `error_handler.py`, `logging_config.py` | Exceptions, unified error handling, structured logging |

### Metrics and analysis

| File | Role |
|------|------|
| `smart_sampler.py` | Scene-aware, aligned frame sampling; intro / credits skipping |
| `frame_extractor.py`, `frame_cache.py`, `utils.py` | Frame decoding, thread-safe shared frame cache, helpers (analysis-resolution scaling, 10-bit handling) |
| `advanced_metrics.py` | Multi-method sharpness (Laplacian, Tenengrad, Brenner), mosquito noise, ringing, PSNR / SSIM helpers |
| `nriqa_metrics.py`, `neural_iqa.py` | No-reference metrics (BRISQUE, NIQE, PIQE) and neural IQA (NIMA, CLIP-IQA) |
| `vmaf_calculator.py` | VMAF / SSIM / PSNR through ffmpeg `libvmaf` |
| `color_analysis.py` | Colour accuracy and gamut analysis (CIEDE2000 via scikit-image) |
| `letterbox.py` | Black-bar (letterbox / pillarbox) detection: the picture area of each file, so a letterboxed remux and a cropped encode are compared on the same picture |
| `tools\batch_compare.py` | Runs many pairwise comparisons unattended and resumably (`python tools\batch_compare.py jobs.json --out <folder> --accurate`) |
| `videosuite\` | VideoSuite 0.7.0 device-aware playback layer: shared media record, device profiles (Sony BRAVIA 8 II, Galaxy Tab S9 Ultra, Vivobook 16X), playback verdicts, quality ranking from pair reports, per-device fusion, TV calibration, all-selected compare/planning, immutable snapshots and verified offline model payload (`offline_payload`; no runtime downloads in the packaged app; `setup\run_suite.bat` with `facts, score, rank, compare, devices, version, calibrate`); user guide: VIDEOSUITE.md |
| `grain_analyzer.py`, `texture_analyzer.py`, `halo_detector.py` | Film grain versus noise, texture preservation (DNR detection), halo / ringing detection (median overshoot beside strong edges relative to the edge height) |
| `motion_integrity.py` | Judder, frame blending, frame-rate-conversion detection on consecutive-frame bursts |
| `hdr_implementation.py`, `dolby_vision_analyzer.py` | HDR tone-mapping quality, HDR10 / HDR10+ checks, Dolby Vision metadata sanity and profile analysis |
| `audio_analyzer.py` | Measured audio quality (EBU R128, true peak, spectral cutoff, clipping, upmix detection) |
| `remux_planner.py` | Safe best-of-breed remux plans |
| `gpu_accelerator.py` | Optional CUDA / CuPy / PyTorch acceleration with identical CPU fallbacks |
| `ffmpeg_locator.py` | Finds and ranks ffmpeg / ffprobe builds |
| `bounded_subprocess.py` | `run_bounded`: drop-in `subprocess.run` whose timeout cannot be defeated by an inherited pipe (output goes to temp files, the process tree is killed). Every ffmpeg / ffprobe / mediainfo call uses it |
| `html_report_generator.py` | HTML report |

### Directories and other files

| Path | Role |
|------|------|
| `server/` | Optional FastAPI app (`app.py`) and torrent streaming (`torrent_stream.py`) |
| `rl/` | Reinforcement-learning tuner for axis weights (`reward_model.py`, `train_reference_policy.py`, `weight_adapter.py`) |
| `setup/` | Windows installer and launchers: `setup_windows.ps1` / `.bat`, `verify_env.py`, `run_gui.bat` / `.ps1`, `run_cli.bat`, `run_suite.bat`, `_env.bat` |
| `tools/` | `make_test_clips.py` (synthetic E2E clips), `make_hdr_format_clips.py` (genuine DV 8.1 / 8.4 / 5 and HDR10+ test streams), `build_docs_pdf.py` (builds the single reference PDF from this README and the guides: `python toolsuild_docs_pdf.py`) and `opencv_cuda/` (build, package, verify the CUDA OpenCV wheel + its README) |
| `tests/` | `unit/` (88 files), `regression/` (3), `e2e/` (opt-in accuracy suite), `conftest.py` |
| `models/` | BRISQUE model files used by OpenCV (`brisque_model_live.yml`, `brisque_range_live.yml`) |
| `config/reference_tuning.json` | Learned axis-weight tuning profile |
| `reports/` | Default output folder for GUI / server reports (git-ignored) |
| `requirements*.txt`, `pyproject.toml` | Dependency profiles, lock file, packaging metadata |
| `ENVIRONMENT_SETUP.md` | Authoritative environment deep-dive |
| `REFERENCE.md`, `REFERENCE.json`, `CHECK_REFERENCE.md` | Reference-case definitions and how to add cases |
| `DOCUMENTATION.md`, `ENHANCED_COMPARATOR_DOCUMENTATION.md` | **Legacy** background documentation (December 2025) |
| `Useful_Guide.md` | Architecture notes, design history and the former Windows installer project |
| `install_dependencies.sh`, `compare_videos.sh` | Old Linux / macOS helper scripts (not maintained; prefer the pip requirement files) |

---

## Testing and CI

The suite grew from 43 tests to 646 (plus 82 opt-in end-to-end tests) in this release, and many of the new tests were proven to **fail on the old code** before the corresponding fix.

| Area | Where |
|------|-------|
| Accuracy and fairness regressions (10-bit scaling, frame pairing, temporal bursts, determinism, equivalence, bias, NaN handling, CPU / CUDA parity) | `tests/unit/test_fix_*.py`, `test_fix2_*.py`, `test_bias_*.py`, `test_gpu_accelerator_consistency.py`, `test_color_analysis_deltae.py`, `test_enhanced_ms_ssim.py` |
| Core pipeline: CLI and fast path, enhanced-comparator robustness, GUI threading, legacy metrics, N-way, server, reference runner | `tests/unit/test_core_*.py`, `tests/regression/` |
| Module sweeps (axis scoring, decision engine, config, sampler, frame cache / extractor, VMAF, HDR, grain, halo, report generator, utils, logging) | `tests/unit/test_sweep_*.py` |
| Environment | `test_runtime_bootstrap.py`, `test_preflight.py`, `test_advanced_metrics_import.py`, `test_neural_iqa_clip_backend.py` |
| End-to-end accuracy (opt-in) | `tests/e2e/` (`VC_RUN_E2E=1`) |

```bat
.venv\Scripts\python.exe -m pytest tests -q                    :: whole suite
.venv\Scripts\python.exe -m pytest tests\unit -q               :: unit only
.venv\Scripts\python.exe -m pytest tests\unit\test_tiebreak_order.py -q
```

Results on the reference machine at the time of verification: the original `cv` environment 646 passed and a fresh pip-only venv with `-Gpu -Neural -Server -Dev` 646 passed (the final full runs, identical); earlier in the release (with fewer tests than now) a core-only venv gave 389 passed / 46 skipped (torch tests skip cleanly) and the CUDA OpenCV wheel gave 575 passed including the CUDA-versus-CPU consistency test. After the later HDR-versus-SDR, audio-selection, resolution-label, motion-analyzer and dovi_tool 2.3.4 work: **807 passed, 1 skipped** (unit + regression, installer-built environment without the server profile), the Dolby Vision profile E2E suite 14 of 14, the HDR-format E2E suite 39 passed / 5 opt-in skipped, and the 720p accuracy E2E suite **11 passed / 1 skipped**: the 2-second-clip case that used to fail (heavy 41.64 vs reference 41.48) now passes after the motion-analyzer fix, and a dropped-frame variant is still caught (reference ahead by 6.6 points).

**Continuous integration** (`.github/workflows/test.yml`): matrix of `ubuntu-latest` and `windows-latest` x Python 3.10, 3.11, 3.12. It installs **core + dev only** (no torch, CuPy, pyiqa or CUDA - those tests skip), checks `pip install -e . --no-deps`, asserts that exactly one OpenCV distribution (`opencv-contrib-python`) with `cv2.quality` is installed, runs `pytest tests/`, and byte-compiles the tree. The E2E suite stays off in CI. The workflow triggers on pushes to every branch and on pull requests to `master` / `main`.

---

## What changed in this release

This release fixed the environment, then audited the accuracy of the verdict. Each fix has a regression test.

### Accuracy and fairness

* **CPU / CUDA parity.** CUDA sharpness used a different Laplacian kernel (`ksize=3` versus `1`, ~5x apart) and CUDA noise a different estimator (~3.4x apart); now identical on every machine. PSNR used peak 255 for 10/16-bit; sharpness was not normalised for uint16 (66,000x scale).
* **10-bit handling.** `downscale_for_analysis` put pixels on scales up to 64x apart depending on frame size; PIQE jumped from 36.5 to 100 just from a 10-bit label; NIQE / BRISQUE / halo / grain had scale errors; the banding threshold was unreachable for 10-bit (every 10-bit source was penalised); HDR clipping was never detected.
* **Resolution fairness.** HDR region metrics, the fast path and the legacy sharpness compared files at different resolutions (4K versus 1080p, 1440p versus 1080p); now one common analysis resolution per pair.
* **Frame pairing.** `int()` truncation paired ~7 % of 23.976 fps frames off by one; the sampling range ran past the clip end (duplicate pairs); skip-intro / credits were ignored for 10-30 minute clips; neural scores shifted onto the wrong pairs after one unreadable frame (and a missing score counted as 500); the frame cache shared a `VideoCapture` across threads without a lock (mislabelled frames, interpreter crash); MSMF and FFmpeg backends decoded the same file differently (now `CAP_FFMPEG`).
* **Temporal metrics.** Motion integrity, judder, frame blending and grain consistency were computed on sampled frames minutes apart, so a 24 to 30 fps conversion rated *better* than native. Now 8 bursts of 6 consecutive frames at aligned positions: the conversion is detected (duplicate ratio 0.2, integrity 46.9 versus native 86.2).
* **Determinism.** The halo detector shared an RNG, so A-versus-B and B-versus-A were not mirrored. Now exactly mirrored on every metric.
* **Bias removed.** `.mkv` versus `.mp4` of the same stream got different trust (0.8 versus 1.0) and lost 3 axes; "American.Sniper", "Camp.Rock" and "Scam" were classed as CAM rips (scores x0.4); a genuine 1000-nit HDR10 was flagged "fake HDR" (forced -15); every real mastering display was flagged "raised blacks"; missing Dolby Vision mastering metadata was treated as best-case; DV sanity penalties never applied (ordering bug); NaN / inf metrics scored as perfect or worst for one video; the tie-break preferred the MKV container over 10-bit / higher bitrate (now stream properties first; container only as a policy preference with confidence 0).
* **Equivalence.** A metadata-only match (same codec / resolution / HDR, bitrate within 100 kbps) forced a tie. Now only a bit-identical video stream can; the perceptual hash only warns about different content; truncated files no longer report full confidence.
* **Conflicting evidence no longer produces a confident winner.** The verdict used an unweighted count of axes won, which could name a winner whose weighted score was *lower* (found by the end-to-end suite: a 2-second clip's heavily compressed copy "won" by one axis). Now, when the axis count and the weighted score point at different videos: a clear weighted gap (5+ points) decides; a 2+ axis majority is kept but confidence is capped at 55; a single axis against a small weighted gap is too thin to call, so the objective stream-level tie-breaks (bit depth, then bitrate) decide, labelled as a policy preference with confidence 0.
* **N-way mode no longer discards wins.** The GUI presets disable the alignment *search*, which was recorded as alignment confidence 0.5 ("unknown"); that is below the 0.75 trust bar, so a 3-2 axis win was rewritten to a tie and the reference could rank below a lightly compressed copy. Disabled search now still checks, for free, that both files have the same frame rate and frame count, and reports 0.85 when they do (0.5 when they do not).
* **Metadata parsing.** MediaInfo multi-value fields made 10-bit HDR look like 8-bit SDR; DV / codec were guessed from folder names ("DVD rips").

### Dolby Vision and HDR10+

Found by building genuine DV 8.1 / 8.4 / 5 and HDR10+ streams with `dovi_tool` and `hdr10plus_tool` and running them through the real CLI.

* **HDR10+ was never recognised.** MediaInfo reports it as "SMPTE ST 2094 App 4" in one field and names it "HDR10+" in others; the app read only one, so the HDR10+ rule could not fire and reports said "HDR10". All three fields are now read.
* **A bad Dolby Vision file beat a clean HDR10 file.** A 184 kbps DV encode beat a clean 10 Mbps HDR10 encode of the same content (displayed as 100.0 against 56.4). The safety check that should demote a metadata rule when the pixels disagree took the *absolute value* of the pixel evidence, so strong evidence **against** the DV file counted as support. It is now measured relative to the video the rule favours: if the pixels favour the other file the rule is demoted to an annotation, in either argument order. Hard-rule results also report the measured scores instead of forcing the winner to 100.
* **A file that claims Dolby Vision but has no RPU is not Dolby Vision.** A stripped file still carries the DV label (the container says `rpu_present_flag: 1`) but `dovi_tool` finds a 0-byte RPU. Every file that claims DV is now inspected (also when the other file is plain HDR10), and one without a usable RPU is judged as the HDR10 / HLG / SDR it really decodes to, with a loud warning. A timeout or tool failure is reported as `unknown` and never penalised. Both `dovi_tool` behaviours are understood: 2.3.1 writes an empty RPU file for a stripped stream, 2.3.4 and later fail with `No RPU was found in input file`; either way the file is `rpu_missing`.
* **Genuine DV wins a pixel tie, only as a labelled policy preference.** Your hierarchy (Dolby Vision > HDR10+ > HDR10 > HLG > SDR) is now the first tie-break: it is consulted only when the measured pixels are tied, carries confidence 0 and is reported as `tie_break`. It can never override measured pixels, and a stripped file earns nothing from it.
* **Profiles 8.1 and 8.4 are distinguished.** Both are `dv_profile 8`; they differ only in the base-layer compatibility id (1 = HDR10, 4 = HLG, 2 = SDR). The analyzer hard-coded `level = 0` and `compat id = 0`, discarding it. Profile label (`8.1`, `8.4`, `5`, `7 FEL`), level and base layer are now read from the container and reported; comparing different base layers adds a warning (the pixels use different transfer functions) and is never called "equivalent". If the container signals a different profile than the RPU in the stream, the report says so.
* **The Dolby Vision profile and quality verdict are now in the reports** (JSON `dv_report` / `dv_comparison`, and a section in the text and HTML reports). They were computed but never written out.
* **Alignment confidence depended on the argument order** (0.795 versus 0.913 for the same pair), which could flip a rule gated at 0.90. Fingerprint matching now searches both directions, and the quick check works on short clips.

### Environment and setup

* **Root cause of the silently disabled torch features** (conda-forge numpy + MKL `libiomp5md.dll` and conda cuDNN versus pip torch: `WinError 127 shm.dll`) fixed with a pip-only environment plus `runtime_bootstrap.py`.
* New one-shot installer `setup\setup_windows.ps1` / `.bat` with profiles (`-Gpu`, `-Neural`, `-Server`, `-Dev`), prerequisite checks, ordered installs, **exactly-one-OpenCV enforcement** (including the pyiqa clobbering), `-OpenCVWheel`, `-DryRun`, and `setup\verify_env.py`; launchers `run_gui`, `run_cli`.
* Split requirement files (`requirements.txt`, `-gpu`, `-neural`, `-server`, `-dev`) and an exact 123-pin lock `requirements-lock-py311-win.txt`; `matplotlib`, `seaborn` and `colormath` dropped (CIEDE2000 now from scikit-image).
* Import and startup bugs: `advanced_metrics.py` and `config_manager.py` failed to import (missing `Any`); the BRISQUE model download always failed (`urllib` never imported); `logging_config.setup_logging` raised `NameError`.
* Three CPU-only OpenCVs had shadowed the custom CUDA build (device count 0, no warning). The CUDA OpenCV is now packaged as a portable 100 MB wheel with `build_opencv_cuda.ps1`, `package_wheel.py` and `verify_opencv_cuda.py`; startup warnings now report CPU-only OpenCV, a torch that failed to load, and conflicting OpenCV distributions. `check_installation.py --json` and `preflight.py` expose the same report.

### Robustness and UX

* CLI `--fast`, `--accurate`, `--skip-intro` and `--skip-credits` had no effect; fixed. New `--output-html`; the HTML report follows the output directory. Reports are valid JSON (no `NaN`), the text report no longer crashes on a missing bitrate, and HTML charts survive `NaN`.
* GUI: the Stop button now really stops (cancellation through the pipeline); worker threads no longer touch Tk variables; magnet mode could hang; the round-robin cache served stale verdicts after a re-encode; N-way used different parameters than pairwise (alignment gate, precision, seed, skips) and now shares one configuration builder; presets were overridden by checkboxes.
* **A comparison could hang forever.** On Windows, `subprocess.run(..., timeout=...)` kills a timed-out child and then waits for its output pipe with *no* limit; if another process briefly inherited the pipe handle, the pipe never closed and the whole comparison froze (seen once in a long run: a stack dump showed the main thread parked inside the burst reader with no ffmpeg alive). All 29 call sites now use `bounded_subprocess.run_bounded`, which writes output to temp files and kills the whole process tree on timeout, so a stuck child can never block a run. A regression test reproduces the hang and another fails if raw `subprocess.run` returns to the application modules.
* Non-streaming path crash: batch neural scores arrived as one-element lists, so `score * 10` repeated the list and the NaN filter raised; now one float per frame.
* VMAF: an apostrophe in the temp path broke libvmaf; no CPU fallback when CUDA decode failed; `ZeroDivisionError`; subprocess pipe / timeout handling; UTF-8 decoding; no console windows flashing. Dolby Vision tool pipes could deadlock on more than 64 KB of stderr.
* Reference / validation runners exited 0 when every case errored, and numpy floats broke their JSON after multi-hour runs.

### HDR versus SDR, audio choice and labels (later fixes)

* **HDR / Dolby Vision versus SDR is decided on measurements** (see *HDR, Dolby Vision and SDR* above): common SDR-display domain for the pixel metrics, a measured HDR-delivery verdict (genuine / limited / fake, using the RPU's MaxCLL for Dolby Vision) and a report section for it. Found on a real 4K pair (DV 8.1 WEBRip at 6.5 Mbps versus an SDR WEB at 11.8 Mbps): the old run decided by the file name's source class alone.
* **Resolution label follows the picture width.** A 3832x1600 scope release is "4K UHD", not "1440p QHD" (tiers use the width with a crop tolerance as well as the height).
* **Audio selection is deterministic and conservative.** The best track per language is chosen order-independently; a track in the video winner's own file is kept unless another file's track is better by 3 score points or more, so identical tracks no longer produce a pointless cross-file remux, and the plan's reason states *why the track was chosen* (measured defects are listed separately instead of being shown as the reason).
* **dovi_tool 2.3.4+** reports a stripped Dolby Vision file as an error (`No RPU was found in input file`) instead of writing an empty RPU; both forms mean `rpu_missing`.
* **GUI analysis presets are back** (the selector had been dropped from the window): five cards, the slider follows the preset. This exposed that the **Accurate preset sampled less than the default** on a long film (15 samples / hour, cap 50, versus 25 / 100); it now samples more (60 frames, 40 / hour, floor 30, cap 120).
* **Private tools are found without the launcher.** The program looks for `<install>\ffmpeg\bin` and `<install>\tools\bin` itself, and static HDR10 MaxCLL counts as the declared peak like the Dolby Vision RPU's.
* **Motion integrity no longer penalises a container for a seek artifact.** Found by comparing the same stream in .mkv and .mp4 (bit-identical frames at every position): after an input seek ffmpeg sometimes returns the first frame of the .mp4 as a repeat of the second, which the motion metric read as a stutter and which made the identical picture look judderier. The burst reader now decodes one frame more and discards the first.
* **Motion integrity measures repeated frames and judder, not scene content, and never judges across a cut.** Found on real files: the old "duplicate frame" test was a correlation above 0.995, which every slow shot satisfies (about half of all frame pairs of an ordinary film in all five releases), so the duplicate ratio was scene content, and scene cuts counted as huge judder; a one-frame hold beside a cut, invisible to a viewer, swung the axis by 10 points between two releases with identical pictures. A repeat is now a pair that is (all but) identical while its neighbours move; bursts are split at hard cuts, a hold next to a cut is ignored, and runs under 5 frames are dropped. On the real data the five releases now separate by what is really in the streams (three have no repeated frame, two share a pair of them).
* **Dolby Atmos audio is not accused of being a transcode.** An E-AC-3 JOC (Atmos) stream decodes to its 5.1 bed only, whose 16 kHz spectral cutoff says nothing about a transcode (all five real releases tested carried the same Atmos 768 kbps track and were all flagged); the stream profile is now read from ffprobe and bandwidth inference is skipped for Atmos beds. A plain 5.1 E-AC-3 track keeps the check.
* **An Atmos track is no longer out-scored by a plain 5.1 track.** Found by running the audio comparison on all five real releases: BENMEN carries a second, plain 960 kbps E-AC-3 5.1 track that scored 60 against 57 for the Atmos 768 kbps tracks, only because a plain track earns a bandwidth credit that an Atmos bed is not eligible for, and the file-level verdict used `< 3.0` where the track picker used `<= 3.0`. An Atmos track now earns a declared-capability credit (+8, like the channel-count credit; the objects themselves are still not measured) and both places use the same tie margin. The five releases now score 65 (Atmos) against 60 (plain) and the verdict is a tie.
* **The pair reports now carry an AUDIO COMPARISON section** (console, text, JSON key `audio_comparison`, HTML, GUI results panel). For every file it lists each measured track (codec, channels, bitrate, Atmos, lossless or lossy), its score, the measured loudness, loudness range, true peak and bandwidth, any defect found (upmix, transcode, clipping, crushed dynamics, silent channel), the verdict between the files (tie, or which file has better audio and how confident), and the track that would be used per language and why. It is produced by the same step as the remux plan, so `--no-remux-plan` skips both; the Atmos objects are still not measured and the section says so.
* **The halo (over-sharpening) metric was dead and now measures something.** Found while checking a pair of 1080p releases: the Detail Preservation axis scored about 1 out of 100 for both files, in every report ever produced, because the halo score read about 58 out of 100 on every video (4K or 1080p, clean or poor) and was higher for a blurred copy than for an over-sharpened one (Laplacian sign changes plus edge-profile symmetry saturate on any real picture). It now takes the intensity profile across a few thousand strong edges, takes the two plateaus 7-9 px away as the edge height, and reports the median overshoot 2-6 px from the edge as a fraction of that height (edges whose plateaus are not flat, i.e. texture, are skipped). Ordinary encodes read 5-30, visibly over-sharpened 40+. On a controlled test (the same 40 s clip, untouched against unsharp-masked) the old code scored the sharpened copy *lower* (56.8 against 55.2) and let it win the Detail axis; the new code scores it higher (30.6 against 45.8) and the untouched copy wins that axis. Identical pictures read identically (14.5 against 14.4). Caveat: other axes (sharpness, texture) can still prefer a sharpened copy overall, so the verdict itself did not change on that control. `halo_score` rows in the HTML report were relabelled to what they now show.
* **The command-line tool no longer exits with an error after finishing when its output is redirected on Windows.** Started without the launchers (which set UTF-8) and with stdout redirected, the final check-mark print raised `UnicodeEncodeError` and the exit code was 1 although every report had been written.
* **Found by comparing real releases of the same films (about 40 comparisons of 4K remuxes, WEB-DLs and encodes from a USB drive).** Every item was reproduced on the real files and has tests.
  * **Black bars.** A UHD remux of a 2.39:1 film is 3840x2160 with ~285 black rows each side; the usual encode is cropped to 3840x1598. Stretching one onto the other made alignment fail (a bogus 7-minute offset), colour read 0.2 and motion split by 50 points. `letterbox.py` finds the bars common to 12 sampled frames and every analysis frame, the alignment fingerprints and the content check use the picture area; the report says when bars were removed.
  * **Resolution gates compare pictures, not frames.** Pixel counts including the bars made the crop look 26 % "lower resolution" and cut its Noise / Motion scores; and a deficit of 0.3 % still marked a file "lower resolution" for the motion modifier. A file is now "lower resolution" only below 75 % of the other's pixels, measured on the picture area.
  * **Alignment is verified against "no offset".** The fingerprint vote picked +261, +79, +144 and +15 frames for pairs that were frame-for-frame identical, because "no offset" was never a candidate. The found alignment (time-warp anchors included) is compared with frame-for-frame identity on 8 spread probes by the median similarity, and the better one is kept; genuine offsets survive.
  * **Frames are paired by index when two files hold the same frames at different speeds** (24.000 against 23.976 fps, 25 fps PAL; frame counts within 0.5 %). Pairing by time drifted by up to 264 frames (11.8 s) over a 3.3 h film, so every full-reference measurement compared different shots.
  * **The "different content" warning is repeated on the aligned frames.** The early check hashes the same *relative* position of both files, which lands on different shots when one file is a few seconds longer.
  * **Burst frames are chosen by their own timestamps.** After a seek an .mp4 can emit more than one stale frame; dropping the first frame fixed one case and missed another (a real remux pair differed by 5 motion points while its frames were bit-identical). Frames are now selected by `round((pts - start_time) * fps)`.
  * **Best-of-both remux for the same film at two speeds.** A 24.000 fps WEB-DL and the 23.976 fps Blu-ray encode hold exactly the same frames (283,893) but differ by 11.8 s, so the planner refused. It now retimes the video timestamps by exactly 1.001 (`ffmpeg -itsscale`, no re-encode; chapters are dropped because their times belong to the other speed). Verified on the real pair: copied picture and audio bit-identical, and the retimed picture ends at the same timestamp as the Blu-ray audio (0 ms against 11.8 s). Different cuts (different frame counts) are still refused. MP4 text subtitles (`mov_text`) are converted to SRT because Matroska cannot hold them.
  * **Frame counts are measured once.** Counting packets reads the whole file (a 44 GB mkv exceeded the fixed 15 minutes on a shared USB drive and the plan failed safe); the limit scales with file size and the count is remembered per file.
  * **Dolby Vision extraction is bounded.** Its last-resort fallback wrote the whole video stream to a temp file (12 GB left behind on the system drive when it failed). It now checks free space first, timeouts scale with file size, partial files are removed, and the extracted RPU is cached per file (path, size, modification time) so a file used in several comparisons is read once.
  * **Console safety.** The command-line tool no longer exits with an error after finishing when started without UTF-8 and redirected.
  * **Fake HDR is exposed by measurement.** On a real file the Dolby Vision RPU claimed a 4000-nit peak while the decoded frames reached 63 nits (an SDR grade in an HDR container); a 9 GB file next to it had genuine 524-nit highlights.
* **App icon.** `assets\app.ico` (a split-picture comparison motif) is used for the window, the Start Menu / desktop shortcuts, the installer, the uninstaller and the setup wizard artwork (`tools\make_icon.py` regenerates it).

### Remux planner

* Commands are argument lists (no shell) and quoting was verified against real PowerShell and cmd with `Tom & Jerry ^ 100% (2024)!\vidéo 'final'.mkv`; frame counts are measured when missing (otherwise the plan is refused); a start-time offset becomes `-itsoffset` or the plan is refused; `ffprobe` is resolved through `ffmpeg_locator`.

### Server

* Leaked jobs and libtorrent sessions fixed; `Range: bytes=-N` handled correctly; the hard-coded port 8000 replaced by `VIDEO_COMPARATOR_STREAM_BASE_URL`; the API key is compared in constant time.

---

## Accuracy validation (E2E)

The opt-in suite `tests/e2e/` builds synthetic clips with a **known** quality ordering and runs the real CLI (and the real round-robin code) on them. Each resolution has a 10-bit x265 CRF 16 *reference* plus worse copies of the *same* content: **mild** (CRF 26), **heavy** (CRF 40), **soft** (half resolution scaled back up), **banded** (8-bit, posterised), **fpsdrop** (every 4th frame dropped) and **lowres** (a genuinely lower-resolution version). The reference must win in every case.

**Result on the final code: 24 of 24 passed** (68 minutes; 12 s clips at 23.976 fps, `--fast`, three runs in parallel; checked on 2026-10-02, branch `Updated-main`). Every run exited 0, every score was finite (no NaN / inf anywhere in any JSON), and the JSON, text and HTML reports were always written. Where a case is run in both argument orders, the swapped run mirrors the forward run **exactly**, so there is no input-order bias.

| Resolution | Variant | Reference score | Variant score | Margin (ref minus variant) | Runtime (one run) |
|------------|---------|-----------------|---------------|----------------------------|-------------------|
| 720p | mild (CRF 26) | 42.8 | 42.0 | +0.8 | 123 s |
| 720p | heavy (CRF 40), both orders | 42.8 | 41.1 | +1.7 | 122 s |
| 720p | soft | 42.8 | 41.7 | +1.1 | 126 s |
| 720p | banded (8-bit) | 42.8 | 43.7 | **-0.9 (see note)** | 130 s |
| 720p | frame drops | 42.8 | 35.1 | +7.7 | 131 s |
| 720p | lower resolution | 42.5 | 29.3 | +13.1 | 146 s |
| 1080p | heavy, both orders | 58.0 | 52.0 | +5.9 | 220 s |
| 1080p | soft | 58.0 | 45.4 | +12.6 | 259 s |
| 1080p | banded | 58.0 | 54.1 | +3.9 | 275 s |
| 1080p | frame drops | 58.0 | 49.8 | +8.2 | 267 s |
| 1080p | lower resolution | 48.5 | 33.1 | +15.4 | 283 s |
| 1440p | heavy, both orders | 59.5 | 54.8 | +4.8 | 404 s |
| 1440p | lower resolution | 52.8 | 33.0 | +19.8 | 417 s |
| 2160p | heavy, both orders | 65.1 | 52.0 | +13.1 | 1,098 s |
| 2160p | soft | 65.1 | 54.7 | +10.5 | 1,328 s |
| 2160p | lower resolution (mixed resolution), both orders | 65.1 | 57.4 | +7.7 | 813 s |

Other checks, all passing: HDR10 1080p heavy and soft and HDR10 2160p heavy (the HDR10 reference wins); a **4-video round-robin** ranks `ref (3.0 pts) > mild (2.0) > soft (1.0) > heavy (0.0)`; a 12 s clip with the default 120 s intro / credits skips; a 2 s clip with the default skips (the reference still wins); and file names with spaces, accents and symbols.

**How to read this honestly.**

* The margin **grows with resolution**: about +1 to +2 points at 720p, +4 to +6 at 1080p / 1440p and +8 to +13 at 2160p. The pixel metrics have more to measure at high resolution. At 720p the app barely separates CRF 16 from CRF 26 or 40, and those wins come from the stream-level tie-break (bit depth, then bitrate, confidence 0) more than from the pixel metrics.
* **720p banded is a policy win, not a measured one.** The posterised 8-bit copy scores *higher* (43.7 versus 42.8) because the banding and texture metrics respond weakly to quantisation steps in flat synthetic scenes. The two axis wins and the weighted score disagreed, so the decision engine reported the conflict, refused to call an analytical win, and let the bit-depth tie-break (10-bit beats 8-bit) pick the reference. That result is labelled `tie_break` with confidence 0 in the report. See *Known limitations*.
* These are **synthetic** clips with large flat areas. They prove that the pipeline behaves correctly and consistently (ordering, mirroring, finiteness, mixed resolutions, N-way). They are not a substitute for judging real films, and the absolute scores are not comparable between resolutions.

Reproduce: `set VC_RUN_E2E=1` and `python -m pytest tests\e2e -q -rA` (about an hour; the clips are generated once and cached). See [Opt-in end-to-end accuracy suite](#opt-in-end-to-end-accuracy-suite).

### Dolby Vision and HDR10+ (genuine streams)

The clips above cover SDR and plain HDR10. Dolby Vision and HDR10+ were validated separately with **genuine streams** built by `tools\make_hdr_format_clips.py` (`dovi_tool` writes the RPU, `hdr10plus_tool` the dynamic metadata): one 10-bit x265 encode of the same content at CRF 16 ("ref") and CRF 40 ("heavy"), with the **same elementary stream** labelled as HDR10, Dolby Vision 8.1, Dolby Vision 8.4 (HLG base), HDR10+, and with the metadata stripped. Clips of different formats therefore have **bit-identical pixels**, which isolates what the format rules do. 1080p x 6 s (plus a 2160p x 4 s DV pair), both argument orders.

**Result: 48 of 48 passed** (`tests\e2e\test_hdr_formats.py`, 28 minutes) and 14 of 14 in the quick profile suite (`tests\e2e\test_dv_profiles.py`, profiles 5 / 8.1 / 8.4 plus a container-signalled 7). Every run exited 0 with finite scores, and every pair gave the **same verdict in both orders**.

| Pair (identical pixels unless noted) | Result | Stage / confidence |
|---|---|---|
| DV 8.1 ref vs DV 8.1 heavy (also 2160p) | ref wins, scores 56.4 / 47.2 (2160p: 74.6 / 54.4) | `weighted_scoring`, high (95) |
| HDR10+ ref vs HDR10+ heavy | ref wins, 56.4 / 47.2 | `weighted_scoring`, high (95) |
| DV 8.1 vs HDR10 | **DV wins** | `tie_break`, confidence 0, `soft_preference` |
| HDR10+ vs HDR10 | **HDR10+ wins** | `tie_break`, confidence 0, `soft_preference` |
| DV 8.1 vs HDR10+ | **DV wins** | `tie_break`, confidence 0, `soft_preference` |
| DV 8.4 (HLG base) vs plain HLG | **DV wins** | `tie_break`, confidence 0, `soft_preference` |
| DV 8.1 **heavy** vs clean HDR10 | **clean HDR10 wins** (scores 44.7 vs 37.8) | `axis_scoring`: rule demoted, "pixel evidence favours the other video" |
| HDR10+ **heavy** vs clean HDR10 | **clean HDR10 wins** | same |
| DV 8.1 heavy vs clean HDR10+ | **clean HDR10+ wins** | same |
| DV **RPU stripped** vs genuine DV | genuine DV wins | `tie_break`; the stripped file is judged as HDR10 |
| DV **RPU stripped** vs HDR10 | tie (nothing to reward) | `tie_break`; warning "NOT Dolby Vision" |
| HDR10+ stripped / partial vs HDR10+ | no crash, finite scores | partial: tie; stripped is seen as plain HDR10 and loses the tie-break |

How to read it: **the format hierarchy decides only when the measured pixels are tied, it carries confidence 0, and it is labelled as a policy preference; it never overrides the picture.** Before the fixes in this release, a 184 kbps Dolby Vision encode beat a clean 10 Mbps HDR10 encode and the report showed it as 100.0 against 56.4.

**Profile classification** (`test_dv_profiles.py`, real RPUs from `dovi_tool generate`): profile **5** is reported as `5` with no base layer, **8.1** as an HDR10 base layer, **8.4** as an HLG base layer; level is read from the container. A profile-7 stream cannot be generated (see *Known limitations*), so profile 7 was tested only as a container-signalled case: the report flags that the container signals profile 7 while the RPU in the stream is profile 8.

<!-- end HDR formats -->

---

## Known limitations and roadmap

* **Dolby Vision coverage:** profiles 5, 8.1 and 8.4 were tested on streams generated with `dovi_tool`, and **profile 7 (MEL and FEL, dual layer) on real UHD Blu-ray remuxes** (Dune, Rush, Avatar: classification, RPU statistics, MaxCLL, report). The enhancement layer is never analysed (only the base layer plus the RPU), so the extra fidelity of a FEL remux is not measured; the FEL / MEL label depends on `dovi_tool`'s summary text. The profile-5 clips reuse the HDR10 base pixels (a real profile 5 base layer is IPT-PQ-c2), which is fine for classification but not a colour test. The DV "quality score" is computed from RPU statistics (scene count, dynamic trims, mastering display), not from pixels.
* **Dolby Atmos objects are not measured.** ffmpeg decodes only the 5.1 bed of an Atmos (E-AC-3 JOC / TrueHD Atmos) track, so two Atmos tracks are compared on their beds alone; the height / object layer cannot be judged by this tool.
* **Very short clips carry little evidence.** A 2-second clip gives the metrics only a handful of frames; the reference now wins that case (it did not before the motion-analyzer fix), but expect low confidence and small margins on clips this short.
* **HDR versus SDR approximations.** The common-domain mapping is a per-channel 8-bit table (no gamut mapping, no scene-adaptive tone curve) and assumes 203-nit reference white; the file's own peak (Dolby Vision RPU MaxCLL, or the static HDR10 MaxCLL that MediaInfo reports) is trusted only when the sampled frames corroborate it. **Dolby Vision profile 5** (IPT-PQ-c2, no standard base layer) cannot be measured correctly without a Dolby decoder, so against an SDR file the report says so and caps the confidence at 40 %. Treat HDR-versus-SDR margins as softer than same-format margins.
* **HDR10+ is recognised, not validated.** MediaInfo reads the HDR10+ (SMPTE ST 2094-40) metadata from the video stream itself, so a file whose metadata was stripped is correctly seen as plain HDR10 (verified). The app does not parse the payload, so it cannot tell a good HDR10+ implementation from a poor one (Dolby Vision, by contrast, gets a profile and quality analysis from its RPU).
* **Decision engine:** the P1.5 Dolby Vision hard rule leans on a heuristic profile bonus (profile 8 > 7 > 5). When the axis count and the weighted score disagree the verdict is now capped or decided by the stream-level tie-breaks (see "What changed"), but each axis still has equal weight in the *count*.
* **Small quality gaps at low resolution.** On the synthetic test clips the reference beat every degraded copy, but at 720p the margin between CRF 16 and CRF 26 / 40 is only about 1-2 score points, and those wins come from the bit-depth / bitrate tie-break (low confidence) more than from the pixel metrics. Reference-free metrics cannot tell film grain from noise, so a smoother, blurrier copy scores well on cleanliness. The margin grows with resolution (about +6 at 1080p, +13 at 2160p).
* **Posterised / banded video.** Quantisation steps in flat regions are counted as texture by `_calc_texture_retention`, so an 8-bit banded copy can win the texture axis, and the banding metric separates banded from smooth content only weakly on flat synthetic scenes. The 10-bit original still wins through the bit-depth tie-break. Improving these two metrics is the most valuable next accuracy step.
* **Sampling:** `smart_sampler` assumes a constant time offset between the files, so a PAL speed-up (23.976 versus 25 fps) drifts unless the content search succeeds; the fast VMAF mode seeks both files to the same absolute time and ignores alignment.
* **Remux planning:** frame-count measurement on a 4K MKV can take minutes and is not cancellable.
* **Release-name classification:** `Charlotte's.Web` is classed as WEB-DL (bare `web` token). The fake-Dolby-Vision check in `axis_scoring` is dormant (it needs peak brightness).
* **Short clips:** clips under ~4 minutes fall back to a central 80 % window with the default 120 s skips (pass `--skip-intro 0 --skip-credits 0` for the whole clip).
* **Legacy path:** `MovieVideoComparator.analyze_video` is unused by the CLI and GUI; its temporal grain still uses non-consecutive frames.
* **Pure test-pattern content is not a valid accuracy test.** One ad-hoc pair made from `ffmpeg testsrc2` (almost flat colour bars, 8-bit H.264, CRF 16 versus CRF 38) was won by the CRF 38 clip at medium confidence in default mode (denoising flagged, texture axis disabled for lack of signal), while the E2E suite (grain, fractal, bars, ramps; 720p to 2160p) passes. Not investigated further; judge the tool on real footage or the E2E clips.
* **Single-file installer:** needs internet for the packages (only the Python installer and the CUDA OpenCV wheel are bundled), the `.exe` is not code-signed (SmartScreen warns once), the bundled OpenCV wheel is `cp311` / compute capability >= 8.6 only (other GPUs get the standard OpenCV automatically), RTX 50 series gets the CPU profile because the pinned cu126 PyTorch has no Blackwell kernels, and `/DEV=1` can end with a `WinError 448` in pytest's temp cleanup after all tests passed (run the suite from a normal terminal).
* **Platform:** the installer is Windows-only. A machine without an NVIDIA GPU is supported through the CPU profile only (verified); the neural metrics need the GPU profile. Python 3.10 / 3.12 installs and `cupy-cuda12x[ctk]` (no system toolkit) are untested. The OpenCV CUDA wheel is verified on one GPU only (RTX 3050 Ti, compute capability 8.6).
* **Legacy documentation:** `DOCUMENTATION.md` and `ENHANCED_COMPARATOR_DOCUMENTATION.md` predate this release and are kept as background only.
* **Roadmap ideas:** a GPU-resident rewrite of `gpu_accelerator.py` (upload once, reduce on the GPU) would make the OpenCV CUDA build worthwhile (about 2x over a tuned CPU at 4K); gain NVDEC support by rebuilding OpenCV with the Video Codec SDK (only useful if the app starts decoding through `cv2`).

---

## License and credits

Proprietary - see repository owner. Author: Naman Shrimal (see `pyproject.toml`).

Built on OpenCV, NumPy, SciPy, scikit-image, PyTorch, pyiqa, OpenAI CLIP, CuPy, FFmpeg and libvmaf, MediaInfo, FastAPI and libtorrent. This repository continues [4K-Videolyzer](https://github.com/Namans12/4K-Videolyzer).
