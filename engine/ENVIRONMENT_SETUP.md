# Environment Setup (authoritative)

> This file is the deep-dive companion of the project **[README](README.md)**, which contains the
> complete step-by-step guide (prerequisites, install, moving to a new PC, usage, troubleshooting).

> **Even simpler:** `installer\output\VideoComparator-Setup.exe` (README, *Single-file installer*) performs
> everything below - a private Python 3.11, this exact pip-only environment, ffmpeg with libvmaf, dovi_tool and
> the bundled CUDA OpenCV - from one double-click. This file documents what it (and `setup\setup_windows.ps1`) does.

How to build a working Python environment for the 4K Video Comparator on a **new
Windows 11 machine** - from nothing to a verified install. Everything marked
**[verified]** was actually executed from a brand-new environment on the reference
machine (Windows 11, RTX 3050 Ti Laptop, driver 596/617, CUDA 12.6, Python 3.11.16).
Anything marked **[unverified]** is documented from knowledge but not exercised.

- [1. TL;DR](#1-tldr)
- [2. Prerequisites](#2-prerequisites)
- [3. Install profiles](#3-install-profiles)
- [4. Exact commands (script and manual)](#4-exact-commands)
- [5. OpenCV rules](#5-opencv-rules)
- [6. Why pip-only: the conda / MKL / libiomp5md DLL clash](#6-why-pip-only)
- [7. Verifying an install](#7-verifying-an-install)
- [8. Launching the app](#8-launching-the-app)
- [9. Troubleshooting table](#9-troubleshooting)
- [10. File map](#10-file-map)

---

## 1. TL;DR

```bat
:: from the project root, in a normal (NOT conda-activated) terminal
setup\setup_windows.bat -Gpu -Neural -Server -Dev
setup\run_gui.bat
```

That builds `.\.venv` (pip-only, Python 3.11), installs the full stack, forces exactly
one OpenCV, and runs the verification suite. Re-running is safe (idempotent).

Golden rules:

1. **One environment = one Python 3.11 interpreter + pip wheels only.** No conda
   packages (conda may supply the *interpreter* only).
2. **Exactly one `cv2` distribution** (see [section 5](#5-opencv-rules)).
3. **Install order: core -> GPU (torch cu126, cupy) -> neural (pyiqa...) -> re-enforce OpenCV.**
4. **ffmpeg must be a full build with `libvmaf`** (see [section 2](#2-prerequisites)).

---

## 2. Prerequisites

| # | Component | Needed for | Version / notes | Where to get it |
|---|-----------|-----------|-----------------|-----------------|
| 1 | **Windows 10/11 x64** | all | PowerShell 5.1+ (built in) | - |
| 2 | **Python 3.11 (64-bit)** with tcl/tk | all | The only verified version (lock file is `cp311`). 3.10/3.12 are tolerated with a warning. Tick **tcl/tk and IDLE** (needed by the GUI). Do **not** use the Microsoft Store build. | <https://www.python.org/downloads/release/python-3119/> or `winget install -e --id Python.Python.3.11`. A python-only conda env also works (`conda create -p <dir> python=3.11`, nothing else). |
| 3 | **ffmpeg + ffprobe, FULL build with `libvmaf`** | all (VMAF, decoding, remux plans) | Needs the `libvmaf` filter. For GPU decode also `-hwaccels` containing `cuda`. Essentials/minimal builds and conda's ffmpeg **lack libvmaf**. | BtbN **gpl-shared** (libvmaf + CUDA/NVDEC, the reference build): <https://github.com/BtbN/FFmpeg-Builds/releases> -> `ffmpeg-master-latest-win64-gpl-shared.zip`, extract to `C:\ffmpeg-master-latest-win64-gpl-shared` (the app auto-discovers this path). Alternative: `winget install -e --id Gyan.FFmpeg` (full build, libvmaf yes, no NVDEC guarantee). Add `...\bin` to PATH. |
| 4 | **NVIDIA driver** | GPU / Neural | Must support CUDA >= 12.6 (driver >= 560). Check `nvidia-smi` ("CUDA Version: 12.6+"). | <https://www.nvidia.com/Download/index.aspx> |
| 5 | **CUDA Toolkit 12.6** | CuPy (NVRTC/cuBLAS); OpenCV-CUDA build | torch does **not** need it (the wheel bundles the CUDA runtime). CuPy needs a 12.x toolkit *or* `pip install "cupy-cuda12x[ctk]"` **[unverified]**. | <https://developer.nvidia.com/cuda-12-6-0-download-archive> |
| 6 | **cuDNN 9** | OpenCV-CUDA build only | torch wheels bundle their own cuDNN - do not rely on a system one for torch. | <https://developer.nvidia.com/cudnn-downloads> |
| 7 | **VS 2022 Build Tools (C++ workload)** | **only** if you *build* OpenCV with CUDA yourself | MSVC 14.4x, Windows SDK, CMake, Ninja. Not needed to *use* a prebuilt wheel. | <https://visualstudio.microsoft.com/downloads/> (Build Tools for Visual Studio 2022) |
| 8 | **MediaInfo CLI** | optional | `pymediainfo` ships its own `MediaInfo.dll`; the CLI is a convenience. | <https://mediaarea.net/en/MediaInfo/Download/Windows> |
| 9 | **Windows long paths** | recommended | Avoids `No such file` errors on deep `site-packages` paths. Admin PowerShell: `New-ItemProperty -Path 'HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem' -Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force`, reboot. | - |
| 10 | **Free disk: >= 9 GB (installer minimum for `-Gpu`), ~12 GB comfortable** | GPU / Neural | torch+CUDA ~5 GB installed; pip unpacks the 2.5 GB torch wheel into `%TEMP%` and caches it; model downloads come on top. The CPU-only profile needs ~2 GB. | - |

The installer checks all of this and prints an actionable message for anything missing.
Missing ffmpeg/MediaInfo/long-paths are **warnings** (pip install still succeeds);
a missing Python 3.11, missing NVIDIA driver (with `-Gpu`), or a conda-forge-numpy
interpreter **stops** the run.

---

## 3. Install profiles

| Profile | Files installed | Result |
|---------|-----------------|--------|
| **CPU-only core** | `requirements.txt` | CLI + GUI comparison on CPU (opencv-contrib, numpy, scipy, scikit-image, pillow, imagehash, pyyaml, pymediainfo, requests). No torch. Neural metrics, MS-SSIM, CuPy GPU paths and CLIP are skipped gracefully. |
| **GPU** | core + `requirements-gpu.txt` | + torch/torchvision `2.11.0+cu126` / `0.26.0+cu126` and `cupy-cuda12x`. |
| **GPU + Neural** (reference setup) | core + gpu + `requirements-neural.txt` | + `pyiqa`, `pytorch-msssim`, `openai-clip` (+ftfy, regex) and the ~60 transitive packages pyiqa pulls. |
| optional **Server** | `requirements-server.txt` | fastapi, uvicorn, pydantic, python-multipart, requests, libtorrent. |
| optional **Dev** | `requirements-dev.txt` | pytest, pytest-cov, pefile. |

Deliberately **not** dependencies: `matplotlib`/`seaborn` (never imported) and `colormath`
(replaced by scikit-image CIEDE2000).

`requirements-lock-py311-win.txt` is the exact `pip freeze` of the verified
GPU+Neural+Server+Dev environment (see [4.3](#43-exact-reproduction-lock-file)).

---

## 4. Exact commands

### 4.1 One-shot script (recommended)

```bat
setup\setup_windows.bat                                  :: CPU core
setup\setup_windows.bat -Gpu                             :: + torch cu126 + cupy
setup\setup_windows.bat -Gpu -Neural -Server -Dev        :: everything (reference setup)
setup\setup_windows.bat -Gpu -Neural -OpenCVWheel C:\opencv_build\wheelhouse\opencv_cuda-4.10.0+...-cp311-cp311-win_amd64.whl
setup\setup_windows.bat -DryRun -Gpu -Neural             :: only checks + print what would run
```

Parameters (`setup\setup_windows.ps1`): `-EnvPath <dir>` (default `.\.venv`),
`-CondaEnvName <name>`, `-Python <python.exe>`, `-Gpu`, `-Neural` (implies `-Gpu`),
`-Server`, `-Dev`, `-OpenCVWheel <whl>`, `-Recreate`, `-DryRun`.

What it does, in order: prerequisite checks -> create env (pip-only) -> upgrade
pip/setuptools/wheel -> core -> extras (gpu -> neural -> server -> dev) -> **enforce
OpenCV** -> `setup\verify_env.py` + `pip check` + `check_installation.py` (+ `pytest tests -q`
with `-Dev`) -> summary. Interpreter discovery: `-Python`, `py -3.11`, standard install
dirs, `python` on PATH, finally a clean python-only conda interpreter. It **refuses**
an interpreter/env that contains conda-forge numpy/MKL.

PowerShell directly (same thing):
`powershell -ExecutionPolicy Bypass -File setup\setup_windows.ps1 -Gpu -Neural`.

### 4.2 Manual equivalent (what the script does)

```bat
:: 0. interpreter: python.org 3.11 (or a python-only conda env)
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel

:: 1. core
.venv\Scripts\python.exe -m pip install -r requirements.txt

:: 2. GPU stack (CUDA 12.6 wheels from the PyTorch index; versions are pinned)
.venv\Scripts\python.exe -m pip install -r requirements-gpu.txt

:: 3. neural stack  (pyiqa REPLACES cv2 with opencv-python-headless -> step 4 is mandatory)
.venv\Scripts\python.exe -m pip install -r requirements-neural.txt

:: 4. enforce exactly ONE OpenCV (contrib build)
.venv\Scripts\python.exe -m pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python-headless opencv-contrib-python
.venv\Scripts\python.exe -m pip install --no-deps --force-reinstall "opencv-contrib-python>=4.8.0,<5"
::    ...or the CUDA build:
::    .venv\Scripts\python.exe -m pip install --no-deps --force-reinstall C:\opencv_build\wheelhouse\opencv_cuda-...whl

:: 5. optional
.venv\Scripts\python.exe -m pip install -r requirements-server.txt
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt

:: 6. verify
.venv\Scripts\python.exe setup\verify_env.py --gpu --neural --server
.venv\Scripts\python.exe check_installation.py
.venv\Scripts\python.exe -m pytest tests -q
```

`pip install -e .` also works (`pyproject.toml` lists every top-level module plus the
`server` and `rl` packages) but is **not required**: the app runs from the checkout.
Pip extras (`.[gpu]`, `.[neural]`, `.[server]`, `.[dev]`) mirror the requirement files,
but extras cannot carry the CUDA index URL - use the `requirements-*.txt` files for GPU on Windows.

### 4.3 Exact reproduction (lock file)

```bat
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip wheel "setuptools>=61,<82"
.venv\Scripts\python.exe -m pip install --no-deps -r requirements-lock-py311-win.txt
.venv\Scripts\python.exe setup\verify_env.py --gpu --neural --server
```

The lock file is a plain `pip freeze` (Windows + CPython 3.11 + CUDA 12.6 wheels; it carries the
`--extra-index-url` line) of the verified GPU+Neural+Server+Dev environment, **installed with
`--no-deps`** so pip does not pull `opencv-python(-headless)` (declared by pyiqa/facexlib) on top of the
locked `opencv-contrib-python`. **[verified]** installing it into an empty venv reproduces the identical
`pip freeze`. Use the ranged `requirements*.txt` files for normal installs and the lock for "identical to the
reference machine". For the CUDA OpenCV: install the lock, then `pip uninstall -y opencv-contrib-python`
and `pip install --no-deps <opencv_cuda wheel>`.

---

## 5. OpenCV rules

1. **There can be only one.** `opencv-python`, `opencv-python-headless`,
   `opencv-contrib-python`, `opencv-contrib-python-headless` and the custom CUDA wheel all
   install the same top-level `cv2/` directory. Installing a second one silently
   overwrites files of the first; uninstalling either one deletes files the other
   still needs (a half-broken `cv2`). Check with
   `python -m pip list | findstr /i opencv` - there must be exactly one line.
2. **The app needs the contrib modules.** `cv2.quality.QualityBRISQUE_compute` (BRISQUE,
   models in `models\brisque_*.yml`) and `cv2.quality.QualitySSIM_compute` live in
   `opencv_contrib`. Plain `opencv-python(-headless)` therefore breaks NR-IQA/SSIM paths.
3. **`pyiqa` is the trap.** It depends on `opencv-python-headless`, so installing the
   neural extra *after* contrib (or the CUDA wheel) replaces your `cv2` with the headless,
   quality-less CPU build. The installer fixes this in step 6 every run: uninstall all
   conflicting OpenCV packages, then `pip install --no-deps --force-reinstall` the one wanted.
   Always reinstall OpenCV **last**, and always with `--no-deps`.
4. **CPU vs CUDA OpenCV.** Default = `opencv-contrib-python` (CPU; GPU filters in
   `gpu_accelerator.py` fall back to CPU/CuPy/torch). For `cv2.cuda.*` and `cv2.cudacodec`
   you need the custom-built wheel (OpenCV 4.10 + contrib + CUDA 12.6 + cuDNN, sm_86):
   build/package/verify instructions are in **`tools/opencv_cuda/README_OPENCV_CUDA.md`**.
   To switch an existing env:
   ```bat
   setup\setup_windows.bat -Gpu -Neural -OpenCVWheel C:\opencv_build\wheelhouse\opencv_cuda-...whl
   ```
   Re-running the script *without* `-OpenCVWheel` keeps an already-installed custom CUDA
   build and just removes stray standard OpenCV wheels (and warns that its files may need
   reinstalling).
5. Never `conda install opencv` into the same environment.

---

## 6. Why pip-only

**Symptom:** `import numpy; import torch` (or `cv2` / `scipy` before `torch`) fails with

```
OSError: [WinError 127] The specified procedure could not be found. Error loading
"...\torch\lib\shm.dll" or one of its dependencies.
```

**Cause:** conda-forge's numpy is built on **MKL**, which puts `libiomp5md.dll` (Intel
OpenMP runtime) - and conda also drops cuDNN 9 DLLs - into `<env>\Library\bin`. The pip
`torch` wheel ships its *own* `libiomp5md.dll` and cuDNN in `torch\lib`. Windows keeps one
`libiomp5md.dll` per process: whichever copy is loaded first wins, and torch only works
if its own copy (and matching cuDNN) loads first. Any module imported earlier that pulls
in conda's copy (numpy, scipy, cv2) breaks torch. A conda interpreter that is *not
activated* additionally cannot find its own DLLs at all.

**Fix (this project):**

* The environment is a plain `python -m venv` on top of a python.org (or python-only conda)
  3.11. **Every package is a pip wheel.** The pip numpy wheel bundles OpenBLAS - no
  `libiomp5md.dll` exists besides torch's, so import order no longer matters.
  **[verified]** both `numpy -> cv2 -> scipy -> torch` and `torch -> numpy -> cv2 -> scipy` pass.
* `setup_windows.ps1` refuses interpreters/envs containing `conda-meta\numpy-*.json` or
  `Library\bin\libiomp5md.dll`, strips an active conda env from `PATH`, and uses `pip` for
  every package.
* Defence in depth: the code imports `runtime_bootstrap` first in every entry point (it
  imports torch before numpy/cv2/scipy and adds DLL directories if needed).
* If you *must* use conda, use a **python-only** env (`conda create -n vc python=3.11`),
  `pip install` everything, and run via `conda activate vc` (or `setup\run_gui.bat`, which
  reproduces activation for conda-kind envs). Never `conda install numpy/scipy/opencv/pytorch` there.

Related trap: pip `opencv-*`, conda `opencv`, and the custom CUDA build in one env
(three OpenCVs shadowing each other) - see [section 5](#5-opencv-rules).

---

## 7. Verifying an install

```bat
.venv\Scripts\python.exe setup\verify_env.py --gpu --neural --server
.venv\Scripts\python.exe check_installation.py
.venv\Scripts\python.exe -m pytest tests -q
```

`verify_env.py` checks: Python/tkinter, core imports + CIEDE2000, exactly one OpenCV
distribution with `cv2.quality`, **both import orders with torch**, `torch.cuda.is_available()`,
cupy kernel, pyiqa / pytorch-msssim / clip, server packages. Exit code 0 = all requested
checks passed. Tests that need torch, CUDA, ffmpeg-libvmaf or the opt-in e2e suite
(`VC_RUN_E2E=1`) skip rather than fail.

---

### What was actually verified (reference machine, from brand-new environments)

| Environment | Command | Result |
|-------------|---------|--------|
| `vc-fresh` (venv on a python-only conda 3.11.16) | `setup_windows.ps1 -Gpu -Neural -Server -Dev` | `verify_env.py` PASS; both import orders OK (`numpy->cv2->scipy->torch` and `torch->...`), `torch 2.11.0+cu126`, `cuda=True`; cupy 14.2.0 OK; pyiqa 0.1.16, pytorch-msssim 1.0.0, openai-clip 1.0.1 OK; `check_installation.py` PASS; pytest all passed (24 e2e skipped) |
| `vc-core` (core + dev only) | `setup_windows.ps1 -Dev` | PASS; 389 passed, 46 skipped (torch/CLIP/MS-SSIM/CUDA/server/e2e tests skip, none fail) |
| `vc-lock` | `pip install --no-deps -r requirements-lock-py311-win.txt` | `pip freeze` identical to the lock; `verify_env.py` PASS |
| `vc-lock` + CUDA OpenCV | `setup_windows.ps1 -Gpu -Neural -Server -OpenCVWheel ...opencv_cuda-4.10.0+cu126.sm86-cp311-cp311-win_amd64.whl` | one OpenCV (`opencv-cuda`), `cv2.quality=True`, `cv2.cuda` devices = 1; re-run without `-OpenCVWheel` reuses the remembered wheel; 575 passed, 24 skipped |
| idempotency | re-run on an existing env | pyiqa re-installs `opencv-python(-headless)` every time, step 6 removes them and reinstalls contrib; end state identical |

Not verified: Python 3.10/3.12 installs, `cupy-cuda12x[ctk]` (no system toolkit), a machine without
an NVIDIA GPU (`-Gpu` refuses without `nvidia-smi`; the CPU profile was verified), building OpenCV from source
(see `tools/opencv_cuda/README_OPENCV_CUDA.md`), Linux/macOS (CI covers the CPU core on ubuntu).

`pip check` always lists `pyiqa ... requires opencv-python-headless` and `facexlib ... requires opencv-python`:
this is **expected** - `cv2` is intentionally provided by `opencv-contrib-python` (or the CUDA wheel).
The installer filters exactly those lines and fails on anything else.

---

## 8. Launching the app

| Script | What it does |
|--------|--------------|
| `setup\run_gui.bat` / `setup\run_gui.ps1` | Starts `video_comparator_gui.py` with the env's Python (resolution: `%VC_ENV%` -> `setup\env.path` written by the installer -> `.venv`). |
| `setup\run_cli.bat a.mkv b.mkv [--fast]` | Runs `video_comparator.py` from your current directory. |

A venv needs no activation. A conda-kind env gets its `Library\bin` etc. put on `PATH`
(what `conda activate` does) by the launchers.

---

## 9. Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| `OSError: [WinError 127] ... torch\lib\shm.dll` on `import torch` | conda-forge numpy (MKL `libiomp5md.dll`) / conda cuDNN loaded before torch's copies | Use the pip-only venv ([section 6](#6-why-pip-only)); `setup_windows.bat -Recreate -Gpu`. Quick workaround in a broken env: `import torch` before numpy/cv2/scipy (done by `runtime_bootstrap`). |
| `import torch` OK but `torch.cuda.is_available()` is `False` | CPU torch wheel from PyPI installed (no `+cu126`), or driver too old | `pip install -r requirements-gpu.txt --force-reinstall --no-deps torch torchvision` from the cu126 index; `python -c "import torch;print(torch.__version__)"` must show `+cu126`. Driver must report CUDA >= 12.6 in `nvidia-smi`. |
| `AttributeError: module 'cv2' has no attribute 'quality'` / BRISQUE or SSIM skipped | headless/plain OpenCV replaced contrib (usually by `pip install pyiqa`) | Re-run `setup_windows.bat` (step 6) or the manual step 4 of [4.2](#42-manual-equivalent-what-the-script-does). |
| `cv2.cuda.getCudaEnabledDeviceCount()` is 0 / no `cv2.cuda` | CPU OpenCV in use | Expected with the default build. Install the CUDA wheel: `-OpenCVWheel` ([section 5](#5-opencv-rules)). |
| `pip list` shows 2-4 `opencv-*` packages; weird `ImportError: cannot import name ... from cv2` | Multiple OpenCV distributions clobbering `cv2/` | Uninstall all, reinstall one with `--no-deps --force-reinstall` ([section 5](#5-opencv-rules)). |
| `ERROR: ... [WinError 32] The process cannot access the file ... pip-unpack-*torch*.whl` | Antivirus real-time scan locks the multi-GB torch wheel while pip unpacks it **[verified: occurred once on the reference machine]** | Retry (the script retries 3x; pip cache makes retries cheap); or exclude `%TEMP%` and the env folder from Defender scanning during install. |
| `PermissionError: ... miniconda3\pkgs\cache\*.tmp` when running `conda create` | Machine-wide Miniconda; the shared package cache is read-only for your user **[verified]** | `set CONDA_PKGS_DIRS=%LOCALAPPDATA%\VideoComparator\conda-pkgs` (the script does this automatically). |
| `conda create` fails with `CondaValueError ... non-default solver backend (libmamba) but it was not recognized` | `CONDA_NO_PLUGINS=true` set while the config selects libmamba **[verified]** | Do not set `CONDA_NO_PLUGINS`. |
| Running `<conda env>\python.exe` directly: `ImportError: DLL load failed` (ssl, tkinter, numpy...) | Conda Python without activation cannot find `Library\bin` | `conda activate`, use a venv on top of it, or use the `setup\run_*` launchers (they prepend the env dirs for conda-kind envs). |
| Script refuses: "conda-forge numpy/MKL" | Chosen env/interpreter lives in a conda env that has numpy installed | Use python.org 3.11, or a python-only conda env (`conda create -p <dir> python=3.11` and nothing else). |
| `ModuleNotFoundError: No module named 'tkinter'` / GUI will not start | Python installed without tcl/tk | Re-run the python.org installer -> Modify -> tick **tcl/tk and IDLE**. Not Microsoft-Store Python. |
| `_tkinter.TclError: Can't find a usable init.tcl` | Raw `python.exe` of an *installer-packaged* Python without `TCL_LIBRARY`/`TK_LIBRARY` | Use `setup\run_gui.bat`; or set `TCL_LIBRARY=<python>\tcl\tcl8.6`, `TK_LIBRARY=<python>\tcl\tk8.6`. |
| `VMAF`/`libvmaf` missing: report says VMAF unavailable; `ffmpeg -filters` lacks `libvmaf` | Essentials/minimal ffmpeg or conda ffmpeg on PATH ahead of the full build | Install BtbN gpl-shared or Gyan FULL build, put its `bin` **first** on PATH (the app also probes `C:\ffmpeg-master-latest-win64-gpl-shared\bin`, `C:\ffmpeg\bin`, `C:\Program Files\ffmpeg\bin`). |
| GPU decode not used / `hwaccel cuda` missing | ffmpeg build without CUDA/NVDEC | Use BtbN gpl-shared. Not fatal (CPU decode). |
| `UnicodeEncodeError` printing check marks in `check_installation.py` | Legacy cp1252 console | `set PYTHONUTF8=1` (the installer and launchers set it). |
| `ImportError: DLL load failed ... cupy` / `CUDA_PATH is not set` / NVRTC errors | No CUDA 12.x toolkit for CuPy | Install CUDA Toolkit 12.6, or `pip install "cupy-cuda12x[ctk]"` **[unverified]**; reopen the terminal so `CUDA_PATH` is visible. |
| `pip install libtorrent` finds no matching distribution | No wheel for this Python/platform (PyPI ships win cp3.9-3.12 only) | Skip it: the server works without torrent streaming. `requirements-server.txt` marks it Windows/<3.13 only. |
| `ModuleNotFoundError: No module named 'clip'` | `openai-clip` not installed (or you installed the unrelated `clip` PyPI package) | `pip install openai-clip` (the code also accepts `open-clip-torch>=2.24,<4`; install only one). |
| `ModuleNotFoundError: pytorch_msssim` | Neural extra not installed | `pip install -r requirements-neural.txt` then re-enforce OpenCV. |
| pip resolves `torch` to the CPU build when installing `pyiqa` first | torch not preinstalled, so pip pulls torch from PyPI | Always install `requirements-gpu.txt` **before** `requirements-neural.txt` (the neural file `-r`-includes the GPU one). |
| `pip install -r requirements-gpu.txt` fetches nothing / "No matching distribution for torch==2.11.0+cu126" | Index unreachable (proxy/firewall) or Python is not 3.11/x64 | `pip download torch==2.11.0+cu126 --index-url https://download.pytorch.org/whl/cu126` to test connectivity; verify Python is 3.11 64-bit. |
| `No such file or directory` on a very long path during install | Windows MAX_PATH | Enable long paths ([section 2](#2-prerequisites), row 9) or use a short `-EnvPath` such as `C:\vc\.venv`. |
| `ERROR: Could not install packages due to an OSError: [Errno 28] No space left on device` | System drive full: pip unpacks the ~2.5 GB torch wheel into `%TEMP%` and caches it **[verified: C: had 0.6 GB free]** | Free space (need ~9 GB for `-Gpu`), or run with `set TEMP=D:\tmp`, `set TMP=D:\tmp`, `set PIP_CACHE_DIR=D:\pipcache` and `-EnvPath D:\vc\.venv`. The installer checks free space first and stops with this advice. |
| After re-running setup the custom CUDA `cv2` is broken (`module 'cv2' has no attribute '__version__'`) | pip installed `opencv-python(-headless)` (pyiqa/facexlib deps) over the custom build's `cv2/` and the cleanup deleted its files **[verified]** | Re-run with `-OpenCVWheel <wheel>`. The installer remembers the wheel (`<env>\video_comparator_opencv_wheel.txt`) and reuses it automatically on later runs. |
| `pip check` prints `pyiqa requires opencv-python-headless` / `facexlib requires opencv-python` | Intentional: cv2 comes from contrib / the CUDA wheel | Ignore (the installer does). |
| `UserWarning: pkg_resources is deprecated` when importing `clip` | openai-clip uses `pkg_resources` | Harmless; keep `setuptools<82` (pinned in `requirements-neural.txt`; setuptools 82 removes `pkg_resources` and breaks `import clip`). |
| `.bat` launcher says "Python environment not found" | `setup\env.path` missing/stale (env moved or deleted) | Re-run `setup\setup_windows.bat`, or set `VC_ENV=<env dir>`. |
| Running a script prompts "execution of scripts is disabled" | PowerShell ExecutionPolicy | Use `setup\setup_windows.bat` (bypasses for that run only) or `powershell -ExecutionPolicy Bypass -File ...`. |
| New terminal still does not find ffmpeg after editing PATH | PATH read at process start | Open a **new** terminal. |
| pytest: `tests\...` fail with `ModuleNotFoundError: video_comparator_gui` / tkinter on a headless box | No Tk | Those tests use `importorskip`; install tcl/tk or ignore the skips. |

---

## 10. File map

| File | Purpose |
|------|---------|
| `requirements.txt` | Core (CPU) dependencies, ranged |
| `requirements-gpu.txt` | torch/torchvision cu126 (pinned) + cupy-cuda12x |
| `requirements-neural.txt` | pyiqa, pytorch-msssim, openai-clip (+ftfy, regex); includes the GPU file |
| `requirements-server.txt` | fastapi, uvicorn, pydantic, requests, python-multipart, libtorrent |
| `requirements-dev.txt` | pytest, pytest-cov, pefile |
| `requirements-lock-py311-win.txt` | exact `pip freeze` of the verified GPU+Neural+Server+Dev env |
| `pyproject.toml` | package metadata; extras mirror the requirement files |
| `setup/setup_windows.ps1` / `.bat` | one-shot installer / wrapper |
| `setup/verify_env.py` | environment verifier (import orders, OpenCV, extras) |
| `setup/run_gui.ps1`, `run_gui.bat`, `run_cli.bat`, `_env.bat` | launchers |
| `setup/env.path` | written by the installer (python/kind/prefix); machine-specific, git-ignored |
| `<env>\video_comparator_opencv_wheel.txt` | remembers the CUDA OpenCV wheel path so re-runs keep it |
| `check_installation.py` | project-level dependency + ffmpeg check |
| `.github/workflows/test.yml` | CI: core + dev only, ubuntu/windows x py3.10-3.12 |
| `tools/opencv_cuda/README_OPENCV_CUDA.md` | building / installing the CUDA OpenCV wheel |
