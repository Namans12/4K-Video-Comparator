# OpenCV + CUDA for the video-quality app (Windows)

Everything for carrying the custom CUDA build of OpenCV to a new machine.

| File | What it is |
|---|---|
| `package_wheel.py` | Turns a finished OpenCV build tree into a self-contained, pip-installable wheel (`opencv-cuda`). Stdlib only. |
| `verify_opencv_cuda.py` | Standalone verifier / benchmark. Fails loudly when a pip `opencv-python*` package has clobbered the CUDA build. |
| `build_opencv_cuda.ps1` | Rebuild from scratch on a new machine (prereq checks -> clone -> CMake -> build -> wheel). Has `-DryRun`. |
| `C:\opencv_build\wheelhouse\opencv_cuda-4.10.0+cu126.sm86-cp311-cp311-win_amd64.whl` | The wheel built from the old machine's tree (~100 MB). **Copy this file to the new PC.** |

Build facts: OpenCV 4.10.0 + opencv_contrib, MSVC 2022, CUDA 12.6, cuDNN 9, CUDA arch `sm_86` (SASS) + `compute_86` (PTX),
`CUDA_FAST_MATH`, FFmpeg backend, no `opencv_world`, Python 3.11 bindings built against NumPy 2.x headers.
**NVDEC (`cv2.cudacodec.createVideoReader`) is NOT compiled in** - the old build had no NVIDIA Video Codec SDK headers, so it
raises `The called functionality is disabled for current build`. The app already falls back to CPU/ffmpeg decode.

---

## Path A - reuse the wheel (5 minutes)

Requirements on the new machine (all of them, or `import cv2` fails):

1. Windows 10/11 x64 and **Python 3.11 x64** (the wheel is `cp311`).
2. NVIDIA driver >= 560 (CUDA 12.6 era; anything that reports CUDA 12.6 or newer in `nvidia-smi`).
3. **CUDA Toolkit 12.x** (provides `cublas64_12.dll`, `cufft64_11.dll`, `nppc64_12.dll`, ...). Any 12.x works; 13.x does not (different DLL names).
   No toolkit? `pip install nvidia-cublas-cu12 nvidia-cufft-cu12 nvidia-npp-cu12 nvidia-cudnn-cu12` also works - the wheel's loader looks in `site-packages\nvidia\*\bin`.
4. **cuDNN 9.x for CUDA 12** (`cudnn64_9.dll`; installer puts it in `C:\Program Files\NVIDIA\CUDNN\v9.x\bin\12.x`).
5. Microsoft Visual C++ 2015-2022 x64 redistributable.

```powershell
py -3.11 -m venv C:\venvs\app            # or use your existing 3.11 environment
C:\venvs\app\Scripts\python -m pip install numpy
# 1. install your other requirements FIRST (pyiqa, torch, ...), without letting them bring OpenCV:
#      pip install pyiqa --no-deps       (then its other deps by hand), or just install everything and then:
# 2. remove every pip OpenCV that owns cv2/ ...
C:\venvs\app\Scripts\python -m pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless
# 3. ... and install the CUDA wheel LAST
C:\venvs\app\Scripts\python -m pip install --force-reinstall --no-deps "opencv_cuda-4.10.0+cu126.sm86-cp311-cp311-win_amd64.whl"
# 4. check
C:\venvs\app\Scripts\python "tools\opencv_cuda\verify_opencv_cuda.py"            # add --bench for the CPU-vs-GPU table
```

The wheel is relocatable: `cv2/` contains the `.pyd`, all 65 `opencv_*.dll`, and a loader (`cv2/_dll_dirs.py`) that adds
`%CUDA_PATH%\bin`, the cuDNN `bin\12.*` folder, `site-packages\nvidia\*\bin` and `%OPENCV_CUDA_DLL_DIRS%` to the DLL search path.
`OPENCV_CUDA_DEBUG=1` prints the folders it used. Side effect to know about: like the stock OpenCV loader, those folders are
also prepended to `PATH` of the Python process.

## Path B - rebuild (1-2 h, ~35 GB) - needed for a GPU older than compute capability 8.6, other Python versions, or NVDEC

Install: Visual Studio 2022 ("Desktop development with C++"), CMake >= 3.26, Git, CUDA Toolkit 12.6, cuDNN 9 (optional for this app),
and a **python.org Python** with `pip install numpy` (avoid a conda env with conda numpy: MKL / `libiomp5md.dll` clash).
Optional: unpack the [NVIDIA Video Codec SDK](https://developer.nvidia.com/video-codec-sdk) to enable NVDEC/NVENC.

```powershell
# check only - changes nothing, prints the exact cmake commands
.\build_opencv_cuda.ps1 -PythonExe C:\Python311\python.exe -DryRun

# real build; GPU architecture is auto-detected with nvidia-smi
.\build_opencv_cuda.ps1 -PythonExe C:\Python311\python.exe

# multiple GPU generations in one build, with NVDEC (run from an ELEVATED shell: headers are copied into the CUDA folder)
.\build_opencv_cuda.ps1 -PythonExe C:\Python311\python.exe -CudaArch "7.5;8.6" -VideoCodecSdk C:\NVIDIA\Video_Codec_SDK_12.2.72
```

Parameters: `-OpenCVVersion` (4.10.0), `-WorkDir` (C:\opencv_build), `-PythonExe` (required), `-CudaArch`, `-Jobs`, `-CudaPath`, `-CudnnRoot`,
`-VideoCodecSdk`, `-RequireCudnn`, `-RequireNvdec`, `-CleanBuild`, `-SkipWheel`, `-AllowUnsupportedCompiler`, `-ExtraCMakeArgs`, `-Force`.
Output: `<WorkDir>\wheelhouse\opencv_cuda-<ver>+cu<CUDA>.sm<arch>-cp3XX-cp3XX-win_amd64.whl`, log in `<WorkDir>\build_opencv_cuda.log`.
Known traps the script handles/warns about: a 0-byte `C:\Windows\System32\cmake` file that shadows the real `cmake.exe` in PowerShell;
CMake 4.x needing `-DCMAKE_POLICY_VERSION_MINIMUM=3.5`; git "dubious ownership" on trees created by another user; OpenCV 4.10 not compiling with CUDA 13;
cuDNN installer layout `include\12.x` / `lib\12.x\x64`; OpenCV 4.10 looking for `nvcuvid.h` only inside the CUDA toolkit folder.

## Compatibility matrix of the prebuilt wheel

| Item | Works | Does not work |
|---|---|---|
| Python | CPython 3.11, x64 | 3.10, 3.12, 3.13 (need a rebuild: wheel is `cp311`) |
| OS | Windows 10/11 x64 | Linux, macOS, 32-bit |
| GPU | compute capability **>= 8.6**: RTX 3050-3090, RTX 4000 series (8.9), RTX 5000 series (12.0), RTX A-series 8.6, H100 (9.0). Native SASS on 8.6; on every newer GPU the driver JIT-compiles the `compute_86` PTX | **< 8.6**: GTX 10xx/16xx, RTX 20xx (7.5), V100, **A100 (8.0)** - there is no code for them, `getCudaEnabledDeviceCount()` is 0 or kernels fail -> rebuild with `-CudaArch` |
| Driver | reports CUDA >= 12.6 (>= 560); 528+ is enough for sm_86 native code | older drivers |
| CUDA runtime DLLs | any CUDA 12.x | CUDA 11.x, CUDA 13.x |
| cuDNN | 9.x built for CUDA 12 | 8.x, cuDNN-for-CUDA-13 folders |
| NumPy | >= 1.26 (built with NumPy 2 headers) | NumPy < 1.26 |
| NVDEC (`cv2.cudacodec` reader) | - | not compiled in (needs a rebuild with the Video Codec SDK) |

First run on a GPU newer than 8.6: expect a one-time PTX JIT delay (seconds to a minute, per module as it is first used). The result is cached in
`%APPDATA%\NVIDIA\ComputeCache`; the loader raises `CUDA_CACHE_MAXSIZE` to 4 GB (opt out with `OPENCV_CUDA_NO_JIT_CACHE_TUNING=1`) because the default 256 MB cache is smaller than OpenCV's kernels.
Not tested here on any GPU other than the RTX 3050 Ti (8.6).

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `ImportError: DLL load failed while importing cv2` | A dependent DLL was not found. Run with `set OPENCV_CUDA_DEBUG=1` and `python tools\opencv_cuda\verify_opencv_cuda.py`; it prints the folders searched and what is missing (CUDA 12 runtime, cuDNN 9, VC++ redist). Point `OPENCV_CUDA_DLL_DIRS` at the folder with `cublas64_12.dll` / `cudnn64_9.dll`. Also happens when a pip `opencv-python*` package overwrote files of the wheel (next row). |
| `cv2` suddenly CPU-only (`cv2.cuda.getCudaEnabledDeviceCount() == 0`, app says "GPU not available") | Some package re-installed **`opencv-python-headless`** (or `opencv-python`, `-contrib-`), which owns the same `cv2/` folder and overwrote the CUDA build. Fix: `pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless` then `pip install --force-reinstall --no-deps <wheel>`. `verify_opencv_cuda.py` reports this as `CONFLICTING pip package` and exits non-zero (I reproduced it: installing opencv-python-headless into the test venv breaks the import entirely). |
| The **pyiqa trap** | `pyiqa` lists `opencv-python-headless` as a dependency, so `pip install pyiqa` (or upgrading it) silently replaces the CUDA cv2. Install it as `pip install pyiqa --no-deps` (+ its other deps), or always run the uninstall + wheel-reinstall pair last, then run the verifier. Consider a `constraints.txt`/install script that does this in the right order. |
| `OMP: Error #15 ... libiomp5md.dll already initialized` | Two OpenMP runtimes (conda MKL numpy + torch/onnxruntime). Use pip numpy in a non-conda Python, or `KMP_DUPLICATE_LIB_OK=TRUE` as a stop-gap. |
| `createVideoReader ... disabled for current build` | Expected: NVDEC is not compiled in. App falls back automatically. To get it, rebuild with `-VideoCodecSdk`. |
| `no kernel image is available for execution on the device` / device count 0 on a good GPU | GPU older than 8.6. Rebuild with `-CudaArch`. |
| Very slow first call, then fast | PTX JIT on a newer GPU (see above). |
| `nvcc fatal: unsupported Microsoft Visual Studio version` (rebuild) | Re-run with `-AllowUnsupportedCompiler` or install the MSVC toolset CUDA supports. |
| `import cv2` prints a loader `RuntimeWarning: opencv-cuda: could not find ...` | Names the missing component (CUDA 12 runtime / cuDNN 9 / VC++). |
| ffmpeg on `PATH` is suddenly a different one | If the CUDA/cuDNN folders are conda's `Library\bin`, they end up first on `PATH`. The loader only uses conda dirs as a last resort; prefer the NVIDIA installers. |

## Is the CUDA build worth it for THIS app?

See the measured numbers at the bottom of this file (and the summary in the project README, section "OpenCV CUDA build") (section "Benchmark results") and re-run on the new machine with
`python tools\opencv_cuda\verify_opencv_cuda.py --bench` (close other heavy programs first; the script warns if the CPU is busy).

What the app actually does with `cv2.cuda` (all in `gpu_accelerator.py`, all guarded by `hasattr` / device-count checks with CPU fallback):
per-frame upload -> `cuda.cvtColor` -> Laplacian / Gaussian / `absdiff`, then **downloads the full-size result** and computes `var()` / `mean()` in NumPy.
Decode: `cv2.cudacodec.createVideoReader` (not compiled in, so already unused), otherwise CPU `VideoCapture` or `ffmpeg -hwaccel cuda`.
VMAF runs in ffmpeg/libvmaf, not in OpenCV.

Findings:

* These per-frame filters are memory-bound and tiny (a 3x3 filter on 1080p is a few ms on a modern CPU); the cost on the GPU path is dominated by
  PCIe transfers, per-call `cudaMalloc`, re-creating the filter object each call and NumPy post-processing - not by arithmetic.
* The GPU path of the app is **roughly break-even for sharpness at >= 1440p (1.0-1.2x) and slower everywhere else** (noise 0.1-0.5x, 5x5 blur 0.1-0.3x, sharpness at 1080p/720p 0.6-0.9x; table below).
  A GPU-resident rewrite (upload once, filter, reduce on the GPU, download two floats) helps only the Laplacian-variance metric: 2.3-6.6x versus the app's current CPU code, but only ~2x
  versus a tuned float32 CPU implementation, and no gain at 720p. A GPU-resident noise metric does not beat the CPU at all.
* **Historical note (fixed since this benchmark was taken):** at the time of the benchmark the CPU and CUDA branches did not compute the same thing (sharpness `Laplacian(ksize=3)` on CUDA vs
  `ksize=1` on CPU, scores ~5x apart; "noise" from a Gaussian residual on CUDA vs a median residual on CPU, ~3.4x apart). `gpu_accelerator.py` now uses the same definitions on every backend,
  so CPU and CUDA reports agree (measured at 4K: sharpness relative difference 1.25e-8, noise identical). The speed numbers below were measured before that change and are kept as the basis of the verdict.
* NVDEC through OpenCV is not even built, and a rebuild with the Video Codec SDK would only help the `cv2` decode path, which the app does not use for the heavy work (ffmpeg does).
* The CUDA build's real costs: a 100 MB wheel that only works with matching driver/CUDA/cuDNN, the pip `opencv-python-headless` clobbering trap, and a 1-2 h rebuild when anything changes.

**Verdict: marginal - not worth carrying as a hard dependency, and not worth a rebuild for speed.** As written, the CUDA path gives at best ~1.1x on one metric at 1440p/4K and is slower on the rest;
the only real gain (about 2x over a tuned CPU, 6x over the current CPU code at 4K) needs a rewrite of `gpu_accelerator.py` that keeps data on the GPU. Bring the wheel along because it is free (already built) and the app degrades gracefully, but design the new setup so that
plain `opencv-python`/`opencv-python-headless` also works (the app's fallbacks guarantee that), and do not spend time on a CUDA rebuild for speed. The big wins for this app are elsewhere
(ffmpeg `-hwaccel cuda` decode, GPU libvmaf / torch on CUDA for pyiqa metrics), none of which need a custom OpenCV.

## Benchmark results

Machine: AMD Ryzen 9 5900HX (16 threads), RTX 3050 Ti Laptop 4 GB, driver 617.14, Python 3.11, wheel installed in a clean venv.
Run: `verify_opencv_cuda.py --bench`, system CPU 19 % busy beforehand (an earlier run at 100 % CPU load from unrelated processes gave much noisier,
worse GPU numbers - the script now warns when the machine is busy; always benchmark on an idle machine). Median ms per frame; GPU times include upload and download.

| Res | Operation | CPU ms | GPU ms | GPU speedup |
|---|---|---|---|---|
| 4K | sharpness, app per-frame path | 79.0 | 69.2 | 1.14x |
| 4K | sharpness, GPU-resident vs app CPU / vs tuned CPU | 79.0 / 25.8 | 13.1 | 6.0x / 2.0x |
| 4K | noise, app path | 10.3 | 21.7 | 0.48x |
| 4K | Gaussian 5x5 | 6.0 | 21.3 | 0.28x |
| 1440p | sharpness, app per-frame path | 41.1 | 35.1 | 1.17x |
| 1440p | sharpness, GPU-resident vs app CPU / vs tuned CPU | 41.1 / 14.2 | 6.3 | 6.6x / 2.2x |
| 1440p | noise, app path | 5.0 | 10.0 | 0.50x |
| 1080p | sharpness, app per-frame path | 17.6 | 30.7 | 0.57x |
| 1080p | sharpness, GPU-resident vs app CPU / vs tuned CPU | 17.6 / 11.3 | 4.9 | 3.6x / 2.5x |
| 1080p | noise, app path | 3.8 | 7.3 | 0.53x |
| 720p | sharpness, app per-frame path | 15.8 | 16.8 | 0.94x |
| 720p | sharpness, GPU-resident vs app CPU / vs tuned CPU | 15.8 / 4.8 | 6.8 | 2.3x / 0.88x |
| 720p | noise, app path | 1.1 | 8.3 | 0.14x |

Transfer cost at 4K BGR: upload 3.9 ms, download 5.5 ms. Decode ms/frame (CPU only; NVDEC n/a): H.264 4K 44 (MSMF) / 58 (ffmpeg), 1080p 21 / 17, 720p 15 / 9;
HEVC 4K 48 / 87, 1080p 23 / 15, 720p 18 / 6.

Correctness (4K, GPU vs CPU): upload/download, absdiff exact; cvtColor max diff 0; Gaussian 3x3 max diff 1; Laplacian ksize=3 float32 identical.
Reproduce with `python tools\opencv_cuda\verify_opencv_cuda.py --bench`.
