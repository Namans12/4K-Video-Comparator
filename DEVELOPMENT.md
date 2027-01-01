# Development

The repository joins two projects: `engine/` (measuring and scoring, version 0.7.0) and `dashboard/` (backend and screens). They talk through the engine's command line, never by importing each other.

## Run the tests

GitHub runs the tests on every push, see [tests.yml](.github/workflows/tests.yml). A few tests need the original build computer (the setup compiler, the packed downloads, a real graphics card). GitHub skips those, and the workflow file names them.

**Screens** (Node 22 or newer, in `dashboard/`):

```powershell
npm ci
npm run lint
npm run build
```

`npm test` also needs `VIDEOLYZER_TEST_PYTHON` (a Python with `requirements.txt` installed) and `VIDEOLYZER_DATA_ROOT` (an existing scratch folder).

**Backend** (Python 3.11, in `dashboard/`):

```powershell
pip install -r requirements-dev.txt libtorrent==2.0.11
python -m pytest -q
```

Use scratch folders for `VIDEOLYZER_DATA_ROOT`, `VIDEOSUITE_SETTINGS` and `VIDEOSUITE_CALIBRATION`, so the tests never touch your own settings. Details: [TESTING.md](dashboard/docs/TESTING.md).

**Engine** (Python 3.11, in `engine/`, with ffmpeg on PATH):

```powershell
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest tests -q
```

## Add a TV, laptop or tablet

See [ADDING_A_DEVICE.md](engine/docs/ADDING_A_DEVICE.md).

## Build a new setup file

The build scripts still expect the two parts in their original folders, each as its own git repository:

- `engine/` as `D:\Video Comparizer`
- `dashboard/` as `D:\Videolyzer\videolyzer-dashboard`

The build also needs the packed downloads (`build-parts.zip`, 4 GB) and the build scripts. They are too big for GitHub and are in the owner's backup, together with the exact steps. Change the code here, copy it to those folders, build there, then upload the result as a new release: split the setup into parts under 2 GB and add `SHA256SUMS.txt` in the same form as the last release.

## Rules

- Scoring does not change by accident. The engine has a fingerprint (now `f0e29493`), and `engine/tests/unit/fixtures/videosuite_scores_before_plan4a.json` is never edited.
- Every backend route and setting must be in `dashboard/README.md`. A test checks it.
- No real torrent links, films or personal settings in the code.
