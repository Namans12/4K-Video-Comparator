"""Stage only the finite, owner-approved Plan 4B payload. Never install packages."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import subprocess
import urllib.request
import zipfile
from importlib import metadata
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional

GIB = 1024 ** 3
PAYLOAD_ROOT = Path(r"D:\Video Comparizer\installer\payload\plan4b")
INVENTORY_SHA256 = "d86daa2734dc3cd4df381818cb7c0deafd4dd910b781356e3faf2ad9a41ac0a3"
ALLOWED_HOSTS = {"files.pythonhosted.org", "download-r2.pytorch.org"}
SUITE_SITE = Path(r"D:\VideoComparatorPro\.venv\Lib\site-packages")
OPENCV_SHA256 = "5d8aad700b181bf43aae05747b1657a9775a151f53e39e2558ed429997efca68"
ACQUISITION_ALLOWANCE = 9 * GIB // 2


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def _safe_relative(value: str) -> str:
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        raise ValueError("unapproved inventory destination")
    p = PurePosixPath(value)
    if p.is_absolute() or any(s in {"", ".", ".."} for s in value.split("/")):
        raise ValueError("unapproved inventory destination")
    if any(ord(c) < 32 for c in value):
        raise ValueError("unapproved inventory destination")
    return value


def load_acquisitions(path: Path) -> List[Dict[str, Any]]:
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if document.get("schema") != "videosuite-app-acquisitions/1":
        raise ValueError("unapproved inventory schema")
    if set(document) != {"schema", "source_revisions", "runtime_reuse",
                          "space_ledger", "artifacts", "existing_prerequisites"}:
        raise ValueError("unlisted inventory fields")
    rows = document.get("artifacts")
    if not isinstance(rows, list) or hashlib.sha256(_canonical(rows)).hexdigest() != INVENTORY_SHA256:
        raise ValueError("inventory differs from the approved finite inventory")
    identifiers, destinations = set(), set()
    for row in rows:
        destination = _safe_relative(row["destination"])
        if row["id"] in identifiers or destination in destinations:
            raise ValueError("duplicate approved inventory entry")
        identifiers.add(row["id"])
        destinations.add(destination)
        if type(row["size"]) is not int or row["size"] <= 0:
            raise ValueError("invalid approved inventory size")
        if not re.fullmatch("[0-9a-f]{64}", row["sha256"]):
            raise ValueError("invalid approved inventory hash")
        if row["url"]:
            from urllib.parse import urlsplit
            parsed = urlsplit(row["url"])
            if (parsed.scheme != "https" or parsed.hostname not in ALLOWED_HOSTS
                    or parsed.username or parsed.password or parsed.port
                    or parsed.query or parsed.fragment):
                raise ValueError("unlisted inventory source")
    return rows


def verify_artifact(path: Path, *, size: int, sha256: str) -> None:
    path = Path(path)
    if not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"artifact missing or size corrupt: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != sha256.lower():
        raise ValueError(f"artifact SHA256 corrupt: {path}")


def validate_required_artifacts(manifest: Dict[str, Any], rows: List[Dict[str, Any]]) -> None:
    requested = manifest.get("required_artifacts", [])
    if not isinstance(requested, list) or any(not isinstance(v, str) for v in requested):
        raise ValueError("unlisted artifact requirement")
    approved = {row["id"] for row in rows}
    if any(item not in approved for item in requested):
        raise ValueError("manifest requires an unlisted artifact")


def _check_space(*, reuse: Optional[bool] = None,
                 free_by_drive: Optional[Dict[str, int]] = None,
                 additional_d_bytes: int = 0,
                 materialized_d_bytes: int = 0) -> Dict[str, Any]:
    if additional_d_bytes < 0 or not 0 <= materialized_d_bytes <= ACQUISITION_ALLOWANCE:
        raise ValueError("invalid space budget credit")
    thresholds = {"D": (40 if reuse is True else 48) * GIB
                       + additional_d_bytes - materialized_d_bytes,
                  "C": 29 * GIB}
    free = (free_by_drive if free_by_drive is not None else
            {drive: shutil.disk_usage(drive + ":\\").free for drive in thresholds})
    for drive, threshold in thresholds.items():
        if type(free.get(drive)) is not int or free[drive] < threshold:
            raise ValueError(f"insufficient {drive}: space budget: "
                             f"{free.get(drive)} free; {threshold} required")
    return {"free_bytes": dict(free), "required_bytes": thresholds,
            "reuse": reuse, "materialized_d_bytes": materialized_d_bytes,
            "margin_bytes_per_drive": 3 * GIB}


def _runtime_reuse(rows: List[Dict[str, Any]]) -> bool:
    """Read metadata only; never import production modules or mutate its venv."""
    normalize = lambda s: re.sub(r"[-_.]+", "-", s).lower()
    expected = {r["name"]: r["version"] for r in rows if "S" in r.get("install", [])}
    actual = {}
    distributions = list(metadata.distributions(path=[str(SUITE_SITE)]))
    for distribution in distributions:
        name = normalize(distribution.metadata["Name"])
        if name in actual:
            return False
        actual[name] = distribution.version
    if actual != expected:
        return False
    opencv = next((d for d in distributions
                   if normalize(d.metadata["Name"]) == "opencv-cuda"), None)
    try:
        provenance = json.loads(opencv.read_text("direct_url.json"))
        hashes = provenance["archive_info"]["hashes"]
        return hashes["sha256"] == OPENCV_SHA256
    except (AttributeError, KeyError, TypeError, ValueError):
        return False


def _no_reparse(path: Path) -> None:
    # Windows junctions need FILE_ATTRIBUTE_REPARSE_POINT; is_symlink alone is insufficient.
    for current in [path, *path.parents]:
        if current.exists() or current.is_symlink():
            info = current.lstat()
            if (stat.S_ISLNK(info.st_mode)
                    or getattr(info, "st_file_attributes", 0) & 0x400):
                raise ValueError(f"reparse destination refused: {current}")


def _cached_sources(rows: List[Dict[str, Any]]) -> Dict[str, Path]:
    """Inspect only the ordinary pip cache; a candidate must match size AND hash."""
    cache = Path(os.environ.get("LOCALAPPDATA", "")) / "pip/Cache"
    expected = {}
    for row in rows:
        if row.get("url"):
            expected.setdefault(row["size"], []).append(row)
    found = {}
    if not cache.is_dir():
        return found
    for directory, _, names in os.walk(cache, followlinks=False):
        for name in names:
            candidate = Path(directory) / name
            if candidate.is_symlink():
                continue
            for row in expected.get(candidate.stat().st_size, []):
                if row["id"] in found:
                    continue
                try:
                    verify_artifact(candidate, size=row["size"], sha256=row["sha256"])
                except ValueError:
                    continue
                found[row["id"]] = candidate
    return found


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        raise ValueError("unlisted redirected acquisition source")


def _download(row: Dict[str, Any], target: Path) -> None:
    opener = urllib.request.build_opener(_NoRedirect())
    request = urllib.request.Request(row["url"], headers={"Accept-Encoding": "identity"})
    with opener.open(request, timeout=120) as response:
        if (response.status != 200 or response.geturl() != row["url"]
                or int(response.headers.get("Content-Length", "-1")) != row["size"]):
            raise ValueError(f"unapproved download response: {row['id']}")
        with target.open("xb") as handle:
            remaining = row["size"]
            while remaining:
                chunk = response.read(min(1024 * 1024, remaining))
                if not chunk:
                    raise ValueError(f"truncated download: {row['id']}")
                handle.write(chunk)
                remaining -= len(chunk)
            if response.read(1):
                raise ValueError(f"oversized download: {row['id']}")


def stage_artifacts(inventory: Path, destination: Path, *,
                    acquire: bool = False) -> Dict[str, Any]:
    rows = load_acquisitions(inventory)  # Reject altered sources BEFORE any network or writes.
    destination = Path(destination).absolute()
    if destination != PAYLOAD_ROOT.absolute():
        raise ValueError("destination is outside the approved payload root")
    _no_reparse(destination)
    reuse = _runtime_reuse(rows)
    # Sealed payload is 4.04 GiB; allow 4.5 GiB for this phase, raising the initial floor.
    extra = GIB // 2 if sum(r["size"] for r in rows) > 4 * GIB else 0
    existing, needed, sources = [], [], {}
    for row in rows:
        target = destination / _safe_relative(row["destination"])
        _no_reparse(target)
        if target.exists():
            verify_artifact(target, size=row["size"], sha256=row["sha256"])
            existing.append(row)
        else:
            if target.with_name(target.name + ".partial").exists():
                raise ValueError(f"unfinished artifact requires investigation: {row['id']}")
            needed.append(row)
    materialized = sum(r["size"] for r in existing)
    space = _check_space(reuse=reuse, additional_d_bytes=extra,
                         materialized_d_bytes=materialized)
    cache = _cached_sources(needed) if acquire else {}
    # Complete the read-only preflight BEFORE the first copy/download.
    for row in needed:
        source = Path(row["source"]) if row.get("source") else cache.get(row["id"])
        if source:
            verify_artifact(source, size=row["size"], sha256=row["sha256"])
            sources[row["id"]] = source
        elif not acquire or not row.get("url"):
            raise ValueError(f"missing listed artifact: {row['id']}")
    transferred = []
    for row in needed:
        _check_space(reuse=reuse, additional_d_bytes=extra,
                     materialized_d_bytes=materialized)
        target = destination / row["destination"]
        _no_reparse(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".partial")
        if partial.exists():
            raise ValueError(f"unfinished artifact: {row['id']}")
        source = sources.get(row["id"])
        if source:
            shutil.copyfile(source, partial)
        else:
            _download(row, partial)
        verify_artifact(partial, size=row["size"], sha256=row["sha256"])
        # os.rename refuses an existing target on Windows; never replace an unrelated file.
        os.rename(partial, target)
        materialized += row["size"]
        transferred.append({"id": row["id"], "source": str(source) if source else row["url"],
                            "destination": str(target), "size": row["size"],
                            "sha256": row["sha256"]})
        print(f"VERIFIED {row['id']} {row['size']} {row['sha256']}", flush=True)
    final_space = _check_space(reuse=reuse, additional_d_bytes=extra,
                               materialized_d_bytes=materialized)
    return {"schema": "videosuite-app-acquisition-report/1", "inventory_sha256": INVENTORY_SHA256,
            "initial_space": space, "final_space": final_space,
            "verified_files": len(rows), "transferred": transferred,
            "materialized_d_bytes": materialized, "installed": []}


if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
from verify_app_release import StepTimeout, digest, hidden, read_json, relative, verify_release
from activate_app_release import activate_release, maintenance_lease


class phase:
    """Timestamped start/end/elapsed lines for one provisioning phase (stderr,
    which is install_log.txt during provisioning)."""
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        import time
        self.started = time.monotonic()
        print(time.strftime('[%H:%M:%S]') + f' PHASE {self.name} started', file=sys.stderr, flush=True)
        return self

    def __exit__(self, kind, value, traceback):
        import time
        elapsed = time.monotonic() - self.started
        state = 'done in' if kind is None else 'FAILED after'
        print(time.strftime('[%H:%M:%S]') + f' PHASE {self.name} {state} {elapsed:.1f} s',
              file=sys.stderr, flush=True)
        return False

BUILT_WHEELS = {
    'filterpy': ('filterpy-1.4.5-py3-none-any.whl',110629,'9bb9d13b5f37de3a3e9b948860b58fadf60c585464fc7fd7a50070937a726494'),
    'openai-clip': ('openai_clip-1.0.1-py3-none-any.whl',1368635,'20b1b90a4fe0da483a2ef8ec535fcfdda7b2fd6e424e045ffef9251e6dda4471'),
}
QA_EXPANSION_BYTES = 4345127885


def validate_qa_root(root):
    root = Path(root).absolute()
    _no_reparse(root)
    if root.drive.upper() != 'E:' or root.parent != Path(root.anchor) or not root.name.startswith('plan4b-qa-'):
        raise ValueError('QA requires an explicit owned plan4b-qa root on the QA drive')
    if not fixed_local_drive(root.drive.rstrip(':')):
        raise ValueError('QA requires a fixed local disk')
    return root


def check_install_space(root, *, required_bytes, free_bytes=None, reuse=False):
    """Release provisioning measures only the actual install volume, never QA."""
    root = Path(root).absolute()
    _no_reparse(root)
    if type(required_bytes) is not int or required_bytes < 0:
        raise ValueError('invalid install space budget')
    existing = root
    while not existing.exists():
        existing = existing.parent
    free = shutil.disk_usage(existing).free if free_bytes is None else free_bytes
    if free < required_bytes:
        raise ValueError('insufficient install-volume space before provision')
    return dict(required_bytes=required_bytes, free_bytes=free)


def fixed_local_drive(drive):
    import ctypes
    return os.name == 'nt' and ctypes.windll.kernel32.GetDriveTypeW(str(drive)+':\\') == 3


def check_remaining_peak(*, reuse=None, free_by_drive=None, phase='build', measured=None,
                         materialized=None, drive_map=None, channel='qa'):
    """One ledger for build/provision/backup; credits belong to components once.

    Callers must measure physical files before passing credits. No compression,
    hard-link saving or future deletion is assumed. Unknown reuse is replacement.
    """
    if phase not in ('build','provision','backup'): raise ValueError('unknown space phase')
    budgets={'acquisition':int(4.5*GIB),'staging':4*GIB,'outputs':6*GIB,
             'runtime':(1 if reuse is True else 9)*GIB,'rollback':4*GIB,
             'backups':16*GIB,'work':2*GIB,'qa':24*GIB,'qa_scratch':QA_EXPANSION_BYTES}
    if channel not in ('qa', 'release'): raise ValueError('invalid build channel')
    if channel == 'release':
        budgets.pop('qa'); budgets.pop('qa_scratch')
    measured=measured or {}
    materialized=materialized or {}
    if set(measured)-budgets.keys() or set(materialized)-budgets.keys():
        raise ValueError('unknown space component/credit')
    for key,value in measured.items():
        if type(value) is not int or value<0: raise ValueError('invalid measured space')
        budgets[key]=max(budgets[key],value)
    mapping={key:('E' if key.startswith('qa') else 'D') for key in budgets}
    if drive_map:
        if set(drive_map)-budgets.keys(): raise ValueError('unknown space drive mapping')
        mapping.update(drive_map)
    thresholds={drive:3*GIB for drive in set(mapping.values()) | {'C'}}
    for key,budget in budgets.items():
        credit=materialized.get(key,0)
        if type(credit) is not int or not 0<=credit<=budget:
            raise ValueError('invalid or double-counted materialized credit')
        thresholds[mapping[key]]+=budget-credit
    if channel == 'qa' and free_by_drive is None and not fixed_local_drive('E'):
        raise ValueError('QA requires E: to be a fixed local disk')
    free=free_by_drive if free_by_drive is not None else {d:shutil.disk_usage(d+':\\').free for d in thresholds}
    for drive,threshold in thresholds.items():
        if type(free.get(drive)) is not int or free[drive]<threshold:
            raise ValueError(f'insufficient {drive}: space before {phase}: {free.get(drive)} free; {threshold} required')
    return dict(required_bytes=thresholds,free_bytes=free,budgets=budgets,materialized=materialized,drive_map=mapping,
                phase=phase,margin_bytes_per_drive=3*GIB)


def tree_bytes(root, *, exclude=()):
    """Bytes of every regular file under root; any reparse point is refused.

    root and its ancestors are checked once; every entry below is checked by
    its own listing entry before it is entered, so each path component is
    checked exactly once (the former per-file ancestor walk re-checked every
    parent for every file, which dominated the scan of a large QA root).
    exclude names subtrees already measured by the caller: the excluded entry
    itself is still checked for reparse, its contents are not rescanned."""
    root=Path(root)
    _no_reparse(root)
    if not root.is_dir():
        return 0
    skipped={os.path.normcase(os.path.abspath(p)) for p in exclude}
    total=0
    pending=[os.path.abspath(root)]
    while pending:
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                info=entry.stat(follow_symlinks=False)
                if stat.S_ISLNK(info.st_mode) or getattr(info,'st_file_attributes',0) & 0x400:
                    raise ValueError(f'reparse destination refused: {entry.path}')
                if os.path.normcase(entry.path) in skipped:
                    continue
                if stat.S_ISDIR(info.st_mode):
                    pending.append(entry.path)
                elif stat.S_ISREG(info.st_mode):
                    total+=info.st_size
    return total


def backup_preflight(roots, **kwargs):
    """Release tasks pass both dated program/source inventories, never suite data."""
    if len(roots)!=2: raise ValueError('both dated backup inventories required')
    measured=dict(kwargs.pop('measured',{}))
    measured['backups']=sum(tree_bytes(root) for root in roots)
    return check_remaining_peak(phase='backup',measured=measured,**kwargs)


def approved_wheels(payload, rows, kind):
    wheels=[]
    for row in rows:
        if kind not in row.get('install',[]): continue
        if row['name'] in BUILT_WHEELS:
            name,size,sha=BUILT_WHEELS[row['name']]
            path=relative(payload,'wheelhouse/'+name)
        else:
            path=relative(payload,row['destination']);size=row['size'];sha=row['sha256']
        if path.suffix!='.whl': raise ValueError('offline install requires sealed wheels')
        verify_artifact(path,size=size,sha256=sha)
        wheels.append(path)
    return wheels


def runtime_matches(python, lock, *, suite=False):
    code=("import sys,re,json;from pathlib import Path;from importlib import metadata;"
          "assert sys.version_info[:3]==(3,11,9);"
          "norm=lambda n:re.sub(r'[-_.]+','-',n).lower();"
          "e={norm(a):b for a,b in re.findall(r'^([A-Za-z0-9_.-]+)==([^ \\n]+)',Path(sys.argv[1]).read_text(),re.M)};"
          "a={norm(d.metadata['Name']):d.version for d in metadata.distributions()};assert a==e;")
    if suite:
        code+=("d=metadata.distribution('opencv-cuda');p=json.loads(d.read_text('direct_url.json'));"
               "assert p['archive_info']['hashes']['sha256']==sys.argv[2];")
    code+="print('pinned runtime verified')"
    try:
        hidden([python,'-I','-B','-c',code,lock,OPENCV_SHA256],budget='probe')
        return True
    except StepTimeout:
        raise  # A slow probe is reported as such, never as a closure mismatch.
    except (OSError,RuntimeError,subprocess.SubprocessError): return False


def create_runtimes(payload,manifest,install_root,*,space_check=lambda:None):
    root=Path(install_root)
    release=relative(root,'app/releases/'+manifest['build_id'])
    rows=load_acquisitions(Path(payload)/'acquisitions.json')
    # Verify the full wheel closure before the first environment is created.
    wheels={kind:approved_wheels(payload,rows,tag) for kind,tag in [('suite','S'),('dashboard','D')]}
    for kind in ('suite','dashboard'):
        lock=release/('suite/installer/requirements-suite-plan4b.txt' if kind=='suite' else 'dashboard/requirements-app-lock.txt')
        selected=relative(root,manifest['runtimes'][kind])
        if kind=='suite' and (root/'.venv/Scripts/python.exe').is_file():
            if runtime_matches(root/'.venv/Scripts/python.exe',lock,suite=True):
                manifest['runtimes']['suite']='.venv'
                continue  # Never install into a reused environment.
        if selected.exists():
            if not runtime_matches(selected/'Scripts/python.exe',lock,suite=kind=='suite'):
                raise ValueError('existing immutable runtime differs; refusing mutation')
            continue
        space_check()
        with phase(kind+' runtime: venv'):
            hidden([root/'python/python.exe','-I','-B','-m','venv',selected],budget='venv')
        space_check()
        with phase(kind+f' runtime: offline pip install ({len(wheels[kind])} wheels)'):
            hidden([selected/'Scripts/python.exe','-I','-B','-m','pip','install','--no-index',
                    '--find-links',Path(payload)/'wheelhouse','--no-deps',*wheels[kind]],
                   budget='pip_'+kind,stream=True)
        with phase(kind+' runtime: closure check'):
            if not runtime_matches(selected/'Scripts/python.exe',lock,suite=kind=='suite'):
                raise ValueError('offline runtime closure/provenance mismatch')
    (release/'release.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8',newline='\n')


def copy_release(payload,manifest,root):
    source=relative(payload,'release')
    target=relative(root,'app/releases/'+manifest.get('build_id','new'))
    if target.exists(): raise ValueError('immutable release already exists; investigate retained staging')
    target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copytree(source,target)


def provision_release(payload,manifest,install_root,*,fault=lambda phase:None):
    root=Path(install_root).absolute()
    # All app work (including legacy jobs) must Quit; Calibration's own lock is
    # held too. The lease covers copying, both environments, validation and switch.
    with maintenance_lease(root):
        current=root/'app/current.json'
        expected=read_json(current)['build_id'] if current.exists() else None
        channel=manifest.get('build_channel')
        if channel not in ('qa','release'): raise ValueError('explicit build channel required')
        qa=channel=='qa'
        if not qa and manifest.get('qa_dirty'): raise ValueError('QA identity refused for release')
        state_path=Path(payload)/'space-state.json'
        state=read_json(state_path) if qa else {}
        qa_root=validate_qa_root(state['qa_root']) if qa else None
        if qa and (state.get('build_channel')!='qa' or not root.is_relative_to(qa_root)
                   or not Path(payload).absolute().is_relative_to(qa_root)):
            raise ValueError('QA payload and install must remain under the owned QA root')
        lock=Path(payload)/'release/suite/installer/requirements-suite-plan4b.txt'
        # The carried proof reserves future D: production during E: QA only.
        # An actual production target must prove its own unchanged runtime first.
        reuse=qa and read_json(Path(payload)/'acquisitions.json')['runtime_reuse']['proven'] is True
        if not qa:
            candidates=[root/'.venv/Scripts/python.exe']
            selected=manifest.get('runtimes',{}).get('suite')
            if selected: candidates.append(relative(root,selected)/'Scripts/python.exe')
            reuse=any(p.is_file() and runtime_matches(p,lock,suite=True) for p in candidates)
        # The extracted payload is read-only input for the whole provision, so it
        # is measured once (installed QA F3: each check rescanned it, and the QA
        # root around it, leaving minutes of unlogged time between phases).
        payload_bytes={}
        def measured_once(key,path):
            if key not in payload_bytes:
                payload_bytes[key]=tree_bytes(path)
            return payload_bytes[key]
        def space_check():
            with phase('space check'):
                return _space_check()
        def _space_check():
            if not qa:
                # Expansion is already extracted. Reserve final release + both
                # runtimes + working space + margin on the chosen install volume.
                required=max(manifest.get('required_free_bytes',20*GIB),
                    measured_once('release',Path(payload)/'release')+(1 if reuse else 9)*GIB+5*GIB)
                return check_install_space(root,required_bytes=required,reuse=reuse)
            measured=dict(state.get('budgets',{}))
            counted=dict(state.get('materialized',{}))
            expanded=measured_once('payload',Path(payload))
            measured['qa_scratch']=max(measured.get('qa_scratch',0),expanded)
            counted['qa_scratch']=expanded
            # Everything else in the QA root (install, runtimes, seed, builds) is
            # remeasured each time, skipping the already-measured payload subtree:
            # the same value as the former whole-root total minus the payload.
            physical=tree_bytes(qa_root,exclude=[Path(payload)])
            measured['qa']=max(measured.get('qa',24*GIB),physical)
            counted['qa']=physical
            return check_remaining_peak(reuse=reuse,phase='provision',
                measured=measured,materialized=counted,
                drive_map=state.get('drive_map'))
        space_check()
        with phase('copy release'):
            copy_release(payload,manifest,root)
        fault('after_copy')
        space_check()
        create_runtimes(payload,manifest,root,space_check=space_check);fault('after_env')
        release=relative(root,'app/releases/'+manifest.get('build_id','new'))
        with phase('verify release and native preflight'):
            verify_release(release,manifest,expected_channel=channel)
        fault('after_verification')
        space_check();fault('before_switch')
        with phase('activate release'):
            activate_release(root,manifest['build_id'],expected_previous=expected,_leased=True)


def source_snapshot(root):
    root=Path(root)
    names=subprocess.check_output(['git','-C',str(root),'ls-files','-z','--cached','--others','--exclude-standard']).decode('utf-8')
    files={}
    for name in sorted(set(names.split('\0'))-{''}):
        path=relative(root,name)
        if path.is_file(): files[name]=dict(size=path.stat().st_size,sha256=digest(path))
    return dict(revision=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip(),
        dirty=bool(subprocess.check_output(['git','-C',str(root),'status','--porcelain'],text=True).strip()),files=files)


def build_release(source,payload,artifact,inventory,build_id,destination,*,allow_dirty=False,
                  channel='release',qa_root=None):
    if channel not in ('release','qa'): raise ValueError('invalid build channel')
    if channel=='release' and (allow_dirty or qa_root is not None):
        raise ValueError('release cannot contain a QA root or allow dirty sources')
    if channel=='qa':
        if qa_root is None: raise ValueError('QA requires an explicit owned root')
        qa_root=validate_qa_root(qa_root)
        if not Path(destination).absolute().is_relative_to(qa_root):
            raise ValueError('QA stage must remain in the owned QA root')
    source,payload,artifact,destination=map(Path,(source,payload,artifact,destination))
    rows=load_acquisitions(inventory)
    # Validate all finite original artifacts, even the source parents of built wheels.
    for row in rows:
        verify_artifact(relative(payload,row['destination']),size=row['size'],sha256=row['sha256'])
    approved_wheels(payload,rows,'S');approved_wheels(payload,rows,'D')
    acquisition_bytes=sum(r['size'] for r in rows)+sum(v[1] for v in BUILT_WHEELS.values())
    # Retain every earlier owned build; credit its physical bytes once and raise
    # components for simultaneous copies. The accepted L1 reuse proof selects
    # the production ledger; runtime reuse itself is reverified before any install.
    retained=[p for p in destination.parent.glob(build_id+'-*')
              if p!=destination and (p/'build-source-snapshot.json').is_file()]
    retained_staging=sum(tree_bytes(p) for p in retained)
    outputs=list((destination.parent.parent/'output').glob('VideoComparator-*'+build_id+'*.exe'))
    retained_outputs=sum(p.stat().st_size for p in outputs)
    output_allowance=max(6*GIB,2*max((p.stat().st_size for p in outputs),default=3*GIB))
    reuse=read_json(inventory)['runtime_reuse']['proven'] is True
    def space():
        staged=tree_bytes(destination) if destination.exists() else 0
        measured={'staging':retained_staging+max(4*GIB,staged),'outputs':retained_outputs+output_allowance}
        if channel=='qa': measured['qa_scratch']=max(QA_EXPANSION_BYTES,staged)
        return check_remaining_peak(reuse=reuse,phase='build',channel=channel,
            materialized={'acquisition':acquisition_bytes,'staging':retained_staging+staged,'outputs':retained_outputs},
            measured=measured,drive_map={k:destination.drive.rstrip(':').upper() for k in ('staging','outputs')})
    space()
    checksum=artifact.with_suffix('.sha256').read_text(encoding='ascii').split()[0]
    if digest(artifact)!=checksum: raise ValueError('Dashboard archive SHA256 mismatch')
    with zipfile.ZipFile(artifact) as archive:
        component=json.loads(archive.read('dashboard-manifest.json'))
        names=archive.namelist()
        expected={row['path'] for row in component['files']}|{'dashboard-manifest.json'}
        if len(names)!=len(set(names)) or set(names)!=expected: raise ValueError('Dashboard archive inventory mismatch')
        if component['build_id']!=build_id: raise ValueError('Dashboard build identity mismatch')
        for row in component['files']:
            _safe_relative(row['path'])
            data=archive.read(row['path'])
            if len(data)!=row['size'] or hashlib.sha256(data).hexdigest()!=row['sha256']:
                raise ValueError('Dashboard member size/hash mismatch')
        snapshot=source_snapshot(source)
        if not allow_dirty and (snapshot['dirty'] or component['source']['dirty']):
            raise ValueError('release requires owner-committed clean source pair')
        if destination.exists(): raise ValueError('build destination already exists; never overwrite retained evidence')
        _no_reparse(destination)
        release=destination/'release'
        release.mkdir(parents=True)
        for name in names:
            target=relative(release,'dashboard/'+name)
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(archive.read(name))
    prefixes=('videosuite/','server/','rl/','assets/','config/','setup/','tools/')
    for name in snapshot['files']:
        if channel=='release' and name=='tools/batch_compare.py':
            continue  # Developer batch recipe contains machine-specific sample paths.
        if ('/' not in name and Path(name).suffix in ('.py','.md','.toml','.txt')) or name.startswith(prefixes) or name=='installer/requirements-suite-plan4b.txt':
            path=relative(source,name)
            target=relative(release,'suite/'+name)
            target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
    models=read_json(payload/'offline-assets.json')['models']
    for row in models:
        path=relative(payload,row['path'])
        verify_artifact(path,size=row['size'],sha256=row['sha256'])
        target=relative(release,row['path']);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
    for row in rows:
        name=row['destination']
        if name.startswith('tools/'):
            target=relative(release,name);target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(relative(payload,name),target)
    tool_ids={'local-ffmpeg-ffmpeg.exe':'ffmpeg','local-ffmpeg-ffprobe.exe':'ffprobe','local-dovi':'dovi_tool','local-mediainfo-MediaInfo.exe':'mediainfo'}
    tools=[dict(name=tool_ids[r['id']],version=r['version'],path=r['destination'],sha256=r['sha256']) for r in rows if r['id'] in tool_ids]
    code="import sys,json;sys.path.insert(0,sys.argv[1]);from videosuite.cli import main;sys.argv=['videosuite','version','--json'];main()"
    emitted=json.loads(hidden([sys.executable,'-I','-B','-c',code,release/'suite'],budget='probe'))
    locks=dict(component['locks'],suite_sha256=digest(source/'installer/requirements-suite-plan4b.txt'))
    runtimes={kind:'runtimes/'+locks[kind+'_sha256']+'/'+kind for kind in ('suite','dashboard')}
    manifest=dict(schema='videosuite-app-release/1',build_channel=channel,build_id=build_id,install_profile='rtx3050ti-cu126-py311',
        sources=dict(comparizer=dict(revision=snapshot['revision'],tree_hash=hashlib.sha256(_canonical(snapshot['files'])).hexdigest()),
            dashboard={k:component['source'][k] for k in ('revision','tree_hash')}),
        suite=dict(version=emitted['tool_version'],**{k:emitted[k] for k in ('capabilities','schemas','facts_version','engine_tag','rules_versions')}),
        frontend=component['frontend'],backend=component['backend'],locks=locks,tools=tools,models=models,runtimes=runtimes,
        required_free_bytes=20*GIB,
        files=[dict(path=p.relative_to(release).as_posix(),size=p.stat().st_size,sha256=digest(p)) for p in sorted(release.rglob('*')) if p.is_file()],
        qa_dirty=bool(snapshot['dirty'] or component['source']['dirty']),source_snapshot_sha256=hashlib.sha256(_canonical(snapshot)).hexdigest())
    (release/'release.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8',newline='\n')
    verify_release(release,manifest,smoke=False,expected_channel=channel)
    # The installer bootstrap is staged separately; legacy installed files are not overwritten before success.
    for name in snapshot['files']:
        if channel=='release' and name=='tools/batch_compare.py': continue
        if name.startswith(('setup/','tools/','installer/')) and not name.startswith(('installer/payload/','installer/staging/','installer/output/')):
            target=relative(destination,'source/'+name);target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(relative(source,name),target)
    shutil.copytree(source/'videosuite',destination/'source/videosuite',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    bundle=destination
    for kind in ('S','D'):
        for path in approved_wheels(payload,rows,kind):
            target=relative(bundle,'wheelhouse/'+path.name)
            if not target.exists():
                space();target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
    # Original parent archives remain sealed and available; no runtime source build.
    for row in rows:
        name=row['destination']
        if name.startswith('wheelhouse/') and not name.endswith('.whl'):
            target=relative(bundle,name);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(relative(payload,name),target)
    if channel=='release':
        # Keep the sealed artifact rows unchanged, but do not distribute the
        # builder's QA ledger/root in either bootstrap inventory copy.
        document=read_json(inventory)
        document['space_ledger']={}
        (bundle/'acquisitions.json').write_text(json.dumps(document,indent=2)+'\n',encoding='utf-8',newline='\n')
        bootstrap_inventory=bundle/'source/installer/acquisitions.json'
        if bootstrap_inventory.exists():
            shutil.copyfile(bundle/'acquisitions.json',bootstrap_inventory)
    else:
        shutil.copyfile(inventory,bundle/'acquisitions.json')
    shutil.copyfile(payload/'python-3.11.9-amd64.exe',bundle/'python-3.11.9-amd64.exe')
    # Provision expects the release next to the sealed wheelhouse, not a second payload copy.
    (destination/'build-source-snapshot.json').write_text(json.dumps(snapshot,indent=2)+'\n',encoding='utf-8',newline='\n')
    space()
    if channel=='qa':
        (destination/'space-state.json').write_text(json.dumps(dict(space(),build_channel=channel,qa_root=str(qa_root)),indent=2)+'\n',encoding='utf-8',newline='\n')
    (destination/'compile.ini').write_text('[Build]\nChannel='+channel+'\n',encoding='utf-8',newline='\n')
    space()
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path,
                        default=Path(__file__).resolve().parents[1] / "installer/acquisitions.json")
    parser.add_argument("--destination", type=Path, default=PAYLOAD_ROOT)
    parser.add_argument("--acquire", action="store_true",
                        help="L1 owner-authorized exact archive acquisition only")
    parser.add_argument('--build-release',action='store_true')
    parser.add_argument('--dashboard-artifact',type=Path)
    parser.add_argument('--build-id')
    parser.add_argument('--allow-dirty',action='store_true')
    parser.add_argument('--channel',choices=('release','qa'),default='release')
    parser.add_argument('--qa-root',type=Path)
    parser.add_argument('--provision',action='store_true')
    parser.add_argument('--offline-payload',type=Path)
    parser.add_argument('--manifest',type=Path)
    parser.add_argument('--install-dir',type=Path)
    parser.add_argument('--log',type=Path,help='append all output, streamed and UTF-8, to this file '
                        '(provision.ps1 passes install_log.txt)')
    args = parser.parse_args()
    if args.log is None:
        return _run(args)
    saved = (sys.stdout, sys.stderr)
    with Path(args.log).open('a', encoding='utf-8', errors='replace', buffering=1, newline='\n') as log:
        sys.stdout = sys.stderr = log
        try:
            print(time_stamp() + f' stage_app_payload started; Python {sys.version.split()[0]}', flush=True)
            return _run(args)
        finally:
            sys.stdout, sys.stderr = saved


def time_stamp():
    import time
    return time.strftime('[%Y-%m-%d %H:%M:%S]')


def _cause(error):
    # One line: provision.ps1 copies it into the bootstrap and Setup logs.
    return ' | '.join(part.strip() for part in f'{type(error).__name__}: {error}'.splitlines() if part.strip())[:3000]


def _run(args) -> int:
    try:
        if args.build_release:
            result=build_release(Path(__file__).resolve().parents[1],PAYLOAD_ROOT,args.dashboard_artifact,
                args.inventory,args.build_id,args.destination,allow_dirty=args.allow_dirty,
                channel=args.channel,qa_root=args.qa_root)
        elif args.provision:
            manifest=read_json(args.manifest)
            if manifest.get('build_channel')!=args.channel: raise ValueError('provision channel mismatch')
            result=provision_release(args.offline_payload,manifest,args.install_dir)
        else:
            result = stage_artifacts(args.inventory, args.destination, acquire=args.acquire)
    except (ValueError, OSError) as error:
        print(f"STOP: {error}", file=sys.stderr, flush=True)
        return 1
    except Exception as error:  # noqa: BLE001 - the full traceback is logged first
        import traceback
        traceback.print_exc(file=sys.stderr)
        print("STOP: " + _cause(error), file=sys.stderr, flush=True)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
