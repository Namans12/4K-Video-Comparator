"""Offline release verification. Never provision, fetch, or start a server."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Dict

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0,str(Path(__file__).resolve().parent))


def digest(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):
            value.update(chunk)
    return value.hexdigest()


def read_json(path):
    path=Path(path)
    if path.stat().st_size>20*1024*1024:
        raise ValueError('release metadata too large')
    def pairs(items):
        result={}
        for key,value in items:
            if key in result: raise ValueError('duplicate release metadata key')
            result[key]=value
        return result
    return json.loads(path.read_text(encoding='utf-8'),object_pairs_hook=pairs)


def relative(root,name):
    from stage_app_payload import _safe_relative, _no_reparse
    name=_safe_relative(name)
    path=Path(root).joinpath(*name.split('/'))
    _no_reparse(path)
    if not path.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError('release path escaped root')
    return path


# Wall-clock budget, in seconds, for each kind of child process the offline
# install, activation and verification start. Each call names its own budget;
# there is no shared default. A budget is an upper bound for one step, not an
# expected duration. Basis (installed QA, 2026-10-23, exFAT QA volume):
#   probe                300  small Python identity/metadata probes (runtime
#                             closure match, build-time suite version emission)
#   venv                 600  python -m venv including ensurepip, per runtime
#                             (suite venv + pre-pip checks took about 129 s)
#   pip_suite           7200  offline install of the suite lock: 115 local
#                             wheels, 2.88 GiB (torch 2.6 GB, opencv-cuda,
#                             cupy, bitsandbytes). Installed QA resume 3
#                             measured 3090.6 s on the exFAT QA disk (86 % of
#                             the former 3600 s; pip is silent for ~50 min in
#                             "Installing collected packages"). 7200 s keeps
#                             more than 2x that worst measured case.
#   pip_dashboard       1800  offline install of the Dashboard lock (19 wheels,
#                             8 MiB); never inherits a probe budget
#   preflight           1800  one native release preflight child (Dashboard
#                             app_preflight). Its nine sequential children are
#                             bounded in total by DASHBOARD_PREFLIGHT_TOTAL_S
#                             (8 x 90 s probes + 300 s cold model/CUDA probe
#                             fit); the rest is interpreter start and hashing.
#   launcher_resolution  600  stable launcher resolve_release (rehashes the
#                             release including models); no server is started
#   shortcut             300  one PowerShell COM shortcut creation
# The stable launcher's readiness wait (setup/app_launcher.py
# READINESS_TIMEOUT_S) covers the same preflight plus host start-up.
BUDGETS={'probe':300,'venv':600,'pip_suite':7200,'pip_dashboard':1800,'preflight':1800,
         'launcher_resolution':600,'shortcut':300}
# Cross-repository contract: Dashboard app_preflight.PREFLIGHT_TOTAL_BUDGET_S.
DASHBOARD_PREFLIGHT_TOTAL_S=1200
# A silent child gets a "still running" line this often in streamed logs.
HEARTBEAT_S=30
_TAIL_CHARS=1500


class StepTimeout(RuntimeError):
    """A child exceeded its named budget; its whole process tree was stopped."""


def _stamp():
    import time
    return time.strftime('[%H:%M:%S]')


def _progress(text):
    # Progress goes to stderr: stdout of verify_app_release carries JSON.
    try:
        sys.stderr.write(_stamp()+' '+text+'\n')
        sys.stderr.flush()
    except (OSError,ValueError):
        pass


def _stop_tree(process):
    """Stop the child and every descendant (a venv python.exe redirector starts
    the base interpreter as its own child, which pip then runs in)."""
    if process.poll() is not None:
        return
    if os.name=='nt':
        system=os.environ.get('SystemRoot',r'C:\Windows')
        try:
            subprocess.run([os.path.join(system,'System32','taskkill.exe'),'/PID',str(process.pid),'/T','/F'],
                capture_output=True,timeout=60,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        except (OSError,subprocess.SubprocessError):
            pass
    if process.poll() is None:
        process.kill()
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        pass


def _tail(lines):
    text='\n'.join(line for _,line in lines)
    return text[-_TAIL_CHARS:]


def hidden(argv, *, budget, cwd=None, stream=False):
    """Run one offline child within its named budget (see BUDGETS).

    stdout is returned. With stream=True every output line is also written,
    timestamped, to this process's stderr as it arrives (the install log), and
    a silent child produces a heartbeat line. On timeout the whole child tree is
    stopped and StepTimeout names the step, its budget and the last output; the
    full argument list (113 wheel paths for the suite) is never repeated."""
    import threading
    import time
    limit=BUDGETS[budget]
    env=dict(os.environ,PIP_NO_INDEX='1',PIP_DISABLE_PIP_VERSION_CHECK='1',
             HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1')
    # Children never inherit a developer module path; a PowerShell 7 module
    # path also hides cmdlets from a Windows PowerShell 5.1 child, which then
    # rebuilds its own default when the variable is absent.
    for key in [k for k in env if k.upper() in ('PYTHONPATH','PYTHONHOME','PSMODULEPATH')]:
        env.pop(key)
    argv=list(map(str,argv))
    name=Path(argv[0]).name
    process=subprocess.Popen(argv,cwd=cwd,env=env,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,text=True,encoding='utf-8',errors='replace',shell=False,
        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    out,err,lines=[],[],[]
    lock=threading.Lock()
    def pump(pipe,sink,label):
        for line in iter(pipe.readline,''):
            sink.append(line)
            text=line.rstrip('\r\n')
            with lock:
                lines.append((label,text))
                del lines[:-200]
            if stream:
                _progress(name+(' ! ' if label=='err' else ' | ')+text)
        pipe.close()
    readers=[threading.Thread(target=pump,args=(process.stdout,out,'out'),daemon=True),
             threading.Thread(target=pump,args=(process.stderr,err,'err'),daemon=True)]
    for reader in readers: reader.start()
    started=time.monotonic()
    deadline=started+limit
    if stream: _progress(f'{name} started (budget {budget!r} {limit} s)')
    while True:
        remaining=deadline-time.monotonic()
        if remaining<=0:
            _stop_tree(process)
            for reader in readers: reader.join(5)
            elapsed=int(time.monotonic()-started)
            with lock: tail=_tail(lines)
            message=(f'Offline step {budget!r} ({name}) exceeded its {limit} s budget after {elapsed} s; '
                     f'process tree stopped. Last output: {tail or "(none)"}')
            if stream: _progress(message)
            raise StepTimeout(message)
        try:
            process.wait(timeout=min(remaining,HEARTBEAT_S))
            break
        except subprocess.TimeoutExpired:
            if stream:
                _progress(f'{name} still running: {int(time.monotonic()-started)} s of {limit} s budget {budget!r}')
    for reader in readers: reader.join(30)
    if stream: _progress(f'{name} exit {process.returncode} after {int(time.monotonic()-started)} s')
    if process.returncode:
        raise RuntimeError(f'Offline subprocess failed ({name}, exit {process.returncode}): '+''.join(err)[-4000:])
    return ''.join(out)


def _literal_assignment(path,name):
    """Read one top-level string/list literal by AST; the staged code is never imported or run."""
    import ast
    tree=ast.parse(Path(path).read_text(encoding='utf-8'))
    found=[]
    for node in tree.body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in node.targets):
            try: found.append(ast.literal_eval(node.value))
            except ValueError: raise ValueError('suite identity mismatch') from None
    if len(found)!=1: raise ValueError('suite identity mismatch')
    return found[0]


def staged_suite_identity(root):
    version=_literal_assignment(relative(root,'suite/videosuite/__init__.py'),'__version__')
    caps=_literal_assignment(relative(root,'suite/videosuite/cli.py'),'CAPABILITIES')
    if (not isinstance(version,str) or not version or not isinstance(caps,list)
        or not all(isinstance(c,str) and c for c in caps)):
        raise ValueError('suite identity mismatch')
    return dict(version=version,capabilities=caps)


def verify_release(root: Path, manifest: Dict[str,Any], *, smoke: bool=True,
                   expected_channel=None) -> Dict[str,Any]:
    root=Path(root).absolute()
    required={'schema','build_id','install_profile','sources','suite','frontend','backend','locks',
              'files','tools','models','runtimes','required_free_bytes'}
    if (not isinstance(manifest,dict) or not required<=set(manifest)
        or manifest['schema']!='videosuite-app-release/1'
        or not re.fullmatch(r'[A-Za-z0-9_-][A-Za-z0-9_.-]{0,127}',str(manifest['build_id']))
        or manifest['install_profile']!='rtx3050ti-cu126-py311'):
        raise ValueError('invalid release schema/identity')
    channel=manifest.get('build_channel')
    if (channel not in ('release','qa') or type(manifest.get('qa_dirty')) is not bool or
        (expected_channel is not None and channel!=expected_channel) or
        (channel=='release' and manifest.get('qa_dirty') is not False)):
        raise ValueError('invalid release channel or QA identity')
    for kind,entry in [('frontend','dist/index.html'),('backend','app_host.py')]:
        if manifest[kind] != dict(build_id=manifest['build_id'],entry=entry):
            raise ValueError('component build identity mismatch')
    for source in ('comparizer','dashboard'):
        row=manifest['sources'][source]
        if not re.fullmatch('[0-9a-f]{40}',str(row['revision'])) or not re.fullmatch('[0-9a-f]{64}',str(row['tree_hash'])):
            raise ValueError('source identity mismatch')
    suite=manifest['suite']
    if (not isinstance(suite,dict) or suite.get('facts_version')!=3 or suite.get('engine_tag')!='6661bb8f'
        or not isinstance(suite.get('schemas'),dict) or not isinstance(suite.get('rules_versions'),dict)):
        raise ValueError('suite identity mismatch')
    indexed={}
    for row in manifest['files']:
        path=relative(root,row['path'])
        key=row['path'].casefold()
        if key in indexed or type(row.get('size')) is not int or row['size']<0:
            raise ValueError('duplicate/invalid release file')
        if path.stat().st_size!=row['size'] or digest(path)!=row['sha256']:
            raise ValueError('release size/hash mismatch: '+row['path'])
        indexed[key]=row
    actual={p.relative_to(root).as_posix().casefold() for p in root.rglob('*') if p.is_file()}
    if actual != set(indexed)|({'release.json'} if (root/'release.json').exists() else set()):
        raise ValueError('release contains unlisted or missing files')
    essential={'dashboard/app_host.py','dashboard/app_preflight.py','dashboard/dist/index.html',
        'dashboard/app-payload.json','suite/videosuite/__init__.py','suite/videosuite/cli.py','suite/videosuite/offline_runtime.py',
        'suite/videosuite/calibration/__init__.py','suite/videosuite/calibration/catalogue.json',
        'suite/tools/activate_app_release.py','suite/tools/verify_app_release.py','suite/tools/stage_app_payload.py'}
    if not essential<=indexed.keys(): raise ValueError('release package closure incomplete')
    # Version and capabilities are derived from the hash-verified staged suite, never from a literal.
    staged=staged_suite_identity(root)
    if (suite.get('version')!=staged['version'] or not isinstance(suite.get('capabilities'),list)
        or len(suite['capabilities'])!=len(set(suite['capabilities']))
        or set(suite['capabilities'])!=set(staged['capabilities'])
        or 'offline_payload' not in staged['capabilities']):
        raise ValueError('suite identity mismatch')
    for section in ('tools','models'):
        seen=set()
        for row in manifest[section]:
            key=row['path'].casefold()
            if key in seen or key not in indexed or row['sha256']!=indexed[key]['sha256']:
                raise ValueError('invalid '+section+' inventory')
            seen.add(key)
    for key,name in [('suite_sha256','suite/installer/requirements-suite-plan4b.txt'),
                     ('dashboard_sha256','dashboard/requirements-app-lock.txt'),('npm_sha256','dashboard/package-lock.json')]:
        if digest(relative(root,name))!=manifest['locks'][key]:
            raise ValueError('release lock hash mismatch')
    # L6's actual emitter is the sole Dashboard source/component identity authority.
    component=read_json(root/'dashboard/dashboard-manifest.json')
    if (component['schema']!='videosuite-dashboard-artifact/1' or component['build_id']!=manifest['build_id']
        or any(component[k]!=manifest[k] for k in ('frontend','backend'))
        or any(component['source'][k]!=manifest['sources']['dashboard'][k] for k in ('revision','tree_hash'))
        or any(component['locks'][k]!=manifest['locks'][k] for k in component['locks'])):
        raise ValueError('Dashboard artifact identity mismatch')
    for row in component['files']:
        actual_row=indexed.get(('dashboard/'+row['path']).casefold())
        if actual_row is None or any(actual_row[k]!=row[k] for k in ('size','sha256')):
            raise ValueError('Dashboard artifact inventory mismatch')
    spec=importlib.util.spec_from_file_location('_release_offline',relative(root,'suite/videosuite/offline_runtime.py'))
    offline=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(offline)
    errors=offline.verify_offline_assets(manifest,root)
    if errors: raise ValueError('offline assets: '+'; '.join(errors))
    if set(manifest['runtimes'])!={'suite','dashboard'}:
        raise ValueError('private runtime identity mismatch')
    for name in manifest['runtimes'].values():
        if name!='.venv' and not name.startswith('runtimes/'):
            raise ValueError('runtime must be private to the install')
        relative(root.parents[2],name)
    checks=[]
    if smoke:
        install=root.parents[2]
        python=relative(install,manifest['runtimes']['dashboard'])/'Scripts/python.exe'
        code=("import sys,json;from pathlib import Path;sys.path.insert(0,sys.argv[1]);"
              "from app_preflight import preflight;"
              "print(json.dumps(preflight(Path(sys.argv[2]),json.loads(Path(sys.argv[2],'release.json').read_text()),Path(sys.argv[3]))))")
        # Installer supplies its owned temporary verification data root explicitly.
        scratch=os.environ.get('VIDEOLYZER_DATA_ROOT')
        if not scratch: raise ValueError('explicit app data root required for release smoke')
        checks=json.loads(hidden([python,'-I','-B','-c',code,root/'dashboard',root,scratch],budget='preflight'))
        if not checks or any(c['status']!='ok' for c in checks):
            raise ValueError('release preflight refused: '+json.dumps(checks))
    return dict(schema='videosuite-app-verification/1',build_id=manifest['build_id'],
                releasable=channel=='release',build_channel=channel,checks=checks,smoke=smoke)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--no-smoke',action='store_true')
    parser.add_argument('--channel',choices=('release','qa'),default='release')
    args=parser.parse_args()
    print(json.dumps(verify_release(args.root,read_json(args.root/'release.json'),
                                   smoke=not args.no_smoke,expected_channel=args.channel)))


if __name__=='__main__': main()
