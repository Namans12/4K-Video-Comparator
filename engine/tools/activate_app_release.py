"""Atomic current/previous pointers under the launcher's per-user maintenance lease."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import secrets
import sys
import tempfile
from typing import Optional

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
from verify_app_release import digest, hidden, read_json, relative, verify_release


@contextmanager
def maintenance_lease(install_root):
    setup=Path(__file__).resolve().parents[1]/'setup'
    sys.path.insert(0,str(setup))
    from app_instance import acquire_instance,current_user_sid
    lease=acquire_instance(current_user_sid(),'maintenance')
    try:
        if not lease.primary:
            raise RuntimeError('App is active; use Quit before upgrade (including comparisons/calibration)')
        # The same existing exclusive lock used by standalone Calibration writes.
        suite=Path(__file__).resolve().parents[1]
        if not (suite/'videosuite/calibration/lock.py').is_file():
            pointer=read_json(Path(install_root)/'app/current.json')
            suite=relative(install_root,pointer['release'])/'suite'
        sys.path.insert(0,str(suite))
        from videosuite.calibration.lock import locked
        settings=Path(os.environ.get('VIDEOSUITE_SETTINGS') or
            str(Path(os.environ['LOCALAPPDATA'])/'VideoComparator/suite/settings.json'))
        with locked(settings,timeout_s=0): yield
    finally:
        lease.close()
        sys.path.remove(str(setup))
        if 'suite' in locals(): sys.path.remove(str(suite))


def atomic(path,data):
    path=Path(path)
    relative(path.parent,path.name)
    temporary=path.with_name(path.name+'.'+secrets.token_hex(8)+'.tmp')
    try:
        with temporary.open('xb') as stream:
            stream.write(data);stream.flush();os.fsync(stream.fileno())
        os.replace(temporary,path)
    finally:
        if temporary.exists(): temporary.unlink()


def install_launchers(root,release):
    saved=[]
    try:
        for name in ('setup/launch_app.pyw','setup/app_launcher.py','setup/app_instance.py',
                     'tools/activate_app_release.py','tools/verify_app_release.py','tools/stage_app_payload.py'):
            target=relative(root,name)
            target.parent.mkdir(parents=True,exist_ok=True)
            saved.append((target,target.read_bytes() if target.exists() else None))
            atomic(target,relative(release,'suite/'+name).read_bytes())
        return saved
    except Exception:
        restore(saved)
        raise


def restore(saved):
    for path,data in reversed(saved):
        if data is None:
            if path.exists(): path.unlink()
        else: atomic(path,data)


def launcher_health(root):
    # Resolve through the actual new stable launcher in a disposable process.
    # Live socket/browser readiness is reserved for V-L3; never start a server here.
    manifest=read_json(root/'app/current.json')
    python=relative(root,manifest['runtimes']['dashboard'])/'Scripts/python.exe'
    code="import sys;from pathlib import Path;sys.path.insert(0,sys.argv[1]);from app_launcher import resolve_release;resolve_release(Path(sys.argv[2]));print('verified launcher')"
    hidden([python,'-I','-B','-c',code,root/'setup',root],budget='launcher_resolution')


def install_shortcuts(root):
    """Create fixed per-user links only after health; return byte rollback evidence."""
    folders=[Path(os.environ['APPDATA'])/'Microsoft/Windows/Start Menu/Programs',
             Path(os.environ['USERPROFILE'])/'Desktop']
    pointer=read_json(root/'app/current.json')
    manifest=read_json(relative(root,pointer['release'])/'release.json')
    icon=relative(root,pointer['release'])/'suite/assets/app.ico'
    link_name='4K Video Comparator QA.lnk' if manifest.get('build_channel')=='qa' else '4K Video Comparator.lnk'
    saved=[]
    try:
        for folder in folders:
            path=relative(folder,link_name)
            folder.mkdir(parents=True,exist_ok=True)
            saved.append((path,path.read_bytes() if path.exists() else None))
            temporary=folder/('VideoSuite-'+secrets.token_hex(8)+'.lnk')
            # Values use process environment, never string interpolation into shell code.
            code=("$s=(New-Object -ComObject WScript.Shell).CreateShortcut($env:VC_LINK);"
                  "$s.TargetPath=$env:VC_TARGET;$s.Arguments=$env:VC_ARGUMENTS;"
                  "$s.WorkingDirectory=$env:VC_WORKING;$s.WindowStyle=7;"
                  "if($env:VC_ICON){$s.IconLocation=$env:VC_ICON+',0'};$s.Save()")
            environment={key:os.environ.get(key) for key in ('VC_LINK','VC_TARGET','VC_ARGUMENTS','VC_WORKING','VC_ICON')}
            try:
                os.environ.update(VC_LINK=str(temporary),VC_TARGET=str(root/'python/pythonw.exe'),
                    VC_ARGUMENTS='"'+str(root/'setup/launch_app.pyw')+'"',VC_WORKING=str(root),VC_ICON=str(icon) if icon.exists() else '')
                hidden([Path(os.environ['SystemRoot'])/'System32/WindowsPowerShell/v1.0/powershell.exe',
                        '-NoProfile','-NonInteractive','-Command',code],budget='shortcut')
                atomic(path,temporary.read_bytes())
            finally:
                for key,value in environment.items():
                    if value is None: os.environ.pop(key,None)
                    else: os.environ[key]=value
                if temporary.exists(): temporary.unlink()
        return saved
    except Exception:
        restore(saved)
        raise


def activate_release(install_root: Path, release_id: str, *, expected_previous: Optional[str], _leased=False) -> None:
    if not _leased:
        with maintenance_lease(install_root):
            return activate_release(install_root,release_id,expected_previous=expected_previous,_leased=True)
    root=Path(install_root).absolute()
    release=relative(root,'app/releases/'+release_id)
    manifest=read_json(release/'release.json')
    if manifest['build_id']!=release_id: raise ValueError('release identity mismatch')
    current=relative(root,'app/current.json')
    previous=relative(root,'app/previous.json')
    old=current.read_bytes() if current.exists() else None
    old_previous=previous.read_bytes() if previous.exists() else None
    pointer=json.loads(old) if old else None
    if (pointer['build_id'] if pointer else None)!=expected_previous:
        raise RuntimeError('current release changed; refusing stale upgrade')
    verify_release(release,manifest)
    selected=dict(schema='videosuite-app-pointer/1',install_id=pointer['install_id'] if pointer else secrets.token_hex(16),
        build_id=release_id,release='app/releases/'+release_id,manifest_sha256=digest(release/'release.json'),runtimes=manifest['runtimes'])
    launchers=[]
    shortcuts=[]
    try:
        launchers=install_launchers(root,release)
        if old is not None: atomic(previous,old)
        atomic(current,(json.dumps(selected,indent=2)+'\n').encode())
        launcher_health(root)
        shortcuts=install_shortcuts(root)
    except Exception:
        # Current is restored first; never leave a new pointer after reporting failure.
        restore([(previous,old_previous),(current,old)])
        restore(launchers)
        restore(shortcuts)
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--install-root',type=Path,required=True)
    parser.add_argument('--release-id',required=True)
    parser.add_argument('--expected-previous')
    args=parser.parse_args()
    if os.environ.get('VIDEOLYZER_DATA_ROOT'):
        activate_release(args.install_root,args.release_id,expected_previous=args.expected_previous)
    else:
        # Standalone rollback also works from a fresh shell. Never smoke against
        # the owner's persistent app data; remove only this newly owned directory.
        with tempfile.TemporaryDirectory(prefix='VideoComparator-verification-') as scratch:
            os.environ['VIDEOLYZER_DATA_ROOT']=scratch
            try:
                activate_release(args.install_root,args.release_id,expected_previous=args.expected_previous)
            finally:
                os.environ.pop('VIDEOLYZER_DATA_ROOT',None)


if __name__=='__main__': main()
