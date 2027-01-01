"""Offline installer and conservative peak-space regressions; no real install."""
from pathlib import Path
import os
import sys

import pytest

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools'))
import stage_app_payload as stage

# The installer really runs provision.ps1 with this exact shell (Inno Exec of
# {sys}\WindowsPowerShell\v1.0\powershell.exe), so native-argument regressions
# must run here, not only under PowerShell 7.
WINDOWS_POWERSHELL=Path(os.environ.get('SystemRoot',r'C:\Windows'))/'System32/WindowsPowerShell/v1.0/powershell.exe'
# The exact pre-fix verification statement that failed in the installed QA run.
OLD_VERIFY_LINE="& $python -I -B -c 'import sys;assert sys.version_info[:3]==(3,11,9);print(\"private Python verified\")'"


def _scratch_env(temp):
    env=dict(os.environ)
    env['TEMP']=env['TMP']=str(temp)
    return env


def _read_log(path):
    data=Path(path).read_bytes()
    assert b'\x00' not in data, 'bootstrap log mixes UTF-16 into the text log'
    return data.decode('utf-8-sig',errors='strict')


def _shells():
    import shutil
    shells=[pytest.param(str(WINDOWS_POWERSHELL),id='windows-powershell-5.1')]
    pwsh=shutil.which('pwsh')
    shells.append(pytest.param(pwsh,id='pwsh',marks=pytest.mark.skipif(not pwsh,reason='PowerShell 7 not installed')))
    return shells


def _run_ps(shell,script,*args,env=None,timeout=60):
    import subprocess
    return subprocess.run([shell,'-NoProfile','-ExecutionPolicy','Bypass','-File',str(script),*map(str,args)],
        capture_output=True,text=True,timeout=timeout,creationflags=subprocess.CREATE_NO_WINDOW,env=env)


def test_release_space_has_no_qa_drive_or_ledger(monkeypatch, tmp_path):
    monkeypatch.setattr(stage, 'fixed_local_drive', lambda *_: pytest.fail('QA drive queried'))
    result = stage.check_install_space(tmp_path, required_bytes=123, free_bytes=123)
    assert result['required_bytes'] == 123
    ledger = stage.check_remaining_peak(channel='release', reuse=True,
        free_by_drive={'C':100*stage.GIB, 'D':100*stage.GIB})
    assert set(ledger['required_bytes']) == {'C', 'D'}
    assert not any(key.startswith('qa') for key in ledger['budgets'])
    with pytest.raises(ValueError, match='space'):
        stage.check_install_space(tmp_path, required_bytes=123, free_bytes=122)


@pytest.mark.parametrize('channel', ['release', 'qa'])
def test_actual_compile_channels_isolate_identity_and_extraction(tmp_path, channel):
    import json
    import shutil
    import subprocess
    import os
    import tempfile
    if os.environ.get('PLAN4B_COMPILE_SCRATCH'):
        tmp_path = Path(tempfile.mkdtemp(prefix='compile-'+channel+'-', dir=os.environ['PLAN4B_COMPILE_SCRATCH']))
    compiler = Path(r'C:\Users\naman\AppData\Local\Programs\Inno Setup 6\ISCC.exe')
    assert compiler.is_file(), 'Installed approved compiler required; never download'
    source = tmp_path / 'installer'
    source.mkdir()
    assets = tmp_path / 'assets'
    assets.mkdir()
    shutil.copyfile(ROOT / 'assets/app.ico', assets / 'app.ico')
    script = source / 'VideoComparator.iss'
    script.write_text((ROOT / 'installer/VideoComparator.iss').read_text() +
                      '\n#expr SaveToFile(AddBackslash(SourcePath) + "compiled.iss")\n')
    payload = tmp_path / 'stage'
    info = payload / 'source/installer/INSTALL_INFO.txt'
    info.parent.mkdir(parents=True)
    info.write_text('Synthetic compile fixture; never execute the output.')
    (payload / 'compile.ini').write_text('[Build]\nChannel=' + channel + '\n')
    args = [str(compiler), '/Q', '/O' + str(tmp_path / 'output'),
            '/DStageRoot=' + str(payload), '/DBuildId=fixture', '/DBuildStamp=unit',
            '/DBuildChannel=' + channel]
    qa_root = tmp_path / 'owned-qa'
    if channel == 'qa':
        args += ['/DQARoot=' + str(qa_root), '/DERequired=1']
    result = subprocess.run(args + [str(script)], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    compiled = (source / 'compiled.iss').read_text()
    production = 'AppId={{7D3A6C52-5B1E-4F0A-9C77-2E41B8A0D6F3}'
    if channel == 'release':
        assert production in compiled
        assert str(qa_root) not in compiled
        assert 'E:\\' not in compiled.split('[Code]', 1)[1]
        assert "ExpandConstant('{tmp}')" in compiled
        executable = next((tmp_path / 'output').glob('*.exe')).read_bytes()
        for encoding in ('utf-8', 'utf-16-le'):
            assert str(qa_root).encode(encoding) not in executable
            assert str(tmp_path).encode(encoding) not in executable
    else:
        assert production not in compiled
        assert 'AppId={{2E683289-D7BF-49A5-B526-09E801CE7B9E}' in compiled
        assert 'QA ONLY' in compiled
        assert '4K Video Comparator QA.lnk' in compiled
        assert str(qa_root) in compiled
        assert 'function PrepareToInstall' in compiled
        assert 'QA requires an explicit QA-owned QAPythonDir.' in compiled
    # Both channels compile the provisioning-failure propagation (exit code,
    # visible message, pre-written bootstrap log); see the static test below.
    code = compiled.split('[Code]', 1)[1]
    assert 'function GetCustomSetupExitCode: Integer;' in code
    assert 'SetupLogging=yes' in compiled.split('[Code]', 1)[0]
    assert 'SuppressibleMsgBox(' in code and 'SaveStringToFile(BootstrapLog' in code
    # Setup's Windows PowerShell gets its own module path (task InstFix2).
    assert "SetEnvironmentVariableW@kernel32.dll" in code and "SetEnvironmentVariable('PSModulePath'" in code
    # The compiler refuses a channel disagreeing with its staged seal.
    (payload / 'compile.ini').write_text('[Build]\nChannel=foreign\n')
    refused = subprocess.run(args + [str(script)], capture_output=True, text=True, timeout=60)
    assert refused.returncode != 0


def test_qa_python_bootstrap_never_launches_registration_installer():
    text = (ROOT / 'installer/provision.ps1').read_text()
    assert 'function Initialize-PrivatePython' in text
    qa = text.split('function Initialize-PrivatePython', 1)[1].split('$signature=', 1)[0]
    assert 'QAPythonDir' in qa and 'Copy-Item' in qa
    assert 'Start-Process' not in qa


@pytest.mark.parametrize('existing', [False, True])
def test_actual_qa_bootstrap_copies_without_installer_or_registry_calls(tmp_path, existing):
    import subprocess
    code = r'''
$ErrorActionPreference='Stop'
$tokens=$null;$errors=$null
$ast=[Management.Automation.Language.Parser]::ParseFile($args[0],[ref]$tokens,[ref]$errors)
if($errors.Count) {throw $errors[0]}
$node=$ast.Find({param($n) $n -is [Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq 'Initialize-PrivatePython'},$true)
Invoke-Expression $node.Extent.Text
function Start-Process {throw 'Installer execution forbidden'}
function Set-ItemProperty {throw 'Registry mutation forbidden'}
function New-ItemProperty {throw 'Registry mutation forbidden'}
$qaRoot=$args[1]
$source=Join-Path $qaRoot 'private-seed'
$target=Join-Path $qaRoot 'private-target'
[IO.Directory]::CreateDirectory($source) | Out-Null
[IO.File]::WriteAllText((Join-Path $source 'python.exe'),'synthetic Python bytes; never execute')
if($args[2] -eq 'True') {
    [IO.Directory]::CreateDirectory($target) | Out-Null
    [IO.File]::WriteAllText((Join-Path $target 'python.exe'),'synthetic Python bytes; never execute')
}
Initialize-PrivatePython -Channel qa -QAPythonDir $source -PythonDir $target -Installer 'forbidden.exe' -VerifyPython {param($path) if(-not (Test-Path -LiteralPath (Join-Path $path 'python.exe'))) {throw 'missing'}}
if([IO.File]::ReadAllText((Join-Path $target 'python.exe')) -ne 'synthetic Python bytes; never execute') {throw 'Copy mismatch'}
try {Initialize-PrivatePython -Channel qa -PythonDir $target -Installer 'forbidden.exe';throw 'expected refusal'} catch {if($_ -notmatch 'explicitly prepared') {throw}}
try {Initialize-PrivatePython -Channel qa -QAPythonDir (Split-Path -Parent $qaRoot) -PythonDir $target -Installer 'forbidden.exe';throw 'expected refusal'} catch {if($_ -notmatch 'QA-owned') {throw}}
try {Initialize-PrivatePython -Channel qa -QAPythonDir $source -PythonDir (Split-Path -Parent $qaRoot) -Installer 'forbidden.exe';throw 'expected refusal'} catch {if($_ -notmatch 'QA-owned') {throw}}
$junction=Join-Path $qaRoot 'seed-link'
New-Item -ItemType Junction -Path $junction -Target $source | Out-Null
try {Initialize-PrivatePython -Channel qa -QAPythonDir $junction -PythonDir $target -Installer 'forbidden.exe';throw 'expected refusal'} catch {if($_ -notmatch 'reparse') {throw}}
'PASS QA copied; no installer or registry call'
'''
    script = tmp_path / 'qa-bootstrap.ps1'
    script.write_text(code, encoding='utf-8')
    result = subprocess.run(['powershell.exe', '-NoProfile', '-File', str(script),
        str(ROOT / 'installer/provision.ps1'), str(tmp_path), str(existing)], capture_output=True, text=True,
        timeout=30, creationflags=subprocess.CREATE_NO_WINDOW)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'PASS QA copied' in result.stdout


def test_qa_provision_refuses_missing_python_source_before_any_payload_access(tmp_path):
    import os
    import subprocess
    temp = tmp_path / 'temp'
    temp.mkdir()
    result = subprocess.run(['powershell.exe', '-NoProfile', '-File',
        str(ROOT / 'installer/provision.ps1'), '-Channel', 'qa',
        '-OfflinePayload', str(tmp_path / 'absent'), '-Manifest', str(tmp_path / 'absent.json'),
        '-InstallDir', str(tmp_path / 'target')], capture_output=True, text=True,
        timeout=30, creationflags=subprocess.CREATE_NO_WINDOW, env=_scratch_env(temp))
    assert result.returncode != 0
    assert 'QA requires QAPythonDir with an explicitly prepared QA-owned Python' in result.stderr
    assert not (tmp_path / 'target').exists()
    # Without an explicit -BootstrapLog the refusal still leaves a readable
    # log in the (scratch) per-user temp folder.
    logs = list(temp.glob('VideoComparator-bootstrap-*.log'))
    assert len(logs) == 1
    text = _read_log(logs[0])
    assert 'PROVISION FAILED' in text and 'QA requires QAPythonDir' in text


def test_qa_entry_requires_explicit_seed_even_for_existing_python(tmp_path):
    """Exercise the entry before maintenance/native work with safe fake I/O."""
    import subprocess
    code = r'''
$ErrorActionPreference='Stop'
$hash='a'*64
function Resolve-Path {param($LiteralPath) [pscustomobject]@{Path='E:\plan4b-qa-fixture\payload'}}
function Get-Content {param($LiteralPath,[switch]$Raw)
    if($LiteralPath -eq 'manifest.json') {return '{"schema":"videosuite-app-release/1","build_channel":"qa","qa_dirty":false}'}
    if($LiteralPath -like '*acquisitions.json') {return ('{"artifacts":[{"id":"local-python","sha256":"'+$hash+'"}]}')}
    if($LiteralPath -like '*space-state.json') {return '{"build_channel":"qa","qa_root":"E:\\plan4b-qa-fixture","required_bytes":{}}'}
    throw 'Unexpected file read'
}
function Get-FileHash {param($LiteralPath,$Algorithm) [pscustomobject]@{Hash=$hash}}
function Get-CimInstance {param($ClassName,$Filter) [pscustomobject]@{DriveType=3}}
function Test-Path {param($LiteralPath) return $true}
function Start-Transcript {throw 'Native work reached without explicit seed'}
function Start-Process {throw 'Installer execution forbidden'}
$env:VIDEOSUITE_SETTINGS=Join-Path $args[1] 'settings.json'
$env:VIDEOSUITE_CALIBRATION=Join-Path $args[1] 'calibration.json'
$env:VIDEOLYZER_DATA_ROOT=Join-Path $args[1] 'app'
try {
    & $args[0] -Channel qa -OfflinePayload 'fixture' -Manifest 'manifest.json' -InstallDir 'E:\plan4b-qa-fixture\install'
    throw 'Expected missing QAPythonDir refusal'
} catch {
    if($_ -notmatch 'requires.*QAPythonDir') {throw}
}
'PASS explicit QA seed required before existing-runtime/native work'
'''
    script = tmp_path / 'qa-entry.ps1'
    script.write_text(code, encoding='utf-8')
    temp = tmp_path / 'temp'
    temp.mkdir()
    result = subprocess.run(['powershell.exe', '-NoProfile', '-File', str(script),
        str(ROOT / 'installer/provision.ps1'), str(tmp_path)], capture_output=True, text=True,
        timeout=30, creationflags=subprocess.CREATE_NO_WINDOW, env=_scratch_env(temp))
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'PASS explicit QA seed required' in result.stdout


def test_provision_never_runs_online_or_deletes_existing_suite_env():
    text=(ROOT/'installer/provision.ps1').read_text(encoding='utf-8')
    assert all(flag in text for flag in ('OfflinePayload','Manifest','InstallDir'))
    assert 'setup_windows.ps1' not in text
    assert 'Invoke-WebRequest' not in text and 'Invoke-RestMethod' not in text
    assert 'Remove-Item' not in text
    assert '--provision' in text
    assert 'Start-Transcript' in text and 'BootstrapLog' in text
    assert '-BootstrapLog' in (ROOT/'installer/VideoComparator.iss').read_text(encoding='utf-8')
    source=(ROOT/'tools/stage_app_payload.py').read_text(encoding='utf-8')
    assert "'--no-index'" in source and "'--find-links'" in source and "'--no-deps'" in source


def test_inno_keeps_appid_and_primary_shortcuts_use_pythonw():
    text=(ROOT/'installer/VideoComparator.iss').read_text(encoding='utf-8')
    assert 'AppId={{7D3A6C52-5B1E-4F0A-9C77-2E41B8A0D6F3}' in text
    assert 'pythonw.exe' in text and 'launch_app.pyw' in text
    assert 'SW_SHOWNORMAL' not in text and 'SW_HIDE' in text
    assert '{localappdata}\\VideoComparator\\suite' not in text
    assert 'filesandordirs; Name: "{app}"' not in text


@pytest.mark.parametrize('reuse',[True,False,None])
@pytest.mark.parametrize('drive',['C','D','E'])
@pytest.mark.parametrize('phase',['build','provision','backup'])
def test_build_provision_and_backup_stop_below_per_drive_remaining_peak_plus_margin(tmp_path, monkeypatch, reuse, drive, phase):
    gib=1024**3
    exact={'D':int((40.5 if reuse is True else 48.5)*gib),'C':3*gib,'E':27*gib+4345127885}
    assert stage.check_remaining_peak(reuse=reuse,free_by_drive=exact,phase=phase)
    below=dict(exact);below[drive]-=1
    calls=[]
    with pytest.raises(ValueError,match='space'):
        stage.check_remaining_peak(reuse=reuse,free_by_drive=below,phase=phase)
        calls.append('next-copy-env-backup-or-switch')
    assert calls==[]
    import contextlib
    original=stage.check_remaining_peak
    monkeypatch.setattr(stage,'check_remaining_peak',lambda **kw: original(reuse=reuse,free_by_drive=below,phase=phase))
    monkeypatch.setattr(stage,'check_install_space',lambda *a,**kw: original(reuse=reuse,free_by_drive=below,phase=phase))
    monkeypatch.setattr(stage,'maintenance_lease',lambda *a: contextlib.nullcontext())
    monkeypatch.setattr(stage,'copy_release',lambda *a,**kw:calls.append('copy'))
    monkeypatch.setattr(stage,'create_runtimes',lambda *a,**kw:calls.append('env'))
    root=tmp_path/'install'
    root.mkdir()
    current=root/'app/current.json'
    current.parent.mkdir()
    current.write_text('{"build_id":"previous"}')
    (tmp_path/'payload').mkdir()
    (tmp_path/'payload/acquisitions.json').write_text('{"runtime_reuse":{"proven":true}}')
    with pytest.raises(ValueError,match='space'):
        stage.provision_release(tmp_path/'payload',{'build_id':'next','build_channel':'release'},root)
    assert calls==[] and current.read_text()=='{"build_id":"previous"}'
    monkeypatch.setattr(stage,'check_remaining_peak',original)
    # Measured expansion increases a component before any write. Credits are
    # component-scoped materialized bytes, never applied twice to a threshold.
    measured={'staging':5*gib}
    with pytest.raises(ValueError,match='space'):
        stage.check_remaining_peak(reuse=reuse,free_by_drive=exact,phase=phase,measured=measured)
    credited=dict(exact);credited['D']-=gib
    ledger=stage.check_remaining_peak(reuse=reuse,free_by_drive=credited,phase=phase,materialized={'staging':gib})
    assert ledger['required_bytes']['D']==exact['D']-gib
    with pytest.raises(ValueError,match='credit'):
        stage.check_remaining_peak(reuse=reuse,free_by_drive=exact,phase=phase,materialized={'staging':5*gib})


def test_qa_drive_must_be_fixed_before_any_space_or_write(tmp_path,monkeypatch):
    monkeypatch.setattr(stage,'fixed_local_drive',lambda drive:False)
    monkeypatch.setattr(stage.shutil,'disk_usage',lambda *a:pytest.fail('space queried before fixed-disk refusal'))
    with pytest.raises(ValueError,match='fixed local'):
        stage.check_remaining_peak()


@pytest.mark.parametrize('acquired',[False,True])
def test_actual_bootstrap_mutex_precedes_python_creation_and_releases_on_failure(tmp_path,acquired):
    import subprocess
    code=r'''
$ErrorActionPreference='Stop'
$tokens=$null;$errors=$null
$ast=[Management.Automation.Language.Parser]::ParseFile($args[0],[ref]$tokens,[ref]$errors)
$node=$ast.Find({param($n) $n -is [Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq 'Invoke-BootstrapMaintenance'},$true)
if(-not $node){throw 'Missing bootstrap maintenance lease'}
Invoke-Expression $node.Extent.Text
$global:events=New-Object Collections.ArrayList
$global:acquired=$args[1] -eq 'True'
$mutex=New-Object psobject
$mutex | Add-Member ScriptMethod WaitOne {param($ms) return $global:acquired}
$mutex | Add-Member ScriptMethod ReleaseMutex {[void]$global:events.Add('release')}
$mutex | Add-Member ScriptMethod Dispose {[void]$global:events.Add('dispose')}
try {Invoke-BootstrapMaintenance -MutexFactory {$mutex} -Body {[void]$global:events.Add('create-python');throw 'injected'}} catch {}
ConvertTo-Json -InputObject @($global:events) -Compress
'''
    script=tmp_path/'check.ps1'
    script.write_text(code,encoding='utf-8')
    result=subprocess.run(['powershell.exe','-NoProfile','-File',str(script),str(ROOT/'installer/provision.ps1'),str(acquired)],
        capture_output=True,text=True,timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
    assert result.returncode==0,result.stderr
    import json
    assert json.loads(result.stdout)==(['create-python','release','dispose'] if acquired else ['dispose'])


@pytest.mark.parametrize('known_reuse',[False,True])
def test_unknown_runtime_uses_replacement_budget_before_copy(tmp_path,monkeypatch,known_reuse):
    import contextlib
    import json
    root=tmp_path/'install'
    root.mkdir()
    payload=tmp_path/'payload'
    payload.mkdir()
    (payload/'acquisitions.json').write_text('{"runtime_reuse":{"proven":true}}')
    if known_reuse:
        exe=root/'.venv/Scripts/python.exe'
        exe.parent.mkdir(parents=True)
        exe.write_bytes(b'synthetic private runtime')
    calls=[]
    monkeypatch.setattr(stage,'maintenance_lease',lambda *a:contextlib.nullcontext())
    monkeypatch.setattr(stage,'runtime_matches',lambda *a,**k:known_reuse)
    monkeypatch.setattr(stage,'check_install_space',lambda *a,**kw:calls.append(('space',kw['reuse'])))
    monkeypatch.setattr(stage,'copy_release',lambda *a:calls.append(('copy',None)))
    def stop(phase): raise RuntimeError('after guarded copy')
    with pytest.raises(RuntimeError,match='guarded copy'):
        stage.provision_release(payload,{'build_id':'new','build_channel':'release'},root,fault=stop)
    assert calls==[('space',known_reuse),('copy',None)]


def test_provision_carries_materialized_build_ledger_without_recrediting(tmp_path,monkeypatch):
    import contextlib
    import json
    root=tmp_path/'install'
    root.mkdir()
    payload=tmp_path/'payload'
    payload.mkdir()
    original={'acquisition':123,'staging':456,'outputs':789}
    (payload/'space-state.json').write_text(json.dumps({'build_channel':'qa','qa_root':str(tmp_path),
        'materialized':original,'budgets':{'staging':999}}))
    (payload/'acquisitions.json').write_text('{"runtime_reuse":{"proven":true}}')
    calls=[]
    monkeypatch.setattr(stage,'maintenance_lease',lambda *a:contextlib.nullcontext())
    monkeypatch.setattr(stage,'validate_qa_root',lambda root:Path(root))
    monkeypatch.setattr(stage,'check_remaining_peak',lambda **kw:calls.append(kw))
    monkeypatch.setattr(stage,'copy_release',lambda *a:None)
    def stop(phase):raise RuntimeError('after first gate')
    with pytest.raises(RuntimeError,match='first gate'):
        stage.provision_release(payload,{'build_id':'new','build_channel':'qa'},root,fault=stop)
    assert len(calls)==1
    assert {k:calls[0]['materialized'][k] for k in original}==original
    assert calls[0]['measured']['staging']==999


# --- Native-argument quoting under the installer's real shell (task InstFix) ---

def test_old_double_quoted_python_one_liner_breaks_under_windows_powershell_51(tmp_path):
    """Characterizes the installed-QA failure: PS 5.1 strips the embedded
    double quotes, Python receives ``print(private`` and exits non-zero."""
    assert WINDOWS_POWERSHELL.is_file()
    script=tmp_path/'old-line.ps1'
    script.write_text('$python=$args[0]\n'+OLD_VERIFY_LINE+'\n'
        '"EXIT $LASTEXITCODE"\n"PS $($PSVersionTable.PSVersion.Major).$($PSVersionTable.PSVersion.Minor)"\n',encoding='utf-8')
    result=_run_ps(str(WINDOWS_POWERSHELL),script,sys.executable)
    assert 'PS 5.1' in result.stdout
    assert 'EXIT 0' not in result.stdout and 'EXIT ' in result.stdout
    assert 'SyntaxError' in result.stderr and 'print(private' in result.stderr
    assert 'private Python verified' not in result.stdout


@pytest.mark.parametrize('shell',_shells())
def test_private_python_probe_survives_native_argument_passing(tmp_path,shell):
    """Runs provision.ps1's actual probe function through the real native
    call path; the stand-in interpreter is this test's own Python."""
    actual=sys.version_info[:3]
    code=r'''
$ErrorActionPreference='Stop'
$tokens=$null;$errors=$null
$ast=[Management.Automation.Language.Parser]::ParseFile($args[0],[ref]$tokens,[ref]$errors)
if($errors.Count) {throw $errors[0]}
$node=$ast.Find({param($n) $n -is [Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq 'Test-PrivatePythonVersion'},$true)
if(-not $node) {throw 'Missing Test-PrivatePythonVersion'}
Invoke-Expression $node.Extent.Text
$ok=Test-PrivatePythonVersion -PythonExe $args[1] -Expected @([int]$args[2],[int]$args[3],[int]$args[4])
$other=Test-PrivatePythonVersion -PythonExe $args[1] -Expected @(3,99,0)
# A missing interpreter must never pass on a stale exit code.
& $args[1] -I -B -c 'import sys' | Out-Null
$missing=Test-PrivatePythonVersion -PythonExe (Join-Path $args[5] 'absent\python.exe') -Expected @([int]$args[2],[int]$args[3],[int]$args[4])
"RESULT $ok $other $missing"
"PS $($PSVersionTable.PSVersion.Major)"
'''
    script=tmp_path/'probe.ps1'
    script.write_text(code,encoding='utf-8')
    result=_run_ps(shell,script,ROOT/'installer/provision.ps1',sys.executable,*actual,tmp_path)
    assert result.returncode==0,result.stdout+result.stderr
    assert 'RESULT True False False' in result.stdout,result.stdout+result.stderr
    assert 'SyntaxError' not in result.stderr
    if shell==str(WINDOWS_POWERSHELL):
        assert 'PS 5' in result.stdout


def test_old_redirected_native_stderr_aborts_under_windows_powershell_51(tmp_path):
    """Characterizes the second PS 5.1 hazard on the provision path: with
    ErrorActionPreference Stop, one stderr line from a redirected native child
    becomes a terminating NativeCommandError (the old stage_app_payload call)."""
    script=tmp_path/'old-redirect.ps1'
    script.write_text("$ErrorActionPreference='Stop'\n"
        "& $args[0] -I -B -c 'import sys;sys.stderr.write(chr(119)+chr(10))' *> (Join-Path $args[1] 'log.txt')\n"
        "'REACHED'\n",encoding='utf-8')
    result=_run_ps(str(WINDOWS_POWERSHELL),script,sys.executable,tmp_path)
    assert result.returncode!=0 and 'REACHED' not in result.stdout
    assert 'NativeCommandError' in result.stderr


@pytest.mark.parametrize('shell',_shells())
def test_provision_stage_call_tolerates_stderr_and_keeps_exit_code(tmp_path,shell):
    code=r'''
$ErrorActionPreference='Stop'
$tokens=$null;$errors=$null
$ast=[Management.Automation.Language.Parser]::ParseFile($args[0],[ref]$tokens,[ref]$errors)
if($errors.Count) {throw $errors[0]}
$node=$ast.Find({param($n) $n -is [Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq 'Invoke-LoggedNative'},$true)
if(-not $node) {throw 'Missing Invoke-LoggedNative'}
Invoke-Expression $node.Extent.Text
$probe='import sys;sys.stderr.write(chr(119)*3+chr(10));print(sys.argv[1]);sys.exit(int(sys.argv[2]))'
$ok=Invoke-LoggedNative $args[1] @('-I','-B','-c',$probe,$args[2],'0') $args[3]
$bad=Invoke-LoggedNative $args[1] @('-I','-B','-c',$probe,$args[2],'7') $args[4]
try {Invoke-LoggedNative (Join-Path $args[2] 'absent.exe') @('-V') $args[4];$missing='ran'} catch {$missing='refused'}
"RESULT $ok $bad $missing"
'''
    script=tmp_path/'logged.ps1'
    script.write_text(code,encoding='utf-8')
    spaced=str(tmp_path/'Install With Spaces')
    ok_log,bad_log=tmp_path/'ok log.txt',tmp_path/'bad log.txt'
    result=_run_ps(shell,script,ROOT/'installer/provision.ps1',sys.executable,spaced,ok_log,bad_log)
    assert result.returncode==0,result.stdout+result.stderr
    assert 'RESULT 0 7 refused' in result.stdout,result.stdout+result.stderr
    for log in (ok_log,bad_log):
        data=log.read_bytes()
        text=data.decode('utf-16') if data[:2]==b'\xff\xfe' else data.decode('utf-8-sig')
        assert 'www' in text and spaced in text


def test_provision_verifies_python_only_through_the_quote_free_probe():
    text=(ROOT/'installer/provision.ps1').read_text(encoding='utf-8')
    assert 'print("private Python verified")' not in text
    probe=text.split('function Test-PrivatePythonVersion',1)[1].split('\nfunction ',1)[0]
    assert '[int[]]$Expected=@(3,11,9)' in probe
    # Both former one-liners (QA seed check and post-bootstrap check) now use it.
    assert text.count('Test-PrivatePythonVersion ')>=2
    assert "-c 'import sys" not in text
    # The stage/activation child runs through the stderr-tolerant wrapper.
    assert "$stageExit=Invoke-LoggedNative $python @('-I','-B'" in text
    assert '*> $log' not in text
    # Python writes install_log.txt itself (UTF-8, streamed); PowerShell's own
    # capture of the child goes to a separate console file.
    assert "'--log',$log" in text and 'install_console.txt' in text


def test_installer_scripts_pass_no_embedded_double_quotes_to_native_commands(tmp_path):
    """Any constant argument containing a double quote that reaches a native
    command through PowerShell's argument passing is mangled by PS 5.1."""
    code=r'''
$ErrorActionPreference='Stop'
$found=@()
foreach($file in $args) {
    $tokens=$null;$errors=$null
    $ast=[Management.Automation.Language.Parser]::ParseFile($file,[ref]$tokens,[ref]$errors)
    if($errors.Count) {throw "$file : $($errors[0])"}
    $commands=$ast.FindAll({param($n) $n -is [Management.Automation.Language.CommandAst]},$true)
    foreach($command in $commands) {
        $native=$command.InvocationOperator -eq [Management.Automation.Language.TokenKind]::Ampersand -or
            $command.GetCommandName() -eq 'Get-NativeOutput'
        if(-not $native) {continue}
        foreach($element in @($command.CommandElements | Select-Object -Skip 1)) {
            if($element -is [Management.Automation.Language.ScriptBlockExpressionAst]) {continue}
            $strings=$element.FindAll({param($n) $n -is [Management.Automation.Language.StringConstantExpressionAst] -or
                $n -is [Management.Automation.Language.ExpandableStringExpressionAst]},$true)
            foreach($string in $strings) {
                if($string.Value.Contains('"')) {$found+=('{0}:{1}: {2}' -f $file,$string.Extent.StartLineNumber,$command.Extent.Text)}
            }
        }
    }
}
if($found.Count) {$found} else {'CLEAN'}
'''
    script=tmp_path/'scan.ps1'
    script.write_text(code,encoding='utf-8')
    files=sorted(list((ROOT/'installer').glob('*.ps1'))+list((ROOT/'setup').glob('*.ps1'))+list((ROOT/'tools').rglob('*.ps1')))
    assert ROOT/'installer/provision.ps1' in files
    result=_run_ps(str(WINDOWS_POWERSHELL),script,*files)
    assert result.returncode==0,result.stderr
    assert result.stdout.strip()=='CLEAN',result.stdout


@pytest.mark.parametrize('shell',_shells())
@pytest.mark.parametrize('channel',['release','qa'])
def test_provision_failure_exits_nonzero_and_leaves_readable_log(tmp_path,channel,shell):
    """Real provision.ps1 run with the argument shape Inno's Exec uses; the
    first step fails (missing payload). The Inno-written header is kept, the
    transcript and the failure are appended, and the exit code is non-zero."""
    install=tmp_path/'Install With Spaces'
    install.mkdir()
    log=install/'install-bootstrap-unit.log'
    log.write_bytes(b'Offline provision starting (written by Setup before Exec)\r\n')
    payload=tmp_path/'missing payload'
    temp=tmp_path/'temp'
    temp.mkdir()
    args=['-OfflinePayload',payload,'-Manifest',payload/'release/release.json','-InstallDir',install,
          '-BootstrapLog',log,'-Channel',channel]
    if channel=='qa':
        args+=['-QAPythonDir',tmp_path/'seed']
    result=_run_ps(shell,ROOT/'installer/provision.ps1',*args,env=_scratch_env(temp))
    assert result.returncode!=0
    text=_read_log(log)
    assert text.startswith('Offline provision starting (written by Setup before Exec)')
    assert 'transcript start' in text.lower()
    assert 'PROVISION FAILED' in text and str(payload) in text
    # Installed QA F3: the step that failed is a visible, timestamped phase.
    import re
    assert re.search(r'^\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\] PHASE payload, manifest and space checks started\s*$',text,re.M),text
    assert 'Offline install verified and activated' not in result.stdout
    assert sorted(p.name for p in install.iterdir())==[log.name]
    assert not list(temp.glob('VideoComparator-bootstrap-*.log'))


def test_provision_marks_each_long_bootstrap_step_with_a_timestamped_phase():
    """Installed QA F3: the bootstrap's own long steps (payload/space checks,
    QA seed copy and Python probe, the stage child) each start and end with a
    timestamped PHASE line, so no silent gap hides in the bootstrap log."""
    text=(ROOT/'installer/provision.ps1').read_text(encoding='utf-8')
    assert 'function Write-ProvisionPhase' in text
    body=text.split('function Write-ProvisionPhase',1)[1]
    function=body.split('\n}',1)[0]
    assert '[DateTime]::Now' in function and 'Get-Date' not in function  # .NET only
    main=text[text.index("\n$payload=(Resolve-Path"):]
    before=text[:text.index("\n$payload=(Resolve-Path")]
    assert before.rstrip().endswith("Write-ProvisionPhase 'payload, manifest and space checks started'")
    order=["Write-ProvisionPhase 'payload, manifest and space checks done'",
           "Write-ProvisionPhase 'private Python preparation started'",
           'Invoke-BootstrapMaintenance -Body',
           "Write-ProvisionPhase 'private Python preparation done'",
           "Write-ProvisionPhase 'offline validation/activation child started'",
           '$stageExit=Invoke-LoggedNative',
           'Write-ProvisionPhase ("offline validation/activation child done (exit $stageExit)")']
    positions=[main.index(item) for item in order]
    assert positions==sorted(positions)
    assert main.index("'payload, manifest and space checks done'")>main.index('Insufficient install-volume space')


@pytest.mark.parametrize('shell',_shells())
def test_provision_phase_line_is_timestamped_in_both_shells(tmp_path,shell):
    import re
    code=r'''
param([string]$Provision)
$tokens=$null;$errors=$null
$ast=[Management.Automation.Language.Parser]::ParseFile($Provision,[ref]$tokens,[ref]$errors)
$node=$ast.Find({param($n) $n -is [Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq 'Write-ProvisionPhase'},$true)
if(-not $node) {throw 'Missing Write-ProvisionPhase'}
Invoke-Expression $node.Extent.Text
Write-ProvisionPhase 'unit phase started'
'''
    script=tmp_path/'phase.ps1'
    script.write_text(code,encoding='utf-8')
    result=_run_ps(shell,script,ROOT/'installer/provision.ps1')
    assert result.returncode==0,result.stdout+result.stderr
    assert re.fullmatch(r'\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\] PHASE unit phase started\s*',result.stdout),result.stdout


def _pascal_routine(code,header):
    import re
    start=code.index(header)
    following=re.search(r'^(function|procedure) ',code[start+len(header):],re.M)
    return code[start:start+len(header)+following.start()] if following else code[start:]


def test_inno_fails_the_install_visibly_when_provision_fails():
    import re
    text=(ROOT/'installer/VideoComparator.iss').read_text(encoding='utf-8')
    setup,code=text.split('[Code]',1)
    # Setup always keeps its own log (%TEMP%\Setup Log ...), even without /LOG.
    assert re.search(r'^SetupLogging=yes$',setup,re.M)
    initialize=_pascal_routine(code,'function InitializeSetup')
    body=initialize.split('begin',1)[1]
    assert body.index('ProvisionExit := -1;')<body.index('Result := False;')
    step=_pascal_routine(code,'procedure CurStepChanged')
    # The bootstrap log is created before the risky provisioning step.
    assert step.index('SaveStringToFile(BootstrapLog')<step.index('Exec(')
    after=step[step.index('Exec('):]
    assert 'if ProvisionExit <> 0 then' in after
    assert 'SuppressibleMsgBox(' in after and 'mbCriticalError' in after
    assert 'SaveStringToFile(BootstrapLog' in after
    exit_code=_pascal_routine(code,'function GetCustomSetupExitCode: Integer;')
    assert 'ProvisionExit <> 0' in exit_code
    assert re.search(r'if ProvisionExit <> 0 then Result := [1-9][0-9]*\b',exit_code)
    finished=_pascal_routine(code,'procedure CurPageChanged')
    assert "if ProvisionExit = 0 then" in finished
    # provision.ps1 appends to the Setup-created log instead of refusing it.
    provision=(ROOT/'installer/provision.ps1').read_text(encoding='utf-8')
    assert 'Start-Transcript -LiteralPath $BootstrapLog -Append' in provision
    assert '-NoClobber' not in provision


# --- PowerShell 7 module path inherited by Setup's Windows PowerShell (task InstFix2) ---

def _ps7_module_dir():
    import shutil
    candidates=[]
    pwsh=shutil.which('pwsh')
    if pwsh:
        candidates.append(Path(pwsh).parent/'Modules')
    candidates.append(Path(os.environ.get('ProgramFiles',r'C:\Program Files'))/'PowerShell/7/Modules')
    return next((p for p in candidates if (p/'Microsoft.PowerShell.Utility').is_dir()),None)


def _polluted_module_path():
    """The value the installed QA's Setup-launched Windows PowerShell inherited
    from PowerShell 7 (instfix02\\inno-shell-probe-result.log): PS7 module
    folders ahead of Windows PowerShell's own."""
    ps7=_ps7_module_dir()
    if ps7 is None:
        pytest.skip('PowerShell 7 modules are not installed; the inherited path cannot be reproduced')
    program_files=Path(os.environ.get('ProgramFiles',r'C:\Program Files'))
    return ';'.join(map(str,[Path(os.environ.get('USERPROFILE',r'C:\Users\Default'))/'Documents/PowerShell/Modules',
        program_files/'PowerShell/Modules',ps7,program_files/'WindowsPowerShell/Modules',WINDOWS_POWERSHELL.parent/'Modules']))


def test_inherited_pwsh7_module_path_hides_cmdlets_from_windows_powershell(tmp_path):
    """Characterizes the installed-QA fault: with the PS7 module folders first,
    Windows PowerShell 5.1 cannot autoload Get-FileHash (or the signature
    cmdlet), exactly as provision.ps1:92 reported."""
    script=tmp_path/'pollute.ps1'
    script.write_text('$env:PSModulePath=$args[0]\n'
        '"FILEHASH $([bool](Get-Command Get-FileHash -ErrorAction SilentlyContinue))"\n'
        '"SIGNATURE $([bool](Get-Command Get-AuthenticodeSignature -ErrorAction SilentlyContinue))"\n',encoding='utf-8')
    result=_run_ps(str(WINDOWS_POWERSHELL),script,_polluted_module_path())
    assert result.returncode==0,result.stderr
    assert 'FILEHASH False' in result.stdout and 'SIGNATURE False' in result.stdout,result.stdout


PROVISION_IN_POLLUTED_SESSION=r'''
param([string]$Provision,[string]$ModulePath,[string]$Payload,[string]$Install,[string]$Log)
# The installed QA's state: Setup's Windows PowerShell inherited a PowerShell 7
# module path. provision.ps1 then runs with its real arguments.
$env:PSModulePath=$ModulePath
try {
    & $Provision -OfflinePayload $Payload -Manifest (Join-Path $Payload 'release\release.json') -InstallDir $Install -BootstrapLog $Log -Channel release
    'PROVISION RETURNED'
} catch {
    'PROVISION THREW: '+$_.Exception.Message
}
"AFTER PSModulePath=$env:PSModulePath"
'''


def _release_payload(tmp_path):
    import hashlib
    import json
    payload=tmp_path/'payload with spaces'
    (payload/'release').mkdir(parents=True)
    installer=payload/'python-3.11.9-amd64.exe'
    installer.write_bytes(b'synthetic unsigned installer bytes; never executed')
    (payload/'acquisitions.json').write_text(json.dumps({'artifacts':[{'id':'local-python',
        'sha256':hashlib.sha256(installer.read_bytes()).hexdigest()}]}),encoding='utf-8')
    # An impossible space requirement stops the run deterministically after the
    # payload hash and the volume query, before the per-user app mutex, any
    # Python creation or installer execution.
    (payload/'release/release.json').write_text(json.dumps({'schema':'videosuite-app-release/1',
        'build_channel':'release','qa_dirty':False,'required_free_bytes':1<<62}),encoding='utf-8')
    return payload


@pytest.mark.parametrize('shell',_shells())
def test_provision_passes_its_checks_with_an_inherited_pwsh7_module_path(tmp_path,shell):
    """Real provision.ps1, release channel, under an inherited PS7 module path:
    the payload hash (old Get-FileHash, line 92) and the volume checks must
    work; the run then stops at the deliberately impossible space requirement.
    (Every later cmdlet is covered by the resolution test below.)"""
    payload=_release_payload(tmp_path)
    install=tmp_path/'Install With Spaces'
    install.mkdir()
    log=install/'install-bootstrap-unit.log'
    log.write_bytes(b'Offline provision starting (written by Setup before Exec)\r\n')
    script=tmp_path/'polluted-session.ps1'
    script.write_text(PROVISION_IN_POLLUTED_SESSION,encoding='utf-8')
    temp=tmp_path/'temp'
    temp.mkdir()
    polluted=_polluted_module_path()
    result=_run_ps(shell,script,ROOT/'installer/provision.ps1',polluted,payload,install,log,env=_scratch_env(temp))
    text=_read_log(log)
    assert 'is not recognized' not in text,text
    assert 'Missing/corrupt listed Python installer' not in text,text
    assert 'Insufficient install-volume space before private Python creation' in text,text
    assert 'PROVISION THREW' in result.stdout,result.stdout+result.stderr
    assert sorted(p.name for p in install.iterdir())==[log.name]
    if shell==str(WINDOWS_POWERSHELL):
        after=next(line for line in result.stdout.splitlines() if line.startswith('AFTER PSModulePath='))
        assert str(_ps7_module_dir()).casefold() not in after.casefold()
        assert str(WINDOWS_POWERSHELL.parent/'Modules').casefold() in after.casefold()


def test_every_provision_cmdlet_resolves_after_its_module_path_reset(tmp_path):
    """Every command provision.ps1 calls (except its own functions and native
    programs) must resolve in Windows PowerShell 5.1 once the script's own
    module-path reset ran in a polluted session."""
    code=r'''
param([string]$Provision,[string]$ModulePath)
$ErrorActionPreference='Stop'
$env:PSModulePath=$ModulePath
$tokens=$null;$errors=$null
$ast=[Management.Automation.Language.Parser]::ParseFile($Provision,[ref]$tokens,[ref]$errors)
if($errors.Count) {throw $errors[0]}
$node=$ast.Find({param($n) $n -is [Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq 'Reset-WindowsPowerShellModulePath'},$true)
if(-not $node) {throw 'Missing Reset-WindowsPowerShellModulePath'}
Invoke-Expression $node.Extent.Text
Reset-WindowsPowerShellModulePath
$defined=@($ast.FindAll({param($n) $n -is [Management.Automation.Language.FunctionDefinitionAst]},$true) | ForEach-Object {$_.Name})
$names=@($ast.FindAll({param($n) $n -is [Management.Automation.Language.CommandAst]},$true) | ForEach-Object {$_.GetCommandName()} | Where-Object {$_ -and ($defined -notcontains $_)} | Sort-Object -Unique)
$missing=@($names | Where-Object {-not (Get-Command $_ -ErrorAction SilentlyContinue)})
"NAMES $($names -join ',')"
"MISSING $($missing -join ',')"
"PATH $env:PSModulePath"
'''
    script=tmp_path/'resolve.ps1'
    script.write_text(code,encoding='utf-8')
    result=_run_ps(str(WINDOWS_POWERSHELL),script,ROOT/'installer/provision.ps1',_polluted_module_path())
    assert result.returncode==0,result.stdout+result.stderr
    lines={line.split(' ',1)[0]:(line.split(' ',1)+[''])[1] for line in result.stdout.splitlines() if line.strip()}
    names=lines['NAMES'].split(',')
    assert 'Get-AuthenticodeSignature' in names and 'ConvertFrom-Json' in names and 'Start-Transcript' in names
    assert lines['MISSING']=='',result.stdout
    assert str(_ps7_module_dir()).casefold() not in lines['PATH'].casefold()


def test_provision_uses_dotnet_for_hashes_and_volumes_and_resets_module_path_first():
    text=(ROOT/'installer/provision.ps1').read_text(encoding='utf-8')
    for cmdlet in ('Get-FileHash','Get-CimInstance','Get-PSDrive'):
        assert cmdlet not in text,cmdlet
    assert 'Security.Cryptography.SHA256' in text and 'IO.DriveInfo' in text
    body=text.split('function Reset-WindowsPowerShellModulePath',1)[1]
    call=body.index('\nReset-WindowsPowerShellModulePath')
    assert call<body.index('Write-BootstrapLog ("Offline provision started')


@pytest.mark.parametrize('shell',_shells())
def test_stage_failure_cause_and_log_tail_reach_the_provision_error(tmp_path,shell):
    """Real stage_app_payload.py child through provision's real native call path
    (paths with spaces): the Python-written UTF-8 install log ends with a
    one-line STOP cause, and provision's failure detail carries it."""
    code=r'''
param([string]$Provision,[string]$Python,[string]$Stage,[string]$Install)
$ErrorActionPreference='Stop'
$tokens=$null;$errors=$null
$ast=[Management.Automation.Language.Parser]::ParseFile($Provision,[ref]$tokens,[ref]$errors)
if($errors.Count) {throw $errors[0]}
foreach($name in @('Invoke-LoggedNative','Get-StageFailureDetail')) {
    $node=$ast.Find({param($n) $n -is [Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq $name},$true)
    if(-not $node) {throw "Missing $name"}
    Invoke-Expression $node.Extent.Text
}
$log=Join-Path $Install 'install_log.txt'
$console=Join-Path $Install 'install_console.txt'
$code=Invoke-LoggedNative $Python @('-I','-B',$Stage,'--provision','--channel','release','--offline-payload',(Join-Path $Install 'absent payload'),'--manifest',(Join-Path $Install 'absent manifest.json'),'--install-dir',$Install,'--log',$log) $console
"EXIT $code"
Get-StageFailureDetail $log $console
'''
    script=tmp_path/'stage-failure.ps1'
    script.write_text(code,encoding='utf-8')
    install=tmp_path/'Install With Spaces'
    install.mkdir()
    result=_run_ps(shell,script,ROOT/'installer/provision.ps1',sys.executable,ROOT/'tools/stage_app_payload.py',install)
    assert result.returncode==0,result.stdout+result.stderr
    assert 'EXIT 1' in result.stdout,result.stdout
    log=_read_log(install/'install_log.txt')
    stop=[line for line in log.splitlines() if line.startswith('STOP:')]
    assert stop and 'absent manifest.json' in stop[-1],log
    assert 'Cause: '+stop[-1] in result.stdout,result.stdout
    assert 'install_log.txt tail:' in result.stdout


def test_stage_failure_detail_is_bounded_and_reads_both_log_encodings(tmp_path):
    """A timeout traceback repeats the whole 113-wheel argv (16 KB in the QA
    log); the detail keeps the one-line cause and a bounded tail, and reads
    PS 5.1's UTF-16 console capture as well as Python's UTF-8 log."""
    code=r'''
param([string]$Provision,[string]$Log,[string]$Console)
$tokens=$null;$errors=$null
$ast=[Management.Automation.Language.Parser]::ParseFile($Provision,[ref]$tokens,[ref]$errors)
$node=$ast.Find({param($n) $n -is [Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq 'Get-StageFailureDetail'},$true)
if(-not $node) {throw 'Missing Get-StageFailureDetail'}
Invoke-Expression $node.Extent.Text
Get-StageFailureDetail $Log $Console
'''
    script=tmp_path/'detail.ps1'
    script.write_text(code,encoding='utf-8')
    log=tmp_path/'install_log.txt'
    argv="Command '['"+"E:\\\\wheelhouse\\\\torch.whl', "*900+"]' timed out\n"
    log.write_text('[01:09:10] PHASE suite runtime: offline pip install started\n'+argv+
        "STOP: StepTimeout: Offline step 'suite runtime: offline pip install' exceeded its 7200 s budget\n",encoding='utf-8')
    console=tmp_path/'install_console.txt'
    console.write_bytes('console line from PowerShell\r\n'.encode('utf-16'))
    result=_run_ps(str(WINDOWS_POWERSHELL),script,ROOT/'installer/provision.ps1',log,console)
    assert result.returncode==0,result.stdout+result.stderr
    assert "Cause: STOP: StepTimeout: Offline step 'suite runtime: offline pip install' exceeded its 7200 s budget" in result.stdout
    assert 'console line from PowerShell' in result.stdout
    assert len(result.stdout)<16000,len(result.stdout)


def test_inno_resets_the_module_path_for_windows_powershell_before_exec():
    text=(ROOT/'installer/VideoComparator.iss').read_text(encoding='utf-8')
    code=text.split('[Code]',1)[1]
    assert "external 'SetEnvironmentVariableW@kernel32.dll stdcall'" in code
    step=_pascal_routine(code,'procedure CurStepChanged')
    reset=step.index("SetEnvironmentVariable('PSModulePath'")
    assert reset<step.index('Exec(')
    assert "{sys}\\WindowsPowerShell\\v1.0\\Modules" in step[reset:step.index('Exec(')]
