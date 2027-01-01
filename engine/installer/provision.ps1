<# Fixed-target offline provisioning; no online fallback or existing-env deletion. #>
[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$OfflinePayload,
    [Parameter(Mandatory=$true)][string]$Manifest,
    [Parameter(Mandatory=$true)][string]$InstallDir,
    [string]$BootstrapLog,
    [ValidateSet('release','qa')][string]$Channel='release',
    [string]$QAPythonDir
)
$ErrorActionPreference='Stop'
function Reset-WindowsPowerShellModulePath {
    # Setup can inherit a PowerShell 7 module path (installed QA: Setup started
    # from pwsh). Windows PowerShell 5.1 then autoloads the PS7 module copies
    # first and script-module cmdlets (the file hash cmdlet at the old line 92,
    # Get-AuthenticodeSignature) are "not recognized". Use only Windows PowerShell's own module folders, for
    # this process and every child it starts (activation runs powershell.exe).
    # .NET only: no cmdlet may be needed before the path is repaired.
    if($PSVersionTable.PSEdition -eq 'Core') {return}
    $programFiles=$env:ProgramFiles
    if(-not $programFiles) {$programFiles=[Environment]::GetFolderPath('ProgramFiles')}
    $env:PSModulePath=[IO.Path]::Combine($PSHOME,'Modules')+';'+[IO.Path]::Combine($programFiles,'WindowsPowerShell\Modules')
}
Reset-WindowsPowerShellModulePath
if(-not $BootstrapLog) {
    $BootstrapLog=Join-Path ([IO.Path]::GetTempPath()) ('VideoComparator-bootstrap-'+[guid]::NewGuid().ToString('N')+'.log')
}
$script:TranscriptStarted=$false
function Write-BootstrapLog([string]$Text) {
    # Plain UTF-8 appends: Setup may already have written its header here, and
    # the log must stay readable even when the transcript never started.
    try {
        [IO.File]::AppendAllText($BootstrapLog,('['+(Get-Date).ToString('yyyy-MM-dd HH:mm:ss')+'] '+$Text+[Environment]::NewLine),(New-Object Text.UTF8Encoding($false)))
    } catch {
        [Console]::Error.WriteLine('Bootstrap log unavailable: '+$_.Exception.Message)
    }
}
# Every failure, including the earliest argument/payload checks, is recorded
# in the bootstrap log and then rethrown, so -File exits non-zero.
trap {
    if($script:TranscriptStarted) {
        $script:TranscriptStarted=$false
        try {Stop-Transcript | Out-Null} catch {}
    }
    Write-BootstrapLog ('PROVISION FAILED: '+$_.Exception.Message+[Environment]::NewLine+$_.InvocationInfo.PositionMessage+[Environment]::NewLine+$_.ScriptStackTrace)
    break
}
Write-BootstrapLog ("Offline provision started; channel=$Channel; PowerShell $($PSVersionTable.PSVersion); install=$InstallDir")
if($Channel -eq 'qa' -and -not $QAPythonDir) {throw 'QA requires QAPythonDir with an explicitly prepared QA-owned Python 3.11.9 copy'}
Start-Transcript -LiteralPath $BootstrapLog -Append | Out-Null
$script:TranscriptStarted=$true
function Test-PrivatePythonVersion([string]$PythonExe,[int[]]$Expected=@(3,11,9)) {
    # Windows PowerShell 5.1 (the shell Setup uses) strips embedded double
    # quotes from native arguments, so this probe contains none and receives
    # the expected version as plain argv values. Stderr is kept as text (see
    # Invoke-LoggedNative) so a refusal shows Python's own reason in the log.
    if(-not (Test-Path -LiteralPath $PythonExe -PathType Leaf)) {Write-Host "Python probe: missing $PythonExe"; return $false}
    $ErrorActionPreference='Continue'
    $global:LASTEXITCODE=-1
    $probe='import sys;expected=tuple(int(part) for part in sys.argv[1:4]);actual=tuple(sys.version_info[:3]);print(actual);sys.exit(0 if actual==expected else 3)'
    $output=(& $PythonExe -I -B -c $probe $Expected[0] $Expected[1] $Expected[2] 2>&1 | ForEach-Object {"$_"}) -join ' '
    $code=$LASTEXITCODE
    Write-Host ("Python probe $PythonExe -> $output (exit $code)")
    return ($code -eq 0)
}
function Invoke-LoggedNative([string]$Exe,[string[]]$Arguments,[string]$LogPath) {
    # Windows PowerShell 5.1 turns redirected native stderr (a warning, a log
    # line) into a terminating NativeCommandError under ErrorActionPreference
    # Stop, aborting a healthy child. Keep stderr as log text; the exit code
    # alone decides success.
    if(-not (Test-Path -LiteralPath $Exe -PathType Leaf)) {throw "Missing native program: $Exe"}
    $ErrorActionPreference='Continue'
    $global:LASTEXITCODE=-1
    & $Exe @Arguments *> $LogPath
    return [int]$LASTEXITCODE
}
function Get-StageFailureDetail([string]$LogPath,[string]$ConsolePath,[int]$MaxChars=4000) {
    # The one-line STOP cause (at most 3000 chars) comes first, then a bounded
    # tail of each log: the whole failure text stays well inside the 16000
    # chars of bootstrap log that Setup copies into its own log. ReadAllText honours the BOM: Python writes install_log.txt
    # as UTF-8, Windows PowerShell 5.1's *> console capture is UTF-16.
    $causes=@()
    $tails=@()
    foreach($path in @($LogPath,$ConsolePath)) {
        if(-not $path -or -not [IO.File]::Exists($path)) {continue}
        try {$text=[IO.File]::ReadAllText($path)} catch {$tails+=($path+' unreadable: '+$_.Exception.Message); continue}
        if(-not $text.Trim()) {continue}
        $stop=@($text -split "`r?`n" | Where-Object {$_.StartsWith('STOP:')})
        if($stop.Count) {$causes+=('Cause: '+$stop[$stop.Count-1])}
        $tail=$text.TrimEnd()
        if($tail.Length -gt $MaxChars) {$tail='...'+$tail.Substring($tail.Length-$MaxChars)}
        $tails+=([IO.Path]::GetFileName($path)+' tail:'+[Environment]::NewLine+$tail)
    }
    $parts=@($causes)+@($tails)
    if(-not $parts.Count) {return 'No stage output was recorded.'}
    return ($parts -join [Environment]::NewLine)
}
function Write-ProvisionPhase([string]$Text) {
    # Timestamped start/end markers in the bootstrap transcript, so long steps
    # (payload and space checks, QA seed copy, Python probe, the stage child)
    # never leave an unexplained silent gap (installed QA F3). .NET clock only.
    Write-Host ('['+[DateTime]::Now.ToString('yyyy-MM-dd HH:mm:ss')+'] PHASE '+$Text)
}
function Get-Sha256Hex([string]$Path) {
    # .NET, not the hash cmdlet: it lives in a script module that an inherited
    # PowerShell 7 module path can hide from Windows PowerShell 5.1.
    $stream=[IO.File]::OpenRead($Path)
    try {
        $sha=[Security.Cryptography.SHA256]::Create()
        try {return ([BitConverter]::ToString($sha.ComputeHash($stream)).Replace('-','')).ToLowerInvariant()} finally {$sha.Dispose()}
    } finally {$stream.Dispose()}
}
function Invoke-BootstrapMaintenance([scriptblock]$Body,[scriptblock]$MutexFactory=$null) {
    if(-not $MutexFactory) {
        $MutexFactory={
            $sid=[Security.Principal.WindowsIdentity]::GetCurrent().User.Value
            $sha=[Security.Cryptography.SHA256]::Create()
            try {$hash=$sha.ComputeHash([Text.Encoding]::UTF8.GetBytes('VideoSuite-app-v1'+[char]0+$sid))} finally {$sha.Dispose()}
            $key=[BitConverter]::ToString($hash).Replace('-','').ToLowerInvariant()
            return New-Object Threading.Mutex($false,('Global\VideoSuite-'+$key))
        }
    }
    $bootstrapMutex=& $MutexFactory
    $owned=$false
    try {
        try {$owned=$bootstrapMutex.WaitOne(0)} catch [Threading.AbandonedMutexException] {$owned=$true}
        if(-not $owned) {throw 'App is active; use Quit before creating a private Python or upgrading'}
        & $Body
    } finally {
        if($owned) {$bootstrapMutex.ReleaseMutex()}
        $bootstrapMutex.Dispose()
    }
}
Write-ProvisionPhase 'payload, manifest and space checks started'
$payload=(Resolve-Path -LiteralPath $OfflinePayload).Path
$document=Get-Content -LiteralPath $Manifest -Raw | ConvertFrom-Json
if($document.schema -ne 'videosuite-app-release/1' -or $document.build_channel -ne $Channel -or
   ($Channel -eq 'release' -and $document.qa_dirty)) { throw 'Invalid offline release manifest/channel' }
$inventory=Get-Content -LiteralPath (Join-Path $payload 'acquisitions.json') -Raw | ConvertFrom-Json
$installer=Join-Path $payload 'python-3.11.9-amd64.exe'
$pin=$inventory.artifacts | Where-Object { $_.id -eq 'local-python' }
if(-not $pin -or -not [IO.File]::Exists($installer) -or (Get-Sha256Hex $installer) -ne $pin.sha256) { throw 'Missing/corrupt listed Python installer local-python' }
$absolute=[IO.Path]::GetFullPath($InstallDir)
if(-not [IO.Path]::IsPathRooted($InstallDir)) { throw 'InstallDir must be absolute' }
$gib=1073741824L
if($Channel -eq 'qa') {
    $ledger=Get-Content -LiteralPath (Join-Path $payload 'space-state.json') -Raw | ConvertFrom-Json
    $qaRoot=[IO.Path]::GetFullPath($ledger.qa_root).TrimEnd('\')
    if($ledger.build_channel -ne 'qa' -or [IO.Path]::GetPathRoot($qaRoot) -ne ('E'+':\') -or
       (Split-Path -Leaf $qaRoot) -notlike 'plan4b-qa-*' -or
       (Split-Path -Parent $qaRoot).TrimEnd('\') -ne 'E:') {throw 'Invalid owned QA root'}
    if(-not $payload.StartsWith($qaRoot+'\',[StringComparison]::OrdinalIgnoreCase) -or
       -not $absolute.StartsWith($qaRoot+'\',[StringComparison]::OrdinalIgnoreCase)) {throw 'QA payload and install must remain in the owned root'}
    $qaDrive=[IO.Path]::GetPathRoot($qaRoot).TrimEnd('\')
    # .NET volume queries (DRIVE_FIXED = Win32_LogicalDisk DriveType 3), no CIM module.
    if((New-Object IO.DriveInfo($qaDrive)).DriveType -ne [IO.DriveType]::Fixed) {throw 'QA requires a fixed local disk'}
    foreach($drive in $ledger.required_bytes.PSObject.Properties) {
        if((New-Object IO.DriveInfo($drive.Name)).AvailableFreeSpace -lt [long]$drive.Value) {throw 'Insufficient QA remaining-peak space'}
    }
    foreach($name in @('VIDEOSUITE_SETTINGS','VIDEOSUITE_CALIBRATION','VIDEOLYZER_DATA_ROOT')) {
        if(-not [Environment]::GetEnvironmentVariable($name)) {throw "QA requires isolated $name"}
    }
} else {
    # No build ledger or assumed drive letters at the production boundary.
    $installDrive=[IO.Path]::GetPathRoot($absolute)
    $expanded=[long](Get-ChildItem -LiteralPath (Join-Path $payload 'release') -Recurse -File | Measure-Object Length -Sum).Sum
    $required=[Math]::Max([long]$document.required_free_bytes,$expanded+14L*$gib)
    $disk=New-Object IO.DriveInfo($installDrive)
    if($disk.AvailableFreeSpace -lt $required) {throw 'Insufficient install-volume space before private Python creation'}
}
Write-ProvisionPhase 'payload, manifest and space checks done'
$python=Join-Path $absolute 'python\python.exe'
function Initialize-PrivatePython([string]$Channel,[string]$QAPythonDir,[string]$PythonDir,[string]$Installer,[scriptblock]$VerifyPython=$null) {
    if($Channel -eq 'qa') {
        # Python's per-user installer writes shared registrations even with an
        # alternate TargetDir. QA never executes it, including on a clean target.
        if(-not $QAPythonDir) {throw 'QA requires QAPythonDir with an explicitly prepared QA-owned Python 3.11.9 copy'}
        if(-not [IO.Path]::IsPathRooted($QAPythonDir)) {throw 'QA Python source must be absolute and QA-owned'}
        $source=[IO.Path]::GetFullPath($QAPythonDir)
        if(-not $source.StartsWith($qaRoot+'\',[StringComparison]::OrdinalIgnoreCase)) {throw 'QA Python source must be QA-owned'}
        $target=[IO.Path]::GetFullPath($PythonDir)
        if(-not $target.StartsWith($qaRoot+'\',[StringComparison]::OrdinalIgnoreCase)) {throw 'QA Python target must be QA-owned'}
        # Check ancestors too: a child of a junction can look QA-owned lexically.
        foreach($candidate in @($source,$target)) {
            $ancestor=$candidate
            while($ancestor) {
                if((Test-Path -LiteralPath $ancestor) -and ((Get-Item -LiteralPath $ancestor -Force).Attributes -band [IO.FileAttributes]::ReparsePoint)) {throw 'QA Python reparse path refused'}
                $ancestor=Split-Path -Parent $ancestor
            }
        }
        if(-not $VerifyPython) {
            $VerifyPython={param($path)
                if(-not (Test-PrivatePythonVersion (Join-Path $path 'python.exe'))) {throw 'QA Python version refused'}
            }
        }
        $paths=@(Get-Item -LiteralPath $source)+@(Get-ChildItem -LiteralPath $source -Recurse -Force)
        foreach($path in $paths) {
            if($path.Attributes -band [IO.FileAttributes]::ReparsePoint) {throw 'QA Python reparse path refused'}
        }
        & $VerifyPython $source
        if(Test-Path -LiteralPath (Join-Path $PythonDir 'python.exe')) {return}
        if(Test-Path -LiteralPath $PythonDir) {throw 'Unexpected partial private Python; refusing overwrite'}
        Copy-Item -LiteralPath $source -Destination $PythonDir -Recurse
        return
    }
    if(Test-Path -LiteralPath $PythonDir) {throw 'Unexpected partial private Python; investigate without overwriting it'}
    $signature=Get-AuthenticodeSignature -LiteralPath $installer
    if($signature.Status -ne 'Valid' -or $signature.SignerCertificate.Subject -notmatch 'Python Software Foundation') { throw 'Python installer signature refused' }
    $process=Start-Process -FilePath $installer -WindowStyle Hidden -PassThru -Wait -ArgumentList @('/quiet','InstallAllUsers=0',('TargetDir="'+$pythonDir+'"'),'PrependPath=0','AssociateFiles=0','Shortcuts=0','Include_launcher=0','Include_test=0','Include_doc=0','Include_tcltk=1','Include_pip=1','CompileAll=0')
    if($process.ExitCode -ne 0) { throw 'Private Python installation failed' }
}
Write-ProvisionPhase 'private Python preparation started'
Invoke-BootstrapMaintenance -Body {
if($Channel -eq 'qa' -or -not (Test-Path -LiteralPath $python)) {
    Initialize-PrivatePython -Channel $Channel -QAPythonDir $QAPythonDir -PythonDir (Join-Path $absolute 'python') -Installer $installer
}
if(-not (Test-PrivatePythonVersion $python)) { throw 'Existing private Python differs; refusing mutation' }
Write-Host 'private Python verified'
}
Write-ProvisionPhase 'private Python preparation done'
# No mutation occurs during lease handoff. The child must reacquire this same
# launcher mutex plus Calibration's lock before copy/env creation/validation/switch.
$env:PIP_NO_INDEX='1'
$env:PIP_DISABLE_PIP_VERSION_CHECK='1'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:PYTHONDONTWRITEBYTECODE='1'
if(-not $env:VIDEOLYZER_DATA_ROOT) {
    # E: is exFAT on this laptop. Keep restricted per-user IPC ACL state on NTFS.
    $env:VIDEOLYZER_DATA_ROOT=Join-Path $env:TEMP ('plan4b-verification-'+[guid]::NewGuid().ToString('N'))
}
# stage_app_payload.py writes install_log.txt itself (UTF-8, line by line, with
# phase timings, pip output and heartbeats); each child step has its own budget
# (tools/verify_app_release.py BUDGETS). PowerShell's capture of the child's
# own console output goes to install_console.txt.
$log=Join-Path $absolute 'install_log.txt'
$console=Join-Path $absolute 'install_console.txt'
Write-Host "Offline validation/activation running; streamed progress: $log"
Write-ProvisionPhase 'offline validation/activation child started'
$stageExit=Invoke-LoggedNative $python @('-I','-B',(Join-Path $payload 'source\tools\stage_app_payload.py'),'--provision','--channel',$Channel,'--offline-payload',$payload,'--manifest',$Manifest,'--install-dir',$absolute,'--log',$log) $console
Write-ProvisionPhase ("offline validation/activation child done (exit $stageExit)")
if($stageExit -ne 0) { throw ("Offline validation/activation failed (exit $stageExit); previous install retained. Log: $log"+[Environment]::NewLine+(Get-StageFailureDetail $log $console)) }
$script:TranscriptStarted=$false
Stop-Transcript | Out-Null
Write-BootstrapLog 'PROVISION SUCCEEDED'
Write-Output "Offline install verified and activated. Log: $log; bootstrap: $BootstrapLog"
