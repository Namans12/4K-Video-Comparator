<# Offline-only Plan 4B build. No acquisition or dependency resolution. #>
[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$DashboardArtifact,
    [Parameter(Mandatory=$true)][string]$Acquisitions,
    [Parameter(Mandatory=$true)][string]$BuildId,
    [string]$Iscc='C:\Users\naman\AppData\Local\Programs\Inno Setup 6\ISCC.exe',
    [ValidateSet('release','qa')][string]$Channel='release',
    [string]$QARoot,
    [string]$BuildRoot,
    [switch]$AllowDirty
)
$ErrorActionPreference='Stop'
$root=Split-Path -Parent $PSScriptRoot
$python='C:\Users\naman\AppData\Local\Programs\Python\Python310\python.exe'
if(-not (Test-Path -LiteralPath $Iscc)) { throw 'Approved Inno Setup 6.7.3 is missing' }
# The compiler's own Ver constant is checked by the .iss; this installed build
# exposes 0.0.0.0 in Windows file-version resources.
if($BuildId -notmatch '^[A-Za-z0-9_-][A-Za-z0-9_.-]{0,127}$') { throw 'Invalid BuildId' }
if($Channel -eq 'release' -and ($AllowDirty -or $QARoot)) {throw 'Release refuses QA root and dirty-source override'}
if($Channel -eq 'qa' -and -not $QARoot) {throw 'QA requires an explicit owned QARoot'}
if(-not $BuildRoot) {$BuildRoot=if($Channel -eq 'qa'){$QARoot}else{$PSScriptRoot}}
$stage=Join-Path $BuildRoot ('staging\'+$BuildId+'-'+[guid]::NewGuid().ToString('N'))
$argsList=@('-B',(Join-Path $root 'tools\stage_app_payload.py'),'--build-release',
    '--dashboard-artifact',$DashboardArtifact,'--inventory',$Acquisitions,'--build-id',$BuildId,'--destination',$stage,'--channel',$Channel)
if($Channel -eq 'qa') {$argsList+=@('--qa-root',$QARoot)}
if($AllowDirty) {$argsList+='--allow-dirty'}
& $python @argsList
if($LASTEXITCODE -ne 0) { throw 'Offline staging refused; retained evidence is not deleted' }
Write-Output "STAGING $stage"
$stamp=[guid]::NewGuid().ToString('N')
$manifest=Get-Content -LiteralPath (Join-Path $stage 'release\release.json') -Raw | ConvertFrom-Json
if($manifest.build_channel -ne $Channel -or ($Channel -eq 'release' -and $manifest.qa_dirty)) {throw 'Staged build channel mismatch'}
$output=Join-Path $BuildRoot 'output'
[IO.Directory]::CreateDirectory($output) | Out-Null
$compileArgs=@(('/O'+$output),('/DStageRoot='+$stage),('/DBuildId='+$BuildId),('/DBuildStamp='+$stamp),('/DBuildChannel='+$Channel))
if($Channel -eq 'qa') {
    $ledger=Get-Content -LiteralPath (Join-Path $stage 'space-state.json') -Raw | ConvertFrom-Json
    if($ledger.build_channel -ne 'qa' -or $ledger.qa_root -ne [IO.Path]::GetFullPath($QARoot)) {throw 'QA ledger mismatch'}
    $compileArgs+=@(('/DQARoot='+$ledger.qa_root),('/DERequired='+$ledger.required_bytes.E))
}
& $Iscc @compileArgs (Join-Path $PSScriptRoot 'VideoComparator.iss')
if($LASTEXITCODE -ne 0) { throw 'Inno compile failed' }
Write-Output ('INSTALLER '+(Join-Path $output ('VideoComparator-'+$Channel+'-Setup-'+$BuildId+'-'+$stamp+'.exe')))
