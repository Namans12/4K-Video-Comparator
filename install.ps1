<#
Downloads and starts the 4K Video Comparator setup.
Downloads the parts of the latest release, checks them, joins them and opens the setup window.

  -DownloadOnly   stop before opening the setup
  -Folder         where to put the download (default: D:\4K-Video-Comparator-Setup, or C: when there is no D:)
#>
param([switch]$DownloadOnly, [string]$Folder)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$repo = 'Namans12/4K-Video-Comparator'
$setupName = '4K-Video-Comparator-Setup.exe'

if (-not $Folder) { $Folder = $(if (Test-Path 'D:\') { 'D:\' } else { 'C:\' }) + '4K-Video-Comparator-Setup' }
$drive = (Get-PSDrive ([IO.Path]::GetFullPath($Folder).Substring(0, 1)))
if ($drive.Free -lt 9GB) { throw "Not enough free space on $($drive.Name): for the download. It needs 9 GB." }
if (-not $DownloadOnly) {
    if (-not (Test-Path 'D:\')) { Write-Warning 'The app was only tested on a D: drive. Without one, pick another folder in the setup window.' }
    elseif ((Get-PSDrive D).Free -lt 35GB) { throw 'Not enough free space on D:. Downloading and installing needs about 35 GB.' }
    if ((Get-PSDrive C).Free -lt 10GB) { throw 'Not enough free space on C:. The setup needs about 10 GB there while it runs.' }
    if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { Write-Warning 'No NVIDIA graphics card found. Quick comparisons may work, Full comparisons will not.' }
}
New-Item -ItemType Directory -Force $Folder | Out-Null
$setup = Join-Path $Folder $setupName

# A signed-in GitHub CLI also works while the repository is private.
$gh = [bool](Get-Command gh -ErrorAction SilentlyContinue)
if ($gh) { & { $ErrorActionPreference = 'Continue'; gh auth status 2>&1 | Out-Null }; $gh = $LASTEXITCODE -eq 0 }
function Get-ReleaseFile([string]$Name) {
    $target = Join-Path $Folder $Name
    if ($gh) {
        gh release download --repo $repo --pattern $Name --dir $Folder --clobber
        if ($LASTEXITCODE -ne 0) { throw "Download failed: $Name" }
    } else {
        Invoke-WebRequest -UseBasicParsing "https://github.com/$repo/releases/latest/download/$Name" -OutFile $target
    }
    $target
}

# SHA256SUMS.txt: one "<hash>  <file>" line for every part and for the joined setup file.
$sums = [ordered]@{}
foreach ($line in Get-Content (Get-ReleaseFile 'SHA256SUMS.txt')) {
    if ($line -match '^([0-9a-fA-F]{64})\s+(\S+)$') { $sums[$Matches[2]] = $Matches[1] }
}
if (-not $sums[$setupName]) { throw 'The release has no checksum for the setup file.' }

if ((Test-Path $setup) -and (Get-FileHash $setup).Hash -eq $sums[$setupName]) {
    Write-Host 'The setup file is already downloaded.'
} else {
    $parts = @($sums.Keys | Where-Object { $_ -like "$setupName.part*" } | Sort-Object)
    $out = [IO.File]::Create($setup)
    try {
        $i = 0
        foreach ($name in $parts) {
            $i++
            Write-Host "Downloading part $i of $($parts.Count) ..."
            $file = Get-ReleaseFile $name
            if ((Get-FileHash $file).Hash -ne $sums[$name]) { throw "$name arrived damaged. Please run this again." }
            $in = [IO.File]::OpenRead($file)
            try { $in.CopyTo($out, 4MB) } finally { $in.Close() }
            Remove-Item $file
        }
    } finally { $out.Close() }
    if ((Get-FileHash $setup).Hash -ne $sums[$setupName]) { Remove-Item $setup; throw 'The setup file is damaged. Please run this again.' }
}
Write-Host "Checked and ready: $setup"
if ($DownloadOnly) { return }
Write-Host 'Opening the setup. Keep the folder it suggests.'
Start-Process -Wait $setup
Write-Host "Done. Open '4K Video Comparator' from your desktop. You can delete $Folder now."
