; Offline fixed-target installer. Transactional primary shortcuts use private
; pythonw.exe + setup\launch_app.pyw only after release verification.
#if (Ver & 0xFFFFFF00) != 0x06070300
  #error Exact approved Inno Setup 6.7.3 is required
#endif
#ifndef StageRoot
  #error Explicit StageRoot from build_installer.ps1 is required
#endif
#ifndef BuildId
  #error Explicit BuildId is required
#endif
#ifndef BuildChannel
  #error Explicit BuildChannel is required
#endif
#if (BuildChannel != "release") && (BuildChannel != "qa")
  #error Invalid BuildChannel
#endif
#if ReadIni(StageRoot + "\compile.ini", "Build", "Channel", "") != BuildChannel
  #error Staged channel seal disagrees with compiler channel
#endif
#if BuildChannel == "qa"
  #ifndef QARoot
    #error QA requires an explicit owned root
  #endif
  #ifndef ERequired
    #error QA requires its measured space ledger
  #endif
  #define AppName "4K Video Comparator QA ONLY"
  #define LinkName "4K Video Comparator QA"
#else
  #ifdef QARoot
    #error Release must not contain a QA root
  #endif
  #define AppName "4K Video Comparator"
  #define LinkName "4K Video Comparator"
#endif
[Setup]
#if BuildChannel == "qa"
AppId={{2E683289-D7BF-49A5-B526-09E801CE7B9E}
DefaultDirName={#QARoot}\Install With Spaces
UsePreviousAppDir=no
#else
AppId={{7D3A6C52-5B1E-4F0A-9C77-2E41B8A0D6F3}
DefaultDirName=D:\VideoComparatorPro
#endif
AppName={#AppName}
AppVersion=0.7.0
AppPublisher=Namans12
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=output
OutputBaseFilename=VideoComparator-{#BuildChannel}-Setup-{#BuildId}-{#BuildStamp}
Compression=lzma2/fast
SolidCompression=no
WizardStyle=modern
SetupIconFile=..\assets\app.ico
InfoBeforeFile={#StageRoot}\source\installer\INSTALL_INFO.txt
UninstallDisplayName={#AppName}
UninstallDisplayIcon={app}\assets\app.ico
; Setup's own log always exists (%TEMP%\Setup Log ..., or /LOG=<path>).
SetupLogging=yes
[Files]
Source: "{#StageRoot}\*"; DestDir: "{code:PayloadRoot}"; Flags: recursesubdirs createallsubdirs ignoreversion deleteafterinstall
[UninstallDelete]
; Only program-owned code/runtimes and fixed shortcuts. Owner settings,
; calibration, observations, uploads and reports remain by default.
Type: filesandordirs; Name: "{app}\app\releases"
Type: filesandordirs; Name: "{app}\runtimes"
Type: files; Name: "{app}\app\current.json"
Type: files; Name: "{app}\app\previous.json"
Type: files; Name: "{autoprograms}\{#LinkName}.lnk"
Type: files; Name: "{autodesktop}\{#LinkName}.lnk"
[Code]
var ProvisionExit: Integer; ExtractionRoot, BootstrapLog: String;
function GetDriveType(RootPathName: String): Integer;
  external 'GetDriveTypeW@kernel32.dll stdcall';
function BootstrapTick: Integer;
  external 'GetTickCount@kernel32.dll stdcall';
function SetEnvironmentVariable(Name, Value: String): Boolean;
  external 'SetEnvironmentVariableW@kernel32.dll stdcall';
function InitializeSetup: Boolean;
var FreeBytes, TotalBytes: Int64;
begin
  { Not provisioned yet counts as failure until provision.ps1 really exits 0. }
  ProvisionExit := -1;
  Result := False;
#if BuildChannel == "qa"
  if GetDriveType(ExtractFileDrive('{#QARoot}') + '\') <> 3 then begin MsgBox('QA extraction requires a fixed local drive.', mbError, MB_OK); Exit; end;
  if not GetSpaceOnDisk64(ExtractFileDrive('{#QARoot}') + '\', FreeBytes, TotalBytes) or (FreeBytes < {#ERequired}) then begin MsgBox('Insufficient QA space for measured extraction, QA and margin.', mbError, MB_OK); Exit; end;
  ExtractionRoot := '{#QARoot}\extraction-' + GetDateTimeString('yyyymmddhhnnsszzz', '-', ':');
#else
  ExtractionRoot := ExpandConstant('{tmp}') + '\payload';
#endif
  if DirExists(ExtractionRoot) then begin MsgBox('Unexpected existing extraction folder; refusing overwrite.', mbError, MB_OK); Exit; end;
  Result := True;
end;
function PayloadRoot(Param: String): String;
begin Result := ExtractionRoot; end;
function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  Result := '';
#if BuildChannel == "qa"
  { This event also runs for silent /DIR installs, before any installation writes. }
  if Pos(Lowercase('{#QARoot}\'), Lowercase(AddBackslash(ExpandFileName(WizardDirValue)))) <> 1 then
    Result := 'QA installation must stay inside its owned root.';
  if (ExpandConstant('{param:QAPythonDir|}') = '') or
     (Pos(Lowercase('{#QARoot}\'), Lowercase(AddBackslash(ExpandFileName(ExpandConstant('{param:QAPythonDir|}'))))) <> 1) then
    Result := 'QA requires an explicit QA-owned QAPythonDir.';
#endif
end;
function NextButtonClick(CurPageID: Integer): Boolean;
begin
  Result := True;
#if BuildChannel == "qa"
  if (CurPageID = wpSelectDir) and (Pos(Lowercase('{#QARoot}\'), Lowercase(AddBackslash(WizardDirValue))) <> 1) then begin
    MsgBox('QA installation must stay inside its owned root.', mbError, MB_OK); Result := False;
  end;
#endif
end;
procedure LogBootstrapTail;
var Contents: AnsiString;
begin
  { Copy the provision failure into Setup's own log (/LOG or %TEMP%). }
  if LoadStringFromFile(BootstrapLog, Contents) then begin
    if Length(Contents) > 16000 then Contents := Copy(Contents, Length(Contents) - 15999, 16000);
    Log('Bootstrap log tail:' + #13#10 + String(Contents));
  end else
    Log('Bootstrap log missing: ' + BootstrapLog);
end;
procedure CurStepChanged(CurStep: TSetupStep);
var Params: String;
begin
  if CurStep <> ssPostInstall then Exit;
#if BuildChannel == "qa"
  if Pos(Lowercase('{#QARoot}\'), Lowercase(AddBackslash(ExpandConstant('{app}')))) <> 1 then
    RaiseException('QA installation must stay inside its owned root.');
#endif
  BootstrapLog := ExpandConstant('{app}\install-bootstrap-') + GetDateTimeString('yyyymmddhhnnss', '-', ':') + '-' + IntToStr(BootstrapTick) + '.log';
  { Created before the risky step: a readable log exists even if PowerShell
    never starts or fails before its own logging. provision.ps1 appends. }
  if not SaveStringToFile(BootstrapLog, 'Offline provision starting (written by Setup before Exec); channel {#BuildChannel}' + #13#10, False) then
    Log('Could not create bootstrap log: ' + BootstrapLog);
  WizardForm.StatusLabel.Caption := 'Verifying offline payload and runtimes. Details: install_log.txt';
  WizardForm.ProgressGauge.Style := npbstMarquee;
  Params := '-NoProfile -ExecutionPolicy Bypass -File "' + ExtractionRoot + '\source\installer\provision.ps1' +
    '" -OfflinePayload "' + ExtractionRoot + '" -Manifest "' +
    ExtractionRoot + '\release\release.json' + '" -InstallDir "' + ExpandConstant('{app}') + '" -BootstrapLog "' + BootstrapLog + '" -Channel {#BuildChannel}';
#if BuildChannel == "qa"
  Params := Params + ' -QAPythonDir "' + ExpandConstant('{param:QAPythonDir|}') + '"';
#endif
  { Setup may have inherited a PowerShell 7 module path (started from pwsh);
    Windows PowerShell 5.1 would then autoload PS7 modules and miss cmdlets.
    Exec children inherit Setup's environment, so give them Windows
    PowerShell's own module folders. provision.ps1 repeats this itself. }
  Log('Inherited PSModulePath: ' + GetEnv('PSModulePath'));
  if not SetEnvironmentVariable('PSModulePath', ExpandConstant('{sys}\WindowsPowerShell\v1.0\Modules') + ';' +
      ExpandConstant('{commonpf64}\WindowsPowerShell\Modules')) then
    Log('Could not reset PSModulePath for Windows PowerShell; provision.ps1 resets it itself.');
  try
    if not Exec(ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe'), Params,
        ExtractionRoot, SW_HIDE, ewWaitUntilTerminated, ProvisionExit) then begin
      Log('Windows PowerShell could not be started: ' + SysErrorMessage(ProvisionExit));
      ProvisionExit := -1;
    end;
  finally
    WizardForm.ProgressGauge.Style := npbstNormal;
  end;
  Log('Offline provision exit: ' + IntToStr(ProvisionExit));
  SaveStringToFile(BootstrapLog, 'Setup: offline provision exit ' + IntToStr(ProvisionExit) + #13#10, True);
  if ProvisionExit <> 0 then begin
    { Never report success: Setup exits non-zero (GetCustomSetupExitCode). }
    Log('Offline provision FAILED; Setup exit code will be 20. Bootstrap log: ' + BootstrapLog);
    LogBootstrapTail;
    SuppressibleMsgBox('Installation failed: offline verification/activation exited with code ' + IntToStr(ProvisionExit) +
      '. No online fallback was attempted; any previous release and shortcuts are retained.' + #13#10#13#10 +
      'Details: ' + BootstrapLog + #13#10 + 'Runtime details: ' + ExpandConstant('{app}\install_log.txt'),
      mbCriticalError, MB_OK, IDOK);
  end;
end;
function GetCustomSetupExitCode: Integer;
begin
  { Inno reserves 1-8. 20 = offline provisioning failed or never ran. }
  if ProvisionExit <> 0 then Result := 20 else Result := 0;
end;
procedure CurPageChanged(CurPageID: Integer);
begin
  if CurPageID = wpFinished then begin
    if ProvisionExit = 0 then WizardForm.FinishedLabel.Caption := 'Offline release verified and activated. Reopen the Start Menu shortcut.'
    else WizardForm.FinishedLabel.Caption := 'Installation FAILED (offline provision exit ' + IntToStr(ProvisionExit) + '). Previous release and shortcuts are retained. Bootstrap details: ' + BootstrapLog + '. Runtime details: install_log.txt. No online fallback was attempted.';
  end;
end;
