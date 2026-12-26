; Inno Setup 6 installer script for AI Station (per-user, no admin rights required).
; Invoked by build-exe.ps1 -Release with:
;   iscc /DMyAppVersion=2.7.0-rc.10 /DMyAppFileVersion=2.7.0.10 /DMySourceDir=... /DMyIconFile=... /DMyOutputDir=... /DMyOutputBaseFilename=AI-Station-Setup-2.7.0-rc.10 windows\ai-station.iss

#ifndef MyAppVersion
  #define MyAppVersion "2.7.0-rc.10"
#endif
#ifndef MyAppFileVersion
  #define MyAppFileVersion "2.7.0.10"
#endif
#ifndef MySourceDir
  #define MySourceDir "..\dist\AI-Station"
#endif
#ifndef MyIconFile
  #define MyIconFile "..\.build\ai-station.ico"
#endif
#ifndef MyOutputDir
  #define MyOutputDir "..\dist"
#endif
#ifndef MyOutputBaseFilename
  #define MyOutputBaseFilename "AI-Station-Setup-" + MyAppVersion
#endif

[Setup]
AppId=AIStation
AppName=AI Station
AppVersion={#MyAppVersion}
AppVerName=AI Station {#MyAppVersion}
AppPublisher=mfgAkilae
AppPublisherURL=https://github.com/mfgAkilae/AIStation
AppSupportURL=https://github.com/mfgAkilae/AIStation/issues
AppUpdatesURL=https://github.com/mfgAkilae/AIStation/releases
DefaultDirName={localappdata}\Programs\AI Station
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir={#MyOutputDir}
OutputBaseFilename={#MyOutputBaseFilename}
SetupIconFile={#MyIconFile}
UninstallDisplayIcon={app}\AI-Station.exe
UninstallDisplayName=AI Station
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
CloseApplications=yes
CloseApplicationsFilter=AI-Station.exe,Qwen-Station-q27.exe,Qwen-Station.exe,Inkling-Station.exe
RestartApplications=no
CreateUninstallRegKey=not IsPortableInstall
Uninstallable=not IsPortableInstall
VersionInfoVersion={#MyAppFileVersion}
VersionInfoCompany=mfgAkilae
VersionInfoDescription=AI Station Setup
VersionInfoProductName=AI Station
; Windows only accepts numbers here, so the text field carries the name of a beta.
VersionInfoProductVersion={#MyAppFileVersion}
VersionInfoProductTextVersion={#MyAppVersion}
VersionInfoCopyright=Copyright (c) mfgAkilae
VersionInfoOriginalFileName={#MyOutputBaseFilename}.exe

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Check: not IsPortableInstall

[InstallDelete]
; Clean out previous --onedir internals and legacy single-file backup/temp/migration artifacts before installing fresh files.
Type: filesandordirs; Name: "{app}\_internal"
Type: files; Name: "{app}\AI-Station.exe.bak"
Type: files; Name: "{app}\AI-Station.exe.tmp"
Type: files; Name: "{app}\AI-Station.setup-migrating.old"

[Files]
Source: "{#MySourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{userprograms}\AI Station"; Filename: "{app}\AI-Station.exe"; WorkingDir: "{app}"; Comment: "Unified local AI station for Qwen4, Qwen3.8, Gemma 4, Inkling 2 Mini and local GGUFs"; Check: not IsPortableInstall
Name: "{userdesktop}\AI Station"; Filename: "{app}\AI-Station.exe"; WorkingDir: "{app}"; Comment: "Unified local AI station for Qwen4, Qwen3.8, Gemma 4, Inkling 2 Mini and local GGUFs"; Tasks: desktopicon; Check: not IsPortableInstall

[Run]
Filename: "{app}\AI-Station.exe"; Parameters: "{code:PostInstallParams}"; Description: "{cm:LaunchProgram,AI Station}"; Flags: nowait postinstall skipifsilent

[Code]
function IsPortableInstall: Boolean;
begin
  Result := CompareText(ExpandConstant('{param:AISPORTABLE|0}'), '1') = 0;
end;

function PostInstallParams(Param: String): String;
var
  SrcName: String;
  MigFrom: String;
begin
  Result := '';
  MigFrom := ExpandConstant('{param:AISMIGFROM|NONE}');
  if (MigFrom <> '') and (CompareText(MigFrom, 'NONE') <> 0) then
  begin
    Result := '--migrate-from ' + MigFrom;
    Exit;
  end;
  SrcName := Lowercase(ExtractFileName(ExpandConstant('{srcexe}')));
  if Pos('qwen-station', SrcName) = 1 then
    Result := '--migrate-from qwen-station'
  else if Pos('inkling-station', SrcName) = 1 then
    Result := '--migrate-from inkling-station';
end;

function CopyRunningSetupExe(const SourceFile, DestFile: String): Boolean;
var
  Payload: AnsiString;
begin
  // Inno Setup's CopyFile/FileCopy intentionally refuse {srcexe} before ssInstall
  // (IsProtectedSrcExe). LoadStringFromLockedFile opens with fsReadWrite sharing and
  // reads raw binary bytes into an AnsiString, which SaveStringToFile writes verbatim.
  Result := False;
  if not LoadStringFromLockedFile(SourceFile, Payload) then
  begin
    Log('Migration LoadStringFromLockedFile failed: ' + SourceFile);
    Exit;
  end;
  if Length(Payload) = 0 then
  begin
    Log('Migration LoadStringFromLockedFile read 0 bytes: ' + SourceFile);
    Exit;
  end;
  DeleteFile(DestFile);
  Result := SaveStringToFile(DestFile, Payload, False);
  Payload := '';
  if not Result then
    Log('Migration SaveStringToFile failed: ' + DestFile);
end;

function InitializeSetup(): Boolean;
var
  SrcExe: String;
  SrcDir: String;
  MigTarget: String;
  TempSetup: String;
  MigLog: String;
  Params: String;
  Arg: String;
  I: Integer;
  Retries: Integer;
  ErrorCode: Integer;
begin
  Result := True;
  MigTarget := ExpandConstant('{param:AISMIGTARGET|NONE}');
  if (MigTarget <> '') and (CompareText(MigTarget, 'NONE') <> 0) then
  begin
    // Re-launched from outside {app} during a legacy v1.1.0 migration: wait for the original
    // {app}\AI-Station.exe stub to finish exiting and delete it before Restart Manager / [Files].
    Log('Migration child started; waiting to clear ' + MigTarget);
    Retries := 0;
    while FileExists(MigTarget) and (not DeleteFile(MigTarget)) and (Retries < 50) do
    begin
      Sleep(200);
      Retries := Retries + 1;
    end;
    Log('Migration target cleared=' + IntToStr(Ord(not FileExists(MigTarget))) + ' after retries=' + IntToStr(Retries));
    Exit;
  end;

  SrcExe := ExpandConstant('{srcexe}');
  Log('InitializeSetup srcexe=' + SrcExe);
  // Handle one-time migration from legacy v1.1.0 single-file self-updater (AI-Station.exe)
  // OR a legacy QwenStation / InklingStation self-updater that copied the setup over its own .exe.
  // Because Inno Setup reads its compressed payload from {srcexe} during extraction, we must
  // NEVER rename {srcexe} in-place. Instead, copy ourselves outside {app} into AIStation\updates,
  // re-launch from there, and exit immediately so the original executable is unlocked and replaceable.
  if (CompareText(ExtractFileName(SrcExe), 'AI-Station.exe') = 0) or
     (CompareText(ExtractFileName(SrcExe), 'Qwen-Station-q27.exe') = 0) or
     (CompareText(ExtractFileName(SrcExe), 'Qwen-Station.exe') = 0) or
     (CompareText(ExtractFileName(SrcExe), 'Inkling-Station.exe') = 0) then
  begin
    SrcDir := ExtractFileDir(SrcExe);
    TempSetup := ExpandConstant('{localappdata}\AIStation\updates\AI-Station-Setup-{#MyAppVersion}-migrating.exe');
    ForceDirectories(ExtractFileDir(TempSetup));
    if not CopyRunningSetupExe(SrcExe, TempSetup) then
      Exit;

    if CompareText(ExtractFileName(SrcExe), 'AI-Station.exe') = 0 then
    begin
      Params := '/DIR="' + SrcDir + '" /AISMIGTARGET="' + SrcExe + '"';
      if FileExists(AddBackslash(SrcDir) + 'ai-station.json') then
        Params := Params + ' /NOICONS /AISPORTABLE=1';
    end
    else
    begin
      if (CompareText(ExtractFileName(SrcExe), 'Inkling-Station.exe') = 0) then
      begin
        Params := '/AISMIGFROM=inkling-station';
        if FileExists(AddBackslash(SrcDir) + 'inkling-station.json') then
          Params := Params + ' /DIR="' + AddBackslash(SrcDir) + 'AI-Station" /NOICONS /AISPORTABLE=1';
      end
      else
      begin
        Params := '/AISMIGFROM=qwen-station';
        if FileExists(AddBackslash(SrcDir) + 'qwen-station.json') then
          Params := Params + ' /DIR="' + AddBackslash(SrcDir) + 'AI-Station" /NOICONS /AISPORTABLE=1';
      end;
    end;

    MigLog := ExpandConstant('{param:AISMIGLOG|NONE}');
    if (MigLog <> '') and (CompareText(MigLog, 'NONE') <> 0) then
      Params := Params + ' /LOG="' + MigLog + '"';

    // Forward only safe Inno Setup switches (never internal /SL5= stub flags or app --flags)
    for I := 1 to ParamCount do
    begin
      Arg := Uppercase(ParamStr(I));
      if (Arg = '/VERYSILENT') or (Arg = '/SILENT') or
         (Arg = '/SUPPRESSMSGBOXES') or (Arg = '/NORESTART') or
         (Arg = '/SP-') or (Arg = '/NOICONS') or
         (Arg = '/AISPORTABLE=1') then
      begin
        if Pos(' ' + Arg, Uppercase(Params)) = 0 then
          Params := Params + ' ' + ParamStr(I);
      end;
    end;

    Log('Migration launching ' + TempSetup + ' ' + Params);
    if Exec(TempSetup, Params, ExtractFileDir(TempSetup), SW_SHOWNORMAL, ewNoWait, ErrorCode) then
    begin
      Result := False;
      Exit;
    end;
    Log('Migration Exec failed with code ' + IntToStr(ErrorCode) + '; trying ShellExec');
    if ShellExec('', TempSetup, Params, ExtractFileDir(TempSetup), SW_SHOWNORMAL, ewNoWait, ErrorCode) then
    begin
      Result := False;
      Exit;
    end;
    Log('Migration ShellExec failed with code ' + IntToStr(ErrorCode));
  end;
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssInstall then
  begin
    // Remove the legacy single-file Uninstall entry so Add/Remove Programs only shows one AI Station entry.
    if not IsPortableInstall then
    begin
      RegDeleteKeyIncludingSubkeys(HKCU, 'Software\Microsoft\Windows\CurrentVersion\Uninstall\AIStation');
    end;
  end;
end;
