; Inno Setup 6 installer script for AI Station (per-user, no admin rights required).
; Invoked by build-exe.ps1 -Release with:
;   iscc /DMyAppVersion=1.1.2 /DMyAppFileVersion=1.1.2.0 /DMySourceDir=... /DMyIconFile=... /DMyOutputDir=... /DMyOutputBaseFilename=AI-Station-Setup-1.1.2 windows\ai-station.iss

#ifndef MyAppVersion
  #define MyAppVersion "1.1.2"
#endif
#ifndef MyAppFileVersion
  #define MyAppFileVersion "1.1.2.0"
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
CloseApplicationsFilter=AI-Station.exe
RestartApplications=no
CreateUninstallRegKey=not IsPortableInstall
Uninstallable=not IsPortableInstall
VersionInfoVersion={#MyAppFileVersion}
VersionInfoCompany=mfgAkilae
VersionInfoDescription=AI Station Setup
VersionInfoProductName=AI Station
VersionInfoProductVersion={#MyAppVersion}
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
Filename: "{app}\AI-Station.exe"; Description: "{cm:LaunchProgram,AI Station}"; Flags: nowait postinstall skipifsilent

[Code]
function IsPortableInstall: Boolean;
begin
  Result := CompareText(ExpandConstant('{param:AISPORTABLE|0}'), '1') = 0;
end;

function InitializeSetup(): Boolean;
var
  SrcExe: String;
  SrcDir: String;
  TempSetup: String;
  Params: String;
  Arg: String;
  I: Integer;
  ErrorCode: Integer;
begin
  Result := True;
  if CompareText(ExpandConstant('{param:AISMIGRATE|0}'), '1') = 0 then
  begin
    // Let the launching {app}\AI-Station.exe stub finish exiting before Restart Manager checks locks.
    Sleep(500);
    Exit;
  end;

  SrcExe := ExpandConstant('{srcexe}');
  // Handle one-time migration from legacy v1.1.0 single-file self-updater, which copies
  // the downloaded setup executable over {app}\AI-Station.exe and launches it from there.
  // Because Inno Setup reads its compressed payload from {srcexe} during extraction, we must
  // NEVER rename {srcexe} in-place. Instead, copy ourselves outside {app} into AIStation\updates,
  // re-launch from there, and exit immediately so {app}\AI-Station.exe is unlocked and replaceable.
  if CompareText(ExtractFileName(SrcExe), 'AI-Station.exe') = 0 then
  begin
    SrcDir := ExtractFileDir(SrcExe);
    TempSetup := ExpandConstant('{localappdata}\AIStation\updates\AI-Station-Setup-{#MyAppVersion}-migrating.exe');
    ForceDirectories(ExtractFileDir(TempSetup));
    if FileCopy(SrcExe, TempSetup, False) then
    begin
      Params := '/DIR=' + AddQuotes(SrcDir) + ' /AISMIGRATE=1';
      if FileExists(AddBackslash(SrcDir) + 'ai-station.json') then
        Params := Params + ' /NOICONS /AISPORTABLE=1';
      // Forward only safe Inno Setup switches (never internal /SL5= stub flags or app --flags)
      for I := 1 to ParamCount do
      begin
        Arg := Uppercase(ParamStr(I));
        if (Arg = '/VERYSILENT') or (Arg = '/SILENT') or
           (Arg = '/SUPPRESSMSGBOXES') or (Arg = '/NORESTART') or
           (Arg = '/SP-') or (Arg = '/NOICONS') or
           (Arg = '/AISPORTABLE=1') then
        begin
          Params := Params + ' ' + ParamStr(I);
        end;
      end;
      if Exec(TempSetup, Params, '', SW_SHOWNORMAL, ewNoWait, ErrorCode) then
      begin
        Result := False;
        Exit;
      end;
    end;
  end;
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  TargetExe: String;
  Retries: Integer;
begin
  if CurStep = ssInstall then
  begin
    // When re-launched from InitializeSetup migration, wait briefly for the original stub to unlock {app}\AI-Station.exe.
    if CompareText(ExpandConstant('{param:AISMIGRATE|0}'), '1') = 0 then
    begin
      TargetExe := ExpandConstant('{app}\AI-Station.exe');
      Retries := 0;
      while FileExists(TargetExe) and (not DeleteFile(TargetExe)) and (Retries < 40) do
      begin
        Sleep(200);
        Retries := Retries + 1;
      end;
    end;

    // Remove the legacy single-file Uninstall entry so Add/Remove Programs only shows one AI Station entry.
    if not IsPortableInstall then
    begin
      RegDeleteKeyIncludingSubkeys(HKCU, 'Software\Microsoft\Windows\CurrentVersion\Uninstall\AIStation');
    end;
  end;
end;
