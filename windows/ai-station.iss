; Inno Setup 6 installer script for AI Station (per-user, no admin rights required).
; Invoked by build-exe.ps1 -Release with:
;   iscc /DMyAppVersion=1.1.1 /DMyAppFileVersion=1.1.1.0 /DMySourceDir=... /DMyIconFile=... /DMyOutputDir=... /DMyOutputBaseFilename=AI-Station-Setup-1.1.1 windows\ai-station.iss

#ifndef MyAppVersion
  #define MyAppVersion "1.1.1"
#endif
#ifndef MyAppFileVersion
  #define MyAppFileVersion "1.1.1.0"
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
; Clean out previous --onedir internals and legacy single-file backup/temp artifacts before installing fresh files.
Type: filesandordirs; Name: "{app}\_internal"
Type: files; Name: "{app}\AI-Station.exe.bak"
Type: files; Name: "{app}\AI-Station.exe.tmp"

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

procedure CurStepChanged(CurStep: TSetupStep);
var
  TargetExe: String;
  MigratingExe: String;
begin
  if CurStep = ssInstall then
  begin
    // Handle one-time migration from legacy v1.1.0 single-file self-updater, which copies
    // the downloaded setup executable over {app}\AI-Station.exe before launching it.
    // NTFS allows renaming a running executable so Inno Setup can write the new --onedir binary.
    TargetExe := ExpandConstant('{app}\AI-Station.exe');
    if CompareText(ExpandConstant('{srcexe}'), TargetExe) = 0 then
    begin
      MigratingExe := ExpandConstant('{app}\AI-Station.setup-migrating.old');
      DeleteFile(MigratingExe);
      RenameFile(TargetExe, MigratingExe);
    end;

    // Remove the legacy single-file Uninstall entry so Add/Remove Programs only shows one AI Station entry.
    if not IsPortableInstall then
    begin
      RegDeleteKeyIncludingSubkeys(HKCU, 'Software\Microsoft\Windows\CurrentVersion\Uninstall\AIStation');
    end;
  end;
end;
