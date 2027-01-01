#ifndef StudioVersion
  #error Pass /DStudioVersion from Cargo.toml
#endif
#define Stem "Mosaic-Studio-" + StudioVersion + "-windows-x86_64"

[Setup]
AppId=com.github.fazin-ahamed.mosaic-studio
AppName=Mosaic Studio
AppVersion={#StudioVersion}
AppPublisher=Mosaic
AppPublisherURL=https://github.com/fazin-ahamed/Mosaic
AppSupportURL=https://github.com/fazin-ahamed/Mosaic/issues
AppUpdatesURL=https://github.com/fazin-ahamed/Mosaic/releases
DefaultDirName={localappdata}\Programs\Mosaic Studio
DefaultGroupName=Mosaic Studio
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
UninstallDisplayIcon={app}\Mosaic Studio.exe
SetupIconFile=..\..\studio\assets\mosaic-studio.ico
OutputDir=..\..\dist
OutputBaseFilename={#Stem}-Setup
WizardStyle=modern
Compression=lzma2/fast
SolidCompression=yes
VersionInfoVersion={#StudioVersion}.0
CloseApplications=yes
RestartApplications=no

[Tasks]
Name: desktopicon; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "..\..\dist\staging\{#Stem}\Mosaic Studio\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\Mosaic Studio"; Filename: "{app}\Mosaic Studio.exe"; WorkingDir: "{app}"
Name: "{autodesktop}\Mosaic Studio"; Filename: "{app}\Mosaic Studio.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\Mosaic Studio.exe"; Description: "Open Mosaic Studio"; Flags: nowait postinstall skipifsilent
