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

[Code]
const
  WebView2 = 'Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}';

function HasWebView2: Boolean;
var
  Version: String;
begin
  Result := (RegQueryStringValue(HKLM32, 'SOFTWARE\' + WebView2, 'pv', Version) or
             RegQueryStringValue(HKCU, 'Software\' + WebView2, 'pv', Version)) and
            (Version <> '') and (Version <> '0.0.0.0');
end;

{ Windows 11 and current Windows 10 include the WebView2 runtime. Fetch Microsoft's installer only when it is missing. }
function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Code: Integer;
begin
  Result := '';
  if HasWebView2 then
    exit;
  try
    DownloadTemporaryFile('https://go.microsoft.com/fwlink/p/?LinkId=2124703', 'WebView2Setup.exe', '', nil);
    Exec(ExpandConstant('{tmp}\WebView2Setup.exe'), '/silent /install', '', SW_SHOW, ewWaitUntilTerminated, Code);
  except
    Log(GetExceptionMessage);
  end;
  if not HasWebView2 then
    Result := 'Mosaic Studio needs the Microsoft Edge WebView2 Runtime. Connect to the internet and try again, or install it from https://developer.microsoft.com/microsoft-edge/webview2.';
end;
