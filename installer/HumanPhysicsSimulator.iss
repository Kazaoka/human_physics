; Inno Setup script for Human Physics Simulator.
; Built by installer\build_installer.ps1, which passes /DAppVersion=x.y.z.

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif

#define AppName "左手で触りたいおじさん"
#define ProjectRoot ".."

[Setup]
AppId={{8EA9A707-94DB-482B-8533-06BA5F7B12F7}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher=Human Physics Project
DefaultDirName={localappdata}\Programs\HumanPhysicsSimulator
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir={#ProjectRoot}\dist
OutputBaseFilename=HumanPhysicsSimulator-Setup-{#AppVersion}
SetupIconFile={#ProjectRoot}\resources\app.ico
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
UninstallDisplayName={#AppName} {#AppVersion}
UninstallDisplayIcon={app}\human_physics_server.exe
VersionInfoVersion={#AppVersion}.0
VersionInfoProductVersion={#AppVersion}
CloseApplications=yes

[Languages]
Name: "japanese"; MessagesFile: "compiler:Languages\Japanese.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[CustomMessages]
japanese.DesktopTask=デスクトップにアイコンを作成
english.DesktopTask=Create a desktop icon

[Tasks]
Name: "desktopicon"; Description: "{cm:DesktopTask}"; GroupDescription: "Additional icons:"; Flags: unchecked

[Files]
Source: "{#ProjectRoot}\build\Release\human_physics_server.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#ProjectRoot}\config\simulator_config.json"; DestDir: "{app}\config"; Flags: ignoreversion
Source: "{#ProjectRoot}\web\*"; DestDir: "{app}\web"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#ProjectRoot}\VERSION"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
; WorkingDir matters: the server resolves web\ and simulator.log relative to its working directory.
Name: "{group}\{#AppName}"; Filename: "{app}\human_physics_server.exe"; WorkingDir: "{app}"; Comment: "{#AppName} {#AppVersion}"
Name: "{group}\Uninstall {#AppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\human_physics_server.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[UninstallDelete]
Type: files; Name: "{app}\simulator.log"

[InstallDelete]
; Start menu folder created by earlier builds (browser/guide shortcuts and the old name).
Type: filesandordirs; Name: "{userprograms}\Human Physics Simulator"
