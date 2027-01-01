; Builds the OrthoCraft installer from a staging folder made by packaging\stage.py.
;   ISCC.exe /DStage=<staging folder> /DOut=<output folder> packaging\installer.iss
; The parts are kept under 2 GB, the largest file a GitHub release takes.

#define Version "0.1.1"

[Setup]
AppId={{7E0B3C52-6E0B-4A53-9C2F-0C7F5A8D31B4}
AppName=OrthoCraft
AppVersion={#Version}
AppPublisher=zlschnko
DefaultDirName={localappdata}\Programs\OrthoCraft
PrivilegesRequired=lowest
DisableProgramGroupPage=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
OutputDir={#Out}
OutputBaseFilename=OrthoCraft-Setup-{#Version}
SetupIconFile={#Stage}\src\photogrammetry\resources\logo.ico
UninstallDisplayIcon={app}\src\photogrammetry\resources\logo.ico
Compression=lzma2
SolidCompression=yes
LZMAUseSeparateProcess=yes
LZMANumBlockThreads=8
DiskSpanning=yes
DiskSliceSize=2000000000
WizardStyle=modern

[Tasks]
Name: desktopicon; Description: "Add a desktop shortcut"

[Files]
Source: "{#Stage}\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion

[Icons]
Name: "{autoprograms}\OrthoCraft"; Filename: "{app}\.conda\pythonw.exe"; Parameters: """{app}\start.pyw"""; WorkingDir: "{app}"; IconFilename: "{app}\src\photogrammetry\resources\logo.ico"; AppUserModelID: "OrthoCraft.app"
Name: "{autodesktop}\OrthoCraft"; Filename: "{app}\.conda\pythonw.exe"; Parameters: """{app}\start.pyw"""; WorkingDir: "{app}"; IconFilename: "{app}\src\photogrammetry\resources\logo.ico"; AppUserModelID: "OrthoCraft.app"; Tasks: desktopicon

[Run]
; Python was packed on another PC: this points its settings files at the folder it is in now.
; Without it Qt looks for its window plugin in a folder that isn't there.
Filename: "{app}\.conda\python.exe"; Parameters: """{app}\.conda\Scripts\conda-unpack-script.py"""; WorkingDir: "{app}"; StatusMsg: "Setting up Python..."; Flags: runhidden waituntilterminated
; Done once here so the first start doesn't have to.
Filename: "{app}\.conda\python.exe"; Parameters: "-m compileall -q -j 0 ""{app}\.conda\Lib"" ""{app}\src"""; WorkingDir: "{app}"; StatusMsg: "Preparing Python files..."; Flags: runhidden waituntilterminated
; Windows checks new files when they are first loaded: do that now, not at the first start.
Filename: "{app}\.conda\python.exe"; Parameters: """{app}\start.pyw"" --warm-up"; WorkingDir: "{app}"; StatusMsg: "Loading OrthoCraft once, so that it starts quickly..."; Flags: runhidden waituntilterminated
Filename: "{app}\.conda\pythonw.exe"; Parameters: """{app}\start.pyw"""; WorkingDir: "{app}"; Description: "Start OrthoCraft"; Flags: postinstall nowait skipifsilent

[UninstallDelete]
; Python writes cache files beside its code while running
Type: filesandordirs; Name: "{app}\src"
Type: filesandordirs; Name: "{app}\.conda"
