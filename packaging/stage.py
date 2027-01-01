"""Gather what the installer ships into E:/Dev/build-tools/stage, then list DLLs Windows may not have."""
import glob, re, shutil, subprocess
from pathlib import Path
root, stage = Path("E:/Dev/photogrammetry"), Path("E:/Dev/build-tools/stage")
for name in subprocess.run(["git", "-C", str(root), "ls-files"], capture_output=True, text=True, check=True).stdout.splitlines():
    if name.startswith(("src/", "licenses/")) or name in ("run.cmd", "start.pyw", "README.md", "KNOWN_LIMITS.md", "LICENSE-APACHE", "LICENSE-MIT", "THIRD_PARTY_NOTICES.md"):
        (stage / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / name, stage / name)
shutil.copy2(root / "start.pyw", stage / "start.pyw")
shutil.copytree(root / "src/photogrammetry/native/bin", stage / "src/photogrammetry/native/bin", dirs_exist_ok=True)
for tool in ("colmap-cusift", "openmvs-2.3.0", "classify", "lama", "geoid"):
    # nvcuda.dll belongs to the graphics driver and must come from the PC itself
    shutil.copytree(root / "tools" / tool, stage / "tools" / tool, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("nvcuda.dll", "__pycache__", "*.zip", "*.7z"))
dumpbin = sorted(glob.glob(r"C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC/Tools/MSVC/*/bin/Hostx64/x64/dumpbin.exe"))[-1]
system = Path("C:/Windows/System32")
for folder in ["tools/colmap-cusift/bin", "tools/openmvs-2.3.0", "tools/classify", "src/photogrammetry/native/bin"]:
    files = [p for p in (stage / folder).rglob("*") if p.suffix.lower() in (".exe", ".dll", ".pyd")]
    have = {p.name.lower() for p in files}
    need = {}
    for f in files:
        out = subprocess.run([dumpbin, "/dependents", str(f)], capture_output=True, text=True).stdout
        for d in re.findall(r"^\s+(\S+\.dll)\s*$", out, re.M | re.I):
            if d.lower() not in have and not d.lower().startswith(("api-ms-", "ext-ms-")):
                need.setdefault(d.lower(), f.name)
    print(folder, len(files), "files; from outside:", sorted(need))
