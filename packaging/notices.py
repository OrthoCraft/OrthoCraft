"""Writes LICENSE-THIRD-PARTY.md and licenses/ from the packages installed in .conda.

Run it again whenever the packages change:  .\\.conda\\python.exe packaging\\notices.py
The outside programs in tools/ are not packages, so they are listed in HEAD below by hand.
"""

from __future__ import annotations

import json
import shutil
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "licenses"

HEAD = """# Third-party software

OrthoCraft's own code is licensed under Apache 2.0 or MIT (see `LICENSE-APACHE` and
`LICENSE-MIT`). Everything below belongs to its own authors and keeps its own license.

## Outside programs and data

| Part | Used for | License | Where it comes from |
| --- | --- | --- | --- |
| COLMAP 4.2.1 (our build, without SiftGPU or SuiteSparse) | Placing photos, dense depth | BSD 3-Clause | https://github.com/colmap/colmap |
| cusift, with code from CudaSift and VLFeat | Feature finding and matching | MIT and BSD 2-Clause (`licenses/cusift`) | https://github.com/DetermLZ/colmap-no-siftgpu |
| OpenMVS 2.3.0 | Dense point cloud | AGPL 3.0 | https://github.com/cdcseacave/openMVS |
| OpenPointClass (`pcclassify`) and its model | Point classification | AGPL 3.0 (no separate license found for the model) | https://github.com/uav4geo/OpenPointClass |
| PDAL | Ground classification | BSD 3-Clause | https://github.com/PDAL/PDAL |
| LaMa (ONNX) | Generative Fill | Apache 2.0 | https://huggingface.co/Carve/LaMa-ONNX |
| NVIDIA CUDA and cuDSS libraries | Graphics card computing | NVIDIA's license agreements | https://docs.nvidia.com/cuda/eula/ |
| Geoid grids | Height conversion | Published by NOAA and NGA, distributed by the PROJ project | https://cdn.proj.org |

"""


# Where a package's own details name no page, or the wrong one.
LINKS = {"tbb": "https://github.com/uxlfoundation/oneTBB",
         "tcm": "https://pypi.org/project/tcmlib/",
         "pyside6": "https://wiki.qt.io/Qt_for_Python",
         "pycolmap": "https://github.com/colmap/colmap",
         "onnxruntime": "https://onnxruntime.ai"}


def link_of(name: str, package: Path) -> str:
    """The page of whoever made a package, from the details conda keeps with it."""
    if name in LINKS:
        return LINKS[name]
    if name.startswith(("aws-c-", "aws-checksums", "aws-crt-")):  # some point at each other
        return f"https://github.com/awslabs/{name}"
    about = package / "info" / "about.json"
    data = json.loads(about.read_text(encoding="utf-8")) if about.is_file() else {}
    for key in ("home", "dev_url", "doc_url"):
        found = data.get(key)
        if isinstance(found, list):
            found = found[0] if found else None
        if found:
            return found.strip()
    return ""


def main() -> None:
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir()
    # compiled into our COLMAP build, so not a package
    shutil.copytree(ROOT / "packaging" / "cusift", OUT / "cusift")
    rows, missing = {}, []
    for record in sorted((ROOT / ".conda" / "conda-meta").glob("*.json")):
        data = json.loads(record.read_text(encoding="utf-8"))
        name = data["name"]
        package = Path(data.get("extracted_package_dir", ""))
        rows[name] = (data["version"], data.get("license") or "not stated",
                      link_of(name, package))
        texts = Path(data.get("extracted_package_dir", "")) / "info" / "licenses"
        if texts.is_dir():
            shutil.copytree(texts, OUT / name, dirs_exist_ok=True)
        else:
            missing.append(name)
    for name in ("pycolmap", "onnxruntime"):  # installed with pip
        dist = metadata.distribution(name)
        said = dist.metadata.get("License-Expression") or dist.metadata.get("License")
        rows[name] = (dist.version, said.splitlines()[0] if said else "see licenses folder",
                      LINKS[name])
        found = [f for f in dist.files or ()
                 if any(word in f.name.upper() for word in ("LICENSE", "NOTICE", "COPYING"))]
        for f in found:
            (OUT / name).mkdir(exist_ok=True)
            shutil.copy(f.locate(), OUT / name / f.name)
        if not found:
            missing.append(name)
    table = ["## Python and its libraries", "",
             "Full license texts are in the `licenses` folder.", "",
             "| Package | Version | License | Made by |", "| --- | --- | --- | --- |"]
    table += [f"| {name} | {version} | {said} | {link} |"
              for name, (version, said, link) in sorted(rows.items())]
    if missing:
        table += ["", "No license file came with: " + ", ".join(sorted(missing)) + "."]
    (ROOT / "LICENSE-THIRD-PARTY.md").write_text(HEAD + "\n".join(table) + "\n",
                                                 encoding="utf-8", newline="\n")
    print(len(rows), "packages,", len(missing), "without a license file:", missing)


if __name__ == "__main__":
    main()
