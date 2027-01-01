<p align="center">
  <img src="src/photogrammetry/resources/logo.png" alt="OrthoCraft logo" width="140">
</p>

<h1 align="center">OrthoCraft</h1>

OrthoCraft turns overlapping drone photos into measured maps and 3D data: calibrated cameras,
a dense point cloud, surface and ground models, a georeferenced orthomosaic and linework for
Civil 3D. It is written and tested on Windows with an NVIDIA graphics card.

> **Work in progress.** It is provided as is. Check results against your own survey points
> before you rely on them, and see [KNOWN_LIMITS.md](KNOWN_LIMITS.md).

## Features

**Photos and control**
- Reads GPS positions from photos and DJI `.MRK` files
- Imports control and check points, with manual and automatic marking
- Coordinate systems and vertical datums, including imported geoid grids

**Processing**
- Calibration against ground control, with GPU feature finding, matching and photo placing
- Dense point cloud, with Fine Detail to measure curbs and walls again at full size
- Surface model, ground model and ground classification
- Orthomosaic that draws cars and other small objects from one photo and leaves out moving cars
- Edit Mosaic to pick the best photo for an area, and Generative Fill

**Measuring and drawing**
- 3D view with profiles
- Area and volume (cut and fill) measuring
- Contours and linework, with export to Civil 3D

**Output**
- GeoTIFF orthomosaic, surface and ground models, and map tiles
- Point clouds (LAS, LAZ, XYZ) and contours (DXF, SHP, PDF)
- Accuracy report that checks the exported files against your surveyed points

Gaussian Splat and Mesh are not built yet.

## What you need

- Windows 10 or 11
- An NVIDIA graphics card
- 32GB RAM (min) 64FB RAM (rec)
- Drone photos with GPS positions, and surveyed control and check points for accurate work

## Install

Download the installer and its `.bin` file from the
[latest release](https://github.com/OrthoCraft/OrthoCraft/releases/latest) into one folder, then run
the installer.

Or install it with [Scoop](https://scoop.sh):

If you don't have Scoop yet, open PowerShell (not as administrator) and run these one at a time:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

```powershell
Invoke-RestMethod -Uri https://get.scoop.sh | Invoke-Expression
```

Adding a bucket needs Git. If you don't have it:

```powershell
scoop install git
```

Then add the OrthoCraft bucket and install:

```powershell
scoop bucket add orthocraft https://github.com/OrthoCraft/scoop-bucket
```

```powershell
scoop install orthocraft
```

## Uninstall

If you installed with Scoop:

```powershell
scoop uninstall orthocraft
```

To remove Scoop itself too, along with everything installed with it:

```powershell
scoop uninstall scoop
```

If you used the installer, go to **Settings > Apps > Installed apps**, pick OrthoCraft and choose
**Uninstall**.

Your project files stay either way.

## Getting started

1. Create a new project and add your photos.
2. Pick your coordinate system, then import and mark your control and check points.
3. On the Processing page run Calibration, then Dense Point Cloud, then Orthomosaic.
4. Read the quality report before you use any result.

## License

OrthoCraft's own code is licensed under either of the [Apache License 2.0](LICENSE-APACHE)
or the [MIT License](LICENSE-MIT), at your option. The tools and libraries it uses keep their
own licenses, listed in [LICENSE-THIRD-PARTY.md](LICENSE-THIRD-PARTY.md). Some of them, such
as the AGPL parts, add conditions if you share the app.

## CoAuthor
Claude



The rest of this page is for building it from the source.
## Setup

    & "$env:USERPROFILE\miniforge3\Scripts\conda.exe" env create -p .conda -f environment.yml

Build the GPU code (needs the CUDA Toolkit and VS 2022 Build Tools; without it
the processor is used, much more slowly):

    .\src\photogrammetry\native\build.cmd

## Run

    .\run.cmd

Use **More > Create sample project** to try every view with simulated data.

## Test

    .\.conda\python.exe -m pytest

## Layout

| Folder | Contents |
| --- | --- |
| `src/photogrammetry/core` | Project file, coordinate systems, photo and point import, DXF, report. No Qt. |
| `src/photogrammetry/ui` | PySide6 interface |
| `src/photogrammetry/pipeline` | The processing stages |

GPU work: the app expects our own build of COLMAP 4.2.1 in `tools/colmap-cusift/`, made from the [cusift fork](https://github.com/DetermLZ/colmap-no-siftgpu) (tag `4.2.1-cusift.3`) with CUDA and cuDSS, SuiteSparse off, and our change to track linking. It has no SiftGPU. Without it, feature finding, matching and photo placing run on the processor, and the Dense Point Cloud is not available.

Dense cloud: unpack the official OpenMVS 2.3.0 Windows release into `tools/openmvs-2.3.0/` (2.4.0's CUDA code does not load on RTX 30 cards). The COLMAP build above is needed too. Without OpenMVS, set Engine to COLMAP on the Dense Point Cloud card. The depth maps are joined by this app's own GPU code (`native/fuse.cu`, built by the same `build.cmd`); without it OpenMVS joins them, which is much slower.

Orthomosaic: run Calibration, then Orthomosaic on the Processing page. It writes `orthomosaic.tif` (with `.tfw`) and the tie point surface to `<project>_processing/ortho/`.

Edit Mosaic (on the Orthomosaic page): outline an area, pick the photo that shows it best, and Apply. The photo is colour matched and blended into its surroundings. Use Flat for tall thin objects such as towers. Undo Last Edit puts the pixels back. Running Orthomosaic again starts over, and tiles or other copies made earlier are not updated.

Generative Fill paints over an outlined area with LaMa (Apache 2.0). Put `lama_fp32.onnx` from https://huggingface.co/Carve/LaMa-ONNX in `tools/lama/`. Filled areas are made up: they are outlined while editing and listed in `ortho/generated_areas.geojson`. Don't measure from them.

In the orthomosaic, each car, shrub or other small free standing thing is drawn from one photo, so joins between photos run around it instead of through it.

With a dense cloud, the photos of each place are also compared first. One that shows a passing car, glare or a burnt out roof where the others agree gives way to another, so moving cars are left out (a car that stood still in most photos stays). Trees are drawn on a smoother surface, one photo at a time. Each part of the site keeps about the brightness its own photos had, and very bright colours are eased toward white instead of cut off. The saved surface model is not affected.

Dense processing measures a photo's depth once and shares it between blocks when there is enough free disk space for the temporary depth maps.

The quality report records what thinning removed, and checks the exported files: their coordinate system and age, heights of the surface model, ground model and surface points at your surveyed points, contour fit, and a picture of the orthomosaic at each surveyed point.

Fine Detail: outlines on the FINE layer are measured again on the full size photos, only the part of each photo that shows them, and merged into the cloud with a blend of 0.5, 1 or 1.5 ft outside the edge. Fine Points sets how many are kept inside them (Fewer, More or All). Add Fine Detail to Current Cloud measures only the outlines and swaps those points into the cloud you have.

Calibration names any photo click or survey point that disagrees with the rest.

Vertical Datum in Coordinate System is Orthometric unless you change it. In Hawaii, where there is no official vertical datum, Orthometric and NAVD88 heights are both labeled "Hawaii Local Orthometric height (OPUS)" in the exported files and the report.

GEOID12B (Hawaii): an option in Coordinate System converts photo heights with the grid in `tools/geoid/us_noaa_g2012bh0.tif`, from cdn.proj.org.
