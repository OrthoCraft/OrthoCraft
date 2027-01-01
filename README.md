# pixelChaser

Desktop software for UAS photos. It calibrates them against ground control, builds sparse
and dense point clouds, surface and ground models and a georeferenced orthomosaic, draws
linework for Civil 3D, measures areas and volumes, and writes an accuracy report.
Gaussian Splat and Mesh are not built yet.

It is written and tested on Windows with an NVIDIA graphics card.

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
