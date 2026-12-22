# Photogrammetry

Desktop software for UAS photos: georeferenced orthomosaic, linework for Civil 3D,
ground control and accuracy reporting. Currently the user interface only; the
processing stages are placeholders (`src/photogrammetry/pipeline`).

## Setup

    & "$env:USERPROFILE\miniforge3\Scripts\conda.exe" env create -p .conda -f environment.yml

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
| `src/photogrammetry/pipeline` | Where the processing stages plug in |
