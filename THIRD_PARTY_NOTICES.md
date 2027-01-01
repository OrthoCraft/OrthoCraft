# Third-party software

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

## Python and its libraries

Full license texts are in the `licenses` folder.

| Package | Version | License |
| --- | --- | --- |
| _python_abi3_support | 1.0 | MIT |
| aiohappyeyeballs | 2.7.1 | PSF-2.0 |
| aiohttp | 3.14.5 | MIT AND Apache-2.0 |
| aiosignal | 1.4.0 | Apache-2.0 |
| attrs | 26.1.0 | MIT |
| aws-c-auth | 1.1.0 | Apache-2.0 |
| aws-c-cal | 1.0.0 | Apache-2.0 |
| aws-c-common | 1.0.7 | Apache-2.0 |
| aws-c-compression | 1.0.0 | Apache-2.0 |
| aws-c-http | 1.3.2 | Apache-2.0 |
| aws-c-io | 1.1.4 | Apache-2.0 |
| aws-c-s3 | 1.5.3 | Apache-2.0 |
| aws-c-sdkutils | 1.0.1 | Apache-2.0 |
| aws-checksums | 1.0.1 | Apache-2.0 |
| blosc | 1.21.7 | BSD-3-Clause |
| brotli | 1.2.1 | MIT |
| brotli-bin | 1.2.1 | MIT |
| bzip2 | 1.0.8 | bzip2-1.0.6 |
| ca-certificates | 2026.11.20 | ISC |
| cairo | 1.18.6 | LGPL-2.1-only OR MPL-1.1 |
| certifi | 2026.11.20 | ISC |
| cgns | 4.5.2 | Zlib |
| charset-normalizer | 3.5.3 | MIT |
| cli11 | 2.7.2 | BSD-3-Clause |
| colorama | 0.4.6 | BSD-3-Clause |
| contourpy | 1.4.0 | BSD-3-Clause |
| cpython | 3.12.16 | Python-2.0 |
| cycler | 0.12.1 | BSD-3-Clause |
| cyclopts | 5.8.1 | Apache-2.0 |
| docstring_parser | 0.18.0 | MIT |
| docutils | 0.23.2 | LGPL-3.0-only |
| double-conversion | 3.4.0 | BSD-3-Clause |
| eigen-abi | 5.0.1.100 | MPL-2.0 |
| exceptiongroup | 1.3.2 | MIT and PSF-2.0 |
| exprtk | 0.0.3 | MIT |
| ezdxf | 1.4.2 | MIT |
| fast_float | 9.0.1 | MIT |
| fmt | 12.1.0 | MIT |
| font-ttf-dejavu-sans-mono | 2.37 | BSD-3-Clause |
| font-ttf-inconsolata | 3.000 | OFL-1.1 |
| font-ttf-source-code-pro | 2.038 | OFL-1.1 |
| font-ttf-ubuntu | 0.83 | Ubuntu-font-1.0 |
| fontconfig | 2.18.4 | MIT |
| fonts-conda-ecosystem | 1 | BSD-3-Clause |
| fonts-conda-forge | 1 | BSD-3-Clause |
| fonttools | 4.69.1 | MIT |
| freetype | 2.15.0 | GPL-2.0-only OR FTL |
| freexl | 2.0.0 | MPL-1.1 |
| fribidi | 1.0.18 | LGPL-2.1-or-later |
| frozenlist | 1.8.0 | Apache-2.0 |
| gdal | 3.13.4 | MIT |
| geos | 3.15.1 | LGPL-2.1-only |
| gl2ps | 1.4.3 | LGPL-2.0-or-later OR LicenseRef-GL2PS |
| graphite2 | 1.3.15 | LGPL-2.0-or-later |
| hdf4 | 4.2.15 | BSD-3-Clause |
| hdf5 | 2.3.0 | BSD-3-Clause |
| icu | 79.1 | MIT |
| idna | 3.22 | BSD-3-Clause |
| iniconfig | 2.3.1 | MIT |
| jsoncpp | 1.9.8 | LicenseRef-Public-Domain OR MIT |
| kiwisolver | 1.5.1 | BSD-3-Clause |
| krb5 | 1.22.5 | MIT |
| laspy | 2.7.0 | BSD-2-Clause |
| lazrs-python | 0.9.0 | MIT |
| lcms2 | 2.20 | MIT |
| lerc | 4.3.0 | Apache-2.0 |
| libaec | 1.1.8 | BSD-2-Clause |
| libarchive | 3.8.11 | BSD-2-Clause |
| libblas | 3.11.0 | BSD-3-Clause |
| libbrotlicommon | 1.2.1 | MIT |
| libbrotlidec | 1.2.1 | MIT |
| libbrotlienc | 1.2.1 | MIT |
| libcblas | 3.11.0 | BSD-3-Clause |
| libclang13 | 23.1.7 | Apache-2.0 WITH LLVM-exception |
| libcurl | 8.24.0 | curl |
| libdeflate | 1.27 | MIT |
| libexpat | 2.11.0 | MIT |
| libffi | 3.7.0 | MIT |
| libfreetype | 2.15.0 | GPL-2.0-only OR FTL |
| libfreetype6 | 2.15.0 | GPL-2.0-only OR FTL |
| libgdal-core | 3.13.4 | MIT |
| libglib | 2.90.3 | LGPL-2.1-or-later |
| libharfbuzz | 15.2.0 | MIT |
| libharu | 2.4.6 | Zlib |
| libhwloc | 2.15.0 | BSD-3-Clause |
| libhwy | 1.4.0 | Apache-2.0 OR BSD-3-Clause |
| libiconv | 1.18 | LGPL-2.1-only |
| libintl | 0.22.5 | LGPL-2.1-or-later |
| libjpeg-turbo | 3.2.2 | IJG AND BSD-3-Clause AND Zlib |
| libjxl | 0.13.0 | BSD-3-Clause |
| libkml | 1.3.0 | BSD-3-Clause |
| liblapack | 3.11.0 | BSD-3-Clause |
| liblzma | 5.8.5 | 0BSD |
| libnetcdf | 4.10.1 | MIT |
| libogg | 1.3.5 | BSD-3-Clause |
| libpng | 1.6.59 | zlib-acknowledgement |
| libpsl | 0.23.1 | MIT |
| libpython | 3.12.16 | Python-2.0 |
| libraqm | 0.11.0 | MIT |
| librttopo | 1.1.0 | GPL-2.0-or-later |
| libspatialite | 5.1.0 | MPL-1.1 |
| libsqlite | 3.55.0 | blessing |
| libssh2 | 1.11.1 | BSD-3-Clause |
| libtheora | 1.2.0 | BSD-3-Clause |
| libtiff | 4.7.2 | HPND |
| libvorbis | 1.3.7 | BSD-3-Clause |
| libvulkan-loader | 1.4.370.0 | Apache-2.0 |
| libwebp-base | 1.6.0 | BSD-3-Clause |
| libwinpthread | 12.0.0.r688.g6b2176247.1 | MIT |
| libxml2 | 2.15.4 | MIT |
| libxml2-16 | 2.15.4 | MIT |
| libxml2-devel | 2.15.4 | MIT |
| libxslt | 1.1.45 | MIT |
| libzip | 1.12.1 | BSD-3-Clause |
| libzlib | 1.3.2 | Zlib |
| llvm-openmp | 23.1.7 | Apache-2.0 WITH LLVM-exception |
| lz4-c | 1.11.1 | BSD-2-Clause |
| lzo | 2.10 | GPL-2.0-or-later |
| m2r2 | 2.1.0 | MIT |
| markdown-it-py | 4.4.0 | MIT |
| matplotlib-base | 3.11.2 | PSF-2.0 |
| mdurl | 0.1.2 | MIT |
| minizip | 4.2.2 | Zlib |
| mistune | 3.3.4 | BSD-3-Clause |
| mkl | 2026.2.1 | LicenseRef-IntelSimplifiedSoftwareOct2022 |
| msgpack-python | 1.2.4 | Apache-2.0 |
| multidict | 7.3.0 | Apache-2.0 |
| munkres | 1.1.4 | Apache-2.0 |
| muparser | 2.3.5 | MIT |
| nlohmann_json | 3.12.0 | MIT |
| numpy | 2.5.5 | BSD-3-Clause |
| onnxruntime | 1.32.0 | MIT License |
| openjpeg | 2.5.4 | BSD-2-Clause |
| openssl | 3.6.5 | Apache-2.0 |
| packaging | 26.4 | Apache-2.0 |
| pcre2 | 10.49 | BSD-3-Clause |
| pillow | 13.0.0 | HPND |
| pip | 26.3.1 | MIT |
| pixman | 0.46.4 | MIT |
| platformdirs | 4.16.0 | MIT |
| pluggy | 1.7.0 | MIT |
| pooch | 1.9.0 | BSD-3-Clause |
| proj | 9.9.1 | MIT |
| propcache | 0.5.4 | Apache-2.0 |
| pugixml | 1.15 | MIT |
| pycolmap | 4.2.1 | BSD-3-Clause |
| pygments | 2.21.0 | BSD-2-Clause |
| pyparsing | 3.3.4 | MIT |
| pyproj | 3.8.0 | MIT |
| pyside6 | 6.12.1 | LGPL-3.0-only |
| pytest | 9.2.0 | MIT |
| python | 3.12.16 | Python-2.0 |
| python-dateutil | 4.0.0 | Apache-2.0 |
| python-gil | 3.12.16 | Python-2.0 |
| python-tzdata | 2026.6 | Apache-2.0 |
| python_abi | 3.12 | BSD-3-Clause |
| pyvista | 0.49.3 | MIT |
| pyvista-validation | 0.2.2 | MIT |
| pyvistaqt | 0.14.2 | MIT |
| qhull | 2020.2 | LicenseRef-Qhull |
| qt6-main | 6.12.1 | LGPL-3.0-only |
| qtpy | 2.4.3 | MIT |
| requests | 2.34.2 | Apache-2.0 |
| rich | 15.0.0 | MIT |
| rich-rst | 2.2.0 | MIT |
| scipy | 1.18.1 | BSD-3-Clause |
| scooby | 0.12.1 | MIT |
| setuptools | 84.2.1 | MIT |
| snappy | 1.3.1 | BSD-3-Clause |
| sqlite | 3.55.0 | blessing |
| tbb | 2023.2.0 | Apache-2.0 |
| tcm | 1.6.0 | Apache-2.0 WITH LLVM-exception |
| tk | 8.6.13 | TCL |
| tomli | 2.5.0 | MIT |
| typing-extensions | 4.16.0 | PSF-2.0 |
| typing_extensions | 4.16.0 | PSF-2.0 |
| tzdata | 2026e | LicenseRef-Public-Domain |
| ucrt | 10.0.28000.0 | LicenseRef-MicrosoftWindowsSDK10 |
| unicodedata2 | 18.0.0 | Apache-2.0 |
| uriparser | 1.0.3 | BSD-3-Clause |
| urllib3 | 2.8.1 | MIT |
| utfcpp | 5.0.1 | BSL-1.0 |
| vc | 14.5 | BSD-3-Clause |
| vc14_runtime | 14.52.37029 | LicenseRef-MicrosoftVisualCpp2015-2022Runtime |
| vcomp14 | 14.52.37029 | LicenseRef-MicrosoftVisualCpp2015-2022Runtime |
| viskores | 1.2.0 | BSD-3-Clause |
| vtk-base | 9.7.2 | BSD-3-Clause |
| wheel | 0.48.0 | MIT |
| wslink | 2.7.0 | BSD-3-Clause |
| xerces-c | 3.3.0 | Apache-2.0 |
| yarl | 1.25.1 | Apache-2.0 |
| zlib | 1.3.2 | Zlib |
| zlib-ng | 2.3.3 | Zlib |
| zstd | 1.6.0 | BSD-3-Clause |

No license file came with: libsqlite, sqlite, utfcpp.
