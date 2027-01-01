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
| OpenSfM camera sensor list | Starting focal length when a photo records none | BSD (`src/photogrammetry/resources/sensors_opensfm.LICENSE.txt`) | https://github.com/mapillary/OpenSfM |
| Geoid grids | Height conversion | Published by NOAA and NGA, distributed by the PROJ project | https://cdn.proj.org |

## Python and its libraries

Full license texts are in the `licenses` folder.

| Package | Version | License | Made by |
| --- | --- | --- | --- |
| _python_abi3_support | 1.0 | MIT | https://github.com/conda-forge/python-abi3-feedstock |
| aiohappyeyeballs | 2.7.1 | PSF-2.0 | https://github.com/aio-libs/aiohappyeyeballs |
| aiohttp | 3.14.5 | MIT AND Apache-2.0 | https://github.com/aio-libs/aiohttp |
| aiosignal | 1.4.0 | Apache-2.0 | https://github.com/aio-libs/aiosignal |
| attrs | 26.1.0 | MIT | https://attrs.readthedocs.io/en/stable/ |
| aws-c-auth | 1.1.0 | Apache-2.0 | https://github.com/awslabs/aws-c-auth |
| aws-c-cal | 1.0.0 | Apache-2.0 | https://github.com/awslabs/aws-c-cal |
| aws-c-common | 1.0.7 | Apache-2.0 | https://github.com/awslabs/aws-c-common |
| aws-c-compression | 1.0.0 | Apache-2.0 | https://github.com/awslabs/aws-c-compression |
| aws-c-http | 1.3.2 | Apache-2.0 | https://github.com/awslabs/aws-c-http |
| aws-c-io | 1.1.4 | Apache-2.0 | https://github.com/awslabs/aws-c-io |
| aws-c-s3 | 1.5.3 | Apache-2.0 | https://github.com/awslabs/aws-c-s3 |
| aws-c-sdkutils | 1.0.1 | Apache-2.0 | https://github.com/awslabs/aws-c-sdkutils |
| aws-checksums | 1.0.1 | Apache-2.0 | https://github.com/awslabs/aws-checksums |
| blosc | 1.21.7 | BSD-3-Clause | https://github.com/Blosc/c-blosc |
| brotli | 1.2.1 | MIT | http://github.com/google/brotli |
| brotli-bin | 1.2.1 | MIT | http://github.com/google/brotli |
| bzip2 | 1.0.8 | bzip2-1.0.6 | https://gitlab.com/bzip2/bzip2 |
| ca-certificates | 2026.11.20 | ISC | https://github.com/conda-forge/ca-certificates-feedstock |
| cairo | 1.18.6 | LGPL-2.1-only OR MPL-1.1 | http://cairographics.org/ |
| certifi | 2026.11.20 | ISC | http://certifi.io/ |
| cgns | 4.5.2 | Zlib | http://cgns.org |
| charset-normalizer | 3.5.3 | MIT | https://pypi.org/project/charset-normalizer/ |
| cli11 | 2.7.2 | BSD-3-Clause | https://github.com/CLIUtils/CLI11 |
| colorama | 0.4.6 | BSD-3-Clause | https://github.com/tartley/colorama |
| contourpy | 1.4.0 | BSD-3-Clause | https://github.com/contourpy/contourpy |
| cpython | 3.12.16 | Python-2.0 | https://www.python.org/ |
| cycler | 0.12.1 | BSD-3-Clause | https://github.com/matplotlib/cycler |
| cyclopts | 5.8.1 | Apache-2.0 | https://github.com/BrianPugh/cyclopts |
| docstring_parser | 0.18.0 | MIT | https://github.com/rr-/docstring_parser |
| docutils | 0.23.2 | LGPL-3.0-only | https://docutils.sourceforge.io/ |
| double-conversion | 3.4.0 | BSD-3-Clause | http://github.com/google/double-conversion |
| eigen-abi | 5.0.1.100 | MPL-2.0 | https://libeigen.gitlab.io/ |
| exceptiongroup | 1.3.2 | MIT and PSF-2.0 | https://pypi.org/project/exceptiongroup/ |
| exprtk | 0.0.3 | MIT | https://www.partow.net/programming/exprtk/index.html |
| ezdxf | 1.4.2 | MIT | http://github.com/mozman/ezdxf |
| fast_float | 9.0.1 | MIT | https://github.com/fastfloat/fast_float |
| fmt | 12.1.0 | MIT | https://fmt.dev/latest/ |
| font-ttf-dejavu-sans-mono | 2.37 | BSD-3-Clause | https://dejavu-fonts.github.io/ |
| font-ttf-inconsolata | 3.000 | OFL-1.1 | https://fonts.google.com/specimen/Inconsolata |
| font-ttf-source-code-pro | 2.038 | OFL-1.1 | https://adobe-fonts.github.io/source-code-pro/ |
| font-ttf-ubuntu | 0.83 | Ubuntu-font-1.0 | https://design.ubuntu.com/font/ |
| fontconfig | 2.18.4 | MIT | http://www.freedesktop.org/wiki/Software/fontconfig/ |
| fonts-conda-ecosystem | 1 | BSD-3-Clause | https://conda.io/ |
| fonts-conda-forge | 1 | BSD-3-Clause | https://conda-forge.org/ |
| fonttools | 4.69.1 | MIT | https://github.com/fonttools/fonttools |
| freetype | 2.15.0 | GPL-2.0-only OR FTL | https://www.freetype.org/ |
| freexl | 2.0.0 | MPL-1.1 | https://www.gaia-gis.it/fossil/freexl/index |
| fribidi | 1.0.18 | LGPL-2.1-or-later | https://github.com/fribidi/fribidi |
| frozenlist | 1.8.0 | Apache-2.0 | https://github.com/aio-libs/frozenlist |
| gdal | 3.13.4 | MIT | http://www.gdal.org/ |
| geos | 3.15.1 | LGPL-2.1-only | https://libgeos.org/ |
| gl2ps | 1.4.3 | LGPL-2.0-or-later OR LicenseRef-GL2PS | https://geuz.org/gl2ps/ |
| graphite2 | 1.3.15 | LGPL-2.0-or-later | http://graphite.sil.org/ |
| hdf4 | 4.2.15 | BSD-3-Clause | http://www.hdfgroup.org/HDF4/ |
| hdf5 | 2.3.0 | BSD-3-Clause | https://www.hdfgroup.org/solutions/hdf5/ |
| icu | 79.1 | MIT | https://icu.unicode.org/ |
| idna | 3.22 | BSD-3-Clause | https://pypi.org/project/idna |
| iniconfig | 2.3.1 | MIT | http://github.com/RonnyPfannschmidt/iniconfig |
| jsoncpp | 1.9.8 | LicenseRef-Public-Domain OR MIT | https://github.com/open-source-parsers/jsoncpp |
| kiwisolver | 1.5.1 | BSD-3-Clause | https://github.com/nucleic/kiwi |
| krb5 | 1.22.5 | MIT | http://web.mit.edu/kerberos |
| laspy | 2.7.0 | BSD-2-Clause | https://github.com/laspy/laspy |
| lazrs-python | 0.9.0 | MIT | https://pypi.org/project/lazrs/ |
| lcms2 | 2.20 | MIT | http://www.littlecms.com/ |
| lerc | 4.3.0 | Apache-2.0 | https://github.com/Esri/lerc |
| libaec | 1.1.8 | BSD-2-Clause | https://github.com/Deutsches-Klimarechenzentrum/libaec |
| libarchive | 3.8.11 | BSD-2-Clause | http://www.libarchive.org/ |
| libblas | 3.11.0 | BSD-3-Clause | https://github.com/conda-forge/blas-feedstock |
| libbrotlicommon | 1.2.1 | MIT | http://github.com/google/brotli |
| libbrotlidec | 1.2.1 | MIT | http://github.com/google/brotli |
| libbrotlienc | 1.2.1 | MIT | http://github.com/google/brotli |
| libcblas | 3.11.0 | BSD-3-Clause | https://github.com/conda-forge/blas-feedstock |
| libclang13 | 23.1.7 | Apache-2.0 WITH LLVM-exception | http://llvm.org/ |
| libcurl | 8.24.0 | curl | http://curl.haxx.se/ |
| libdeflate | 1.27 | MIT | https://github.com/ebiggers/libdeflate |
| libexpat | 2.11.0 | MIT | https://libexpat.github.io |
| libffi | 3.7.0 | MIT | https://sourceware.org/libffi/ |
| libfreetype | 2.15.0 | GPL-2.0-only OR FTL | https://www.freetype.org/ |
| libfreetype6 | 2.15.0 | GPL-2.0-only OR FTL | https://www.freetype.org/ |
| libgdal-core | 3.13.4 | MIT | http://www.gdal.org/ |
| libglib | 2.90.3 | LGPL-2.1-or-later | https://developer.gnome.org/glib/ |
| libharfbuzz | 15.2.0 | MIT | https://harfbuzz.github.io/ |
| libharu | 2.4.6 | Zlib | http://libharu.org/ |
| libhwloc | 2.15.0 | BSD-3-Clause | https://www.open-mpi.org/projects/hwloc/ |
| libhwy | 1.4.0 | Apache-2.0 OR BSD-3-Clause | https://github.com/google/highway |
| libiconv | 1.18 | LGPL-2.1-only | https://www.gnu.org/software/libiconv/ |
| libintl | 0.22.5 | LGPL-2.1-or-later | https://www.gnu.org/software/gettext/ |
| libjpeg-turbo | 3.2.2 | IJG AND BSD-3-Clause AND Zlib | https://libjpeg-turbo.org/ |
| libjxl | 0.13.0 | BSD-3-Clause | https://jpeg.org/jpegxl/ |
| libkml | 1.3.0 | BSD-3-Clause | https://github.com/libkml/libkml |
| liblapack | 3.11.0 | BSD-3-Clause | https://github.com/conda-forge/blas-feedstock |
| liblzma | 5.8.5 | 0BSD | http://tukaani.org/xz/ |
| libnetcdf | 4.10.1 | MIT | http://www.unidata.ucar.edu/software/netcdf/ |
| libogg | 1.3.5 | BSD-3-Clause | https://www.xiph.org/ |
| libpng | 1.6.59 | zlib-acknowledgement | http://www.libpng.org/pub/png/libpng.html |
| libpsl | 0.23.1 | MIT | https://github.com/rockdaboot/libpsl |
| libpython | 3.12.16 | Python-2.0 | https://www.python.org/ |
| libraqm | 0.11.0 | MIT | https://github.com/HOST-Oman/libraqm |
| librttopo | 1.1.0 | GPL-2.0-or-later | https://git.osgeo.org/gitea/rttopo/librttopo |
| libspatialite | 5.1.0 | MPL-1.1 | https://www.gaia-gis.it/fossil/libspatialite/index |
| libsqlite | 3.55.0 | blessing | http://www.sqlite.org/ |
| libssh2 | 1.11.1 | BSD-3-Clause | https://www.libssh2.org/ |
| libtheora | 1.2.0 | BSD-3-Clause | https://theora.org |
| libtiff | 4.7.2 | HPND | http://www.libtiff.org/ |
| libvorbis | 1.3.7 | BSD-3-Clause | https://www.xiph.org/ |
| libvulkan-loader | 1.4.370.0 | Apache-2.0 | https://github.com/KhronosGroup/Vulkan-Loader |
| libwebp-base | 1.6.0 | BSD-3-Clause | https://developers.google.com/speed/webp |
| libwinpthread | 12.0.0.r688.g6b2176247.1 | MIT | https://mingw-w64.sourceforge.io/ |
| libxml2 | 2.15.4 | MIT | http://xmlsoft.org/ |
| libxml2-16 | 2.15.4 | MIT | http://xmlsoft.org/ |
| libxml2-devel | 2.15.4 | MIT | http://xmlsoft.org/ |
| libxslt | 1.1.45 | MIT | https://gitlab.gnome.org/GNOME/libxslt |
| libzip | 1.12.1 | BSD-3-Clause | https://libzip.org/ |
| libzlib | 1.3.2 | Zlib | http://zlib.net/ |
| llvm-openmp | 23.1.7 | Apache-2.0 WITH LLVM-exception | http://openmp.llvm.org/ |
| lz4-c | 1.11.1 | BSD-2-Clause | https://www.lz4.org/ |
| lzo | 2.10 | GPL-2.0-or-later | http://www.oberhumer.com/opensource/lzo/ |
| m2r2 | 2.1.0 | MIT | https://github.com/crossnox/m2r2 |
| markdown-it-py | 4.4.0 | MIT | https://github.com/executablebooks/markdown-it-py |
| matplotlib-base | 3.11.2 | PSF-2.0 | http://matplotlib.org/ |
| mdurl | 0.1.2 | MIT | https://github.com/executablebooks/mdurl |
| minizip | 4.2.2 | Zlib | https://github.com/zlib-ng/minizip-ng |
| mistune | 3.3.4 | BSD-3-Clause | https://pypi.org/project/mistune |
| mkl | 2026.2.1 | LicenseRef-IntelSimplifiedSoftwareOct2022 | https://www.intel.com/content/www/us/en/developer/tools/oneapi/onemkl.html |
| msgpack-python | 1.2.4 | Apache-2.0 | http://msgpack.org/ |
| multidict | 7.3.0 | Apache-2.0 | http://github.com/aio-libs/multidict |
| munkres | 1.1.4 | Apache-2.0 | https://github.com/bmc/munkres |
| muparser | 2.3.5 | MIT | http://muparser.beltoforion.de/ |
| nlohmann_json | 3.12.0 | MIT | http://github.com/nlohmann/json |
| numpy | 2.5.5 | BSD-3-Clause | http://numpy.org/ |
| onnxruntime | 1.32.0 | MIT License | https://onnxruntime.ai |
| openjpeg | 2.5.4 | BSD-2-Clause | http://www.openjpeg.org/ |
| openssl | 3.6.5 | Apache-2.0 | https://www.openssl.org/ |
| packaging | 26.4 | Apache-2.0 | https://github.com/pypa/packaging |
| pcre2 | 10.49 | BSD-3-Clause | http://www.pcre.org/ |
| pillow | 13.0.0 | HPND | https://pillow.readthedocs.io/ |
| pip | 26.3.1 | MIT | https://pip.pypa.io/en/stable/ |
| pixman | 0.46.4 | MIT | http://www.pixman.org/ |
| platformdirs | 4.16.0 | MIT | https://pypi.org/project/platformdirs |
| pluggy | 1.7.0 | MIT | https://github.com/pytest-dev/pluggy |
| pooch | 1.9.0 | BSD-3-Clause | https://github.com/fatiando/pooch |
| proj | 9.9.1 | MIT | https://proj.org/ |
| propcache | 0.5.4 | Apache-2.0 | https://github.com/aio-libs/propcache |
| pugixml | 1.15 | MIT | http://pugixml.org/ |
| pycolmap | 4.2.1 | BSD-3-Clause | https://github.com/colmap/colmap |
| pygments | 2.21.0 | BSD-2-Clause | https://pygments.org/ |
| pyparsing | 3.3.4 | MIT | https://pyparsing-docs.readthedocs.io/ |
| pyproj | 3.8.0 | MIT | https://github.com/pyproj4/pyproj |
| pyside6 | 6.12.1 | LGPL-3.0-only | https://wiki.qt.io/Qt_for_Python |
| pytest | 9.2.0 | MIT | https://docs.pytest.org/en/latest/ |
| python | 3.12.16 | Python-2.0 | https://www.python.org/ |
| python-dateutil | 4.0.0 | Apache-2.0 | https://dateutil.readthedocs.org/ |
| python-gil | 3.12.16 | Python-2.0 | https://www.python.org/ |
| python-tzdata | 2026.6 | Apache-2.0 | https://github.com/python/tzdata |
| python_abi | 3.12 | BSD-3-Clause | https://github.com/conda-forge/python_abi-feedstock |
| pyvista | 0.49.3 | MIT | https://github.com/pyvista/pyvista |
| pyvista-validation | 0.2.2 | MIT | https://github.com/pyvista/pyvista-validation |
| pyvistaqt | 0.14.2 | MIT | https://github.com/pyvista/pyvistaqt |
| qhull | 2020.2 | LicenseRef-Qhull | http://www.qhull.org/ |
| qt6-main | 6.12.1 | LGPL-3.0-only | https://qt.io/ |
| qtpy | 2.4.3 | MIT | https://github.com/spyder-ide/qtpy |
| requests | 2.34.2 | Apache-2.0 | http://python-requests.org/ |
| rich | 15.0.0 | MIT | https://github.com/Textualize/rich |
| rich-rst | 2.2.0 | MIT | https://rich-rst.readthedocs.io |
| scipy | 1.18.1 | BSD-3-Clause | http://www.scipy.org/ |
| scooby | 0.12.1 | MIT | https://github.com/banesullivan/scooby/ |
| setuptools | 84.2.1 | MIT | https://github.com/pypa/setuptools |
| snappy | 1.3.1 | BSD-3-Clause | https://github.com/google/snappy |
| sqlite | 3.55.0 | blessing | http://www.sqlite.org/ |
| tbb | 2023.2.0 | Apache-2.0 | https://github.com/uxlfoundation/oneTBB |
| tcm | 1.6.0 | Apache-2.0 WITH LLVM-exception | https://pypi.org/project/tcmlib/ |
| tk | 8.6.13 | TCL | http://www.tcl.tk/ |
| tomli | 2.5.0 | MIT | https://pypi.org/project/tomli |
| typing-extensions | 4.16.0 | PSF-2.0 | https://github.com/python/typing_extensions |
| typing_extensions | 4.16.0 | PSF-2.0 | https://github.com/python/typing_extensions |
| tzdata | 2026e | LicenseRef-Public-Domain | https://www.iana.org/time-zones |
| ucrt | 10.0.28000.0 | LicenseRef-MicrosoftWindowsSDK10 | https://developer.microsoft.com/en-us/windows/downloads/windows-sdk/ |
| unicodedata2 | 18.0.0 | Apache-2.0 | https://github.com/mikekap/unicodedata2 |
| uriparser | 1.0.3 | BSD-3-Clause | https://uriparser.github.io/ |
| urllib3 | 2.8.1 | MIT | https://pypi.org/project/urllib3/ |
| utfcpp | 5.0.1 | BSL-1.0 | https://github.com/nemtrif/utfcpp |
| vc | 14.5 | BSD-3-Clause | https://github.com/conda/conda/wiki/VC-features |
| vc14_runtime | 14.52.37029 | LicenseRef-MicrosoftVisualCpp2015-2022Runtime | https://visualstudio.microsoft.com/downloads/ |
| vcomp14 | 14.52.37029 | LicenseRef-MicrosoftVisualCpp2015-2022Runtime | https://visualstudio.microsoft.com/downloads/ |
| viskores | 1.2.0 | BSD-3-Clause | https://github.com/Viskores/viskores |
| vtk-base | 9.7.2 | BSD-3-Clause | http://www.vtk.org/ |
| wheel | 0.48.0 | MIT | https://github.com/pypa/wheel |
| wslink | 2.7.0 | BSD-3-Clause | https://github.com/kitware/wslink |
| xerces-c | 3.3.0 | Apache-2.0 | http://xerces.apache.org/xerces-c/ |
| yarl | 1.25.1 | Apache-2.0 | https://github.com/aio-libs/yarl |
| zlib | 1.3.2 | Zlib | http://zlib.net/ |
| zlib-ng | 2.3.3 | Zlib | https://github.com/zlib-ng/zlib-ng |
| zstd | 1.6.0 | BSD-3-Clause | http://www.zstd.net/ |

No license file came with: libsqlite, sqlite, utfcpp.
