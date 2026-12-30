@echo off
rem Builds the GPU code: all of it, or only the parts named (build.cmd fuse).
rem Needs the CUDA Toolkit and Visual Studio 2022 Build Tools.
setlocal
set "PARTS=%*"
if not defined PARTS set "PARTS=sharpen fuse ortho"
set "VCVARS=%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
call "%VCVARS%" >nul || exit /b 1
cd /d "%~dp0"
if not exist bin mkdir bin
for %%N in (%PARTS%) do (
    nvcc -O3 -std=c++17 --shared -Xcompiler /MT -Xcompiler /Zc:preprocessor -o bin\%%N.dll %%N.cu || exit /b 1
    del bin\%%N.lib bin\%%N.exp 2>nul
    echo Built bin\%%N.dll
)
