@echo off
rem Start the application from the project's own environment.
set "ROOT=%~dp0"
set "PYTHONPATH=%ROOT%src"
set "PATH=%ROOT%.conda;%ROOT%.conda\Library\bin;%ROOT%.conda\Scripts;%PATH%"
set "GDAL_DATA=%ROOT%.conda\Library\share\gdal"
set "PROJ_DATA=%ROOT%.conda\Library\share\proj"
"%ROOT%.conda\python.exe" -m photogrammetry %*
