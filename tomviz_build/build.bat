@echo off
REM Build Tomviz. Needs the tomviz-dev environment active and TOMVIZ_DEV set.
if not defined TOMVIZ_DEV echo Set TOMVIZ_DEV to the folder that holds the tomviz clone.& exit /b 1
if not defined CONDA_PREFIX echo Activate the tomviz-dev environment first.& exit /b 1

set "SRC=%TOMVIZ_DEV%\tomviz"
set "BLD=%TOMVIZ_DEV%\tomviz-build"

if exist "%BLD%\build.ninja" goto build
cmake -S "%SRC%" -B "%BLD%" -G Ninja ^
  -DCMAKE_BUILD_TYPE:STRING=RelWithDebInfo ^
  -DCMAKE_INSTALL_LIBDIR:STRING=lib ^
  -DTOMVIZ_USE_EXTERNAL_VTK:BOOL=ON ^
  -DENABLE_TESTING:BOOL=ON ^
  -DPython3_FIND_STRATEGY:STRING=LOCATION ^
  "-DZLIB_LIBRARY=%CONDA_PREFIX%\Library\lib\zlib.lib" ^
  "-DZLIB_INCLUDE_DIR=%CONDA_PREFIX%\Library\include"
if errorlevel 1 exit /b 1

:build
cmake --build "%BLD%"
