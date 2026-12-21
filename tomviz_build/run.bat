@echo off
REM Start the self-built Tomviz with this repo's operators and a light theme.
if not defined TOMVIZ_DEV echo Set TOMVIZ_DEV to the folder that holds the tomviz clone.& exit /b 1
if not defined CONDA_PREFIX echo Activate the tomviz-dev environment first.& exit /b 1

set "QT_PLUGIN_PATH=%CONDA_PREFIX%\Library\lib\qt6\plugins"
set "QT_QPA_PLATFORM=windows:darkmode=0"
set "TOMVIZ_CUSTOM_TRANSFORMS_PATH=%~dp0..\local-operators"
start "" "%TOMVIZ_DEV%\tomviz-build\bin\tomviz.exe" %*
