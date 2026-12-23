@echo off
REM Set up everything the operators need on a new Windows machine. See install.py.
setlocal
set "PATH=%PATH%;%USERPROFILE%\.pixi\bin;%LOCALAPPDATA%\pixi\bin"
where pixi >nul 2>nul && goto run
echo pixi, which installs the environments, was not found.
choice /m "Install it now with winget"
if errorlevel 2 echo Install it from https://pixi.sh and run this again.& exit /b 1
winget install --id prefix-dev.pixi --exact --source winget || exit /b 1
where pixi >nul 2>nul || (echo pixi is installed. Open a new window and run this again.& exit /b 1)
:run
pixi exec --spec "python=3.12" python "%~dp0install.py" %*
exit /b %errorlevel%
