@echo off
setlocal
cd /d "%~dp0"
if "%~1"=="" goto full
if /i "%~1"=="--local-only" if "%~2"=="" goto local
echo Usage: cleanup.cmd [--local-only]
exit /b 2
:local
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\reset_project.ps1" -LocalOnly
exit /b %errorlevel%
:full
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\reset_project.ps1"
exit /b %errorlevel%
