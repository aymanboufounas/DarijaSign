@echo off
setlocal
cd /d "%~dp0"
set "compose=docker compose -f docker\compose.yaml --profile training"
if "%~1"=="" goto all
if /i "%~1"=="prepare" goto prepare
if /i "%~1"=="train" goto train
echo Run pipeline.cmd prepare first. Review the licenses and annotations before running pipeline.cmd train --reviewed
exit /b 2
:all
call "%~f0" prepare
if errorlevel 1 goto failed
echo Review the downloaded licenses, videos and labels under data\raw\live-sources.
echo DODa is for non-commercial use only.
choice /c YN /m "Have you checked the labels and confirmed your rights to train on both datasets"
if not "%errorlevel%"=="1" exit /b 1
call "%~f0" train --reviewed
if errorlevel 1 goto failed
call "%~dp0DarijaSign.cmd"
exit /b %errorlevel%
:failed
echo Pipeline stopped. See the message above.
pause
exit /b 1
:prepare
%compose% run --rm --no-deps --build prepare
exit /b %errorlevel%
:train
set "review="
if /i "%~2"=="--reviewed" set "review=--reviewed"
%compose% run --rm --no-deps --build pipeline %review%
exit /b %errorlevel%
