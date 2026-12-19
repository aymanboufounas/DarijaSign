@echo off
setlocal
cd /d "%~dp0"
set "compose=docker compose -f docker\compose.yaml --profile training"
if /i "%~1"=="prepare" goto prepare
if /i "%~1"=="train" goto train
if /i "%~1"=="evaluate" goto evaluate
if /i "%~1"=="translate" goto translate
echo Usage: darija.cmd prepare ^| train [--epochs N] [--batch N] ^| evaluate [--limit N] ^| translate "English text"
exit /b 2
:prepare
%compose% run --rm --no-deps --build --entrypoint python prepare -u -m scripts.darija_nlp prepare
exit /b %errorlevel%
:train
%compose% run --rm --no-deps --build --entrypoint python pipeline -u -m scripts.darija_nlp train %2 %3 %4 %5
exit /b %errorlevel%
:evaluate
%compose% run --rm --no-deps --build --entrypoint python pipeline -u -m scripts.darija_nlp evaluate %2 %3
exit /b %errorlevel%
:translate
%compose% run --rm --no-deps --build --entrypoint python pipeline -u -m scripts.darija_nlp translate %2 %3 %4 %5 %6 %7 %8 %9
exit /b %errorlevel%
