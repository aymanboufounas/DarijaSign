@echo off
setlocal
cd /d "%~dp0"
set "compose=docker compose -f docker\compose.yaml --profile training"
if "%~1"=="" goto all
if /i "%~1"=="prepare" goto prepare
if /i "%~1"=="train" goto train
if /i "%~1"=="weights" goto weights
if /i "%~1"=="train-transfer" goto transfer
if /i "%~1"=="prepare-karsl" goto prepare_karsl
if /i "%~1"=="train-karsl" goto train_karsl
if /i "%~1"=="evaluate-karsl" goto evaluate_karsl
if /i "%~1"=="prepare-asl" goto prepare_asl
if /i "%~1"=="train-asl" goto train_asl
if /i "%~1"=="train-asl-landmarks" goto train_asl_landmarks
if /i "%~1"=="evaluate-asl" goto evaluate_asl
if /i "%~1"=="diagnose-asl" goto diagnose_asl
if /i "%~1"=="sample-asl" goto sample_asl
if /i "%~1"=="train-asl-personal" goto train_asl_personal
if /i "%~1"=="evaluate-asl-personal" goto evaluate_asl_personal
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
:weights
%compose% run --rm --no-deps --build --entrypoint python prepare -u -m scripts.pretrained
exit /b %errorlevel%
:transfer
set "review="
if /i "%~2"=="--reviewed" set "review=--reviewed"
%compose% run --rm --no-deps --build pipeline %review% --visual-model cnn_lstm_transfer
exit /b %errorlevel%
:prepare_karsl
%compose% run --rm --no-deps --build --entrypoint python prepare -u -m scripts.pipeline prepare --dataset-source karsl
exit /b %errorlevel%
:train_karsl
set "review="
if /i "%~2"=="--reviewed" set "review=--reviewed"
%compose% run --rm --no-deps --build pipeline %review% --visual-model cnn_lstm_transfer --dataset-source karsl
exit /b %errorlevel%
:evaluate_karsl
%compose% run --rm --no-deps --build --entrypoint python pipeline -u -m scripts.evaluate_karsl
exit /b %errorlevel%
:prepare_asl
set "review="
if /i "%~2"=="--accept-research-license" set "review=--accept-research-license"
%compose% run --rm --no-deps --build --entrypoint python prepare -u -m scripts.asl_demo prepare %review%
exit /b %errorlevel%
:train_asl
%compose% run --rm --no-deps --build --entrypoint python pipeline -u -m scripts.asl_demo train
exit /b %errorlevel%
:train_asl_landmarks
%compose% run --rm --no-deps --build --entrypoint python pipeline -u -m scripts.asl_demo train-landmarks
exit /b %errorlevel%
:evaluate_asl
%compose% run --rm --no-deps --build --entrypoint python pipeline -u -m scripts.asl_demo evaluate
exit /b %errorlevel%
:diagnose_asl
%compose% run --rm --no-deps --build --entrypoint python pipeline -u -m scripts.asl_demo diagnose
exit /b %errorlevel%
:sample_asl
%compose% run --rm --no-deps --build -e "HAND2EAR_HOST_ROOT=%CD%" --entrypoint python prepare -u -m scripts.asl_demo sample
exit /b %errorlevel%

:train_asl_personal
%compose% run --rm --no-deps --build --entrypoint python pipeline -u -m scripts.asl_demo prepare-personal
if errorlevel 1 exit /b %errorlevel%
%compose% run --rm --no-deps --build --entrypoint python pipeline -u -m scripts.asl_demo train-personal
exit /b %errorlevel%

:evaluate_asl_personal
%compose% run --rm --no-deps --build --entrypoint python pipeline -u -m scripts.asl_demo evaluate-personal
exit /b %errorlevel%
