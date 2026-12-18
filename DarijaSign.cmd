@echo off
setlocal
cd /d "%~dp0"
set "envfile="
if exist .env set "envfile=--env-file .env"
docker compose %envfile% -f docker\compose.yaml --profile app up -d --build
if errorlevel 1 goto failed
curl.exe --silent --show-error --fail --retry 45 --retry-delay 2 --retry-all-errors --max-time 30 http://127.0.0.1:3000/api/health >nul
if errorlevel 1 goto failed
start "" "http://127.0.0.1:3000"
exit /b 0
:failed
echo Check Docker Desktop and run docker compose -f docker\compose.yaml --profile app logs
pause
exit /b 1
