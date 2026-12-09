@echo off
title DermAI Launcher
cd /d "%~dp0"
echo ========================================================
echo   Launching DermAI Skin Disease Detector System...
echo ========================================================
echo 1. Launching Backend on Port 8000 in new window...
start "DermAI Backend Server" run_backend.bat

timeout /t 3 /nobreak >nul

echo 2. Launching Frontend on Port 5173 in new window...
start "DermAI Frontend Server" run_frontend.bat

echo.
echo ========================================================
echo   Both services started!
echo   Frontend: http://localhost:5173
echo   Backend Swagger: http://127.0.0.1:8000/docs
echo ========================================================
echo.
pause

