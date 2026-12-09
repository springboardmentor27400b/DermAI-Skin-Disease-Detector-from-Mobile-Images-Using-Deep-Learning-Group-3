@echo off
title DermAI - Backend API Server (Port 8000)
cd /d "%~dp0"
echo ========================================================
echo   Starting DermAI FastAPI Backend Service...
echo   Database: MongoDB (dermai_db on localhost:27017)
echo   Working Directory: %~dp0
echo   Command: python -m uvicorn backend.app.main:app --reload --port 8000
echo ========================================================
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload --reload-dir backend
pause
