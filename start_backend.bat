@echo off
title DermAI Backend Server
echo Starting DermAI Backend API on http://127.0.0.1:8000 with PAD-UFES-20 model support ...
cd /d "%~dp0dermai\backend"
"..\.ml-venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
pause
