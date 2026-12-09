@echo off
title DermAI - Frontend UI Server (Port 5173)
cd /d "%~dp0\frontend"
echo ========================================================
echo   Starting DermAI React Frontend Service...
echo   URL: http://localhost:5173
echo ========================================================
npm run dev
pause

