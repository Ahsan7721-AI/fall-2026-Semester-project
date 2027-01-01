@echo off
title AI Student Performance Analyzer
cd /d "%~dp0"

where py >nul 2>nul
if %errorlevel%==0 (
    set PY=py
) else (
    set PY=python
)

echo ============================================
echo  Installing NumPy and pandas (first time)...
echo ============================================
%PY% -m pip install -r requirements.txt

echo.
echo ============================================
echo  Starting website at http://localhost:8000
echo  Band karne ke liye Ctrl+C dabayein
echo ============================================
start /min cmd /c "timeout /t 2 >nul & start http://localhost:8000"
%PY% app.py

pause
