@echo off
setlocal

echo ================================================
echo   AeroSense AI - ISRO SIH 2025
echo   Air Pollution Prediction System
echo ================================================
echo.

cd /d "%~dp0"
set "PYTHON_EXE=%~dp0venv\Scripts\python.exe"

if not exist "%PYTHON_EXE%" (
    echo ERROR: Python environment not found at %PYTHON_EXE%
    pause
    exit /b 1
)

echo [1/2] Training ML Models (this may take 2-4 minutes)...
"%PYTHON_EXE%" backend\train_models.py
if errorlevel 1 (
    echo ERROR: Training failed. Check Python environment.
    pause
    exit /b 1
)

echo.
echo [2/2] Starting FastAPI Backend...
echo       Open http://localhost:8000/app in your browser
echo       Press Ctrl+C to stop the server
echo.
"%PYTHON_EXE%" -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
pause
