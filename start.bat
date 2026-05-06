@echo off
echo.
echo  FaceGuard - Masked Face Recognition System
echo  ==========================================
echo.

where python >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python not found. Install Python 3.9+ from python.org
    pause
    exit /b 1
)

if not exist ".venv" (
    echo [SETUP] Creating virtual environment...
    python -m venv .venv
)

call .venv\Scripts\activate

echo [SETUP] Installing dependencies...
pip install -q --upgrade pip
pip install -q -r requirements.txt

echo.
echo [START] FaceGuard starting on http://localhost:8000
echo         Open your browser to http://localhost:8000
echo         Press Ctrl+C to stop.
echo.

cd backend
python -m uvicorn main:app --host 0.0.0.0 --port 8000 --log-level info
pause
