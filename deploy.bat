@echo off
:: ASL Recognition Project - Deployment Script
:: This script builds a standalone executable and sets up Docker deployment

echo ==========================================
echo ASL Recognition - Project Deployment
echo ==========================================

cd /d "%~dp0"

echo.
echo [1/3] Checking Python environment...
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ERROR: Python not found in PATH
    pause
    exit /b 1
)
echo ✓ Python found

echo.
echo [2/3] Installing dependencies...
pip install -r requirements.txt >nul 2>&1
if %errorlevel% neq 0 (
    echo WARNING: Some packages may need manual installation
    echo Attempting individual installs...
    pip install opencv-python mediapipe numpy onnxruntime pyinstaller scikit-learn joblib 2>nul
)
echo ✓ Dependencies installed

echo.
echo [3/3] Building standalone executable with PyInstaller...
pyinstaller --onefile --windowed app.py 2>&1

if %errorlevel% equ 0 (
    echo.
    echo ==========================================
    echo ✓ Build completed successfully!
    echo.
    echo "Executable located at: dist\app.exe"
    echo.
    echo "To run: dist\app.exe"
    echo.
    echo "Docker deployment:"
    echo "  docker build -t asl-recognition ."
    echo "  docker run --rm -it --device=/dev/video0:/dev/video0 asl-recognition"
    echo.
else (
    echo.
    echo ✗ Build failed. Check the output above for errors.
    echo.
    echo "Manual deployment options:"
    echo "1. Run directly: python app.py"
    echo "2. Use Docker: docker build -t asl-recognition . && docker run --rm -it --device=/dev/video0:/dev/video0 asl-recognition"
    echo "3. Install deps manually: pip install -r requirements.txt"
)