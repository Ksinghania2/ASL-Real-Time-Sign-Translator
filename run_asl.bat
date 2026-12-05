@echo off
setlocal
cd /d "%~dp0"

set "PYTHON=C:\Users\HP\AppData\Local\Programs\Python\Python314\python.exe"

if not exist "%PYTHON%" (
    echo Python was not found at:
    echo %PYTHON%
    pause
    exit /b 1
)

"%PYTHON%" app.py
if errorlevel 1 (
    echo.
    echo The ASL app stopped with an error.
    pause
)
