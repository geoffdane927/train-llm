@echo off
setlocal
cd /d "%~dp0"
echo Creating TrainLLM virtual environment...
py -3 -m venv .venv
if errorlevel 1 (
    echo Could not create the environment. Install Python 3.10+ and enable the Python launcher.
    pause
    exit /b 1
)
echo Installing dependencies...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
echo.
echo Setup complete. Double-click train.bat to begin training or chat.bat to use a saved model.
pause
exit /b 0
:failed
echo.
echo Dependency installation failed. Check the error above and try again.
pause
exit /b 1
