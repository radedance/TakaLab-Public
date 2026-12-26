@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe py -3.12 -m venv .venv
if errorlevel 1 goto fail
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto fail
.venv\Scripts\python.exe -m pip check
if errorlevel 1 goto fail
.venv\Scripts\python.exe -c "from PySide6.QtCore import Qt; print('QtCore OK')"
if errorlevel 1 goto fail
echo Setup complete. Run start.bat.
pause
exit /b 0
:fail
echo Setup failed. See README.md.
pause
exit /b 1
