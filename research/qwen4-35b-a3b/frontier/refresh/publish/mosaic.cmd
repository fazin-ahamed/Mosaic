@echo off
setlocal
where py.exe >nul 2>&1
if errorlevel 1 goto python
py -3 -I -B -X utf8 "%~dp0windows.py" %*
exit /b %errorlevel%
:python
where python.exe >nul 2>&1
if errorlevel 1 (
    echo Python 3.10 or newer is required. Install 64-bit Python with the Python launcher. >&2
    exit /b 1
)
python -I -B -X utf8 "%~dp0windows.py" %*
exit /b %errorlevel%
