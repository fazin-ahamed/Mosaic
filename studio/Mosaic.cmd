@echo off
py -3 "%~dp0native.py" %*
if errorlevel 1 pause
