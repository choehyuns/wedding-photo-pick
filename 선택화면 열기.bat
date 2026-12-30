@echo off
rem Windows: double-click to open the photo picker.
cd /d "%~dp0"
env\Scripts\python.exe -B server.py --open
if errorlevel 1 pause
