@echo off
setlocal
cd /d "%~dp0"
where pyw.exe >nul 2>&1
if errorlevel 1 (
  start "" pythonw.exe -B "%~dp0desktop.pyw"
) else (
  start "" pyw.exe -3.12 -B "%~dp0desktop.pyw"
)
