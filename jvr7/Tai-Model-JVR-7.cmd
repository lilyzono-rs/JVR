@echo off
chcp 65001 >nul
set PYTHONUTF8=1
python -B "%~dp0download_model.py" %*
if errorlevel 1 (
  echo.
  echo Tai model that bai. Co the chay lai file nay de tai tiep tu doan dang do.
  pause
  exit /b 1
)
echo.
pause
