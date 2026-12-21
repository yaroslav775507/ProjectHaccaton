@echo off
setlocal
cd /d "%~dp0.."
set "PYTHONUTF8=1"
set "MKL_THREADING_LAYER=SEQUENTIAL"
set "OMP_NUM_THREADS=2"
set "OPENBLAS_NUM_THREADS=1"
if not exist ".venv\Scripts\python.exe" (
  echo Python environment missing. Follow the setup steps in dashboard/README.md.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m dashboard.backend.launch
if errorlevel 1 pause
