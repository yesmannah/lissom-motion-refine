@echo off
setlocal
rem Builds the folder for other PCs into ..\<dist folder>. See tools\make_dist.py.
rem   no argument : a full new folder (fails if this VERSION was already built)
rem   --app-only  : only refresh the program code in the existing folder
set "PY=%USERPROFILE%\miniconda3\envs\mocap\python.exe"
if not exist "%PY%" set "PY=%USERPROFILE%\anaconda3\envs\mocap\python.exe"
if not exist "%PY%" set "PY=%USERPROFILE%\miniforge3\envs\mocap\python.exe"
if not exist "%PY%" (
  echo The conda environment "mocap" was not found.
  pause
  exit /b 1
)
"%PY%" -X utf8 "%~dp0tools\make_dist.py" %*
pause
