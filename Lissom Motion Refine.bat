@echo off
setlocal
set "PYW=%USERPROFILE%\miniconda3\envs\mocap\pythonw.exe"
if not exist "%PYW%" set "PYW=%USERPROFILE%\anaconda3\envs\mocap\pythonw.exe"
if not exist "%PYW%" set "PYW=%USERPROFILE%\miniforge3\envs\mocap\pythonw.exe"
if not exist "%PYW%" (
  echo The conda environment "mocap" was not found. It needs Python with numpy and tkinter.
  pause
  exit /b 1
)
start "" "%PYW%" "%~dp0gui.py"
