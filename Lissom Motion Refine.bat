@echo off
setlocal
rem Starts Lissom Motion Refine with its own conda environment "lissom" (older setups: "mocap").
for %%E in (lissom mocap) do (
  for %%B in (miniconda3 anaconda3 miniforge3) do (
    if not defined PYW if exist "%USERPROFILE%\%%B\envs\%%E\pythonw.exe" set "PYW=%USERPROFILE%\%%B\envs\%%E\pythonw.exe"
  )
)
if not defined PYW (
  echo The conda environment "lissom" was not found. It needs Python 3.10 with numpy and tkinter:
  echo   conda create -n lissom python=3.10 tk
  echo   conda activate lissom
  echo   pip install -r requirements.txt
  pause
  exit /b 1
)
start "" "%PYW%" "%~dp0gui.py"
