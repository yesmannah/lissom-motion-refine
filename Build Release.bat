@echo off
setlocal
rem Builds the folder for other PCs into ..\<dist folder>. See tools\make_dist.py.
rem   no argument : a full new folder (fails if this VERSION was already built)
rem   --app-only  : only refresh the program code in the existing folder
rem Uses the conda environment "lissom" (older setups: "mocap"); its Python is what the package carries.
for %%E in (lissom mocap) do (
  for %%B in (miniconda3 anaconda3 miniforge3) do (
    if not defined PY if exist "%USERPROFILE%\%%B\envs\%%E\python.exe" set "PY=%USERPROFILE%\%%B\envs\%%E\python.exe"
  )
)
if not defined PY (
  echo The conda environment "lissom" was not found.
  pause
  exit /b 1
)
"%PY%" -X utf8 "%~dp0tools\make_dist.py" %*
pause
