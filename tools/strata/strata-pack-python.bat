@echo off
rem Strata - bundles the Python that Strata uses into the Strata folder (terminal\python), so it can be
rem copied to a PC without internet that has no Python. Run it on the PC WITH internet, after the first setup.
rem Usage: strata-pack-python.bat -StrataDir C:\Strata [-Force]
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0strata-pack-python.ps1" %*
echo.
pause
