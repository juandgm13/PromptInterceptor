@echo off
rem Strata - points a copied Strata Python environment (terminal\.venv) at this PC's Python 3.12,
rem for an offline install prepared on a PC with another Windows user name.
rem Usage: strata-fix-venv.bat -StrataDir C:\Strata [-Python "C:\path\to\python.exe"]
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0strata-fix-venv.ps1" %*
echo.
pause
