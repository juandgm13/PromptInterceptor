@echo off
rem Strata - checks the requirements, suggests a model and prints the START-HERE.bat command.
rem Installs nothing. Usage:
rem   strata-check.bat [STRATA_FOLDER] [-DataDir E:\Strata-data] [-Port 8081] [--save]
setlocal EnableDelayedExpansion
set "ARGS="
:loop
if "%~1"=="" goto run
if /i "%~1"=="--save" (set "ARGS=!ARGS! -Save") else (set "ARGS=!ARGS! "%~1"")
shift
goto loop
:run
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0strata-check.ps1" %ARGS%
echo.
pause
