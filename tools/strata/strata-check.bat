@echo off
rem Strata - comprueba requisitos, sugiere modelo y da el comando de START-HERE.bat.
rem No instala nada. Uso:
rem   strata-check.bat [CARPETA_STRATA] [-DataDir E:\Strata-data] [-Port 8081] [--save]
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
