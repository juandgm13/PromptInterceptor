@echo off
rem Strata - starts an installed Strata model on this PC or on the local network and opens the port
rem in Windows Firewall (administrator rights are asked only to create the rule).
rem Usage: strata-launcher.bat [-Local] [-Port 8081] [-StrataDir C:\Strata] [-Model q2_0] [-ApiKey KEY]
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start-strata-server.ps1" %*
echo.
pause
