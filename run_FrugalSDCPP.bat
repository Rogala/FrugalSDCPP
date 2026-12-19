@echo off
rem Starts FrugalSDCPP from this folder. This file only runs FrugalSDCPP.exe;
rem open it in Notepad to see. Double-clicking FrugalSDCPP.exe does the same.
cd /d "%~dp0"
"%~dp0FrugalSDCPP.exe" %*
if errorlevel 1 pause
