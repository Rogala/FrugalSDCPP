@echo off
rem Starts FrugalSDCPP from this folder. This file only runs FrugalSDCPP.exe;
rem open it in Notepad to see. Double-clicking FrugalSDCPP.exe does the same.
cd /d "%~dp0"
rem In one line, because an update may replace this file while it runs.
("%~dp0FrugalSDCPP.exe" %* || pause) & exit /b
