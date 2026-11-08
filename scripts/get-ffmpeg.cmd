@echo off
rem Downloads ffmpeg for Super8 Fixer into ffmpeg\bin next to Super8Fixer.exe.
rem In a source tree the app folder is one level above this script.
setlocal
set "TARGET=%~dp0."
if exist "%~dp0..\Cargo.toml" set "TARGET=%~dp0.."
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0get-ffmpeg.ps1" "%TARGET%"
pause
