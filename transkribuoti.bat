@echo off
chcp 65001 >nul
rem Nutempkite garso failus arba aplanka ant sio failo. Be argumentu - transkribuoja tevini aplanka.
set "HERE=%~dp0"
if "%~1"=="" (
    "%HERE%.venv\Scripts\python.exe" "%HERE%transcribe.py" "%HERE%.."
) else (
    "%HERE%.venv\Scripts\python.exe" "%HERE%transcribe.py" %*
)
pause
