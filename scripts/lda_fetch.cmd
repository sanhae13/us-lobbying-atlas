@echo off
rem Double-click to start or resume the LDA download. Progress: raw\lda\fetch.log
rem If the download stops before it is complete (crash, kill, network), it restarts after a minute.
cd /d "%~dp0.."
if not exist raw\lda mkdir raw\lda
:again
".venv\Scripts\python.exe" -u scripts\lda_fetch.py --src source --out . >> raw\lda\stdout.txt 2>&1
if errorlevel 1 (
  echo %date% %time% download exited with code %errorlevel%, restarting in 60s >> raw\lda\stdout.txt
  ping -n 61 127.0.0.1 > nul
  goto again
)
