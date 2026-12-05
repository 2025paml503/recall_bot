@echo off
REM Canonical full run, launched via Task Scheduler so it is not tied to any
REM interactive shell.  Writes everything to logs\run_all.log
cd /d "C:\deep\ws\bits_pilani\conversational_genai\recall_bot"
set PY=C:\Users\aayra\.conda\envs\genai\python.exe
set RECALLBOT_NO_CACHE=1
echo STARTED %DATE% %TIME% > logs\run_all.log
"%PY%" -u scripts\build_index.py >> logs\run_all.log 2>&1
"%PY%" -u scripts\run_all.py >> logs\run_all.log 2>&1
echo FINISHED %DATE% %TIME% >> logs\run_all.log
