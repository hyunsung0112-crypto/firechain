@echo off
chcp 65001 > nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
echo FireChain 실시간 산불 감지·확산 예측을 실행합니다...
python scripts\live.py %*
if errorlevel 1 pause
