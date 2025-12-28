@echo off
echo Starting OmniCore Auto-Learning System...
echo Time: %DATE% %TIME% >> D:\OmniCore\logs\autostart.log

cd /d D:\OmniCore
python D:\OmniCore\pipeline\master_orchestrator.py >> D:\OmniCore\logs\orchestrator_daemon.log 2>&1

echo OmniCore System Started.
