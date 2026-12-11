@echo off
cd /d "%~dp0"
echo Launching Locomotion 3D Demo (Stand -> Walk -> Left -> Right -> Stop)...
.venv\Scripts\python.exe train\eval_locomotion.py --viewer --loop
