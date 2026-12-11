@echo off
cd /d "%~dp0"
echo Launching v5 Baserunning 3D Showcase (athletic sprint + base-rounding curve)...
.venv\Scripts\python.exe train\eval_showcase.py --task baserunning --viewer --loop
