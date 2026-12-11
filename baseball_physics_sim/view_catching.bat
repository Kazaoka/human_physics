@echo off
cd /d "%~dp0"
echo Launching v5 Catching 3D Showcase (dedicated catcher's crouch + throw transfer)...
.venv\Scripts\python.exe train\eval_showcase.py --task catching --viewer --loop
