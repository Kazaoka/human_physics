@echo off
cd /d "%~dp0"
echo Launching v5 Umpire 3D Showcase (stance + strike/out/safe calls)...
.venv\Scripts\python.exe train\eval_showcase.py --task umpire --viewer --loop
