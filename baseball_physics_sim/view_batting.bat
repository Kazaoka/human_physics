@echo off
cd /d "%~dp0"
echo Launching v5 Batting 3D Showcase (0.88kg physical maple bat + CMU Swing AMP)...
.venv\Scripts\python.exe train\eval_showcase.py --task batting --viewer --loop
