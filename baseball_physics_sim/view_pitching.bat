@echo off
cd /d "%~dp0"
echo Launching v5 Pitching 3D Showcase (2-stage spine X-Factor + wrist snap + CMU Pitch AMP)...
.venv\Scripts\python.exe train\eval_showcase.py --task pitching --viewer --loop
