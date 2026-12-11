@echo off
cd /d "%~dp0"
echo Launching MuJoCo 3D Viewer (close the window to exit)...
.venv\Scripts\python.exe train\eval_visualize.py --bin runtime_cpp\fielding_policy_weights.bin --viewer --loop --slowmo 1.0
