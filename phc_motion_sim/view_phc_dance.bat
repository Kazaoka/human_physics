@echo off
cd /d "%~dp0"
echo Launching Pure-Physics PHC v8 3D Viewer (Zero-Tremor Dance: Ballet, 18.6s Full Salsa, Modern)...
..\baseball_physics_sim\.venv\Scripts\python.exe train\eval_phc.py --bin train\checkpoints\phc_dance_v8\phc_policy.bin --category dance --viewer --loop
