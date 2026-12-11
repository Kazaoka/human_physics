@echo off
cd /d "%~dp0"
echo Launching Pure-Physics PHC v7 3D Viewer (Zero-Tremor Implicit Muscle Dance)...
..\baseball_physics_sim\.venv\Scripts\python.exe train\eval_phc.py --bin train\checkpoints\phc_dance_v7\phc_policy.bin --category dance --viewer --loop
