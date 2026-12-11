@echo off
cd /d "%~dp0"
echo Launching Pure-Physics PHC v6 3D Viewer (Zero-Tremor 7/7 PASS Sports)...
..\baseball_physics_sim\.venv\Scripts\python.exe train\eval_phc.py --bin train\checkpoints\phc_sports_v6\phc_policy.bin --category sports --viewer --loop
