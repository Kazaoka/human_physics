@echo off
cd /d "%~dp0"
echo Launching Pure-Physics PHC v6 3D Viewer (Zero-Tremor Implicit Muscle Walk: lMPJPE=9.9mm, sat=0.0%%)...
..\baseball_physics_sim\.venv\Scripts\python.exe train\eval_phc.py --bin train\checkpoints\phc_walk_v6\phc_policy.bin --clip 6 --viewer --loop
