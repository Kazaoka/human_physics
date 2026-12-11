@echo off
cd /d "%~dp0"
echo Launching Pure-Physics PHC Dance v9 3D Viewer (Ballet 61.2mm, Full 18.6s Salsa 82.8mm, Modern Dance, sat=0.1%%)...
..\baseball_physics_sim\.venv\Scripts\python.exe train\eval_phc.py --bin train\checkpoints\phc_dance_v9\phc_policy.bin --category dance --viewer --loop
