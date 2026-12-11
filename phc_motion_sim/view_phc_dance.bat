@echo off
cd /d "%~dp0"
echo Launching Pure-Physics PHC Dance v11 3D Viewer (NEW RECORD 4/6 PASS! Ballet 55.8mm, Full 18.6s Salsa 1, Full 17.5s Salsa 2 874/874 sat=0.0%%, Modern Dance)...
..\baseball_physics_sim\.venv\Scripts\python.exe train\eval_phc.py --bin train\checkpoints\phc_dance_v11\phc_policy.bin --category dance --viewer --loop
