@echo off
cd /d "%~dp0"
echo Launching Pure-Physics PHC Dance v10 3D Viewer (69.2mm lMPJPE, Ballet 59.9mm, Full 18.6s Salsa 96.7mm, sat=0.1%%)...
..\baseball_physics_sim\.venv\Scripts\python.exe train\eval_phc.py --bin train\checkpoints\phc_dance_v10\phc_policy.bin --category dance --viewer --loop
